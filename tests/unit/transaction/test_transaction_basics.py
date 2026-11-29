"""P1 step 4: pool gate, transaction lifecycle, PRAGMA restoration, schema, lock errors."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy import exc as sa_exc
from sqlalchemy.engine import Engine
from sqlalchemy.pool import AssertionPool, NullPool, QueuePool, SingletonThreadPool, StaticPool
from transaction_support import (
    ORIGINAL_BUSY_MS,
    assert_pool_safe,
    count_calls,
    fail,
    queue_engine,
    snapshot,
    writer_available,
)

import veritas.retrieval.transaction as tx
from veritas.core.migrations import SCHEMA_VERSION
from veritas.retrieval.contracts import (
    CleanupOutcome,
    CleanupReport,
    ConfigurationError,
    DriverOwner,
    DriverState,
    SchemaVersionError,
    SnapshotUnavailable,
    UnavailableReason,
)


class LocalQueuePool(QueuePool):
    pass


@pytest.mark.parametrize(
    "poolclass", [NullPool, StaticPool, SingletonThreadPool, AssertionPool, LocalQueuePool]
)
def test_unsupported_pools_are_rejected_before_acquisition(
    db: Path, monkeypatch: pytest.MonkeyPatch, poolclass: type
) -> None:
    """GR6: ConfigurationError before any listener registration or checkout."""
    e = create_engine(f"sqlite:///{db}", poolclass=poolclass)
    connects: list[object] = []
    event.listen(e.pool, "connect", lambda *a: connects.append(a))
    connect_calls = count_calls(monkeypatch, "_connect")
    with pytest.raises(ConfigurationError, match="QueuePool only") as err:
        with tx.read_transaction(e):
            pytest.fail("must not start")
    assert poolclass.__qualname__ in str(err.value)
    assert not isinstance(err.value, SnapshotUnavailable)
    assert connects == [] and connect_calls() == 0
    assert tx._listener_counts(e.pool) == {k: 0 for k in tx._listener_counts(e.pool)}
    e.dispose()


def test_read_transaction_lifecycle(engine: Engine, reports: list[CleanupReport]) -> None:
    with tx.read_transaction(engine) as txn:
        driver = txn.connection.connection.driver_connection
        assert txn.schema_version == SCHEMA_VERSION and txn.guarded_checkout_attempts == 1
        assert txn.connection.exec_driver_sql("PRAGMA query_only").scalar() == 1
        assert txn.connection.exec_driver_sql("PRAGMA busy_timeout").scalar() == tx.BUSY_TIMEOUT_MS
        with txn.sessions() as s:  # the session is bound to this exact connection
            assert s.connection().connection.driver_connection is driver
            assert s.execute(text("SELECT count(*) FROM documents")).scalar() == 0
        assert driver.in_transaction
        assert txn.connection.connection.record_info[tx.QUARANTINE_KEY].driver is driver
    (report,) = reports
    assert txn.cleanup is report
    assert report.outcome is CleanupOutcome.RELEASED and report.pool_safe
    assert report.release_evidence == ("checkin",) and report.checkin_confirmed is True
    assert (
        report.driver_owner is DriverOwner.POOL and report.driver_state is DriverState.POOL_MANAGED
    )
    assert report.driver_closed is None and report.marker == "cleared" and report.errors == ()
    assert report.pre_release.verified_clean and report.pre_release.busy_timeout == ORIGINAL_BUSY_MS
    with engine.connect() as c:  # the same, clean driver comes back: no needless reconnect
        assert c.connection.driver_connection is driver
        assert tx.QUARANTINE_KEY not in c.connection.record_info
    assert_pool_safe(engine)


def test_read_transaction_is_consistent_and_read_only(engine: Engine, db: Path) -> None:
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    other = queue_engine(db)
    with tx.read_transaction(engine) as txn:
        txn.connection.exec_driver_sql("SELECT count(*) FROM documents")
        assert not writer_available(db)  # SHARED lock held: a writer's commit waits
        with txn.sessions() as s, pytest.raises(sa_exc.OperationalError, match="readonly"):
            s.execute(text("CREATE TABLE forbidden(x)"))
        writer = sqlite3.connect(db)
        writer.execute("PRAGMA busy_timeout = 0")
        assert txn.connection.exec_driver_sql("SELECT count(*) FROM documents").scalar() == 0
    assert writer_available(db)
    with other.begin() as c:  # a commit between two snapshots is visible in the second
        c.execute(text("UPDATE documents SET error = NULL"))
        c.exec_driver_sql(
            "INSERT INTO documents (document_id, filename, format, mime_type, sha256, size_bytes,"
            " version, status, storage_path, registered_at) VALUES ('DOC-000000000001', 'a.pdf',"
            " 'pdf', 'x', 'aa', 1, 1, 'parsed', '/dev/null', '2026-01-01 00:00:00')"
        )
    with tx.read_transaction(engine) as txn:
        assert txn.connection.exec_driver_sql("SELECT count(*) FROM documents").scalar() == 1
    writer.close()
    other.dispose()
    assert hashlib.sha256(db.read_bytes()).hexdigest() != before  # only `other` wrote


def test_snapshot_never_writes(engine: Engine, db: Path) -> None:
    """P1-P4: a snapshot leaves the database file and its user_version untouched."""
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    for _ in range(3):
        snapshot(engine)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert sqlite3.connect(db).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def _exit_via(
    kind: str, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> type[BaseException] | None:
    if kind == "success":
        snapshot(engine)
        return None
    if kind == "body_error":
        with pytest.raises(ValueError, match="body"):
            snapshot(engine, fail_body=ValueError("body"))
        return ValueError
    if kind == "keyboard_interrupt":
        with pytest.raises(KeyboardInterrupt):
            snapshot(engine, fail_body=KeyboardInterrupt())
        return KeyboardInterrupt
    if kind == "commit_error":
        monkeypatch.setattr(tx, "_commit", fail("commit failed"))
        with pytest.raises(OSError, match="commit failed"):
            snapshot(engine)
        monkeypatch.undo()
        return OSError
    if kind == "schema_mismatch":
        monkeypatch.setattr(tx, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
        with pytest.raises(SchemaVersionError) as err:
            snapshot(engine)
        assert (err.value.found, err.value.expected) == (SCHEMA_VERSION, SCHEMA_VERSION + 1)
        monkeypatch.undo()
        return SchemaVersionError
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind", ["success", "body_error", "keyboard_interrupt", "commit_error", "schema_mismatch"]
)
def test_pragmas_are_restored_on_every_exit_path(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport], kind: str
) -> None:
    _exit_via(kind, engine, monkeypatch)
    (report,) = reports
    assert report.outcome is CleanupOutcome.RELEASED and report.pool_safe
    assert (
        report.pre_release.query_only == 0 and report.pre_release.busy_timeout == ORIGINAL_BUSY_MS
    )
    assert report.pre_release.transaction_open is False
    assert_pool_safe(engine)  # no altered setting leaks through QueuePool reuse


def test_primary_exception_is_the_same_object(engine: Engine) -> None:
    boom = ValueError("body failed")
    with pytest.raises(ValueError) as err:
        snapshot(engine, fail_body=boom)
    assert err.value is boom
    assert not getattr(err.value, "__notes__", None)  # clean release adds nothing


def test_database_locked_is_classified_by_error_code(
    engine: Engine, db: Path, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport]
) -> None:
    monkeypatch.setattr(tx, "BUSY_TIMEOUT_MS", 50)
    holder = sqlite3.connect(db)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(SnapshotUnavailable) as err:
            snapshot(engine)
    finally:
        holder.rollback()
        holder.close()
    assert err.value.reason is UnavailableReason.DATABASE_LOCKED
    assert "SQLITE_BUSY" in str(err.value)
    cause = err.value.__cause__
    assert isinstance(cause, sa_exc.OperationalError) and cause.orig.sqlite_errorcode == 5
    assert reports[-1].outcome is CleanupOutcome.RELEASED  # cleanup still restored everything
    monkeypatch.undo()
    assert_pool_safe(engine)


def test_shared_cache_locked_extended_code_is_masked() -> None:
    a = sqlite3.connect("file:tx_locked?mode=memory&cache=shared", uri=True, isolation_level=None)
    b = sqlite3.connect(
        "file:tx_locked?mode=memory&cache=shared", uri=True, isolation_level=None, timeout=0
    )
    a.execute("CREATE TABLE t(x)")
    a.execute("BEGIN")
    a.execute("INSERT INTO t VALUES (1)")
    with pytest.raises(sqlite3.OperationalError) as err:
        b.execute("SELECT * FROM t").fetchall()
    assert err.value.sqlite_errorcode == 262  # SQLITE_LOCKED_SHAREDCACHE
    assert tx._sqlite_lock_error(err.value) is err.value
    a.close()
    b.close()


@pytest.mark.parametrize(
    "error",
    [
        sqlite3.OperationalError("database is locked"),  # no error code: never classified
        sqlite3.ProgrammingError("Cannot operate on a closed database."),
        ValueError("database is locked"),
    ],
    ids=["no-code", "programming-error", "not-sqlite"],
)
def test_lock_classification_requires_a_genuine_code(error: BaseException) -> None:
    assert tx._sqlite_lock_error(error) is None


def test_other_operational_errors_propagate_unchanged(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_schema_check(conn: Any) -> int:
        conn.exec_driver_sql("SELECT * FROM no_such_table")
        return 0

    monkeypatch.setattr(tx, "_check_schema", broken_schema_check)
    with pytest.raises(sa_exc.OperationalError, match="no such table") as err:
        snapshot(engine)
    assert err.value.orig.sqlite_errorcode == 1
    monkeypatch.undo()
    assert_pool_safe(engine)
