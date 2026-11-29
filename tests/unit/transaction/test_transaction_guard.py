"""P1 step 4: checkout guard and quarantine marker (G1-G16, GR8). Real pool behaviour only;
the guard itself is never patched."""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy import exc as sa_exc
from sqlalchemy.engine import Engine
from transaction_support import (
    assert_pool_safe,
    count_calls,
    fail,
    frames_hold_pool_objects,
    guard_rejections,
    physically_closed,
    queue_engine,
    snapshot,
    writer_available,
)

import veritas.retrieval.transaction as tx
from veritas.retrieval.contracts import (
    CleanupOutcome,
    CleanupReport,
    DriverOwner,
    DriverState,
    Mitigation,
    PoolSafetyBasis,
    SnapshotCleanupError,
    SnapshotUnavailable,
    UnavailableReason,
)


def _fail_invalidate(times: int | None) -> Any:
    calls = {"n": 0}

    def listener(*_a: object) -> None:
        calls["n"] += 1
        if times is None or calls["n"] <= times:
            raise RuntimeError("invalidate event failed")

    return listener


def _outside_soft_invalidation(engine: Engine, used: list[Any]) -> SnapshotCleanupError:
    """The snapshot body invalidates its connection while the pool's invalidate event fails:
    SQLAlchemy soft-invalidates and returns the record holding the unsafe driver."""
    with pytest.raises(RuntimeError, match="invalidate event failed") as err:
        with tx.read_transaction(engine) as txn:
            used.append(txn.connection.connection.driver_connection)
            txn.connection.exec_driver_sql("SELECT count(*) FROM documents")
            txn.connection.invalidate()
    return err  # type: ignore[return-value]


def _marked_clean_record(engine: Engine) -> Any:
    """A record returned to the pool carrying a quarantine marker for its (clean) driver."""
    tx._ensure_listeners(engine.pool)
    with engine.connect() as c:
        driver = c.connection.driver_connection
        c.connection.record_info[tx.QUARANTINE_KEY] = tx.QuarantineMarker(
            driver, tx._identity(driver)
        )
    return driver


# --------------------------------------------- G1 / G2 / G12: soft invalidation, clock


@pytest.mark.parametrize("mitigation_ok", [True, False])
def test_g1_soft_invalidation_with_stepped_back_clock(
    engine: Engine,
    db: Path,
    stepped_back_clock: None,
    monkeypatch: pytest.MonkeyPatch,
    reports: list[CleanupReport],
    mitigation_ok: bool,
) -> None:
    if not mitigation_ok:
        monkeypatch.setattr(tx, "_close_idle", fail("mitigation failed"))
    event.listen(engine.pool, "invalidate", _fail_invalidate(times=1))
    rejected = guard_rejections(engine)
    used: list[Any] = []
    _outside_soft_invalidation(engine, used)
    (r,) = reports
    assert r.outcome is CleanupOutcome.INVALIDATION_UNCONFIRMED and r.pool_safe is False
    assert r.pool_safety_basis is PoolSafetyBasis.NONE and r.driver_owner is DriverOwner.UNKNOWN
    assert r.driver_state is DriverState.NOT_OBSERVED and r.marker == "armed"
    assert r.mitigation is (Mitigation.IDLE_RECORDS_CLOSED if mitigation_ok else Mitigation.FAILED)
    with engine.connect() as c:  # (2) a different, clean driver
        assert c.connection.driver_connection is not used[0]
        assert c.exec_driver_sql("PRAGMA query_only").scalar() == 0
    # (1) the guard rejected the original only when the mitigation left it in the pool
    assert len(rejected) == (0 if mitigation_ok else 1)
    assert physically_closed(used[0])  # (3) direct probe, separate from (2)
    assert writer_available(db)
    monkeypatch.undo()
    assert_pool_safe(engine, unsafe=used[0])


def test_g2_persistent_invalidation_failure_never_hands_out_the_driver(
    engine: Engine, db: Path, stepped_back_clock: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tx, "_close_idle", fail("mitigation failed"))
    failing = _fail_invalidate(times=None)
    event.listen(engine.pool, "invalidate", failing)
    used: list[Any] = []
    _outside_soft_invalidation(engine, used)
    original = used[0]
    with pytest.raises(RuntimeError, match="invalidate event failed") as excinfo:
        engine.connect()  # (4) the guard rejects; invalidation fails; nothing returned
    assert not physically_closed(original) and original.in_transaction
    assert not writer_available(db)  # held while the failed checkout is referenced
    del excinfo
    gc.collect()
    assert not physically_closed(original) and not original.in_transaction  # rolled back, open
    assert writer_available(db)
    event.remove(engine.pool, "invalidate", failing)
    with engine.connect() as c:  # after recovery of the event: rejected again, then fresh
        assert c.connection.driver_connection is not original
    assert physically_closed(original)


# ------------------------------------------------ G2/GR8 contract at the VERITAS boundary


def test_persistent_checkout_failure_contract(
    engine: Engine, refcount_only: None, monkeypatch: pytest.MonkeyPatch, db: Path
) -> None:
    """CHECKOUT_FAILED, not retried, cause chain kept, frames cleared, nothing retained."""
    original = _marked_clean_record(engine)
    failing = _fail_invalidate(times=None)
    event.listen(engine.pool, "invalidate", failing)
    connects = count_calls(monkeypatch, "_connect")
    with pytest.raises(SnapshotUnavailable) as excinfo:
        snapshot(engine)
    err = excinfo.value
    event.remove(engine.pool, "invalidate", failing)
    assert connects() == 1 and err.reason is UnavailableReason.CHECKOUT_FAILED and err.attempts == 1
    assert err.cause_chain[0] == "builtins.RuntimeError: invalidate event failed"
    assert err.cause_chain[1].startswith("sqlalchemy.exc.DisconnectionError: veritas: refusing")
    assert err.quarantine_rejected is True and err.sqlalchemy_retry_exhausted is False
    assert isinstance(err.__cause__, RuntimeError)
    assert isinstance(err.__cause__.__context__, sa_exc.DisconnectionError)
    assert frames_hold_pool_objects(err) == []
    assert engine.pool.checkedout() == 0 and writer_available(db)  # released, no gc.collect()
    assert err.mitigation is Mitigation.IDLE_RECORDS_CLOSED and physically_closed(original)


def test_g3_retry_exhaustion_contract(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    original = _marked_clean_record(engine)

    def always(*_a: object) -> None:
        raise sa_exc.DisconnectionError("test listener: always disconnect")

    event.listen(engine.pool, "checkout", always)
    connects = count_calls(monkeypatch, "_connect")
    try:
        with pytest.raises(SnapshotUnavailable) as excinfo:
            snapshot(engine)
    finally:
        event.remove(engine.pool, "checkout", always)
    err = excinfo.value
    assert connects() == 1 and err.reason is UnavailableReason.CHECKOUT_FAILED
    assert err.cause_chain == ("sqlalchemy.exc.InvalidRequestError: This connection is closed",)
    assert err.sqlalchemy_retry_exhausted is True and err.quarantine_rejected is None
    assert engine.pool.checkedout() == 0 and physically_closed(original)
    snapshot(engine)  # recovers once the listener is gone


# ------------------------------------------------------------ marker lifecycle


def test_g4_stale_marker_is_cleared_when_the_driver_changes(engine: Engine) -> None:
    original = _marked_clean_record(engine)
    with engine.connect() as c:  # the guard rejects; SQLAlchemy reconnects; stale marker removed
        assert c.connection.driver_connection is not original
        assert tx.QUARANTINE_KEY not in c.connection.record_info
    assert physically_closed(original)


def test_g5_detached_record_is_reused_with_a_fresh_driver(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport]
) -> None:
    monkeypatch.setattr(tx, "_restore_pragma", fail("restore failed"))
    used: list[Any] = []
    with pytest.raises(SnapshotCleanupError):
        snapshot(engine, used)
    assert reports[0].outcome is CleanupOutcome.DETACHED
    monkeypatch.undo()  # also restores _publish; read the second report from the transaction
    second = snapshot(engine, used)
    assert second.cleanup is not None and second.cleanup.outcome is CleanupOutcome.RELEASED
    assert used[1] is not used[0]


def test_g6_held_record_is_never_returned(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tx, "_restore_pragma", fail("restore failed"))
    monkeypatch.setattr(tx, "_detach", fail("detach failed"))
    used: list[Any] = []
    with pytest.raises(SnapshotCleanupError):
        snapshot(engine, used)
    monkeypatch.undo()
    conns = [engine.connect() for _ in range(engine.pool.size() + 3)]  # type: ignore[attr-defined]
    assert all(c.connection.driver_connection is not used[0] for c in conns)
    for c in conns:
        c.close()


def test_g7_unsafe_driver_checked_in_by_gc_is_rejected(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tx, "_restore_pragma", fail("restore failed"))
    for name in ("_detach", "_hold", "_close_driver"):
        monkeypatch.setattr(tx, name, fail(f"{name} failed"))
    used: list[Any] = []
    with pytest.raises(SnapshotCleanupError) as err:
        snapshot(engine, used)
    assert err.value.report.outcome is CleanupOutcome.UNSAFE and not physically_closed(used[0])
    del err
    gc.collect()  # the unheld wrapper is finalised; SQLAlchemy checks the record in
    monkeypatch.undo()
    rejected = guard_rejections(engine)
    conns = [engine.connect() for _ in range(engine.pool.size())]  # type: ignore[attr-defined]
    assert all(c.connection.driver_connection is not used[0] for c in conns)
    for c in conns:
        c.close()
    assert len(rejected) == 1 and physically_closed(used[0])


def test_g8_verified_release_clears_the_marker(engine: Engine) -> None:
    rejected = guard_rejections(engine)
    used: list[Any] = []
    snapshot(engine, used)
    with engine.connect() as c:
        assert c.connection.driver_connection is used[0]
    assert rejected == []


def test_g9_many_snapshots_one_listener_set(engine: Engine, reports: list[CleanupReport]) -> None:
    for _ in range(5):
        snapshot(engine)
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            barrier.wait(10)
            snapshot(engine)
        except BaseException as e:  # pragma: no cover - reported below
            errors.append(e)

    for round_ in range(2):
        threads = [threading.Thread(target=run) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        assert errors == []
        assert tx._listener_counts(engine.pool) == {k: 1 for k in tx._listener_counts(engine.pool)}
        if round_ == 0:
            engine.dispose()
    # Overflow connections checked in to a full queue are closed by the pool: RELEASED_BY_POOL.
    assert {r.outcome for r in reports} <= {
        CleanupOutcome.RELEASED,
        CleanupOutcome.RELEASED_BY_POOL,
    }
    assert all(r.pool_safe and r.errors == () for r in reports) and len(reports) == 21


def test_g10_unrelated_clean_records_are_not_rejected(engine: Engine) -> None:
    tx._ensure_listeners(engine.pool)
    conns = [engine.connect() for _ in range(4)]
    drivers = [c.connection.driver_connection for c in conns]
    conns[1].connection.record_info[tx.QUARANTINE_KEY] = tx.QuarantineMarker(drivers[1], "x")
    for c in conns:
        c.close()
    rejected = guard_rejections(engine)
    again = [engine.connect() for _ in range(4)]
    got = [c.connection.driver_connection for c in again]
    for c in again:
        c.close()
    assert len(rejected) == 1
    assert {id(d) for d in got} & {id(d) for i, d in enumerate(drivers) if i != 1} == {
        id(d) for i, d in enumerate(drivers) if i != 1
    }
    assert drivers[1] not in got


def test_g11_concurrent_checkout_in_the_window_gets_a_fresh_driver(
    db: Path, stepped_back_clock: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the outside invalidation and cleanup's mitigation, a waiting checkout is
    served; the guard makes it a fresh driver, never the original."""
    e = queue_engine(db, pool_size=1, max_overflow=0, pool_timeout=10)
    event.listen(e.pool, "invalidate", _fail_invalidate(times=1))
    has_it = threading.Event()
    seen: dict[str, Any] = {}

    def worker() -> None:
        with e.connect() as c:
            seen["driver"] = c.connection.driver_connection
            seen["query_only"] = c.exec_driver_sql("PRAGMA query_only").scalar()
            has_it.set()

    used: list[Any] = []
    thread = threading.Thread(target=worker)
    with pytest.raises(RuntimeError), tx.read_transaction(e) as txn:
        used.append(txn.connection.connection.driver_connection)
        thread.start()
        try:
            txn.connection.invalidate()
        finally:
            assert has_it.wait(10)
    thread.join(10)
    assert seen["driver"] is not used[0] and seen["query_only"] == 0
    e.dispose()


def test_g13_listener_ordering(engine: Engine) -> None:
    """Documented risk: an insert=True listener added later runs before the guard."""
    original = _marked_clean_record(engine)
    late_first: list[Any] = []
    appended: list[Any] = []
    event.listen(engine.pool, "checkout", lambda d, r, p: appended.append(d))
    event.listen(engine.pool, "checkout", lambda d, r, p: late_first.append(d), insert=True)
    with engine.connect():
        pass
    assert not any(d is original for d in appended)
    assert any(d is original for d in late_first)


def test_g14_marker_survives_disposal_only_with_its_record(engine: Engine) -> None:
    original = _marked_clean_record(engine)
    engine.dispose()  # closes idle records; the marked record is gone with its pool
    tx._ensure_listeners(engine.pool)
    with engine.connect() as c:
        assert c.connection.driver_connection is not original
        assert tx.QUARANTINE_KEY not in c.connection.record_info
    assert physically_closed(original)


def test_g16_unconfirmed_reporting_is_conservative(
    engine: Engine, stepped_back_clock: None, reports: list[CleanupReport]
) -> None:
    event.listen(engine.pool, "invalidate", _fail_invalidate(times=1))
    _outside_soft_invalidation(engine, [])
    (r,) = reports
    assert (r.pool_safe, r.pool_safety_basis, r.driver_owner, r.driver_state) == (
        False,
        PoolSafetyBasis.NONE,
        DriverOwner.UNKNOWN,
        DriverState.NOT_OBSERVED,
    )
    assert r.marker == "armed" and r.checkout_guard == "verified"
