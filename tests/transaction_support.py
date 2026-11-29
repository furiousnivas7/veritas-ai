"""Shared helpers and fixtures for the P1 step 4 transaction tests.

Fixtures defined here are imported explicitly by each test module. Every database is a
temporary file; nothing here touches data/veritas.sqlite3.
"""

from __future__ import annotations

import gc
import sqlite3
import threading
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy.pool.base as pool_base
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import QueuePool

import veritas.retrieval.transaction as tx
from veritas.core.db import make_engine, make_session_factory
from veritas.retrieval.contracts import CleanupReport

INSERT_DOC = text(
    "INSERT INTO documents (document_id, filename, format, mime_type, sha256, size_bytes,"
    " version, status, storage_path, registered_at) VALUES (:i, :i, 'pdf', 'x', :h, 1, 1,"
    " 'parsed', '/dev/null', '2026-01-01 00:00:00')"
)
ORIGINAL_BUSY_MS = 1500  # distinct from the snapshot's 5000 ms, so leaks are visible


class SteppedBackClock:
    """Replaces the ``time`` module inside sqlalchemy.pool.base: the wall clock is stepped
    back so ``_soft_invalidate_time > starttime`` is never satisfied."""

    @staticmethod
    def time() -> float:
        return 0.0


def fail(message: str, kind: type[BaseException] = OSError) -> Callable[..., Any]:
    def raiser(*_args: object, **_kw: object) -> Any:
        raise kind(message)

    return raiser


def fail_once(message: str, real: Callable[..., Any]) -> Callable[..., Any]:
    calls = {"n": 0}

    def wrapper(*args: object, **kw: object) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(message)
        return real(*args, **kw)

    return wrapper


def physically_closed(driver: sqlite3.Connection) -> bool:
    try:
        driver.in_transaction  # noqa: B018 - attribute probe, executes no SQL
    except sqlite3.ProgrammingError:
        return True
    return False


def writer_available(db: Path) -> bool:
    w = sqlite3.connect(db, timeout=0.1)
    try:
        w.execute("CREATE TABLE IF NOT EXISTS _w(x)")
        w.execute("INSERT INTO _w VALUES (1)")
        w.commit()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        w.close()


def new_db(tmp_path: Path, name: str = "tx.sqlite3") -> Path:
    db = tmp_path / name
    make_engine(f"sqlite:///{db}").dispose()  # schema at SCHEMA_VERSION
    return db


def queue_engine(db: Path, **kw: Any) -> Engine:
    connect_args = {"timeout": ORIGINAL_BUSY_MS / 1000, "check_same_thread": False}
    connect_args.update(kw.pop("connect_args", {}))
    return create_engine(f"sqlite:///{db}", poolclass=QueuePool, connect_args=connect_args, **kw)


def snapshot(
    engine: Engine, used: list[Any] | None = None, fail_body: BaseException | None = None
) -> tx.ReadTransaction:
    with tx.read_transaction(engine) as txn:
        if used is not None:
            used.append(txn.connection.connection.driver_connection)
        txn.connection.exec_driver_sql("SELECT count(*) FROM documents")
        if fail_body is not None:
            raise fail_body
    return txn


def assert_pool_safe(engine: Engine, unsafe: Any = None) -> None:
    """Every connection the pool can hand out is open, clean and not ``unsafe``; and
    ``sessions.begin()`` still rolls back on whatever connection comes next (fe5884d)."""
    conns = [engine.connect() for _ in range(engine.pool.size())]  # type: ignore[attr-defined]
    try:
        for c in conns:
            driver = c.connection.driver_connection
            if unsafe is not None:
                assert driver is not unsafe
            assert c.exec_driver_sql("SELECT 1").scalar() == 1
            assert c.exec_driver_sql("PRAGMA query_only").scalar() == 0
            assert c.exec_driver_sql("PRAGMA busy_timeout").scalar() == ORIGINAL_BUSY_MS
            assert driver.isolation_level == ""
            assert not driver.in_transaction
    finally:
        for c in conns:
            c.close()
    sessions = make_session_factory(engine)
    with pytest.raises(RuntimeError), sessions.begin() as s:
        s.execute(INSERT_DOC, {"i": "DOC-0000000000c1", "h": "c" * 64})
        raise RuntimeError
    with engine.connect() as c:
        assert c.exec_driver_sql("SELECT count(*) FROM documents").scalar() == 0


def guard_rejections(engine: Engine) -> list[str]:
    """Records every guard rejection (the DisconnectionError SQLAlchemy passes to the pool's
    ``invalidate`` event). Observes; does not mock the guard."""
    seen: list[str] = []

    def listener(dbapi: Any, record: Any, exception: Any) -> None:
        if exception is not None and str(exception).startswith("veritas: refusing quarantined"):
            seen.append(str(exception))

    event.listen(engine.pool, "invalidate", listener)
    return seen


def frames_hold_pool_objects(err: BaseException) -> list[str]:
    from sqlalchemy.pool import ConnectionPoolEntry, PoolProxiedConnection

    bad: list[str] = []
    for e in tx._exception_chain(err):
        tb = e.__traceback__
        while tb is not None:
            if "/tests/" in tb.tb_frame.f_code.co_filename:  # the still-running test itself
                tb = tb.tb_next
                continue
            for name, value in tb.tb_frame.f_locals.items():
                if isinstance(
                    value, (sqlite3.Connection, PoolProxiedConnection, ConnectionPoolEntry)
                ):
                    bad.append(f"{tb.tb_frame.f_code.co_name}.{name}")
            tb = tb.tb_next
    return bad


# ----------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def isolated_registries() -> Iterator[None]:
    mp = pytest.MonkeyPatch()  # independent of `monkeypatch`, so undo() keeps the isolation
    mp.setattr(tx, "_HELD", [])
    mp.setattr(tx, "_POISONED", weakref.WeakKeyDictionary())
    mp.setattr(tx, "_GATES", weakref.WeakKeyDictionary())
    mp.setattr(tx, "_OBSERVATIONS", [])
    yield
    mp.undo()


@pytest.fixture
def reports(monkeypatch: pytest.MonkeyPatch) -> list[CleanupReport]:
    seen: list[CleanupReport] = []
    monkeypatch.setattr(tx, "_publish", seen.append)
    return seen


@pytest.fixture
def stepped_back_clock() -> Iterator[None]:
    mp = pytest.MonkeyPatch()
    mp.setattr(pool_base, "time", SteppedBackClock)
    yield
    mp.undo()


@pytest.fixture
def refcount_only() -> Iterator[None]:
    """Test only: no cyclic GC, so observed releases come from reference counting alone."""
    was = gc.isenabled()
    gc.disable()
    yield
    if was:
        gc.enable()


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return new_db(tmp_path)


@pytest.fixture
def engine(db: Path) -> Iterator[Engine]:
    e = queue_engine(db)
    yield e
    e.dispose()


def count_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> Callable[[], int]:
    real = getattr(tx, name)
    calls = {"n": 0}

    def wrapper(*args: object, **kw: object) -> Any:
        calls["n"] += 1
        return real(*args, **kw)

    monkeypatch.setattr(tx, name, wrapper)
    return lambda: calls["n"]


def statement_log(engine: Engine) -> list[tuple[int, str]]:
    """(id(driver), statement) for every statement the engine executes (survives dispose)."""
    log: list[tuple[int, str]] = []
    lock = threading.Lock()

    def listener(conn: Any, cursor: Any, statement: str, *args: object) -> None:
        with lock:
            log.append((id(conn.connection.driver_connection), statement))

    event.listen(engine, "before_cursor_execute", listener)
    return log
