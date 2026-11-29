"""Pins the SQLAlchemy 2.1.9 / sqlite3 behaviour the P1 step 4 design relies on (the
accepted pre-implementation probes 1-9, B1-B9). If an upgrade changes any of these, the
transaction layer must be re-reviewed before the upgrade is accepted."""

from __future__ import annotations

import gc
import sqlite3
import weakref
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy
import sqlalchemy.pool.base as pool_base
from sqlalchemy import event
from transaction_support import (
    SteppedBackClock,
    physically_closed,
    queue_engine,
    writer_available,
)


def _events(
    engine: Any, names: tuple[str, ...] = ("checkin", "close", "invalidate")
) -> list[tuple[str, Any]]:
    log: list[tuple[str, Any]] = []
    for n in names:
        event.listen(engine.pool, n, lambda d, *rest, _n=n: log.append((_n, d)))
    return log


def test_versions_are_the_pinned_ones() -> None:
    assert sqlalchemy.__version__ == "2.1.9"


def test_p1_engine_poison_key_is_sticky_and_releases_with_the_engine(db: Path) -> None:
    e = queue_engine(db)
    registry: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary({e: "poison"})
    e.dispose()
    assert e in registry  # pool replacement does not touch an engine-keyed entry
    ref = weakref.ref(e)
    del e
    gc.collect()
    assert ref() is None and len(registry) == 0


def test_p1_a_retained_old_pool_keeps_its_engine_alive(db: Path) -> None:
    """F1: poison records must not hold pool objects."""
    e = queue_engine(db)
    ref = weakref.ref(e)
    old_pool = e.pool
    e.dispose()
    del e
    gc.collect()
    assert ref() is not None
    del old_pool
    gc.collect()
    assert ref() is None


def test_p2_checkin_event_driver_argument(db: Path) -> None:
    e = queue_engine(db)
    log = _events(e)
    with e.connect() as c:
        d1 = c.connection.driver_connection
    c = e.connect()
    c.invalidate()
    c.close()
    assert log == [("checkin", d1), ("invalidate", d1), ("close", d1), ("checkin", None)]
    assert physically_closed(d1)
    e.dispose()


def test_p2_soft_invalidation_returns_the_record_holding_an_open_driver(db: Path) -> None:
    e = queue_engine(db)
    log = _events(e)

    def failing(*_a: object) -> None:
        raise RuntimeError("invalidate event failed")

    c = e.connect()
    driver = c.connection.driver_connection
    event.listen(e.pool, "invalidate", failing)
    with pytest.raises(RuntimeError):
        c.invalidate()
    event.remove(e.pool, "invalidate", failing)
    assert [name for name, _ in log] == ["invalidate", "checkin"] and log[1][1] is driver
    assert not physically_closed(driver)
    c.close()
    e.dispose()


def test_p3_overflow_check_in_onto_a_full_queue_closes_the_driver(db: Path) -> None:
    e = queue_engine(db, pool_size=1, max_overflow=1)
    log = _events(e)
    c1, c2 = e.connect(), e.connect()
    d1, d2 = c1.connection.driver_connection, c2.connection.driver_connection
    c1.close()
    c2.close()
    assert log == [("checkin", d1), ("checkin", d2), ("close", d2)]
    assert physically_closed(d2) and not physically_closed(d1)
    e.dispose()


def test_p4_a_raising_checkin_listener_leaks_the_record(db: Path) -> None:
    e = queue_engine(db)

    def checkin_fails(*_a: object) -> None:
        raise RuntimeError("checkin listener failed")

    c = e.connect()
    driver = c.connection.driver_connection
    event.listen(e.pool, "checkin", checkin_fails)
    with pytest.raises(RuntimeError):
        c.close()
    event.remove(e.pool, "checkin", checkin_fails)
    assert c.closed and e.pool.checkedout() == 1
    del c
    gc.collect()
    assert e.pool.checkedout() == 1 and not physically_closed(driver)  # never returned
    with e.connect() as n:
        assert n.connection.driver_connection is not driver
    driver.close()
    e.dispose()


@pytest.mark.parametrize("rollback_first", [True, False])
def test_p5_detached_close_needs_the_wrapper_transaction_ended(
    db: Path, rollback_first: bool
) -> None:
    e = queue_engine(db)
    log = _events(e)
    c = e.connect()
    fairy = c.connection
    driver = fairy.driver_connection
    c.exec_driver_sql("BEGIN DEFERRED")
    c.exec_driver_sql("SELECT count(*) FROM documents")
    fairy.detach()
    if rollback_first:
        c.rollback()
    driver.close()
    if rollback_first:
        c.close()  # touches no pool
    else:
        with pytest.raises(sqlalchemy.exc.ProgrammingError):
            c.close()
    assert c.closed and log == [] and e.pool.checkedout() == 0
    e.dispose()


def test_p6_sqlite_lock_error_codes(db: Path) -> None:
    holder = sqlite3.connect(db)
    holder.execute("BEGIN EXCLUSIVE")
    reader = sqlite3.connect(db, timeout=0)
    with pytest.raises(sqlite3.OperationalError) as err:
        reader.execute("SELECT count(*) FROM documents")
    assert (err.value.sqlite_errorcode, err.value.sqlite_errorname) == (5, "SQLITE_BUSY")
    holder.rollback()
    holder.close()
    reader.close()
    assert (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) == (5, 6)


def test_p7_recreate_copies_listeners_and_contains_is_unreliable(db: Path) -> None:
    e = queue_engine(db)

    def listener(*_a: object) -> None:
        pass

    event.listen(e.pool, "checkout", listener, insert=True)
    for _ in range(3):
        e.dispose()
        assert sum(fn is listener for fn in e.pool.dispatch.checkout) == 1
    e.dispose()


def test_p8_record_info_persists_and_soft_invalidation_skips_recycle(db: Path) -> None:
    """B1 and B5: the hazard the quarantine marker exists for."""
    e = queue_engine(db)
    c = e.connect()
    info = c.connection.record_info
    info["k"] = 1
    driver = c.connection.driver_connection
    c.exec_driver_sql("BEGIN DEFERRED")
    c.exec_driver_sql("PRAGMA query_only = ON")

    def failing(*_a: object) -> None:
        raise RuntimeError("invalidate event failed")

    event.listen(e.pool, "invalidate", failing)
    mp = pytest.MonkeyPatch()
    mp.setattr(pool_base, "time", SteppedBackClock)
    try:
        with pytest.raises(RuntimeError):
            c.invalidate()
        event.remove(e.pool, "invalidate", failing)
        with e.connect() as n:  # without a guard SQLAlchemy hands the unsafe driver back
            assert n.connection.driver_connection is driver
            assert n.exec_driver_sql("PRAGMA query_only").scalar() == 1
            assert n.connection.record_info is info and info["k"] == 1
    finally:
        mp.undo()
    driver.close()
    e.dispose()


def test_p9_dispose_isolates_but_neither_closes_nor_unlocks(db: Path) -> None:
    e = queue_engine(db)
    old = e.connect()
    driver = old.connection.driver_connection
    old.exec_driver_sql("BEGIN DEFERRED")
    old.exec_driver_sql("SELECT count(*) FROM documents")
    e.dispose()
    assert not physically_closed(driver) and driver.in_transaction
    assert not writer_available(db)  # the outstanding read lock survives disposal
    conns = [e.connect() for _ in range(5)]
    assert all(c.connection.driver_connection is not driver for c in conns)
    for c in conns:
        c.close()
    old.close()  # returns to the abandoned pool, transaction rolled back by its reset
    assert not physically_closed(driver) and not driver.in_transaction and writer_available(db)
    with e.connect() as n:
        assert n.connection.driver_connection is not driver
    e.dispose()
