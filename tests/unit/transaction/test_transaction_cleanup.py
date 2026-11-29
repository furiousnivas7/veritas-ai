"""P1 step 4: the cleanup state machine (detach -> hold -> UNSAFE, evidence-based release)."""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.pool import QueuePool
from transaction_support import (
    ORIGINAL_BUSY_MS,
    assert_pool_safe,
    fail,
    fail_once,
    frames_hold_pool_objects,
    guard_rejections,
    physically_closed,
    queue_engine,
    snapshot,
    writer_available,
)

import veritas.retrieval.transaction as tx
from veritas.retrieval.contracts import (
    OWNER_STATES,
    CleanupOutcome,
    CleanupReport,
    CleanupStateMismatch,
    DriverOwner,
    DriverState,
    Mitigation,
    PoolSafetyBasis,
    SnapshotCleanupError,
    SnapshotUnavailable,
    UnavailableReason,
)


def _restore_fails(monkeypatch: pytest.MonkeyPatch, name: str = "query_only") -> None:
    real = tx._restore_pragma

    def restore(conn: Any, pragma: str, saved: Any) -> None:
        if pragma == name:
            raise OSError("restore failed")
        real(conn, pragma, saved)

    monkeypatch.setattr(tx, "_restore_pragma", restore)


def _run(engine: Engine, used: list[Any]) -> SnapshotCleanupError:
    with pytest.raises(SnapshotCleanupError) as err:
        snapshot(engine, used)
    return err.value


# ------------------------------------------------------------------- quarantine paths


@pytest.mark.parametrize("broken", ["query_only", "busy_timeout"])
def test_restore_failure_detaches_and_closes_the_driver(
    engine: Engine, db: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    _restore_fails(monkeypatch, broken)
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.DETACHED and r.pool_safe
    assert (
        r.pool_safety_basis is PoolSafetyBasis.RECORD_CLEARED
        and r.driver_owner is DriverOwner.CLEANUP
    )
    assert (
        r.driver_closed is True
        and r.driver_state is DriverState.CLOSED
        and r.closed_by == "cleanup"
    )
    assert r.marker == "armed" and r.orphaned_driver is None
    assert [type(e) for e in r.errors] == [OSError, CleanupStateMismatch]
    expected = 1 if broken == "query_only" else tx.BUSY_TIMEOUT_MS
    original = 0 if broken == "query_only" else ORIGINAL_BUSY_MS
    assert r.error_descriptions[1].endswith(f"{broken} is {expected}, expected {original}")
    assert physically_closed(used[0]) and writer_available(db)
    monkeypatch.undo()
    assert_pool_safe(engine, unsafe=used[0])


def test_rollback_failure_is_detected_and_quarantined(
    engine: Engine, db: Path, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport]
) -> None:
    """Rollback only runs when the body failed before COMMIT; then it must succeed."""
    monkeypatch.setattr(tx, "_rollback", fail("rollback failed"))
    used: list[Any] = []
    with pytest.raises(ValueError, match="body"):
        snapshot(engine, used, fail_body=ValueError("body"))
    (r,) = reports
    assert r.outcome is CleanupOutcome.DETACHED
    assert r.pre_release.transaction_open is True and r.snapshot_transaction_open is False
    assert "transaction still open" in r.error_descriptions[-1]
    assert physically_closed(used[0]) and writer_available(db)


def test_detached_cleanup_order(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """D3 -> D4 -> D5 -> D6 -> D7: the wrapper is settled only after the physical probes."""
    _restore_fails(monkeypatch)
    order: list[str] = []
    for name in ("_end_wrapper_transaction", "_probe", "_close_driver", "_close"):
        real = getattr(tx, name)

        def wrapper(*args: Any, _real: Any = real, _name: str = name) -> Any:
            order.append(_name)
            return _real(*args)

        monkeypatch.setattr(tx, name, wrapper)
    _run(engine, [])
    assert order == ["_end_wrapper_transaction", "_probe", "_close_driver", "_probe", "_close"]


def test_detached_driver_closed_by_the_pools_detached_close(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DT2: our close fails; the wrapper settle closes it through the pool's detached path."""
    _restore_fails(monkeypatch)
    monkeypatch.setattr(tx, "_close_driver", fail("driver close failed"))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.DETACHED and r.driver_closed is True
    assert r.closed_by == "pool_detached_close" and physically_closed(used[0])


def test_detached_driver_that_cannot_be_closed_is_an_identified_orphan(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DT3 / S13: pool-safe, not closed, identity preserved."""
    _restore_fails(monkeypatch)
    monkeypatch.setattr(tx, "_close_driver", fail("driver close failed"))
    monkeypatch.setattr(engine.dialect, "do_close", fail("pool close failed"))
    monkeypatch.setattr(engine.dialect, "do_terminate", fail("pool close failed"))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.DETACHED and r.pool_safe is True
    assert r.driver_closed is False and r.driver_state is DriverState.OPEN_ORPHAN
    assert r.orphaned_driver == r.driver_identity == tx._identity(used[0])
    assert r.snapshot_transaction_open is False
    monkeypatch.undo()
    used[0].close()
    assert_pool_safe(engine, unsafe=used[0])


def test_detached_wrapper_settle_failure_keeps_the_established_facts(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DT4"""
    _restore_fails(monkeypatch)
    monkeypatch.setattr(tx, "_close", fail("settle failed"))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.DETACHED and r.driver_closed is True
    assert r.closed_by == "cleanup" and "settle failed" in r.error_descriptions[-1]


def test_detach_with_unexpected_ownership_is_never_touched(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DT5: D2 fails -> INVALIDATION_UNCONFIRMED with no DBAPI access."""
    _restore_fails(monkeypatch)
    real_detach = tx._detach

    def detach_and_lose(fairy: Any) -> None:
        real_detach(fairy)
        fairy.dbapi_connection = None  # simulates an ownership state cleanup did not expect

    probes: list[object] = []
    monkeypatch.setattr(tx, "_detach", detach_and_lose)
    monkeypatch.setattr(tx, "_probe", lambda d: probes.append(d))
    monkeypatch.setattr(tx, "_close_driver", lambda d: probes.append(d))
    r = _run(engine, []).report
    assert r.outcome is CleanupOutcome.INVALIDATION_UNCONFIRMED and r.pool_safe is False
    assert probes == []


def test_detach_failure_holds_the_record(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """HELD: never returned, wrapper never closed, driver closed, engine still usable."""
    _restore_fails(monkeypatch)
    monkeypatch.setattr(tx, "_detach", fail("detach failed"))
    closes: list[object] = []
    real_close = tx._close
    monkeypatch.setattr(tx, "_close", lambda c: (closes.append(c), real_close(c)))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.HELD and r.pool_safe
    assert r.driver_owner is DriverOwner.CHECKED_OUT_HELD and r.driver_closed is True
    assert r.slot_may_leak and closes == [] and len(tx._HELD) == 1
    monkeypatch.undo()
    snapshot(engine)  # not poisoned
    assert_pool_safe(engine, unsafe=used[0])


def test_unsafe_when_the_record_cannot_be_held(
    engine: Engine, db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _restore_fails(monkeypatch)
    monkeypatch.setattr(tx, "_detach", fail("detach failed"))
    monkeypatch.setattr(tx, "_hold", fail("hold failed"))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.UNSAFE and r.pool_safe is False
    assert r.driver_owner is DriverOwner.CHECKED_OUT_UNHELD and r.driver_closed is True
    # owner and state agree: verified closure of an un-held, checked-out driver
    assert r.driver_state is DriverState.CLOSED and r.closed_by == "cleanup"
    assert r.driver_state in OWNER_STATES[r.driver_owner]
    assert physically_closed(used[0]) and writer_available(db)
    assert "recover the engine" in r.summary()
    (record,) = tx._POISONED[engine]
    assert record.reason is CleanupOutcome.UNSAFE and record.driver_closure == "verified"
    assert record.driver_identity == r.driver_identity
    monkeypatch.undo()
    with pytest.raises(SnapshotUnavailable) as err:
        snapshot(engine)
    assert err.value.reason is UnavailableReason.POISONED


@pytest.mark.parametrize(
    ("seam", "state", "closed"),
    [
        ("_close_driver", DriverState.OPEN_UNHELD, False),
        ("_probe", DriverState.UNKNOWN_UNHELD, None),
    ],
)
def test_unsafe_driver_state_agrees_with_the_unheld_owner(
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    seam: str,
    state: DriverState,
    closed: bool | None,
) -> None:
    _restore_fails(monkeypatch)
    monkeypatch.setattr(tx, "_detach", fail("detach failed"))
    monkeypatch.setattr(tx, "_hold", fail("hold failed"))
    monkeypatch.setattr(tx, seam, fail(f"{seam} failed"))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.UNSAFE
    assert r.driver_owner is DriverOwner.CHECKED_OUT_UNHELD
    assert r.driver_state is state and r.driver_closed is closed and r.closed_by is None
    (record,) = tx._POISONED[engine]
    assert record.driver_closure == "unverified"  # closure never claimed without a probe
    monkeypatch.undo()
    # With a failing probe the close did run, but the report stays conservative (unknown).
    assert physically_closed(used[0]) is (seam == "_probe")
    used[0].close()


@pytest.mark.parametrize(
    ("owner", "state"),
    [
        (DriverOwner.CHECKED_OUT_UNHELD, DriverState.OPEN_HELD),
        (DriverOwner.CHECKED_OUT_UNHELD, DriverState.UNKNOWN_HELD),
        (DriverOwner.CHECKED_OUT_HELD, DriverState.OPEN_UNHELD),
        (DriverOwner.CLEANUP, DriverState.OPEN_HELD),
        (DriverOwner.POOL, DriverState.CLOSED),
    ],
)
def test_cleanup_report_rejects_an_owner_state_contradiction(
    engine: Engine, reports: list[CleanupReport], owner: DriverOwner, state: DriverState
) -> None:
    snapshot(engine)
    with pytest.raises(ValueError, match="driver_state"):
        dataclasses.replace(reports[0], driver_owner=owner, driver_state=state)


def test_outside_invalidation_is_unconfirmed_and_never_observed(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport]
) -> None:
    touched: list[str] = []
    for name in ("_probe", "_close_driver", "_rollback", "_restore_pragma", "_detach"):
        monkeypatch.setattr(tx, name, lambda *a, _n=name: touched.append(_n))
    with pytest.raises(SnapshotCleanupError) as err, tx.read_transaction(engine) as txn:
        txn.connection.invalidate()
    r = err.value.report
    assert touched == []
    assert r.outcome is CleanupOutcome.INVALIDATION_UNCONFIRMED and r.pool_safe is False
    assert r.pool_safety_basis is PoolSafetyBasis.NONE and r.driver_owner is DriverOwner.UNKNOWN
    assert r.driver_state is DriverState.NOT_OBSERVED and r.driver_closed is None
    assert r.marker == "armed" and r.mitigation is Mitigation.IDLE_RECORDS_CLOSED
    assert engine in tx._POISONED


# ---------------------------------------------------------- evidence-based release


def test_overflow_check_in_is_released_by_pool(db: Path, reports: list[CleanupReport]) -> None:
    """RE2: a full queue makes the pool close the driver (close evidence)."""
    e = queue_engine(db, pool_size=1, max_overflow=1)
    first = e.connect()
    used: list[Any] = []
    with tx.read_transaction(e) as txn:
        used.append(txn.connection.connection.driver_connection)
        first.close()  # the queue is now full
    (r,) = reports
    assert r.outcome is CleanupOutcome.RELEASED_BY_POOL and r.pool_safe
    assert r.release_evidence == ("checkin", "close") and r.driver_owner is DriverOwner.CLEANUP
    assert r.driver_closed is True and physically_closed(used[0]) and r.errors == ()
    e.dispose()


def test_reset_failure_inside_close_is_released_by_pool(
    engine: Engine, reports: list[CleanupReport]
) -> None:
    """RE3: SQLAlchemy invalidates and closes; close() returns normally."""

    def reset_fails(*_a: object) -> None:
        raise RuntimeError("reset failed")

    event.listen(engine.pool, "reset", reset_fails)
    used: list[Any] = []
    try:
        snapshot(engine, used)
    finally:
        event.remove(engine.pool, "reset", reset_fails)
    (r,) = reports
    assert r.outcome is CleanupOutcome.RELEASED_BY_POOL and "close" in r.release_evidence
    assert physically_closed(used[0])


def test_close_that_raises_after_taking_effect_is_unconfirmed(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RE4: never RELEASED_BY_POOL from wrapper state; the marker is re-armed."""
    real_close = tx._close

    def close_then_fail(conn: Any) -> None:
        real_close(conn)
        raise OSError("close raised after check-in")

    monkeypatch.setattr(tx, "_close", close_then_fail)
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.CHECKIN_UNCONFIRMED and r.checkin_confirmed is False
    assert r.release_evidence == ("checkin",) and r.marker == "re_armed" and r.slot_may_leak
    assert r.driver_owner is DriverOwner.UNKNOWN and r.driver_state is DriverState.NOT_OBSERVED
    assert "earlier checkouts not prevented" in r.summary()
    monkeypatch.undo()
    rejected = guard_rejections(engine)
    with engine.connect() as c:  # the re-armed marker forces a fresh driver
        assert c.connection.driver_connection is not used[0]
    assert len(rejected) == 1


def test_failing_checkin_listener_leaks_the_slot_and_is_unconfirmed(
    engine: Engine, reports: list[CleanupReport]
) -> None:
    """RE5: the wrapper is closed, the record is never returned."""

    def checkin_fails(*_a: object) -> None:
        raise RuntimeError("checkin listener failed")

    event.listen(engine.pool, "checkin", checkin_fails)
    try:
        with pytest.raises(SnapshotCleanupError) as err:
            snapshot(engine)
    finally:
        event.remove(engine.pool, "checkin", checkin_fails)
    r = err.value.report
    assert r.outcome is CleanupOutcome.CHECKIN_UNCONFIRMED and r.slot_may_leak
    assert r.marker == "re_armed" and engine.pool.checkedout() == 1


def test_missing_evidence_is_never_released(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RE6: a failing evidence recorder never breaks the pool; no evidence -> unconfirmed."""
    monkeypatch.setattr(tx, "_record_evidence", fail("recorder failed"))
    r = _run(engine, []).report
    assert r.outcome is CleanupOutcome.CHECKIN_UNCONFIRMED and r.release_evidence == ()


def test_close_evidence_with_a_raised_close_is_unconfirmed(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RE7"""
    real_close = tx._close

    def close_then_fail(conn: Any) -> None:
        real_close(conn)
        raise OSError("close raised")

    def reset_fails(*_a: object) -> None:
        raise RuntimeError("reset failed")

    monkeypatch.setattr(tx, "_close", close_then_fail)
    event.listen(engine.pool, "reset", reset_fails)
    try:
        r = _run(engine, []).report
    finally:
        event.remove(engine.pool, "reset", reset_fails)
    assert "close" in r.release_evidence and r.outcome is CleanupOutcome.CHECKIN_UNCONFIRMED


def test_reproduced_rearm_race(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RE8 (probe 8): another thread checks the driver out and in again before the release
    attempt finishes. The report is CHECKIN_UNCONFIRMED; the marker did not (and is not
    claimed to) prevent that checkout; the worker got a verified-clean driver; the
    worker's check-in does not appear in the release evidence."""
    e = queue_engine(db, pool_size=1, max_overflow=0, pool_timeout=10)
    has_it, returned = threading.Event(), threading.Event()
    seen: dict[str, Any] = {}

    def worker() -> None:
        with e.connect() as c:
            seen["driver"] = c.connection.driver_connection
            seen["query_only"] = c.exec_driver_sql("PRAGMA query_only").scalar()
            seen["busy"] = c.exec_driver_sql("PRAGMA busy_timeout").scalar()
            has_it.set()
        returned.set()

    real_close = tx._close

    def close_wait_fail(conn: Any) -> None:
        real_close(conn)
        assert has_it.wait(10) and returned.wait(10)
        raise OSError("close raised after check-in")

    monkeypatch.setattr(tx, "_close", close_wait_fail)
    used: list[Any] = []
    thread = threading.Thread(target=worker, name="worker")
    with pytest.raises(SnapshotCleanupError) as err:
        with tx.read_transaction(e) as txn:
            used.append(txn.connection.connection.driver_connection)
            thread.start()
    thread.join(10)
    r = err.value.report
    assert seen["driver"] is used[0]  # the intervening checkout happened
    assert (seen["query_only"], seen["busy"]) == (0, ORIGINAL_BUSY_MS)  # and was clean
    assert r.outcome is CleanupOutcome.CHECKIN_UNCONFIRMED and r.pool_safe is True
    assert r.release_evidence == ("checkin",)  # the worker's own check-in is excluded
    assert r.marker == "re_armed" and "earlier checkouts not prevented" in r.summary()
    e.dispose()


def test_evidence_is_scoped_to_one_release_attempt(
    engine: Engine, reports: list[CleanupReport]
) -> None:
    """RE9: later check-ins of the same driver never reach an earlier report."""
    used: list[Any] = []
    snapshot(engine, used)
    for _ in range(3):
        with engine.connect() as c:
            assert c.connection.driver_connection is used[0]
    snapshot(engine, used)
    assert [r.release_evidence for r in reports] == [("checkin",), ("checkin",)]
    assert tx._OBSERVATIONS == []


# ------------------------------------------------- primary exceptions and reporting


def test_primary_exception_keeps_identity_and_gets_cleanup_notes(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _restore_fails(monkeypatch)
    boom = ValueError("body failed")
    with pytest.raises(ValueError) as err:
        snapshot(engine, fail_body=boom)
    assert err.value is boom
    notes = err.value.__notes__
    assert notes[-1].startswith("snapshot cleanup: outcome=detached")
    assert any("restore failed" in n for n in notes[:-1])


def test_cleanup_keyboard_interrupt_is_reraised_as_itself(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tx._restore_pragma

    def interrupted(conn: Any, pragma: str, saved: Any) -> None:
        if pragma == "query_only":
            raise KeyboardInterrupt
        real(conn, pragma, saved)

    monkeypatch.setattr(tx, "_restore_pragma", interrupted)
    used: list[Any] = []
    with pytest.raises(KeyboardInterrupt) as err:
        snapshot(engine, used)
    assert err.value.__notes__[-1].startswith("snapshot cleanup: outcome=detached")
    assert physically_closed(used[0])


def test_report_errors_retain_no_pool_objects(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: frames of stored cleanup errors are cleared."""
    _restore_fails(monkeypatch)
    r = _run(engine, []).report
    assert r.errors and all(frames_hold_pool_objects(e) == [] for e in r.errors)


def test_released_report_is_built_from_pre_release_verification_only(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport]
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(tx, "_probe", lambda d: calls.append("probe"))
    monkeypatch.setattr(tx, "_close_driver", lambda d: calls.append("close_driver"))
    snapshot(engine)
    (r,) = reports
    assert r.outcome is CleanupOutcome.RELEASED and calls == []
    assert r.snapshot_transaction_open is False and r.pre_release.verified_clean


def test_close_that_never_took_effect_is_still_owned(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S11: _close failed without effect -> quarantine (detach), marker re-armed."""
    monkeypatch.setattr(tx, "_close", fail_once("close failed", tx._close))
    used: list[Any] = []
    r = _run(engine, used).report
    assert r.outcome is CleanupOutcome.DETACHED and r.marker == "re_armed"
    assert physically_closed(used[0])


def test_untouched_entry_connection_close_failure_is_reported(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PC1: a NOT_GUARDED checkout whose close fails; nothing ran on it."""
    e = create_engine(f"sqlite:///{db}", poolclass=QueuePool)
    monkeypatch.setattr(tx, "_guard_verdict", lambda fairy: tx.GuardVerdict.DUPLICATE)
    real = tx._close_unentered

    def close_fails(conn: Any) -> BaseException | None:
        real(conn)
        return OSError("close failed")

    monkeypatch.setattr(tx, "_close_unentered", close_fails)
    with pytest.raises(SnapshotUnavailable) as err:
        snapshot(e)
    assert err.value.reason is UnavailableReason.DUPLICATE_GUARD
    assert any("close failed" in n for n in err.value.__notes__)
    e.dispose()
