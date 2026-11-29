"""P1 step 4: registration/dispose races (GR1-GR7), sticky poison and verified recovery
(PZ1-PZ12), and the snapshot/recovery synchronisation protocol. Events and Barriers only."""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine
from transaction_support import (
    assert_pool_safe,
    count_calls,
    fail,
    queue_engine,
    snapshot,
)

import veritas.retrieval.transaction as tx
from veritas.retrieval.contracts import (
    CleanupOutcome,
    CleanupReport,
    ConfigurationError,
    RecoveryError,
    SnapshotCleanupError,
    SnapshotUnavailable,
    UnavailableReason,
)


def _all_ones(pool: Any) -> bool:
    return set(tx._listener_counts(pool).values()) == {1}


def _unguarded_connections(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Captures (strongly, so ids stay unique) every connection closed untouched."""
    captured: list[Any] = []
    real = tx._close_unentered

    def spy(conn: Any) -> Any:
        captured.append(conn)
        return real(conn)

    monkeypatch.setattr(tx, "_close_unentered", spy)
    return captured


def _connection_statements(engine: Engine) -> list[tuple[int, str]]:
    log: list[tuple[int, str]] = []
    lock = threading.Lock()

    def listener(conn: Any, cursor: Any, statement: str, *a: object) -> None:
        with lock:
            log.append((id(conn), statement))

    event.listen(engine, "before_cursor_execute", listener)
    return log


def _poison_unconfirmed(engine: Engine) -> None:
    with pytest.raises(SnapshotCleanupError), tx.read_transaction(engine) as txn:
        txn.connection.invalidate()
    assert engine in tx._POISONED


def _poison_unsafe(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tx, "_restore_pragma", fail("restore failed"))
    monkeypatch.setattr(tx, "_detach", fail("detach failed"))
    monkeypatch.setattr(tx, "_hold", fail("hold failed"))
    with pytest.raises(SnapshotCleanupError) as err:
        snapshot(engine)
    assert err.value.report.outcome is CleanupOutcome.UNSAFE
    monkeypatch.undo()


# ---------------------------------------------------- registration and dispose races


def test_gr1_dispose_racing_listener_registration(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_register = tx._register_guard
    calls = {"n": 0}

    def racing(pool: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            engine.dispose()  # the new pool is created before the guard lands on the old one
        real_register(pool)

    monkeypatch.setattr(tx, "_register_guard", racing)
    unguarded = _unguarded_connections(monkeypatch)
    statements = _connection_statements(engine)
    connects = count_calls(monkeypatch, "_connect")
    txn = snapshot(engine)
    assert txn.guarded_checkout_attempts == 2 and connects() == 2
    assert len(unguarded) == 1
    assert not [s for cid, s in statements if cid == id(unguarded[0])]  # no SQL before verification
    assert _all_ones(engine.pool)


def test_gr2_dispose_between_installation_and_connect_inherits_the_guard(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}
    real_connect = tx._connect

    def racing(e: Engine) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            e.dispose()
        return real_connect(e)

    monkeypatch.setattr(tx, "_connect", racing)
    register = count_calls(monkeypatch, "_register_guard")
    snapshot(engine)  # installs the guard, then (attempt 1) disposes and connects
    assert register() == 1  # the recreated pool inherited it; nothing re-registered
    assert _all_ones(engine.pool)


def test_gr2b_every_attempt_raced_is_exhausted(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_register = tx._register_guard

    def always_racing(pool: Any) -> None:
        engine.dispose()
        real_register(pool)

    monkeypatch.setattr(tx, "_register_guard", always_racing)
    unguarded = _unguarded_connections(monkeypatch)
    statements = _connection_statements(engine)
    with pytest.raises(SnapshotUnavailable) as err:
        snapshot(engine)
    assert err.value.reason is UnavailableReason.NOT_GUARDED_EXHAUSTED and err.value.attempts == 3
    assert err.value.verdicts == ("not_guarded",) * 3 and len(unguarded) == 3
    assert not [s for cid, s in statements if cid in {id(c) for c in unguarded}]
    monkeypatch.undo()
    with engine.connect() as c:  # no quarantine marker was ever armed on those records
        assert tx.QUARANTINE_KEY not in c.connection.record_info


def test_gr3b_duplicate_guard_is_refused_before_connect(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot(engine)
    engine.dispose()  # the guard is copied onto the new pool
    event.listen(engine.pool, "checkout", tx._checkout_guard)  # event.contains() misses the copy
    connects = count_calls(monkeypatch, "_connect")
    with pytest.raises(ConfigurationError, match="duplicate"):
        snapshot(engine)
    assert connects() == 0


def test_gr3c_duplicate_guard_after_registration_is_detected(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot(engine)
    engine.dispose()
    real_connect = tx._connect

    def add_duplicate_then_connect(e: Engine) -> Any:
        event.listen(e.pool, "checkout", tx._checkout_guard)
        return real_connect(e)

    monkeypatch.setattr(tx, "_connect", add_duplicate_then_connect)
    unguarded = _unguarded_connections(monkeypatch)
    statements = _connection_statements(engine)
    with pytest.raises(SnapshotUnavailable) as err:
        snapshot(engine)
    assert err.value.reason is UnavailableReason.DUPLICATE_GUARD and err.value.attempts == 1
    assert not [s for cid, s in statements if cid == id(unguarded[0])]


def test_gr5_concurrent_snapshots_register_each_listener_once(
    db: Path, monkeypatch: pytest.MonkeyPatch, reports: list[CleanupReport]
) -> None:
    e = queue_engine(db)
    register = count_calls(monkeypatch, "_register_guard")
    for round_ in range(2):
        barrier = threading.Barrier(16)
        errors: list[BaseException] = []

        def run(barrier: threading.Barrier = barrier, errors: list[BaseException] = errors) -> None:
            try:
                barrier.wait(10)
                snapshot(e)
            except BaseException as ex:  # pragma: no cover - reported below
                errors.append(ex)

        threads = [threading.Thread(target=run) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert errors == [] and _all_ones(e.pool)
        if round_ == 0:
            e.dispose()
    assert register() == 1
    assert all(r.pool_safe and r.errors == () for r in reports) and len(reports) == 32
    e.dispose()


def test_gr1t_dispose_storm_never_runs_sql_on_an_unguarded_checkout(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    unguarded = _unguarded_connections(monkeypatch)
    statements = _connection_statements(engine)
    stop, started = threading.Event(), threading.Event()

    def storm() -> None:
        started.set()
        while not stop.is_set():
            engine.dispose()

    outcomes: list[str] = []
    thread = threading.Thread(target=storm)
    thread.start()
    assert started.wait(10)
    try:
        for _ in range(60):
            try:
                snapshot(engine)
                outcomes.append("ok")
            except SnapshotUnavailable as e:
                assert e.reason is UnavailableReason.NOT_GUARDED_EXHAUSTED
                outcomes.append("exhausted")
    finally:
        stop.set()
        thread.join(10)
    ids = {id(c) for c in unguarded}
    assert not [s for cid, s in statements if cid in ids]
    assert outcomes.count("ok") > 0
    # Never a duplicate on whatever pool the storm left behind; a next snapshot installs the rest.
    assert max(tx._listener_counts(engine.pool).values()) <= 1
    snapshot(engine)
    assert _all_ones(engine.pool)


# ---------------------------------------------------------- sticky poison, recovery


def test_pz1_engine_dispose_never_clears_poison(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poison_unsafe(engine, monkeypatch)
    for _ in range(3):
        engine.dispose()
        with pytest.raises(SnapshotUnavailable) as err:
            snapshot(engine)
        assert err.value.reason is UnavailableReason.POISONED
        assert err.value.poison is not None and err.value.poison.reason is CleanupOutcome.UNSAFE


def test_pz2_verified_recovery_after_unconfirmed_invalidation(engine: Engine) -> None:
    _poison_unconfirmed(engine)
    engine.dispose()  # a caller's dispose is not recovery
    with pytest.raises(SnapshotUnavailable):
        snapshot(engine)
    report = tx.recover_engine(engine)
    assert report.poison_reason is CleanupOutcome.INVALIDATION_UNCONFIRMED
    assert report.new_pool_isolated is True
    assert report.driver_closure == "unverified" and report.read_lock_release == "unverified"
    assert report.outstanding_old_pool_connections == "unknown"
    assert report.previous_pool_identity != report.new_pool_identity
    assert "pool replaced" in report.checks
    snapshot(engine)
    assert_pool_safe(engine)


def test_pz2b_recovery_after_unsafe_with_a_closed_driver(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poison_unsafe(engine, monkeypatch)
    report = tx.recover_engine(engine)
    assert report.driver_closure == "verified" and report.read_lock_release == "verified"
    snapshot(engine)


def test_pz3_failed_recovery_keeps_the_poison(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poison_unconfirmed(engine)
    monkeypatch.setattr(tx, "_ensure_listeners", fail("listener verification failed"))
    with pytest.raises(SnapshotUnavailable, match="recovery verification failed") as err:
        tx.recover_engine(engine)
    assert err.value.reason is UnavailableReason.POISONED and engine in tx._POISONED
    monkeypatch.undo()
    tx.recover_engine(engine)
    snapshot(engine)


def test_pz4_poison_is_per_engine_and_holds_no_engine_alive(db: Path) -> None:
    import weakref

    poisoned, healthy = queue_engine(db), queue_engine(db)
    _poison_unconfirmed(poisoned)
    snapshot(healthy)  # a second engine on the same file is unaffected
    ref = weakref.ref(poisoned)
    poisoned.dispose()
    del poisoned
    gc.collect()
    assert ref() is None and len(tx._POISONED) == 0  # identity-only PoisonRecord (F1)
    healthy.dispose()


def test_pz6_recovering_a_healthy_engine_is_refused(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposals = count_calls(monkeypatch, "_recovery_dispose")
    with pytest.raises(RecoveryError, match="not poisoned"):
        tx.recover_engine(engine)
    assert disposals() == 0


def _paused_recovery(monkeypatch: pytest.MonkeyPatch, timeline: list[str]) -> tuple[Any, Any]:
    inside, release = threading.Event(), threading.Event()
    real = tx._recovery_dispose

    def paused(e: Engine) -> None:
        timeline.append("recovery:dispose-start")
        inside.set()
        assert release.wait(10)
        real(e)
        timeline.append("recovery:dispose-done")

    monkeypatch.setattr(tx, "_recovery_dispose", paused)
    return inside, release


def test_pz7_concurrent_recovery_is_refused(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poison_unconfirmed(engine)
    inside, release = _paused_recovery(monkeypatch, [])
    result: dict[str, Any] = {}
    first = threading.Thread(target=lambda: result.setdefault("report", tx.recover_engine(engine)))
    first.start()
    assert inside.wait(10)
    with pytest.raises(RecoveryError, match="in progress"):
        tx.recover_engine(engine)
    release.set()
    first.join(10)
    assert result["report"].new_pool_isolated and engine not in tx._POISONED


class _ActiveSnapshot:
    """A snapshot held open in its own thread: registered (active) until ``go`` is set,
    then it runs ``action`` on its connection and exits through the real cleanup."""

    def __init__(self, engine: Engine, action: Any = None) -> None:
        self.inside, self.go, self.done = threading.Event(), threading.Event(), threading.Event()
        self.result: dict[str, Any] = {}
        self.timeline: list[str] = []

        def run() -> None:
            try:
                with tx.read_transaction(engine) as txn:
                    self.result["driver"] = txn.connection.connection.dbapi_connection
                    self.inside.set()
                    assert self.go.wait(10)
                    if action is not None:
                        action(txn)
                self.result["cleanup"] = txn.cleanup
            except BaseException as e:
                self.result["error"] = e
            finally:
                self.timeline.append("snapshot:exited")
                self.done.set()

        self.thread = threading.Thread(target=run, name="active-snapshot")
        self.thread.start()
        assert self.inside.wait(10)

    def finish(self) -> None:
        self.go.set()
        self.thread.join(10)
        assert not self.thread.is_alive()


def _recovery_in_thread(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """Starts recover_engine() in a thread and returns once it is waiting for active
    snapshots (the _recovery_waiting seam), plus the result holder."""
    waiting = threading.Event()
    monkeypatch.setattr(tx, "_recovery_waiting", lambda e, active: waiting.set())
    result: dict[str, Any] = {}

    def recover() -> None:
        try:
            result["report"] = tx.recover_engine(engine)
        except BaseException as e:
            result["error"] = e

    thread = threading.Thread(target=recover, name="recovery")
    thread.start()
    assert waiting.wait(10)
    return thread, result


def test_pz8_active_snapshot_poisoning_during_recovery_is_never_cleared(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A poisons; recovery starts and waits; the already-active snapshot B then hits a
    genuine cleanup failure (outside invalidation) and publishes a second poison. Recovery
    must neither replace the pool nor clear either poison, nor report success."""
    disposals = count_calls(monkeypatch, "_recovery_dispose")
    b = _ActiveSnapshot(engine, action=lambda txn: txn.connection.invalidate())
    _poison_unconfirmed(engine)  # snapshot A, on this thread
    (first,) = tx._POISONED[engine]
    pool_before = engine.pool
    thread, result = _recovery_in_thread(engine, monkeypatch)
    assert "report" not in result and "error" not in result  # paused: B is still active
    b.finish()
    thread.join(10)
    assert not thread.is_alive()
    b_error = b.result["error"]
    assert isinstance(b_error, SnapshotCleanupError)
    assert b_error.report.outcome is CleanupOutcome.INVALIDATION_UNCONFIRMED
    err = result["error"]
    assert "report" not in result
    assert isinstance(err, SnapshotUnavailable) and err.reason is UnavailableReason.POISONED
    assert "poisoned again" in str(err)
    assert disposals() == 0 and engine.pool is pool_before  # pool never replaced
    records = tx._POISONED[engine]
    assert records[0] is first and len(records) == 2  # both events kept, in order
    assert records[1].driver_identity == b_error.report.driver_identity != first.driver_identity
    assert err.poison is records[1]
    assert not tx._gate(engine).recovering and tx._gate(engine).active == 0
    with pytest.raises(SnapshotUnavailable) as again:
        snapshot(engine)
    assert again.value.reason is UnavailableReason.POISONED
    monkeypatch.undo()
    report = tx.recover_engine(engine)  # a later recovery clears both, explicitly
    assert report.poisons_cleared == tuple(records)
    assert report.driver_closure == "unverified" and report.read_lock_release == "unverified"
    assert engine not in tx._POISONED
    snapshot(engine)
    assert_pool_safe(engine)


def test_pz9_recovery_waits_for_an_active_clean_snapshot(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeline: list[str] = []
    b = _ActiveSnapshot(engine)
    b.timeline = timeline
    _poison_unconfirmed(engine)
    inside, release = _paused_recovery(monkeypatch, timeline)
    release.set()  # record dispose ordering only; never block it
    thread, result = _recovery_in_thread(engine, monkeypatch)
    assert not inside.is_set()  # nothing replaced while B is active
    b.finish()
    thread.join(10)
    assert not thread.is_alive()
    assert b.result["cleanup"].outcome is CleanupOutcome.RELEASED
    assert timeline.index("snapshot:exited") < timeline.index("recovery:dispose-start")
    assert len(result["report"].poisons_cleared) == 1 and engine not in tx._POISONED
    snapshot(engine)


def test_pz10_recovery_from_inside_an_own_snapshot_is_refused_and_nested_is_poisoned(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposals = count_calls(monkeypatch, "_recovery_dispose")
    with tx.read_transaction(engine):
        _poison_unconfirmed(engine)  # a nested snapshot on this thread poisons the engine
        with pytest.raises(RecoveryError, match="inside one of its own snapshots"):
            tx.recover_engine(engine)
        with pytest.raises(SnapshotUnavailable) as err:  # reentrant: refused, never waits
            snapshot(engine)
        assert err.value.reason is UnavailableReason.POISONED
    assert disposals() == 0 and not tx._gate(engine).recovering
    tx.recover_engine(engine)
    snapshot(engine)


def test_pz11_nested_snapshot_during_pending_recovery_is_poisoned_without_deadlock(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested: dict[str, BaseException] = {}

    def open_nested(txn: Any) -> None:
        try:
            snapshot(engine)
        except BaseException as e:
            nested["error"] = e

    b = _ActiveSnapshot(engine, action=open_nested)
    _poison_unconfirmed(engine)
    thread, result = _recovery_in_thread(engine, monkeypatch)
    b.finish()  # would hang (bounded join fails) if the nested snapshot waited
    thread.join(10)
    assert not thread.is_alive()
    err = nested["error"]
    assert isinstance(err, SnapshotUnavailable) and err.reason is UnavailableReason.POISONED
    assert b.result["cleanup"].outcome is CleanupOutcome.RELEASED
    assert result["report"].new_pool_isolated and engine not in tx._POISONED


def test_pz12_recovery_timeout_keeps_the_poison_and_unblocks(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    disposals = count_calls(monkeypatch, "_recovery_dispose")
    b = _ActiveSnapshot(engine)
    _poison_unconfirmed(engine)
    with pytest.raises(RecoveryError, match="timed out waiting for 1 active"):
        tx.recover_engine(engine, timeout=0.05)
    gate = tx._gate(engine)
    assert disposals() == 0 and not gate.recovering and len(tx._POISONED[engine]) == 1
    b.finish()
    assert b.result["cleanup"].outcome is CleanupOutcome.RELEASED
    tx.recover_engine(engine, timeout=10)
    snapshot(engine)


# --------------------------------------------- snapshot/recovery synchronisation protocol


def _sync_scenario(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, *, recovery_fails: bool
) -> tuple[list[str], dict[str, Any]]:
    _poison_unconfirmed(engine)
    lock = threading.Lock()
    timeline: list[str] = []

    def note(entry: str) -> None:
        with lock:
            timeline.append(entry)

    event.listen(
        engine.pool, "checkout", lambda d, r, p: note("pool:checkout")
    )  # copied on dispose
    inside, release = _paused_recovery(monkeypatch, timeline)
    if recovery_fails:
        real_dispose = tx._recovery_dispose

        def dispose_then_break(e: Engine) -> None:
            real_dispose(e)
            monkeypatch.setattr(tx, "_ensure_listeners", fail("verification failed"))

        monkeypatch.setattr(tx, "_recovery_dispose", dispose_then_break)
    waiting = threading.Event()

    def gate_waiting(e: Engine) -> None:
        note("snapshot:waiting")
        waiting.set()

    monkeypatch.setattr(tx, "_gate_waiting", gate_waiting)
    result: dict[str, Any] = {}

    def recover() -> None:
        try:
            result["report"] = tx.recover_engine(engine)
        except BaseException as e:
            result["recovery_error"] = e

    def run_snapshot() -> None:
        try:
            result["txn"] = snapshot(engine)
            note("snapshot:done")
        except BaseException as e:
            result["snapshot_error"] = e

    rt = threading.Thread(target=recover, name="recovery")
    rt.start()
    assert inside.wait(10)  # recovery is replacing the pool now
    st = threading.Thread(target=run_snapshot, name="snapshot")
    st.start()
    assert waiting.wait(10)  # the snapshot is blocked at the gate...
    with lock:
        assert "pool:checkout" not in timeline  # ...without having acquired anything
    release.set()
    rt.join(10)
    st.join(10)
    assert not rt.is_alive() and not st.is_alive()
    return timeline, result


def test_snapshot_waits_for_recovery_and_acquires_only_from_the_new_pool(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeline, result = _sync_scenario(engine, monkeypatch, recovery_fails=False)
    assert "report" in result and "txn" in result
    assert result["txn"].cleanup.outcome is CleanupOutcome.RELEASED
    first_checkout = timeline.index("pool:checkout")
    assert (
        timeline.index("snapshot:waiting")
        < timeline.index("recovery:dispose-done")
        < first_checkout
    )
    assert timeline.count("pool:checkout") >= 1 and timeline[-1] == "snapshot:done"


def test_snapshot_waiting_on_a_failed_recovery_sees_the_poison(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeline, result = _sync_scenario(engine, monkeypatch, recovery_fails=True)
    assert isinstance(result["recovery_error"], SnapshotUnavailable)
    err = result["snapshot_error"]
    assert isinstance(err, SnapshotUnavailable) and err.reason is UnavailableReason.POISONED
    assert "pool:checkout" not in timeline  # never acquired from either pool
    assert engine in tx._POISONED


# ------------------------------------------- registration lifetime on every exit path


def _gate_is_idle(engine: Engine) -> bool:
    gate = tx._gate(engine)
    return gate.active == 0 and gate.snapshots == {} and not gate.recovering


@pytest.mark.parametrize("kind", [ValueError, KeyboardInterrupt, SystemExit])
def test_reg1_body_exception_of_any_kind_unregisters(engine: Engine, kind: type) -> None:
    with pytest.raises(kind), tx.read_transaction(engine):
        assert tx._gate(engine).active == 1
        raise kind("body")
    assert _gate_is_idle(engine)


@pytest.mark.parametrize("kind", [OSError, KeyboardInterrupt])
def test_reg2_failed_acquisition_unregisters(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, kind: type[BaseException]
) -> None:
    monkeypatch.setattr(tx, "_connect", fail("connect failed", kind))
    with pytest.raises((SnapshotUnavailable, KeyboardInterrupt)):
        snapshot(engine)
    assert _gate_is_idle(engine)


def test_reg3_marker_and_setup_failures_unregister(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tx, "_arm_marker", fail("arm failed", KeyboardInterrupt))
    with pytest.raises(SnapshotUnavailable):
        snapshot(engine)
    assert _gate_is_idle(engine)
    monkeypatch.undo()
    monkeypatch.setattr(tx, "_check_schema", fail("schema failed"))
    with pytest.raises(OSError):
        snapshot(engine)
    assert _gate_is_idle(engine)


def test_reg4_interrupt_while_waiting_at_the_gate_never_registers(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _ActiveSnapshot(engine)
    _poison_unconfirmed(engine)
    thread, result = _recovery_in_thread(engine, monkeypatch)
    monkeypatch.setattr(tx, "_gate_waiting", fail("interrupted", KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        snapshot(engine)
    assert tx._gate(engine).active == 1  # only B
    b.finish()
    thread.join(10)
    assert not thread.is_alive() and "report" in result
    assert _gate_is_idle(engine)


def test_reg5_snapshot_closed_on_another_thread_unregisters_its_own_entry(
    engine: Engine,
) -> None:
    cm = tx.read_transaction(engine)
    cm.__enter__()
    assert tx._gate(engine).active == 1 and tx._gate(engine).active_in(threading.get_ident())
    closer = threading.Thread(target=lambda: cm.__exit__(None, None, None))
    closer.start()
    closer.join(10)
    assert not closer.is_alive() and _gate_is_idle(engine)


# ----------------------------------------------- raised errors retain no pool objects


def _frames_hold(err: BaseException, kinds: tuple[type, ...]) -> list[str]:
    bad = []
    for e in tx._exception_chain(err):
        tb = e.__traceback__
        while tb is not None:
            if "/tests/" not in tb.tb_frame.f_code.co_filename:
                bad += [
                    f"{tb.tb_frame.f_code.co_name}.{name}"
                    for name, value in tb.tb_frame.f_locals.items()
                    if isinstance(value, kinds)
                ]
            tb = tb.tb_next
    return bad


def _pool_objects() -> tuple[type, ...]:
    import sqlite3

    from sqlalchemy.pool import ConnectionPoolEntry, Pool, PoolProxiedConnection

    return (
        sqlite3.Connection,
        PoolProxiedConnection,
        ConnectionPoolEntry,
        Pool,
        tx.QuarantineMarker,
        tx._Snapshot,
    )


def test_ret1_raised_cleanup_and_setup_errors_hold_no_driver(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SnapshotCleanupError) as cleanup_err, tx.read_transaction(engine) as txn:
        txn.connection.invalidate()
    assert _frames_hold(cleanup_err.value, _pool_objects()) == []
    tx.recover_engine(engine)
    monkeypatch.setattr(tx, "_check_schema", fail("schema failed"))
    with pytest.raises(OSError) as setup_err:
        snapshot(engine)
    assert _frames_hold(setup_err.value, _pool_objects()) == []
    monkeypatch.setattr(tx, "_arm_marker", fail("arm failed"))
    with pytest.raises(SnapshotUnavailable) as arm_err:
        snapshot(engine)
    assert _frames_hold(arm_err.value, _pool_objects()) == []


def test_ret2_failed_recovery_error_holds_no_pool(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poison_unconfirmed(engine)
    monkeypatch.setattr(tx, "_ensure_listeners", fail("listener verification failed"))
    with pytest.raises(SnapshotUnavailable) as err:
        tx.recover_engine(engine)
    assert _frames_hold(err.value, _pool_objects()) == []
    assert len(tx._POISONED[engine]) == 1 and _gate_is_idle(engine)
