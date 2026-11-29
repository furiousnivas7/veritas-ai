"""Guarded, read-only SQLite transactions for corpus snapshots (ADR-003, P1 step 4).

``read_transaction(engine)`` yields a connection that is

* checked out from an exact ``QueuePool`` and proven to have passed exactly one VERITAS
  checkout guard during this checkout;
* marked in its pool record (``record_info[QUARANTINE_KEY]``) with a strong reference to
  its DBAPI driver, so the guard refuses to hand that driver out again until the snapshot
  has proven the connection clean;
* inside one deferred read transaction with ``query_only`` on and a 5 s busy timeout, at
  the expected schema version.

On exit the original connection state is restored and verified while the snapshot still
owns the driver. Only a verified-clean connection goes back through an ordinary check-in,
classified from pool events of that release attempt alone. Anything else is detached,
held, or reported unsafe; cleanup never asks the pool to invalidate. No DBAPI attribute is
read after ownership has passed to the pool. Engines whose safety cannot be established
are poisoned until ``recover_engine()`` verifies a new pool.

The design and the SQLAlchemy 2.1.9 behaviour it relies on are recorded in ADR-003 and
pinned by tests/unit/test_transaction_*.py.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import traceback
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal

from sqlalchemy import event
from sqlalchemy import exc as sa_exc
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import Pool, QueuePool

from veritas.core.migrations import SCHEMA_VERSION
from veritas.retrieval.contracts import (
    CleanupOutcome,
    CleanupReport,
    CleanupStateMismatch,
    ConfigurationError,
    DriverOwner,
    DriverState,
    Mitigation,
    PoisonRecord,
    PoolSafetyBasis,
    PreReleaseState,
    RecoveryError,
    RecoveryReport,
    SchemaVersionError,
    SnapshotCleanupError,
    SnapshotUnavailable,
    UnavailableReason,
)

QUARANTINE_KEY: Final = "veritas.retrieval.snapshot_quarantine"
BUSY_TIMEOUT_MS: Final = 5000
MAX_GUARDED_CHECKOUT_ATTEMPTS: Final = 3
_QUARANTINE_MESSAGE: Final = "veritas: refusing quarantined DBAPI connection"
_CLEAN_OUTCOMES: Final = (CleanupOutcome.RELEASED, CleanupOutcome.RELEASED_BY_POOL)


def _identity(obj: object) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}@{id(obj):#x}"


# ============================================================ checkout guard


@dataclass(frozen=True, eq=False)
class QuarantineMarker:
    driver: object  # strong reference: identity comparison can never be fooled by id() reuse
    identity: str


class GuardVerdict(StrEnum):
    PASSED_ONCE = "passed_once"
    NOT_GUARDED = "not_guarded"
    DUPLICATE = "duplicate"


_PASS_LOCK = threading.Lock()
# fairy -> drivers the guard accepted for it (rejected drivers are never recorded)
_PASSES: weakref.WeakKeyDictionary[object, list[object]] = weakref.WeakKeyDictionary()


def _checkout_guard(dbapi_connection: Any, connection_record: Any, connection_proxy: Any) -> None:
    """Pool ``checkout`` listener. Compares object identity only; reads no DBAPI attribute."""
    info = connection_record.record_info
    marker = info.get(QUARANTINE_KEY)
    if marker is not None:
        if marker.driver is dbapi_connection:
            raise sa_exc.DisconnectionError(f"{_QUARANTINE_MESSAGE} {marker.identity}")
        if info.get(QUARANTINE_KEY) is marker:  # stale: the record now has a different driver
            del info[QUARANTINE_KEY]
    with _PASS_LOCK:
        _PASSES.setdefault(connection_proxy, []).append(dbapi_connection)


def _guard_verdict(fairy: Any) -> GuardVerdict:
    driver = fairy.driver_connection
    with _PASS_LOCK:
        n = sum(d is driver for d in _PASSES.get(fairy, ()))
    if n == 0:
        return GuardVerdict.NOT_GUARDED
    return GuardVerdict.PASSED_ONCE if n == 1 else GuardVerdict.DUPLICATE


# ---------------------------------------------- release evidence (per attempt, per thread)


@dataclass
class _Observation:
    driver: object
    thread: int
    events: list[str] = field(default_factory=list)


_OBS_LOCK = threading.Lock()
_OBSERVATIONS: list[_Observation] = []


def _record_evidence(kind: str, dbapi_connection: Any) -> None:
    if dbapi_connection is None:
        return
    thread = threading.get_ident()
    with _OBS_LOCK:
        for observation in _OBSERVATIONS:
            if observation.driver is dbapi_connection and observation.thread == thread:
                observation.events.append(kind)


def _evidence_checkin(dbapi_connection: Any, connection_record: Any) -> None:
    try:
        _record_evidence("checkin", dbapi_connection)
    except Exception:  # noqa: S110 - evidence listeners must never break the pool
        pass


def _evidence_close(dbapi_connection: Any, connection_record: Any) -> None:
    try:
        _record_evidence("close", dbapi_connection)
    except Exception:  # noqa: S110
        pass


def _evidence_invalidate(dbapi_connection: Any, connection_record: Any, exception: Any) -> None:
    try:
        _record_evidence("invalidate", dbapi_connection)
    except Exception:  # noqa: S110
        pass


def _evidence_soft_invalidate(
    dbapi_connection: Any, connection_record: Any, exception: Any
) -> None:
    try:
        _record_evidence("soft_invalidate", dbapi_connection)
    except Exception:  # noqa: S110
        pass


_EVIDENCE_LISTENERS: Final[dict[str, Callable[..., None]]] = {
    "checkin": _evidence_checkin,
    "close": _evidence_close,
    "invalidate": _evidence_invalidate,
    "soft_invalidate": _evidence_soft_invalidate,
}


# ------------------------------------------------------------ registration


_LISTENER_LOCK = threading.Lock()


def _require_queue_pool(pool: Pool) -> None:
    if type(pool) is not QueuePool:
        raise ConfigurationError(
            "P1 corpus snapshots support sqlalchemy.pool.QueuePool only; engine uses "
            f"{type(pool).__module__}.{type(pool).__qualname__}. Use make_engine() with a "
            "database file, or poolclass=QueuePool."
        )


def _listener_counts(pool: Pool) -> dict[str, int]:
    """Identity counts; event.contains() is unreliable for listeners copied by recreate()."""
    counts = {"checkout": sum(fn is _checkout_guard for fn in pool.dispatch.checkout)}
    for name, fn in _EVIDENCE_LISTENERS.items():
        counts[name] = sum(listener is fn for listener in getattr(pool.dispatch, name))
    return counts


def _register_guard(pool: Pool) -> None:
    event.listen(pool, "checkout", _checkout_guard, insert=True)


def _register_evidence(pool: Pool, name: str, fn: Callable[..., None]) -> None:
    event.listen(pool, name, fn)


def _ensure_listeners(pool: Pool) -> None:
    """Exactly one guard (first in line) and one of each evidence listener on ``pool``."""
    with _LISTENER_LOCK:
        counts = _listener_counts(pool)
        duplicates = {name: n for name, n in counts.items() if n > 1}
        if duplicates:
            raise ConfigurationError(f"duplicate VERITAS pool listeners: {duplicates}")
        if counts["checkout"] == 0:
            _register_guard(pool)
        for name, fn in _EVIDENCE_LISTENERS.items():
            if counts[name] == 0:
                _register_evidence(pool, name, fn)
        final = _listener_counts(pool)
        if any(n != 1 for n in final.values()):
            raise ConfigurationError(f"VERITAS pool listeners not installed exactly once: {final}")


# ========================================================= engine gate and poison


class _EngineGate:
    """Shared by every snapshot and recover_engine() for one engine.

    A snapshot is *active* from registration (before it acquires a connection) until its
    cleanup has finished and any poison it caused has been published. Recovery blocks new
    snapshots, waits until no snapshot is active, and only then replaces the pool and clears
    the poison. So a snapshot either sees the poison and is refused, or starts after a
    recovery has verified the new pool; and no poison event can be published, unseen, while
    a recovery decides to clear."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.recovering = False
        # One entry per active snapshot: token -> owning thread ident. Registering and
        # unregistering are each a single dict operation, so the active count and the
        # per-thread view can never disagree, whatever exception interrupts a snapshot.
        self.snapshots: dict[object, int] = {}
        self.generation = 0  # incremented by every poison event

    @property
    def active(self) -> int:
        return len(self.snapshots)

    def active_in(self, thread: int) -> bool:
        return thread in self.snapshots.values()


_GATES_LOCK = threading.Lock()
_GATES: weakref.WeakKeyDictionary[Engine, _EngineGate] = weakref.WeakKeyDictionary()
# Append-only poison history per engine; cleared only by a verified recovery.
_POISONED: weakref.WeakKeyDictionary[Engine, list[PoisonRecord]] = weakref.WeakKeyDictionary()
_HELD: list[Connection] = []  # never released; deliberately keeps its engines alive


def _gate(engine: Engine) -> _EngineGate:
    with _GATES_LOCK:
        gate = _GATES.get(engine)
        if gate is None:
            gate = _GATES[engine] = _EngineGate()
        return gate


def _gate_waiting(engine: Engine) -> None:
    """Seam: called (under the gate) when a snapshot waits for a recovery in progress."""


def _recovery_waiting(engine: Engine, active: int) -> None:
    """Seam: called (under the gate) when a recovery waits for active snapshots."""


def _poisoned_error(records: list[PoisonRecord]) -> SnapshotUnavailable:
    first = records[0]
    return SnapshotUnavailable(
        UnavailableReason.POISONED,
        f"engine poisoned by {len(records)} event(s), first {first.reason.value} "
        f"(driver {first.driver_identity}); call recover_engine()",
        poison=first,
    )


@contextmanager
def _snapshot_slot(engine: Engine) -> Iterator[None]:
    """Registers one snapshot for its whole lifetime (acquisition, body, cleanup, poison)."""
    gate = _gate(engine)
    me = threading.get_ident()
    token = object()
    try:
        with gate.cond:
            # A thread already inside a snapshot of this engine never waits for a recovery
            # (which would wait for that snapshot: deadlock). Recovery runs only while the
            # engine is poisoned and cannot clear it while that snapshot is active, so the
            # nested snapshot sees the poison below and is refused.
            reentrant = gate.active_in(me)
            while gate.recovering and not reentrant:
                _gate_waiting(engine)
                gate.cond.wait()
            records = _POISONED.get(engine)
            if records:
                raise _poisoned_error(records)
            gate.snapshots[token] = me  # registered: one atomic store
        yield
    finally:
        # Idempotent, and a no-op if registration never happened.
        with gate.cond:
            gate.snapshots.pop(token, None)
            gate.cond.notify_all()


def _poison(engine: Engine, report: CleanupReport) -> None:
    """Append a poison event. Every event is kept: none is discarded or replaced."""
    closure: Literal["verified", "unverified"] = (
        "verified"
        if report.driver_closed is True and report.driver_owner is not DriverOwner.UNKNOWN
        else "unverified"
    )
    record = PoisonRecord(
        reason=report.outcome,
        poisoned_pool_identity=_identity(engine.pool),
        driver_identity=report.driver_identity,
        driver_closure=closure,
        summary=report.summary(),
    )
    gate = _gate(engine)
    with gate.cond:
        _POISONED.setdefault(engine, []).append(record)
        gate.generation += 1
        gate.cond.notify_all()


def _recovery_dispose(engine: Engine) -> None:
    """Seam: replace the engine's pool."""
    engine.dispose()


def _replace_and_verify_pool(engine: Engine, checks: list[str]) -> tuple[str, str]:
    """Dispose and verify the new pool; returns (old, new) pool identities only, so no
    caller frame (or an error raised from one) keeps either pool alive."""
    old_pool = engine.pool
    previous = _identity(old_pool)
    _recovery_dispose(engine)
    new_pool = engine.pool
    if new_pool is old_pool:
        raise RecoveryError("engine.dispose() did not replace the pool")
    checks.append("pool replaced")
    _require_queue_pool(new_pool)
    checks.append("new pool is QueuePool")
    _ensure_listeners(new_pool)
    checks.append("exactly one guard and evidence listener per event on the new pool")
    checks.append("old-pool records cannot migrate to the new pool")
    return previous, _identity(new_pool)


def _poisoned_again(records: list[PoisonRecord] | None, when: str) -> SnapshotUnavailable:
    return SnapshotUnavailable(
        UnavailableReason.POISONED,
        f"the engine was poisoned again {when}; every poison event is kept; "
        "call recover_engine() again",
        poison=records[-1] if records else None,
    )


def recover_engine(engine: Engine, *, timeout: float | None = None) -> RecoveryReport:
    """Clear an engine's poison after verifying a new pool.

    Blocks new snapshots, waits until every active snapshot has finished its cleanup
    (``timeout`` seconds at most, if given), then replaces and verifies the pool. Raises
    RecoveryError if the engine is not poisoned, a recovery is already running, it is called
    from inside one of the engine's own snapshots, or the timeout expires; and
    SnapshotUnavailable (POISONED) if a verification fails or any poison event was published
    after this recovery started. In every failure case all poison events are kept."""
    gate = _gate(engine)
    me = threading.get_ident()
    with gate.cond:
        if not _POISONED.get(engine):
            raise RecoveryError("engine is not poisoned")
        if gate.recovering:
            raise RecoveryError("a recovery is already in progress for this engine")
        if gate.active_in(me):
            raise RecoveryError("cannot recover an engine from inside one of its own snapshots")
        gate.recovering = True  # from here on, no new snapshot can register
        start_generation = gate.generation
    try:
        with gate.cond:
            deadline = None if timeout is None else time.monotonic() + timeout
            while gate.active:
                _recovery_waiting(engine, gate.active)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise RecoveryError(
                        f"timed out waiting for {gate.active} active snapshot(s) to finish"
                    )
                gate.cond.wait(remaining)
            if gate.generation != start_generation:
                raise _poisoned_again(
                    _POISONED.get(engine), "while recovery waited for active snapshots"
                )
            captured = tuple(_POISONED.get(engine, ()))
        checks: list[str] = [f"waited for active snapshots; {len(captured)} poison event(s)"]
        try:
            previous, replacement = _replace_and_verify_pool(engine, checks)
        except Exception as e:
            _release_failed_checkout(e)  # also clears the helper's frame, which held the pools
            raise SnapshotUnavailable(
                UnavailableReason.POISONED,
                f"recovery verification failed: {type(e).__qualname__}: {e}",
                poison=captured[0],
            ) from e
        closure: Literal["verified", "unverified"] = (
            "verified" if all(r.driver_closure == "verified" for r in captured) else "unverified"
        )
        report = RecoveryReport(
            previous_pool_identity=previous,
            new_pool_identity=replacement,
            poison_reason=captured[0].reason,
            new_pool_isolated=True,
            driver_closure=closure,
            read_lock_release=closure,  # a closed sqlite3 driver holds no lock
            outstanding_old_pool_connections="unknown",
            checks=tuple(checks),
            poisons_cleared=captured,
        )
        with gate.cond:
            current = _POISONED.get(engine)
            now = tuple(current or ())
            unchanged = len(now) == len(captured) and all(
                a is b for a, b in zip(now, captured, strict=True)
            )
            if gate.generation != start_generation or not unchanged:
                raise _poisoned_again(current, "during recovery")
            del _POISONED[engine]
        return report
    finally:
        with gate.cond:
            gate.recovering = False
            gate.cond.notify_all()


# ========================================================== exception handling


def _exception_chain(err: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    pending: list[BaseException | None] = [err]
    seen: set[int] = set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        pending += [current.__cause__, current.__context__]
    return chain


def _describe(err: BaseException) -> str:
    return f"{type(err).__module__}.{type(err).__qualname__}: {err}"


def _describe_chain(err: BaseException) -> tuple[str, ...]:
    return tuple(_describe(e) for e in _exception_chain(err))


def _release_failed_checkout(err: BaseException) -> None:
    """Clear traceback frames across the whole chain, so no frame keeps a fairy, record or
    driver alive. Never raises; a failure is attached to ``err`` as a note."""
    for e in _exception_chain(err):
        try:
            traceback.clear_frames(e.__traceback__)
        except Exception as clear_error:  # pragma: no cover - defensive
            try:
                err.add_note(f"veritas: could not clear frames: {clear_error!r}")
            except Exception:  # noqa: S110
                pass


def _chain_has_quarantine_rejection(err: BaseException) -> bool:
    return any(
        isinstance(e, sa_exc.DisconnectionError) and str(e).startswith(_QUARANTINE_MESSAGE)
        for e in _exception_chain(err)
    )


def _chain_has_retry_exhaustion(err: BaseException) -> bool:
    return any(
        isinstance(e, sa_exc.InvalidRequestError)
        and not isinstance(e, sa_exc.DisconnectionError)
        and str(e) == "This connection is closed"
        for e in _exception_chain(err)
    )


def _sqlite_lock_error(err: BaseException) -> sqlite3.OperationalError | None:
    """``err`` itself, or the DBAPI error it wraps, if it is SQLite BUSY or LOCKED by error
    code (extended codes masked). Never inferred from the message."""
    candidates: list[object] = [err]
    if isinstance(err, sa_exc.DBAPIError):
        candidates.append(err.orig)
    for candidate in candidates:
        if isinstance(candidate, sqlite3.OperationalError):
            code = getattr(candidate, "sqlite_errorcode", None)
            if isinstance(code, int) and (code & 0xFF) in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            ):
                return candidate
    return None


# ============================================================== seams (I/O steps)


@dataclass(frozen=True)
class _Pragmas:
    query_only: int
    busy_timeout: int


def _connect(engine: Engine) -> Connection:
    return engine.connect()


def _arm_marker(info: dict[str, Any], marker: QuarantineMarker) -> None:
    info[QUARANTINE_KEY] = marker


def _disarm_marker(info: dict[str, Any], marker: QuarantineMarker) -> None:
    if info.get(QUARANTINE_KEY) is marker:
        del info[QUARANTINE_KEY]


def _rearm_marker(info: dict[str, Any], marker: QuarantineMarker) -> bool:
    """Re-arm only if no marker is present (never overwrite another snapshot's marker)."""
    return info.setdefault(QUARANTINE_KEY, marker) is marker


def _scalar_int(conn: Connection, sql: str) -> int:
    value = conn.exec_driver_sql(sql).scalar()
    if isinstance(value, bool) or not isinstance(value, int):
        raise CleanupStateMismatch(f"{sql} returned {value!r}")
    return value


def _read_pragmas(conn: Connection) -> _Pragmas:
    return _Pragmas(
        _scalar_int(conn, "PRAGMA query_only"), _scalar_int(conn, "PRAGMA busy_timeout")
    )


def _begin(conn: Connection) -> None:
    conn.exec_driver_sql("BEGIN DEFERRED")


def _set_pragmas(conn: Connection) -> None:
    conn.exec_driver_sql("PRAGMA query_only = ON")
    conn.exec_driver_sql(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")


def _check_schema(conn: Connection) -> int:
    version = _scalar_int(conn, "PRAGMA user_version")
    if version != SCHEMA_VERSION:
        raise SchemaVersionError(version, SCHEMA_VERSION)
    return version


def _commit(conn: Connection) -> None:
    conn.exec_driver_sql("COMMIT")
    conn.rollback()  # ends SQLAlchemy's autobegun marker; no DBAPI transaction remains


def _rollback(conn: Connection) -> None:
    conn.rollback()


def _restore_pragma(conn: Connection, name: str, saved: _Pragmas) -> None:
    value = saved.query_only if name == "query_only" else saved.busy_timeout
    conn.exec_driver_sql(f"PRAGMA {name} = {int(value)}")


def _close(conn: Connection) -> None:
    conn.close()


def _close_unentered(conn: Connection) -> BaseException | None:
    """Close a connection nothing has touched yet (no marker, no SQL)."""
    try:
        conn.close()
    except Exception as e:
        _release_failed_checkout(e)
        return e
    return None


def _detach(fairy: Any) -> None:
    fairy.detach()


def _hold(conn: Connection) -> None:
    _HELD.append(conn)


def _end_wrapper_transaction(conn: Connection) -> None:
    conn.rollback()


def _close_driver(dbapi: Any) -> None:
    dbapi.close()


def _close_idle(pool: Pool) -> None:
    pool.dispose()


def _probe(dbapi: Any) -> tuple[bool, bool]:
    """(closed, transaction_open) of a driver cleanup exclusively owns. Executes no SQL."""
    try:
        return False, bool(dbapi.in_transaction)
    except sqlite3.ProgrammingError as e:
        if "closed database" in str(e):
            return True, False
        raise


def _publish(report: CleanupReport) -> None:
    """Seam: a no-op in production; tests capture every report."""


# ======================================================== cleanup state machine


def _attempt(errors: list[BaseException], fn: Callable[..., object], *args: object) -> bool:
    try:
        fn(*args)
    except BaseException as e:
        errors.append(e)
        return False
    return True


def _attempt_value(errors: list[BaseException], fn: Callable[[], Any], default: Any) -> Any:
    try:
        return fn()
    except BaseException as e:
        errors.append(e)
        return default


@dataclass
class _Snapshot:
    engine: Engine
    conn: Connection
    fairy: Any
    dbapi: Any
    identity: str
    info: dict[str, Any]
    marker: QuarantineMarker
    saved: _Pragmas | None = None
    began: bool = False
    marker_state: Literal["cleared", "armed", "re_armed", "absent"] = "armed"


def _owned(snap: _Snapshot) -> bool:
    """Wrapper and proxy state only; no DBAPI access."""
    try:
        return (
            not snap.conn.closed
            and not snap.conn.invalidated
            and snap.fairy.dbapi_connection is not None
            and not snap.fairy.is_detached
        )
    except Exception:
        return False


def _observe_owned(snap: _Snapshot, errors: list[BaseException]) -> PreReleaseState:
    conn, saved = snap.conn, snap.saved
    txn = _attempt_value(errors, lambda: bool(snap.dbapi.in_transaction), None)
    query_only = _attempt_value(errors, lambda: _scalar_int(conn, "PRAGMA query_only"), None)
    busy = _attempt_value(errors, lambda: _scalar_int(conn, "PRAGMA busy_timeout"), None)
    problem = None
    if txn is None or query_only is None or busy is None:
        problem = "state not observable"
    elif txn:
        problem = "transaction still open"
    elif saved is not None and query_only != saved.query_only:
        problem = f"query_only is {query_only}, expected {saved.query_only}"
    elif saved is not None and busy != saved.busy_timeout:
        problem = f"busy_timeout is {busy}, expected {saved.busy_timeout}"
    if problem is not None:
        errors.append(CleanupStateMismatch(problem))
    return PreReleaseState(problem is None, txn, query_only, busy)


def _txn_state(pre: PreReleaseState, closed: bool | None, post: bool | None) -> bool | None:
    if closed is True:
        return False
    if post is not None:
        return post
    if pre.transaction_open is False:
        return False
    return None


def _finish(
    snap: _Snapshot,
    errors: list[BaseException],
    *,
    outcome: CleanupOutcome,
    pool_safe: bool,
    basis: PoolSafetyBasis,
    owner: DriverOwner,
    pre: PreReleaseState,
    checkin_confirmed: bool | None = None,
    driver_closed: bool | None = None,
    driver_state: DriverState = DriverState.NOT_OBSERVED,
    transaction_open: bool | None = None,
    mitigation: Mitigation = Mitigation.NONE,
    evidence: tuple[str, ...] = (),
    slot_may_leak: bool = False,
    closed_by: Literal["cleanup", "pool", "pool_detached_close"] | None = None,
) -> CleanupReport:
    descriptions = tuple(_describe(e) for e in errors)
    for e in errors:
        _release_failed_checkout(e)  # F1: long-lived reports must not retain frames
    orphan = (
        snap.identity
        if driver_state in (DriverState.OPEN_ORPHAN, DriverState.UNKNOWN_ORPHAN)
        else None
    )
    return CleanupReport(
        outcome=outcome,
        pool_safe=pool_safe,
        pool_safety_basis=basis,
        checkin_confirmed=checkin_confirmed,
        driver_identity=snap.identity,
        driver_owner=owner,
        driver_closed=driver_closed,
        driver_state=driver_state,
        orphaned_driver=orphan,
        pre_release=pre,
        snapshot_transaction_open=transaction_open,
        mitigation=mitigation,
        marker=snap.marker_state,
        release_evidence=evidence,
        slot_may_leak=slot_may_leak,
        closed_by=closed_by,
        errors=tuple(errors),
        error_descriptions=descriptions,
    )


def _settle_exclusive(
    snap: _Snapshot,
    errors: list[BaseException],
    pre: PreReleaseState,
    *,
    close: bool,
) -> tuple[bool | None, bool | None, Literal["cleanup", "pool", "pool_detached_close"] | None]:
    """Probe, close if open, probe again. Precondition: no checkout can obtain the driver."""
    closed, txn = _attempt_value(errors, lambda: _probe(snap.dbapi), (None, None))
    closed_by: Literal["cleanup", "pool", "pool_detached_close"] | None = None
    if closed is True:
        closed_by = "pool"
    elif close and closed is False:
        _attempt(errors, _close_driver, snap.dbapi)
        closed, txn = _attempt_value(errors, lambda: _probe(snap.dbapi), (None, None))
        if closed is True:
            closed_by = "cleanup"
    return closed, txn, closed_by


_STATES_BY_OWNER: dict[DriverOwner, tuple[DriverState, DriverState]] = {
    # owner -> (state if open, state if unknown); a verified close is always CLOSED
    DriverOwner.CLEANUP: (DriverState.OPEN_ORPHAN, DriverState.UNKNOWN_ORPHAN),
    DriverOwner.CHECKED_OUT_HELD: (DriverState.OPEN_HELD, DriverState.UNKNOWN_HELD),
    DriverOwner.CHECKED_OUT_UNHELD: (DriverState.OPEN_UNHELD, DriverState.UNKNOWN_UNHELD),
}


def _driver_state(closed: bool | None, owner: DriverOwner) -> DriverState:
    """The driver state is derived from its owner, so the two always agree (see
    contracts.OWNER_STATES, enforced by CleanupReport)."""
    if closed is True:
        return DriverState.CLOSED
    open_state, unknown_state = _STATES_BY_OWNER[owner]
    return open_state if closed is False else unknown_state


def _unconfirmed(
    snap: _Snapshot, pre: PreReleaseState, errors: list[BaseException]
) -> CleanupReport:
    """The wrapper was invalidated outside cleanup: the record may be back in the pool,
    soft-invalidated, still holding the driver. Never touch the driver; keep the marker."""
    mitigated = _attempt(errors, _close_idle, snap.engine.pool)
    report = _finish(
        snap,
        errors,
        outcome=CleanupOutcome.INVALIDATION_UNCONFIRMED,
        pool_safe=False,
        basis=PoolSafetyBasis.NONE,
        owner=DriverOwner.UNKNOWN,
        pre=pre,
        transaction_open=_txn_state(pre, None, None),
        mitigation=Mitigation.IDLE_RECORDS_CLOSED if mitigated else Mitigation.FAILED,
    )
    _poison(snap.engine, report)
    return report


def _quarantine(
    snap: _Snapshot, pre: PreReleaseState, errors: list[BaseException]
) -> CleanupReport:
    """Precondition: owned. Detach, then hold, then UNSAFE. Never invalidates."""
    if snap.marker_state != "armed" and _attempt_value(
        errors, lambda: _rearm_marker(snap.info, snap.marker), False
    ):
        snap.marker_state = "re_armed"
    _attempt(errors, _detach, snap.fairy)
    detached = _attempt_value(errors, lambda: bool(snap.fairy.is_detached), False)
    if detached:
        holds_driver = _attempt_value(
            errors, lambda: snap.fairy.dbapi_connection is snap.dbapi, False
        )
        if not holds_driver:
            return _unconfirmed(snap, pre, errors)
        # D3: end the wrapper's transaction on the still-open, owned driver.
        _attempt(errors, _end_wrapper_transaction, snap.conn)
        closed, txn, closed_by = _settle_exclusive(snap, errors, pre, close=True)  # D4-D6
        _attempt(errors, _close, snap.conn)  # D7: settle the wrapper only now
        if closed is not True:  # D8
            closed2, txn2 = _attempt_value(errors, lambda: _probe(snap.dbapi), (None, None))
            if closed2 is True:
                closed, txn, closed_by = True, False, "pool_detached_close"
            elif closed2 is False:
                closed, txn = False, txn2
        return _finish(
            snap,
            errors,
            outcome=CleanupOutcome.DETACHED,
            pool_safe=True,
            basis=PoolSafetyBasis.RECORD_CLEARED,
            owner=DriverOwner.CLEANUP,
            pre=pre,
            driver_closed=closed,
            driver_state=_driver_state(closed, DriverOwner.CLEANUP),
            transaction_open=_txn_state(pre, closed, txn),
            closed_by=closed_by,
        )
    if not _owned(snap):
        return _unconfirmed(snap, pre, errors)
    if _attempt(errors, _hold, snap.conn):
        _attempt(errors, _end_wrapper_transaction, snap.conn)
        closed, txn, closed_by = _settle_exclusive(snap, errors, pre, close=True)
        return _finish(
            snap,
            errors,
            outcome=CleanupOutcome.HELD,
            pool_safe=True,
            basis=PoolSafetyBasis.HELD_OUT_OF_POOL,
            owner=DriverOwner.CHECKED_OUT_HELD,
            pre=pre,
            driver_closed=closed,
            driver_state=_driver_state(closed, DriverOwner.CHECKED_OUT_HELD),
            transaction_open=_txn_state(pre, closed, txn),
            slot_may_leak=True,
            closed_by=closed_by,
        )
    # Could not hold: close the driver while still exclusively owned, so a later GC
    # check-in resets a closed driver (the reset fails and SQLAlchemy discards it).
    _attempt(errors, _close_driver, snap.dbapi)
    closed, txn = _attempt_value(errors, lambda: _probe(snap.dbapi), (None, None))
    report = _finish(
        snap,
        errors,
        outcome=CleanupOutcome.UNSAFE,
        pool_safe=False,
        basis=PoolSafetyBasis.NONE,
        owner=DriverOwner.CHECKED_OUT_UNHELD,
        pre=pre,
        driver_closed=closed,
        driver_state=_driver_state(closed, DriverOwner.CHECKED_OUT_UNHELD),
        transaction_open=_txn_state(pre, closed, txn),
        slot_may_leak=True,
        closed_by="cleanup" if closed is True else None,
    )
    _poison(snap.engine, report)
    return report


def _release_verified(
    snap: _Snapshot, pre: PreReleaseState, errors: list[BaseException]
) -> CleanupReport:
    observation = _Observation(driver=snap.dbapi, thread=threading.get_ident())
    with _OBS_LOCK:
        _OBSERVATIONS.append(observation)
    try:
        if _attempt(errors, _disarm_marker, snap.info, snap.marker):
            snap.marker_state = "cleared"
        closed_ok = _attempt(errors, _close, snap.conn)
    finally:
        with _OBS_LOCK:
            _OBSERVATIONS.remove(observation)
    evidence = tuple(observation.events)
    took_effect = closed_ok or _attempt_value(errors, lambda: bool(snap.conn.closed), True)
    if not took_effect:  # the close never happened: still owned
        return _quarantine(snap, pre, errors)
    if closed_ok and "close" in evidence:
        # The pool closed the driver (__close clears the record in a finally): unreachable.
        closed, txn = _attempt_value(errors, lambda: _probe(snap.dbapi), (None, None))
        if closed is False:
            _attempt(errors, _close_driver, snap.dbapi)
            closed, txn = _attempt_value(errors, lambda: _probe(snap.dbapi), (None, None))
        return _finish(
            snap,
            errors,
            outcome=CleanupOutcome.RELEASED_BY_POOL,
            pool_safe=True,
            basis=PoolSafetyBasis.VERIFIED_BEFORE_CHECKIN,
            owner=DriverOwner.CLEANUP,
            pre=pre,
            checkin_confirmed=True,
            driver_closed=closed,
            driver_state=_driver_state(closed, DriverOwner.CLEANUP),
            transaction_open=_txn_state(pre, closed, txn),
            evidence=evidence,
            closed_by="pool",
        )
    clean_evidence = "checkin" in evidence and not {"close", "invalidate", "soft_invalidate"} & set(
        evidence
    )
    if closed_ok and clean_evidence:
        return _finish(
            snap,
            errors,
            outcome=CleanupOutcome.RELEASED,
            pool_safe=True,
            basis=PoolSafetyBasis.VERIFIED_BEFORE_CHECKIN,
            owner=DriverOwner.POOL,
            pre=pre,
            checkin_confirmed=True,
            driver_state=DriverState.POOL_MANAGED,
            transaction_open=False,
            evidence=evidence,
        )
    # Ambiguous: the check-in may or may not have completed. Re-arm (worst case: one
    # needless reconnect of a verified-clean driver); never touch the driver.
    if _attempt_value(errors, lambda: _rearm_marker(snap.info, snap.marker), False):
        snap.marker_state = "re_armed"
    return _finish(
        snap,
        errors,
        outcome=CleanupOutcome.CHECKIN_UNCONFIRMED,
        pool_safe=True,
        basis=PoolSafetyBasis.VERIFIED_BEFORE_CHECKIN,
        owner=DriverOwner.UNKNOWN,
        pre=pre,
        checkin_confirmed=False,
        transaction_open=_txn_state(pre, None, None),
        evidence=evidence,
        slot_may_leak=True,
    )


def _release(snap: _Snapshot) -> CleanupReport:
    errors: list[BaseException] = []
    try:
        pre = PreReleaseState.unobserved()
        if not _owned(snap):
            return _unconfirmed(snap, pre, errors)
        in_txn = _attempt_value(errors, lambda: bool(snap.dbapi.in_transaction), True)
        if snap.began or in_txn:
            _attempt(errors, _rollback, snap.conn)
            if not _owned(snap):
                return _unconfirmed(snap, pre, errors)
        if snap.saved is not None:
            for name in ("query_only", "busy_timeout"):  # restored independently
                _attempt(errors, _restore_pragma, snap.conn, name, snap.saved)
                if not _owned(snap):
                    return _unconfirmed(snap, pre, errors)
        pre = _observe_owned(snap, errors)
        if not _owned(snap):
            return _unconfirmed(snap, pre, errors)
        if pre.verified_clean:
            return _release_verified(snap, pre, errors)
        return _quarantine(snap, pre, errors)
    except BaseException as unexpected:  # pragma: no cover - defensive: never escape cleanup
        errors.append(unexpected)
        report = _finish(
            snap,
            errors,
            outcome=CleanupOutcome.UNSAFE,
            pool_safe=False,
            basis=PoolSafetyBasis.NONE,
            owner=DriverOwner.UNKNOWN,
            pre=PreReleaseState.unobserved(),
        )
        _poison(snap.engine, report)
        return report


def _report(primary: BaseException | None, report: CleanupReport) -> None:
    needs_attention = bool(report.errors) or report.outcome not in _CLEAN_OUTCOMES
    if not needs_attention:
        return
    if primary is not None:
        for description in report.error_descriptions:
            primary.add_note(f"snapshot cleanup error: {description}")
        primary.add_note(report.summary())
        return
    fatal = next((e for e in report.errors if not isinstance(e, Exception)), None)
    if fatal is not None:
        fatal.add_note(report.summary())
        raise fatal
    raise SnapshotCleanupError(report)


# =============================================================== public API


@dataclass
class ReadTransaction:
    connection: Connection
    sessions: sessionmaker[Session]
    schema_version: int
    guarded_checkout_attempts: int
    cleanup: CleanupReport | None = None  # set when the context exits


def _guarded_checkout(engine: Engine) -> tuple[Connection, Any, Any, int]:
    verdicts: list[str] = []
    for attempt in range(1, MAX_GUARDED_CHECKOUT_ATTEMPTS + 1):
        pool = engine.pool
        _require_queue_pool(pool)
        _ensure_listeners(pool)
        try:
            conn = _connect(engine)
        except Exception as err:  # a raised checkout is never retried by VERITAS
            chain = _describe_chain(err)
            quarantine = _chain_has_quarantine_rejection(err)
            exhausted = _chain_has_retry_exhaustion(err)
            _release_failed_checkout(err)
            mitigation = Mitigation.NONE
            if quarantine:
                mitigation = (
                    Mitigation.IDLE_RECORDS_CLOSED
                    if _attempt([], _close_idle, engine.pool)
                    else Mitigation.FAILED
                )
            raise SnapshotUnavailable(
                UnavailableReason.CHECKOUT_FAILED,
                chain[0],
                attempts=attempt,
                verdicts=tuple(verdicts),
                cause_chain=chain,
                quarantine_rejected=True if quarantine else None,
                sqlalchemy_retry_exhausted=exhausted,
                mitigation=mitigation,
            ) from err
        except BaseException as err:
            _release_failed_checkout(err)
            raise
        fairy = conn.connection
        verdict = _guard_verdict(fairy)
        if verdict is GuardVerdict.PASSED_ONCE:
            with _PASS_LOCK:
                _PASSES.pop(fairy, None)
            return conn, fairy, fairy.driver_connection, attempt
        verdicts.append(verdict.value)
        close_error = _close_unentered(conn)
        if verdict is GuardVerdict.DUPLICATE:
            err2 = SnapshotUnavailable(
                UnavailableReason.DUPLICATE_GUARD,
                "the checkout passed more than one VERITAS quarantine guard",
                attempts=attempt,
                verdicts=tuple(verdicts),
            )
            if close_error is not None:
                err2.add_note(f"closing the untouched connection failed: {_describe(close_error)}")
            raise err2
        if close_error is not None and attempt == MAX_GUARDED_CHECKOUT_ATTEMPTS:
            verdicts.append(f"close failed: {_describe(close_error)}")
    raise SnapshotUnavailable(
        UnavailableReason.NOT_GUARDED_EXHAUSTED,
        f"no guarded checkout after {MAX_GUARDED_CHECKOUT_ATTEMPTS} attempts "
        "(concurrent engine.dispose()?)",
        attempts=MAX_GUARDED_CHECKOUT_ATTEMPTS,
        verdicts=tuple(verdicts),
    )


@contextmanager
def read_transaction(engine: Engine) -> Iterator[ReadTransaction]:
    """A guarded, read-only, schema-checked transaction. See the module docstring."""
    _require_queue_pool(engine.pool)
    # Registered for the whole lifetime: acquisition, body, cleanup and poison publication.
    with _snapshot_slot(engine):
        conn, fairy, dbapi, attempts = _guarded_checkout(engine)
        info = fairy.record_info
        marker = QuarantineMarker(dbapi, _identity(dbapi))
        try:
            _arm_marker(info, marker)
        except BaseException as e:
            close_error = _close_unentered(conn)
            unavailable = SnapshotUnavailable(
                UnavailableReason.MARKER_ARM_FAILED, f"could not arm the quarantine marker: {e!r}"
            )
            if close_error is not None:
                unavailable.add_note(
                    f"closing the untouched connection failed: {_describe(close_error)}"
                )
            _release_failed_checkout(e)  # _arm_marker's frame holds the marker (the driver)
            del conn, fairy, dbapi, info, marker
            raise unavailable from e
        snap = _Snapshot(engine, conn, fairy, dbapi, marker.identity, info, marker)
        primary: BaseException | None = None
        txn: ReadTransaction | None = None
        try:
            snap.saved = _read_pragmas(conn)
            _begin(conn)
            snap.began = True
            _set_pragmas(conn)
            version = _check_schema(conn)
            txn = ReadTransaction(
                connection=conn,
                sessions=sessionmaker(bind=conn, expire_on_commit=False),
                schema_version=version,
                guarded_checkout_attempts=attempts,
            )
        except BaseException as e:
            primary = e
        if txn is not None:
            try:
                yield txn
            except BaseException as e:
                primary = e
            else:
                # Commit only while the snapshot still owns the connection: on a wrapper that was
                # invalidated or closed elsewhere, SQL is impossible and cleanup reports instead.
                if _owned(snap):
                    try:
                        _commit(conn)
                        snap.began = False
                    except BaseException as e:
                        primary = e
        report = _release(snap)
        if txn is not None:
            txn.cleanup = report
        _publish(report)
        final = primary
        if primary is not None and txn is None:
            lock = _sqlite_lock_error(primary)
            if lock is not None:
                final = SnapshotUnavailable(
                    UnavailableReason.DATABASE_LOCKED,
                    f"{lock.sqlite_errorname}: {lock}",
                    cause_chain=_describe_chain(primary),
                )
                final.__cause__ = primary
        # The raised error's traceback includes this frame: it must not keep the fairy, the
        # driver or the marker (which references the driver) alive.
        del snap, conn, fairy, dbapi, info, marker, txn
        _report(final, report)
        if final is not None:
            raise final
