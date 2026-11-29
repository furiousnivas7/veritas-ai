"""Milestone 3 retrieval contracts (ADR-003), P1 steps 2-5.

Contains the item kinds, the C6 corpus-signature record, the render configuration, the
lineage diagnostics, the snapshot document reference, the read-transaction cleanup records,
the corpus snapshot and its diagnostics, and the retrieval error types. M1/M2 contracts
(``veritas.core.contracts``) are reused, never redefined.

Unlike the M1/M2 base model, these models never strip whitespace: signature fields are
provenance identifiers and hashes and must be preserved byte for byte.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from veritas.core.contracts import DocumentFormat, Modality

if TYPE_CHECKING:
    from veritas.core.config import Settings

_SHA256 = r"^[0-9a-f]{64}$"


class _Frozen(BaseModel):
    # strict: no type coercion; frozen: hashable, immutable records; no whitespace stripping.
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ItemKind(StrEnum):
    CLAIM = "claim"
    TEXT_SPAN = "text_span"
    TABLE_ROW = "table_row"


class IntegrityKind(StrEnum):
    """Why a record cannot be served (approved P1 integrity checks I1-I9)."""

    INVALID_RECORD = "invalid_record"
    SPAN_VERSION_MISMATCH = "span_version_mismatch"
    MALFORMED_TABLE_LOCATION = "malformed_table_location"
    DUPLICATE_TABLE_CELL = "duplicate_table_cell"
    CLAIM_DOCUMENT_MISMATCH = "claim_document_mismatch"
    EVIDENCE_OUTSIDE_DOCUMENT = "evidence_outside_document"
    ROW_CELLS_INCONSISTENT = "row_cells_inconsistent"
    UNRENDERABLE_CLAIM = "unrenderable_claim"
    RUN_INCOMPLETE = "run_incomplete"


class SignatureItem(_Frozen):
    """One snapshot item's contribution to the C6 corpus signature:
    ``(item_kind, item_id, document_id, run_id, content_sha256)``.

    ``run_id`` is the claim's extraction run for claim items and the literal ``""`` for
    text-span and table-row items (which have no run). Values are kept exactly as given."""

    item_kind: ItemKind
    item_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    run_id: str
    content_sha256: str = Field(pattern=_SHA256)

    @model_validator(mode="after")
    def _run_id_rule(self) -> Self:
        if self.item_kind is ItemKind.CLAIM:
            if not self.run_id:
                raise ValueError("claim items must carry their extraction run_id")
        elif self.run_id != "":
            raise ValueError(f"{self.item_kind.value} items have no run: run_id must be ''")
        return self

    def key(self) -> tuple[str, str]:
        """The sort and uniqueness key: ``(item_kind, item_id)``."""
        return (self.item_kind.value, self.item_id)

    def as_tuple(self) -> tuple[str, str, str, str, str]:
        return (
            self.item_kind.value,
            self.item_id,
            self.document_id,
            self.run_id,
            self.content_sha256,
        )


class CorpusConfig(_Frozen):
    """Rendering-relevant configuration. It goes into the fingerprints (P4), never into the
    corpus signature."""

    renderer_version: Literal["render-1"]
    heading_context_in_span_text: bool  # R4: only True is supported by render-1
    table_header_policy: Literal["detect", "never"]
    plan_sources_contract_version: str = Field(min_length=1)

    @classmethod
    def from_settings(cls, settings: Settings) -> CorpusConfig:
        from veritas.retrieval.render import PLAN_SOURCES_CONTRACT_VERSION, RENDERER_VERSION

        return cls(
            renderer_version=RENDERER_VERSION,
            heading_context_in_span_text=True,
            table_header_policy=settings.table_header_policy,
            plan_sources_contract_version=PLAN_SOURCES_CONTRACT_VERSION,
        )


# ------------------------------------------------------------- lineage and heads


class LineageErrorKind(StrEnum):
    """Why a lineage group is excluded (ADR-003 D18, approved D6). Values sort alphabetically,
    which is the order errors are reported in."""

    BRANCH = "branch"
    CROSS_FILENAME = "cross_filename"
    CYCLE = "cycle"
    FILENAME_SPLIT = "filename_split"
    MISSING_PARENT = "missing_parent"
    NON_CONTIGUOUS = "non_contiguous"


class LineageError(_Frozen):
    """One violation of one lineage group. ``filenames`` and ``document_ids`` cover the
    whole group, sorted and unique; the whole group is excluded."""

    kind: LineageErrorKind
    filenames: tuple[str, ...]
    document_ids: tuple[str, ...]
    detail: str

    @model_validator(mode="after")
    def _sorted_unique(self) -> Self:
        for name in ("filenames", "document_ids"):
            values = getattr(self, name)
            if not values or list(values) != sorted(set(values)):
                raise ValueError(f"{name} must be non-empty, sorted and unique")
        return self


class DocumentRef(_Frozen):
    """A document of a valid lineage, as the snapshot reports it.

    ``active_run_id`` is the document's active extraction run (``active_run_ids()``) or None.
    Only the head and superseded candidates can contribute retrieval items."""

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    version: int = Field(ge=1)
    format: DocumentFormat
    is_head: bool
    superseded_by: str | None
    active_run_id: str | None

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        if self.is_head and self.active_run_id is None:
            raise ValueError("a head must have an active run")
        if self.superseded_by is not None:
            if self.is_head:
                raise ValueError("a head cannot be superseded")
            if self.active_run_id is None:
                raise ValueError("a superseded candidate must have an active run")
            if self.superseded_by == self.document_id:
                raise ValueError("a document cannot supersede itself")
        return self


# --------------------------------------------------------------------------- errors


class RetrievalError(Exception):
    """Base class for Milestone 3 retrieval errors."""


class ConfigurationError(RetrievalError):
    """The requested configuration is not supported."""


class RenderIntegrityError(RetrievalError):
    """A stored record cannot be rendered; the snapshot treats it as an integrity failure."""

    def __init__(self, kind: IntegrityKind, detail: str, item_id: str | None = None) -> None:
        super().__init__(f"{kind.value}: {detail}" + (f" ({item_id})" if item_id else ""))
        self.kind = kind
        self.detail = detail
        self.item_id = item_id


class UnrenderableClaim(RenderIntegrityError):
    """A claim that render-1 cannot represent (approved integrity check I8)."""

    def __init__(self, detail: str, item_id: str | None = None) -> None:
        super().__init__(IntegrityKind.UNRENDERABLE_CLAIM, detail, item_id)


class DuplicateItemKeyError(RetrievalError):
    """Two signature items share ``(item_kind, item_id)``; never silently de-duplicated."""

    def __init__(self, keys: list[tuple[str, str]]) -> None:
        super().__init__(f"duplicate (item_kind, item_id) keys: {keys[:5]}")
        self.keys = keys


class LineageIntegrityError(RetrievalError):
    """Strict mode: one or more lineage groups are invalid. ``errors`` is the complete,
    deterministically ordered list."""

    def __init__(self, errors: tuple[LineageError, ...]) -> None:
        summary = "; ".join(f"{e.kind.value} {list(e.document_ids)}" for e in errors[:5])
        super().__init__(f"{len(errors)} lineage error(s): {summary}")
        self.errors = errors


# ---------------------------------------------------- read transactions (P1 step 4)


class CleanupOutcome(StrEnum):
    """How a snapshot connection left the snapshot (see veritas.retrieval.transaction)."""

    RELEASED = "released"  # verified clean; ordinary check-in, confirmed by a checkin event
    RELEASED_BY_POOL = "released_by_pool"  # verified clean; the pool closed it (close event)
    CHECKIN_UNCONFIRMED = "checkin_unconfirmed"  # verified clean; check-in not confirmed
    DETACHED = "detached"  # removed from its pool record before any check-in
    HELD = "held"  # never returned; held for the life of the process
    INVALIDATION_UNCONFIRMED = "invalidation_unconfirmed"  # invalidated outside cleanup
    UNSAFE = "unsafe"  # could not be detached or held


class DriverOwner(StrEnum):
    POOL = "pool"  # returned through an ordinary check-in; never observed afterwards
    CLEANUP = "cleanup"  # no pool record references it; cleanup is the only holder
    CHECKED_OUT_HELD = "checked_out_held"  # only a held, never-returned record references it
    CHECKED_OUT_UNHELD = "checked_out_unheld"  # only a checked-out record cleanup could not hold
    UNKNOWN = "unknown"  # a returned record may still reference it


class DriverState(StrEnum):
    POOL_MANAGED = "pool_managed"
    NOT_OBSERVED = "not_observed"
    CLOSED = "closed"
    OPEN_ORPHAN = "open_orphan"
    UNKNOWN_ORPHAN = "unknown_orphan"
    OPEN_HELD = "open_held"
    UNKNOWN_HELD = "unknown_held"
    OPEN_UNHELD = "open_unheld"
    UNKNOWN_UNHELD = "unknown_unheld"


# Which driver states each owner can report. driver_closed is True exactly for CLOSED,
# False for the OPEN_* states, and None otherwise (not observed, or the probe failed).
OWNER_STATES: dict[DriverOwner, frozenset[DriverState]] = {
    DriverOwner.POOL: frozenset({DriverState.POOL_MANAGED}),
    DriverOwner.UNKNOWN: frozenset({DriverState.NOT_OBSERVED}),
    DriverOwner.CLEANUP: frozenset(
        {DriverState.CLOSED, DriverState.OPEN_ORPHAN, DriverState.UNKNOWN_ORPHAN}
    ),
    DriverOwner.CHECKED_OUT_HELD: frozenset(
        {DriverState.CLOSED, DriverState.OPEN_HELD, DriverState.UNKNOWN_HELD}
    ),
    DriverOwner.CHECKED_OUT_UNHELD: frozenset(
        {DriverState.CLOSED, DriverState.OPEN_UNHELD, DriverState.UNKNOWN_UNHELD}
    ),
}
_OPEN_STATES = frozenset({DriverState.OPEN_ORPHAN, DriverState.OPEN_HELD, DriverState.OPEN_UNHELD})


class PoolSafetyBasis(StrEnum):
    VERIFIED_BEFORE_CHECKIN = "verified_before_checkin"
    RECORD_CLEARED = "record_cleared"
    HELD_OUT_OF_POOL = "held_out_of_pool"
    NONE = "none"


class Mitigation(StrEnum):
    NONE = "none"
    IDLE_RECORDS_CLOSED = "idle_records_closed"  # best effort only, never proof of closure
    FAILED = "failed"


class UnavailableReason(StrEnum):
    POISONED = "poisoned"
    NOT_GUARDED_EXHAUSTED = "not_guarded_exhausted"
    DUPLICATE_GUARD = "duplicate_guard"
    CHECKOUT_FAILED = "checkout_failed"
    MARKER_ARM_FAILED = "marker_arm_failed"
    DATABASE_LOCKED = "database_locked"


Verification = Literal["verified", "unverified"]


@dataclass(frozen=True)
class PreReleaseState:
    """Observed while cleanup still owned the driver; None means the observation failed."""

    verified_clean: bool
    transaction_open: bool | None
    query_only: int | None
    busy_timeout: int | None

    @classmethod
    def unobserved(cls) -> PreReleaseState:
        return cls(False, None, None, None)


@dataclass(frozen=True)
class CleanupReport:
    outcome: CleanupOutcome
    pool_safe: bool
    pool_safety_basis: PoolSafetyBasis
    checkin_confirmed: bool | None
    driver_identity: str
    driver_owner: DriverOwner
    driver_closed: bool | None  # observed only while cleanup exclusively owned the driver
    driver_state: DriverState
    orphaned_driver: str | None
    pre_release: PreReleaseState
    snapshot_transaction_open: bool | None
    mitigation: Mitigation
    marker: Literal["cleared", "armed", "re_armed", "absent"]
    release_evidence: tuple[str, ...]  # pool events of this release attempt, this thread only
    slot_may_leak: bool
    closed_by: Literal["cleanup", "pool", "pool_detached_close"] | None
    errors: tuple[BaseException, ...]  # traceback frames cleared (F1)
    error_descriptions: tuple[str, ...]
    checkout_guard: Literal["verified"] = "verified"

    def __post_init__(self) -> None:
        """Owner, state and observed closure must agree; a report never claims more."""
        if self.driver_state not in OWNER_STATES[self.driver_owner]:
            raise ValueError(
                f"driver_state {self.driver_state.value} is impossible for owner "
                f"{self.driver_owner.value}"
            )
        expected = (
            True
            if self.driver_state is DriverState.CLOSED
            else False
            if self.driver_state in _OPEN_STATES
            else None
        )
        if self.driver_closed is not expected:
            raise ValueError(
                f"driver_closed={self.driver_closed} contradicts {self.driver_state.value}"
            )

    def summary(self) -> str:
        s = (
            f"snapshot cleanup: outcome={self.outcome.value} pool_safe={self.pool_safe} "
            f"basis={self.pool_safety_basis.value} checkin_confirmed={self.checkin_confirmed} "
            f"driver={self.driver_identity} owner={self.driver_owner.value} "
            f"driver_closed={self.driver_closed} driver_state={self.driver_state.value} "
            f"orphaned_driver={self.orphaned_driver} "
            f"snapshot_transaction_open={self.snapshot_transaction_open} "
            f"mitigation={self.mitigation.value} marker={self.marker} "
            f"evidence={list(self.release_evidence)} slot_may_leak={self.slot_may_leak}"
        )
        if self.marker == "re_armed":
            s += "; marker re-armed after the release attempt (earlier checkouts not prevented)"
        if not self.pool_safe:
            s += "; connection-pool safety NOT established; recover the engine"
        return s


@dataclass(frozen=True)
class PoisonRecord:
    """Why an engine refuses snapshots. Identity strings only (F1): no pool, connection or
    driver objects, so the record never keeps an engine or driver alive."""

    reason: CleanupOutcome
    poisoned_pool_identity: str
    driver_identity: str
    driver_closure: Verification
    summary: str


@dataclass(frozen=True)
class RecoveryReport:
    previous_pool_identity: str
    new_pool_identity: str
    poison_reason: CleanupOutcome  # the first poison event
    new_pool_isolated: bool  # the old driver cannot be handed out by the new pool
    driver_closure: Verification  # verified only if every cleared poison's driver was verified
    read_lock_release: Verification
    outstanding_old_pool_connections: Literal["unknown"]
    checks: tuple[str, ...]
    poisons_cleared: tuple[PoisonRecord, ...] = ()  # every poison event this recovery cleared


class SnapshotUnavailable(RetrievalError):
    """No snapshot could be started. The original exception, if any, is ``__cause__``; its
    traceback frames are cleared so nothing retains the failed checkout."""

    def __init__(
        self,
        reason: UnavailableReason,
        detail: str,
        *,
        attempts: int = 0,
        verdicts: tuple[str, ...] = (),
        cause_chain: tuple[str, ...] = (),
        quarantine_rejected: bool | None = None,
        sqlalchemy_retry_exhausted: bool = False,
        mitigation: Mitigation = Mitigation.NONE,
        poison: PoisonRecord | None = None,
    ) -> None:
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason
        self.detail = detail
        self.attempts = attempts
        self.verdicts = verdicts
        self.cause_chain = cause_chain
        self.quarantine_rejected = quarantine_rejected
        self.sqlalchemy_retry_exhausted = sqlalchemy_retry_exhausted
        self.mitigation = mitigation
        self.poison = poison


class SnapshotCleanupError(RetrievalError):
    """Cleanup needed attention and there was no primary exception to attach it to."""

    def __init__(self, report: CleanupReport) -> None:
        super().__init__(report.summary())
        self.report = report

    @property
    def outcome(self) -> CleanupOutcome:
        return self.report.outcome

    @property
    def pool_safe(self) -> bool:
        return self.report.pool_safe


class CleanupStateMismatch(RetrievalError):
    """The connection state observed before release differs from the original."""


class SchemaVersionError(RetrievalError):
    def __init__(self, found: int, expected: int) -> None:
        super().__init__(f"database schema version {found}, expected {expected}")
        self.found = found
        self.expected = expected


class RecoveryError(RetrievalError):
    """recover_engine() was called on an engine that is not poisoned, or concurrently."""


# ------------------------------------------------------- corpus snapshot (P1 step 5)


def _sorted_unique(values: tuple[str, ...]) -> bool:
    return list(values) == sorted(set(values))


class IntegrityRecord(_Frozen):
    """One integrity failure (I1-I9). ``lineage_document_ids`` and ``filenames`` (sorted,
    unique) are exactly the documents the failure excludes: the whole lineage group for a
    failure on a candidate version (or on a row that could be one), or only the row itself
    for a stored document row that can never be a candidate (no active run)."""

    kind: IntegrityKind
    document_id: str = Field(min_length=1)
    lineage_document_ids: tuple[str, ...]
    filenames: tuple[str, ...]
    item_id: str | None
    detail: str

    @model_validator(mode="after")
    def _group(self) -> Self:
        if not self.lineage_document_ids or not _sorted_unique(self.lineage_document_ids):
            raise ValueError("lineage_document_ids must be non-empty, sorted and unique")
        if self.document_id not in self.lineage_document_ids:
            raise ValueError("document_id must belong to its lineage group")
        if not _sorted_unique(self.filenames):
            raise ValueError("filenames must be sorted and unique")
        return self

    def sort_key(self) -> tuple[tuple[str, ...], str, str, str, str]:
        return (
            self.lineage_document_ids,
            self.document_id,
            self.kind.value,
            self.item_id or "",
            self.detail,
        )


HeaderStatusValue = Literal["header", "no_header", "ambiguous"]


class CorpusItem(_Frozen):
    """One retrieval item of a snapshot.

    * claim: ``item_id`` is the claim id, ``run_id`` its active run, ``span_ids`` the spans
      of its quote-role evidence in render order ``(position, evidence_id)``;
    * text_span: ``item_id`` is the span id, which is also its only ``span_ids`` entry;
    * table_row: ``item_id`` is ``row:<document_id>:<table_ref>:r<table_row>``; ``span_ids``
      are its cell spans in column order and ``header_span_ids`` the matching header cells
      (None where there is none). It has no location of its own.

    ``run_id`` is ``""`` for text spans and table rows (C6)."""

    item_kind: ItemKind
    item_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    run_id: str
    content_sha256: str = Field(pattern=_SHA256)
    text: str
    span_ids: tuple[str, ...] = Field(min_length=1)
    header_span_ids: tuple[str | None, ...] = ()
    header_status: HeaderStatusValue | None = None
    predicate: str | None = None
    modality: Modality | None = None
    subject_entity_id: str | None = None
    is_head: bool

    @model_validator(mode="after")
    def _kind_rules(self) -> Self:
        self.signature_item()  # enforces the C6 run_id rule
        claim_fields = (self.predicate, self.modality, self.subject_entity_id)
        if self.item_kind is ItemKind.CLAIM:
            if self.predicate is None or self.modality is None:
                raise ValueError("claim items carry their predicate and modality")
            if self.header_span_ids or self.header_status is not None:
                raise ValueError("claim items have no table header")
        else:
            if any(v is not None for v in claim_fields):
                raise ValueError(f"{self.item_kind.value} items have no claim fields")
        if self.item_kind is ItemKind.TEXT_SPAN:
            if self.span_ids != (self.item_id,):
                raise ValueError("a text-span item is exactly its own span")
            if self.header_span_ids or self.header_status is not None:
                raise ValueError("text-span items have no table header")
        if self.item_kind is ItemKind.TABLE_ROW:
            if self.header_status is None:
                raise ValueError("table-row items record their table's header decision")
            if len(self.header_span_ids) != len(self.span_ids):
                raise ValueError("one header entry per cell span")
        return self

    def key(self) -> tuple[str, str]:
        return (self.item_kind.value, self.item_id)

    def signature_item(self) -> SignatureItem:
        return SignatureItem(
            item_kind=self.item_kind,
            item_id=self.item_id,
            document_id=self.document_id,
            run_id=self.run_id,
            content_sha256=self.content_sha256,
        )

    def signature_tuple(self) -> tuple[str, str, str, str, str]:
        return self.signature_item().as_tuple()


class CorpusDiagnostics(_Frozen):
    """Everything the snapshot did not serve, and why. Nothing is excluded silently."""

    lineage_errors: tuple[LineageError, ...]
    integrity_errors: tuple[IntegrityRecord, ...]  # ordered by IntegrityRecord.sort_key
    pending_extraction: tuple[str, ...]  # sorted; parsed versions newer than the head
    excluded_document_ids: tuple[str, ...]  # sorted; lineage and integrity exclusions

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        keys = [r.sort_key() for r in self.integrity_errors]
        if keys != sorted(keys):
            raise ValueError("integrity_errors must be in sort_key order")
        for name in ("pending_extraction", "excluded_document_ids"):
            if not _sorted_unique(getattr(self, name)):
                raise ValueError(f"{name} must be sorted and unique")
        if set(self.pending_extraction) & set(self.excluded_document_ids):
            raise ValueError("an excluded document cannot be pending extraction")
        return self


class CorpusSnapshot(_Frozen):
    """A deterministic corpus snapshot built inside one read transaction (ADR-003 D21).

    ``items`` are sorted by ``(item_kind, item_id)`` and unique; ``corpus_signature`` is the
    C6 signature of exactly those items; every item belongs to a document in ``documents``
    and agrees with it (head flag, active run). ``timings_ms`` is diagnostic only and is
    never part of any identity."""

    schema_version: int
    config: CorpusConfig
    items: tuple[CorpusItem, ...]
    documents: dict[str, DocumentRef]
    corpus_signature: str = Field(pattern=_SHA256)
    diagnostics: CorpusDiagnostics
    timings_ms: dict[str, float]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        from veritas.retrieval.canonical import corpus_signature

        keys = [item.key() for item in self.items]
        if keys != sorted(set(keys)):
            raise ValueError("items must be sorted by (item_kind, item_id) and unique")
        if corpus_signature(item.signature_item() for item in self.items) != self.corpus_signature:
            raise ValueError("corpus_signature does not match the items")
        for document_id, ref in self.documents.items():
            if ref.document_id != document_id:
                raise ValueError(f"documents[{document_id!r}] is {ref.document_id!r}")
        if set(self.documents) & set(self.diagnostics.excluded_document_ids):
            raise ValueError("an excluded document cannot appear in documents")
        for item in self.items:
            owner = self.documents.get(item.document_id)
            if owner is None or owner.active_run_id is None:
                raise ValueError(f"{item.item_id}: document is not a snapshot candidate")
            if item.is_head is not owner.is_head:
                raise ValueError(f"{item.item_id}: is_head disagrees with its document")
            if not owner.is_head and owner.superseded_by is None:
                raise ValueError(f"{item.item_id}: document is neither head nor superseded")
            if item.item_kind is ItemKind.CLAIM and item.run_id != owner.active_run_id:
                raise ValueError(f"{item.item_id}: claim is not from the active run")
        return self

    @property
    def signature_tuples(self) -> tuple[tuple[str, str, str, str, str], ...]:
        return tuple(item.signature_tuple() for item in self.items)


class CorpusIntegrityError(RetrievalError):
    """The corpus cannot be served as checked.

    * Strict mode: one or more integrity checks failed; ``errors`` is the complete,
      deterministically ordered list.
    * Any mode: two items share ``(item_kind, item_id)`` (C6: "a duplicate always raises
      CorpusIntegrityError"); ``duplicate_keys`` lists them (sorted) and ``errors`` is empty.
      No snapshot, partial or de-duplicated, is ever returned."""

    def __init__(
        self,
        errors: tuple[IntegrityRecord, ...],
        *,
        duplicate_keys: tuple[tuple[str, str], ...] = (),
    ) -> None:
        if duplicate_keys:
            message = f"duplicate (item_kind, item_id) keys: {list(duplicate_keys[:5])}"
        else:
            summary = "; ".join(f"{e.kind.value} {e.document_id}" for e in errors[:5])
            message = f"{len(errors)} integrity error(s): {summary}"
        super().__init__(message)
        self.errors = errors
        self.duplicate_keys = duplicate_keys
