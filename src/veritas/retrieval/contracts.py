"""Milestone 3 retrieval contracts (ADR-003), P1 steps 2-3.

Contains the item kinds, the C6 corpus-signature record, the render configuration, the
lineage diagnostics, the snapshot document reference and the retrieval error types. Corpus
and snapshot contracts arrive with the steps that use them. M1/M2 contracts
(``veritas.core.contracts``) are reused, never redefined.

Unlike the M1/M2 base model, these models never strip whitespace: signature fields are
provenance identifiers and hashes and must be preserved byte for byte.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from veritas.core.contracts import DocumentFormat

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
