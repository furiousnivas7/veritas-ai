"""Render-1: the frozen text representation of retrieval items (ADR-003, P1).

Render-1 is v3 §5 as amended before its first implementation: explicit negation, one-sided
periods, literal newline separators, heading path only for text spans, and quote ordering by
stored evidence position. Its output is frozen: any byte-level change to any output requires
a new ``RENDERER_VERSION``, which changes every content hash.

Claims::

    {subject} | {predicate, "_" -> " "} | {object}[ | negated][ | {modality}][ | {from}..{to}]
    {quote}
    ...

Text spans: ``span.text + "\\n" + " > ".join(heading_path)``.
Table rows: ``unit.context + "\\n" + unit.text``.
Content hash: SHA-256 of ``canonical_json({"renderer_version": ..., "text": ...})``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from veritas.core.contracts import Claim, EvidenceRole, Modality, Quantity
from veritas.extraction.sources import SourceUnit
from veritas.retrieval.canonical import CanonicalJsonError, canonical_sha256
from veritas.retrieval.contracts import (
    ConfigurationError,
    CorpusConfig,
    IntegrityKind,
    RenderIntegrityError,
    UnrenderableClaim,
)

RENDERER_VERSION: Final = "render-1"
# The version of the M2 plan_sources() contract render-1 relies on (recorded in fingerprints).
PLAN_SOURCES_CONTRACT_VERSION: Final = "m2-plan_sources-1"


def check_render_config(config: CorpusConfig) -> None:
    """Raise ConfigurationError for any configuration render-1 does not define."""
    if config.renderer_version != RENDERER_VERSION:
        raise ConfigurationError(f"unsupported renderer {config.renderer_version!r}")
    if not config.heading_context_in_span_text:
        raise ConfigurationError(
            "render-1 defines text spans only with heading context "
            "(heading_context_in_span_text=True)"
        )
    if config.plan_sources_contract_version != PLAN_SOURCES_CONTRACT_VERSION:
        raise ConfigurationError(
            f"unsupported plan_sources contract {config.plan_sources_contract_version!r}"
        )


def _require_utf8(text: str, item_id: str | None) -> str:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as e:
        raise RenderIntegrityError(
            IntegrityKind.INVALID_RECORD,
            f"text is not valid UTF-8 ({e.reason} at position {e.start})",
            item_id,
        ) from e
    return text


def _render_object(claim: Claim) -> str:
    obj = claim.object
    if isinstance(obj, Quantity):
        value = format(obj.value, "f")
        if obj.currency is not None and obj.unit is not None:
            raise UnrenderableClaim(
                f"quantity has both currency {obj.currency!r} and unit {obj.unit!r}",
                claim.claim_id,
            )
        if obj.currency is not None:
            return f"{obj.currency} {value}"
        if obj.unit is not None:
            return f"{value} {obj.unit}"
        return value
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, str):
        return obj
    raise UnrenderableClaim(f"unsupported object type {type(obj).__name__}", claim.claim_id)


def _ordered_quotes(claim: Claim, positions: Mapping[str, int]) -> list[str]:
    """Quote-role evidence texts ordered by ``(stored position, evidence_id)``. Only quote
    evidence is rendered, so only quote evidence needs a valid position; positions of scope
    and header evidence are never read."""
    quote_evidence = [e for e in claim.evidence if e.role is EvidenceRole.QUOTE]
    if not quote_evidence:
        raise UnrenderableClaim("claim has no quote-role evidence", claim.claim_id)
    keyed: list[tuple[tuple[int, str], str]] = []
    for evidence in quote_evidence:
        position = positions.get(evidence.evidence_id)
        if position is None:
            raise UnrenderableClaim(
                f"evidence {evidence.evidence_id} has no stored position", claim.claim_id
            )
        if isinstance(position, bool) or not isinstance(position, int):
            raise UnrenderableClaim(
                f"evidence {evidence.evidence_id} has a non-integer position {position!r}",
                claim.claim_id,
            )
        keyed.append(((position, evidence.evidence_id), evidence.quote))
    keyed.sort(key=lambda pair: pair[0])
    return [quote for _, quote in keyed]


def render_claim(claim: Claim, positions: Mapping[str, int]) -> str:
    """Render-1 text of a claim. ``positions`` maps evidence_id to the stored
    ``evidence.position``; every quote-role evidence item must have a valid integer position.
    Entries for other evidence, or for ids not in the claim, are ignored."""
    line = f"{claim.subject} | {claim.predicate.replace('_', ' ')} | {_render_object(claim)}"
    if claim.negated:
        line += " | negated"
    if claim.modality is not Modality.UNKNOWN:
        line += f" | {claim.modality.value}"
    if claim.valid_from is not None or claim.valid_to is not None:
        line += f" | {claim.valid_from or ''}..{claim.valid_to or ''}"
    quotes = _ordered_quotes(claim, positions)
    return _require_utf8(line + "\n" + "\n".join(quotes), claim.claim_id)


def render_text_unit(unit: SourceUnit, config: CorpusConfig) -> str:
    """Render-1 text of an M2 text unit: the span text, a mandatory newline, then the heading
    path (retrieval context only, never evidence). For every format, including XLSX, only the
    heading path is used; the M2 sheet prefix is not."""
    check_render_config(config)
    if unit.kind != "text" or len(unit.spans) != 1:
        raise RenderIntegrityError(
            IntegrityKind.INVALID_RECORD,
            f"expected a text unit with exactly one span, got {unit.kind} "
            f"with {len(unit.spans)} spans",
        )
    span = unit.spans[0]
    if span.location is None:
        raise RenderIntegrityError(
            IntegrityKind.INVALID_RECORD, "text span has no location", span.span_id
        )
    if unit.text != span.text:
        raise RenderIntegrityError(
            IntegrityKind.INVALID_RECORD, "text unit does not match its span text", span.span_id
        )
    text = span.text + "\n" + " > ".join(span.location.heading_path)
    return _require_utf8(text, span.span_id)


def render_row_unit(unit: SourceUnit) -> str:
    """Render-1 text of an M2 table-row unit: its context (sheet and heading path, plus the
    column labels when the table has a header), a mandatory newline, then M2's row text."""
    if unit.kind != "table_row" or not unit.spans:
        raise RenderIntegrityError(
            IntegrityKind.INVALID_RECORD,
            f"expected a table-row unit with cell spans, got {unit.kind} "
            f"with {len(unit.spans)} spans",
        )
    return _require_utf8(unit.context + "\n" + unit.text, unit.spans[0].span_id)


def content_sha256(text: str) -> str:
    """SHA-256 of ``canonical_json({"renderer_version": RENDERER_VERSION, "text": text})``
    as strict UTF-8. Exactly these two keys; no provenance or other metadata."""
    try:
        return canonical_sha256({"renderer_version": RENDERER_VERSION, "text": text})
    except CanonicalJsonError as e:
        raise RenderIntegrityError(
            IntegrityKind.INVALID_RECORD, f"text cannot be hashed: {e}"
        ) from e
