"""Version-head selection (ADR-003 D3, P1 step 3).

Within each valid lineage:

* **candidates** are versions with status ``parsed`` and an active extraction run
  (``active_run_ids()``: latest ``completed`` or ``partial`` run);
* the **head** is the candidate with the highest version, so the previous version stays
  active until a newer parsed version has an eligible run;
* every other candidate is **superseded** by the head (``superseded_by``);
* **pending extraction**: parsed versions newer than the head, or every parsed version when
  the lineage has no head. They contribute no retrieval items.

Registered and failed documents are reported as metadata only: never candidates, never pending.
Every document of a valid lineage appears in ``documents``; documents of excluded lineages
appear only in ``excluded_document_ids`` (with ``lineage_errors``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from veritas.core.contracts import DocumentStatus
from veritas.extraction.repository import active_run_ids
from veritas.retrieval.contracts import DocumentRef, LineageError
from veritas.retrieval.lineage import DocumentRecord, Lineage, LineageResult


@dataclass(frozen=True)
class HeadSelection:
    documents: tuple[DocumentRef, ...]  # lineage order, then version ascending
    heads: tuple[str, ...]  # head document_ids, in lineage order
    candidates: tuple[str, ...]  # heads and superseded candidates, sorted
    pending_extraction: tuple[str, ...]  # sorted
    lineage_errors: tuple[LineageError, ...]
    excluded_document_ids: tuple[str, ...]  # sorted

    def document(self, document_id: str) -> DocumentRef:
        for ref in self.documents:
            if ref.document_id == document_id:
                return ref
        raise KeyError(document_id)


def select_heads(lineage: LineageResult, active: Mapping[str, str]) -> HeadSelection:
    """Pure head selection over validated lineages. ``active`` maps document_id to its
    active run id (as returned by ``active_run_ids()``)."""
    documents: list[DocumentRef] = []
    heads: list[str] = []
    candidates: list[str] = []
    pending: list[str] = []
    for chain in lineage.valid:
        refs, head, chain_candidates, chain_pending = _select(chain, active)
        documents.extend(refs)
        if head is not None:
            heads.append(head)
        candidates.extend(chain_candidates)
        pending.extend(chain_pending)
    return HeadSelection(
        documents=tuple(documents),
        heads=tuple(heads),
        candidates=tuple(sorted(candidates)),
        pending_extraction=tuple(sorted(pending)),
        lineage_errors=lineage.errors,
        excluded_document_ids=lineage.excluded_document_ids,
    )


def _select(
    chain: Lineage, active: Mapping[str, str]
) -> tuple[list[DocumentRef], str | None, list[str], list[str]]:
    docs: Sequence[DocumentRecord] = chain.documents  # version ascending (validated 1..n)
    eligible = [d for d in docs if d.status is DocumentStatus.PARSED and d.document_id in active]
    eligible_ids = {d.document_id for d in eligible}
    head = max(eligible, key=lambda d: d.version) if eligible else None
    head_version = head.version if head is not None else 0
    refs = [
        DocumentRef(
            document_id=d.document_id,
            filename=d.filename,
            version=d.version,
            format=d.format,
            is_head=head is not None and d.document_id == head.document_id,
            superseded_by=(
                head.document_id
                if head is not None
                and d.document_id in eligible_ids
                and d.document_id != head.document_id
                else None
            ),
            active_run_id=active.get(d.document_id),
        )
        for d in docs
    ]
    pending = [
        d.document_id
        for d in docs
        if d.status is DocumentStatus.PARSED and d.version > head_version
    ]
    return (
        refs,
        head.document_id if head is not None else None,
        [d.document_id for d in eligible],
        pending,
    )


def resolve_heads(sessions: sessionmaker[Session], lineage: LineageResult) -> HeadSelection:
    """Head selection with active runs read through ``active_run_ids()`` (the single
    definition of the active run), for the documents of valid lineages only."""
    ids = [d.document_id for chain in lineage.valid for d in chain.documents]
    return select_heads(lineage, active_run_ids(sessions, ids))
