"""P1 step 3: version-head selection (ADR-003 D3) and DocumentRef invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
from corpus_factories import raw_corpus, record
from pydantic import ValidationError

import veritas.retrieval.heads as heads
from veritas.core.contracts import DocumentFormat, DocumentStatus
from veritas.core.db import make_session_factory
from veritas.retrieval.contracts import DocumentRef
from veritas.retrieval.contracts import LineageErrorKind as K
from veritas.retrieval.heads import resolve_heads, select_heads
from veritas.retrieval.lineage import load_document_records, validate_lineages

A1, A2, A3, A4 = "DOC-00000000a001", "DOC-00000000a002", "DOC-00000000a003", "DOC-00000000a004"
B1, B2 = "DOC-00000000b001", "DOC-00000000b002"
X1, X3 = "DOC-00000000e001", "DOC-00000000e003"
PARSED, REGISTERED, FAILED = DocumentStatus.PARSED, DocumentStatus.REGISTERED, DocumentStatus.FAILED
T = "2026-01-01 00:00:00.000000"


def chain_a(*statuses: DocumentStatus) -> list:  # type: ignore[type-arg]
    ids = [A1, A2, A3, A4]
    return [
        record(ids[k], "a.pdf", k + 1, ids[k - 1] if k else None, status)
        for k, status in enumerate(statuses)
    ]


def refs(selection: heads.HeadSelection) -> dict[str, tuple[bool, str | None, str | None]]:
    return {
        r.document_id: (r.is_head, r.superseded_by, r.active_run_id) for r in selection.documents
    }


# ----------------------------------------------------------------- head selection


def test_head_is_the_highest_parsed_version_with_an_active_run() -> None:
    selection = select_heads(
        validate_lineages(chain_a(PARSED, PARSED, PARSED)), {A1: "RUN-1", A2: "RUN-2"}
    )
    assert selection.heads == (A2,)
    assert refs(selection) == {
        A1: (False, A2, "RUN-1"),  # superseded candidate
        A2: (True, None, "RUN-2"),  # head
        A3: (False, None, None),  # newer, parsed, no run: pending
    }
    assert selection.candidates == (A1, A2)
    assert selection.pending_extraction == (A3,)


def test_previous_version_stays_head_until_the_new_one_has_a_run() -> None:
    before = select_heads(validate_lineages(chain_a(PARSED, PARSED)), {A1: "RUN-1"})
    after = select_heads(validate_lineages(chain_a(PARSED, PARSED)), {A1: "RUN-1", A2: "RUN-2"})
    assert (before.heads, before.pending_extraction) == ((A1,), (A2,))
    assert (after.heads, after.pending_extraction) == ((A2,), ())
    assert after.document(A1).superseded_by == A2


def test_older_parsed_version_without_a_run_is_metadata_only() -> None:
    selection = select_heads(validate_lineages(chain_a(PARSED, PARSED)), {A2: "RUN-2"})
    assert refs(selection)[A1] == (False, None, None)
    assert selection.candidates == (A2,) and selection.pending_extraction == ()


def test_no_head_makes_every_parsed_version_pending() -> None:
    selection = select_heads(validate_lineages(chain_a(PARSED, REGISTERED, PARSED, FAILED)), {})
    assert selection.heads == () and selection.candidates == ()
    assert selection.pending_extraction == (A1, A3)  # registered and failed are not pending
    assert {r.document_id for r in selection.documents} == {A1, A2, A3, A4}


def test_registered_and_failed_documents_are_never_candidates() -> None:
    """Even with a run attached (only possible through raw writes)."""
    selection = select_heads(
        validate_lineages(chain_a(PARSED, REGISTERED, FAILED)),
        {A1: "RUN-1", A2: "RUN-2", A3: "RUN-3"},
    )
    assert selection.heads == (A1,) and selection.candidates == (A1,)
    assert refs(selection)[A2] == (False, None, "RUN-2")
    assert refs(selection)[A3] == (False, None, "RUN-3")
    assert selection.pending_extraction == ()


# ----------------------------------------------- representation and exclusion rules


def test_every_valid_lineage_document_is_represented_in_order() -> None:
    records = chain_a(PARSED, FAILED, PARSED) + [record(B1, "b.pdf", 1, None, REGISTERED)]
    selection = select_heads(validate_lineages(records), {A3: "RUN-3"})
    assert [(r.document_id, r.version) for r in selection.documents] == [
        (A1, 1), (A2, 2), (A3, 3), (B1, 1),
    ]  # fmt: skip
    assert all(r.format is DocumentFormat.PDF and r.filename for r in selection.documents)


def test_excluded_groups_appear_only_in_diagnostics() -> None:
    records = chain_a(PARSED) + [
        record(X1, "x.pdf", 1, None, PARSED),
        record(X3, "x.pdf", 3, X1, PARSED),  # gap: excluded
    ]
    selection = select_heads(validate_lineages(records), {A1: "RUN-1", X1: "R", X3: "R"})
    assert {r.document_id for r in selection.documents} == {A1}
    assert selection.excluded_document_ids == (X1, X3)
    assert [e.kind for e in selection.lineage_errors] == [K.NON_CONTIGUOUS]
    assert X1 not in selection.candidates + selection.pending_extraction


def test_document_ref_invariants_hold_for_every_document() -> None:
    selection = select_heads(
        validate_lineages(chain_a(PARSED, PARSED, REGISTERED, PARSED)),
        {A1: "RUN-1", A2: "RUN-2", A3: "RUN-3"},
    )
    for ref in selection.documents:
        if ref.is_head:
            assert ref.active_run_id is not None and ref.superseded_by is None
        if ref.superseded_by is not None:
            assert ref.active_run_id is not None and not ref.is_head
            assert ref.superseded_by in selection.heads
    assert selection.heads == (A2,) and selection.pending_extraction == (A4,)


@pytest.mark.parametrize(
    "fields",
    [
        {"is_head": True, "superseded_by": None, "active_run_id": None},
        {"is_head": True, "superseded_by": A2, "active_run_id": "R"},
        {"is_head": False, "superseded_by": A2, "active_run_id": None},
        {"is_head": False, "superseded_by": A1, "active_run_id": "R"},
    ],
    ids=["head-without-run", "head-superseded", "superseded-without-run", "self-superseded"],
)
def test_document_ref_rejects_invalid_states(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DocumentRef(
            document_id=A1, filename="a.pdf", version=1, format=DocumentFormat.PDF, **fields
        )  # type: ignore[arg-type]


# ------------------------------------------- active runs through active_run_ids()


def db_selection(tmp_path: Path, docs: list, runs: list) -> heads.HeadSelection:  # type: ignore[type-arg]
    sessions = make_session_factory(raw_corpus(tmp_path / "h.sqlite3", docs, runs))
    return resolve_heads(sessions, validate_lineages(load_document_records(sessions)))


def test_failed_only_runs_leave_no_head(tmp_path: Path) -> None:
    selection = db_selection(
        tmp_path,
        [(A1, "a.pdf", 1, None, "parsed")],
        [("RUN-f1", A1, "failed", T), ("RUN-f2", A1, "failed", "2026-02-01 00:00:00.000000")],
    )
    assert selection.heads == () and selection.pending_extraction == (A1,)
    assert refs(selection)[A1] == (False, None, None)


def test_partial_runs_are_eligible_and_newer_partial_wins(tmp_path: Path) -> None:
    selection = db_selection(
        tmp_path,
        [(A1, "a.pdf", 1, None, "parsed")],
        [("RUN-c", A1, "completed", T), ("RUN-p", A1, "partial", "2026-02-01 00:00:00.000000")],
    )
    assert selection.heads == (A1,) and selection.document(A1).active_run_id == "RUN-p"


def test_active_run_tie_break_reaches_the_head(tmp_path: Path) -> None:
    selection = db_selection(
        tmp_path,
        [(A1, "a.pdf", 1, None, "parsed")],
        [("RUN-000a", A1, "completed", T), ("RUN-000b", A1, "completed", T)],
    )
    assert selection.document(A1).active_run_id == "RUN-000b"


def test_resolve_heads_reads_runs_only_through_active_run_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = [
        (A1, "a.pdf", 1, None, "parsed"), (A2, "a.pdf", 2, A1, "parsed"),
        (X1, "x.pdf", 1, None, "parsed"), (X3, "x.pdf", 3, X1, "parsed"),  # excluded lineage
        (B1, "b.pdf", 1, None, "registered"),
    ]  # fmt: skip
    runs = [("RUN-a1", A1, "completed", T), ("RUN-x1", X1, "completed", T)]
    calls: list[list[str]] = []
    real = heads.active_run_ids

    def spy(sessions, document_ids=None):  # type: ignore[no-untyped-def]
        calls.append(sorted(document_ids))
        return real(sessions, document_ids)

    monkeypatch.setattr(heads, "active_run_ids", spy)
    selection = db_selection(tmp_path, docs, runs)
    assert calls == [[A1, A2, B1]]  # valid lineages only; never the excluded group
    assert selection.heads == (A1,) and selection.pending_extraction == (A2,)
    assert selection.excluded_document_ids == (X1, X3)
