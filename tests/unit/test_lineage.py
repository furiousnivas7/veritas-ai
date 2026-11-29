"""P1 step 3: lineage validation (ADR-003 D18, approved D6). Fails closed, deterministic."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from corpus_factories import raw_corpus, record
from docx import Document as DocxDocument
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from veritas.core.contracts import DocumentFormat, DocumentStatus
from veritas.core.db import make_session_factory
from veritas.ingestion.service import IngestionService
from veritas.retrieval.contracts import LineageError, LineageIntegrityError
from veritas.retrieval.contracts import LineageErrorKind as K
from veritas.retrieval.lineage import DocumentRecord, load_document_records, validate_lineages

A1, A2, A3 = "DOC-00000000a001", "DOC-00000000a002", "DOC-00000000a003"
B1, B2 = "DOC-00000000b001", "DOC-00000000b002"
C1, C2 = "DOC-00000000c001", "DOC-00000000c002"
D1, D2 = "DOC-00000000d001", "DOC-00000000d002"
GHOST = "DOC-00000000ffff"


def errors(records: list[DocumentRecord]) -> list[tuple[K, list[str], list[str]]]:
    return [
        (e.kind, list(e.filenames), list(e.document_ids)) for e in validate_lineages(records).errors
    ]


# --------------------------------------------------------------------- valid lineages


def test_valid_chains_of_one_two_and_three_versions() -> None:
    result = validate_lineages(
        [record(A1, "a.pdf", 1), record(B1, "b.pdf", 1), record(B2, "b.pdf", 2, B1),
         record(C1, "c.pdf", 1), record(C2, "c.pdf", 2, C1)]
        + [record("DOC-00000000c003", "c.pdf", 3, C2)]
    )  # fmt: skip
    assert result.errors == () and result.excluded_document_ids == ()
    assert [(c.filename, [d.version for d in c.documents]) for c in result.valid] == [
        ("a.pdf", [1]),
        ("b.pdf", [1, 2]),
        ("c.pdf", [1, 2, 3]),
    ]


def test_isolated_documents_are_their_own_lineages_in_document_id_order() -> None:
    result = validate_lineages([record(B1, "b.pdf", 1), record(A1, "a.pdf", 1)])
    assert [c.documents[0].document_id for c in result.valid] == [A1, B1]


def test_chain_built_by_ingestion_service_is_valid(
    ingestion: IngestionService, sessions: sessionmaker[Session], tmp_path: Path
) -> None:
    """The only M1 lineage writer produces exactly what validation accepts."""
    for n in range(3):
        doc = DocxDocument()
        doc.add_paragraph(f"Budget report, revision {n}.")
        path = tmp_path / f"upload-{n}.docx"
        doc.save(str(path))
        ingestion.ingest(path, filename="budget.docx")
    result = validate_lineages(load_document_records(sessions))  # the factory ingestion uses
    assert result.errors == ()
    (chain,) = result.valid
    assert chain.filename == "budget.docx"
    assert [d.version for d in chain.documents] == [1, 2, 3]
    assert chain.documents[0].supersedes is None
    assert [d.supersedes for d in chain.documents[1:]] == [
        chain.documents[0].document_id,
        chain.documents[1].document_id,
    ]
    assert {d.format for d in chain.documents} == {DocumentFormat.DOCX}
    assert {d.status for d in chain.documents} == {DocumentStatus.REGISTERED}


# ------------------------------------------------------------------ each violation


def test_branch() -> None:
    assert errors(
        [record(A1, "a.pdf", 1), record(A2, "a.pdf", 2, A1), record(A3, "a.pdf", 3, A1)]
    ) == [(K.BRANCH, ["a.pdf"], [A1, A2, A3]), (K.NON_CONTIGUOUS, ["a.pdf"], [A1, A2, A3])]


def test_cross_filename_link_into_a_chain() -> None:
    assert errors(
        [record(A1, "a.pdf", 1), record(A2, "a.pdf", 2, A1), record(B1, "b.pdf", 1, A1)]
    ) == [
        (K.BRANCH, ["a.pdf", "b.pdf"], [A1, A2, B1]),
        (K.CROSS_FILENAME, ["a.pdf", "b.pdf"], [A1, A2, B1]),
        (K.NON_CONTIGUOUS, ["a.pdf", "b.pdf"], [A1, A2, B1]),
    ]


@pytest.mark.parametrize(
    "records",
    [
        [record(A1, "a.pdf", 1, A2), record(A2, "a.pdf", 2, A1)],
        [record(A1, "a.pdf", 1, A1)],
    ],
    ids=["two-cycle", "self-loop"],
)
def test_cycle(records: list[DocumentRecord]) -> None:
    ids = sorted(r.document_id for r in records)
    assert errors(records) == [(K.CYCLE, ["a.pdf"], ids), (K.NON_CONTIGUOUS, ["a.pdf"], ids)]


def test_filename_split_never_leaves_a_stale_head() -> None:
    """A3 has no link: the A1 <- A2 chain must not be served as current."""
    result = validate_lineages(
        [record(A1, "a.pdf", 1), record(A2, "a.pdf", 2, A1), record(A3, "a.pdf", 3)]
    )
    assert [(e.kind, list(e.document_ids)) for e in result.errors] == [
        (K.FILENAME_SPLIT, [A1, A2, A3]),
        (K.NON_CONTIGUOUS, [A1, A2, A3]),
    ]
    assert result.valid == () and result.excluded_document_ids == (A1, A2, A3)


def test_missing_parent_alone() -> None:
    assert errors([record(A1, "a.pdf", 1, GHOST)]) == [
        (K.MISSING_PARENT, ["a.pdf"], [A1]),
        (K.NON_CONTIGUOUS, ["a.pdf"], [A1]),
    ]


def test_missing_parent_in_a_chain_also_splits_it() -> None:
    assert [k for k, _, _ in errors([record(A1, "a.pdf", 1), record(A2, "a.pdf", 2, GHOST)])] == [
        K.FILENAME_SPLIT,
        K.MISSING_PARENT,
        K.NON_CONTIGUOUS,
    ]


@pytest.mark.parametrize(
    "records",
    [
        [record(A1, "a.pdf", 1), record(A3, "a.pdf", 3, A1)],
        [record(A2, "a.pdf", 2)],
        [record(A1, "a.pdf", 1, GHOST)],
    ],
    ids=["gap", "no-version-1", "version-1-with-parent"],
)
def test_non_contiguous(records: list[DocumentRecord]) -> None:
    assert K.NON_CONTIGUOUS in {k for k, _, _ in errors(records)}


def test_gap_alone_is_only_non_contiguous() -> None:
    assert [k for k, _, _ in errors([record(A1, "a.pdf", 1), record(A3, "a.pdf", 3, A1)])] == [
        K.NON_CONTIGUOUS
    ]


def test_duplicate_versions_are_rejected() -> None:
    """UNIQUE(filename, version) prevents this in SQLite; validation still fails closed."""
    kinds = [k for k, _, _ in errors([record(A1, "a.pdf", 1), record(A2, "a.pdf", 1)])]
    assert kinds == [K.FILENAME_SPLIT, K.NON_CONTIGUOUS]


# ------------------------------------------------- transitive filename-wide closure

TRANSITIVE = [
    record(A1, "a.pdf", 1), record(A2, "a.pdf", 2, A1),  # valid on its own
    record(B1, "b.pdf", 1), record(B2, "b.pdf", 2, A2),  # B2 links into a.pdf; B1 detached
    record(C1, "c.pdf", 1, B1), record(C2, "c.pdf", 2, C1),  # C1 links into b.pdf
    record(D1, "d.pdf", 1), record(D2, "d.pdf", 2, D1),  # unrelated, valid
]  # fmt: skip
GROUP = sorted([A1, A2, B1, B2, C1, C2])
EXPECTED = [
    (K.CROSS_FILENAME, ["a.pdf", "b.pdf", "c.pdf"], GROUP),
    (K.FILENAME_SPLIT, ["a.pdf", "b.pdf", "c.pdf"], GROUP),
    (K.NON_CONTIGUOUS, ["a.pdf", "b.pdf", "c.pdf"], GROUP),
]


def test_cross_filename_and_detached_documents_exclude_the_transitive_group() -> None:
    result = validate_lineages(TRANSITIVE)
    assert errors(TRANSITIVE) == EXPECTED
    assert result.excluded_document_ids == tuple(GROUP)
    assert [(c.filename, [d.document_id for d in c.documents]) for c in result.valid] == [
        ("d.pdf", [D1, D2])
    ]


@pytest.mark.parametrize("seed", range(20))
def test_results_are_independent_of_input_order(seed: int) -> None:
    shuffled = TRANSITIVE[:]
    random.Random(seed).shuffle(shuffled)
    assert validate_lineages(shuffled) == validate_lineages(TRANSITIVE)


def test_several_invalid_groups_are_ordered_by_smallest_document_id() -> None:
    records = [record(D1, "d.pdf", 1, GHOST), record(B1, "b.pdf", 2), record(C1, "c.pdf", 1)]
    assert [(k, ids) for k, _, ids in errors(records)] == [
        (K.NON_CONTIGUOUS, [B1]),
        (K.MISSING_PARENT, [D1]),
        (K.NON_CONTIGUOUS, [D1]),
    ]


# ------------------------------------------------------------ strict mode, contract


def test_strict_mode_raises_every_error_in_order() -> None:
    with pytest.raises(LineageIntegrityError) as err:
        validate_lineages(TRANSITIVE, strict=True)
    assert [(e.kind, list(e.filenames), list(e.document_ids)) for e in err.value.errors] == EXPECTED
    assert err.value.errors == validate_lineages(TRANSITIVE).errors


def test_strict_mode_returns_normally_when_everything_is_valid() -> None:
    assert validate_lineages([record(A1, "a.pdf", 1)], strict=True).errors == ()


def test_duplicate_document_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate document_id"):
        validate_lineages([record(A1, "a.pdf", 1), record(A1, "b.pdf", 1)])


@pytest.mark.parametrize(
    ("filenames", "ids"),
    [(("b.pdf", "a.pdf"), (A1,)), (("a.pdf", "a.pdf"), (A1,)), (("a.pdf",), (A2, A1)), ((), (A1,))],
)  # fmt: skip
def test_lineage_error_requires_sorted_unique_values(
    filenames: tuple[str, ...], ids: tuple[str, ...]
) -> None:
    with pytest.raises(ValidationError, match="sorted and unique"):
        LineageError(kind=K.CYCLE, filenames=filenames, document_ids=ids, detail="x")


# ------------------------------------------------------------------------- loader


def test_loader_reads_the_real_schema_in_document_id_order(tmp_path: Path) -> None:
    engine = raw_corpus(
        tmp_path / "l.sqlite3",
        [(B1, "b.pdf", 1, None, "registered"), (A2, "a.pdf", 2, A1, "failed"),
         (A1, "a.pdf", 1, None, "parsed")],
    )  # fmt: skip
    records = load_document_records(make_session_factory(engine))
    assert records == [
        DocumentRecord(A1, "a.pdf", 1, None, DocumentStatus.PARSED, DocumentFormat.PDF),
        DocumentRecord(A2, "a.pdf", 2, A1, DocumentStatus.FAILED, DocumentFormat.PDF),
        DocumentRecord(B1, "b.pdf", 1, None, DocumentStatus.REGISTERED, DocumentFormat.PDF),
    ]


def test_loader_rejects_values_outside_the_m1_enums(tmp_path: Path) -> None:
    engine = raw_corpus(tmp_path / "l.sqlite3", [(A1, "a.pdf", 1, None, "archived")])
    with pytest.raises(ValueError, match=f"document {A1}: unsupported stored value"):
        load_document_records(make_session_factory(engine))
