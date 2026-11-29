"""P1 step 5: CorpusSnapshot construction (ADR-003 D2-D5, D16, D18, D21; C6; I1-I9).

Every corpus is a temporary SQLite file written through the real M1/M2 code paths
(save_parse, ExtractionService + save_run); corruptions M1/M2 never produce are raw SQL
writes with foreign keys off. The production database is never opened.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from corpus_factories import add_version, extract, raw_sql
from factories import llm_claim, llm_json, span, xlsx_table
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

import veritas.retrieval.corpus as corpus
import veritas.retrieval.transaction as tx
from veritas.core.contracts import DocumentFormat, DocumentSpan, SpanKind
from veritas.core.db import make_engine, make_session_factory
from veritas.core.migrations import SCHEMA_VERSION
from veritas.extraction.sources import SourceUnit, plan_sources
from veritas.ingestion.service import IngestionService
from veritas.parsing.repository import load_spans
from veritas.retrieval.canonical import canonical_sha256, corpus_signature
from veritas.retrieval.contracts import (
    CleanupOutcome,
    CleanupReport,
    ConfigurationError,
    CorpusConfig,
    CorpusIntegrityError,
    CorpusSnapshot,
    IntegrityKind,
    ItemKind,
    LineageErrorKind,
    LineageIntegrityError,
)
from veritas.retrieval.corpus import build_snapshot
from veritas.retrieval.render import (
    PLAN_SOURCES_CONTRACT_VERSION,
    RENDERER_VERSION,
    content_sha256,
    render_row_unit,
)

CONFIG = CorpusConfig(
    renderer_version=RENDERER_VERSION,
    heading_context_in_span_text=True,
    table_header_policy="detect",
    plan_sources_contract_version=PLAN_SOURCES_CONTRACT_VERSION,
)
A1, A2, A3 = "DOC-0000000000a1", "DOC-0000000000a2", "DOC-0000000000a3"
B1, X1 = "DOC-0000000000b1", "DOC-0000000000c1"
TEXT = "Project Alpha received an approved allocation of LKR 5 million in January 2025."
GOOD = llm_json([llm_claim()])
EMPTY = llm_json([])
TABLE = "#/tables/0"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "corpus.sqlite3"


@pytest.fixture
def engine(db: Path) -> Iterator[Engine]:
    e = make_engine(f"sqlite:///{db}")
    yield e
    e.dispose()


@pytest.fixture
def sessions(engine: Engine) -> sessionmaker[Session]:
    return make_session_factory(engine)


@pytest.fixture
def reports(monkeypatch: pytest.MonkeyPatch) -> list[CleanupReport]:
    captured: list[CleanupReport] = []
    monkeypatch.setattr(tx, "_publish", captured.append)
    return captured


def alpha_spans(doc: str, text: str = TEXT, *, cells: bool = False) -> list[DocumentSpan]:
    spans = [
        span(doc, "#/texts/0", text, order=0, heading_path=["2. Project Alpha"]),
        span(doc, "#/texts/1", "Unlocated note.", order=1, located=False),
        span(doc, "#/texts/2", "   ", order=2),
    ]
    if cells:
        for i, (r, c, value) in enumerate([(0, 0, "Name"), (0, 1, "Budget"),
                                            (1, 0, "Alpha"), (1, 1, "5000000")]):  # fmt: skip
            spans.append(
                span(doc, TABLE, value, kind=SpanKind.TABLE_CELL, order=3 + i, table=(TABLE, r, c))
            )
    return spans


def alpha(
    sessions: sessionmaker[Session],
    doc: str,
    version: int = 1,
    supersedes: str | None = None,
    *,
    filename: str = "alpha.pdf",
    reply: str | None = GOOD,
    cells: bool = False,
) -> str | None:
    """A parsed version of a document and, unless reply is None, one extraction run."""
    add_version(
        sessions, doc, filename, version, alpha_spans(doc, cells=cells), supersedes=supersedes
    )
    return extract(sessions, doc, reply).run_id if reply is not None else None


def snap(engine: Engine, config: CorpusConfig = CONFIG, **kw: Any) -> CorpusSnapshot:
    return build_snapshot(engine, config, **kw)


def items_of(s: CorpusSnapshot, document_id: str) -> list[Any]:
    return [i for i in s.items if i.document_id == document_id]


def kinds(s: CorpusSnapshot) -> dict[ItemKind, int]:
    out: dict[ItemKind, int] = {}
    for i in s.items:
        out[i.item_kind] = out.get(i.item_kind, 0) + 1
    return out


def same_content(a: CorpusSnapshot, b: CorpusSnapshot) -> bool:
    return (a.items, a.documents, a.corpus_signature, a.diagnostics) == (
        b.items,
        b.documents,
        b.corpus_signature,
        b.diagnostics,
    )


def set_started(db: Path, run_id: str, started_at: str) -> None:
    raw_sql(
        db, ("UPDATE extraction_runs SET started_at = ? WHERE run_id = ?", (started_at, run_id))
    )


# ===================================================================== basics


def test_empty_corpus(engine: Engine, reports: list[CleanupReport]) -> None:
    s = snap(engine)
    assert s.items == () and s.documents == {}
    assert s.corpus_signature == hashlib.sha256(b"[]").hexdigest()
    assert s.diagnostics.lineage_errors == s.diagnostics.integrity_errors == ()
    assert s.diagnostics.pending_extraction == s.diagnostics.excluded_document_ids == ()
    assert s.schema_version == SCHEMA_VERSION and s.config == CONFIG
    assert set(s.timings_ms) == {
        "documents",
        "runs",
        "lineage",
        "heads",
        "items",
        "signature",
        "total",
    }
    assert [r.outcome for r in reports] == [CleanupOutcome.RELEASED]


def test_unsupported_render_config_is_refused_before_any_transaction(
    engine: Engine, reports: list[CleanupReport]
) -> None:
    config = CONFIG.model_copy(update={"heading_context_in_span_text": False})
    with pytest.raises(ConfigurationError):
        snap(engine, config)
    assert reports == []


def test_repeated_builds_are_identical(sessions: sessionmaker[Session], engine: Engine) -> None:
    alpha(sessions, A1, cells=True)
    first, second = snap(engine), snap(engine)
    assert same_content(first, second)


# ============================================================ runs and versions


def test_claims_come_from_the_active_run_only(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    add_version(sessions, A1, "alpha.pdf", 1, alpha_spans(A1))
    older = extract(sessions, A1, GOOD)
    newer = extract(sessions, A1, GOOD)
    set_started(db, older.run_id, "2026-01-01 00:00:00.000000")
    set_started(db, newer.run_id, "2026-01-02 00:00:00.000000")
    raw_sql(
        db,
        (
            "INSERT INTO extraction_runs (run_id, document_id, provider, model, options_json,"
            " prompt_id, prompt_version, prompt_sha256, status, error, stats_json, started_at)"
            " VALUES ('RUN-failed000001', ?, 'mock', 'mock', '{}', 'p', '1', ?, 'failed', 'x',"
            " '{\"claims_accepted\": 0}', '2026-02-01 00:00:00.000000')",
            (A1, "0" * 64),
        ),
    )
    s = snap(engine)
    claims = [i for i in s.items if i.item_kind is ItemKind.CLAIM]
    assert {i.item_id for i in claims} == {c.claim.claim_id for c in newer.claims}
    assert not {i.item_id for i in claims} & {c.claim.claim_id for c in older.claims}
    assert {i.run_id for i in claims} == {newer.run_id}
    assert s.documents[A1].active_run_id == newer.run_id


def test_previous_version_stays_active_until_the_newer_version_has_a_run(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    alpha(sessions, A1)
    alpha(sessions, A2, 2, A1, reply=None)  # parsed, never extracted
    raw_sql(
        db,
        (
            "INSERT INTO extraction_runs (run_id, document_id, provider, model, options_json,"
            " prompt_id, prompt_version, prompt_sha256, status, error, stats_json, started_at)"
            " VALUES ('RUN-failed0000a2', ?, 'mock', 'mock', '{}', 'p', '1', ?, 'failed', 'x',"
            " '{\"claims_accepted\": 0}', '2099-01-01 00:00:00.000000')",
            (A2, "0" * 64),
        ),
    )  # a failed run is never eligible
    s = snap(engine)
    assert {i.document_id for i in s.items} == {A1} and all(i.is_head for i in s.items)
    assert s.documents[A1].is_head and s.documents[A2].active_run_id is None
    assert not s.documents[A2].is_head and s.documents[A2].superseded_by is None
    assert s.diagnostics.pending_extraction == (A2,)

    extract(sessions, A2, GOOD)
    s2 = snap(engine)
    assert s2.documents[A2].is_head and s2.documents[A1].superseded_by == A2
    assert s2.diagnostics.pending_extraction == ()
    assert {i.is_head for i in items_of(s2, A1)} == {False}  # still served as superseded
    assert {i.is_head for i in items_of(s2, A2)} == {True}
    assert kinds(s2) == {ItemKind.CLAIM: 2, ItemKind.TEXT_SPAN: 2}


def test_registered_and_unextracted_documents_are_metadata_only(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    add_version(sessions, A1, "alpha.pdf", 1, [], parse=False)
    alpha(sessions, B1, filename="beta.pdf", reply=None)
    s = snap(engine)
    assert s.items == ()
    assert s.documents[A1].active_run_id is None and s.documents[B1].active_run_id is None
    assert s.diagnostics.pending_extraction == (B1,)  # parsed, no head; registered is not


# ===================================================================== lineage


def test_invalid_lineage_is_excluded_and_strict_mode_raises(
    sessions: sessionmaker[Session], engine: Engine, db: Path, reports: list[CleanupReport]
) -> None:
    alpha(sessions, A1)
    alpha(sessions, B1, filename="beta.pdf")
    alpha(sessions, "DOC-0000000000b2", 2, B1, filename="beta.pdf")
    raw_sql(
        db,
        ("UPDATE documents SET supersedes = 'DOC-missing00000' WHERE document_id = ?",
         ("DOC-0000000000b2",)),
    )  # fmt: skip
    s = snap(engine)
    excluded = (B1, "DOC-0000000000b2")
    assert s.diagnostics.excluded_document_ids == excluded
    errors = s.diagnostics.lineage_errors
    assert LineageErrorKind.MISSING_PARENT in {e.kind for e in errors}
    assert all(e.document_ids == excluded for e in errors)
    assert set(s.documents) == {A1} and {i.document_id for i in s.items} == {A1}

    with pytest.raises(LineageIntegrityError) as err:
        snap(engine, strict=True)
    assert err.value.errors == errors
    assert engine.pool.checkedout() == 0  # type: ignore[attr-defined]
    assert {r.outcome for r in reports} == {CleanupOutcome.RELEASED}
    assert same_content(snap(engine), s)  # the engine is still usable


# =========================================================== spans and table rows


def test_text_span_and_table_row_items_carry_their_provenance(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    alpha(sessions, A1, reply=EMPTY)
    sheet = xlsx_table(X1, "Budget", [["Project", "Amount (LKR)"], ["Alpha", "5000000"],
                                      ["Beta", "750000"]])  # fmt: skip
    add_version(sessions, X1, "budget.xlsx", 1, sheet, fmt=DocumentFormat.XLSX)
    extract(sessions, X1, EMPTY)
    s = snap(engine)

    (text_item,) = items_of(s, A1)  # the unlocated and the blank span are no items
    expected = TEXT + "\n2. Project Alpha"
    assert (text_item.item_kind, text_item.item_id, text_item.run_id) == (
        ItemKind.TEXT_SPAN,
        f"{A1}:#/texts/0",
        "",
    )
    assert text_item.text == expected and text_item.content_sha256 == content_sha256(expected)
    assert text_item.span_ids == (text_item.item_id,) and text_item.header_status is None

    rows = items_of(s, X1)
    assert [r.item_id for r in rows] == [f"row:{X1}:{TABLE}:r1", f"row:{X1}:{TABLE}:r2"]
    first = rows[0]
    assert first.run_id == "" and first.header_status == "header"
    assert first.span_ids == (f"{X1}:{TABLE}:r1c0", f"{X1}:{TABLE}:r1c1")
    assert first.header_span_ids == (f"{X1}:{TABLE}:r0c0", f"{X1}:{TABLE}:r0c1")
    assert first.text == (
        'sheet "Budget" > columns: Project | Amount (LKR)\nProject = Alpha | Amount (LKR) = 5000000'
    )
    # exactly what the unchanged M2 plan_sources() + render-1 produce
    units = [u for b in plan_sources(load_spans(sessions, X1), DocumentFormat.XLSX).batches
             for u in b]  # fmt: skip
    assert [r.text for r in rows] == [render_row_unit(u) for u in units]
    assert all(r.content_sha256 == content_sha256(r.text) for r in rows)


def test_header_policy_never_keeps_the_first_row_as_data(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    sheet = xlsx_table(X1, "Budget", [["Project", "Amount (LKR)"], ["Alpha", "5000000"]])
    add_version(sessions, X1, "budget.xlsx", 1, sheet, fmt=DocumentFormat.XLSX)
    extract(sessions, X1, EMPTY)
    s = snap(engine, CONFIG.model_copy(update={"table_header_policy": "never"}))
    assert [r.item_id for r in s.items] == [f"row:{X1}:{TABLE}:r0", f"row:{X1}:{TABLE}:r1"]
    assert {r.header_status for r in s.items} == {"no_header"}
    assert all(r.header_span_ids == (None, None) for r in s.items)


def test_claim_items_render_their_quote_evidence(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    run_id = alpha(sessions, A1)
    (claim,) = [i for i in snap(engine).items if i.item_kind is ItemKind.CLAIM]
    assert claim.run_id == run_id and claim.predicate == "budget"
    assert claim.modality is not None and claim.modality.value == "approved"
    assert claim.span_ids == (f"{A1}:#/texts/0",)
    assert claim.text == (
        "Project Alpha | budget | LKR 5000000 | approved | 2025-01..2025-01\n"
        "approved allocation of LKR 5 million"
    )  # the period comes from M2 metadata enrichment ("in January 2025")


# ==================================================================== signature


def _corpus(sessions: sessionmaker[Session]) -> None:
    alpha(sessions, A1, cells=True)
    alpha(sessions, B1, filename="beta.pdf")


def test_signature_is_the_exact_five_field_c6_signature(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    _corpus(sessions)
    s = snap(engine)
    rows = [list(t) for t in s.signature_tuples]
    assert rows == sorted(rows, key=lambda t: (t[0], t[1]))
    assert all(t[3] == "" for t in rows if t[0] != "claim")
    assert all(t[3] for t in rows if t[0] == "claim")
    literal = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert s.corpus_signature == hashlib.sha256(literal).hexdigest()


@pytest.mark.parametrize("field", range(5))
def test_changing_any_one_signature_field_changes_the_signature(
    sessions: sessionmaker[Session], engine: Engine, field: int
) -> None:
    _corpus(sessions)
    s = snap(engine)
    for index in range(len(s.items)):
        rows = [list(t) for t in s.signature_tuples]
        rows[index][field] += "x" if field != 4 else ""
        if field == 4:
            rows[index][4] = "0" * 64
        assert canonical_sha256(rows) != s.corpus_signature


def test_run_only_change(sessions: sessionmaker[Session], engine: Engine, db: Path) -> None:
    run_id = alpha(sessions, A1)
    before = snap(engine)
    raw_sql(
        db,
        (
            "INSERT INTO extraction_runs SELECT 'RUN-moved0000001', document_id, provider, model,"
            " options_json, prompt_id, prompt_version, prompt_sha256, status, error, stats_json,"
            " '2099-01-01 00:00:00.000000', finished_at FROM extraction_runs WHERE run_id = ?",
            (run_id,),
        ),
        ("UPDATE claims SET run_id = 'RUN-moved0000001' WHERE run_id = ?", (run_id,)),
    )
    after = snap(engine)
    changed = [
        (a, b)
        for a, b in zip(before.signature_tuples, after.signature_tuples, strict=True)
        if a != b
    ]
    assert changed and all(a[0] == "claim" for a, _ in changed)
    assert all(a[:3] == b[:3] and a[4] == b[4] and a[3] != b[3] for a, b in changed)
    assert after.corpus_signature != before.corpus_signature


def test_content_only_change(sessions: sessionmaker[Session], engine: Engine, db: Path) -> None:
    alpha(sessions, A1)
    before = snap(engine)
    raw_sql(
        db,
        ("UPDATE document_spans SET text = ? WHERE span_id = ?",
         (TEXT.replace("January", "February"), f"{A1}:#/texts/0")),
    )  # fmt: skip
    after = snap(engine)
    changed = [
        (a, b)
        for a, b in zip(before.signature_tuples, after.signature_tuples, strict=True)
        if a != b
    ]
    assert len(changed) == 1
    ((a, b),) = changed
    assert a[:4] == b[:4] and a[4] != b[4] and a[0] == "text_span"
    assert after.corpus_signature != before.corpus_signature


def test_document_only_change_changes_the_signature(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    """Real items cannot move between documents without another id (span and row ids
    contain the document id); the signature still covers document_id on its own."""
    _corpus(sessions)
    s = snap(engine)
    items = [i.signature_item() for i in s.items]
    moved = [items[0].model_copy(update={"document_id": B1 if items[0].document_id == A1 else A1})]
    assert corpus_signature(moved + items[1:]) != s.corpus_signature
    assert corpus_signature(items) == s.corpus_signature


def _copy_reordered(src: Path, dst: Path, order: str) -> Engine:
    engine = make_engine(f"sqlite:///{dst}")
    con = sqlite3.connect(dst)
    try:
        con.execute("PRAGMA foreign_keys=OFF")
        con.execute("ATTACH DATABASE ? AS src", (str(src),))
        tables = [
            name
            for (name,) in con.execute(
                "SELECT name FROM src.sqlite_master WHERE type = 'table'"
                " AND name NOT LIKE 'sqlite_%' ORDER BY name DESC"
            )
        ]
        for name in tables:
            con.execute(f'DELETE FROM main."{name}"')  # noqa: S608 - test-only table names
            con.execute(f'INSERT INTO main."{name}" SELECT * FROM src."{name}" ORDER BY {order}')  # noqa: S608
        con.commit()
        con.execute("DETACH DATABASE src")
    finally:
        con.close()
    return engine


@pytest.mark.parametrize("order", ["rowid DESC", "random()", "random()"])
def test_snapshot_is_independent_of_sqlite_row_order(
    sessions: sessionmaker[Session], engine: Engine, db: Path, tmp_path: Path, order: str
) -> None:
    _corpus(sessions)
    alpha(sessions, A2, 2, A1, cells=True)
    sheet = xlsx_table(X1, "Budget", [["Project", "Amount (LKR)"], ["Alpha", "5000000"]])
    add_version(sessions, X1, "budget.xlsx", 1, sheet, fmt=DocumentFormat.XLSX)
    extract(sessions, X1, EMPTY)
    baseline = snap(engine)
    copy = _copy_reordered(db, tmp_path / "reordered.sqlite3", order)
    try:
        assert same_content(snap(copy), baseline)
    finally:
        copy.dispose()


# ================================================================== consistency


def _paused_build(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, at: str
) -> tuple[threading.Thread, threading.Event, threading.Event, dict[str, Any]]:
    inside, go = threading.Event(), threading.Event()

    def pause(phase: str) -> None:
        if phase == at:
            inside.set()
            assert go.wait(10)

    monkeypatch.setattr(corpus, "_phase_done", pause)
    result: dict[str, Any] = {}

    def run() -> None:
        try:
            result["snapshot"] = snap(engine)
        except BaseException as e:
            result["error"] = e

    thread = threading.Thread(target=run, name="snapshot")
    thread.start()
    assert inside.wait(10)
    return thread, inside, go, result


def test_snapshot_is_consistent_while_writers_and_ingestion_try_to_change_it(
    sessions: sessionmaker[Session],
    engine: Engine,
    db: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_files: dict[str, Path],
) -> None:
    _corpus(sessions)
    baseline = snap(engine)
    con = sqlite3.connect(db)
    assert con.execute("PRAGMA journal_mode").fetchone() == ("delete",)  # A6: rollback journal
    con.close()
    thread, _, go, result = _paused_build(engine, monkeypatch, at="heads")

    # A raw writer cannot commit while the snapshot's read transaction is open.
    writer = sqlite3.connect(db, timeout=0)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        writer.execute("UPDATE document_spans SET text = 'changed' WHERE span_id = ?",
                       (f"{A1}:#/texts/0",))  # fmt: skip
        writer.commit()
    writer.rollback()
    writer.close()

    # M1 ingestion in parallel: it waits for the snapshot, then commits.
    ingested: dict[str, Any] = {}
    service = IngestionService(sessions, tmp_path / "docs", 10 * 1024 * 1024)

    def ingest() -> None:
        try:
            ingested["result"] = service.ingest(sample_files["pdf"])
        except BaseException as e:
            ingested["error"] = e

    ingestion = threading.Thread(target=ingest, name="ingestion")
    ingestion.start()
    go.set()
    thread.join(10)
    ingestion.join(10)
    assert not thread.is_alive() and not ingestion.is_alive()
    assert "error" not in result and "error" not in ingested
    assert same_content(result["snapshot"], baseline)  # one consistent state
    new_id = ingested["result"].document.document_id
    assert new_id not in result["snapshot"].documents
    assert new_id in snap(engine).documents  # committed after the snapshot, then visible


def test_uncommitted_writes_are_invisible(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    _corpus(sessions)
    baseline = snap(engine)
    writer = sqlite3.connect(db)
    try:
        writer.execute("PRAGMA foreign_keys=OFF")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE document_spans SET text = 'uncommitted' WHERE span_id = ?",
                       (f"{A1}:#/texts/0",))  # fmt: skip
        assert same_content(snap(engine), baseline)
    finally:
        writer.rollback()
        writer.close()


# ====================================================================== cleanup


def test_cleanup_on_success(engine: Engine, sessions: sessionmaker[Session], db: Path,
                            reports: list[CleanupReport]) -> None:  # fmt: skip
    _corpus(sessions)
    snap(engine)
    assert [r.outcome for r in reports] == [CleanupOutcome.RELEASED]
    assert engine.pool.checkedout() == 0  # type: ignore[attr-defined]
    writer = sqlite3.connect(db, timeout=0)  # no read lock is left behind
    writer.execute("UPDATE documents SET error = NULL")
    writer.commit()
    writer.close()


@pytest.mark.parametrize("phase", ["documents", "runs", "lineage", "heads", "items", "signature"])
@pytest.mark.parametrize("kind", [RuntimeError, KeyboardInterrupt])
def test_cleanup_on_failure_in_any_phase(
    engine: Engine,
    sessions: sessionmaker[Session],
    db: Path,
    reports: list[CleanupReport],
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    kind: type[BaseException],
) -> None:
    _corpus(sessions)

    def boom(done: str) -> None:
        if done == phase:
            raise kind(f"failed after {phase}")

    monkeypatch.setattr(corpus, "_phase_done", boom)
    with pytest.raises(kind, match=f"failed after {phase}"):
        snap(engine)
    assert [r.outcome for r in reports] == [CleanupOutcome.RELEASED]
    assert engine.pool.checkedout() == 0  # type: ignore[attr-defined]
    writer = sqlite3.connect(db, timeout=0)
    writer.execute("UPDATE documents SET error = NULL")
    writer.commit()
    writer.close()
    monkeypatch.undo()
    assert snap(engine).items


def test_build_snapshot_writes_nothing(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    _corpus(sessions)
    engine.dispose()

    def state() -> tuple[str, int, int]:
        st = db.stat()
        return hashlib.sha256(db.read_bytes()).hexdigest(), st.st_size, st.st_mtime_ns

    before = state()
    snap(engine)
    snap(engine, strict=True)
    engine.dispose()
    assert state() == before


# ==================================================================== integrity

_TEXT_SPAN = f"{A1}:#/texts/0"
_CELL = f"{A1}:{TABLE}:r1c1"
_A1_EVIDENCE = "evidence_id IN (SELECT evidence_id FROM evidence JOIN claims USING (claim_id)" \
    " WHERE claims.document_id = ?)"  # fmt: skip
_A1_RUN = "UPDATE extraction_runs SET stats_json = {} WHERE document_id = ?"

# case -> (expected kind, raw SQL, parameters); every corruption targets A1 only
CORRUPTIONS: dict[str, tuple[IntegrityKind, str, tuple[object, ...]]] = {
    "I1 document status": (
        IntegrityKind.INVALID_RECORD,
        "UPDATE documents SET status = 'archived' WHERE document_id = ?",
        (A1,),
    ),
    "I1 span location": (
        IntegrityKind.INVALID_RECORD,
        'UPDATE document_spans SET location_json = \'{"format": "pdf"}\' WHERE span_id = ?',
        (_TEXT_SPAN,),
    ),
    "I1 claim predicate": (
        IntegrityKind.INVALID_RECORD,
        "UPDATE claims SET predicate = 'Not Snake' WHERE document_id = ?",
        (A1,),
    ),
    "I2 span version": (
        IntegrityKind.SPAN_VERSION_MISMATCH,
        "UPDATE document_spans SET document_version = 9 WHERE document_id = ?",
        (A1,),
    ),
    "I3 cell without table coordinates": (
        IntegrityKind.MALFORMED_TABLE_LOCATION,
        "UPDATE document_spans SET location_json = json_remove(location_json, '$.table_ref',"
        " '$.table_row', '$.table_col') WHERE span_id = ?",
        (_CELL,),
    ),
    "I4 duplicate cell": (
        IntegrityKind.DUPLICATE_TABLE_CELL,
        "UPDATE document_spans SET location_json = json_set(location_json, '$.table_col', 0)"
        " WHERE span_id = ?",
        (_CELL,),
    ),
    "I5 claim document": (
        IntegrityKind.CLAIM_DOCUMENT_MISMATCH,
        "UPDATE claims SET document_id = ? WHERE document_id = ?",
        (B1, A1),
    ),
    "I5 evidence version": (
        IntegrityKind.CLAIM_DOCUMENT_MISMATCH,
        f"UPDATE evidence SET document_version = 3 WHERE {_A1_EVIDENCE}",
        (A1,),
    ),
    "I6 evidence outside document": (
        IntegrityKind.EVIDENCE_OUTSIDE_DOCUMENT,
        f"UPDATE evidence SET span_id = ? WHERE {_A1_EVIDENCE}",
        (f"{B1}:#/texts/0", A1),
    ),
    "I8 no quote evidence": (
        IntegrityKind.UNRENDERABLE_CLAIM,
        f"UPDATE evidence SET role = 'scope' WHERE {_A1_EVIDENCE}",
        (A1,),
    ),
    "I8 currency and unit": (
        IntegrityKind.UNRENDERABLE_CLAIM,
        "UPDATE claims SET object_json = json_set(object_json, '$.unit', 'kg')"
        " WHERE document_id = ?",
        (A1,),
    ),
    "I9 count mismatch": (
        IntegrityKind.RUN_INCOMPLETE,
        _A1_RUN.format("json_set(stats_json, '$.claims_accepted', 7)"),
        (A1,),
    ),
    "I9 boolean": (
        IntegrityKind.RUN_INCOMPLETE,
        _A1_RUN.format("json_set(stats_json, '$.claims_accepted', json('true'))"),
        (A1,),
    ),
    "I9 missing": (
        IntegrityKind.RUN_INCOMPLETE,
        _A1_RUN.format("json_remove(stats_json, '$.claims_accepted')"),
        (A1,),
    ),
    "I9 negative": (
        IntegrityKind.RUN_INCOMPLETE,
        _A1_RUN.format("json_set(stats_json, '$.claims_accepted', -1)"),
        (A1,),
    ),
}


def _lineage_corpus(sessions: sessionmaker[Session]) -> None:
    """Lineage A: A1 (superseded candidate, with a table) <- A2 (head). Lineage B: B1."""
    alpha(sessions, A1, cells=True)
    alpha(sessions, A2, 2, A1)
    alpha(sessions, B1, filename="beta.pdf")


@pytest.mark.parametrize("case", sorted(CORRUPTIONS))
def test_integrity_failure_excludes_the_whole_lineage(
    sessions: sessionmaker[Session],
    engine: Engine,
    db: Path,
    reports: list[CleanupReport],
    case: str,
) -> None:
    _lineage_corpus(sessions)
    healthy = snap(engine)
    assert healthy.diagnostics.integrity_errors == ()
    kind, sql, params = CORRUPTIONS[case]
    raw_sql(db, (sql, params))
    s = snap(engine)
    errors = s.diagnostics.integrity_errors
    assert errors and kind in {e.kind for e in errors}
    assert all(e.lineage_document_ids == (A1, A2) for e in errors)
    assert {A1, A2} <= set(s.diagnostics.excluded_document_ids)
    assert not {A1, A2} & set(s.documents)
    assert {i.document_id for i in s.items} == {B1}  # the head A2 goes too, B survives
    assert [i for i in s.items] == [i for i in healthy.items if i.document_id == B1]

    with pytest.raises(CorpusIntegrityError) as err:
        snap(engine, strict=True)
    assert err.value.errors == errors
    assert {r.outcome for r in reports} == {CleanupOutcome.RELEASED}


def test_integrity_failure_in_the_head_also_excludes_superseded_versions(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    _lineage_corpus(sessions)
    raw_sql(db, ("UPDATE document_spans SET document_version = 1 WHERE document_id = ?", (A2,)))
    s = snap(engine)
    assert {e.document_id for e in s.diagnostics.integrity_errors} == {A2}
    assert {i.document_id for i in s.items} == {B1}


def test_malformed_newer_version_without_a_run_does_not_suppress_the_valid_one(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    """A row M1 never writes (status outside the enum) that can never be a candidate (no
    active run) is excluded on its own; the valid previous versions stay served (D3)."""
    _lineage_corpus(sessions)
    healthy = snap(engine)
    alpha(sessions, A3, 3, A2, reply=None)
    raw_sql(db, ("UPDATE documents SET status = 'archived' WHERE document_id = ?", (A3,)))
    s = snap(engine)
    (error,) = s.diagnostics.integrity_errors
    assert (error.kind, error.document_id) == (IntegrityKind.INVALID_RECORD, A3)
    assert error.lineage_document_ids == (A3,) and error.filenames == ("alpha.pdf",)
    assert s.diagnostics.excluded_document_ids == (A3,)
    assert s.diagnostics.lineage_errors == () and A3 not in s.documents
    assert s.items == healthy.items and s.documents[A2].is_head
    with pytest.raises(CorpusIntegrityError) as err:
        snap(engine, strict=True)
    assert err.value.errors == (error,)


def test_malformed_middle_version_without_a_run_keeps_the_chain_valid(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    alpha(sessions, A1)
    alpha(sessions, A2, 2, A1, reply=None)
    alpha(sessions, A3, 3, A2)
    raw_sql(db, ("UPDATE documents SET format = 'odt' WHERE document_id = ?", (A2,)))
    s = snap(engine)
    assert s.diagnostics.excluded_document_ids == (A2,)
    assert s.diagnostics.lineage_errors == ()  # the structure of A1 <- A2 <- A3 is intact
    assert s.documents[A3].is_head and s.documents[A1].superseded_by == A3
    assert {i.document_id for i in s.items} == {A1, A3}


@pytest.mark.parametrize(
    ("column", "value"),
    [("status", "archived"), ("format", "odt"), ("version", "two")],
)
def test_malformed_row_that_could_be_a_candidate_excludes_its_whole_closure(
    sessions: sessionmaker[Session], engine: Engine, db: Path, column: str, value: str
) -> None:
    """With an active run (or a broken structure) the current version cannot be
    established: the closure goes, fail closed, even an earlier version not linked to it."""
    _lineage_corpus(sessions)
    alpha(sessions, A3, 3, A2)
    raw_sql(
        db,
        (f"UPDATE documents SET {column} = ?, supersedes = NULL WHERE document_id = ?",  # noqa: S608
         (value, A3)),
    )  # fmt: skip
    s = snap(engine)
    (error,) = s.diagnostics.integrity_errors
    assert (error.kind, error.document_id) == (IntegrityKind.INVALID_RECORD, A3)
    assert error.lineage_document_ids == (A1, A2, A3)
    assert s.diagnostics.excluded_document_ids == (A1, A2, A3)
    assert {i.document_id for i in s.items} == {B1}


def test_newer_candidate_failure_excludes_the_lineage_but_a_pending_one_is_never_checked(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    """Approved rule: a failure on any candidate excludes the whole lineage. A newer version
    without an eligible run is no candidate, so its spans are never checked (D3)."""
    alpha(sessions, A1)
    alpha(sessions, A2, 2, A1, reply=None)
    raw_sql(db, ("UPDATE document_spans SET document_version = 9 WHERE document_id = ?", (A2,)))
    pending = snap(engine)
    assert pending.diagnostics.integrity_errors == ()
    assert pending.documents[A1].is_head and pending.diagnostics.pending_extraction == (A2,)
    assert {i.document_id for i in pending.items} == {A1}

    extract(sessions, A2, GOOD)  # A2 becomes a candidate (the head): now it is checked
    s = snap(engine)
    found = {e.kind for e in s.diagnostics.integrity_errors}
    assert IntegrityKind.SPAN_VERSION_MISMATCH in found  # (its evidence then mismatches too)
    assert s.items == () and s.diagnostics.excluded_document_ids == (A1, A2)


@pytest.mark.parametrize("started_at", ["20260101", "2026-13-01 00:00:00.000000", "yesterday"])
def test_corrupt_run_timestamp_excludes_only_its_lineage(
    sessions: sessionmaker[Session], engine: Engine, db: Path, started_at: str
) -> None:
    """active_run_ids() orders by the stored started_at in SQL and never raises on a corrupt
    value (NUMERIC affinity even stores '20260101' as an integer, sorting before every real
    timestamp): the active run would be silently wrong, so the lineage is excluded."""
    run_id = alpha(sessions, A1)
    alpha(sessions, B1, filename="beta.pdf")
    raw_sql(
        db, ("UPDATE extraction_runs SET started_at = ? WHERE run_id = ?", (started_at, run_id))
    )
    s = snap(engine)
    (error,) = s.diagnostics.integrity_errors
    assert (error.kind, error.document_id) == (IntegrityKind.INVALID_RECORD, A1)
    assert "started_at" in error.detail and run_id in error.detail
    assert {i.document_id for i in s.items} == {B1}
    with pytest.raises(CorpusIntegrityError):
        snap(engine, strict=True)


def test_row_without_a_filename_cannot_be_grouped_and_is_excluded_on_its_own(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    """Documented limitation: with no filename and no supersedes link, nothing connects the
    row to its former lineage, so only the row itself is excluded."""
    _lineage_corpus(sessions)
    alpha(sessions, A3, 3, A2)
    raw_sql(db, ("UPDATE documents SET filename = '', supersedes = NULL WHERE document_id = ?",
                 (A3,)))  # fmt: skip
    s = snap(engine)
    (error,) = s.diagnostics.integrity_errors
    assert error.document_id == A3 and error.lineage_document_ids == (A3,)
    assert error.filenames == ()
    assert s.diagnostics.excluded_document_ids == (A3,) and s.documents[A2].is_head


def test_corrupt_timestamp_of_a_non_candidate_has_no_effect(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    run_id = alpha(sessions, A1)
    raw_sql(
        db,
        ("UPDATE documents SET status = 'failed' WHERE document_id = ?", (A1,)),
        ("UPDATE extraction_runs SET started_at = 'yesterday' WHERE run_id = ?", (run_id,)),
    )
    s = snap(engine)
    assert s.diagnostics.integrity_errors == () and s.items == ()
    assert s.documents[A1].active_run_id == run_id and not s.documents[A1].is_head


def test_undecodable_claim_value_is_an_integrity_failure_not_an_abort(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    """Decimal("not a number") raises decimal.InvalidOperation (an ArithmeticError, not a
    ValueError) inside load_claims(); it must exclude the lineage, not abort the snapshot."""
    alpha(sessions, A1)
    alpha(sessions, B1, filename="beta.pdf")
    raw_sql(db, ("UPDATE claims SET object_json = json_set(object_json, '$.value', 'lots')"
                 " WHERE document_id = ?", (A1,)))  # fmt: skip
    s = snap(engine)
    (error,) = s.diagnostics.integrity_errors
    assert error.kind is IntegrityKind.INVALID_RECORD and "InvalidOperation" in error.detail
    assert {i.document_id for i in s.items} == {B1}


def test_database_errors_abort_instead_of_being_reported_as_corrupt_data(
    sessions: sessionmaker[Session],
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    reports: list[CleanupReport],
) -> None:
    from sqlalchemy import exc as sa_exc

    alpha(sessions, A1)

    def broken(*_a: object, **_k: object) -> Any:
        raise sa_exc.OperationalError("SELECT", {}, sqlite3.OperationalError("disk I/O error"))

    monkeypatch.setattr(corpus, "load_claims", broken)
    with pytest.raises(sa_exc.OperationalError):
        snap(engine)
    assert [r.outcome for r in reports] == [CleanupOutcome.RELEASED]


def test_inconsistent_row_cells_are_an_integrity_failure(
    sessions: sessionmaker[Session], engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I7 cannot be produced through storage (plan_sources groups cells by table and row),
    so the planner is replaced by one that mixes the cells of two rows."""
    _lineage_corpus(sessions)
    real = corpus.plan_sources

    def mixing(spans: list[DocumentSpan], fmt: DocumentFormat, **kw: Any) -> Any:
        plan = real(spans, fmt, **kw)
        for batch in plan.batches:
            for i, unit in enumerate(batch):
                if unit.kind == "table_row" and unit.spans[0].document_id == A1:
                    cells = [s for s in spans if s.kind is SpanKind.TABLE_CELL]
                    batch[i] = SourceUnit(
                        unit.source_id, "table_row", unit.text, unit.context, (cells[0], cells[3]),
                        unit.labels, unit.header_spans,
                    )  # fmt: skip
        return plan

    monkeypatch.setattr(corpus, "plan_sources", mixing)
    s = snap(engine)
    assert {e.kind for e in s.diagnostics.integrity_errors} == {
        IntegrityKind.ROW_CELLS_INCONSISTENT
    }
    assert {i.document_id for i in s.items} == {B1}


def test_strict_mode_reports_lineage_errors_before_integrity_errors(
    sessions: sessionmaker[Session], engine: Engine, db: Path
) -> None:
    _lineage_corpus(sessions)
    alpha(sessions, "DOC-0000000000d1", filename="delta.pdf")
    raw_sql(
        db,
        ("UPDATE documents SET version = 4 WHERE document_id = ?", ("DOC-0000000000d1",)),
        ("UPDATE document_spans SET document_version = 9 WHERE document_id = ?", (B1,)),
    )
    with pytest.raises(LineageIntegrityError):
        snap(engine, strict=True)
    s = snap(engine)
    assert s.diagnostics.lineage_errors and s.diagnostics.integrity_errors


# ============================================================ snapshot contract


def test_snapshot_contract_rejects_inconsistent_snapshots(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    _corpus(sessions)
    s = snap(engine)
    data = dict(s)
    with pytest.raises(ValueError, match="corpus_signature"):
        CorpusSnapshot(**{**data, "corpus_signature": "0" * 64})
    with pytest.raises(ValueError, match="sorted"):
        CorpusSnapshot(**{**data, "items": tuple(reversed(s.items))})
    with pytest.raises(ValueError, match="snapshot candidate"):
        CorpusSnapshot(**{**data, "documents": {}})


# ==================================================== duplicates and boundaries


@pytest.mark.parametrize("strict", [False, True])
def test_duplicate_item_keys_raise_and_never_produce_a_snapshot(
    sessions: sessionmaker[Session],
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    reports: list[CleanupReport],
    strict: bool,
) -> None:
    """Unreachable through storage (claim and span ids are primary keys; row ids contain the
    document id), so the planner is made to return one text unit twice."""
    alpha(sessions, A1)
    real = corpus.plan_sources

    def doubled(spans: list[DocumentSpan], fmt: DocumentFormat, **kw: Any) -> Any:
        plan = real(spans, fmt, **kw)
        plan.batches.append(list(plan.batches[0]))
        return plan

    monkeypatch.setattr(corpus, "plan_sources", doubled)
    with pytest.raises(CorpusIntegrityError) as err:
        snap(engine, strict=strict)
    assert err.value.errors == ()
    assert err.value.duplicate_keys == (("text_span", f"{A1}:#/texts/0"),)
    assert [r.outcome for r in reports] == [CleanupOutcome.RELEASED]


def test_every_read_uses_the_one_read_transaction(
    sessions: sessionmaker[Session], engine: Engine
) -> None:
    from sqlalchemy import event

    _corpus(sessions)
    alpha(sessions, A2, 2, A1)
    log: list[tuple[int, str]] = []

    def record(conn: Any, cursor: Any, statement: str, *a: object) -> None:
        log.append((id(conn.connection.dbapi_connection), statement.split()[0].upper()))

    event.listen(engine, "before_cursor_execute", record)
    try:
        snap(engine)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert len({driver for driver, _ in log}) == 1  # one connection
    verbs = [verb for _, verb in log]
    begin, commit = verbs.index("BEGIN"), verbs.index("COMMIT")
    assert verbs.count("BEGIN") == 1 and verbs.count("COMMIT") == 1
    assert all(v == "PRAGMA" for v in verbs[:begin])  # saved state only, before BEGIN
    assert verbs.count("SELECT") > 0
    assert all(i > begin and i < commit for i, v in enumerate(verbs) if v == "SELECT")


def test_no_snapshot_escapes_a_failed_cleanup(
    sessions: sessionmaker[Session], engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from veritas.retrieval.contracts import SnapshotCleanupError

    _corpus(sessions)
    built: list[Any] = []
    real = corpus._build

    def spy(*a: Any, **k: Any) -> Any:
        built.append(real(*a, **k))
        return built[-1]

    monkeypatch.setattr(corpus, "_build", spy)
    monkeypatch.setattr(tx, "_restore_pragma", lambda *a: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(SnapshotCleanupError) as err:
        snap(engine)
    assert built and built[0].items  # the content was built ...
    assert err.value.report.outcome is CleanupOutcome.DETACHED  # ... but never returned
    monkeypatch.undo()
    assert snap(engine).items  # the engine is still usable
