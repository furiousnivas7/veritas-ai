"""Corpus snapshot construction (ADR-003 D3-D5, D16, D18, D21; P1 step 5).

``build_snapshot(engine, config)`` reads the whole corpus inside **one** guarded read
transaction (``read_transaction()``), so every row it sees belongs to a single consistent
SQLite state, and returns a :class:`CorpusSnapshot`:

1. **documents** - every ``documents`` row (retrieval-local SELECT).
2. **runs** - ``active_run_ids()`` (the single D2 definition) for every document, and a check
   that every eligible run's stored ``started_at`` is a real stored timestamp (otherwise the
   SQL ordering behind ``active_run_ids()`` could silently pick the wrong run).
3. **lineage** - rows M1 could never have written are I1 failures:
   * a row that could be a candidate (status ``parsed`` or unknown, with an active run), a
     row whose structure (filename, version, supersedes) is invalid, or a candidate with an
     unreliable run timestamp excludes its whole group, the closure of ``supersedes`` links
     and shared filenames (the lineage-validation closure);
   * a row that can never be a candidate (no active run) is excluded on its own, so a
     malformed newer version never suppresses a valid previous one (D3).
   ``validate_lineages()`` then runs over the rest (D18). Strict mode raises
   ``LineageIntegrityError`` here, before any item is built.
4. **heads** - ``select_heads()``: heads, superseded candidates, pending extraction (D3).
5. **items** - for every candidate version: its spans (``load_spans``), checked (I2-I4) and
   planned by the unchanged M2 ``plan_sources()`` into text spans and table rows (D4, D5);
   its active-run claims (``load_claims``), checked (I5, I6, I8, I9). Each item is rendered
   with render-1 and hashed. A failure on any candidate excludes the whole lineage; nothing
   of it is served, and one ``IntegrityRecord`` is written per failure. Strict mode raises
   ``CorpusIntegrityError`` with every record. Spans M2 never plans (no location, blank
   text, headings and titles) are not items; ``plan_sources()`` decides this, unchanged.
6. **signature** - the C6 corpus signature over the sorted five-field tuples. A duplicate
   ``(item_kind, item_id)`` raises ``CorpusIntegrityError`` in either mode.

Every read goes through ``txn.sessions``, bound to the one connection of the read
transaction. The snapshot is returned only after that transaction has been released
cleanly; a cleanup failure raises instead (see ``veritas.retrieval.transaction``). Nothing
is written.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import String, select, type_coerce
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from veritas.core.contracts import (
    Claim,
    DocumentFormat,
    DocumentSpan,
    DocumentStatus,
    EvidenceRole,
    SpanKind,
)
from veritas.core.db import ClaimRow, DocumentRow, EvidenceRow, ExtractionRunRow
from veritas.extraction.repository import ACTIVE_RUN_STATUSES, active_run_ids, load_claims
from veritas.extraction.sources import SourceUnit, plan_sources
from veritas.parsing.repository import load_spans
from veritas.retrieval.canonical import corpus_signature
from veritas.retrieval.contracts import (
    CorpusConfig,
    CorpusDiagnostics,
    CorpusIntegrityError,
    CorpusItem,
    CorpusSnapshot,
    DocumentRef,
    DuplicateItemKeyError,
    HeaderStatusValue,
    IntegrityKind,
    IntegrityRecord,
    ItemKind,
    RenderIntegrityError,
)
from veritas.retrieval.heads import HeadSelection, select_heads
from veritas.retrieval.lineage import DocumentRecord, Lineage, LineageResult, validate_lineages
from veritas.retrieval.render import (
    check_render_config,
    content_sha256,
    render_claim,
    render_row_unit,
    render_text_unit,
)
from veritas.retrieval.transaction import read_transaction

_DETAIL_LIMIT = 500
# Raised by the M1/M2 loaders when stored data cannot be mapped to their contracts (pydantic
# ValidationError and JSON decoding errors are ValueErrors; Decimal("abc") raises
# decimal.InvalidOperation, an ArithmeticError). Database errors (sqlalchemy.exc.*) are none
# of these: they abort the snapshot instead of being reported as corrupt data.
_DATA_ERRORS: tuple[type[Exception], ...] = (ValueError, TypeError, ArithmeticError, LookupError)


def _phase_done(phase: str) -> None:
    """Seam: called inside the read transaction after each phase (tests pause here)."""


def _brief(err: BaseException) -> str:
    text = f"{type(err).__name__}: {err}".replace("\n", " ")
    return text if len(text) <= _DETAIL_LIMIT else text[: _DETAIL_LIMIT - 3] + "..."


# ================================================================ 1. documents


@dataclass(frozen=True)
class _StoredDocument:
    """A ``documents`` row exactly as stored, before any interpretation."""

    document_id: str
    filename: object
    version: object
    supersedes: object
    status: object
    format: object


def _load_documents(sessions: sessionmaker[Session]) -> list[_StoredDocument]:
    with sessions() as s:
        rows = s.execute(
            select(
                DocumentRow.document_id,
                DocumentRow.filename,
                DocumentRow.version,
                DocumentRow.supersedes,
                DocumentRow.status,
                DocumentRow.format,
            ).order_by(DocumentRow.document_id)
        ).all()
    return [_StoredDocument(str(r[0]), r[1], r[2], r[3], r[4], r[5]) for r in rows]


_STORED_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{6}")


@dataclass(frozen=True)
class _Interpreted:
    """How lineage, heads and items may use one stored row.

    * ``structure_ok``: filename, version and supersedes are as M1 writes them, so the row
      can take part in lineage validation;
    * ``record``: the row for lineage validation; for a row whose status or format is
      outside the M1 enums it carries placeholders that lineage validation never reads
      (it uses only document_id, filename, version and supersedes);
    * ``problem``: why the row cannot be served, or None."""

    structure_ok: bool
    record: DocumentRecord | None
    problem: str | None


def _interpret(row: _StoredDocument) -> _Interpreted:
    if not isinstance(row.filename, str) or not row.filename:
        return _Interpreted(False, None, f"filename {row.filename!r} is not a non-empty string")
    if isinstance(row.version, bool) or not isinstance(row.version, int) or row.version < 1:
        return _Interpreted(False, None, f"version {row.version!r} is not an integer >= 1")
    if row.supersedes is not None and not isinstance(row.supersedes, str):
        return _Interpreted(False, None, f"supersedes {row.supersedes!r} is not a document id")
    try:
        if not isinstance(row.status, str) or not isinstance(row.format, str):
            raise ValueError(f"status {row.status!r} / format {row.format!r} are not strings")
        status = DocumentStatus(row.status)
        fmt = DocumentFormat(row.format)
    except ValueError as e:
        placeholder = DocumentRecord(
            row.document_id,
            row.filename,
            row.version,
            row.supersedes,
            DocumentStatus.REGISTERED,  # placeholder: never read by validate_lineages()
            DocumentFormat.PDF,  # placeholder: never read by validate_lineages()
        )
        return _Interpreted(True, placeholder, f"unsupported stored value: {e}")
    return _Interpreted(
        True,
        DocumentRecord(row.document_id, row.filename, row.version, row.supersedes, status, fmt),
        None,
    )


def _run_problems(sessions: sessionmaker[Session]) -> dict[str, list[str]]:
    """Eligible (completed or partial) runs whose ``started_at`` is not stored in the one
    format SQLAlchemy writes. ``active_run_ids()`` orders runs by the stored value in SQL, so
    such a value never raises: it would silently select the wrong active run (NUMERIC
    affinity stores e.g. ``20260101`` as an integer, which sorts before every timestamp)."""
    problems: dict[str, list[str]] = defaultdict(list)
    with sessions() as s:
        rows = s.execute(
            select(
                ExtractionRunRow.document_id,
                ExtractionRunRow.run_id,
                type_coerce(ExtractionRunRow.started_at, String),  # the raw stored value
            )
            .where(ExtractionRunRow.status.in_(ACTIVE_RUN_STATUSES))
            .order_by(ExtractionRunRow.document_id, ExtractionRunRow.run_id)
        ).all()
    for document_id, run_id, started_at in rows:
        valid = isinstance(started_at, str) and _STORED_DATETIME.fullmatch(started_at) is not None
        if valid:
            try:
                datetime.strptime(str(started_at), "%Y-%m-%d %H:%M:%S.%f")
            except ValueError:
                valid = False
        if not valid:
            problems[str(document_id)].append(
                f"run {run_id}: started_at {started_at!r} is not a stored timestamp, so the "
                "active run cannot be determined"
            )
    return problems


def _closure(rows: Sequence[_StoredDocument]) -> dict[str, list[_StoredDocument]]:
    """Group every row by the transitive closure of supersedes links and shared filenames
    (the lineage-validation closure), keyed by each group's smallest document_id."""
    parent = {r.document_id: r.document_id for r in rows}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_filename: dict[str, str] = {}
    for r in rows:
        if isinstance(r.supersedes, str) and r.supersedes in parent:
            union(r.document_id, r.supersedes)
        if isinstance(r.filename, str) and r.filename:  # an empty filename links nothing
            union(r.document_id, by_filename.setdefault(r.filename, r.document_id))
    groups: dict[str, list[_StoredDocument]] = defaultdict(list)
    for r in rows:
        groups[find(r.document_id)].append(r)
    return groups


def _group_record(
    kind: IntegrityKind,
    document_id: str,
    group: Iterable[str],
    filenames: Iterable[str],
    detail: str,
    item_id: str | None = None,
) -> IntegrityRecord:
    return IntegrityRecord(
        kind=kind,
        document_id=document_id,
        lineage_document_ids=tuple(sorted(set(group))),
        filenames=tuple(sorted(set(filenames))),
        item_id=item_id,
        detail=detail,
    )


def _split_documents(
    rows: Sequence[_StoredDocument],
    active: Mapping[str, str],
    run_problems: Mapping[str, list[str]],
) -> tuple[list[DocumentRecord], set[str], list[IntegrityRecord], set[str]]:
    """(records for lineage validation, unservable rows to drop after it, I1 records,
    excluded ids).

    A row that could be a candidate (status ``parsed`` or unknown, with an active run) but
    whose state cannot be established makes it impossible to tell which version is current:
    its whole group is excluded (fail closed, like D18). The group is the closure of
    supersedes links and shared filenames, so a clean group never links to an excluded one.
    A row that can never be a candidate - no active run, so D3 never makes it the head - is
    excluded on its own: it must not suppress a valid previous version."""
    interpreted = {r.document_id: _interpret(r) for r in rows}
    records: list[DocumentRecord] = []
    detached: set[str] = set()
    problems: list[IntegrityRecord] = []
    excluded: set[str] = set()

    def could_be_candidate(document_id: str) -> bool:
        i = interpreted[document_id]
        return document_id in active and (
            i.problem is not None
            or (i.record is not None and i.record.status is DocumentStatus.PARSED)
        )

    for group in _closure(rows).values():
        ids = [r.document_id for r in group]
        filenames = [r.filename for r in group if isinstance(r.filename, str) and r.filename]
        fatal: list[tuple[str, str]] = []
        for r in group:
            i = interpreted[r.document_id]
            if not i.structure_ok or (i.problem is not None and could_be_candidate(r.document_id)):
                fatal.append((r.document_id, f"document row: {i.problem}"))
            if could_be_candidate(r.document_id):
                fatal.extend((r.document_id, p) for p in run_problems.get(r.document_id, ()))
        if fatal:
            excluded.update(ids)
            problems.extend(
                _group_record(IntegrityKind.INVALID_RECORD, d, ids, filenames, detail)
                for d, detail in fatal
            )
            continue
        for r in group:
            i = interpreted[r.document_id]
            assert i.record is not None  # structure_ok for every row of a clean group
            records.append(i.record)
            if i.problem is not None:  # never a candidate: excluded on its own
                detached.add(r.document_id)
                excluded.add(r.document_id)
                problems.append(
                    _group_record(
                        IntegrityKind.INVALID_RECORD,
                        r.document_id,
                        [r.document_id],
                        [i.record.filename],
                        f"document row: {i.problem}; never a candidate (no active run): "
                        "this failure excludes only this row",
                    )
                )
    return records, detached, problems, excluded


def _without(lineage: LineageResult, drop: set[str]) -> LineageResult:
    """The lineage result with unservable rows removed from the valid chains (after their
    structure has been validated), so head selection never sees them."""
    if not drop:
        return lineage
    valid = tuple(
        Lineage(chain.filename, kept)
        for chain in lineage.valid
        if (kept := tuple(d for d in chain.documents if d.document_id not in drop))
    )
    return LineageResult(valid, lineage.errors, lineage.excluded_document_ids)


# ================================================================ 4. items


@dataclass
class _Collector:
    """Items and integrity failures of one lineage group."""

    group: tuple[str, ...]
    filenames: tuple[str, ...]
    items: list[CorpusItem] = field(default_factory=list)
    problems: list[IntegrityRecord] = field(default_factory=list)

    def fail(
        self, kind: IntegrityKind, document_id: str, detail: str, item_id: str | None = None
    ) -> None:
        self.problems.append(
            _group_record(kind, document_id, self.group, self.filenames, detail, item_id)
        )


def _check_spans(c: _Collector, doc: DocumentRecord, spans: Sequence[DocumentSpan]) -> bool:
    """I2-I4. True if the spans can be planned."""
    ok = True
    cells: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    for span in spans:
        if span.document_version != doc.version:  # I2
            c.fail(
                IntegrityKind.SPAN_VERSION_MISMATCH,
                doc.document_id,
                f"span version {span.document_version}, document version {doc.version}",
                span.span_id,
            )
            ok = False
        loc = span.location
        if span.kind is not SpanKind.TABLE_CELL or loc is None:
            continue
        if loc.table_ref is None or loc.table_row is None or loc.table_col is None:  # I3
            missing = [
                name
                for name in ("table_ref", "table_row", "table_col")
                if getattr(loc, name) is None
            ]
            c.fail(
                IntegrityKind.MALFORMED_TABLE_LOCATION,
                doc.document_id,
                f"located table cell without {', '.join(missing)}",
                span.span_id,
            )
            ok = False
            continue
        cells[(loc.table_ref, loc.table_row, loc.table_col)].append(span.span_id)
    for (ref, row, col), ids in sorted(cells.items()):
        if len(ids) > 1:  # I4
            c.fail(
                IntegrityKind.DUPLICATE_TABLE_CELL,
                doc.document_id,
                f"table {ref!r} row {row} column {col} has spans {sorted(ids)}",
                sorted(ids)[0],
            )
            ok = False
    return ok


def _row_identity(c: _Collector, doc: DocumentRecord, unit: SourceUnit) -> tuple[str, int] | None:
    """I7: the (table_ref, table_row) every cell of the row shares, or None."""
    keys = {
        (s.document_id, s.location.table_ref if s.location else None,
         s.location.table_row if s.location else None)
        for s in unit.spans
    }  # fmt: skip
    if len(keys) == 1:
        ((document_id, ref, row),) = keys
        if document_id == doc.document_id and ref is not None and row is not None:
            return ref, row
    c.fail(
        IntegrityKind.ROW_CELLS_INCONSISTENT,
        doc.document_id,
        f"row cells do not share one document, table and row: {sorted(map(str, keys))}",
        unit.spans[0].span_id if unit.spans else None,
    )
    return None


def _source_items(
    c: _Collector,
    doc: DocumentRecord,
    ref: DocumentRef,
    spans: list[DocumentSpan],
    config: CorpusConfig,
) -> None:
    plan = plan_sources(spans, doc.format, header_policy=config.table_header_policy)
    header_status: dict[str, HeaderStatusValue] = {}
    for decision in plan.header_decisions:
        status = decision["status"]
        table_ref = decision["table_ref"]
        if status in ("header", "no_header", "ambiguous") and isinstance(table_ref, str):
            header_status[table_ref] = status
    for unit in (u for batch in plan.batches for u in batch):
        try:
            if unit.kind == "text":
                text = render_text_unit(unit, config)
                span_id = unit.spans[0].span_id
                c.items.append(
                    CorpusItem(
                        item_kind=ItemKind.TEXT_SPAN,
                        item_id=span_id,
                        document_id=doc.document_id,
                        run_id="",
                        content_sha256=content_sha256(text),
                        text=text,
                        span_ids=(span_id,),
                        is_head=ref.is_head,
                    )
                )
                continue
            identity = _row_identity(c, doc, unit)
            if identity is None:
                continue
            table_ref, table_row = identity
            text = render_row_unit(unit)
            c.items.append(
                CorpusItem(
                    item_kind=ItemKind.TABLE_ROW,
                    item_id=f"row:{doc.document_id}:{table_ref}:r{table_row}",
                    document_id=doc.document_id,
                    run_id="",
                    content_sha256=content_sha256(text),
                    text=text,
                    span_ids=tuple(s.span_id for s in unit.spans),
                    header_span_ids=tuple(h.span_id if h else None for h in unit.header_spans),
                    header_status=header_status[table_ref],
                    is_head=ref.is_head,
                )
            )
        except RenderIntegrityError as e:
            c.fail(e.kind, doc.document_id, e.detail, e.item_id)


@dataclass(frozen=True)
class _RunFacts:
    """Retrieval-local reads for one run: claim -> document, evidence -> position, stats."""

    claim_documents: dict[str, str]
    positions: dict[str, int]
    stats: object


def _run_facts(sessions: sessionmaker[Session], run_id: str) -> _RunFacts:
    with sessions() as s:
        claim_documents = {
            str(cid): str(did)
            for cid, did in s.execute(
                select(ClaimRow.claim_id, ClaimRow.document_id).where(ClaimRow.run_id == run_id)
            )
        }
        positions = {
            str(eid): pos
            for eid, pos in s.execute(
                select(EvidenceRow.evidence_id, EvidenceRow.position)
                .join(ClaimRow, ClaimRow.claim_id == EvidenceRow.claim_id)
                .where(ClaimRow.run_id == run_id)
            )
        }
        stats = s.scalar(
            select(ExtractionRunRow.stats_json).where(ExtractionRunRow.run_id == run_id)
        )
    return _RunFacts(claim_documents, positions, stats)


def _check_run(c: _Collector, doc: DocumentRecord, run_id: str, facts: _RunFacts, n: int) -> None:
    """I9: the run's recorded claims_accepted equals the claims it has."""
    stats = facts.stats
    accepted = stats.get("claims_accepted") if isinstance(stats, dict) else None
    if isinstance(accepted, bool) or not isinstance(accepted, int) or accepted < 0:
        c.fail(
            IntegrityKind.RUN_INCOMPLETE,
            doc.document_id,
            f"run {run_id}: stats_json.claims_accepted is {accepted!r}, not an integer >= 0",
        )
    elif accepted != n:
        c.fail(
            IntegrityKind.RUN_INCOMPLETE,
            doc.document_id,
            f"run {run_id}: claims_accepted {accepted} but the run has {n} claim(s)",
        )


def _claim_items(
    c: _Collector,
    doc: DocumentRecord,
    ref: DocumentRef,
    run_id: str,
    claims: list[Claim],
    facts: _RunFacts,
    span_ids: set[str] | None,
) -> None:
    for claim in claims:
        ok = True
        stored_document = facts.claim_documents.get(claim.claim_id)
        if stored_document != doc.document_id:  # I5
            c.fail(
                IntegrityKind.CLAIM_DOCUMENT_MISMATCH,
                doc.document_id,
                f"claim document {stored_document!r}, run document {doc.document_id!r}",
                claim.claim_id,
            )
            ok = False
        for e in claim.evidence:
            if e.document_id != doc.document_id or e.document_version != doc.version:  # I5
                c.fail(
                    IntegrityKind.CLAIM_DOCUMENT_MISMATCH,
                    doc.document_id,
                    f"evidence {e.evidence_id} cites {e.document_id!r} v{e.document_version}, "
                    f"expected {doc.document_id!r} v{doc.version}",
                    claim.claim_id,
                )
                ok = False
            if span_ids is not None and e.span_id not in span_ids:  # I6
                c.fail(
                    IntegrityKind.EVIDENCE_OUTSIDE_DOCUMENT,
                    doc.document_id,
                    f"evidence {e.evidence_id} cites span {e.span_id!r}, not of this document",
                    claim.claim_id,
                )
                ok = False
        try:
            text = render_claim(claim, facts.positions)  # I8 (and I1 for non-UTF-8 text)
            digest = content_sha256(text)
        except RenderIntegrityError as err:
            c.fail(err.kind, doc.document_id, err.detail, err.item_id or claim.claim_id)
            continue
        if not ok:
            continue
        quotes = sorted(
            (e for e in claim.evidence if e.role is EvidenceRole.QUOTE),
            key=lambda e: (facts.positions[e.evidence_id], e.evidence_id),
        )
        c.items.append(
            CorpusItem(
                item_kind=ItemKind.CLAIM,
                item_id=claim.claim_id,
                document_id=doc.document_id,
                run_id=run_id,
                content_sha256=digest,
                text=text,
                span_ids=tuple(dict.fromkeys(e.span_id for e in quotes)),
                predicate=claim.predicate,
                modality=claim.modality,
                subject_entity_id=claim.subject_entity_id,
                is_head=ref.is_head,
            )
        )


def _document_items(
    c: _Collector,
    sessions: sessionmaker[Session],
    doc: DocumentRecord,
    ref: DocumentRef,
    config: CorpusConfig,
) -> None:
    run_id = ref.active_run_id
    assert run_id is not None  # candidates always have an active run (DocumentRef invariant)
    spans: list[DocumentSpan] | None
    try:
        spans = load_spans(sessions, doc.document_id)
    except _DATA_ERRORS as e:  # I1 (pydantic ValidationError is a ValueError)
        c.fail(IntegrityKind.INVALID_RECORD, doc.document_id, f"spans: {_brief(e)}")
        spans = None
    if spans is not None and _check_spans(c, doc, spans):
        _source_items(c, doc, ref, spans, config)
    try:
        claims = load_claims(sessions, doc.document_id, run_id)
        facts = _run_facts(sessions, run_id)
    except _DATA_ERRORS as e:  # I1
        c.fail(IntegrityKind.INVALID_RECORD, doc.document_id, f"run {run_id}: {_brief(e)}")
        return
    _check_run(c, doc, run_id, facts, len(claims))
    known = {s.span_id for s in spans} if spans is not None else None
    _claim_items(c, doc, ref, run_id, claims, facts, known)


def _lineage_items(
    sessions: sessionmaker[Session],
    chain: Lineage,
    refs: dict[str, DocumentRef],
    config: CorpusConfig,
) -> _Collector:
    c = _Collector(
        group=tuple(sorted(d.document_id for d in chain.documents)),
        filenames=(chain.filename,),
    )
    for doc in chain.documents:  # version ascending
        ref = refs[doc.document_id]
        if ref.is_head or ref.superseded_by is not None:
            _document_items(c, sessions, doc, ref, config)
    return c


# ================================================================ build


@dataclass
class _Timer:
    timings: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        start = time.perf_counter_ns()
        yield
        self.timings[name] = (time.perf_counter_ns() - start) / 1e6
        _phase_done(name)


@dataclass(frozen=True)
class _Built:
    schema_version: int
    items: tuple[CorpusItem, ...]
    documents: dict[str, DocumentRef]
    signature: str
    diagnostics: CorpusDiagnostics


def _build(
    sessions: sessionmaker[Session],
    schema_version: int,
    config: CorpusConfig,
    strict: bool,
    timer: _Timer,
) -> _Built:
    with timer.phase("documents"):
        rows = _load_documents(sessions)
    with timer.phase("runs"):
        active = active_run_ids(sessions)  # the single D2 definition, for every document
        run_problems = _run_problems(sessions)
    with timer.phase("lineage"):
        records, detached, problems, invalid = _split_documents(rows, active, run_problems)
        lineage = validate_lineages(records, strict=strict)  # strict: raises first
    with timer.phase("heads"):
        servable = _without(lineage, detached)
        selection: HeadSelection = select_heads(servable, active)
        refs = {r.document_id: r for r in selection.documents}
    items: list[CorpusItem] = []
    excluded = set(invalid) | set(selection.excluded_document_ids)
    with timer.phase("items"):
        for chain in servable.valid:
            collected = _lineage_items(sessions, chain, refs, config)
            if collected.problems:  # fail closed: nothing of this lineage is served
                problems.extend(collected.problems)
                excluded.update(collected.group)
            else:
                items.extend(collected.items)
    problems.sort(key=IntegrityRecord.sort_key)
    if strict and problems:
        raise CorpusIntegrityError(tuple(problems))
    with timer.phase("signature"):
        items.sort(key=CorpusItem.key)
        try:
            signature = corpus_signature(item.signature_item() for item in items)
        except DuplicateItemKeyError as e:  # never de-duplicated, never partially served
            raise CorpusIntegrityError((), duplicate_keys=tuple(e.keys)) from e
    diagnostics = CorpusDiagnostics(
        lineage_errors=selection.lineage_errors,
        integrity_errors=tuple(problems),
        pending_extraction=tuple(p for p in selection.pending_extraction if p not in excluded),
        excluded_document_ids=tuple(sorted(excluded)),
    )
    documents = {d: r for d, r in sorted(refs.items()) if d not in excluded}
    return _Built(schema_version, tuple(items), documents, signature, diagnostics)


def build_snapshot(engine: Engine, config: CorpusConfig, *, strict: bool = False) -> CorpusSnapshot:
    """Build a deterministic, provenance-preserving snapshot of the corpus from one read
    transaction. Non-strict: invalid lineages and integrity failures are excluded and
    reported in ``diagnostics``. Strict: ``LineageIntegrityError`` (lineage errors, checked
    first) or ``CorpusIntegrityError`` (every integrity failure) is raised instead.

    The returned snapshot is never built from a transaction whose cleanup failed."""
    check_render_config(config)
    timer = _Timer()
    start = time.perf_counter_ns()
    with read_transaction(engine) as txn:
        built = _build(txn.sessions, txn.schema_version, config, strict, timer)
    timer.timings["total"] = (time.perf_counter_ns() - start) / 1e6
    return CorpusSnapshot(
        schema_version=built.schema_version,
        config=config,
        items=built.items,
        documents=built.documents,
        corpus_signature=built.signature,
        diagnostics=built.diagnostics,
        timings_ms=dict(timer.timings),
    )
