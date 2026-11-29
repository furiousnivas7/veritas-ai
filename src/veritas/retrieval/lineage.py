"""Document lineage validation (ADR-003 D18, P1 step 3). Fails closed.

M1 creates linear per-filename chains only through ``IngestionService.ingest()``: version 1
has no ``supersedes``; version k supersedes version k-1 of the same filename. Anything else
(rows written another way, restored backups, raw edits) is detected here, and the whole
affected group is excluded: nothing guesses which version is "the" current one.

Groups are the transitive closure of two relations: ``supersedes`` links (to existing
documents) and "same filename". So a link into another filename pulls in every document of
that filename, and of any filename those documents link to. Isolated documents form their
own groups.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from veritas.core.contracts import DocumentFormat, DocumentStatus
from veritas.core.db import DocumentRow
from veritas.retrieval.contracts import LineageError, LineageErrorKind, LineageIntegrityError


@dataclass(frozen=True)
class DocumentRecord:
    """The ``documents`` columns lineage and head selection need, exactly as stored."""

    document_id: str
    filename: str
    version: int
    supersedes: str | None
    status: DocumentStatus
    format: DocumentFormat


@dataclass(frozen=True)
class Lineage:
    """A valid lineage: one filename, versions exactly 1..n, ordered by version."""

    filename: str
    documents: tuple[DocumentRecord, ...]


@dataclass(frozen=True)
class LineageResult:
    valid: tuple[Lineage, ...]  # ordered by each group's smallest document_id
    errors: tuple[LineageError, ...]  # deterministic order (see validate_lineages)
    excluded_document_ids: tuple[str, ...]  # every document of every invalid group, sorted


def load_document_records(sessions: sessionmaker[Session]) -> list[DocumentRecord]:
    """Every row of ``documents`` in ``document_id`` order. Read-only.

    Raises ValueError for a status or format outside the M1 enums (these are written only
    through those enums; classifying such rows is the snapshot's integrity layer, P1 step 5)."""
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
    records = []
    for document_id, filename, version, supersedes, status, fmt in rows:
        try:
            records.append(
                DocumentRecord(
                    document_id,
                    filename,
                    version,
                    supersedes,
                    DocumentStatus(status),
                    DocumentFormat(fmt),
                )  # fmt: skip
            )
        except ValueError as e:
            raise ValueError(f"document {document_id}: unsupported stored value ({e})") from e
    return records


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Keep the smaller id as root: deterministic, independent of input order.
            self._parent[max(ra, rb)] = min(ra, rb)


def _groups(records: Sequence[DocumentRecord]) -> list[list[DocumentRecord]]:
    by_id = {r.document_id: r for r in records}
    closure = _UnionFind(by_id)
    for r in records:
        if r.supersedes is not None and r.supersedes in by_id:
            closure.union(r.document_id, r.supersedes)
    first_by_filename: dict[str, str] = {}
    for r in records:
        first = first_by_filename.setdefault(r.filename, r.document_id)
        closure.union(r.document_id, first)
    members: dict[str, list[DocumentRecord]] = defaultdict(list)
    for r in records:
        members[closure.find(r.document_id)].append(r)
    groups = [sorted(g, key=lambda d: d.document_id) for g in members.values()]
    return sorted(groups, key=lambda g: g[0].document_id)


def _link_components(group: Sequence[DocumentRecord]) -> int:
    """How many pieces the group falls into using ``supersedes`` links alone."""
    ids = {d.document_id for d in group}
    links = _UnionFind(ids)
    for d in group:
        if d.supersedes is not None and d.supersedes in ids:
            links.union(d.document_id, d.supersedes)
    return len({links.find(i) for i in ids})


def _has_cycle(group: Sequence[DocumentRecord]) -> bool:
    parent = {d.document_id: d.supersedes for d in group}
    for start in parent:
        seen: set[str] = set()
        node: str | None = start
        while node is not None and node in parent:
            if node in seen:
                return True
            seen.add(node)
            node = parent[node]
    return False


def _non_contiguous(group: Sequence[DocumentRecord]) -> list[str]:
    """Per filename: versions exactly 1..n, version 1 without a parent, version k pointing to
    version k-1 of the same filename."""
    problems = []
    by_filename: dict[str, list[DocumentRecord]] = defaultdict(list)
    for d in group:
        by_filename[d.filename].append(d)
    for filename in sorted(by_filename):
        chain = sorted(by_filename[filename], key=lambda d: (d.version, d.document_id))
        versions = [d.version for d in chain]
        if versions != list(range(1, len(chain) + 1)):
            problems.append(f"{filename!r}: versions {versions} are not 1..{len(chain)}")
            continue
        for k, d in enumerate(chain):
            expected = None if k == 0 else chain[k - 1].document_id
            if d.supersedes != expected:
                problems.append(
                    f"{filename!r} v{d.version} ({d.document_id}) supersedes "
                    f"{d.supersedes!r}, expected {expected!r}"
                )
    return problems


def _violations(group: Sequence[DocumentRecord], known: set[str]) -> dict[LineageErrorKind, str]:
    found: dict[LineageErrorKind, str] = {}
    filenames = sorted({d.filename for d in group})
    if len(filenames) > 1:
        found[LineageErrorKind.CROSS_FILENAME] = f"supersedes links join filenames {filenames}"
    pieces = _link_components(group)
    if pieces > 1:
        found[LineageErrorKind.FILENAME_SPLIT] = (
            f"supersedes links form {pieces} separate chains within the group"
        )
    dangling = sorted(
        f"{d.document_id} -> {d.supersedes}"
        for d in group
        if d.supersedes is not None and d.supersedes not in known
    )
    if dangling:
        found[LineageErrorKind.MISSING_PARENT] = f"parents do not exist: {dangling}"
    children: dict[str, list[str]] = defaultdict(list)
    for d in group:
        if d.supersedes is not None and d.supersedes in known:
            children[d.supersedes].append(d.document_id)
    branches = sorted(f"{p} -> {sorted(c)}" for p, c in children.items() if len(c) > 1)
    if branches:
        found[LineageErrorKind.BRANCH] = f"documents with several successors: {branches}"
    if _has_cycle(group):
        found[LineageErrorKind.CYCLE] = "supersedes links form a cycle"
    gaps = _non_contiguous(group)
    if gaps:
        found[LineageErrorKind.NON_CONTIGUOUS] = "; ".join(gaps)
    return found


def validate_lineages(records: Iterable[DocumentRecord], *, strict: bool = False) -> LineageResult:
    """Split documents into valid lineages and excluded groups.

    Deterministic: records are processed in ``document_id`` order; groups are ordered by
    their smallest ``document_id``; errors by (group, ``kind.value``); filenames and document
    IDs in each error are sorted and unique. The input order never matters. ``strict=True``
    raises LineageIntegrityError with every error instead of returning them."""
    ordered = sorted(records, key=lambda r: r.document_id)
    ids = [r.document_id for r in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate document_id in lineage input")
    known = set(ids)
    valid: list[Lineage] = []
    errors: list[LineageError] = []
    excluded: list[str] = []
    for group in _groups(ordered):
        found = _violations(group, known)
        if not found:
            chain = tuple(sorted(group, key=lambda d: d.version))
            valid.append(Lineage(filename=chain[0].filename, documents=chain))
            continue
        group_ids = tuple(d.document_id for d in group)  # already sorted
        filenames = tuple(sorted({d.filename for d in group}))
        excluded.extend(group_ids)
        for kind in sorted(found, key=lambda k: k.value):
            errors.append(
                LineageError(
                    kind=kind, filenames=filenames, document_ids=group_ids, detail=found[kind]
                )
            )
    result = LineageResult(tuple(valid), tuple(errors), tuple(sorted(excluded)))
    if strict and result.errors:
        raise LineageIntegrityError(result.errors)
    return result
