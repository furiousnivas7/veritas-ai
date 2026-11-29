"""Builders for Milestone 3 corpus tests: documents and runs written as raw rows.

Raw inserts (with foreign keys off) are needed to build lineages M1 itself never produces:
branches, cycles, dangling parents, cross-filename links. ``tests/factories.py`` is left
untouched.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.engine import Engine

from veritas.core.contracts import DocumentFormat, DocumentStatus
from veritas.core.db import make_engine
from veritas.retrieval.lineage import DocumentRecord

# document_id, filename, version, supersedes, status
Doc = tuple[str, str, int, str | None, str]
# run_id, document_id, status, started_at ('YYYY-MM-DD HH:MM:SS.ffffff')
Run = tuple[str, str, str, str]

_INSERT_DOC = (
    "INSERT INTO documents (document_id, filename, format, mime_type, sha256, size_bytes,"
    " version, supersedes, status, storage_path, registered_at)"
    " VALUES (?, ?, 'pdf', 'application/pdf', ?, 1, ?, ?, ?, '/dev/null',"
    " '2026-01-01 00:00:00.000000')"
)
_INSERT_RUN = (
    "INSERT INTO extraction_runs (run_id, document_id, provider, model, options_json,"
    " prompt_id, prompt_version, prompt_sha256, status, error, stats_json, started_at,"
    " finished_at) VALUES (?, ?, 'mock', 'mock', '{}', 'p', '1.1.0', ?, ?, NULL,"
    " '{\"claims_accepted\": 0}', ?, NULL)"
)


def record(
    document_id: str,
    filename: str,
    version: int,
    supersedes: str | None = None,
    status: DocumentStatus = DocumentStatus.PARSED,
) -> DocumentRecord:
    return DocumentRecord(document_id, filename, version, supersedes, status, DocumentFormat.PDF)


def raw_corpus(db: Path, docs: Sequence[Doc], runs: Sequence[Run] = ()) -> Engine:
    """Schema from make_engine; rows by raw inserts in the given order, foreign keys off."""
    engine = make_engine(f"sqlite:///{db}")
    con = sqlite3.connect(db)
    try:
        con.execute("PRAGMA foreign_keys=OFF")
        for doc_id, filename, version, supersedes, status in docs:
            sha = doc_id.removeprefix("DOC-").rjust(64, "0")
            con.execute(_INSERT_DOC, (doc_id, filename, sha, version, supersedes, status))
        for run_id, doc_id, status, started_at in runs:
            con.execute(_INSERT_RUN, (run_id, doc_id, "0" * 64, status, started_at))
        con.commit()
    finally:
        con.close()
    return engine
