"""D2 (Milestone 3, ADR-003): one definition of the active extraction run.

``active_run_ids()`` selects, per document, the latest ``completed`` or ``partial`` run by
``started_at DESC, run_id DESC``. ``latest_run_id()`` keeps its signature and delegates to it.
The only behavioural change is the ``run_id DESC`` tie-break for identical ``started_at``.
"""

from __future__ import annotations

import inspect
import random
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from factories import llm_claim, llm_json, seed_document, span
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from veritas.core.contracts import DocumentFormat
from veritas.core.db import (
    ClaimRow,
    DocumentRow,
    ExtractionRunRow,
    make_engine,
    make_session_factory,
)
from veritas.extraction.repository import (
    ACTIVE_RUN_STATUSES,
    active_run_ids,
    latest_run_id,
    load_claims,
    save_run,
)
from veritas.extraction.service import ExtractionService
from veritas.llm.mock_provider import MockProvider

FIXTURE = Path(__file__).parents[1] / "fixtures" / "legacy_v0_m2.sqlite3"
T0 = datetime(2026, 1, 1, tzinfo=UTC)
D1, D2, D3 = "DOC-00000000a0d1", "DOC-00000000a0d2", "DOC-00000000a0d3"
TEXT = "Project Alpha received an approved allocation of LKR 5 million in January 2025."


def pre_d2_latest_run_id(sessions: sessionmaker[Session], document_id: str) -> str | None:
    """The query exactly as it was before D2 (e8cbb71), kept to prove equivalence."""
    with sessions() as s:
        return s.scalar(
            select(ExtractionRunRow.run_id)
            .where(
                ExtractionRunRow.document_id == document_id,
                ExtractionRunRow.status.in_(("completed", "partial")),
            )
            .order_by(ExtractionRunRow.started_at.desc())
            .limit(1)
        )


def seed(sessions: sessionmaker[Session], *doc_ids: str) -> None:
    for doc_id in doc_ids:
        seed_document(sessions, doc_id, DocumentFormat.PDF, [span(doc_id, "#/texts/0", TEXT)])


def add_run(
    sessions: sessionmaker[Session], run_id: str, doc_id: str, status: str, started_at: datetime
) -> None:
    with sessions.begin() as s:
        s.add(
            ExtractionRunRow(
                run_id=run_id,
                document_id=doc_id,
                provider="mock",
                model="mock",
                options_json={},
                prompt_id="claim_entity_extraction",
                prompt_version="1.1.0",
                prompt_sha256="0" * 64,
                status=status,
                error=None,
                stats_json={"claims_accepted": 0},
                started_at=started_at,
                finished_at=None,
            )
        )


# ------------------------------------------------------------------ A1 equivalence


@pytest.mark.parametrize("seed_value", range(10))
def test_a1_equivalent_to_pre_d2_query_when_timestamps_are_distinct(
    sessions: sessionmaker[Session], seed_value: int
) -> None:
    """A1: on histories without identical timestamps, the new definition selects exactly what
    the pre-D2 query selected, for every document."""
    rng = random.Random(seed_value)
    docs = [f"DOC-{i:012x}" for i in range(1, 9)]
    seed(sessions, *docs)
    minutes = rng.sample(range(10_000), 40)  # distinct timestamps
    for n, minute in enumerate(minutes):
        add_run(
            sessions,
            f"RUN-{rng.getrandbits(48):012x}",
            rng.choice(docs),
            rng.choice(("completed", "partial", "failed")),
            T0 + timedelta(minutes=minute, microseconds=n),
        )
    active = active_run_ids(sessions)
    for doc in docs:
        expected = pre_d2_latest_run_id(sessions, doc)
        assert latest_run_id(sessions, doc) == expected
        assert active.get(doc) == expected


def test_a1_equivalent_on_the_legacy_fixture(tmp_path: Path) -> None:
    """A1 (legacy data): equivalence on the real M2 fixture after migration."""
    db = tmp_path / "legacy.sqlite3"
    shutil.copy(FIXTURE, db)
    sessions = make_session_factory(make_engine(f"sqlite:///{db}"))
    with sessions() as s:
        docs = list(s.scalars(select(DocumentRow.document_id).order_by(DocumentRow.document_id)))
    assert docs
    active = active_run_ids(sessions)
    for doc in docs:
        expected = pre_d2_latest_run_id(sessions, doc)
        assert latest_run_id(sessions, doc) == expected
        assert active.get(doc) == expected
    assert set(active) == {d for d in docs if pre_d2_latest_run_id(sessions, d) is not None}


# ---------------------------------------------------------------- A2 status filtering


def test_a2_only_completed_and_partial_runs_are_eligible(sessions: sessionmaker[Session]) -> None:
    assert ACTIVE_RUN_STATUSES == ("completed", "partial")
    seed(sessions, D1, D2, D3)
    later = T0 + timedelta(hours=1)
    add_run(sessions, "RUN-00000000a001", D1, "completed", T0)
    # The newest run of D1 failed: it is ignored.
    add_run(sessions, "RUN-00000000a002", D1, "failed", later)
    # D2: a newer partial run replaces an older completed one.
    add_run(sessions, "RUN-00000000b001", D2, "completed", T0)
    add_run(sessions, "RUN-00000000b002", D2, "partial", later)
    # D3: the same, inserted in the opposite order.
    add_run(sessions, "RUN-00000000c001", D3, "partial", later)
    add_run(sessions, "RUN-00000000c002", D3, "completed", T0)
    assert active_run_ids(sessions) == {
        D1: "RUN-00000000a001",
        D2: "RUN-00000000b002",
        D3: "RUN-00000000c001",
    }


# --------------------------------------------------- A3 / A4 ties and the tie-break


@pytest.mark.parametrize(
    "insert_order",
    [("RUN-00000000000a", "RUN-00000000000b"), ("RUN-00000000000b", "RUN-00000000000a")],
)
def test_a3_identical_started_at_resolves_to_the_larger_run_id(
    sessions: sessionmaker[Session], insert_order: tuple[str, str]
) -> None:
    """A3: the only behavioural change. The order was undefined before D2; it is now
    run_id DESC, whatever the insertion order."""
    seed(sessions, D1)
    for run_id in insert_order:
        add_run(sessions, run_id, D1, "completed", T0)
    assert active_run_ids(sessions) == {D1: "RUN-00000000000b"}
    assert latest_run_id(sessions, D1) == "RUN-00000000000b"


@pytest.mark.parametrize("seed_value", range(5))
def test_a4_tie_break_is_deterministic_across_statuses_and_orders(
    sessions: sessionmaker[Session], seed_value: int
) -> None:
    """A4: in a three-way tie the largest *eligible* run_id wins; a tied failed run with a
    larger id is ignored; the result is the same for every insertion order."""
    seed(sessions, D1)
    runs = [
        ("RUN-00000000c001", "partial"),
        ("RUN-00000000c002", "completed"),
        ("RUN-00000000c003", "failed"),  # largest id, not eligible
        ("RUN-00000000c000", "completed"),
    ]
    random.Random(seed_value).shuffle(runs)
    for run_id, status in runs:
        add_run(sessions, run_id, D1, status, T0)
    add_run(sessions, "RUN-00000000bfff", D1, "completed", T0 - timedelta(seconds=1))  # older
    assert active_run_ids(sessions) == {D1: "RUN-00000000c002"}
    assert latest_run_id(sessions, D1) == "RUN-00000000c002"


# ------------------------------------------------ A5 documents without eligible runs


def test_a5_documents_without_an_eligible_run_are_absent(sessions: sessionmaker[Session]) -> None:
    seed(sessions, D1, D2, D3)
    add_run(sessions, "RUN-00000000a001", D1, "completed", T0)
    add_run(sessions, "RUN-00000000b001", D2, "failed", T0)  # only failed runs
    # D3 has no runs at all
    assert active_run_ids(sessions) == {D1: "RUN-00000000a001"}
    assert active_run_ids(sessions, [D2, D3]) == {}
    assert latest_run_id(sessions, D2) is None
    assert latest_run_id(sessions, D3) is None
    assert latest_run_id(sessions, "DOC-ffffffffffff") is None  # unknown document


# ------------------------------------------------------ A6 the document_ids argument


def test_a6_document_ids_filter(sessions: sessionmaker[Session]) -> None:
    seed(sessions, D1, D2, D3)
    add_run(sessions, "RUN-00000000a001", D1, "completed", T0)
    add_run(sessions, "RUN-00000000b001", D2, "partial", T0)
    add_run(sessions, "RUN-00000000c001", D3, "completed", T0)
    everything = active_run_ids(sessions)
    assert everything == active_run_ids(sessions, None)
    assert list(everything) == sorted(everything)  # deterministic key order
    assert active_run_ids(sessions, [D2]) == {D2: "RUN-00000000b001"}
    assert active_run_ids(sessions, [D3, D1, D3]) == {  # duplicates and order ignored
        D1: "RUN-00000000a001",
        D3: "RUN-00000000c001",
    }
    assert active_run_ids(sessions, iter([D1])) == {D1: "RUN-00000000a001"}  # any iterable
    assert active_run_ids(sessions, ["DOC-ffffffffffff"]) == {}
    assert active_run_ids(sessions, []) == {}


def test_a6_large_id_lists_are_chunked_with_identical_results(
    sessions: sessionmaker[Session],
) -> None:
    """More ids than one bound-parameter chunk gives the same answer as no filter."""
    docs = [f"DOC-{i:012x}" for i in range(1, 13)]
    seed(sessions, *docs)
    for i, doc in enumerate(docs):
        add_run(sessions, f"RUN-{i:012x}", doc, "completed", T0)
    padded = docs + [f"DOC-{0xF00000 + i:012x}" for i in range(1_200)]  # unknown ids
    assert active_run_ids(sessions, padded) == active_run_ids(sessions)


# ----------------------------------------------------- A7 latest_run_id compatibility


def test_a7_latest_run_id_signature_and_behaviour_unchanged(
    sessions: sessionmaker[Session],
) -> None:
    params = list(inspect.signature(latest_run_id).parameters.values())
    assert [(p.name, p.kind) for p in params] == [
        ("sessions", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("document_id", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]
    assert all(p.default is inspect.Parameter.empty for p in params)
    seed(sessions, D1)
    assert latest_run_id(sessions, D1) is None
    add_run(sessions, "RUN-00000000a001", D1, "completed", T0)
    result = latest_run_id(sessions, D1)
    assert isinstance(result, str) and result == pre_d2_latest_run_id(sessions, D1)


def test_a7_load_claims_default_follows_the_active_run(sessions: sessionmaker[Session]) -> None:
    """load_claims() still resolves its default run through latest_run_id(); with a tie it
    now deterministically loads the larger run_id's claims."""
    seed(sessions, D1)
    reply = llm_json([llm_claim()])
    first = ExtractionService(MockProvider([reply]), sessions).extract_document(D1)
    second = ExtractionService(MockProvider([reply]), sessions).extract_document(D1)
    save_run(sessions, first)
    save_run(sessions, second)

    def claim_runs() -> set[str]:
        ids = {c.claim_id for c in load_claims(sessions, D1)}
        assert ids
        with sessions() as s:
            return set(s.scalars(select(ClaimRow.run_id).where(ClaimRow.claim_id.in_(ids))))

    newer = max((first, second), key=lambda r: r.started_at).run_id
    assert claim_runs() == {newer}

    add_run(sessions, "RUN-ffffffffffff", D1, "failed", T0 + timedelta(days=36500))
    assert claim_runs() == {newer}  # a newer failed run is ignored

    with sessions.begin() as s:  # force an exact tie
        s.execute(
            update(ExtractionRunRow)
            .where(ExtractionRunRow.run_id.in_((first.run_id, second.run_id)))
            .values(started_at=T0)
        )
    assert claim_runs() == {max(first.run_id, second.run_id)}
