"""P1 step 2: render-1, the frozen output contract (ADR-003).

Expected strings and hashes are written literally, so any byte-level change to render-1's
output fails here and needs a new RENDERER_VERSION.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from decimal import Decimal
from typing import Any

import pytest
from factories import span, xlsx_table

import veritas.retrieval.render as render
from veritas.core.contracts import (
    Claim,
    DocumentFormat,
    Evidence,
    EvidenceRole,
    Modality,
    ObjectType,
    Quantity,
    SourceLocation,
    SpanKind,
)
from veritas.extraction.sources import SourceUnit, plan_sources
from veritas.retrieval.contracts import (
    ConfigurationError,
    CorpusConfig,
    IntegrityKind,
    RenderIntegrityError,
    UnrenderableClaim,
)
from veritas.retrieval.render import (
    PLAN_SOURCES_CONTRACT_VERSION,
    RENDERER_VERSION,
    content_sha256,
    render_claim,
    render_row_unit,
    render_text_unit,
)

DOC = "DOC-00000000e001"
LOC = SourceLocation(format=DocumentFormat.PDF, element_id="#/texts/0", page_number=1)
CONFIG = CorpusConfig(
    renderer_version="render-1",
    heading_context_in_span_text=True,
    table_header_policy="detect",
    plan_sources_contract_version=PLAN_SOURCES_CONTRACT_VERSION,
)
# Undecodable source bytes as Python represents them: 'Alpha\udcff' (a lone surrogate).
UNDECODABLE = b"Alpha\xff".decode("utf-8", "surrogateescape")


def ev(evidence_id: str, quote: str, role: EvidenceRole = EvidenceRole.QUOTE) -> Evidence:
    return Evidence(
        evidence_id=evidence_id, span_id=f"{DOC}:#/texts/0", document_id=DOC,
        document_version=1, quote=quote, location=LOC, role=role,
    )  # fmt: skip


def make_claim(**kw: Any) -> Claim:
    fields: dict[str, Any] = {
        "claim_id": "CLM-0000000000000001",
        "subject": "Project Alpha",
        "predicate": "status",
        "object": "pending",
        "object_type": ObjectType.TEXT,
        "extraction_confidence": 0.9,
        "evidence": [ev("EV-1", "Alpha is pending.")],
    }
    fields.update(kw)
    return Claim(**fields)


POS = {"EV-1": 0}


def test_renderer_version() -> None:
    assert RENDERER_VERSION == "render-1"


# ---------------------------------------------------------------- claim: objects


@pytest.mark.parametrize(
    ("quantity", "rendered"),
    [
        (Quantity(value=Decimal("5000000"), currency="LKR"), "LKR 5000000"),
        (Quantity(value=Decimal("5E+6"), currency="USD"), "USD 5000000"),
        (Quantity(value=Decimal("40"), unit="percent"), "40 percent"),
        (Quantity(value=Decimal("12"), unit="staff"), "12 staff"),
        (Quantity(value=Decimal("12.50")), "12.50"),
        (Quantity(value=Decimal("-0.5")), "-0.5"),
        (Quantity(value=Decimal("1.000")), "1.000"),
    ],
    ids=[
        "currency",
        "currency-exponent",
        "unit-percent",
        "unit",
        "neither",
        "negative",
        "trailing-zeros",
    ],
)
def test_quantity_formatting(quantity: Quantity, rendered: str) -> None:
    text = render_claim(make_claim(object=quantity, object_type=ObjectType.NUMBER), POS)
    assert text == f"Project Alpha | status | {rendered}\nAlpha is pending."


def test_quantity_with_currency_and_unit_is_unrenderable() -> None:
    """The M2 Claim contract accepts this combination, so render-1 must reject it itself."""
    claim = make_claim(
        object=Quantity(value=Decimal("5"), currency="LKR", unit="million"),
        object_type=ObjectType.MONEY,
    )
    with pytest.raises(UnrenderableClaim) as err:
        render_claim(claim, POS)
    assert err.value.kind is IntegrityKind.UNRENDERABLE_CLAIM
    assert err.value.item_id == "CLM-0000000000000001"
    assert "'LKR'" in str(err.value) and "'million'" in str(err.value)


@pytest.mark.parametrize(
    ("obj", "object_type", "rendered"),
    [
        (True, ObjectType.BOOLEAN, "true"),
        (False, ObjectType.BOOLEAN, "false"),
        ("2025-01", ObjectType.DATE, "2025-01"),
        ("On Hold (pending review)", ObjectType.TEXT, "On Hold (pending review)"),
    ],
)
def test_boolean_date_and_text_objects(obj: object, object_type: ObjectType, rendered: str) -> None:
    text = render_claim(make_claim(object=obj, object_type=object_type), POS)
    assert text == f"Project Alpha | status | {rendered}\nAlpha is pending."


def test_predicate_underscores_become_spaces() -> None:
    text = render_claim(make_claim(predicate="total_approved_budget"), POS)
    assert text.startswith("Project Alpha | total approved budget | pending\n")


# ------------------------------------------------- claim: negation, modality, period


def test_full_claim_line_golden() -> None:
    claim = make_claim(
        predicate="approved_budget",
        object=Quantity(value=Decimal("5000000"), currency="LKR"),
        object_type=ObjectType.MONEY,
        modality=Modality.APPROVED,
        valid_from="2025",
        valid_to="2025-12",
        negated=True,
        evidence=[ev("EV-1", "first quote"), ev("EV-2", "Alpha", EvidenceRole.SCOPE),
                  ev("EV-3", "second quote")],
    )  # fmt: skip
    assert render_claim(claim, {"EV-1": 1, "EV-2": 0, "EV-3": 2}) == (
        "Project Alpha | approved budget | LKR 5000000 | negated | approved | 2025..2025-12\n"
        "first quote\nsecond quote"
    )


def test_negation_is_explicit_and_follows_the_object() -> None:
    assert render_claim(
        make_claim(object=True, object_type=ObjectType.BOOLEAN, negated=True), POS
    ) == ("Project Alpha | status | true | negated\nAlpha is pending.")
    assert (
        render_claim(make_claim(negated=False), POS)
        == "Project Alpha | status | pending\nAlpha is pending."
    )


@pytest.mark.parametrize("modality", [m for m in Modality if m is not Modality.UNKNOWN])
def test_known_modality_is_rendered(modality: Modality) -> None:
    text = render_claim(make_claim(modality=modality), POS)
    assert text == f"Project Alpha | status | pending | {modality.value}\nAlpha is pending."


def test_unknown_modality_is_omitted() -> None:
    assert render_claim(make_claim(modality=Modality.UNKNOWN), POS) == (
        "Project Alpha | status | pending\nAlpha is pending."
    )


@pytest.mark.parametrize(
    ("valid_from", "valid_to", "suffix"),
    [("2025", "2025-06", " | 2025..2025-06"), ("2025", None, " | 2025.."),
     (None, "2025-06-30", " | ..2025-06-30"), (None, None, "")],
    ids=["both", "from-only", "to-only", "neither"],
)  # fmt: skip
def test_periods(valid_from: str | None, valid_to: str | None, suffix: str) -> None:
    text = render_claim(make_claim(valid_from=valid_from, valid_to=valid_to), POS)
    assert text == f"Project Alpha | status | pending{suffix}\nAlpha is pending."


# ----------------------------------------------------------- claim: quote evidence


def test_only_quote_role_evidence_is_rendered() -> None:
    claim = make_claim(evidence=[ev("EV-1", "the quote"), ev("EV-2", "Alpha", EvidenceRole.SCOPE),
                                 ev("EV-3", "Amount (LKR)", EvidenceRole.HEADER)])  # fmt: skip
    assert render_claim(claim, {"EV-1": 2, "EV-2": 0, "EV-3": 1}) == (
        "Project Alpha | status | pending\nthe quote"
    )


@pytest.mark.parametrize("order", list(itertools.permutations(["EV-a", "EV-b", "EV-c"])))
def test_quotes_follow_stored_position_then_evidence_id(order: tuple[str, ...]) -> None:
    """List order never matters; EV-b and EV-c tie on position, so evidence_id breaks it."""
    quotes = {"EV-a": "first", "EV-b": "second", "EV-c": "third"}
    claim = make_claim(evidence=[ev(e, quotes[e]) for e in order])
    text = render_claim(claim, {"EV-c": 1, "EV-a": 0, "EV-b": 1})
    assert text == "Project Alpha | status | pending\nfirst\nsecond\nthird"


def test_positions_for_other_evidence_are_ignored() -> None:
    assert render_claim(make_claim(), {"EV-1": 7, "EV-other": 0}) == (
        "Project Alpha | status | pending\nAlpha is pending."
    )


def _quote_and_context_claim() -> Claim:
    return make_claim(
        evidence=[
            ev("EV-1", "the quote"),
            ev("EV-2", "Alpha", EvidenceRole.SCOPE),
            ev("EV-3", "Amount (LKR)", EvidenceRole.HEADER),
        ]
    )


def test_missing_quote_position_is_unrenderable() -> None:
    with pytest.raises(UnrenderableClaim, match="EV-1 has no stored position") as err:
        render_claim(_quote_and_context_claim(), {"EV-2": 0, "EV-3": 1})
    assert err.value.kind is IntegrityKind.UNRENDERABLE_CLAIM


@pytest.mark.parametrize("bad", [True, False, "0", 0.0, None])
def test_invalid_quote_position_is_unrenderable(bad: object) -> None:
    """bool is rejected although it is an int subclass; None counts as missing."""
    match = "no stored position" if bad is None else "non-integer position"
    with pytest.raises(UnrenderableClaim, match=match):
        render_claim(make_claim(), {"EV-1": bad})  # type: ignore[dict-item]


@pytest.mark.parametrize(
    "context_positions",
    [{}, {"EV-2": 0}, {"EV-3": 1}],
    ids=["both-missing", "header-missing", "scope-missing"],
)
def test_missing_scope_or_header_position_is_ignored(context_positions: dict[str, int]) -> None:
    text = render_claim(_quote_and_context_claim(), {"EV-1": 0, **context_positions})
    assert text == "Project Alpha | status | pending\nthe quote"


@pytest.mark.parametrize("bad", [True, "0", 0.5, None, [1]])
def test_invalid_scope_or_header_position_is_ignored(bad: object) -> None:
    positions = {"EV-1": 4, "EV-2": bad, "EV-3": bad}
    text = render_claim(_quote_and_context_claim(), positions)  # type: ignore[arg-type]
    assert text == "Project Alpha | status | pending\nthe quote"


def test_equal_quote_positions_tie_break_on_evidence_id() -> None:
    """Context evidence without positions does not take part in the ordering."""
    claim = make_claim(
        evidence=[
            ev("EV-z", "zeta"),
            ev("EV-s", "Alpha", EvidenceRole.SCOPE),
            ev("EV-a", "alpha"),
            ev("EV-m", "mu"),
        ]
    )
    text = render_claim(claim, {"EV-z": 3, "EV-a": 3, "EV-m": 3})
    assert text == "Project Alpha | status | pending\nalpha\nmu\nzeta"


@pytest.mark.parametrize(
    "positions",
    [{}, {"EV-1": 0, "EV-2": 1}, {"EV-1": "bad"}],
    ids=["no-positions", "valid-positions", "invalid-positions"],
)
def test_claim_without_quote_role_evidence_is_unrenderable(positions: dict[str, object]) -> None:
    claim = make_claim(
        evidence=[ev("EV-1", "Alpha", EvidenceRole.SCOPE), ev("EV-2", "LKR", EvidenceRole.HEADER)]
    )
    with pytest.raises(UnrenderableClaim, match="no quote-role evidence"):
        render_claim(claim, positions)  # type: ignore[arg-type]


def test_claim_with_invalid_utf8_is_an_integrity_error() -> None:
    claim = make_claim().model_copy(update={"subject": UNDECODABLE})  # as if loaded unvalidated
    with pytest.raises(RenderIntegrityError) as err:
        render_claim(claim, POS)
    assert err.value.kind is IntegrityKind.INVALID_RECORD
    assert not isinstance(err.value, UnrenderableClaim)


# ------------------------------------------------------------------- text spans


def text_unit(text: str, **kw: Any) -> SourceUnit:
    ((unit,),) = plan_sources(
        [span(DOC, "#/texts/0", text, **kw)], kw.get("fmt", DocumentFormat.PDF)
    ).batches
    return unit


def test_text_span_with_heading_path() -> None:
    unit = text_unit("Budget approved.", heading_path=["2. Finance", "2.1 Budget"])
    assert render_text_unit(unit, CONFIG) == "Budget approved.\n2. Finance > 2.1 Budget"


def test_text_span_without_headings_keeps_the_newline() -> None:
    assert render_text_unit(text_unit("Budget approved."), CONFIG) == "Budget approved.\n"


def test_xlsx_text_span_uses_the_heading_path_only() -> None:
    unit = text_unit("Notes", fmt=DocumentFormat.XLSX, page=None, sheet="Budget", cell="A1",
                     heading_path=["Summary"])  # fmt: skip
    assert unit.context == 'sheet "Budget" > Summary'  # M2's planner context includes the sheet
    assert render_text_unit(unit, CONFIG) == "Notes\nSummary"  # render-1 does not


def test_heading_context_disabled_is_a_configuration_error() -> None:
    config = CONFIG.model_copy(update={"heading_context_in_span_text": False})
    with pytest.raises(ConfigurationError, match="heading_context_in_span_text"):
        render_text_unit(text_unit("x"), config)


def test_unknown_plan_sources_contract_is_a_configuration_error() -> None:
    config = CONFIG.model_copy(update={"plan_sources_contract_version": "m2-plan_sources-2"})
    with pytest.raises(ConfigurationError, match="plan_sources"):
        render_text_unit(text_unit("x"), config)


def test_text_span_with_invalid_utf8_is_an_integrity_error() -> None:
    unit = text_unit("placeholder")
    bad_span = unit.spans[0].model_copy(update={"text": UNDECODABLE})
    bad_unit = dataclasses.replace(unit, text=UNDECODABLE, spans=(bad_span,))
    with pytest.raises(RenderIntegrityError) as err:
        render_text_unit(bad_unit, CONFIG)
    assert err.value.kind is IntegrityKind.INVALID_RECORD


def test_a_row_unit_is_not_a_text_unit() -> None:
    (row,) = row_units([["Alpha", "pending"], ["Beta", "5"]])[:1]
    with pytest.raises(RenderIntegrityError, match="expected a text unit"):
        render_text_unit(row, CONFIG)


# -------------------------------------------------------------------- table rows


def row_units(rows: list[list[str]]) -> list[SourceUnit]:
    plan = plan_sources(xlsx_table(DOC, "Budget", rows), DocumentFormat.XLSX)
    return [u for batch in plan.batches for u in batch]


def test_header_row_rendering_keeps_m2_sheet_and_column_context() -> None:
    (unit,) = row_units([["Project", "Amount (LKR)"], ["Alpha", "5,000"]])
    assert render_row_unit(unit) == (
        'sheet "Budget" > columns: Project | Amount (LKR)\nProject = Alpha | Amount (LKR) = 5,000'
    )


def test_row_without_header_renders_values_only() -> None:
    units = row_units([["Alpha", "pending"], ["Beta", "5"]])
    assert [render_row_unit(u) for u in units] == [
        'sheet "Budget"\nAlpha | pending',
        'sheet "Budget"\nBeta | 5',
    ]


def test_row_with_empty_context_keeps_the_newline() -> None:
    cells = [span(DOC, "#/tables/0", text, fmt=DocumentFormat.DOCX, kind=SpanKind.TABLE_CELL,
                  page=None, order=i, table=("#/tables/0", 0, i))
             for i, text in enumerate(["v1", "v2"])]  # fmt: skip
    ((unit,),) = plan_sources(cells, DocumentFormat.DOCX).batches
    assert unit.context == ""
    assert render_row_unit(unit) == "\nv1 | v2"


def test_a_text_unit_is_not_a_row_unit() -> None:
    with pytest.raises(RenderIntegrityError, match="expected a table-row unit"):
        render_row_unit(text_unit("x"))


def test_row_with_invalid_utf8_is_an_integrity_error() -> None:
    (unit,) = row_units([["Project", "Amount (LKR)"], ["Alpha", "5,000"]])
    with pytest.raises(RenderIntegrityError) as err:
        render_row_unit(dataclasses.replace(unit, text=UNDECODABLE))
    assert err.value.kind is IntegrityKind.INVALID_RECORD


# ------------------------------------------------------------------ content hash


@pytest.mark.parametrize(
    ("text", "hashed_bytes"),
    [
        ("abc", b'{"renderer_version":"render-1","text":"abc"}'),
        ("Café\nA > B", b'{"renderer_version":"render-1","text":"Caf\xc3\xa9\\nA > B"}'),
        ("", b'{"renderer_version":"render-1","text":""}'),
        ('say "hi"', b'{"renderer_version":"render-1","text":"say \\"hi\\""}'),
    ],
    ids=["ascii", "unicode-and-newline", "empty", "quotes"],
)
def test_content_hash_has_exactly_two_inputs(text: str, hashed_bytes: bytes) -> None:
    assert content_sha256(text) == hashlib.sha256(hashed_bytes).hexdigest()


def test_content_hash_covers_the_renderer_version(monkeypatch: pytest.MonkeyPatch) -> None:
    before = content_sha256("abc")
    monkeypatch.setattr(render, "RENDERER_VERSION", "render-x")
    after = content_sha256("abc")
    assert after != before
    assert after == hashlib.sha256(b'{"renderer_version":"render-x","text":"abc"}').hexdigest()


def test_content_hash_depends_only_on_rendered_text() -> None:
    """Different claim, evidence and span IDs with identical rendered text hash the same."""
    one = make_claim(evidence=[ev("EV-1", "Alpha is pending.")])
    two = make_claim(claim_id="CLM-0000000000000002", evidence=[ev("EV-9", "Alpha is pending.")])
    a, b = render_claim(one, {"EV-1": 0}), render_claim(two, {"EV-9": 3})
    assert a == b and content_sha256(a) == content_sha256(b)


def test_content_hash_rejects_invalid_utf8() -> None:
    with pytest.raises(RenderIntegrityError) as err:
        content_sha256(UNDECODABLE)
    assert err.value.kind is IntegrityKind.INVALID_RECORD
