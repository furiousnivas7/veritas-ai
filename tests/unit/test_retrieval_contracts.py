"""P1 step 2: retrieval contracts (signature record, render configuration, errors)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from veritas.core.config import Settings
from veritas.retrieval.contracts import (
    ConfigurationError,
    CorpusConfig,
    IntegrityKind,
    ItemKind,
    RenderIntegrityError,
    RetrievalError,
    SignatureItem,
    UnrenderableClaim,
)
from veritas.retrieval.render import PLAN_SOURCES_CONTRACT_VERSION, RENDERER_VERSION

H = "e" * 64


def test_item_kinds() -> None:
    assert [k.value for k in ItemKind] == ["claim", "text_span", "table_row"]


def test_integrity_kinds_match_the_approved_checks() -> None:
    assert [k.value for k in IntegrityKind] == [
        "invalid_record",
        "span_version_mismatch",
        "malformed_table_location",
        "duplicate_table_cell",
        "claim_document_mismatch",
        "evidence_outside_document",
        "row_cells_inconsistent",
        "unrenderable_claim",
        "run_incomplete",
    ]


@pytest.mark.parametrize("kind", [ItemKind.TEXT_SPAN, ItemKind.TABLE_ROW])
def test_span_and_row_items_must_use_an_empty_run_id(kind: ItemKind) -> None:
    item = SignatureItem(item_kind=kind, item_id="X", document_id="D", run_id="", content_sha256=H)
    assert item.as_tuple() == (kind.value, "X", "D", "", H)
    with pytest.raises(ValidationError, match="run_id must be ''"):
        SignatureItem(
            item_kind=kind, item_id="X", document_id="D", run_id="RUN-1", content_sha256=H
        )


def test_claim_items_must_carry_a_run_id() -> None:
    with pytest.raises(ValidationError, match="extraction run_id"):
        SignatureItem(
            item_kind=ItemKind.CLAIM, item_id="C", document_id="D", run_id="", content_sha256=H
        )


@pytest.mark.parametrize(
    "bad",
    [{"content_sha256": "E" * 64}, {"content_sha256": "e" * 63}, {"item_id": ""},
     {"document_id": ""}, {"extra": "x"}],
    ids=["uppercase-hash", "short-hash", "empty-item-id", "empty-document-id", "extra-field"],
)  # fmt: skip
def test_signature_item_validation(bad: dict[str, str]) -> None:
    fields = {"item_kind": ItemKind.CLAIM, "item_id": "C", "document_id": "D",
              "run_id": "R", "content_sha256": H} | bad  # fmt: skip
    with pytest.raises(ValidationError):
        SignatureItem(**fields)  # type: ignore[arg-type]


def test_signature_items_are_immutable_and_keyed() -> None:
    item = SignatureItem(
        item_kind=ItemKind.CLAIM, item_id="C", document_id="D", run_id="R", content_sha256=H
    )
    assert item.key() == ("claim", "C")
    with pytest.raises(ValidationError):
        item.run_id = "R2"  # type: ignore[misc]


@pytest.mark.parametrize("policy", ["detect", "never"])
def test_corpus_config_from_settings(policy: str) -> None:
    config = CorpusConfig.from_settings(Settings(table_header_policy=policy))  # type: ignore[arg-type]
    assert config == CorpusConfig(
        renderer_version=RENDERER_VERSION,
        heading_context_in_span_text=True,
        table_header_policy=policy,  # type: ignore[arg-type]
        plan_sources_contract_version=PLAN_SOURCES_CONTRACT_VERSION,
    )


def test_corpus_config_rejects_unknown_renderers() -> None:
    with pytest.raises(ValidationError):
        CorpusConfig(
            renderer_version="render-2",  # type: ignore[arg-type]
            heading_context_in_span_text=True,
            table_header_policy="detect",
            plan_sources_contract_version=PLAN_SOURCES_CONTRACT_VERSION,
        )


def test_error_hierarchy() -> None:
    err = UnrenderableClaim("no quote-role evidence", "CLM-1")
    assert isinstance(err, RenderIntegrityError) and isinstance(err, RetrievalError)
    assert err.kind is IntegrityKind.UNRENDERABLE_CLAIM and err.item_id == "CLM-1"
    assert str(err) == "unrenderable_claim: no quote-role evidence (CLM-1)"
    assert issubclass(ConfigurationError, RetrievalError)
