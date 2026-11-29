"""P1 step 2: canonical JSON and the C6 provenance-aware corpus signature."""

from __future__ import annotations

import hashlib
import itertools
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path

import pytest

from veritas.retrieval.canonical import (
    CanonicalJsonError,
    canonical_bytes,
    canonical_json,
    canonical_sha256,
    corpus_signature,
)
from veritas.retrieval.contracts import DuplicateItemKeyError, ItemKind, SignatureItem

H1, H2, H3 = "a" * 64, "b" * 64, "c" * 64

# ------------------------------------------------------------------ canonical JSON


def test_key_order_does_not_change_the_output() -> None:
    a = {"b": 1, "a": {"d": 2, "c": [3, {"z": None, "y": True}]}}
    b = {"a": {"c": [3, {"y": True, "z": None}], "d": 2}, "b": 1}
    assert (
        canonical_json(a) == canonical_json(b) == '{"a":{"c":[3,{"y":true,"z":null}],"d":2},"b":1}'
    )


def test_output_is_stable_across_calls() -> None:
    value = {"k": [1, 2.5, "x", None, False], "j": {"n": -3}}
    assert len({canonical_json(value) for _ in range(50)}) == 1


def test_unicode_is_preserved_not_escaped() -> None:
    value = {"text": "Café – கணக்கு 🙂"}
    assert canonical_json(value) == '{"text":"Café – கணக்கு 🙂"}'
    assert canonical_bytes(value) == '{"text":"Café – கணக்கு 🙂"}'.encode()


def test_nested_structures_and_tuples() -> None:
    assert canonical_json((1, [2, {"x": None}], True, "s")) == '[1,[2,{"x":null}],true,"s"]'
    assert canonical_json({"outer": {"inner": {"deep": [[], {}]}}}) == (
        '{"outer":{"inner":{"deep":[[],{}]}}}'
    )


def test_finite_floats_and_str_subclasses_are_json_native() -> None:
    assert canonical_json({"f": 1.5, "kind": ItemKind.CLAIM}) == '{"f":1.5,"kind":"claim"}'


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(bad: float) -> None:
    with pytest.raises(CanonicalJsonError, match="non-finite"):
        canonical_json({"a": [1, {"b": bad}]})


class _Colour(Enum):
    RED = 1


@pytest.mark.parametrize(
    "bad",
    [Decimal("1.5"), {1, 2}, b"bytes", object(), datetime(2026, 1, 1, tzinfo=UTC),
     Path("x"), _Colour.RED, frozenset()],
    ids=["decimal", "set", "bytes", "object", "datetime", "path", "enum", "frozenset"],
)  # fmt: skip
def test_unsupported_values_are_rejected_not_stringified(bad: object) -> None:
    with pytest.raises(CanonicalJsonError, match="unsupported type"):
        canonical_json({"a": [bad]})


@pytest.mark.parametrize("key", [1, None, 1.5, ("a",), True])
def test_non_string_keys_are_rejected_not_coerced(key: object) -> None:
    with pytest.raises(CanonicalJsonError, match="non-string key"):
        canonical_json({key: "value"})


def test_circular_references_are_rejected() -> None:
    loop: list[object] = []
    loop.append(loop)
    with pytest.raises(CanonicalJsonError, match="circular"):
        canonical_json(loop)


def test_invalid_utf8_is_rejected_when_encoding() -> None:
    undecodable = b"ok\xff".decode("utf-8", "surrogateescape")  # 'ok\udcff'
    with pytest.raises(CanonicalJsonError, match="UTF-8"):
        canonical_bytes({"text": undecodable})
    with pytest.raises(CanonicalJsonError, match="UTF-8"):
        canonical_sha256({"text": undecodable})


def test_canonical_sha256_is_sha256_of_the_utf8_canonical_text() -> None:
    assert (
        canonical_sha256({"b": "é", "a": 1})
        == hashlib.sha256(b'{"a":1,"b":"\xc3\xa9"}').hexdigest()
    )


# --------------------------------------------------------------- C6 corpus signature


def claim_item(**kw: str) -> SignatureItem:
    fields = {"item_id": "CLM-1", "document_id": "DOC-1", "run_id": "RUN-1", "content_sha256": H1}
    fields.update(kw)
    return SignatureItem(item_kind=ItemKind.CLAIM, **fields)


SPAN = SignatureItem(
    item_kind=ItemKind.TEXT_SPAN, item_id="DOC-1:#/texts/0", document_id="DOC-1",
    run_id="", content_sha256=H2,
)  # fmt: skip
ROW = SignatureItem(
    item_kind=ItemKind.TABLE_ROW, item_id="row:DOC-1:#/tables/0:r1", document_id="DOC-1",
    run_id="", content_sha256=H3,
)  # fmt: skip


def test_signature_golden_value() -> None:
    """Exact bytes: sorted by (item_kind, item_id), five fields, run_id '' for spans/rows."""
    expected = hashlib.sha256(
        b'[["claim","CLM-1","DOC-1","RUN-1","' + H1.encode() + b'"],'
        b'["table_row","row:DOC-1:#/tables/0:r1","DOC-1","","' + H3.encode() + b'"],'
        b'["text_span","DOC-1:#/texts/0","DOC-1","","' + H2.encode() + b'"]]'
    ).hexdigest()
    assert corpus_signature([SPAN, ROW, claim_item()]) == expected


def test_signature_is_independent_of_input_order() -> None:
    items = [claim_item(), claim_item(item_id="CLM-2"), SPAN, ROW]
    assert len({corpus_signature(p) for p in itertools.permutations(items)}) == 1


@pytest.mark.parametrize(
    "change",
    [{"run_id": "RUN-2"}, {"document_id": "DOC-2"}, {"content_sha256": "d" * 64},
     {"item_id": "CLM-9"}],
    ids=["run_id", "document_id", "content_sha256", "item_id"],
)  # fmt: skip
def test_changing_one_field_changes_the_signature(change: dict[str, str]) -> None:
    assert corpus_signature([claim_item(), SPAN]) != corpus_signature([claim_item(**change), SPAN])


def test_adding_or_removing_an_item_changes_the_signature() -> None:
    base = corpus_signature([claim_item(), SPAN])
    assert corpus_signature([claim_item(), SPAN, ROW]) != base
    assert corpus_signature([claim_item()]) != base
    assert corpus_signature([]) == hashlib.sha256(b"[]").hexdigest()


def test_values_are_preserved_exactly() -> None:
    padded = claim_item(item_id=" CLM-1 ")
    assert padded.item_id == " CLM-1 "  # no whitespace stripping
    assert corpus_signature([padded]) != corpus_signature([claim_item()])


def test_duplicate_keys_raise_instead_of_deduplicating() -> None:
    with pytest.raises(DuplicateItemKeyError) as err:
        corpus_signature([claim_item(), claim_item(document_id="DOC-2"), SPAN])
    assert err.value.keys == [("claim", "CLM-1")]
