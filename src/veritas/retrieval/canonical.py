"""Canonical JSON and SHA-256 hashing for Milestone 3 (ADR-003).

``canonical_json`` is the single serialisation used for every content hash and for the C6
corpus signature. It accepts only JSON-native values (None, bool, int, finite float, str,
list, tuple, and dict with str keys) and rejects everything else instead of coercing it.
Hashing always encodes the canonical text as strict UTF-8.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable

from veritas.retrieval.contracts import DuplicateItemKeyError, SignatureItem


class CanonicalJsonError(ValueError):
    """The value cannot be serialised canonically."""


def _check(value: object, path: str, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(f"non-finite number at {path}: {value!r}")
        return
    if isinstance(value, (list, tuple, dict)):
        if id(value) in active:
            raise CanonicalJsonError(f"circular reference at {path}")
        active.add(id(value))
        try:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise CanonicalJsonError(
                            f"non-string key at {path}: {key!r} ({type(key).__name__})"
                        )
                    _check(item, f"{path}[{key!r}]", active)
            else:
                for index, item in enumerate(value):
                    _check(item, f"{path}[{index}]", active)
        finally:
            active.discard(id(value))
        return
    raise CanonicalJsonError(f"unsupported type at {path}: {type(value).__qualname__}")


def canonical_json(value: object) -> str:
    """Deterministic JSON text: sorted keys, no whitespace, non-ASCII kept as is, no NaN or
    infinity, and no implicit conversion of unsupported values."""
    _check(value, "$", set())
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_bytes(value: object) -> bytes:
    """``canonical_json`` encoded as strict UTF-8. Strings that are not valid Unicode
    (lone surrogates, e.g. from undecodable source bytes) are rejected, never replaced."""
    text = canonical_json(value)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as e:
        raise CanonicalJsonError(f"not encodable as UTF-8: {e.reason} at position {e.start}") from e


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(value: object) -> str:
    return sha256_hex(canonical_bytes(value))


def corpus_signature(items: Iterable[SignatureItem]) -> str:
    """C6 (v4.2): SHA-256 over the canonical JSON of every item's
    ``(item_kind, item_id, document_id, run_id, content_sha256)``, sorted by
    ``(item_kind, item_id)``. Duplicate keys raise instead of being de-duplicated."""
    ordered = sorted(items, key=SignatureItem.key)
    duplicates = sorted(
        {a.key() for a, b in zip(ordered, ordered[1:], strict=False) if a.key() == b.key()}
    )
    if duplicates:
        raise DuplicateItemKeyError(duplicates)
    return canonical_sha256([list(item.as_tuple()) for item in ordered])
