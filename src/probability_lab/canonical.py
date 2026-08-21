"""Canonical JSON and identifiers used by the append-only ledger."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from probability_lab.runtime_metrics import record_canonical_encode


def canonical_json(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    record_canonical_encode(encoded)
    return encoded


def semantic_id(prefix: str, value: Any) -> str:
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def _identified_canonical_json_bytes(
    prefix: str,
    id_key: str,
    content: Mapping[str, Any],
    *,
    trailing_lf: bool = True,
) -> tuple[str, bytes]:
    """Compose one identified canonical object without encoding content twice.

    ``semantic_id(prefix, content)`` hashes the canonical content object, while
    the published object adds ``id_key`` to that same content.  Encoding both
    dictionaries independently revisits every nested value.  This private
    helper encodes each top-level content value once, streams those exact bytes
    into the content hash, and inserts the fixed-width identifier into the
    published bytearray afterward.  Its result is byte-for-byte identical to
    the two ordinary canonical operations.
    """

    if not isinstance(prefix, str) or not prefix:
        raise ValueError("semantic identifier prefix must be nonempty text")
    if not isinstance(id_key, str) or not id_key or id_key in content:
        raise ValueError("semantic identifier key must be new nonempty text")
    if any(not isinstance(key, str) for key in content):
        raise TypeError("canonical object keys must be text")

    content_keys = sorted(content)
    outer_keys = sorted((*content_keys, id_key))
    content_hash = hashlib.sha256()
    content_hash.update(b"{")
    content_index = 0
    outer = bytearray(b"{")
    identifier_start: int | None = None
    identifier_end: int | None = None
    placeholder = canonical_json(f"{prefix}:{'0' * 64}").encode("utf-8")

    for outer_index, key in enumerate(outer_keys):
        if outer_index:
            outer.extend(b",")
        encoded_key = canonical_json(key).encode("utf-8")
        outer.extend(encoded_key)
        outer.extend(b":")
        if key == id_key:
            identifier_start = len(outer)
            outer.extend(placeholder)
            identifier_end = len(outer)
            continue

        encoded_value = canonical_json(content[key]).encode("utf-8")
        outer.extend(encoded_value)
        if content_index:
            content_hash.update(b",")
        content_hash.update(encoded_key)
        content_hash.update(b":")
        content_hash.update(encoded_value)
        content_index += 1

    content_hash.update(b"}")
    identifier = f"{prefix}:{content_hash.hexdigest()}"
    encoded_identifier = canonical_json(identifier).encode("utf-8")
    if (
        identifier_start is None
        or identifier_end is None
        or len(encoded_identifier) != identifier_end - identifier_start
    ):
        raise ValueError("semantic identifier placeholder width is inconsistent")
    outer[identifier_start:identifier_end] = encoded_identifier
    outer.extend(b"}")
    if trailing_lf:
        outer.extend(b"\n")
    return identifier, bytes(outer)
