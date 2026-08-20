"""Canonical JSON and identifiers used by the append-only ledger."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from probability_lab.runtime_metrics import record_canonical_encode


def canonical_json(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    record_canonical_encode(encoded)
    return encoded


def semantic_id(prefix: str, value: Any) -> str:
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"
