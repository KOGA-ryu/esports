"""Direct file publication for canonical selective-report catalog bytes.

The returned outcome and receipt prove current bytes only.  They do not claim
that a file was created by this invocation or that arbitrary bytes have catalog
meaning; semantic binding remains in the replayed catalog/result boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from probability_lab.domain import DomainValidationError
from probability_lab.selective_game_report_catalog import (
    MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES,
    SelectiveGameReportCatalog,
    SelectiveGameReportCatalogError,
    render_selective_game_report_catalog_bytes,
)
from probability_lab.selective_game_report_publication import (
    SelectiveGameReportPublicationError,
    _write_direct_canonical_bytes,
    validate_selective_game_analysis_report_file_receipt,
)


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class SelectiveGameReportCatalogPublicationError(DomainValidationError):
    """Canonical catalog bytes cannot be safely created, reused, or verified."""


@dataclass(frozen=True, slots=True)
class _SelectiveGameReportCatalogWriteOutcome:
    """Private immediate byte outcome with no durable side-effect claim."""

    path: Path
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
            or not self.path.name
        ):
            raise SelectiveGameReportCatalogPublicationError(
                "catalog write path must be canonical and direct"
            )
        if (
            not isinstance(self.sha256, str)
            or _SHA256_RE.fullmatch(self.sha256) is None
        ):
            raise SelectiveGameReportCatalogPublicationError(
                "catalog write SHA-256 is malformed"
            )
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES
        ):
            raise SelectiveGameReportCatalogPublicationError(
                "catalog write byte count is outside its bound"
            )


def validate_selective_game_report_catalog_file_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
) -> bytes:
    """Verify current direct mode-0600 bytes without assigning semantics."""

    try:
        return validate_selective_game_analysis_report_file_receipt(
            path,
            expected_sha256=expected_sha256,
            expected_byte_count=expected_byte_count,
            maximum=MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES,
        )
    except SelectiveGameReportPublicationError as exc:
        raise SelectiveGameReportCatalogPublicationError(
            "catalog file receipt is invalid"
        ) from exc


def write_selective_game_report_catalog(
    path: Path,
    value: SelectiveGameReportCatalog,
) -> _SelectiveGameReportCatalogWriteOutcome:
    """Create or exactly reuse one replayed canonical catalog, never overwrite."""

    if type(value) is not SelectiveGameReportCatalog:
        raise SelectiveGameReportCatalogPublicationError(
            "catalog publication value must be SelectiveGameReportCatalog"
        )
    try:
        raw = render_selective_game_report_catalog_bytes(value)
        outcome = _write_direct_canonical_bytes(
            path,
            raw,
            maximum=MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES,
        )
        return _SelectiveGameReportCatalogWriteOutcome(
            path=outcome.path,
            sha256=outcome.sha256,
            byte_count=outcome.byte_count,
        )
    except SelectiveGameReportCatalogPublicationError:
        raise
    except (
        SelectiveGameReportCatalogError,
        SelectiveGameReportPublicationError,
    ) as exc:
        raise SelectiveGameReportCatalogPublicationError(
            "catalog publication replay or direct write failed"
        ) from exc


__all__ = [
    "SelectiveGameReportCatalogPublicationError",
    "validate_selective_game_report_catalog_file_receipt",
    "write_selective_game_report_catalog",
]
