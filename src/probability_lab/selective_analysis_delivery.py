"""Replay-bound delivery of selective reports and their canonical catalog.

This module composes the existing multi-run Report v2 workflow and report
catalog without replaying the expensive retained-source graph twice.  A direct
delivery call resolves the graph once, derives every canonical byte string
from that resolution, preflights the complete destination set, and optionally
publishes reports before the catalog.

The public result retains only private reconstruction inputs.  Every public
ID, mapping, renderer, and validator repeats complete retained-source replay;
when publication was requested it also proves every current direct mode-0600
file.  File presence never claims whether this or another invocation created
the bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import stat

from probability_lab.canonical import _identified_canonical_json_bytes
from probability_lab.domain import DomainValidationError
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisBatchWorkflowError,
    SelectiveAnalysisMultiRunWorkflowRequest,
    _SelectiveAnalysisBatchResolution,
    _resolve_selective_analysis_multi_run_workflow,
)
from probability_lab.selective_game_report import (
    MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
    SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
)
from probability_lab.selective_game_report_catalog import (
    MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES,
    SELECTIVE_GAME_REPORT_CATALOG_VERSION,
    SelectiveGameReportCatalogError,
    _build_catalog_after_resolution,
)
from probability_lab.selective_game_report_catalog_publication import (
    SelectiveGameReportCatalogPublicationError,
    validate_selective_game_report_catalog_file_receipt,
)
from probability_lab.selective_game_report_publication import (
    SelectiveGameReportPublicationError,
    _open_direct_parent,
    _write_direct_canonical_bytes,
    validate_selective_game_analysis_report_file_receipt,
)


SELECTIVE_ANALYSIS_DELIVERY_VERSION = "chess-selective-analysis-delivery-v1"
MAX_SELECTIVE_ANALYSIS_DELIVERY_BYTES = 2 * 1024 * 1024


class SelectiveAnalysisDeliveryError(DomainValidationError):
    """A report-and-catalog delivery cannot be completely replayed and proved."""


@dataclass(frozen=True, slots=True)
class _OutputDirectoryIdentity:
    path: Path
    device: int
    inode: int
    mode: int


@dataclass(frozen=True, slots=True)
class _DeliveryFile:
    path: Path
    raw: bytes
    sha256: str
    byte_count: int
    maximum: int
    is_catalog: bool


@dataclass(frozen=True, slots=True)
class _DeliveryParts:
    content: dict[str, object]
    delivery_id: str
    canonical_bytes: bytes
    files: tuple[_DeliveryFile, ...]


def _capture_output_directory(path: object) -> _OutputDirectoryIdentity:
    """Pin one existing direct directory and every component in its path."""

    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or not path.name
        or path != path.resolve(strict=False)
    ):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis output directory must be absolute and canonical"
        )
    descriptor: int | None = None
    try:
        metadata = os.lstat(path)
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise SelectiveAnalysisDeliveryError(
                "selective analysis output directory must be a direct directory"
            )
        descriptor = _open_direct_parent(path / ".selective-analysis-delivery-probe")
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino)
            != (metadata.st_dev, metadata.st_ino)
        ):
            raise SelectiveAnalysisDeliveryError(
                "selective analysis output directory was rebound while opening"
            )
        return _OutputDirectoryIdentity(
            path=path,
            device=opened.st_dev,
            inode=opened.st_ino,
            mode=opened.st_mode,
        )
    except SelectiveAnalysisDeliveryError:
        raise
    except (OSError, SelectiveGameReportPublicationError) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis output directory is unavailable or indirect"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _same_output_directory(
    before: _OutputDirectoryIdentity,
    after: _OutputDirectoryIdentity,
) -> bool:
    return (
        before.path == after.path
        and before.device == after.device
        and before.inode == after.inode
        and before.mode == after.mode
    )


def _report_file_name(report_id: str) -> str:
    try:
        prefix, digest = report_id.rsplit(":", 1)
    except (AttributeError, ValueError) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis report identity is malformed"
        ) from exc
    if prefix != SELECTIVE_GAME_ANALYSIS_REPORT_VERSION or (
        len(digest) != 64
        or any(
            character not in "0123456789abcdef" for character in digest
        )
    ):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis report identity is malformed"
        )
    return f"selective-game-analysis-report-v2-{digest}.json"


def _catalog_file_name(catalog_id: str) -> str:
    try:
        prefix, digest = catalog_id.rsplit(":", 1)
    except (AttributeError, ValueError) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis catalog identity is malformed"
        ) from exc
    if prefix != SELECTIVE_GAME_REPORT_CATALOG_VERSION or (
        len(digest) != 64
        or any(
            character not in "0123456789abcdef" for character in digest
        )
    ):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis catalog identity is malformed"
        )
    return f"selective-game-report-catalog-v1-{digest}.json"


def _parts_from_resolution(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    output_directory: Path,
    write_requested: bool,
    resolution: _SelectiveAnalysisBatchResolution,
) -> _DeliveryParts:
    if type(write_requested) is not bool:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis write request must be boolean"
        )
    _catalog, catalog_raw = _build_catalog_after_resolution(request, resolution)
    try:
        catalog_mapping = json.loads(catalog_raw)
        catalog_id = catalog_mapping["catalog_id"]
        coverage = catalog_mapping["coverage"]
        blockers = catalog_mapping["blockers"]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise SelectiveAnalysisDeliveryError(
            "same-call selective analysis catalog is structurally invalid"
        ) from exc
    if not isinstance(catalog_id, str):
        raise SelectiveAnalysisDeliveryError(
            "same-call selective analysis catalog identity is malformed"
        )

    reports: list[dict[str, object]] = []
    files: list[_DeliveryFile] = []
    for item in resolution.reports:
        file_name = _report_file_name(item.report_id)
        path = output_directory / file_name
        if (
            type(item.canonical_report_bytes) is not bytes
            or not 1
            <= len(item.canonical_report_bytes)
            <= MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES
            or hashlib.sha256(item.canonical_report_bytes).hexdigest()
            != item.sha256
        ):
            raise SelectiveAnalysisDeliveryError(
                "same-call selective analysis report byte count is inconsistent"
            )
        reports.append(
            {
                "byte_count": len(item.canonical_report_bytes),
                "engine_game_id": item.engine_game_id,
                "file_name": file_name,
                "performance_run_id": item.performance_run_id,
                "report_id": item.report_id,
                "selected_occurrence_count": item.selected_occurrence_count,
                "sha256": item.sha256,
                "source_game_id": item.source_game_id,
                "start_time_utc": item.start_time_utc.isoformat().replace(
                    "+00:00", "Z"
                ),
            }
        )
        files.append(
            _DeliveryFile(
                path=path,
                raw=item.canonical_report_bytes,
                sha256=item.sha256,
                byte_count=len(item.canonical_report_bytes),
                maximum=MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES,
                is_catalog=False,
            )
        )

    catalog_digest = hashlib.sha256(catalog_raw).hexdigest()
    catalog_name = _catalog_file_name(catalog_id)
    files.append(
        _DeliveryFile(
            path=output_directory / catalog_name,
            raw=catalog_raw,
            sha256=catalog_digest,
            byte_count=len(catalog_raw),
            maximum=MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES,
            is_catalog=True,
        )
    )
    if len({item.path.name for item in files}) != len(files):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery filenames are ambiguous"
        )
    if any(item.path.parent != output_directory for item in files):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery escaped its direct output directory"
        )

    content: dict[str, object] = {
        "blockers": blockers,
        "catalog": {
            "byte_count": len(catalog_raw),
            "catalog_id": catalog_id,
            "file_name": catalog_name,
            "sha256": catalog_digest,
        },
        "claim_boundary": {
            "catalog_is_processed_after_reports_when_write_requested": True,
            "catalog_rebuilt_from_same_source_replay": True,
            "database_writes": 0,
            "engine_processes_started": 0,
            "write_path_preflights_all_destination_conflicts": True,
            "file_presence_verified": write_requested,
            "fitting_or_scoring_performed": False,
            "holdout_consumed": False,
            "network_requests": 0,
            "publication_history_claimed": False,
            "report_and_catalog_bytes_rebuilt_from_retained_sources": True,
            "report_set_publication_is_atomic": False,
            "source_store_paths_published": False,
        },
        "contract_version": SELECTIVE_ANALYSIS_DELIVERY_VERSION,
        "coverage": coverage,
        "performance_run_ids": list(sorted(request.performance_run_ids)),
        "publication": {
            "catalog_file_name": catalog_name,
            "report_file_names": [item["file_name"] for item in reports],
            "status": "verified-present" if write_requested else "not-requested",
            "write_requested": write_requested,
        },
        "reports": reports,
    }
    delivery_id, raw = _identified_canonical_json_bytes(
        SELECTIVE_ANALYSIS_DELIVERY_VERSION,
        "delivery_id",
        content,
    )
    if len(raw) > MAX_SELECTIVE_ANALYSIS_DELIVERY_BYTES:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery exceeds its canonical byte bound"
        )
    for private_path in (
        request.performance_store_path,
        request.screen_store_path,
        request.deep_store_path,
        output_directory,
    ):
        if str(private_path).encode("utf-8") in raw:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis delivery exposes a local filesystem path"
            )
    return _DeliveryParts(
        content=content,
        delivery_id=delivery_id,
        canonical_bytes=raw,
        files=tuple(files),
    )


def _verify_file(item: _DeliveryFile) -> None:
    try:
        if item.is_catalog:
            actual = validate_selective_game_report_catalog_file_receipt(
                item.path,
                expected_sha256=item.sha256,
                expected_byte_count=item.byte_count,
            )
        else:
            actual = validate_selective_game_analysis_report_file_receipt(
                item.path,
                expected_sha256=item.sha256,
                expected_byte_count=item.byte_count,
                maximum=item.maximum,
            )
    except (
        SelectiveGameReportCatalogPublicationError,
        SelectiveGameReportPublicationError,
    ) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery file is not verified-present"
        ) from exc
    if actual != item.raw:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery file differs from replayed canonical bytes"
        )


def _preflight_existing_files(files: tuple[_DeliveryFile, ...]) -> None:
    """Reject every existing conflict before creating any absent destination."""

    for item in files:
        if os.path.lexists(item.path):
            _verify_file(item)


def _publish_files(
    files: tuple[_DeliveryFile, ...],
    *,
    output_identity: _OutputDirectoryIdentity,
) -> None:
    """Publish reports first and the catalog last, then verify the complete set."""

    _preflight_existing_files(files)
    for item in files:
        try:
            _write_direct_canonical_bytes(
                item.path,
                item.raw,
                maximum=item.maximum,
                expected_parent_identity=(
                    output_identity.device,
                    output_identity.inode,
                ),
            )
        except SelectiveGameReportPublicationError as exc:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis direct publication failed"
            ) from exc
    for item in files:
        _verify_file(item)


def _validated_parts(
    request: object,
    output_directory: object,
    write_requested: object,
) -> _DeliveryParts:
    before = _capture_output_directory(output_directory)
    try:
        if type(request) is not SelectiveAnalysisMultiRunWorkflowRequest:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis delivery request is not typed"
            )
        if type(write_requested) is not bool:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis write request must be boolean"
            )
        resolution = _resolve_selective_analysis_multi_run_workflow(request)
        parts = _parts_from_resolution(
            request,
            before.path,
            write_requested,
            resolution,
        )
        if write_requested:
            for item in parts.files:
                _verify_file(item)
        return parts
    except SelectiveAnalysisDeliveryError:
        raise
    except (
        SelectiveAnalysisBatchWorkflowError,
        SelectiveGameReportCatalogError,
    ) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis retained-source replay failed"
        ) from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery object is structurally invalid"
        ) from exc
    finally:
        after = _capture_output_directory(output_directory)
        if not _same_output_directory(before, after):
            raise SelectiveAnalysisDeliveryError(
                "selective analysis output directory changed during replay"
            )


@dataclass(frozen=True, slots=True)
class SelectiveAnalysisDeliveryResult:
    """Private source pins whose public emissions are fully replay-validated."""

    workflow_request: SelectiveAnalysisMultiRunWorkflowRequest = field(
        repr=False, compare=False
    )
    output_directory: Path = field(repr=False, compare=False)
    write_requested: bool

    def __post_init__(self) -> None:
        self._validated_parts()

    def _validated_parts(self) -> _DeliveryParts:
        try:
            return _validated_parts(
                self.workflow_request,
                self.output_directory,
                self.write_requested,
            )
        except SelectiveAnalysisDeliveryError:
            raise
        except (AttributeError, TypeError, ValueError) as exc:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis delivery result is structurally forged"
            ) from exc

    @property
    def delivery_id(self) -> str:
        return self._validated_parts().delivery_id

    def to_mapping(self) -> dict[str, object]:
        parts = self._validated_parts()
        return {"delivery_id": parts.delivery_id, **parts.content}


def _new_result_unchecked(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    output_directory: Path,
    write_requested: bool,
) -> SelectiveAnalysisDeliveryResult:
    result = object.__new__(SelectiveAnalysisDeliveryResult)
    object.__setattr__(result, "workflow_request", request)
    object.__setattr__(result, "output_directory", output_directory)
    object.__setattr__(result, "write_requested", write_requested)
    return result


def _deliver_selective_analysis_and_bytes(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    output_directory: Path,
    *,
    write_output: bool = False,
) -> tuple[SelectiveAnalysisDeliveryResult, bytes]:
    """Resolve exactly once for an immediate delivery and canonical CLI receipt."""

    before = _capture_output_directory(output_directory)
    try:
        if type(request) is not SelectiveAnalysisMultiRunWorkflowRequest:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis delivery request is not typed"
            )
        if type(write_output) is not bool:
            raise SelectiveAnalysisDeliveryError(
                "selective analysis write request must be boolean"
            )
        resolution = _resolve_selective_analysis_multi_run_workflow(request)
        parts = _parts_from_resolution(
            request,
            before.path,
            write_output,
            resolution,
        )
        if write_output:
            _publish_files(parts.files, output_identity=before)
        result = _new_result_unchecked(request, before.path, write_output)
        return result, parts.canonical_bytes
    except SelectiveAnalysisDeliveryError:
        raise
    except (
        SelectiveAnalysisBatchWorkflowError,
        SelectiveGameReportCatalogError,
    ) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis retained-source replay failed"
        ) from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery inputs are structurally invalid"
        ) from exc
    finally:
        after = _capture_output_directory(output_directory)
        if not _same_output_directory(before, after):
            raise SelectiveAnalysisDeliveryError(
                "selective analysis output directory changed during delivery"
            )


def deliver_selective_analysis(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    output_directory: Path,
    *,
    write_output: bool = False,
) -> SelectiveAnalysisDeliveryResult:
    """Plan or publish a replayed report set and catalog with one source replay."""

    return _deliver_selective_analysis_and_bytes(
        request,
        output_directory,
        write_output=write_output,
    )[0]


def render_selective_analysis_delivery_bytes(
    value: SelectiveAnalysisDeliveryResult,
) -> bytes:
    """Render canonical delivery bytes after complete replay and file checks."""

    if type(value) is not SelectiveAnalysisDeliveryResult:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery must be SelectiveAnalysisDeliveryResult"
        )
    return value._validated_parts().canonical_bytes


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError("duplicate JSON key")
        output[key] = value
    return output


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON value: {value}")


def validate_selective_analysis_delivery_bytes(
    raw: bytes,
    *,
    workflow_request: SelectiveAnalysisMultiRunWorkflowRequest,
    output_directory: Path,
    write_requested: bool,
) -> SelectiveAnalysisDeliveryResult:
    """Require exact canonical delivery bytes from complete retained replay."""

    if (
        type(raw) is not bytes
        or not raw
        or len(raw) > MAX_SELECTIVE_ANALYSIS_DELIVERY_BYTES
    ):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery bytes are empty or oversized"
        )
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (
        json.JSONDecodeError,
        RecursionError,
        UnicodeDecodeError,
        ValueError,
    ):
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery JSON is malformed"
        ) from None
    expected = _validated_parts(
        workflow_request,
        output_directory,
        write_requested,
    )
    if not isinstance(parsed, dict) or raw != expected.canonical_bytes:
        raise SelectiveAnalysisDeliveryError(
            "selective analysis delivery bytes disagree with complete source replay"
        )
    return _new_result_unchecked(
        workflow_request,
        output_directory,
        write_requested,
    )


__all__ = [
    "MAX_SELECTIVE_ANALYSIS_DELIVERY_BYTES",
    "SELECTIVE_ANALYSIS_DELIVERY_VERSION",
    "SelectiveAnalysisDeliveryError",
    "SelectiveAnalysisDeliveryResult",
    "deliver_selective_analysis",
    "render_selective_analysis_delivery_bytes",
    "validate_selective_analysis_delivery_bytes",
]
