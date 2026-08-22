"""Canonical index of source-replayed selective game reports.

The catalog is deliberately smaller than the reports it references.  It
contains portable identities and structural coverage only; report bodies,
outcome fields, local paths, model rows, and publication history remain outside
this contract.  Opaque report identities still commit to their full postgame
reports.  Every public ID, mapping, renderer, and validator repeats the full
retained-source multi-run replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json

from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    semantic_id,
)
from probability_lab.domain import DomainValidationError
from probability_lab.selective_analysis_batch_workflow import (
    SELECTIVE_ANALYSIS_BATCH_WORKFLOW_VERSION,
    SelectiveAnalysisBatchWorkflowError,
    SelectiveAnalysisMultiRunWorkflowRequest,
    _SelectiveAnalysisBatchResolution,
    _resolve_selective_analysis_multi_run_workflow,
)
from probability_lab.tactical_pgn import TACTICAL_PGN_PARSER_VERSION


SELECTIVE_GAME_REPORT_CATALOG_VERSION = (
    "chess-selective-game-report-catalog-v1"
)
SELECTIVE_GAME_REPORT_SOURCE_REPLAY_VERSION = (
    "chess-selective-game-report-source-replay-v1"
)
MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES = 2 * 1024 * 1024


class SelectiveGameReportCatalogError(DomainValidationError):
    """A report catalog cannot be proved from its retained source request."""


def _source_replay_mapping(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    *,
    clock_evidence_batch_id: str,
) -> dict[str, object]:
    engine_source = request.engine_source_batch
    return {
        "batch_bounds": {
            "max_engine_games": request.bounds.max_engine_games,
            "max_reports": request.bounds.max_reports,
            "max_selected_occurrences": (
                request.bounds.max_selected_occurrences
            ),
        },
        "clock_evidence_batch_id": clock_evidence_batch_id,
        "deep_engine_contract_id": request.deep_engine_contract_id,
        "engine_source": {
            "byte_count": engine_source.source_byte_length,
            "content_sha256": engine_source.source_content_sha256,
            "game_offset": engine_source.game_offset,
            "link_origin_authenticated": False,
            "parser_version": TACTICAL_PGN_PARSER_VERSION,
            "response_game_count": engine_source.response_game_count,
            "selected_game_count": engine_source.selected_game_count,
            "source_id": engine_source.source_id,
        },
        "opening_corpus_id": request.opening_book.corpus_id,
        "opening_prefix_index_id": request.opening_index._index_id_unchecked(),
        "performance_run_ids": list(sorted(request.performance_run_ids)),
        "policies": {
            "clock_policy_id": request.clock_policy.policy_id,
            "engine_episode_policy_id": request.episode_policy.policy_id,
            "engine_event_policy_id": request.event_policy.policy_id,
            "engine_interpretation_policy_id": (
                request.interpretation_policy.policy_id
            ),
            "screen_execution_policy_id": (
                request.screen_execution_policy.policy_id
            ),
        },
        "replay_bounds": {
            "max_games": request.replay_bounds.max_games,
            "max_positions": request.replay_bounds.max_positions,
            "max_transitions": request.replay_bounds.max_transitions,
        },
        "screen_engine_contract_id": request.screen_engine_contract_id,
        "workflow_version": SELECTIVE_ANALYSIS_BATCH_WORKFLOW_VERSION,
    }


def _content_mapping_from_resolution(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    resolution: _SelectiveAnalysisBatchResolution,
) -> dict[str, object]:
    ordered = tuple(
        sorted(
            resolution.reports,
            key=lambda item: (item.start_time_utc, item.source_game_id),
        )
    )
    if ordered != resolution.reports:
        raise SelectiveGameReportCatalogError(
            "report catalog source replay is not canonically ordered"
        )
    if len({item.source_game_id for item in ordered}) != len(ordered):
        raise SelectiveGameReportCatalogError(
            "report catalog source games are ambiguous"
        )
    blockers = []
    if resolution.screen_missing_request_count:
        blockers.append("screening_incomplete")
    if resolution.deep_missing_request_count:
        blockers.append("deep_evidence_incomplete")
    source_replay = {
        **_source_replay_mapping(
            request,
            clock_evidence_batch_id=resolution.clock_evidence_batch_id,
        ),
        "deep_evidence_set_id": resolution.deep_evidence_set_id,
        "engine_episode_plan_id": resolution.episode_plan_id,
        "engine_event_plan_id": resolution.event_plan_id,
        "engine_interpretation_id": resolution.interpretation_id,
        "screen_evidence_set_id": resolution.screen_evidence_set_id,
        "screen_work_plan_id": resolution.screen_work_plan_id,
    }
    return {
        "blockers": blockers,
        "claim_boundary": {
            "catalog_is_effective_sample_size": False,
            "catalog_is_model_or_split_readiness": False,
            "database_writes": 0,
            "engine_processes_started": 0,
            "network_requests": 0,
            "outcome_fields_embedded": False,
            "outcomes_used_for_inclusion_or_order": False,
            "referenced_reports_include_postgame_context": True,
            "report_bodies_embedded": False,
            "report_file_presence_claimed": False,
            "report_publication_history_claimed": False,
            "reports_rebuilt_from_retained_sources": True,
            "selected_candidate_coverage_only": True,
        },
        "contract_version": SELECTIVE_GAME_REPORT_CATALOG_VERSION,
        "coverage": {
            "deep_completed_request_count": (
                resolution.deep_completed_request_count
            ),
            "deep_missing_request_count": resolution.deep_missing_request_count,
            "deep_request_count": resolution.deep_request_count,
            "engine_game_count": resolution.engine_game_count,
            "exclusion_counts": dict(resolution.exclusion_counts),
            "interpretation_status_counts": dict(
                resolution.interpretation_status_counts
            ),
            "performance_game_count": resolution.performance_game_count,
            "performance_run_count": len(
                resolution.performance_run_game_counts
            ),
            "performance_run_game_counts": dict(
                resolution.performance_run_game_counts
            ),
            "report_count": len(ordered),
            "screen_missing_request_count": (
                resolution.screen_missing_request_count
            ),
            "screen_observation_count": resolution.screen_observation_count,
            "screen_request_count": resolution.screen_request_count,
            "selected_engine_game_count": (
                resolution.selected_engine_game_count
            ),
            "selected_occurrence_count": resolution.selected_occurrence_count,
        },
        "reports": [
            {
                "byte_count": len(item.canonical_report_bytes),
                "engine_game_id": item.engine_game_id,
                "performance_run_id": item.performance_run_id,
                "report_id": item.report_id,
                "selected_occurrence_count": item.selected_occurrence_count,
                "sha256": item.sha256,
                "source_game_id": item.source_game_id,
                "start_time_utc": item.start_time_utc.isoformat().replace(
                    "+00:00", "Z"
                ),
            }
            for item in ordered
        ],
        "source_replay": {
            "source_replay_id": semantic_id(
                SELECTIVE_GAME_REPORT_SOURCE_REPLAY_VERSION,
                source_replay,
            ),
            **source_replay,
        },
    }


@dataclass(frozen=True, slots=True)
class SelectiveGameReportCatalog:
    """Replay-bound portable identities for a bounded set of Report v2 files."""

    workflow_request: SelectiveAnalysisMultiRunWorkflowRequest = field(
        repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._validated_parts()

    def _validated_parts(self) -> tuple[dict[str, object], str, bytes]:
        try:
            if type(self.workflow_request) is not SelectiveAnalysisMultiRunWorkflowRequest:
                raise SelectiveGameReportCatalogError(
                    "report catalog workflow request is not typed"
                )
            resolution = _resolve_selective_analysis_multi_run_workflow(
                self.workflow_request
            )
            content = _content_mapping_from_resolution(
                self.workflow_request, resolution
            )
            catalog_id, raw = _identified_canonical_json_bytes(
                SELECTIVE_GAME_REPORT_CATALOG_VERSION,
                "catalog_id",
                content,
            )
            if len(raw) > MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES:
                raise SelectiveGameReportCatalogError(
                    "report catalog exceeds its canonical byte bound"
                )
            return content, catalog_id, raw
        except SelectiveGameReportCatalogError:
            raise
        except SelectiveAnalysisBatchWorkflowError as exc:
            raise SelectiveGameReportCatalogError(
                "report catalog retained-source replay failed"
            ) from exc
        except (AttributeError, KeyError, TypeError, ValueError):
            raise SelectiveGameReportCatalogError(
                "report catalog object is structurally invalid"
            ) from None

    def _validated_content_mapping(self) -> dict[str, object]:
        return self._validated_parts()[0]

    @property
    def catalog_id(self) -> str:
        return self._validated_parts()[1]

    def to_mapping(self) -> dict[str, object]:
        content, catalog_id, _raw = self._validated_parts()
        return {"catalog_id": catalog_id, **content}


def _build_catalog_after_resolution(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    resolution: _SelectiveAnalysisBatchResolution,
) -> tuple[SelectiveGameReportCatalog, bytes]:
    catalog = object.__new__(SelectiveGameReportCatalog)
    object.__setattr__(catalog, "workflow_request", request)
    content = _content_mapping_from_resolution(request, resolution)
    _catalog_id, raw = _identified_canonical_json_bytes(
        SELECTIVE_GAME_REPORT_CATALOG_VERSION,
        "catalog_id",
        content,
    )
    if len(raw) > MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES:
        raise SelectiveGameReportCatalogError(
            "report catalog exceeds its canonical byte bound"
        )
    return catalog, raw


def _build_selective_game_report_catalog_and_bytes(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
) -> tuple[SelectiveGameReportCatalog, bytes]:
    if type(request) is not SelectiveAnalysisMultiRunWorkflowRequest:
        raise SelectiveGameReportCatalogError(
            "report catalog workflow request is not typed"
        )
    try:
        resolution = _resolve_selective_analysis_multi_run_workflow(request)
        return _build_catalog_after_resolution(request, resolution)
    except SelectiveGameReportCatalogError:
        raise
    except SelectiveAnalysisBatchWorkflowError as exc:
        raise SelectiveGameReportCatalogError(
            "report catalog retained-source replay failed"
        ) from exc


def build_selective_game_report_catalog(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
) -> SelectiveGameReportCatalog:
    """Build one catalog after complete retained-source multi-run replay."""

    return _build_selective_game_report_catalog_and_bytes(request)[0]


def render_selective_game_report_catalog_bytes(
    value: SelectiveGameReportCatalog,
) -> bytes:
    """Render exact canonical bytes after replaying every referenced report."""

    if type(value) is not SelectiveGameReportCatalog:
        raise SelectiveGameReportCatalogError(
            "report catalog must be SelectiveGameReportCatalog"
        )
    return value._validated_parts()[2]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, item in pairs:
        if key in output:
            raise ValueError("duplicate JSON key")
        output[key] = item
    return output


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON value: {value}")


def validate_selective_game_report_catalog_bytes(
    raw: bytes,
    *,
    workflow_request: SelectiveAnalysisMultiRunWorkflowRequest,
) -> SelectiveGameReportCatalog:
    """Require exact canonical catalog bytes from complete source replay."""

    if (
        type(raw) is not bytes
        or not raw
        or len(raw) > MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES
    ):
        raise SelectiveGameReportCatalogError(
            "report catalog bytes are empty or oversized"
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
        raise SelectiveGameReportCatalogError(
            "report catalog JSON is malformed"
        ) from None
    expected, canonical = _build_selective_game_report_catalog_and_bytes(
        workflow_request
    )
    if not isinstance(parsed, dict) or raw != canonical:
        raise SelectiveGameReportCatalogError(
            "report catalog bytes disagree with complete source replay"
        )
    return expected


__all__ = [
    "MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES",
    "SELECTIVE_GAME_REPORT_CATALOG_VERSION",
    "SELECTIVE_GAME_REPORT_SOURCE_REPLAY_VERSION",
    "SelectiveGameReportCatalog",
    "SelectiveGameReportCatalogError",
    "build_selective_game_report_catalog",
    "render_selective_game_report_catalog_bytes",
    "validate_selective_game_report_catalog_bytes",
]
