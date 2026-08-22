"""Selective Game Analysis Report v2 over replayed presentation context.

The report performs no event discovery, ranking, engine work, or source access.
It presents the exact occurrences already selected by an outcome-blind deep
interpretation and labels every other mainline move as not selected for deep
assessment.  Result, opening, and timing facts remain post-selection audit
context rather than evidence for priority or stopping.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.engine_deep_interpretation import EngineDeepInterpretationError
from probability_lab.selective_game_presentation import (
    SelectiveGamePresentationContext,
    SelectiveGamePresentationError,
    _SelectivePresentationSharedReplay,
    _build_selective_game_presentation_mapping_after_shared_replay,
)


SELECTIVE_GAME_ANALYSIS_REPORT_VERSION = "chess-selective-game-analysis-report-v2"
MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES = 16 * 1024 * 1024


class SelectiveGameAnalysisReportError(DomainValidationError):
    """A selective report or its retained presentation replay is invalid."""


def _line_mapping(line: object, *, role: str, played_move_uci: str) -> dict[str, object]:
    mapping = line._mapping()
    if role == "played_move_constrained":
        presentation_label = "played_move_constrained_engine_line"
    elif line.root_move_uci == played_move_uci:
        presentation_label = "multipv_duplicate_of_played_move_engine_line"
    else:
        presentation_label = "engine_alternative_line_not_played"
    return {
        "engine_observation": mapping,
        "presentation_label": presentation_label,
        "role": role,
    }


def _content_mapping(
    value: "SelectiveGameAnalysisReport",
    *,
    context_mapping: dict[str, object] | None = None,
) -> dict[str, object]:
    if type(value.presentation_context) is not SelectiveGamePresentationContext:
        raise SelectiveGameAnalysisReportError(
            "report context is not SelectiveGamePresentationContext"
        )
    if context_mapping is None:
        context_mapping = value.presentation_context.to_mapping()
    elif (
        type(context_mapping) is not dict
        or not isinstance(context_mapping.get("context_id"), str)
        or not isinstance(context_mapping.get("game"), dict)
        or context_mapping["game"].get("source_game_id")
        != value.presentation_context.source_game.source_game_id
    ):
        raise SelectiveGameAnalysisReportError(
            "same-call presentation mapping differs from the retained context"
        )
    interpretation = value.presentation_context.interpretation
    assessment_by_id = {
        item.assessment_id: item for item in interpretation.assessments
    }
    occurrence_by_id = {
        item.occurrence_id: item for item in interpretation.occurrences
    }
    line_by_id = {
        item.observation_id: item
        for item in interpretation._evidence_set.observations
    }
    move_by_ply = {int(item["ply"]): item for item in context_mapping["moves"]}

    selected_receipt = context_mapping["selection"]
    moments: list[dict[str, object]] = []
    for presentation_order, retained in enumerate(
        selected_receipt["selected_occurrences"], start=1
    ):
        occurrence_id = str(retained["occurrence_id"])
        assessment_id = str(retained["assessment_id"])
        occurrence = occurrence_by_id.get(occurrence_id)
        assessment = assessment_by_id.get(assessment_id)
        if occurrence is None or assessment is None:
            raise SelectiveGameAnalysisReportError(
                "presentation selection references absent interpretation evidence"
            )
        try:
            source_move = move_by_ply[occurrence.ply]
            alternative_lines = [
                _line_mapping(
                    line_by_id[observation_id],
                    role="root_multipv_alternative",
                    played_move_uci=assessment.played_move_uci,
                )
                for observation_id in assessment.alternative_observation_ids
            ]
            played_line = (
                _line_mapping(
                    line_by_id[assessment.played_observation_id],
                    role="played_move_constrained",
                    played_move_uci=assessment.played_move_uci,
                )
                if assessment.played_observation_id is not None
                else None
            )
        except KeyError:
            raise SelectiveGameAnalysisReportError(
                "report cannot resolve an exact retained source move or engine line"
            ) from None
        if not (
            source_move["uci"] == assessment.played_move_uci
            and source_move["mover"] == assessment.mover
            and source_move["phase"] == assessment.phase
            and source_move["before_fen"] == assessment.root_fen
            and occurrence.assessment_id == assessment.assessment_id
        ):
            raise SelectiveGameAnalysisReportError(
                "report moment differs from presentation/source replay"
            )
        moments.append(
            {
                "assessment": assessment._mapping(),
                "engine_lines": {
                    "alternatives": alternative_lines,
                    "played_move": played_line,
                },
                "occurrence": occurrence._mapping(),
                "presentation_order": presentation_order,
                "source_move": source_move,
            }
        )

    if not moments:
        raise SelectiveGameAnalysisReportError(
            "selective report requires at least one selected moment"
        )
    assessment_ids = tuple(
        str(item["assessment"]["assessment_id"]) for item in moments
    )
    unique_assessments = {
        assessment_id: assessment_by_id[assessment_id]
        for assessment_id in assessment_ids
    }
    occurrence_status_counts = Counter(
        str(item["assessment"]["status"]) for item in moments
    )
    unique_status_counts = Counter(
        item.status.value for item in unique_assessments.values()
    )
    severity_counts = Counter(
        (
            "unassigned"
            if item["assessment"]["severity"] is None
            else str(item["assessment"]["severity"])
        )
        for item in moments
    )
    phase_counts = Counter(str(item["source_move"]["phase"]) for item in moments)
    player_counts = Counter(
        str(item["source_move"]["player_username"]) for item in moments
    )
    elapsed_observed = sum(
        item["source_move"]["clock"]["elapsed_move_ms"] is not None
        for item in moments
    )
    unselected_moves = sum(
        item["deep_selection_status"] == "not_selected_for_deep_assessment"
        for item in context_mapping["moves"]
    )

    return {
        "audit": {
            "clock_elapsed_observed_selected_count": elapsed_observed,
            "effective_sample_size_estimated": False,
            "occurrence_status_counts": dict(sorted(occurrence_status_counts.items())),
            "phase_counts": dict(sorted(phase_counts.items())),
            "player_counts": dict(sorted(player_counts.items())),
            "selected_occurrence_count": len(moments),
            "severity_counts": dict(sorted(severity_counts.items())),
            "unselected_mainline_move_count": unselected_moves,
            "unique_assessment_count": len(unique_assessments),
            "unique_assessment_status_counts": dict(
                sorted(unique_status_counts.items())
            ),
        },
        "claim_boundary": {
            "causal_explanation_available": False,
            "complete_game_error_coverage_claimed": False,
            "effective_sample_size_estimated": False,
            "engine_processes_started": 0,
            "engine_values_are_contract_bounded_observations": True,
            "network_requests": 0,
            "objective_chess_truth_claimed": False,
            "outcomes_used_for_selection_or_order": False,
            "player_intent_inferred": False,
            "puzzle_ready_claimed": False,
            "selected_candidate_coverage_only": True,
            "source_and_interpretation_replayed": True,
            "unselected_moves_claimed_safe": False,
            "writes_performed": 0,
        },
        "contract_version": SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
        "engine_interpretation": {
            "coverage": interpretation.coverage._mapping(),
            "engine_contract": (
                interpretation._evidence_set.engine_contract.to_mapping()
            ),
            "interpretation_id": context_mapping["sources"][
                "engine_interpretation_id"
            ],
            "policy": interpretation.policy.to_mapping(),
        },
        "presentation_context": context_mapping,
        "selected_moments": moments,
        "selection_receipt_id": selected_receipt["selection_receipt_id"],
    }


@dataclass(frozen=True, slots=True)
class SelectiveGameAnalysisReport:
    """A replayed human-facing view of one game's selected deep occurrences."""

    presentation_context: SelectiveGamePresentationContext = field(
        repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._validated_content_mapping()

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            content = _content_mapping(self)
            raw = (canonical_json(content) + "\n").encode("utf-8")
            if len(raw) > MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES:
                raise SelectiveGameAnalysisReportError(
                    "selective report exceeds its canonical byte bound"
                )
            return content
        except SelectiveGameAnalysisReportError:
            raise
        except (
            EngineDeepInterpretationError,
            SelectiveGamePresentationError,
        ) as exc:
            raise SelectiveGameAnalysisReportError(
                f"selective report source replay failed: {exc}"
            ) from exc
        except (AttributeError, KeyError, StopIteration, TypeError, ValueError):
            raise SelectiveGameAnalysisReportError(
                "selective report object is structurally invalid"
            ) from None

    @property
    def report_id(self) -> str:
        return semantic_id(
            SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "report_id": semantic_id(
                SELECTIVE_GAME_ANALYSIS_REPORT_VERSION, content
            ),
            **content,
        }


def build_selective_game_analysis_report(
    presentation_context: SelectiveGamePresentationContext,
) -> SelectiveGameAnalysisReport:
    """Build Report v2 without changing upstream selection or running an engine."""

    return SelectiveGameAnalysisReport(presentation_context=presentation_context)


def _build_selective_game_analysis_report_with_bytes(
    presentation_context: SelectiveGamePresentationContext,
) -> tuple[SelectiveGameAnalysisReport, bytes]:
    """Construct and render once after complete same-call context replay.

    The returned report has passed the same content validation as the ordinary
    constructor. Its public IDs, mappings, and renderer do not trust these bytes
    and still repeat complete retained-source replay.
    """

    report = object.__new__(SelectiveGameAnalysisReport)
    object.__setattr__(report, "presentation_context", presentation_context)
    content = report._validated_content_mapping()
    mapping = {
        "report_id": semantic_id(
            SELECTIVE_GAME_ANALYSIS_REPORT_VERSION, content
        ),
        **content,
    }
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES:
        raise SelectiveGameAnalysisReportError(
            "selective report exceeds its canonical byte bound"
        )
    return report, raw


def _build_selective_game_analysis_report_with_shared_replay_bytes(
    presentation_context: SelectiveGamePresentationContext,
    shared_replay: _SelectivePresentationSharedReplay,
) -> tuple[SelectiveGameAnalysisReport, bytes]:
    """Render once after one private batch-wide and one per-game replay.

    The returned report does not retain or trust the shared receipt. Every
    public ID, mapping, renderer, validator, and writer repeats complete source
    validation through the ordinary presentation context.
    """

    report = object.__new__(SelectiveGameAnalysisReport)
    object.__setattr__(report, "presentation_context", presentation_context)
    context_mapping = _build_selective_game_presentation_mapping_after_shared_replay(
        presentation_context,
        shared_replay,
    )
    content = _content_mapping(report, context_mapping=context_mapping)
    mapping = {
        "report_id": semantic_id(
            SELECTIVE_GAME_ANALYSIS_REPORT_VERSION, content
        ),
        **content,
    }
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES:
        raise SelectiveGameAnalysisReportError(
            "selective report exceeds its canonical byte bound"
        )
    return report, raw


def render_selective_game_analysis_report_bytes(
    value: SelectiveGameAnalysisReport,
) -> bytes:
    if type(value) is not SelectiveGameAnalysisReport:
        raise SelectiveGameAnalysisReportError(
            "report must be SelectiveGameAnalysisReport"
        )
    raw = (canonical_json(value.to_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES:
        raise SelectiveGameAnalysisReportError(
            "selective report exceeds its canonical byte bound"
        )
    return raw


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, item in pairs:
        if key in output:
            raise ValueError("duplicate JSON key")
        output[key] = item
    return output


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON value: {value}")


def validate_selective_game_analysis_report_bytes(
    raw: bytes,
    *,
    presentation_context: SelectiveGamePresentationContext,
) -> SelectiveGameAnalysisReport:
    """Require exact canonical Report v2 bytes from complete context replay."""

    if (
        type(raw) is not bytes
        or not raw
        or len(raw) > MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES
    ):
        raise SelectiveGameAnalysisReportError(
            "selective report bytes are empty or oversized"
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
        raise SelectiveGameAnalysisReportError(
            "selective report JSON is malformed"
        ) from None
    expected = build_selective_game_analysis_report(presentation_context)
    canonical = render_selective_game_analysis_report_bytes(expected)
    if not isinstance(parsed, dict) or raw != canonical:
        raise SelectiveGameAnalysisReportError(
            "selective report bytes disagree with complete source replay"
        )
    return expected


__all__ = [
    "MAX_SELECTIVE_GAME_ANALYSIS_REPORT_BYTES",
    "SELECTIVE_GAME_ANALYSIS_REPORT_VERSION",
    "SelectiveGameAnalysisReport",
    "SelectiveGameAnalysisReportError",
    "build_selective_game_analysis_report",
    "render_selective_game_analysis_report_bytes",
    "validate_selective_game_analysis_report_bytes",
]
