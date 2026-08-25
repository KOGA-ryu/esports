"""Strictly-prior BoardStructure descriptive history calculations.

This module turns the complete exact-rated 3+0 BoardStructure player-game
union into rolling, player-relative history rows.  It is deliberately a
calculation boundary rather than a publication boundary: rows are streamed,
the retained result is a compact coverage summary, and no row is labelled a
qualified model feature.

Two clocks are always kept separate.  Retrospective rows use the prior game's
end-derived availability, while operational rows use authenticated source
availability.  Both the prior event start and the selected availability must
be strictly earlier than the target start; equality is excluded.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk
from probability_lab import board_structure_player_statistics as player_statistics
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptiveMeasurementV1,
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
)
from probability_lab.canonical import canonical_json
from probability_lab.chronological_features import ROLLING_WINDOWS
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text


BOARD_STRUCTURE_PRIOR_HISTORY_DISPLAY_SCHEMA = (
    "chess-board-structure-prior-history-display-v1"
)
HISTORY_CLOCKS = ("retrospective", "operational")
HISTORY_SCOPES = (
    "exact_control_all_colors",
    "exact_control_same_color",
    "exact_control_same_opponent",
)
HISTORY_WINDOWS = ROLLING_WINDOWS
MAX_PLAYER_GAME_COUNT = 10_000
PPM = 1_000_000

_DEFINITIONS = DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
_METRIC_CODES = tuple(item.metric_code for item in _DEFINITIONS)


class BoardStructurePriorHistoryError(DomainValidationError):
    """The descriptive history population or calculation is inconsistent."""


def _round_ratio(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise BoardStructurePriorHistoryError("ratio denominator must be positive")
    magnitude = (abs(numerator) * PPM + denominator // 2) // denominator
    return -magnitude if numerator < 0 else magnitude


@dataclass(frozen=True, slots=True)
class BoardStructurePriorHistoryMember:
    source_game_id: str
    structural_player_game_id: str
    vector_id: str
    player_id: str
    opponent_id: str
    player_color: str
    normalized_control_id: str
    event_start_utc: datetime
    available_at_utc: datetime

    def to_mapping(self) -> dict[str, object]:
        return {
            "available_at_utc": utc_text(self.available_at_utc),
            "event_start_utc": utc_text(self.event_start_utc),
            "normalized_control_id": self.normalized_control_id,
            "opponent_id": self.opponent_id,
            "player_color": self.player_color,
            "player_id": self.player_id,
            "source_game_id": self.source_game_id,
            "structural_player_game_id": self.structural_player_game_id,
            "vector_id": self.vector_id,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePriorMetricAggregate:
    metric_code: str
    definition_id: str
    aggregate_status: str
    reason_code: str | None
    selected_history_vector_count: int
    observed_history_vector_count: int
    not_applicable_history_vector_count: int
    numerator_sum: int | None
    denominator_sum: int
    aggregate_value_ppm: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "aggregate_status": self.aggregate_status,
            "aggregate_value_ppm": self.aggregate_value_ppm,
            "definition_id": self.definition_id,
            "denominator_sum": self.denominator_sum,
            "metric_code": self.metric_code,
            "not_applicable_history_vector_count": (
                self.not_applicable_history_vector_count
            ),
            "numerator_sum": self.numerator_sum,
            "observed_history_vector_count": self.observed_history_vector_count,
            "reason_code": self.reason_code,
            "selected_history_vector_count": self.selected_history_vector_count,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePriorHistoryRow:
    target_structural_player_game_id: str
    target_source_game_id: str
    player_id: str
    opponent_id: str
    player_color: str
    normalized_control_id: str
    target_event_start_utc: datetime
    clock_policy: str
    history_scope: str
    window_size: int
    eligible_history_vector_count: int
    window_complete: bool
    history_members: tuple[BoardStructurePriorHistoryMember, ...]
    metric_aggregates: tuple[BoardStructurePriorMetricAggregate, ...]

    def metric(self, metric_code: str) -> BoardStructurePriorMetricAggregate:
        for item in self.metric_aggregates:
            if item.metric_code == metric_code:
                return item
        raise BoardStructurePriorHistoryError("unknown BoardStructure metric")

    def to_mapping(self) -> dict[str, object]:
        return {
            "clock_policy": self.clock_policy,
            "eligible_history_vector_count": self.eligible_history_vector_count,
            "history_members": [item.to_mapping() for item in self.history_members],
            "history_scope": self.history_scope,
            "metric_aggregates": [item.to_mapping() for item in self.metric_aggregates],
            "normalized_control_id": self.normalized_control_id,
            "opponent_id": self.opponent_id,
            "player_color": self.player_color,
            "player_id": self.player_id,
            "target_event_start_utc": utc_text(self.target_event_start_utc),
            "target_source_game_id": self.target_source_game_id,
            "target_structural_player_game_id": self.target_structural_player_game_id,
            "window_complete": self.window_complete,
            "window_size": self.window_size,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePriorMetricCoverage:
    metric_code: str
    observed_target_player_game_count: int
    not_applicable_target_player_game_count: int
    missing_history_target_player_game_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "metric_code": self.metric_code,
            "missing_history_target_player_game_count": (
                self.missing_history_target_player_game_count
            ),
            "not_applicable_target_player_game_count": (
                self.not_applicable_target_player_game_count
            ),
            "observed_target_player_game_count": self.observed_target_player_game_count,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePriorHistoryCoverage:
    clock_policy: str
    history_scope: str
    window_size: int
    target_player_game_count: int
    any_history_target_player_game_count: int
    complete_window_target_player_game_count: int
    all_metrics_observed_target_player_game_count: int
    selected_history_vector_occurrence_count: int
    maximum_eligible_history_vector_count: int
    observed_metric_cell_count: int
    not_applicable_metric_cell_count: int
    missing_history_metric_cell_count: int
    metric_coverage: tuple[BoardStructurePriorMetricCoverage, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "all_metrics_observed_target_player_game_count": (
                self.all_metrics_observed_target_player_game_count
            ),
            "any_history_target_player_game_count": (
                self.any_history_target_player_game_count
            ),
            "clock_policy": self.clock_policy,
            "complete_window_target_player_game_count": (
                self.complete_window_target_player_game_count
            ),
            "history_scope": self.history_scope,
            "maximum_eligible_history_vector_count": (
                self.maximum_eligible_history_vector_count
            ),
            "metric_coverage": [item.to_mapping() for item in self.metric_coverage],
            "missing_history_metric_cell_count": self.missing_history_metric_cell_count,
            "not_applicable_metric_cell_count": self.not_applicable_metric_cell_count,
            "observed_metric_cell_count": self.observed_metric_cell_count,
            "selected_history_vector_occurrence_count": (
                self.selected_history_vector_occurrence_count
            ),
            "target_player_game_count": self.target_player_game_count,
            "window_size": self.window_size,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePriorHistorySummary:
    source_plan_v2_id: str
    descriptive_metric_registry_id: str
    target_game_count: int
    target_player_game_count: int
    distinct_player_count: int
    chronology_start_utc: datetime
    chronology_end_utc: datetime
    history_row_count: int
    coverage: tuple[BoardStructurePriorHistoryCoverage, ...]
    blockers: tuple[str, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "chronology_end_utc": utc_text(self.chronology_end_utc),
            "chronology_start_utc": utc_text(self.chronology_start_utc),
            "claim_boundary": {
                "chunk_membership_defines_history": False,
                "complete_authenticated_source_union_claim": False,
                "effective_sample_size_claim": False,
                "mapping_authenticates_source_replay": False,
                "model_feature_qualified": False,
                "model_fit_probability_or_score": False,
                "operational_and_retrospective_clocks_separate": True,
                "outcome_used_by_history_calculation": False,
                "raw_game_count_is_effective_sample_size": False,
                "same_game_measurements_enter_own_history": False,
                "strictly_earlier_event_and_availability_required": True,
                "style_skill_quality_intent_or_causality": False,
                "supplied_reciprocal_population_consumed": True,
            },
            "coverage": [item.to_mapping() for item in self.coverage],
            "descriptive_metric_registry_id": self.descriptive_metric_registry_id,
            "display_schema": BOARD_STRUCTURE_PRIOR_HISTORY_DISPLAY_SCHEMA,
            "distinct_player_count": self.distinct_player_count,
            "history_clocks": list(HISTORY_CLOCKS),
            "history_row_count": self.history_row_count,
            "history_scopes": list(HISTORY_SCOPES),
            "history_windows": list(HISTORY_WINDOWS),
            "source_plan_v2_id": self.source_plan_v2_id,
            "target_game_count": self.target_game_count,
            "target_player_game_count": self.target_player_game_count,
        }


def _ordered_vectors(
    vectors: Iterable[BoardStructureDescriptivePlayerGameVectorV1],
) -> tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]:
    try:
        supplied = tuple(vectors)
    except TypeError as exc:
        raise BoardStructurePriorHistoryError("history vectors must be iterable") from exc
    if not 2 <= len(supplied) <= MAX_PLAYER_GAME_COUNT or len(supplied) % 2:
        raise BoardStructurePriorHistoryError("history vector population is out of bounds")
    if any(
        type(item) is not BoardStructureDescriptivePlayerGameVectorV1
        for item in supplied
    ):
        raise BoardStructurePriorHistoryError("history vector type is invalid")
    ordered = tuple(
        sorted(
            supplied,
            key=lambda item: (
                item.event_start_utc,
                item.source_game_id,
                item.player_color,
            ),
        )
    )
    by_game: dict[str, list[BoardStructureDescriptivePlayerGameVectorV1]] = defaultdict(list)
    seen_structural_ids: set[str] = set()
    try:
        for vector in ordered:
            vector.__post_init__()
            if vector.structural_player_game_id in seen_structural_ids:
                raise BoardStructurePriorHistoryError("history vectors contain duplicates")
            seen_structural_ids.add(vector.structural_player_game_id)
            by_game[vector.source_game_id].append(vector)
        for rows in by_game.values():
            pair = tuple(sorted(rows, key=lambda item: item.player_color))
            if len(pair) != 2 or tuple(item.player_color for item in pair) != (
                "black",
                "white",
            ):
                raise BoardStructurePriorHistoryError(
                    "each history game requires exact reciprocal color rows"
                )
            black, white = pair
            if (
                black.player_id != white.opponent_id
                or black.opponent_id != white.player_id
                or black.unordered_pair_id != white.unordered_pair_id
                or black.event_start_utc != white.event_start_utc
                or black.utc_day != white.utc_day
                or black.normalized_control_id != white.normalized_control_id
                or black.retrospective_available_after_utc
                != white.retrospective_available_after_utc
                or black.source_available_at_utc != white.source_available_at_utc
            ):
                raise BoardStructurePriorHistoryError(
                    "reciprocal history rows disagree on neutral facts"
                )
    except BoardStructurePriorHistoryError:
        raise
    except (AttributeError, DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructurePriorHistoryError("history vector validation failed") from exc
    return ordered


def _scope_rows(
    rows: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    target: BoardStructureDescriptivePlayerGameVectorV1,
    scope: str,
) -> tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]:
    if scope == "exact_control_all_colors":
        return tuple(
            item for item in rows if item.normalized_control_id == target.normalized_control_id
        )
    if scope == "exact_control_same_color":
        return tuple(
            item
            for item in rows
            if item.normalized_control_id == target.normalized_control_id
            and item.player_color == target.player_color
        )
    if scope == "exact_control_same_opponent":
        return tuple(
            item
            for item in rows
            if item.normalized_control_id == target.normalized_control_id
            and item.opponent_id == target.opponent_id
        )
    raise BoardStructurePriorHistoryError("unsupported history scope")


def _history_member(
    vector: BoardStructureDescriptivePlayerGameVectorV1,
    clock: str,
    vector_id: str,
) -> BoardStructurePriorHistoryMember:
    available = (
        vector.retrospective_available_after_utc
        if clock == "retrospective"
        else vector.source_available_at_utc
    )
    return BoardStructurePriorHistoryMember(
        source_game_id=vector.source_game_id,
        structural_player_game_id=vector.structural_player_game_id,
        vector_id=vector_id,
        player_id=vector.player_id,
        opponent_id=vector.opponent_id,
        player_color=vector.player_color,
        normalized_control_id=vector.normalized_control_id,
        event_start_utc=vector.event_start_utc,
        available_at_utc=available,
    )


def _metric_aggregates(
    selected: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
) -> tuple[BoardStructurePriorMetricAggregate, ...]:
    selected_count = len(selected)
    observed = [0] * len(_METRIC_CODES)
    not_applicable = [0] * len(_METRIC_CODES)
    numerators = [0] * len(_METRIC_CODES)
    denominators = [0] * len(_METRIC_CODES)
    for vector in selected:
        for index, measurement in enumerate(vector.measurements):
            if measurement.status == "observed":
                if type(measurement.numerator) is not int:
                    raise BoardStructurePriorHistoryError(
                        "observed history measurement lacks a numerator"
                    )
                observed[index] += 1
                numerators[index] += measurement.numerator
                denominators[index] += measurement.denominator
            elif measurement.status == "not_applicable":
                not_applicable[index] += 1
            else:
                raise BoardStructurePriorHistoryError(
                    "history measurement status is unsupported"
                )
    output: list[BoardStructurePriorMetricAggregate] = []
    for index, definition in enumerate(_DEFINITIONS):
        if not selected_count:
            status = "missing_history"
            reason = "no_strictly_prior_history_in_scope"
            numerator: int | None = None
            value: int | None = None
        elif not observed[index]:
            status = "not_applicable"
            reason = "strictly_prior_history_has_no_metric_opportunity"
            numerator = None
            value = None
        else:
            status = "observed"
            reason = None
            numerator = numerators[index]
            value = _round_ratio(numerator, denominators[index])
        output.append(
            BoardStructurePriorMetricAggregate(
                metric_code=definition.metric_code,
                definition_id=definition.definition_id,
                aggregate_status=status,
                reason_code=reason,
                selected_history_vector_count=selected_count,
                observed_history_vector_count=observed[index],
                not_applicable_history_vector_count=not_applicable[index],
                numerator_sum=numerator,
                denominator_sum=denominators[index],
                aggregate_value_ppm=value,
            )
        )
    return tuple(output)


def _iter_ordered_prior_history_rows(
    ordered: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...],
) -> Iterator[BoardStructurePriorHistoryRow]:
    vector_ids = {
        item.structural_player_game_id: item.vector_id for item in ordered
    }
    player_lists: dict[
        str, list[BoardStructureDescriptivePlayerGameVectorV1]
    ] = defaultdict(list)
    for item in ordered:
        player_lists[item.player_id].append(item)
    by_player = {
        player_id: tuple(items)
        for player_id, items in player_lists.items()
    }

    for target in ordered:
        player_rows = by_player[target.player_id]
        for clock in HISTORY_CLOCKS:
            eligible = tuple(
                item
                for item in player_rows
                if item.source_game_id != target.source_game_id
                and item.event_start_utc < target.event_start_utc
                and (
                    item.retrospective_available_after_utc
                    if clock == "retrospective"
                    else item.source_available_at_utc
                )
                < target.event_start_utc
            )
            per_target_aggregate_cache: dict[
                tuple[str, ...], tuple[BoardStructurePriorMetricAggregate, ...]
            ] = {}
            for scope in HISTORY_SCOPES:
                scoped = _scope_rows(eligible, target, scope)
                for window in HISTORY_WINDOWS:
                    selected = scoped[-window:]
                    cache_key = tuple(
                        item.structural_player_game_id for item in selected
                    )
                    aggregates = per_target_aggregate_cache.get(cache_key)
                    if aggregates is None:
                        aggregates = _metric_aggregates(selected)
                        per_target_aggregate_cache[cache_key] = aggregates
                    yield BoardStructurePriorHistoryRow(
                        target_structural_player_game_id=(
                            target.structural_player_game_id
                        ),
                        target_source_game_id=target.source_game_id,
                        player_id=target.player_id,
                        opponent_id=target.opponent_id,
                        player_color=target.player_color,
                        normalized_control_id=target.normalized_control_id,
                        target_event_start_utc=target.event_start_utc,
                        clock_policy=clock,
                        history_scope=scope,
                        window_size=window,
                        eligible_history_vector_count=len(scoped),
                        window_complete=len(scoped) >= window,
                        history_members=tuple(
                            _history_member(
                                item,
                                clock,
                                vector_ids[item.structural_player_game_id],
                            )
                            for item in selected
                        ),
                        metric_aggregates=aggregates,
                    )


def iter_board_structure_prior_history_rows(
    vectors: Iterable[BoardStructureDescriptivePlayerGameVectorV1],
) -> Iterator[BoardStructurePriorHistoryRow]:
    """Yield deterministic rolling histories without retaining the full matrix."""

    yield from _iter_ordered_prior_history_rows(_ordered_vectors(vectors))


def summarize_board_structure_prior_history(
    vectors: Iterable[BoardStructureDescriptivePlayerGameVectorV1],
    *,
    source_plan_v2_id: str,
) -> BoardStructurePriorHistorySummary:
    """Consume the complete history stream into compact readiness coverage."""

    if type(source_plan_v2_id) is not str or not source_plan_v2_id:
        raise BoardStructurePriorHistoryError("source plan V2 ID is required")
    ordered = _ordered_vectors(vectors)
    keys = tuple(
        (clock, scope, window)
        for clock in HISTORY_CLOCKS
        for scope in HISTORY_SCOPES
        for window in HISTORY_WINDOWS
    )
    accumulator: dict[tuple[str, str, int], dict[str, object]] = {
        key: {
            "all_observed": 0,
            "any_history": 0,
            "complete": 0,
            "maximum_eligible": 0,
            "metric": {code: defaultdict(int) for code in _METRIC_CODES},
            "selected_occurrences": 0,
            "status": defaultdict(int),
            "targets": 0,
        }
        for key in keys
    }
    history_row_count = 0
    for row in _iter_ordered_prior_history_rows(ordered):
        history_row_count += 1
        state = accumulator[(row.clock_policy, row.history_scope, row.window_size)]
        state["targets"] += 1  # type: ignore[operator]
        if row.history_members:
            state["any_history"] += 1  # type: ignore[operator]
        if row.window_complete:
            state["complete"] += 1  # type: ignore[operator]
        state["selected_occurrences"] += len(row.history_members)  # type: ignore[operator]
        state["maximum_eligible"] = max(  # type: ignore[assignment]
            state["maximum_eligible"], row.eligible_history_vector_count
        )
        statuses = tuple(item.aggregate_status for item in row.metric_aggregates)
        if statuses and all(status == "observed" for status in statuses):
            state["all_observed"] += 1  # type: ignore[operator]
        for metric in row.metric_aggregates:
            state["status"][metric.aggregate_status] += 1  # type: ignore[index]
            state["metric"][metric.metric_code][metric.aggregate_status] += 1  # type: ignore[index]

    coverage: list[BoardStructurePriorHistoryCoverage] = []
    for key in keys:
        state = accumulator[key]
        metric_coverage = tuple(
            BoardStructurePriorMetricCoverage(
                metric_code=code,
                observed_target_player_game_count=state["metric"][code]["observed"],  # type: ignore[index]
                not_applicable_target_player_game_count=state["metric"][code][  # type: ignore[index]
                    "not_applicable"
                ],
                missing_history_target_player_game_count=state["metric"][code][  # type: ignore[index]
                    "missing_history"
                ],
            )
            for code in _METRIC_CODES
        )
        coverage.append(
            BoardStructurePriorHistoryCoverage(
                clock_policy=key[0],
                history_scope=key[1],
                window_size=key[2],
                target_player_game_count=state["targets"],  # type: ignore[arg-type]
                any_history_target_player_game_count=state["any_history"],  # type: ignore[arg-type]
                complete_window_target_player_game_count=state["complete"],  # type: ignore[arg-type]
                all_metrics_observed_target_player_game_count=state["all_observed"],  # type: ignore[arg-type]
                selected_history_vector_occurrence_count=state["selected_occurrences"],  # type: ignore[arg-type]
                maximum_eligible_history_vector_count=state["maximum_eligible"],  # type: ignore[arg-type]
                observed_metric_cell_count=state["status"]["observed"],  # type: ignore[index]
                not_applicable_metric_cell_count=state["status"]["not_applicable"],  # type: ignore[index]
                missing_history_metric_cell_count=state["status"]["missing_history"],  # type: ignore[index]
                metric_coverage=metric_coverage,
            )
        )
    expected_target_count = len(ordered)
    expected_cell_count = expected_target_count * len(_METRIC_CODES)
    if history_row_count != expected_target_count * len(keys) or any(
        item.target_player_game_count != expected_target_count
        or item.observed_metric_cell_count
        + item.not_applicable_metric_cell_count
        + item.missing_history_metric_cell_count
        != expected_cell_count
        or len(item.metric_coverage) != len(_METRIC_CODES)
        or any(
            metric.observed_target_player_game_count
            + metric.not_applicable_target_player_game_count
            + metric.missing_history_target_player_game_count
            != expected_target_count
            for metric in item.metric_coverage
        )
        for item in coverage
    ):
        raise BoardStructurePriorHistoryError("history coverage does not conserve")
    operational_available = any(
        item.clock_policy == "operational"
        and item.any_history_target_player_game_count > 0
        for item in coverage
    )
    blockers = {
        "dependence_policy_not_frozen",
        "effective_sample_size_not_estimated",
        "feature_transformations_not_frozen",
        "model_not_fitted",
        "sealed_holdout_partition_not_bound",
        "training_rows_not_constructed",
    }
    if not operational_available:
        blockers.add("operational_evidence_unavailable")
    return BoardStructurePriorHistorySummary(
        source_plan_v2_id=source_plan_v2_id,
        descriptive_metric_registry_id=(
            DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ),
        target_game_count=len(ordered) // 2,
        target_player_game_count=len(ordered),
        distinct_player_count=len({item.player_id for item in ordered}),
        chronology_start_utc=ordered[0].event_start_utc,
        chronology_end_utc=ordered[-1].event_start_utc,
        history_row_count=history_row_count,
        coverage=tuple(coverage),
        blockers=tuple(sorted(blockers)),
    )


def build_board_structure_prior_history_summary_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
) -> BoardStructurePriorHistorySummary:
    """Build one complete summary through a single BoardStructure replay carrier."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructurePriorHistoryError("source_plan must be an exact V2 plan")
    try:
        prepared = board_chunk._prepare_board_structure_chunk_replay_v2_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=board_chunk.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
        descriptive_summary, vectors = (
            player_statistics._build_board_structure_player_statistics_from_prepared(
                prepared
            )
        )
        return summarize_board_structure_prior_history(
            vectors,
            source_plan_v2_id=descriptive_summary.source_plan_v2_id,
        )
    except BoardStructurePriorHistoryError:
        raise
    except (
        AttributeError,
        DomainValidationError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructurePriorHistoryError(
            "BoardStructure prior-history build failed"
        ) from exc


def render_board_structure_prior_history_summary_for_display(
    value: BoardStructurePriorHistorySummary,
) -> str:
    """Render deterministic display JSON without a publication or replay claim."""

    if type(value) is not BoardStructurePriorHistorySummary:
        raise BoardStructurePriorHistoryError("history summary type is invalid")
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BOARD_STRUCTURE_PRIOR_HISTORY_DISPLAY_SCHEMA",
    "BoardStructurePriorHistoryCoverage",
    "BoardStructurePriorHistoryError",
    "BoardStructurePriorHistoryMember",
    "BoardStructurePriorHistoryRow",
    "BoardStructurePriorHistorySummary",
    "BoardStructurePriorMetricAggregate",
    "BoardStructurePriorMetricCoverage",
    "HISTORY_CLOCKS",
    "HISTORY_SCOPES",
    "HISTORY_WINDOWS",
    "build_board_structure_prior_history_summary_from_file",
    "iter_board_structure_prior_history_rows",
    "render_board_structure_prior_history_summary_for_display",
    "summarize_board_structure_prior_history",
]
