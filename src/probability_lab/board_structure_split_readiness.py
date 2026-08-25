"""Outcome-blind dependence and chronological split diagnostics.

This module audits one explicit development/embargo/evaluation proposal over
the complete BoardStructure target union.  It reports concentration, overlap,
strictly-prior history coverage, and raw metric variation.  It does not seal a
holdout, estimate effective sample size, qualify features, fit, or score.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk
from probability_lab import board_structure_descriptive_chunk as descriptive_chunk
from probability_lab import board_structure_prior_history as prior_history
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text


BOARD_STRUCTURE_SPLIT_READINESS_DISPLAY_SCHEMA = (
    "chess-board-structure-split-readiness-display-v1"
)
PPM = 1_000_000
MILLI = 1_000
_METRIC_CODES = tuple(
    item.metric_code
    for item in DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
)


class BoardStructureSplitReadinessError(DomainValidationError):
    """The dependence population or diagnostic split is inconsistent."""


def _ratio(numerator: int, denominator: int, scale: int = PPM) -> int | None:
    if denominator == 0:
        return None
    return (numerator * scale + denominator // 2) // denominator


@dataclass(frozen=True, slots=True)
class BoardStructureSplitDiagnosticPolicy:
    evaluation_utc_day_count: int = 4
    embargo_utc_day_count: int = 1
    history_window_size: int = 10
    history_scope: str = "exact_control_all_colors"

    def __post_init__(self) -> None:
        if (
            type(self.evaluation_utc_day_count) is not int
            or self.evaluation_utc_day_count < 1
            or type(self.embargo_utc_day_count) is not int
            or self.embargo_utc_day_count < 0
            or type(self.history_window_size) is not int
            or self.history_window_size not in prior_history.HISTORY_WINDOWS
            or type(self.history_scope) is not str
            or self.history_scope != "exact_control_all_colors"
        ):
            raise BoardStructureSplitReadinessError("split diagnostic policy is invalid")

    def to_mapping(self) -> dict[str, object]:
        return {
            "embargo_utc_day_count": self.embargo_utc_day_count,
            "evaluation_utc_day_count": self.evaluation_utc_day_count,
            "history_scope": self.history_scope,
            "history_window_size": self.history_window_size,
            "membership_clock": "event_start_utc_day",
            "split_selection": "last-n-observed-utc-days-with-immediate-embargo-v1",
        }


DEFAULT_BOARD_STRUCTURE_SPLIT_DIAGNOSTIC_POLICY = (
    BoardStructureSplitDiagnosticPolicy()
)


@dataclass(frozen=True, slots=True)
class ClusterConcentration:
    cluster_kind: str
    distinct_cluster_count: int
    total_occurrence_count: int
    singleton_cluster_count: int
    repeated_cluster_count: int
    largest_cluster_key: str | None
    largest_cluster_count: int
    largest_cluster_share_ppm: int | None
    hhi_ppm: int | None
    concentration_equivalent_cluster_count_milli: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "cluster_kind": self.cluster_kind,
            "concentration_equivalent_cluster_count_milli": (
                self.concentration_equivalent_cluster_count_milli
            ),
            "distinct_cluster_count": self.distinct_cluster_count,
            "hhi_ppm": self.hhi_ppm,
            "largest_cluster_count": self.largest_cluster_count,
            "largest_cluster_key": self.largest_cluster_key,
            "largest_cluster_share_ppm": self.largest_cluster_share_ppm,
            "repeated_cluster_count": self.repeated_cluster_count,
            "singleton_cluster_count": self.singleton_cluster_count,
            "total_occurrence_count": self.total_occurrence_count,
        }


@dataclass(frozen=True, slots=True)
class DependencePopulation:
    population_name: str
    game_count: int
    player_game_count: int
    chronology_start_utc: datetime | None
    chronology_end_utc: datetime | None
    player_concentration: ClusterConcentration
    pair_concentration: ClusterConcentration
    utc_day_concentration: ClusterConcentration
    largest_player_game_share_ppm: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "chronology_end_utc": (
                utc_text(self.chronology_end_utc)
                if self.chronology_end_utc is not None
                else None
            ),
            "chronology_start_utc": (
                utc_text(self.chronology_start_utc)
                if self.chronology_start_utc is not None
                else None
            ),
            "game_count": self.game_count,
            "largest_player_game_share_ppm": self.largest_player_game_share_ppm,
            "pair_concentration": self.pair_concentration.to_mapping(),
            "player_concentration": self.player_concentration.to_mapping(),
            "player_game_count": self.player_game_count,
            "population_name": self.population_name,
            "utc_day_concentration": self.utc_day_concentration.to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class HistoryReadiness:
    clock_policy: str
    target_player_game_count: int
    any_history_target_player_game_count: int
    complete_window_target_player_game_count: int
    all_metrics_observed_target_player_game_count: int
    selected_history_vector_occurrence_count: int
    maximum_eligible_history_vector_count: int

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
            "maximum_eligible_history_vector_count": (
                self.maximum_eligible_history_vector_count
            ),
            "selected_history_vector_occurrence_count": (
                self.selected_history_vector_occurrence_count
            ),
            "target_player_game_count": self.target_player_game_count,
        }


@dataclass(frozen=True, slots=True)
class MetricValueCoverage:
    target_player_game_count: int
    observed_target_player_game_count: int
    not_applicable_target_player_game_count: int
    missing_history_target_player_game_count: int
    distinct_observed_value_count: int
    minimum_observed_value_ppm: int | None
    maximum_observed_value_ppm: int | None
    zero_observed_value_count: int
    nonzero_observed_value_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "distinct_observed_value_count": self.distinct_observed_value_count,
            "maximum_observed_value_ppm": self.maximum_observed_value_ppm,
            "minimum_observed_value_ppm": self.minimum_observed_value_ppm,
            "missing_history_target_player_game_count": (
                self.missing_history_target_player_game_count
            ),
            "nonzero_observed_value_count": self.nonzero_observed_value_count,
            "not_applicable_target_player_game_count": (
                self.not_applicable_target_player_game_count
            ),
            "observed_target_player_game_count": self.observed_target_player_game_count,
            "target_player_game_count": self.target_player_game_count,
            "zero_observed_value_count": self.zero_observed_value_count,
        }


@dataclass(frozen=True, slots=True)
class MetricSplitReadiness:
    metric_code: str
    development: MetricValueCoverage
    evaluation: MetricValueCoverage

    def to_mapping(self) -> dict[str, object]:
        return {
            "development": self.development.to_mapping(),
            "evaluation": self.evaluation.to_mapping(),
            "metric_code": self.metric_code,
        }


@dataclass(frozen=True, slots=True)
class SplitOverlap:
    development_evaluation_shared_player_count: int
    development_evaluation_shared_pair_count: int
    evaluation_player_game_seen_in_development_count: int
    evaluation_player_game_seen_in_development_share_ppm: int | None
    evaluation_game_both_players_seen_in_development_count: int
    evaluation_game_both_players_seen_in_development_share_ppm: int | None
    evaluation_game_pair_seen_in_development_count: int
    evaluation_game_pair_seen_in_development_share_ppm: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "development_evaluation_shared_pair_count": (
                self.development_evaluation_shared_pair_count
            ),
            "development_evaluation_shared_player_count": (
                self.development_evaluation_shared_player_count
            ),
            "evaluation_game_both_players_seen_in_development_count": (
                self.evaluation_game_both_players_seen_in_development_count
            ),
            "evaluation_game_both_players_seen_in_development_share_ppm": (
                self.evaluation_game_both_players_seen_in_development_share_ppm
            ),
            "evaluation_game_pair_seen_in_development_count": (
                self.evaluation_game_pair_seen_in_development_count
            ),
            "evaluation_game_pair_seen_in_development_share_ppm": (
                self.evaluation_game_pair_seen_in_development_share_ppm
            ),
            "evaluation_player_game_seen_in_development_count": (
                self.evaluation_player_game_seen_in_development_count
            ),
            "evaluation_player_game_seen_in_development_share_ppm": (
                self.evaluation_player_game_seen_in_development_share_ppm
            ),
        }


@dataclass(frozen=True, slots=True)
class ChronologicalSplitDiagnostic:
    policy: BoardStructureSplitDiagnosticPolicy
    development_utc_days: tuple[str, ...]
    embargo_utc_days: tuple[str, ...]
    evaluation_utc_days: tuple[str, ...]
    development_population: DependencePopulation
    embargo_population: DependencePopulation
    evaluation_population: DependencePopulation
    overlap: SplitOverlap
    development_retrospective_history: HistoryReadiness
    evaluation_retrospective_history: HistoryReadiness
    development_operational_history: HistoryReadiness
    evaluation_operational_history: HistoryReadiness
    metric_readiness: tuple[MetricSplitReadiness, ...]
    diagnostic_status: str = "structural-diagnostic-only-not-fit-authorized"

    def to_mapping(self) -> dict[str, object]:
        return {
            "development_operational_history": (
                self.development_operational_history.to_mapping()
            ),
            "development_population": self.development_population.to_mapping(),
            "development_retrospective_history": (
                self.development_retrospective_history.to_mapping()
            ),
            "development_utc_days": list(self.development_utc_days),
            "diagnostic_status": self.diagnostic_status,
            "embargo_population": self.embargo_population.to_mapping(),
            "embargo_utc_days": list(self.embargo_utc_days),
            "evaluation_operational_history": (
                self.evaluation_operational_history.to_mapping()
            ),
            "evaluation_population": self.evaluation_population.to_mapping(),
            "evaluation_retrospective_history": (
                self.evaluation_retrospective_history.to_mapping()
            ),
            "evaluation_utc_days": list(self.evaluation_utc_days),
            "metric_readiness": [item.to_mapping() for item in self.metric_readiness],
            "overlap": self.overlap.to_mapping(),
            "policy": self.policy.to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class BoardStructureSplitReadinessSummary:
    source_plan_v2_id: str
    descriptive_metric_registry_id: str
    complete_population: DependencePopulation
    split_diagnostic: ChronologicalSplitDiagnostic
    blockers: tuple[str, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "claim_boundary": {
                "candidate_split_is_sealed_holdout": False,
                "dependence_estimator_executed": False,
                "effective_sample_size_estimated": False,
                "feature_qualification": False,
                "fit_probability_or_score": False,
                "frozen_development_only_history_for_evaluation": True,
                "mapping_authenticates_source_replay": False,
                "outcome_or_rating_used": False,
                "raw_n_is_effective_n": False,
                "split_membership_uses_outcome": False,
                "style_skill_quality_intent_or_causality": False,
            },
            "complete_population": self.complete_population.to_mapping(),
            "descriptive_metric_registry_id": self.descriptive_metric_registry_id,
            "display_schema": BOARD_STRUCTURE_SPLIT_READINESS_DISPLAY_SCHEMA,
            "source_plan_v2_id": self.source_plan_v2_id,
            "split_diagnostic": self.split_diagnostic.to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class _Game:
    source_game_id: str
    event_start_utc: datetime
    utc_day: str
    white_player_id: str
    black_player_id: str
    unordered_pair_id: str


@dataclass(frozen=True, slots=True)
class _HistoryView:
    target_source_game_id: str
    target_player_id: str
    eligible_count: int
    selected_count: int
    window_complete: bool
    aggregates: tuple[prior_history.BoardStructurePriorMetricAggregate, ...]


def _games(
    ordered: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
) -> tuple[_Game, ...]:
    groups: dict[str, list[BoardStructureDescriptivePlayerGameVectorV1]] = (
        defaultdict(list)
    )
    for vector in ordered:
        groups[vector.source_game_id].append(vector)
    games = []
    for source_game_id, rows in groups.items():
        black, white = sorted(rows, key=lambda item: item.player_color)
        games.append(
            _Game(
                source_game_id=source_game_id,
                event_start_utc=white.event_start_utc,
                utc_day=white.utc_day,
                white_player_id=white.player_id,
                black_player_id=black.player_id,
                unordered_pair_id=white.unordered_pair_id,
            )
        )
    return tuple(sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id)))


def _concentration(kind: str, counts: Counter[str]) -> ClusterConcentration:
    total = sum(counts.values())
    if not counts:
        return ClusterConcentration(kind, 0, 0, 0, 0, None, 0, None, None, None)
    largest_key, largest_count = min(
        counts.items(), key=lambda item: (-item[1], item[0])
    )
    squared_sum = sum(value * value for value in counts.values())
    return ClusterConcentration(
        cluster_kind=kind,
        distinct_cluster_count=len(counts),
        total_occurrence_count=total,
        singleton_cluster_count=sum(value == 1 for value in counts.values()),
        repeated_cluster_count=sum(value > 1 for value in counts.values()),
        largest_cluster_key=largest_key,
        largest_cluster_count=largest_count,
        largest_cluster_share_ppm=_ratio(largest_count, total),
        hhi_ppm=_ratio(squared_sum, total * total),
        concentration_equivalent_cluster_count_milli=_ratio(
            total * total, squared_sum, MILLI
        ),
    )


def _population(name: str, games: Sequence[_Game]) -> DependencePopulation:
    player_counts = Counter(
        player
        for game in games
        for player in (game.white_player_id, game.black_player_id)
    )
    pair_counts = Counter(game.unordered_pair_id for game in games)
    day_counts = Counter(game.utc_day for game in games)
    largest_player_games = max(player_counts.values(), default=0)
    return DependencePopulation(
        population_name=name,
        game_count=len(games),
        player_game_count=2 * len(games),
        chronology_start_utc=games[0].event_start_utc if games else None,
        chronology_end_utc=games[-1].event_start_utc if games else None,
        player_concentration=_concentration("player_exposure", player_counts),
        pair_concentration=_concentration("unordered_pair_game", pair_counts),
        utc_day_concentration=_concentration("utc_day_game", day_counts),
        largest_player_game_share_ppm=_ratio(largest_player_games, len(games)),
    )


def _history_views(
    targets: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    history_pool: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    *,
    clock: str,
    window: int,
) -> tuple[_HistoryView, ...]:
    pool_by_player: dict[
        str, list[BoardStructureDescriptivePlayerGameVectorV1]
    ] = defaultdict(list)
    for vector in history_pool:
        pool_by_player[vector.player_id].append(vector)
    output = []
    for target in targets:
        eligible = tuple(
            item
            for item in pool_by_player[target.player_id]
            if item.source_game_id != target.source_game_id
            and item.normalized_control_id == target.normalized_control_id
            and item.event_start_utc < target.event_start_utc
            and (
                item.retrospective_available_after_utc
                if clock == "retrospective"
                else item.source_available_at_utc
            )
            < target.event_start_utc
        )
        selected = eligible[-window:]
        output.append(
            _HistoryView(
                target_source_game_id=target.source_game_id,
                target_player_id=target.player_id,
                eligible_count=len(eligible),
                selected_count=len(selected),
                window_complete=len(eligible) >= window,
                aggregates=prior_history._metric_aggregates(selected),
            )
        )
    return tuple(output)


def _history_readiness(
    views: Sequence[_HistoryView], clock: str
) -> HistoryReadiness:
    return HistoryReadiness(
        clock_policy=clock,
        target_player_game_count=len(views),
        any_history_target_player_game_count=sum(item.selected_count > 0 for item in views),
        complete_window_target_player_game_count=sum(item.window_complete for item in views),
        all_metrics_observed_target_player_game_count=sum(
            all(metric.aggregate_status == "observed" for metric in item.aggregates)
            for item in views
        ),
        selected_history_vector_occurrence_count=sum(
            item.selected_count for item in views
        ),
        maximum_eligible_history_vector_count=max(
            (item.eligible_count for item in views), default=0
        ),
    )


def _metric_value_coverage(
    views: Sequence[_HistoryView], metric_index: int
) -> MetricValueCoverage:
    metrics = tuple(item.aggregates[metric_index] for item in views)
    values = tuple(
        item.aggregate_value_ppm
        for item in metrics
        if item.aggregate_status == "observed"
        and item.aggregate_value_ppm is not None
    )
    statuses = Counter(item.aggregate_status for item in metrics)
    return MetricValueCoverage(
        target_player_game_count=len(views),
        observed_target_player_game_count=statuses["observed"],
        not_applicable_target_player_game_count=statuses["not_applicable"],
        missing_history_target_player_game_count=statuses["missing_history"],
        distinct_observed_value_count=len(set(values)),
        minimum_observed_value_ppm=min(values, default=None),
        maximum_observed_value_ppm=max(values, default=None),
        zero_observed_value_count=sum(value == 0 for value in values),
        nonzero_observed_value_count=sum(value != 0 for value in values),
    )


def _overlap(development: Sequence[_Game], evaluation: Sequence[_Game]) -> SplitOverlap:
    development_players = {
        player
        for game in development
        for player in (game.white_player_id, game.black_player_id)
    }
    evaluation_players = {
        player
        for game in evaluation
        for player in (game.white_player_id, game.black_player_id)
    }
    development_pairs = {game.unordered_pair_id for game in development}
    evaluation_pairs = {game.unordered_pair_id for game in evaluation}
    seen_sides = sum(
        player in development_players
        for game in evaluation
        for player in (game.white_player_id, game.black_player_id)
    )
    both_seen = sum(
        game.white_player_id in development_players
        and game.black_player_id in development_players
        for game in evaluation
    )
    pair_seen = sum(game.unordered_pair_id in development_pairs for game in evaluation)
    return SplitOverlap(
        development_evaluation_shared_player_count=len(
            development_players & evaluation_players
        ),
        development_evaluation_shared_pair_count=len(
            development_pairs & evaluation_pairs
        ),
        evaluation_player_game_seen_in_development_count=seen_sides,
        evaluation_player_game_seen_in_development_share_ppm=_ratio(
            seen_sides, 2 * len(evaluation)
        ),
        evaluation_game_both_players_seen_in_development_count=both_seen,
        evaluation_game_both_players_seen_in_development_share_ppm=_ratio(
            both_seen, len(evaluation)
        ),
        evaluation_game_pair_seen_in_development_count=pair_seen,
        evaluation_game_pair_seen_in_development_share_ppm=_ratio(
            pair_seen, len(evaluation)
        ),
    )


def analyze_board_structure_split_readiness(
    vectors: Iterable[BoardStructureDescriptivePlayerGameVectorV1],
    *,
    source_plan_v2_id: str,
    policy: BoardStructureSplitDiagnosticPolicy = (
        DEFAULT_BOARD_STRUCTURE_SPLIT_DIAGNOSTIC_POLICY
    ),
) -> BoardStructureSplitReadinessSummary:
    """Build an outcome-blind diagnostic split and dependence audit."""

    if type(source_plan_v2_id) is not str or not source_plan_v2_id:
        raise BoardStructureSplitReadinessError("source plan V2 ID is required")
    if type(policy) is not BoardStructureSplitDiagnosticPolicy:
        raise BoardStructureSplitReadinessError("split policy type is invalid")
    policy.__post_init__()
    try:
        ordered = prior_history._ordered_vectors(vectors)
    except prior_history.BoardStructurePriorHistoryError as exc:
        raise BoardStructureSplitReadinessError("split input vectors are invalid") from exc
    games = _games(ordered)
    days = tuple(sorted({game.utc_day for game in games}))
    required_days = (
        policy.evaluation_utc_day_count + policy.embargo_utc_day_count + 1
    )
    if len(days) < required_days:
        raise BoardStructureSplitReadinessError(
            "corpus has too few UTC days for the diagnostic split"
        )
    evaluation_days = days[-policy.evaluation_utc_day_count :]
    embargo_end = len(days) - policy.evaluation_utc_day_count
    embargo_start = embargo_end - policy.embargo_utc_day_count
    embargo_days = days[embargo_start:embargo_end]
    development_days = days[:embargo_start]
    day_segment = {
        day: "development" for day in development_days
    } | {day: "embargo" for day in embargo_days} | {
        day: "evaluation" for day in evaluation_days
    }
    game_segments: dict[str, list[_Game]] = defaultdict(list)
    for game in games:
        game_segments[day_segment[game.utc_day]].append(game)
    vector_segments: dict[
        str, list[BoardStructureDescriptivePlayerGameVectorV1]
    ] = defaultdict(list)
    for vector in ordered:
        vector_segments[day_segment[vector.utc_day]].append(vector)
    development_games = tuple(game_segments["development"])
    embargo_games = tuple(game_segments["embargo"])
    evaluation_games = tuple(game_segments["evaluation"])
    development_vectors = tuple(vector_segments["development"])
    evaluation_vectors = tuple(vector_segments["evaluation"])
    if not development_games or not evaluation_games:
        raise BoardStructureSplitReadinessError("diagnostic split is empty")

    development_retrospective = _history_views(
        development_vectors,
        development_vectors,
        clock="retrospective",
        window=policy.history_window_size,
    )
    evaluation_retrospective = _history_views(
        evaluation_vectors,
        development_vectors,
        clock="retrospective",
        window=policy.history_window_size,
    )
    development_operational = _history_views(
        development_vectors,
        development_vectors,
        clock="operational",
        window=policy.history_window_size,
    )
    evaluation_operational = _history_views(
        evaluation_vectors,
        development_vectors,
        clock="operational",
        window=policy.history_window_size,
    )
    metric_readiness = tuple(
        MetricSplitReadiness(
            metric_code=code,
            development=_metric_value_coverage(
                development_retrospective, index
            ),
            evaluation=_metric_value_coverage(evaluation_retrospective, index),
        )
        for index, code in enumerate(_METRIC_CODES)
    )
    if (
        len(development_games) + len(embargo_games) + len(evaluation_games)
        != len(games)
        or len(development_vectors)
        + len(vector_segments["embargo"])
        + len(evaluation_vectors)
        != len(ordered)
        or len(metric_readiness) != len(_METRIC_CODES)
        or any(
            coverage.target_player_game_count
            != coverage.observed_target_player_game_count
            + coverage.not_applicable_target_player_game_count
            + coverage.missing_history_target_player_game_count
            for metric in metric_readiness
            for coverage in (metric.development, metric.evaluation)
        )
    ):
        raise BoardStructureSplitReadinessError(
            "split populations or metric support do not conserve"
        )
    diagnostic = ChronologicalSplitDiagnostic(
        policy=policy,
        development_utc_days=development_days,
        embargo_utc_days=embargo_days,
        evaluation_utc_days=evaluation_days,
        development_population=_population("development", development_games),
        embargo_population=_population("embargo", embargo_games),
        evaluation_population=_population("evaluation", evaluation_games),
        overlap=_overlap(development_games, evaluation_games),
        development_retrospective_history=_history_readiness(
            development_retrospective, "retrospective"
        ),
        evaluation_retrospective_history=_history_readiness(
            evaluation_retrospective, "retrospective"
        ),
        development_operational_history=_history_readiness(
            development_operational, "operational"
        ),
        evaluation_operational_history=_history_readiness(
            evaluation_operational, "operational"
        ),
        metric_readiness=metric_readiness,
    )
    blockers = {
        "dependence_estimator_not_frozen",
        "effective_sample_size_not_estimated",
        "feature_transformations_not_frozen",
        "sealed_holdout_partition_not_bound",
        "split_policy_is_diagnostic_only",
        "uncertainty_method_not_frozen",
    }
    if not diagnostic.evaluation_operational_history.any_history_target_player_game_count:
        blockers.add("evaluation_operational_history_unavailable")
    return BoardStructureSplitReadinessSummary(
        source_plan_v2_id=source_plan_v2_id,
        descriptive_metric_registry_id=(
            DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ),
        complete_population=_population("complete", games),
        split_diagnostic=diagnostic,
        blockers=tuple(sorted(blockers)),
    )


def build_board_structure_split_readiness_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureSplitDiagnosticPolicy = (
        DEFAULT_BOARD_STRUCTURE_SPLIT_DIAGNOSTIC_POLICY
    ),
) -> BoardStructureSplitReadinessSummary:
    """Replay once, then calculate the complete diagnostic in memory."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureSplitReadinessError("source_plan must be an exact V2 plan")
    try:
        prepared = board_chunk._prepare_board_structure_chunk_replay_v2_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=board_chunk.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
        fresh_plan = prepared.source_plan
        vectors = _derive_descriptive_vectors_from_prepared(prepared)
        fresh_plan_id = semantic_id(
            fresh_plan.contract_version,
            fresh_plan._unchecked_content_mapping(),
        )
        return analyze_board_structure_split_readiness(
            vectors,
            source_plan_v2_id=fresh_plan_id,
            policy=policy,
        )
    except BoardStructureSplitReadinessError:
        raise
    except (
        AttributeError,
        DomainValidationError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureSplitReadinessError(
            "BoardStructure split-readiness build failed"
        ) from exc


def _derive_descriptive_vectors_from_prepared(
    prepared: board_chunk._PreparedBoardStructureChunkReplayV2,
) -> tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]:
    """Derive every fixed descriptive target row from one fresh carrier."""

    if type(prepared) is not board_chunk._PreparedBoardStructureChunkReplayV2:
        raise BoardStructureSplitReadinessError(
            "prepared BoardStructure replay type is invalid"
        )
    vectors: list[BoardStructureDescriptivePlayerGameVectorV1] = []
    try:
        for chunk in prepared.source_plan.chunks:
            board_child = (
                board_chunk._derive_board_structure_chunk_exposure_v2_from_prepared(
                    prepared,
                    chunk_receipt_v2_id=chunk._chunk_receipt_id,
                )
            )
            descriptive_child = (
                descriptive_chunk._derive_board_structure_descriptive_chunk_from_exact_upstream(
                    prepared.manifest_path,
                    source_plan=prepared.supplied_source_plan,
                    policy=(
                        descriptive_chunk._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1
                    ),
                    upstream_board_chunk=board_child,
                )
            )
            vectors.extend(descriptive_child.player_game_vectors)
        return tuple(vectors)
    except BoardStructureSplitReadinessError:
        raise
    except (AttributeError, DomainValidationError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureSplitReadinessError(
            "prepared BoardStructure descriptive derivation failed"
        ) from exc


def render_board_structure_split_readiness_for_display(
    value: BoardStructureSplitReadinessSummary,
) -> str:
    if type(value) is not BoardStructureSplitReadinessSummary:
        raise BoardStructureSplitReadinessError("split-readiness value is invalid")
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BOARD_STRUCTURE_SPLIT_READINESS_DISPLAY_SCHEMA",
    "BoardStructureSplitDiagnosticPolicy",
    "BoardStructureSplitReadinessError",
    "BoardStructureSplitReadinessSummary",
    "ChronologicalSplitDiagnostic",
    "ClusterConcentration",
    "DEFAULT_BOARD_STRUCTURE_SPLIT_DIAGNOSTIC_POLICY",
    "DependencePopulation",
    "HistoryReadiness",
    "MetricSplitReadiness",
    "MetricValueCoverage",
    "SplitOverlap",
    "analyze_board_structure_split_readiness",
    "build_board_structure_split_readiness_from_file",
    "render_board_structure_split_readiness_for_display",
]
