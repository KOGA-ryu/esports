"""Lean retrospective player statistics over BoardStructure descriptive rows.

The builder prepares the complete SourceUniverse V2 replay once, derives each
fixed BoardStructure target chunk once, and then aggregates the existing 39
descriptive measurements.  Game outcomes are added only after the mechanical
measurements have been derived.  The result is an in-memory descriptive view,
not a replay receipt, pregame feature set, model input, or publication format.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk
from probability_lab import board_structure_descriptive_chunk as descriptive_chunk
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptiveMeasurementV1,
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError


PPM = 1_000_000
BOARD_STRUCTURE_PLAYER_STATISTICS_DISPLAY_SCHEMA = (
    "chess-board-structure-player-statistics-display-v1"
)


class BoardStructurePlayerStatisticsError(DomainValidationError):
    """The complete descriptive player corpus is inconsistent."""


def _round_ratio(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise BoardStructurePlayerStatisticsError("ratio denominator must be positive")
    magnitude = (abs(numerator) * PPM + denominator // 2) // denominator
    return -magnitude if numerator < 0 else magnitude


def _share_ppm(numerator: int, denominator: int) -> int:
    if not 0 <= numerator <= denominator or denominator <= 0:
        raise BoardStructurePlayerStatisticsError("share inputs are invalid")
    return _round_ratio(numerator, denominator)


def _score_rate_ppm(wins: int, draws: int, games: int) -> int:
    return _share_ppm(2 * wins + draws, 2 * games)


def _round_integer_mean(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise BoardStructurePlayerStatisticsError("mean denominator must be positive")
    magnitude = (abs(numerator) + denominator // 2) // denominator
    return -magnitude if numerator < 0 else magnitude


def _hhi_ppm(counts: Iterable[int], total: int) -> int:
    values = tuple(counts)
    if total <= 0 or not values or any(value <= 0 for value in values):
        raise BoardStructurePlayerStatisticsError("concentration inputs are invalid")
    if sum(values) != total:
        raise BoardStructurePlayerStatisticsError("concentration counts do not conserve")
    return _round_ratio(sum(value * value for value in values), total * total)


def _largest(counts: Mapping[str, int]) -> tuple[str, int]:
    if not counts:
        raise BoardStructurePlayerStatisticsError("concentration population is empty")
    return min(counts.items(), key=lambda item: (-item[1], item[0]))


@dataclass(frozen=True, slots=True)
class DescriptiveMetricStatistics:
    metric_code: str
    aggregate_status: str
    observed_player_game_count: int
    not_applicable_player_game_count: int
    numerator_sum: int | None
    denominator_sum: int
    aggregate_value_ppm: int | None
    paired_player_game_count: int
    mean_player_minus_opponent_ppm: int | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "aggregate_status": self.aggregate_status,
            "aggregate_value_ppm": self.aggregate_value_ppm,
            "denominator_sum": self.denominator_sum,
            "mean_player_minus_opponent_ppm": self.mean_player_minus_opponent_ppm,
            "metric_code": self.metric_code,
            "not_applicable_player_game_count": self.not_applicable_player_game_count,
            "numerator_sum": self.numerator_sum,
            "observed_player_game_count": self.observed_player_game_count,
            "paired_player_game_count": self.paired_player_game_count,
        }


@dataclass(frozen=True, slots=True)
class HeadToHeadStatistics:
    player_id: str
    opponent_id: str
    unordered_pair_id: str
    game_count: int
    white_game_count: int
    black_game_count: int
    win_count: int
    draw_count: int
    loss_count: int
    score_rate_ppm: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "black_game_count": self.black_game_count,
            "draw_count": self.draw_count,
            "game_count": self.game_count,
            "loss_count": self.loss_count,
            "opponent_id": self.opponent_id,
            "player_id": self.player_id,
            "score_rate_ppm": self.score_rate_ppm,
            "unordered_pair_id": self.unordered_pair_id,
            "white_game_count": self.white_game_count,
            "win_count": self.win_count,
        }


@dataclass(frozen=True, slots=True)
class PlayerDescriptiveStatistics:
    player_id: str
    game_count: int
    white_game_count: int
    black_game_count: int
    win_count: int
    draw_count: int
    loss_count: int
    score_rate_ppm: int
    distinct_opponent_count: int
    distinct_utc_day_count: int
    largest_opponent_id: str
    largest_opponent_game_count: int
    largest_opponent_game_share_ppm: int
    opponent_hhi_ppm: int
    head_to_head: tuple[HeadToHeadStatistics, ...]
    metrics: tuple[DescriptiveMetricStatistics, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "black_game_count": self.black_game_count,
            "distinct_opponent_count": self.distinct_opponent_count,
            "distinct_utc_day_count": self.distinct_utc_day_count,
            "draw_count": self.draw_count,
            "game_count": self.game_count,
            "head_to_head": [item.to_mapping() for item in self.head_to_head],
            "largest_opponent_game_count": self.largest_opponent_game_count,
            "largest_opponent_game_share_ppm": self.largest_opponent_game_share_ppm,
            "largest_opponent_id": self.largest_opponent_id,
            "loss_count": self.loss_count,
            "metrics": [item.to_mapping() for item in self.metrics],
            "opponent_hhi_ppm": self.opponent_hhi_ppm,
            "player_id": self.player_id,
            "score_rate_ppm": self.score_rate_ppm,
            "white_game_count": self.white_game_count,
            "win_count": self.win_count,
        }


@dataclass(frozen=True, slots=True)
class GlobalDescriptiveStatistics:
    game_count: int
    player_game_count: int
    distinct_player_count: int
    distinct_opponent_count: int
    unordered_pair_count: int
    utc_day_count: int
    white_player_game_count: int
    black_player_game_count: int
    white_win_game_count: int
    draw_game_count: int
    black_win_game_count: int
    player_game_win_count: int
    player_game_draw_count: int
    player_game_loss_count: int
    largest_player_id: str
    largest_player_game_count: int
    largest_player_game_share_ppm: int
    largest_player_exposure_share_ppm: int
    player_exposure_hhi_ppm: int
    largest_unordered_pair_id: str
    largest_pair_player_ids: tuple[str, str]
    largest_pair_game_count: int
    largest_pair_game_share_ppm: int
    pair_hhi_ppm: int
    metrics: tuple[DescriptiveMetricStatistics, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "black_player_game_count": self.black_player_game_count,
            "black_win_game_count": self.black_win_game_count,
            "distinct_opponent_count": self.distinct_opponent_count,
            "distinct_player_count": self.distinct_player_count,
            "draw_game_count": self.draw_game_count,
            "game_count": self.game_count,
            "largest_pair_game_count": self.largest_pair_game_count,
            "largest_pair_game_share_ppm": self.largest_pair_game_share_ppm,
            "largest_pair_player_ids": list(self.largest_pair_player_ids),
            "largest_player_exposure_share_ppm": self.largest_player_exposure_share_ppm,
            "largest_player_game_count": self.largest_player_game_count,
            "largest_player_game_share_ppm": self.largest_player_game_share_ppm,
            "largest_player_id": self.largest_player_id,
            "largest_unordered_pair_id": self.largest_unordered_pair_id,
            "metrics": [item.to_mapping() for item in self.metrics],
            "pair_hhi_ppm": self.pair_hhi_ppm,
            "player_exposure_hhi_ppm": self.player_exposure_hhi_ppm,
            "player_game_count": self.player_game_count,
            "player_game_draw_count": self.player_game_draw_count,
            "player_game_loss_count": self.player_game_loss_count,
            "player_game_win_count": self.player_game_win_count,
            "unordered_pair_count": self.unordered_pair_count,
            "utc_day_count": self.utc_day_count,
            "white_player_game_count": self.white_player_game_count,
            "white_win_game_count": self.white_win_game_count,
        }


@dataclass(frozen=True, slots=True)
class BoardStructurePlayerStatisticsSummary:
    source_plan_v2_id: str
    descriptive_metric_registry_id: str
    global_statistics: GlobalDescriptiveStatistics
    players: tuple[PlayerDescriptiveStatistics, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "board_metrics_are_postgame_mechanical_descriptions": True,
                "chunk_membership_defines_history": False,
                "descriptive_outcomes_only": True,
                "effective_sample_size_claim": False,
                "independence_claim": False,
                "model_or_prediction": False,
                "pregame_feature_claim": False,
                "style_intent_skill_quality_or_causality": False,
            },
            "descriptive_metric_registry_id": self.descriptive_metric_registry_id,
            "display_schema": BOARD_STRUCTURE_PLAYER_STATISTICS_DISPLAY_SCHEMA,
            "global_statistics": self.global_statistics.to_mapping(),
            "players": [item.to_mapping() for item in self.players],
            "source_plan_v2_id": self.source_plan_v2_id,
        }


@dataclass(frozen=True, slots=True)
class _GameOutcome:
    source_game_id: str
    event_start_utc: datetime
    utc_day: str
    white_player_id: str
    black_player_id: str
    unordered_pair_id: str
    result: str


def _outcome_for_player(game: _GameOutcome, player_id: str) -> str:
    if game.result == "1/2-1/2":
        return "draw"
    player_won = (player_id == game.white_player_id and game.result == "1-0") or (
        player_id == game.black_player_id and game.result == "0-1"
    )
    return "win" if player_won else "loss"


def _validate_inputs(
    games: Sequence[_GameOutcome],
    vectors: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
) -> tuple[
    tuple[_GameOutcome, ...],
    tuple[BoardStructureDescriptivePlayerGameVectorV1, ...],
    Mapping[str, tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]],
]:
    if not games or not vectors:
        raise BoardStructurePlayerStatisticsError("player statistics input is empty")
    ordered_games = tuple(sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id)))
    if len({item.source_game_id for item in ordered_games}) != len(ordered_games):
        raise BoardStructurePlayerStatisticsError("game outcomes contain duplicates")
    for game in ordered_games:
        if (
            type(game) is not _GameOutcome
            or game.result not in {"1-0", "0-1", "1/2-1/2"}
            or game.white_player_id == game.black_player_id
            or game.utc_day != game.event_start_utc.date().isoformat()
            or game.unordered_pair_id
            != semantic_id(
                "chess-unordered-player-pair-v1",
                {"players": sorted((game.white_player_id, game.black_player_id))},
            )
        ):
            raise BoardStructurePlayerStatisticsError("game outcome row is malformed")

    ordered_vectors = tuple(
        sorted(vectors, key=lambda item: (item.event_start_utc, item.source_game_id, item.player_color))
    )
    by_game: dict[str, list[BoardStructureDescriptivePlayerGameVectorV1]] = defaultdict(list)
    structural_ids: set[str] = set()
    for vector in ordered_vectors:
        if type(vector) is not BoardStructureDescriptivePlayerGameVectorV1:
            raise BoardStructurePlayerStatisticsError("player vector type is invalid")
        try:
            vector.__post_init__()
        except DomainValidationError as exc:
            raise BoardStructurePlayerStatisticsError("player vector is invalid") from exc
        if vector.structural_player_game_id in structural_ids:
            raise BoardStructurePlayerStatisticsError("player vectors duplicate a structural row")
        structural_ids.add(vector.structural_player_game_id)
        by_game[vector.source_game_id].append(vector)

    game_map = {item.source_game_id: item for item in ordered_games}
    if set(by_game) != set(game_map):
        raise BoardStructurePlayerStatisticsError("game outcomes and player vectors differ")
    canonical_groups: dict[str, tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]] = {}
    for source_game_id, rows in by_game.items():
        game = game_map[source_game_id]
        pair = tuple(sorted(rows, key=lambda item: item.player_color))
        if len(pair) != 2 or tuple(item.player_color for item in pair) != ("black", "white"):
            raise BoardStructurePlayerStatisticsError("game lacks exact reciprocal color rows")
        black, white = pair
        if (
            white.player_id != game.white_player_id
            or white.opponent_id != game.black_player_id
            or black.player_id != game.black_player_id
            or black.opponent_id != game.white_player_id
            or any(item.unordered_pair_id != game.unordered_pair_id for item in pair)
            or any(item.event_start_utc != game.event_start_utc for item in pair)
            or any(item.utc_day != game.utc_day for item in pair)
        ):
            raise BoardStructurePlayerStatisticsError("reciprocal rows disagree with game outcome")
        canonical_groups[source_game_id] = pair
    return ordered_games, ordered_vectors, canonical_groups


def _metric_statistics(
    vectors: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    measurements_by_vector: Mapping[
        str, Mapping[str, BoardStructureDescriptiveMeasurementV1]
    ],
    partner_by_vector: Mapping[str, str],
) -> tuple[DescriptiveMetricStatistics, ...]:
    definitions = DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
    output: list[DescriptiveMetricStatistics] = []
    for definition in definitions:
        code = definition.metric_code
        observed = 0
        not_applicable = 0
        numerator_sum = 0
        denominator_sum = 0
        differences: list[int] = []
        for vector in vectors:
            structural_id = vector.structural_player_game_id
            measurement = measurements_by_vector[structural_id][code]
            if measurement.status == "observed":
                if measurement.numerator is None or measurement.value_ppm is None:
                    raise BoardStructurePlayerStatisticsError("observed measurement is incomplete")
                observed += 1
                numerator_sum += measurement.numerator
                denominator_sum += measurement.denominator
            elif measurement.status == "not_applicable":
                not_applicable += 1
            else:
                raise BoardStructurePlayerStatisticsError("measurement status is unsupported")
            opponent_measurement = measurements_by_vector[
                partner_by_vector[structural_id]
            ][code]
            if measurement.status == opponent_measurement.status == "observed":
                assert measurement.value_ppm is not None
                assert opponent_measurement.value_ppm is not None
                differences.append(measurement.value_ppm - opponent_measurement.value_ppm)
        if observed + not_applicable != len(vectors):
            raise BoardStructurePlayerStatisticsError("metric observability does not conserve")
        if denominator_sum:
            aggregate_status = "observed"
            aggregate_value = _round_ratio(numerator_sum, denominator_sum)
            typed_numerator: int | None = numerator_sum
        else:
            aggregate_status = "not_applicable"
            aggregate_value = None
            typed_numerator = None
        output.append(
            DescriptiveMetricStatistics(
                metric_code=code,
                aggregate_status=aggregate_status,
                observed_player_game_count=observed,
                not_applicable_player_game_count=not_applicable,
                numerator_sum=typed_numerator,
                denominator_sum=denominator_sum,
                aggregate_value_ppm=aggregate_value,
                paired_player_game_count=len(differences),
                mean_player_minus_opponent_ppm=(
                    _round_integer_mean(sum(differences), len(differences))
                    if differences
                    else None
                ),
            )
        )
    return tuple(output)


def _head_to_head(
    player_id: str,
    player_vectors: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    games: Mapping[str, _GameOutcome],
) -> tuple[HeadToHeadStatistics, ...]:
    by_opponent: dict[str, list[BoardStructureDescriptivePlayerGameVectorV1]] = defaultdict(list)
    for vector in player_vectors:
        by_opponent[vector.opponent_id].append(vector)
    output: list[HeadToHeadStatistics] = []
    for opponent_id in sorted(by_opponent):
        rows = by_opponent[opponent_id]
        outcomes = Counter(_outcome_for_player(games[row.source_game_id], player_id) for row in rows)
        output.append(
            HeadToHeadStatistics(
                player_id=player_id,
                opponent_id=opponent_id,
                unordered_pair_id=rows[0].unordered_pair_id,
                game_count=len(rows),
                white_game_count=sum(row.player_color == "white" for row in rows),
                black_game_count=sum(row.player_color == "black" for row in rows),
                win_count=outcomes["win"],
                draw_count=outcomes["draw"],
                loss_count=outcomes["loss"],
                score_rate_ppm=_score_rate_ppm(outcomes["win"], outcomes["draw"], len(rows)),
            )
        )
    return tuple(output)


def _summarize_player_statistics(
    games: Sequence[_GameOutcome],
    vectors: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    *,
    source_plan_v2_id: str,
) -> BoardStructurePlayerStatisticsSummary:
    ordered_games, ordered_vectors, groups = _validate_inputs(games, vectors)
    game_map = {item.source_game_id: item for item in ordered_games}
    measurements_by_vector = {
        vector.structural_player_game_id: {
            measurement.metric_code: measurement
            for measurement in vector.measurements
        }
        for vector in ordered_vectors
    }
    partner_by_vector: dict[str, str] = {}
    for black, white in groups.values():
        partner_by_vector[black.structural_player_game_id] = (
            white.structural_player_game_id
        )
        partner_by_vector[white.structural_player_game_id] = (
            black.structural_player_game_id
        )
    vectors_by_player: dict[str, list[BoardStructureDescriptivePlayerGameVectorV1]] = defaultdict(list)
    for vector in ordered_vectors:
        vectors_by_player[vector.player_id].append(vector)

    players: list[PlayerDescriptiveStatistics] = []
    for player_id in sorted(vectors_by_player):
        rows = vectors_by_player[player_id]
        outcomes = Counter(_outcome_for_player(game_map[row.source_game_id], player_id) for row in rows)
        opponent_counts = Counter(row.opponent_id for row in rows)
        largest_opponent_id, largest_opponent_count = _largest(opponent_counts)
        head_to_head = _head_to_head(player_id, rows, game_map)
        if sum(item.game_count for item in head_to_head) != len(rows):
            raise BoardStructurePlayerStatisticsError("head-to-head games do not conserve player games")
        players.append(
            PlayerDescriptiveStatistics(
                player_id=player_id,
                game_count=len(rows),
                white_game_count=sum(row.player_color == "white" for row in rows),
                black_game_count=sum(row.player_color == "black" for row in rows),
                win_count=outcomes["win"],
                draw_count=outcomes["draw"],
                loss_count=outcomes["loss"],
                score_rate_ppm=_score_rate_ppm(outcomes["win"], outcomes["draw"], len(rows)),
                distinct_opponent_count=len(opponent_counts),
                distinct_utc_day_count=len({row.utc_day for row in rows}),
                largest_opponent_id=largest_opponent_id,
                largest_opponent_game_count=largest_opponent_count,
                largest_opponent_game_share_ppm=_share_ppm(largest_opponent_count, len(rows)),
                opponent_hhi_ppm=_hhi_ppm(opponent_counts.values(), len(rows)),
                head_to_head=head_to_head,
                metrics=_metric_statistics(
                    rows,
                    measurements_by_vector,
                    partner_by_vector,
                ),
            )
        )

    player_counts = {item.player_id: item.game_count for item in players}
    pair_counts = Counter(item.unordered_pair_id for item in ordered_games)
    pair_players = {
        item.unordered_pair_id: tuple(sorted((item.white_player_id, item.black_player_id)))
        for item in ordered_games
    }
    largest_player_id, largest_player_count = _largest(player_counts)
    largest_pair_id, largest_pair_count = _largest(pair_counts)
    white_wins = sum(item.result == "1-0" for item in ordered_games)
    draws = sum(item.result == "1/2-1/2" for item in ordered_games)
    black_wins = sum(item.result == "0-1" for item in ordered_games)
    global_statistics = GlobalDescriptiveStatistics(
        game_count=len(ordered_games),
        player_game_count=len(ordered_vectors),
        distinct_player_count=len({item.player_id for item in ordered_vectors}),
        distinct_opponent_count=len({item.opponent_id for item in ordered_vectors}),
        unordered_pair_count=len(pair_counts),
        utc_day_count=len({item.utc_day for item in ordered_games}),
        white_player_game_count=sum(item.player_color == "white" for item in ordered_vectors),
        black_player_game_count=sum(item.player_color == "black" for item in ordered_vectors),
        white_win_game_count=white_wins,
        draw_game_count=draws,
        black_win_game_count=black_wins,
        player_game_win_count=white_wins + black_wins,
        player_game_draw_count=2 * draws,
        player_game_loss_count=white_wins + black_wins,
        largest_player_id=largest_player_id,
        largest_player_game_count=largest_player_count,
        largest_player_game_share_ppm=_share_ppm(largest_player_count, len(ordered_games)),
        largest_player_exposure_share_ppm=_share_ppm(largest_player_count, len(ordered_vectors)),
        player_exposure_hhi_ppm=_hhi_ppm(player_counts.values(), len(ordered_vectors)),
        largest_unordered_pair_id=largest_pair_id,
        largest_pair_player_ids=pair_players[largest_pair_id],
        largest_pair_game_count=largest_pair_count,
        largest_pair_game_share_ppm=_share_ppm(largest_pair_count, len(ordered_games)),
        pair_hhi_ppm=_hhi_ppm(pair_counts.values(), len(ordered_games)),
        metrics=_metric_statistics(
            ordered_vectors,
            measurements_by_vector,
            partner_by_vector,
        ),
    )
    if (
        len(ordered_vectors) != 2 * len(ordered_games)
        or sum(item.game_count for item in players) != len(ordered_vectors)
        or white_wins + draws + black_wins != len(ordered_games)
        or global_statistics.white_player_game_count != len(ordered_games)
        or global_statistics.black_player_game_count != len(ordered_games)
    ):
        raise BoardStructurePlayerStatisticsError("global player statistics do not conserve")
    return BoardStructurePlayerStatisticsSummary(
        source_plan_v2_id=source_plan_v2_id,
        descriptive_metric_registry_id=(
            DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ),
        global_statistics=global_statistics,
        players=tuple(players),
    )


def _build_board_structure_player_statistics_from_prepared(
    prepared: board_chunk._PreparedBoardStructureChunkReplayV2,
) -> tuple[
    BoardStructurePlayerStatisticsSummary,
    tuple[BoardStructureDescriptivePlayerGameVectorV1, ...],
]:
    """Derive the summary and exact rows from one already-fresh private carrier."""

    if type(prepared) is not board_chunk._PreparedBoardStructureChunkReplayV2:
        raise BoardStructurePlayerStatisticsError(
            "prepared BoardStructure replay has invalid type"
        )
    fresh_plan = prepared.source_plan
    fresh_plan_id = semantic_id(
        fresh_plan.contract_version,
        fresh_plan._unchecked_content_mapping(),
    )
    outcomes: list[_GameOutcome] = []
    vectors: list[BoardStructureDescriptivePlayerGameVectorV1] = []
    seen_games: set[str] = set()
    for chunk in fresh_plan.chunks:
        board_child = board_chunk._derive_board_structure_chunk_exposure_v2_from_prepared(
            prepared,
            chunk_receipt_v2_id=chunk._chunk_receipt_id,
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
        for source_game_id in chunk.standard_chunk_receipt.member_source_game_ids:
            if source_game_id in seen_games:
                raise BoardStructurePlayerStatisticsError("source chunks overlap")
            seen_games.add(source_game_id)
            game = prepared.replayable_games_by_source_game_id[source_game_id]
            white = game.white_username.casefold()
            black = game.black_username.casefold()
            outcomes.append(
                _GameOutcome(
                    source_game_id=source_game_id,
                    event_start_utc=game.start_time_utc,
                    utc_day=game.start_time_utc.date().isoformat(),
                    white_player_id=white,
                    black_player_id=black,
                    unordered_pair_id=semantic_id(
                        "chess-unordered-player-pair-v1",
                        {"players": sorted((white, black))},
                    ),
                    result=game.result,
                )
            )
    ordered_vectors = tuple(vectors)
    return (
        _summarize_player_statistics(
            outcomes,
            ordered_vectors,
            source_plan_v2_id=fresh_plan_id,
        ),
        ordered_vectors,
    )


def build_board_structure_player_statistics_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
) -> BoardStructurePlayerStatisticsSummary:
    """Build complete retrospective player statistics with one replay carrier."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructurePlayerStatisticsError("source_plan must be exact V2 plan")
    try:
        prepared = board_chunk._prepare_board_structure_chunk_replay_v2_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=board_chunk.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
        summary, _vectors = _build_board_structure_player_statistics_from_prepared(
            prepared
        )
        return summary
    except BoardStructurePlayerStatisticsError:
        raise
    except (DomainValidationError, OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructurePlayerStatisticsError(
            "complete BoardStructure player statistics build failed"
        ) from exc


def render_board_structure_player_statistics_for_display(
    value: BoardStructurePlayerStatisticsSummary,
) -> str:
    """Return deterministic compact JSON for inspection, without publication claims."""

    if type(value) is not BoardStructurePlayerStatisticsSummary:
        raise BoardStructurePlayerStatisticsError("player statistics value has invalid type")
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BOARD_STRUCTURE_PLAYER_STATISTICS_DISPLAY_SCHEMA",
    "BoardStructurePlayerStatisticsError",
    "BoardStructurePlayerStatisticsSummary",
    "DescriptiveMetricStatistics",
    "GlobalDescriptiveStatistics",
    "HeadToHeadStatistics",
    "PlayerDescriptiveStatistics",
    "build_board_structure_player_statistics_from_file",
    "render_board_structure_player_statistics_for_display",
]
