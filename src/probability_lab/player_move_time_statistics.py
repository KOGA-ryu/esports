"""Lean player move-time summaries over authenticated Chess.com target games.

The builder reuses the complete SourceUniverse V2 replay, then reads the exact
content-addressed PGN members already authenticated by that replay.  Clock
values are server-accounted observations, not measurements of private thought,
intent, calculation depth, or move quality.  This module fits no model and
creates no persistent artifact.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import stat
from typing import Iterable, Mapping, Sequence

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk
from probability_lab import clock_evidence
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab import tactical_pgn
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chess_classification import legal_uci_moves, replay_uci_positions
from probability_lab.cohort import CohortError, load_cohort_manifest
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.performance import ValidatedPerformanceGame


PPM = 1_000_000
PRESSURE_THRESHOLDS_MS = (1_000, 5_000, 10_000, 30_000, 60_000)
ELAPSED_STATUSES = frozenset(
    {
        "observed_emt",
        "derived_clock_difference",
        "derived_clock_difference_rounded_zero",
        "missing_clock_annotation",
        "missing_prior_clock",
        "missing_time_control",
        "missing_time_control_stage",
        "not_applicable_untimed",
        "unsupported_hourglass",
        "clock_increase_unreconciled",
    }
)
MAX_LONGEST_PLAYER_MOVES = 5
MAX_LONGEST_GLOBAL_MOVES = 20
DISPLAY_SCHEMA_VERSION = "chess-player-move-time-statistics-display-v1"
_UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


class PlayerMoveTimeStatisticsError(DomainValidationError):
    """The authenticated target timing population is inconsistent."""


def _ratio_ppm(numerator: int, denominator: int) -> int | None:
    if denominator == 0:
        return None
    if denominator < 0 or numerator < 0 or numerator > denominator:
        raise PlayerMoveTimeStatisticsError("coverage ratio is invalid")
    return (numerator * PPM + denominator // 2) // denominator


def _nearest_rank(values: Sequence[int], numerator: int, denominator: int) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, (len(ordered) * numerator + denominator - 1) // denominator)
    return ordered[rank - 1]


@dataclass(frozen=True, slots=True)
class MoveTimeAggregate:
    decision_count: int
    decision_start_clock_observed_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    elapsed_coverage_ppm: int | None
    observed_elapsed_sum_ms: int | None
    p50_observed_elapsed_ms: int | None
    p90_observed_elapsed_ms: int | None
    maximum_observed_elapsed_ms: int | None
    elapsed_status_counts: tuple[tuple[str, int], ...]
    pressure_counts: tuple[tuple[int, int], ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "decision_count": self.decision_count,
            "decision_start_clock_observed_count": (
                self.decision_start_clock_observed_count
            ),
            "elapsed_coverage_ppm": self.elapsed_coverage_ppm,
            "elapsed_missing_count": self.elapsed_missing_count,
            "elapsed_observed_count": self.elapsed_observed_count,
            "elapsed_status_counts": [
                {"move_count": count, "status": status}
                for status, count in self.elapsed_status_counts
            ],
            "maximum_observed_elapsed_ms": self.maximum_observed_elapsed_ms,
            "observed_elapsed_sum_ms": self.observed_elapsed_sum_ms,
            "p50_observed_elapsed_ms": self.p50_observed_elapsed_ms,
            "p90_observed_elapsed_ms": self.p90_observed_elapsed_ms,
            "pressure_counts": [
                {"move_count": count, "threshold_ms": threshold}
                for threshold, count in self.pressure_counts
            ],
        }


@dataclass(frozen=True, slots=True)
class LongestObservedMove:
    source_game_id: str
    event_start_utc: datetime
    player_id: str
    opponent_id: str
    player_color: str
    ply: int
    move_number: int
    played_move_san: str
    played_move_uci: str
    position_phase: str
    forcedness_status: str
    legal_move_count: int
    decision_start_clock_ms: int | None
    clock_remaining_after_move_ms: int | None
    elapsed_move_ms: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "clock_remaining_after_move_ms": self.clock_remaining_after_move_ms,
            "decision_start_clock_ms": self.decision_start_clock_ms,
            "elapsed_move_ms": self.elapsed_move_ms,
            "event_start_utc": utc_text(self.event_start_utc),
            "forcedness_status": self.forcedness_status,
            "legal_move_count": self.legal_move_count,
            "move_number": self.move_number,
            "opponent_id": self.opponent_id,
            "played_move_san": self.played_move_san,
            "played_move_uci": self.played_move_uci,
            "player_color": self.player_color,
            "player_id": self.player_id,
            "ply": self.ply,
            "position_phase": self.position_phase,
            "source_game_id": self.source_game_id,
        }


@dataclass(frozen=True, slots=True)
class OpponentMoveTimeStatistics:
    player_id: str
    opponent_id: str
    game_count: int
    statistics: MoveTimeAggregate

    def to_mapping(self) -> dict[str, object]:
        return {
            "game_count": self.game_count,
            "opponent_id": self.opponent_id,
            "player_id": self.player_id,
            "statistics": self.statistics.to_mapping(),
        }


def _group_mapping(
    values: tuple[tuple[str, MoveTimeAggregate], ...],
) -> list[dict[str, object]]:
    return [
        {"group": group, "statistics": statistics.to_mapping()}
        for group, statistics in values
    ]


@dataclass(frozen=True, slots=True)
class PlayerMoveTimeStatistics:
    player_id: str
    game_count: int
    white_game_count: int
    black_game_count: int
    distinct_opponent_count: int
    distinct_utc_day_count: int
    statistics: MoveTimeAggregate
    by_color: tuple[tuple[str, MoveTimeAggregate], ...]
    by_phase: tuple[tuple[str, MoveTimeAggregate], ...]
    by_forcedness: tuple[tuple[str, MoveTimeAggregate], ...]
    opponents: tuple[OpponentMoveTimeStatistics, ...]
    longest_observed_moves: tuple[LongestObservedMove, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "black_game_count": self.black_game_count,
            "by_color": _group_mapping(self.by_color),
            "by_forcedness": _group_mapping(self.by_forcedness),
            "by_phase": _group_mapping(self.by_phase),
            "distinct_opponent_count": self.distinct_opponent_count,
            "distinct_utc_day_count": self.distinct_utc_day_count,
            "game_count": self.game_count,
            "longest_observed_moves": [
                item.to_mapping() for item in self.longest_observed_moves
            ],
            "opponents": [item.to_mapping() for item in self.opponents],
            "player_id": self.player_id,
            "statistics": self.statistics.to_mapping(),
            "white_game_count": self.white_game_count,
        }


@dataclass(frozen=True, slots=True)
class GlobalMoveTimeStatistics:
    source_bundle_count: int
    target_lineage_occurrence_count: int
    parsed_target_lineage_occurrence_count: int
    game_count: int
    decision_count: int
    distinct_player_count: int
    unordered_pair_count: int
    utc_day_count: int
    statistics: MoveTimeAggregate
    by_color: tuple[tuple[str, MoveTimeAggregate], ...]
    by_phase: tuple[tuple[str, MoveTimeAggregate], ...]
    by_forcedness: tuple[tuple[str, MoveTimeAggregate], ...]
    longest_observed_moves: tuple[LongestObservedMove, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "by_color": _group_mapping(self.by_color),
            "by_forcedness": _group_mapping(self.by_forcedness),
            "by_phase": _group_mapping(self.by_phase),
            "decision_count": self.decision_count,
            "distinct_player_count": self.distinct_player_count,
            "game_count": self.game_count,
            "longest_observed_moves": [
                item.to_mapping() for item in self.longest_observed_moves
            ],
            "parsed_target_lineage_occurrence_count": (
                self.parsed_target_lineage_occurrence_count
            ),
            "source_bundle_count": self.source_bundle_count,
            "statistics": self.statistics.to_mapping(),
            "target_lineage_occurrence_count": (
                self.target_lineage_occurrence_count
            ),
            "unordered_pair_count": self.unordered_pair_count,
            "utc_day_count": self.utc_day_count,
        }


@dataclass(frozen=True, slots=True)
class PlayerMoveTimeStatisticsSummary:
    source_plan_v2_id: str
    global_statistics: GlobalMoveTimeStatistics
    players: tuple[PlayerMoveTimeStatistics, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "chunk_membership_defines_history": False,
                "clock_semantics": "server-accounted-not-cognitive-time",
                "engine_or_move_quality_joined": False,
                "game_outcome_used": False,
                "independence_or_effective_sample_size_claim": False,
                "mapping_authenticates_source_replay": False,
                "model_prediction_or_pregame_feature": False,
                "psychology_intent_skill_weakness_or_causality": False,
                "source_replay_scope": "builder-only-complete-plan-and-exact-pgn-members",
            },
            "display_schema": DISPLAY_SCHEMA_VERSION,
            "global_statistics": self.global_statistics.to_mapping(),
            "players": [item.to_mapping() for item in self.players],
            "source_plan_v2_id": self.source_plan_v2_id,
        }


@dataclass(frozen=True, slots=True)
class _GameContext:
    source_game_id: str
    event_start_utc: datetime
    utc_day: str
    white_player_id: str
    black_player_id: str
    ply_count: int


@dataclass(frozen=True, slots=True)
class _DecisionTiming:
    source_game_id: str
    event_start_utc: datetime
    player_id: str
    opponent_id: str
    player_color: str
    ply: int
    move_number: int
    played_move_san: str
    played_move_uci: str
    position_phase: str
    forcedness_status: str
    legal_move_count: int
    decision_start_clock_ms: int | None
    clock_remaining_after_move_ms: int | None
    elapsed_move_ms: int | None
    elapsed_status: str


@dataclass(frozen=True, slots=True)
class _PreparedPlayerMoveTimeCorpus:
    board_replay: board_chunk._PreparedBoardStructureChunkReplayV2
    source_plan_v2_id: str
    source_bundle_count: int
    target_lineage_occurrence_count: int
    parsed_target_lineage_occurrence_count: int
    games: tuple[_GameContext, ...]
    decisions: tuple[_DecisionTiming, ...]
    source_games: tuple[ValidatedPerformanceGame, ...]


def _aggregate(decisions: Sequence[_DecisionTiming]) -> MoveTimeAggregate:
    elapsed = [
        item.elapsed_move_ms
        for item in decisions
        if item.elapsed_move_ms is not None
    ]
    observed = len(elapsed)
    starts = [
        item.decision_start_clock_ms
        for item in decisions
        if item.decision_start_clock_ms is not None
    ]
    return MoveTimeAggregate(
        decision_count=len(decisions),
        decision_start_clock_observed_count=len(starts),
        elapsed_observed_count=observed,
        elapsed_missing_count=len(decisions) - observed,
        elapsed_coverage_ppm=_ratio_ppm(observed, len(decisions)),
        observed_elapsed_sum_ms=sum(elapsed) if elapsed else None,
        p50_observed_elapsed_ms=_nearest_rank(elapsed, 1, 2),
        p90_observed_elapsed_ms=_nearest_rank(elapsed, 9, 10),
        maximum_observed_elapsed_ms=max(elapsed) if elapsed else None,
        elapsed_status_counts=tuple(sorted(Counter(
            item.elapsed_status for item in decisions
        ).items())),
        pressure_counts=tuple(
            (threshold, sum(value <= threshold for value in starts))
            for threshold in PRESSURE_THRESHOLDS_MS
        ),
    )


def _longest(
    decisions: Sequence[_DecisionTiming], maximum: int
) -> tuple[LongestObservedMove, ...]:
    observed = [item for item in decisions if item.elapsed_move_ms is not None]
    ordered = sorted(
        observed,
        key=lambda item: (
            -int(item.elapsed_move_ms),
            item.event_start_utc,
            item.source_game_id,
            item.ply,
            item.player_id,
        ),
    )[:maximum]
    return tuple(
        LongestObservedMove(
            source_game_id=item.source_game_id,
            event_start_utc=item.event_start_utc,
            player_id=item.player_id,
            opponent_id=item.opponent_id,
            player_color=item.player_color,
            ply=item.ply,
            move_number=item.move_number,
            played_move_san=item.played_move_san,
            played_move_uci=item.played_move_uci,
            position_phase=item.position_phase,
            forcedness_status=item.forcedness_status,
            legal_move_count=item.legal_move_count,
            decision_start_clock_ms=item.decision_start_clock_ms,
            clock_remaining_after_move_ms=item.clock_remaining_after_move_ms,
            elapsed_move_ms=int(item.elapsed_move_ms),
        )
        for item in ordered
    )


def _grouped(
    decisions: Sequence[_DecisionTiming],
    groups: Sequence[str],
    attribute: str,
) -> tuple[tuple[str, MoveTimeAggregate], ...]:
    return tuple(
        (
            group,
            _aggregate([item for item in decisions if getattr(item, attribute) == group]),
        )
        for group in groups
    )


def _validate_inputs(
    games: Sequence[_GameContext],
    decisions: Sequence[_DecisionTiming],
) -> tuple[tuple[_GameContext, ...], tuple[_DecisionTiming, ...]]:
    if not games or not decisions:
        raise PlayerMoveTimeStatisticsError("move-time input is empty")
    ordered_games = tuple(
        sorted(games, key=lambda item: (item.event_start_utc, item.source_game_id))
    )
    if any(type(item) is not _GameContext for item in ordered_games) or len(
        {item.source_game_id for item in ordered_games}
    ) != len(ordered_games):
        raise PlayerMoveTimeStatisticsError("game contexts are invalid or duplicated")
    game_map = {item.source_game_id: item for item in ordered_games}
    for game in ordered_games:
        if (
            game.white_player_id == game.black_player_id
            or game.utc_day != game.event_start_utc.date().isoformat()
            or type(game.ply_count) is not int
            or game.ply_count < 2
        ):
            raise PlayerMoveTimeStatisticsError("game context is malformed")

    ordered_decisions = tuple(
        sorted(
            decisions,
            key=lambda item: (item.event_start_utc, item.source_game_id, item.ply),
        )
    )
    if any(type(item) is not _DecisionTiming for item in ordered_decisions) or len(
        {(item.source_game_id, item.ply) for item in ordered_decisions}
    ) != len(ordered_decisions):
        raise PlayerMoveTimeStatisticsError("decision rows are invalid or duplicated")
    by_game: dict[str, list[_DecisionTiming]] = defaultdict(list)
    for item in ordered_decisions:
        game = game_map.get(item.source_game_id)
        expected_color = "white" if item.ply % 2 else "black"
        if game is None:
            raise PlayerMoveTimeStatisticsError("decision references a foreign game")
        expected_player = (
            game.white_player_id if expected_color == "white" else game.black_player_id
        )
        expected_opponent = (
            game.black_player_id if expected_color == "white" else game.white_player_id
        )
        expected_forcedness = (
            "forced-single-legal-move" if item.legal_move_count == 1 else "nonforced"
        )
        observed = item.elapsed_move_ms is not None
        if (
            item.event_start_utc != game.event_start_utc
            or item.player_color != expected_color
            or item.player_id != expected_player
            or item.opponent_id != expected_opponent
            or item.move_number != (item.ply + 1) // 2
            or _UCI_RE.fullmatch(item.played_move_uci) is None
            or item.position_phase not in {"opening", "middlegame", "endgame"}
            or type(item.legal_move_count) is not int
            or not 1 <= item.legal_move_count <= 218
            or item.forcedness_status != expected_forcedness
            or item.elapsed_status not in ELAPSED_STATUSES
            or observed
            != (
                item.elapsed_status
                in {
                    "observed_emt",
                    "derived_clock_difference",
                    "derived_clock_difference_rounded_zero",
                }
            )
            or any(
                value is not None and (type(value) is not int or value < 0)
                for value in (
                    item.decision_start_clock_ms,
                    item.clock_remaining_after_move_ms,
                    item.elapsed_move_ms,
                )
            )
        ):
            raise PlayerMoveTimeStatisticsError("decision row is malformed")
        by_game[item.source_game_id].append(item)
    if set(by_game) != set(game_map):
        raise PlayerMoveTimeStatisticsError("games and decisions differ")
    for source_game_id, rows in by_game.items():
        game = game_map[source_game_id]
        if tuple(item.ply for item in rows) != tuple(range(1, game.ply_count + 1)):
            raise PlayerMoveTimeStatisticsError("game decisions are not contiguous")
    return ordered_games, ordered_decisions


def _summarize_player_move_times(
    games: Sequence[_GameContext],
    decisions: Sequence[_DecisionTiming],
    *,
    source_plan_v2_id: str,
    source_bundle_count: int,
    target_lineage_occurrence_count: int,
    parsed_target_lineage_occurrence_count: int,
) -> PlayerMoveTimeStatisticsSummary:
    ordered_games, ordered_decisions = _validate_inputs(games, decisions)
    if (
        type(source_bundle_count) is not int
        or source_bundle_count < 1
        or type(target_lineage_occurrence_count) is not int
        or target_lineage_occurrence_count < len(ordered_games)
        or parsed_target_lineage_occurrence_count != target_lineage_occurrence_count
    ):
        raise PlayerMoveTimeStatisticsError("source occurrence counts do not conserve")
    games_by_player: dict[str, list[_GameContext]] = defaultdict(list)
    decisions_by_player: dict[str, list[_DecisionTiming]] = defaultdict(list)
    for game in ordered_games:
        games_by_player[game.white_player_id].append(game)
        games_by_player[game.black_player_id].append(game)
    for decision in ordered_decisions:
        decisions_by_player[decision.player_id].append(decision)

    players: list[PlayerMoveTimeStatistics] = []
    for player_id in sorted(games_by_player):
        player_games = games_by_player[player_id]
        player_decisions = decisions_by_player.get(player_id, [])
        opponents = sorted(
            {
                game.black_player_id
                if game.white_player_id == player_id
                else game.white_player_id
                for game in player_games
            }
        )
        opponent_rows = tuple(
            OpponentMoveTimeStatistics(
                player_id=player_id,
                opponent_id=opponent_id,
                game_count=sum(
                    opponent_id in {game.white_player_id, game.black_player_id}
                    for game in player_games
                ),
                statistics=_aggregate(
                    [
                        item
                        for item in player_decisions
                        if item.opponent_id == opponent_id
                    ]
                ),
            )
            for opponent_id in opponents
        )
        players.append(
            PlayerMoveTimeStatistics(
                player_id=player_id,
                game_count=len(player_games),
                white_game_count=sum(
                    game.white_player_id == player_id for game in player_games
                ),
                black_game_count=sum(
                    game.black_player_id == player_id for game in player_games
                ),
                distinct_opponent_count=len(opponents),
                distinct_utc_day_count=len({game.utc_day for game in player_games}),
                statistics=_aggregate(player_decisions),
                by_color=_grouped(
                    player_decisions, ("white", "black"), "player_color"
                ),
                by_phase=_grouped(
                    player_decisions,
                    ("opening", "middlegame", "endgame"),
                    "position_phase",
                ),
                by_forcedness=_grouped(
                    player_decisions,
                    ("forced-single-legal-move", "nonforced"),
                    "forcedness_status",
                ),
                opponents=opponent_rows,
                longest_observed_moves=_longest(
                    player_decisions, MAX_LONGEST_PLAYER_MOVES
                ),
            )
        )

    pair_ids = {
        tuple(sorted((game.white_player_id, game.black_player_id)))
        for game in ordered_games
    }
    global_statistics = GlobalMoveTimeStatistics(
        source_bundle_count=source_bundle_count,
        target_lineage_occurrence_count=target_lineage_occurrence_count,
        parsed_target_lineage_occurrence_count=parsed_target_lineage_occurrence_count,
        game_count=len(ordered_games),
        decision_count=len(ordered_decisions),
        distinct_player_count=len(games_by_player),
        unordered_pair_count=len(pair_ids),
        utc_day_count=len({game.utc_day for game in ordered_games}),
        statistics=_aggregate(ordered_decisions),
        by_color=_grouped(ordered_decisions, ("white", "black"), "player_color"),
        by_phase=_grouped(
            ordered_decisions,
            ("opening", "middlegame", "endgame"),
            "position_phase",
        ),
        by_forcedness=_grouped(
            ordered_decisions,
            ("forced-single-legal-move", "nonforced"),
            "forcedness_status",
        ),
        longest_observed_moves=_longest(
            ordered_decisions, MAX_LONGEST_GLOBAL_MOVES
        ),
    )
    if (
        sum(item.game_count for item in players) != 2 * len(ordered_games)
        or sum(item.statistics.decision_count for item in players)
        != len(ordered_decisions)
    ):
        raise PlayerMoveTimeStatisticsError("player move-time totals do not conserve")
    return PlayerMoveTimeStatisticsSummary(
        source_plan_v2_id=source_plan_v2_id,
        global_statistics=global_statistics,
        players=tuple(players),
    )


def _read_exact_pgn_member(path: Path, expected_sha256: str) -> bytes:
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
    ):
        raise PlayerMoveTimeStatisticsError("PGN member path or hash is invalid")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or not (
            1 <= before.st_size <= clock_evidence.MAX_CLOCK_SOURCE_BYTES
        ):
            raise PlayerMoveTimeStatisticsError("PGN member is not a bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size
        digest = hashlib.sha256()
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                raise PlayerMoveTimeStatisticsError("PGN member ended early")
            chunks.append(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        if (
            os.read(descriptor, 1)
            or before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_mode != after.st_mode
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or digest.hexdigest() != expected_sha256
        ):
            raise PlayerMoveTimeStatisticsError("PGN member changed or mismatched")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _clock_game_signature(value: clock_evidence.GameClockEvidence) -> str:
    return canonical_json(
        {
            "black_name": value.black_name.casefold(),
            "moves": [item._content_mapping() for item in value.moves],
            "source_game_id": value.source_game_id,
            "time_control": value.time_control._content_mapping(),
            "white_name": value.white_name.casefold(),
        }
    )


def _build_decisions(
    game: _GameContext,
    source: clock_evidence.GameClockEvidence,
    legal_count_cache: dict[str, int],
) -> tuple[_DecisionTiming, ...]:
    positions = replay_uci_positions(
        tuple(item.uci for item in source.moves),
        match_id=game.source_game_id,
    )
    output: list[_DecisionTiming] = []
    for move, position in zip(source.moves, positions[:-1], strict=True):
        legal_count = legal_count_cache.get(position.replay_state_id)
        if legal_count is None:
            legal_count = len(legal_uci_moves(position))
            legal_count_cache[position.replay_state_id] = legal_count
        player = game.white_player_id if move.mover == "white" else game.black_player_id
        opponent = game.black_player_id if move.mover == "white" else game.white_player_id
        output.append(
            _DecisionTiming(
                source_game_id=game.source_game_id,
                event_start_utc=game.event_start_utc,
                player_id=player,
                opponent_id=opponent,
                player_color=move.mover,
                ply=move.ply,
                move_number=move.move_number,
                played_move_san=move.san,
                played_move_uci=move.uci,
                position_phase=move.phase,
                forcedness_status=(
                    "forced-single-legal-move" if legal_count == 1 else "nonforced"
                ),
                legal_move_count=legal_count,
                decision_start_clock_ms=move.previous_clock_remaining_ms,
                clock_remaining_after_move_ms=move.clock_remaining_ms,
                elapsed_move_ms=move.elapsed_move_ms,
                elapsed_status=move.elapsed_status,
            )
        )
    return tuple(output)


def _prepare_player_move_time_corpus_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
) -> _PreparedPlayerMoveTimeCorpus:
    """Replay the complete target timing corpus once for trusted local consumers."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise PlayerMoveTimeStatisticsError("source_plan must be exact V2 plan")
    try:
        initial_generation = source_v2._snapshot_manifest_and_generations(manifest_path)
        manifest = load_cohort_manifest(manifest_path)
        prepared = board_chunk._prepare_board_structure_chunk_replay_v2_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=board_chunk.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
        fresh_plan = prepared.source_plan
        source_plan_v2_id = semantic_id(
            fresh_plan.contract_version,
            fresh_plan._unchecked_content_mapping(),
        )
        ordered_target_ids = tuple(
            source_game_id
            for chunk in fresh_plan.chunks
            for source_game_id in chunk.standard_chunk_receipt.member_source_game_ids
        )
        standard = fresh_plan.source_universe.chronological_standard_universe
        target_receipts = {
            item.source_game_id: item
            for item in standard.games
            if item.board_structure_population_status == "admitted"
        }
        if (
            len(ordered_target_ids) != len(set(ordered_target_ids))
            or set(target_receipts) != set(ordered_target_ids)
        ):
            raise PlayerMoveTimeStatisticsError("target order differs from source plan")
        target_receipts = {
            source_game_id: target_receipts[source_game_id]
            for source_game_id in ordered_target_ids
        }
        target_games = {
            source_game_id: prepared.replayable_games_by_source_game_id[source_game_id]
            for source_game_id in ordered_target_ids
        }
        target_by_url = {game.canonical_game_url: game for game in target_games.values()}
        if len(target_by_url) != len(target_games):
            raise PlayerMoveTimeStatisticsError("target canonical URLs are not unique")

        bundle_receipts = {item.source_bundle_id: item for item in standard.bundles}
        if len(bundle_receipts) != len(standard.bundles):
            raise PlayerMoveTimeStatisticsError("source bundles are repeated")
        manifest_sources = tuple(
            sorted(
                (
                    (
                        player.username,
                        player.store_path,
                        source,
                    )
                    for player in manifest.players
                    for source in player.sources
                ),
                key=lambda item: (
                    item[0],
                    item[2].year,
                    item[2].month,
                    item[2].bundle_id,
                ),
            )
        )
        if {source.bundle_id for _, _, source in manifest_sources} != set(bundle_receipts):
            raise PlayerMoveTimeStatisticsError("manifest and source-plan bundles differ")

        observed: dict[
            str, list[tuple[str, clock_evidence.GameClockEvidence]]
        ] = defaultdict(list)
        for username, store_path, source in manifest_sources:
            receipt = bundle_receipts[source.bundle_id]
            if (
                receipt.cohort_player_id != username
                or receipt.pgn_acquisition_id != source.pgn_acquisition_id
                or receipt.pgn_content_sha256 != source.pgn_content_hash
            ):
                raise PlayerMoveTimeStatisticsError("manifest bundle provenance differs")
            raw_path = (
                store_path.parent
                / f"{store_path.name}.evidence"
                / "raw"
                / "sha256"
                / source.pgn_content_hash[:2]
                / f"{source.pgn_content_hash}.bin"
            )
            raw = _read_exact_pgn_member(raw_path, source.pgn_content_hash)
            text = raw.decode("utf-8-sig")
            records = clock_evidence._clock_records(text)
            if len(records) != receipt.pgn_raw_game_count:
                raise PlayerMoveTimeStatisticsError("PGN raw game count differs")
            seen_in_bundle: set[str] = set()
            for game_number, (headers, movetext) in enumerate(records, start=1):
                link = tactical_pgn._sanitize_chesscom_link(headers.get("Link", ""))
                target = target_by_url.get(link)
                if target is None:
                    continue
                if target.source_game_id in seen_in_bundle:
                    raise PlayerMoveTimeStatisticsError("target repeats inside a bundle")
                seen_in_bundle.add(target.source_game_id)
                clock_game = clock_evidence._build_game(
                    game_number=game_number,
                    headers=headers,
                    movetext=movetext,
                    uci_game=target.uci_game,
                    policy=clock_evidence.DEFAULT_CLOCK_EVIDENCE_POLICY,
                )
                if (
                    clock_game.source_game_id != target.source_game_id
                    or clock_game.white_name.casefold() != target.white_username.casefold()
                    or clock_game.black_name.casefold() != target.black_username.casefold()
                    or clock_game.time_control.raw != target.time_control
                ):
                    raise PlayerMoveTimeStatisticsError("target clock facts differ")
                observed[target.source_game_id].append(
                    (receipt.bundle_receipt_id, clock_game)
                )

        if set(observed) != set(target_games):
            raise PlayerMoveTimeStatisticsError("target PGN timing coverage is incomplete")
        contexts: list[_GameContext] = []
        decisions: list[_DecisionTiming] = []
        parsed_occurrences = 0
        legal_count_cache: dict[str, int] = {}
        for source_game_id in ordered_target_ids:
            receipt = target_receipts[source_game_id]
            acquisitions = sorted(observed[source_game_id], key=lambda item: item[0])
            actual_bundle_ids = tuple(item[0] for item in acquisitions)
            if (
                actual_bundle_ids != receipt.supporting_bundle_receipt_ids
                or len(actual_bundle_ids) != len(receipt.lineage_receipt_ids)
                or (
                    len(acquisitions) > 1
                    and len({_clock_game_signature(item[1]) for item in acquisitions})
                    != 1
                )
            ):
                raise PlayerMoveTimeStatisticsError(
                    "duplicate target timing lineages conflict or are incomplete"
                )
            parsed_occurrences += len(acquisitions)
            raw_game = target_games[source_game_id]
            context = _GameContext(
                source_game_id=source_game_id,
                event_start_utc=raw_game.start_time_utc,
                utc_day=raw_game.start_time_utc.date().isoformat(),
                white_player_id=raw_game.white_username.casefold(),
                black_player_id=raw_game.black_username.casefold(),
                ply_count=len(raw_game.uci_game.moves),
            )
            contexts.append(context)
            decisions.extend(
                _build_decisions(context, acquisitions[0][1], legal_count_cache)
            )

        final_generation = source_v2._snapshot_manifest_and_generations(manifest_path)
        if (
            initial_generation.manifest_bytes != final_generation.manifest_bytes
            or initial_generation.generation_rows != final_generation.generation_rows
        ):
            raise PlayerMoveTimeStatisticsError("source generation changed during build")
        target_lineages = sum(
            len(item.lineage_receipt_ids) for item in target_receipts.values()
        )
        return _PreparedPlayerMoveTimeCorpus(
            board_replay=prepared,
            source_plan_v2_id=source_plan_v2_id,
            source_bundle_count=len(bundle_receipts),
            target_lineage_occurrence_count=target_lineages,
            parsed_target_lineage_occurrence_count=parsed_occurrences,
            games=tuple(contexts),
            decisions=tuple(decisions),
            source_games=tuple(
                target_games[source_game_id] for source_game_id in ordered_target_ids
            ),
        )
    except PlayerMoveTimeStatisticsError:
        raise
    except (
        AttributeError,
        CohortError,
        DomainValidationError,
        KeyError,
        OSError,
        TypeError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        raise PlayerMoveTimeStatisticsError(
            "complete player move-time statistics build failed"
        ) from exc


def build_player_move_time_statistics_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
) -> PlayerMoveTimeStatisticsSummary:
    """Build the complete target move-time summary without engine or writes."""

    prepared = _prepare_player_move_time_corpus_from_file(
        manifest_path,
        source_plan=source_plan,
    )
    return _summarize_player_move_times(
        prepared.games,
        prepared.decisions,
        source_plan_v2_id=prepared.source_plan_v2_id,
        source_bundle_count=prepared.source_bundle_count,
        target_lineage_occurrence_count=prepared.target_lineage_occurrence_count,
        parsed_target_lineage_occurrence_count=(
            prepared.parsed_target_lineage_occurrence_count
        ),
    )


def render_player_move_time_statistics_for_display(
    value: PlayerMoveTimeStatisticsSummary,
) -> str:
    """Return deterministic display JSON without a publication claim."""

    if type(value) is not PlayerMoveTimeStatisticsSummary:
        raise PlayerMoveTimeStatisticsError("move-time summary has invalid type")
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "GlobalMoveTimeStatistics",
    "LongestObservedMove",
    "MoveTimeAggregate",
    "OpponentMoveTimeStatistics",
    "PlayerMoveTimeStatistics",
    "PlayerMoveTimeStatisticsError",
    "PlayerMoveTimeStatisticsSummary",
    "build_player_move_time_statistics_from_file",
    "render_player_move_time_statistics_for_display",
]
