from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
from statistics import mean, median
from typing import Any, Iterable, Sequence

from .models import GameAnalysis, MoveAnalysis, MoveEvaluation


SCREEN_CLASSIFICATIONS = (
    "best-or-near-best",
    "good",
    "inaccuracy",
    "mistake",
    "blunder",
    "missed-mate",
    "mate-allowed",
)
SCREEN_BREAKDOWN_AXES = (
    "phase",
    "color",
    "opening",
    "time_control",
    "clock_pressure",
)
SCREEN_COMPARISON_AXES = (
    "phase",
    "player_color",
    "opening",
    "time_control",
    "clock_pressure",
    "opponent",
)


def _ppm(numerator: float, denominator: int) -> int | None:
    if denominator == 0:
        return None
    return round(numerator * 1_000_000 / denominator)


def _hhi_ppm(counts: Iterable[int], denominator: int) -> int | None:
    if denominator == 0:
        return None
    return round(
        sum((count / denominator) ** 2 for count in counts) * 1_000_000
    )


def _percentile(values: Sequence[int], quantile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return ordered[index]


def _player_result(game: GameAnalysis, player: str) -> str:
    is_white = game.white.casefold() == player
    if game.result == "1/2-1/2":
        return "draw"
    if game.result == "1-0":
        return "win" if is_white else "loss"
    if game.result == "0-1":
        return "loss" if is_white else "win"
    return "unknown"


def _opening(game: GameAnalysis) -> str:
    resolution = game.opening_resolution
    if resolution is None:
        label = game.opening or game.eco
        return "unresolved" if label is None else f"header-only: {label}"
    if resolution.status == "resolved":
        return f"{resolution.eco} · {resolution.name}"
    return resolution.status


def _opening_status(game: GameAnalysis) -> str:
    return (
        "not-resolved"
        if game.opening_resolution is None
        else game.opening_resolution.status
    )


def _opening_header_status(game: GameAnalysis) -> str:
    return (
        "not-compared"
        if game.opening_resolution is None
        else game.opening_resolution.header_status
    )


def _move_rows(game: GameAnalysis, player: str) -> list[MoveAnalysis]:
    color = "white" if game.white.casefold() == player else "black"
    return [move for move in game.moves if move.color == color]


def _engine_rows(game: GameAnalysis, player: str):
    color = "white" if game.white.casefold() == player else "black"
    return [
        moment
        for moment in game.engine_moments
        if game.moves[moment.ply - 1].color == color
    ]


def _screen_rows(game: GameAnalysis, player: str) -> list[MoveEvaluation]:
    color = "white" if game.white.casefold() == player else "black"
    return [row for row in game.move_evaluations if row.color == color]


def _timing(rows: Iterable[MoveAnalysis]) -> dict[str, Any]:
    timed = [row for row in rows if row.think_time_ms is not None]
    values = [int(row.think_time_ms) for row in timed if row.think_time_ms is not None]
    longest = sorted(timed, key=lambda row: (row.think_time_ms or 0, row.ply), reverse=True)[:5]
    return {
        "mean_think_time_ms": None if not values else round(mean(values)),
        "median_think_time_ms": None if not values else round(median(values)),
        "p95_think_time_ms": _percentile(values, 0.95),
        "recorded_move_count": len(values),
        "longest_moves": [
            {
                "phase": row.phase,
                "ply": row.ply,
                "san": row.san,
                "think_time_ms": row.think_time_ms,
            }
            for row in longest
        ],
    }


def _engine_summary(rows) -> dict[str, Any]:
    classifications = Counter(row.classification for row in rows)
    losses = [row.loss_cp for row in rows if row.loss_cp is not None]
    return {
        "classification_counts": dict(sorted(classifications.items())),
        "mean_loss_cp": None if not losses else round(mean(losses)),
        "median_loss_cp": None if not losses else round(median(losses)),
        "selected_moment_count": len(rows),
        "scope": "selected-deep-moments-only",
    }


def _screening_summary(rows: Iterable[MoveEvaluation]) -> dict[str, Any]:
    values = tuple(rows)
    losses = [row.loss_cp for row in values if row.loss_cp is not None]
    classifications = Counter(row.classification for row in values)
    reasons = Counter(reason for row in values for reason in row.selection_reasons)
    return {
        "classification_counts": dict(sorted(classifications.items())),
        "deep_analysis_retained_count": sum(
            row.deep_analysis_retained for row in values
        ),
        "mate_state_move_count": sum(
            row.mate_before is not None or row.mate_after is not None
            for row in values
        ),
        "maximum_loss_cp": None if not losses else max(losses),
        "mean_loss_cp": None if not losses else round(mean(losses)),
        "median_loss_cp": None if not losses else round(median(losses)),
        "ordinary_loss_not_applicable_count": len(values) - len(losses),
        "ordinary_loss_observed_count": len(losses),
        "p95_loss_cp": _percentile(losses, 0.95),
        "screened_move_count": len(values),
        "selection_reason_counts": dict(sorted(reasons.items())),
        "scope": "all-moves-with-v3-screen-timeline",
    }


@dataclass(slots=True)
class _ScreenAccumulator:
    move_count: int = 0
    screened_move_count: int = 0
    mate_state_move_count: int = 0
    deep_analysis_retained_count: int = 0
    loss_values: list[int] = field(default_factory=list)
    classifications: Counter[str] = field(default_factory=Counter)
    selection_reasons: Counter[str] = field(default_factory=Counter)

    def add(self, evaluation: MoveEvaluation | None) -> None:
        self.move_count += 1
        if evaluation is None:
            return
        self.screened_move_count += 1
        self.classifications[evaluation.classification] += 1
        self.selection_reasons.update(evaluation.selection_reasons)
        self.deep_analysis_retained_count += evaluation.deep_analysis_retained
        self.mate_state_move_count += (
            evaluation.mate_before is not None
            or evaluation.mate_after is not None
        )
        if evaluation.loss_cp is not None:
            self.loss_values.append(evaluation.loss_cp)

    def to_mapping(self, label: str) -> dict[str, Any]:
        ordinary_count = len(self.loss_values)
        classification_counts = {
            name: self.classifications[name] for name in SCREEN_CLASSIFICATIONS
        }
        return {
            "classification_counts": classification_counts,
            "classification_rates_ppm": {
                name: _ppm(count, self.screened_move_count)
                for name, count in classification_counts.items()
            },
            "deep_analysis_retained_count": self.deep_analysis_retained_count,
            "deep_analysis_retained_rate_ppm": _ppm(
                self.deep_analysis_retained_count,
                self.screened_move_count,
            ),
            "label": label,
            "loss_sum_cp": sum(self.loss_values),
            "mate_state_move_count": self.mate_state_move_count,
            "mate_state_rate_ppm": _ppm(
                self.mate_state_move_count,
                self.screened_move_count,
            ),
            "maximum_loss_cp": (
                None if not self.loss_values else max(self.loss_values)
            ),
            "mean_loss_cp": (
                None if not self.loss_values else round(mean(self.loss_values))
            ),
            "median_loss_cp": (
                None if not self.loss_values else round(median(self.loss_values))
            ),
            "move_count": self.move_count,
            "ordinary_loss_not_applicable_count": (
                self.screened_move_count - ordinary_count
            ),
            "ordinary_loss_observation_rate_ppm": _ppm(
                ordinary_count,
                self.screened_move_count,
            ),
            "ordinary_loss_observed_count": ordinary_count,
            "p95_loss_cp": _percentile(self.loss_values, 0.95),
            "screened_move_count": self.screened_move_count,
            "screening_coverage_ppm": _ppm(
                self.screened_move_count,
                self.move_count,
            ),
            "selection_reason_counts": dict(sorted(self.selection_reasons.items())),
            "selection_reason_rates_ppm": {
                reason: _ppm(count, self.screened_move_count)
                for reason, count in sorted(self.selection_reasons.items())
            },
            "unscreened_move_count": self.move_count - self.screened_move_count,
        }


def _simple_base_time_ms(value: str) -> int | None:
    text = value.strip()
    if not text or text == "-" or ":" in text or "/" in text:
        return None
    base, separator, increment = text.partition("+")
    if not base or (separator and (not increment or "+" in increment)):
        return None
    try:
        seconds = float(base)
        increment_seconds = float(increment) if separator else 0.0
    except ValueError:
        return None
    if (
        not isfinite(seconds)
        or seconds <= 0
        or not isfinite(increment_seconds)
        or increment_seconds < 0
    ):
        return None
    milliseconds = seconds * 1_000
    if not isfinite(milliseconds):
        return None
    return round(milliseconds)


def _clock_pressure(game: GameAnalysis, move: MoveAnalysis) -> str:
    base_ms = _simple_base_time_ms(game.time_control)
    remaining_ms = move.clock_remaining_ms
    if base_ms is None or remaining_ms is None or remaining_ms < 0:
        return "unavailable"
    share_ppm = round(remaining_ms * 1_000_000 / base_ms)
    if share_ppm <= 100_000:
        return "critical"
    if share_ppm <= 250_000:
        return "low"
    if share_ppm <= 500_000:
        return "medium"
    return "high"


def _screening_breakdowns(
    games: Sequence[GameAnalysis],
    *,
    player: str | None = None,
) -> dict[str, Any]:
    grouped: dict[str, dict[str, _ScreenAccumulator]] = {
        axis: {} for axis in SCREEN_BREAKDOWN_AXES
    }
    total_moves = total_screened = total_ordinary = 0
    for game in games:
        if player is not None:
            if game.white.casefold() == player:
                player_color = "white"
            elif game.black.casefold() == player:
                player_color = "black"
            else:
                raise ValueError("player breakdown received an unrelated game")
        else:
            player_color = None
        evaluations = {row.ply: row for row in game.move_evaluations}
        if len(evaluations) != len(game.move_evaluations):
            raise ValueError("move evaluation timeline repeats a ply")
        for move in game.moves:
            if player_color is not None and move.color != player_color:
                continue
            evaluation = evaluations.get(move.ply)
            labels = {
                "phase": move.phase,
                "color": move.color,
                "opening": _opening(game),
                "time_control": game.time_control.strip() or "unavailable",
                "clock_pressure": _clock_pressure(game, move),
            }
            for axis, label in labels.items():
                grouped[axis].setdefault(label, _ScreenAccumulator()).add(
                    evaluation
                )
            total_moves += 1
            if evaluation is not None:
                total_screened += 1
                total_ordinary += evaluation.loss_cp is not None

    axes = {
        axis: [
            accumulator.to_mapping(label)
            for label, accumulator in sorted(groups.items())
        ]
        for axis, groups in grouped.items()
    }
    for axis, rows in axes.items():
        if (
            sum(row["move_count"] for row in rows) != total_moves
            or sum(row["screened_move_count"] for row in rows) != total_screened
            or sum(row["ordinary_loss_observed_count"] for row in rows)
            != total_ordinary
        ):
            raise ValueError(f"{axis} screening breakdown does not conserve totals")
    return {
        "axes": axes,
        "clock_pressure_policy": {
            "critical_max_initial_time_share_ppm": 100_000,
            "low_max_initial_time_share_ppm": 250_000,
            "medium_max_initial_time_share_ppm": 500_000,
            "reference": "recorded-clock-remaining-divided-by-simple-initial-base-time",
            "unsupported_or_missing_status": "unavailable",
        },
        "conservation": {
            "all_axes_conserve_move_screening_and_ordinary_loss_counts": True,
            "move_count": total_moves,
            "ordinary_loss_observed_count": total_ordinary,
            "screened_move_count": total_screened,
        },
        "scope": "retrospective-descriptive-move-groups-v1",
    }


def _rate_delta_ppm(
    left_numerator: int,
    left_denominator: int,
    right_numerator: int,
    right_denominator: int,
) -> int | None:
    if left_denominator == 0 or right_denominator == 0:
        return None
    return round(
        (
            Fraction(left_numerator, left_denominator)
            - Fraction(right_numerator, right_denominator)
        )
        * 1_000_000
    )


@dataclass(slots=True)
class _PairedGameLosses:
    player_loss_sum_cp: int = 0
    player_observation_count: int = 0
    opponent_loss_sum_cp: int = 0
    opponent_observation_count: int = 0

    def add(self, *, player_move: bool, evaluation: MoveEvaluation | None) -> None:
        if evaluation is None or evaluation.loss_cp is None:
            return
        if player_move:
            self.player_loss_sum_cp += evaluation.loss_cp
            self.player_observation_count += 1
        else:
            self.opponent_loss_sum_cp += evaluation.loss_cp
            self.opponent_observation_count += 1

    @property
    def is_paired(self) -> bool:
        return (
            self.player_observation_count > 0
            and self.opponent_observation_count > 0
        )


@dataclass(slots=True)
class _ComparisonAccumulator:
    game_ids: set[str] = field(default_factory=set)
    player: _ScreenAccumulator = field(default_factory=_ScreenAccumulator)
    opponent: _ScreenAccumulator = field(default_factory=_ScreenAccumulator)
    per_game_losses: dict[str, _PairedGameLosses] = field(default_factory=dict)

    def add(
        self,
        game_id: str,
        *,
        player_move: bool,
        evaluation: MoveEvaluation | None,
    ) -> None:
        self.game_ids.add(game_id)
        accumulator = self.player if player_move else self.opponent
        accumulator.add(evaluation)
        self.per_game_losses.setdefault(game_id, _PairedGameLosses()).add(
            player_move=player_move,
            evaluation=evaluation,
        )

    def to_mapping(self, label: str) -> dict[str, Any]:
        player = self.player.to_mapping("player")
        opponent = self.opponent.to_mapping("opponent")
        paired = tuple(
            value for value in self.per_game_losses.values() if value.is_paired
        )
        player_loss_sum = sum(value.player_loss_sum_cp for value in paired)
        player_count = sum(value.player_observation_count for value in paired)
        opponent_loss_sum = sum(value.opponent_loss_sum_cp for value in paired)
        opponent_count = sum(value.opponent_observation_count for value in paired)
        if paired:
            player_mean = Fraction(player_loss_sum, player_count)
            opponent_mean = Fraction(opponent_loss_sum, opponent_count)
            paired_delta = round(player_mean - opponent_mean)
        else:
            paired_delta = None
        if self.player.loss_values and self.opponent.loss_values:
            ordinary_delta = round(
                Fraction(sum(self.player.loss_values), len(self.player.loss_values))
                - Fraction(
                    sum(self.opponent.loss_values),
                    len(self.opponent.loss_values),
                )
            )
        else:
            ordinary_delta = None
        return {
            "classification_rate_deltas_ppm": {
                name: _rate_delta_ppm(
                    self.player.classifications[name],
                    self.player.screened_move_count,
                    self.opponent.classifications[name],
                    self.opponent.screened_move_count,
                )
                for name in SCREEN_CLASSIFICATIONS
            },
            "deep_analysis_retained_rate_delta_ppm": _rate_delta_ppm(
                self.player.deep_analysis_retained_count,
                self.player.screened_move_count,
                self.opponent.deep_analysis_retained_count,
                self.opponent.screened_move_count,
            ),
            "game_count": len(self.game_ids),
            "label": label,
            "mate_state_rate_delta_ppm": _rate_delta_ppm(
                self.player.mate_state_move_count,
                self.player.screened_move_count,
                self.opponent.mate_state_move_count,
                self.opponent.screened_move_count,
            ),
            "opponent": opponent,
            "all_observed_pooled_mean_loss_delta_cp": ordinary_delta,
            "ordinary_loss_observation_rate_delta_ppm": _rate_delta_ppm(
                len(self.player.loss_values),
                self.player.screened_move_count,
                len(self.opponent.loss_values),
                self.opponent.screened_move_count,
            ),
            "ordinary_loss_paired_game_count": len(paired),
            "ordinary_loss_unpaired_game_count": len(self.game_ids) - len(paired),
            "paired_subset_opponent_loss_sum_cp": opponent_loss_sum,
            "paired_subset_opponent_observation_count": opponent_count,
            "paired_subset_player_loss_sum_cp": player_loss_sum,
            "paired_subset_player_observation_count": player_count,
            "paired_subset_pooled_mean_loss_delta_cp": paired_delta,
            "player": player,
            "screening_coverage_delta_ppm": _rate_delta_ppm(
                self.player.screened_move_count,
                self.player.move_count,
                self.opponent.screened_move_count,
                self.opponent.move_count,
            ),
        }


def _screening_comparisons(
    games: Sequence[GameAnalysis],
    *,
    player: str,
) -> dict[str, Any]:
    overall = _ComparisonAccumulator()
    grouped: dict[str, dict[str, _ComparisonAccumulator]] = {
        axis: {} for axis in SCREEN_COMPARISON_AXES
    }
    for game in games:
        if game.white.casefold() == player:
            player_color = "white"
            opponent = game.black.casefold()
        elif game.black.casefold() == player:
            player_color = "black"
            opponent = game.white.casefold()
        else:
            raise ValueError("player comparison received an unrelated game")
        evaluations = {row.ply: row for row in game.move_evaluations}
        if len(evaluations) != len(game.move_evaluations):
            raise ValueError("move evaluation timeline repeats a ply")
        opening = _opening(game)
        time_control = game.time_control.strip() or "unavailable"
        for move in game.moves:
            evaluation = evaluations.get(move.ply)
            player_move = move.color == player_color
            overall.add(
                game.game_id,
                player_move=player_move,
                evaluation=evaluation,
            )
            labels = {
                "phase": move.phase,
                "player_color": player_color,
                "opening": opening,
                "time_control": time_control,
                "clock_pressure": _clock_pressure(game, move),
                "opponent": opponent,
            }
            for axis, label in labels.items():
                grouped[axis].setdefault(label, _ComparisonAccumulator()).add(
                    game.game_id,
                    player_move=player_move,
                    evaluation=evaluation,
                )

    axes = {
        axis: [
            accumulator.to_mapping(label)
            for label, accumulator in sorted(groups.items())
        ]
        for axis, groups in grouped.items()
    }
    expected = {
        "opponent_move_count": overall.opponent.move_count,
        "opponent_ordinary_loss_observed_count": len(
            overall.opponent.loss_values
        ),
        "opponent_screened_move_count": overall.opponent.screened_move_count,
        "player_move_count": overall.player.move_count,
        "player_ordinary_loss_observed_count": len(overall.player.loss_values),
        "player_screened_move_count": overall.player.screened_move_count,
    }
    for axis, rows in axes.items():
        observed = {
            "opponent_move_count": sum(
                row["opponent"]["move_count"] for row in rows
            ),
            "opponent_ordinary_loss_observed_count": sum(
                row["opponent"]["ordinary_loss_observed_count"] for row in rows
            ),
            "opponent_screened_move_count": sum(
                row["opponent"]["screened_move_count"] for row in rows
            ),
            "player_move_count": sum(row["player"]["move_count"] for row in rows),
            "player_ordinary_loss_observed_count": sum(
                row["player"]["ordinary_loss_observed_count"] for row in rows
            ),
            "player_screened_move_count": sum(
                row["player"]["screened_move_count"] for row in rows
            ),
        }
        if observed != expected:
            raise ValueError(f"{axis} screening comparison does not conserve totals")
    return {
        "axes": axes,
        "classification_rate_delta_interpretation": (
            "positive-means-the-named-player-had-a-higher-rate-of-the-"
            "specific-classification"
        ),
        "conservation": {
            "all_axes_conserve_both_sides": True,
            "comparison_game_count": len(overall.game_ids),
            "input_game_count": len(games),
            "zero_move_game_count": len(games) - len(overall.game_ids),
            **expected,
        },
        "delta_direction": "player-minus-opponent",
        "non_additive_counts": [
            "game_count_across_phase",
            "game_count_across_clock_pressure",
            "ordinary_loss_paired_game_count_across_any_axis",
        ],
        "ordinary_loss_delta_interpretation": (
            "positive-means-the-named-player-lost-more-centipawns"
        ),
        "ordinary_loss_pairing": (
            "same-game-and-axis-label-with-at-least-one-ordinary-loss-"
            "observation-for-each-side"
        ),
        "overall": overall.to_mapping("all"),
        "scope": "same-game-retrospective-descriptive-comparisons-v1",
    }


def _head_to_head(games: Sequence[GameAnalysis], player: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[GameAnalysis]] = defaultdict(list)
    for game in games:
        opponent = game.black if game.white.casefold() == player else game.white
        grouped[opponent.casefold()].append(game)
    output = []
    for opponent, rows in sorted(grouped.items()):
        outcomes = Counter(_player_result(game, player) for game in rows)
        score = outcomes["win"] + outcomes["draw"] / 2
        completed = outcomes["win"] + outcomes["draw"] + outcomes["loss"]
        output.append(
            {
                "draws": outcomes["draw"],
                "games": len(rows),
                "losses": outcomes["loss"],
                "opponent": opponent,
                "score_rate_ppm": _ppm(score, completed),
                "wins": outcomes["win"],
            }
        )
    return output


def _player_summary(games: Sequence[GameAnalysis], player: str) -> dict[str, Any]:
    outcomes = Counter(_player_result(game, player) for game in games)
    moves = [row for game in games for row in _move_rows(game, player)]
    moments = [row for game in games for row in _engine_rows(game, player)]
    evaluations = [row for game in games for row in _screen_rows(game, player)]
    tags = Counter(tag for row in moves for tag in row.tags)
    phases = Counter(row.phase for row in moves)
    openings = Counter(_opening(game) for game in games)
    opening_statuses = Counter(_opening_status(game) for game in games)
    opening_header_statuses = Counter(_opening_header_status(game) for game in games)
    opponents = {
        (game.black if game.white.casefold() == player else game.white).casefold()
        for game in games
    }
    score = outcomes["win"] + outcomes["draw"] / 2
    completed = outcomes["win"] + outcomes["draw"] + outcomes["loss"]
    return {
        "black_games": sum(game.black.casefold() == player for game in games),
        "distinct_opponents": len(opponents),
        "draws": outcomes["draw"],
        "engine": _engine_summary(moments),
        "games": len(games),
        "head_to_head": _head_to_head(games, player),
        "losses": outcomes["loss"],
        "mechanical_tag_counts": dict(sorted(tags.items())),
        "opening_counts": dict(sorted(openings.items())),
        "opening_header_status_counts": dict(sorted(opening_header_statuses.items())),
        "opening_resolution_counts": dict(sorted(opening_statuses.items())),
        "phase_move_counts": dict(sorted(phases.items())),
        "player": player,
        "score_rate_ppm": _ppm(score, completed),
        "screening": _screening_summary(evaluations),
        "screening_breakdowns": _screening_breakdowns(games, player=player),
        "screening_comparisons": _screening_comparisons(games, player=player),
        "screening_game_coverage": {
            "complete": sum(game.engine_timeline_complete for game in games),
            "unavailable_or_refresh_required": sum(
                not game.engine_timeline_complete for game in games
            ),
        },
        "timing": _timing(moves),
        "unknown_results": outcomes["unknown"],
        "white_games": sum(game.white.casefold() == player for game in games),
        "wins": outcomes["win"],
    }


def summarize_corpus(analyses: Iterable[GameAnalysis]) -> dict[str, Any]:
    games = tuple(sorted(analyses, key=lambda item: item.game_id))
    if not games:
        return {
            "schema": "clean-chess-corpus-summary-v4",
            "claim_boundary": {
                "descriptive_only": True,
                "effective_sample_size_estimated": False,
                "independence_assumed": False,
                "paired_comparisons_are_predictive_features": False,
                "paired_comparisons_use_game_outcome": False,
                "predictive_or_causal_claim": False,
            },
            "global": {
                "games": 0,
                "players": 0,
                "screening": _screening_summary(()),
                "screening_breakdowns": _screening_breakdowns(()),
            },
            "players": [],
        }
    if len({game.game_id for game in games}) != len(games):
        raise ValueError("corpus repeats a game ID")

    by_player: dict[str, list[GameAnalysis]] = defaultdict(list)
    pairs: Counter[tuple[str, str]] = Counter()
    player_exposures: Counter[str] = Counter()
    all_moves = []
    all_moments = []
    all_evaluations = []
    for game in games:
        white = game.white.casefold()
        black = game.black.casefold()
        by_player[white].append(game)
        by_player[black].append(game)
        player_exposures.update((white, black))
        pairs[tuple(sorted((white, black)))] += 1
        all_moves.extend(game.moves)
        all_moments.extend(game.engine_moments)
        all_evaluations.extend(game.move_evaluations)

    results = Counter(game.result for game in games)
    tags = Counter(tag for move in all_moves for tag in move.tags)
    openings = Counter(_opening(game) for game in games)
    opening_statuses = Counter(_opening_status(game) for game in games)
    opening_header_statuses = Counter(_opening_header_status(game) for game in games)
    largest_pair, largest_pair_count = max(
        pairs.items(), key=lambda item: (item[1], item[0])
    )
    largest_player, largest_player_count = max(
        player_exposures.items(), key=lambda item: (item[1], item[0])
    )
    known_dates = sorted(game.date for game in games if game.date and "?" not in game.date)
    summary = {
        "schema": "clean-chess-corpus-summary-v4",
        "claim_boundary": {
            "descriptive_only": True,
            "effective_sample_size_estimated": False,
            "independence_assumed": False,
            "paired_comparisons_are_predictive_features": False,
            "paired_comparisons_use_game_outcome": False,
            "predictive_or_causal_claim": False,
        },
        "global": {
            "black_wins": results["0-1"],
            "draws": results["1/2-1/2"],
            "engine": _engine_summary(all_moments),
            "games": len(games),
            "concentration": {
                "largest_pair": list(largest_pair),
                "largest_pair_game_count": largest_pair_count,
                "largest_pair_game_share_ppm": _ppm(largest_pair_count, len(games)),
                "largest_player": largest_player,
                "largest_player_exposure_count": largest_player_count,
                "largest_player_exposure_share_ppm": _ppm(
                    largest_player_count, 2 * len(games)
                ),
                "largest_player_game_share_ppm": _ppm(
                    largest_player_count, len(games)
                ),
                "pair_hhi_ppm": _hhi_ppm(pairs.values(), len(games)),
                "player_exposure_hhi_ppm": _hhi_ppm(
                    player_exposures.values(), 2 * len(games)
                ),
            },
            "date_range": {
                "first": known_dates[0] if known_dates else None,
                "last": known_dates[-1] if known_dates else None,
            },
            "mechanical_tag_counts": dict(sorted(tags.items())),
            "moves": len(all_moves),
            "opening_counts": dict(sorted(openings.items())),
            "opening_header_status_counts": dict(
                sorted(opening_header_statuses.items())
            ),
            "opening_resolution_counts": dict(sorted(opening_statuses.items())),
            "players": len(by_player),
            "screening": _screening_summary(all_evaluations),
            "screening_breakdowns": _screening_breakdowns(games),
            "screening_game_coverage": {
                "complete": sum(game.engine_timeline_complete for game in games),
                "unavailable_or_refresh_required": sum(
                    not game.engine_timeline_complete for game in games
                ),
            },
            "timing": _timing(all_moves),
            "unknown_results": results["*"] + results[""],
            "unordered_pairs": len(pairs),
            "white_wins": results["1-0"],
        },
        "players": [
            _player_summary(rows, player) for player, rows in sorted(by_player.items())
        ],
    }
    return summary
