from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any, Iterable, Sequence

from .models import GameAnalysis, MoveAnalysis, MoveEvaluation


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
            "schema": "clean-chess-corpus-summary-v2",
            "global": {"games": 0, "players": 0},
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
        "schema": "clean-chess-corpus-summary-v2",
        "claim_boundary": {
            "descriptive_only": True,
            "effective_sample_size_estimated": False,
            "independence_assumed": False,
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
