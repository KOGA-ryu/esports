from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import unittest

from probability_lab import board_structure_descriptive_observations as observations
from probability_lab import board_structure_exposure as board
from probability_lab import board_structure_player_statistics as statistics
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab.board_structure_player_statistics import (
    BoardStructurePlayerStatisticsError,
    build_board_structure_player_statistics_from_file,
    render_board_structure_player_statistics_for_display,
)
from probability_lab.canonical import semantic_id
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from test_board_structure_descriptive_observations import _player_game


def _pair_id(first: str, second: str) -> str:
    return semantic_id(
        "chess-unordered-player-pair-v1",
        {"players": sorted((first, second))},
    )


_TEMPLATE = observations.project_board_structure_player_game_descriptive_v1(
    _player_game()
)


def _vector(
    source_game_id: str,
    player_id: str,
    opponent_id: str,
    color: str,
    start: datetime,
    *,
    castling: str,
) -> observations.BoardStructureDescriptivePlayerGameVectorV1:
    measurements = []
    castling_values = {
        "kingside": {"any": 1, "kingside": 1, "queenside": 0},
        "queenside": {"any": 1, "kingside": 0, "queenside": 1},
    }[castling]
    for measurement in _TEMPLATE.measurements:
        category = measurement.metric_code.removeprefix("focal_castling.")
        if category in castling_values:
            numerator = castling_values[category]
            measurement = replace(
                measurement,
                numerator=numerator,
                value_ppm=numerator * 1_000_000,
            )
        measurements.append(measurement)
    return replace(
        _TEMPLATE,
        structural_player_game_id=semantic_id(
            board.PLAYER_GAME_BOARD_STRUCTURE_VERSION,
            {"color": color, "game": source_game_id},
        ),
        source_game_id=source_game_id,
        player_id=player_id,
        opponent_id=opponent_id,
        player_color=color,
        player_manifest_tracked=True,
        opponent_manifest_tracked=True,
        unordered_pair_id=_pair_id(player_id, opponent_id),
        utc_day=start.date().isoformat(),
        event_start_utc=start,
        retrospective_available_after_utc=start + timedelta(minutes=10),
        source_available_at_utc=start + timedelta(minutes=12),
        measurements=tuple(measurements),
    )


def _game(
    source_game_id: str,
    white: str,
    black: str,
    result: str,
    start: datetime,
) -> statistics._GameOutcome:
    return statistics._GameOutcome(
        source_game_id=source_game_id,
        event_start_utc=start,
        utc_day=start.date().isoformat(),
        white_player_id=white,
        black_player_id=black,
        unordered_pair_id=_pair_id(white, black),
        result=result,
    )


def _fixture() -> tuple[
    tuple[statistics._GameOutcome, ...],
    tuple[observations.BoardStructureDescriptivePlayerGameVectorV1, ...],
]:
    base = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    games = (
        _game("game-1", "alpha", "beta", "1-0", base),
        _game("game-2", "beta", "alpha", "1/2-1/2", base + timedelta(days=1)),
        _game("game-3", "alpha", "gamma", "0-1", base + timedelta(days=2)),
    )
    vectors = (
        _vector("game-1", "beta", "alpha", "black", base, castling="queenside"),
        _vector("game-1", "alpha", "beta", "white", base, castling="kingside"),
        _vector(
            "game-2",
            "alpha",
            "beta",
            "black",
            base + timedelta(days=1),
            castling="queenside",
        ),
        _vector(
            "game-2",
            "beta",
            "alpha",
            "white",
            base + timedelta(days=1),
            castling="kingside",
        ),
        _vector(
            "game-3",
            "gamma",
            "alpha",
            "black",
            base + timedelta(days=2),
            castling="queenside",
        ),
        _vector(
            "game-3",
            "alpha",
            "gamma",
            "white",
            base + timedelta(days=2),
            castling="kingside",
        ),
    )
    return games, vectors


def _summary(
    games: tuple[statistics._GameOutcome, ...] | None = None,
    vectors: tuple[observations.BoardStructureDescriptivePlayerGameVectorV1, ...]
    | None = None,
) -> statistics.BoardStructurePlayerStatisticsSummary:
    default_games, default_vectors = _fixture()
    return statistics._summarize_player_statistics(
        games if games is not None else default_games,
        vectors if vectors is not None else default_vectors,
        source_plan_v2_id="synthetic-source-plan-v2",
    )


def _player(summary: statistics.BoardStructurePlayerStatisticsSummary, player_id: str):
    return next(item for item in summary.players if item.player_id == player_id)


def _metric(metrics, code: str):
    return next(item for item in metrics if item.metric_code == code)


class BoardStructurePlayerStatisticsTests(unittest.TestCase):
    def test_global_conservation_and_concentration(self) -> None:
        global_ = _summary().global_statistics
        self.assertEqual((3, 6, 3, 3, 2, 3), (
            global_.game_count,
            global_.player_game_count,
            global_.distinct_player_count,
            global_.distinct_opponent_count,
            global_.unordered_pair_count,
            global_.utc_day_count,
        ))
        self.assertEqual(("alpha", 3, 1_000_000, 500_000), (
            global_.largest_player_id,
            global_.largest_player_game_count,
            global_.largest_player_game_share_ppm,
            global_.largest_player_exposure_share_ppm,
        ))
        self.assertEqual(388_889, global_.player_exposure_hhi_ppm)
        self.assertEqual((2, 666_667, 555_556), (
            global_.largest_pair_game_count,
            global_.largest_pair_game_share_ppm,
            global_.pair_hhi_ppm,
        ))
        self.assertEqual(("alpha", "beta"), global_.largest_pair_player_ids)
        self.assertEqual(39, len(global_.metrics))

    def test_reciprocal_outcome_and_color_algebra(self) -> None:
        global_ = _summary().global_statistics
        self.assertEqual((3, 3), (
            global_.white_player_game_count,
            global_.black_player_game_count,
        ))
        self.assertEqual((1, 1, 1), (
            global_.white_win_game_count,
            global_.draw_game_count,
            global_.black_win_game_count,
        ))
        self.assertEqual((2, 2, 2), (
            global_.player_game_win_count,
            global_.player_game_draw_count,
            global_.player_game_loss_count,
        ))

    def test_metrics_sum_numerators_and_denominators(self) -> None:
        metric = _metric(
            _summary().global_statistics.metrics,
            "binary.own_passed_pawn_present.all.share",
        )
        self.assertEqual((6, 0, 6, 768, 7_813), (
            metric.observed_player_game_count,
            metric.not_applicable_player_game_count,
            metric.numerator_sum,
            metric.denominator_sum,
            metric.aggregate_value_ppm,
        ))
        castling = _metric(_summary().global_statistics.metrics, "focal_castling.kingside")
        self.assertEqual((3, 6, 500_000), (
            castling.numerator_sum,
            castling.denominator_sum,
            castling.aggregate_value_ppm,
        ))

    def test_observed_zero_stays_distinct_from_not_applicable(self) -> None:
        metrics = _summary().global_statistics.metrics
        observed_zero = _metric(metrics, "binary.own_isolated_pawn_present.opening.share")
        missing = _metric(metrics, "binary.own_isolated_pawn_present.endgame.share")
        self.assertEqual(("observed", 0, 384, 0), (
            observed_zero.aggregate_status,
            observed_zero.numerator_sum,
            observed_zero.denominator_sum,
            observed_zero.aggregate_value_ppm,
        ))
        self.assertEqual(("not_applicable", None, 0, None, 0, 6), (
            missing.aggregate_status,
            missing.numerator_sum,
            missing.denominator_sum,
            missing.aggregate_value_ppm,
            missing.observed_player_game_count,
            missing.not_applicable_player_game_count,
        ))

    def test_player_and_head_to_head_conservation(self) -> None:
        alpha = _player(_summary(), "alpha")
        self.assertEqual((3, 2, 1, 1, 1, 1, 500_000), (
            alpha.game_count,
            alpha.white_game_count,
            alpha.black_game_count,
            alpha.win_count,
            alpha.draw_count,
            alpha.loss_count,
            alpha.score_rate_ppm,
        ))
        self.assertEqual((2, 3, "beta", 2, 666_667, 555_556), (
            alpha.distinct_opponent_count,
            alpha.distinct_utc_day_count,
            alpha.largest_opponent_id,
            alpha.largest_opponent_game_count,
            alpha.largest_opponent_game_share_ppm,
            alpha.opponent_hhi_ppm,
        ))
        beta = next(item for item in alpha.head_to_head if item.opponent_id == "beta")
        self.assertEqual((2, 1, 1, 1, 0, 1, 750_000), (
            beta.game_count,
            beta.white_game_count,
            beta.black_game_count,
            beta.draw_count,
            beta.loss_count,
            beta.win_count,
            beta.score_rate_ppm,
        ))

    def test_paired_same_game_differences(self) -> None:
        alpha = _player(_summary(), "alpha")
        kingside = _metric(alpha.metrics, "focal_castling.kingside")
        self.assertEqual((3, 333_333), (
            kingside.paired_player_game_count,
            kingside.mean_player_minus_opponent_ppm,
        ))
        global_kingside = _metric(
            _summary().global_statistics.metrics,
            "focal_castling.kingside",
        )
        self.assertEqual((6, 0), (
            global_kingside.paired_player_game_count,
            global_kingside.mean_player_minus_opponent_ppm,
        ))

    def test_input_order_is_deterministic(self) -> None:
        games, vectors = _fixture()
        forward = _summary(games, vectors)
        reverse = _summary(tuple(reversed(games)), tuple(reversed(vectors)))
        self.assertEqual(forward.to_mapping(), reverse.to_mapping())
        self.assertEqual(
            forward.to_mapping()["display_schema"],
            statistics.BOARD_STRUCTURE_PLAYER_STATISTICS_DISPLAY_SCHEMA,
        )
        self.assertEqual(
            render_board_structure_player_statistics_for_display(forward),
            render_board_structure_player_statistics_for_display(reverse),
        )

    def test_duplicate_or_missing_reciprocal_rows_refuse(self) -> None:
        games, vectors = _fixture()
        with self.assertRaisesRegex(BoardStructurePlayerStatisticsError, "duplicates"):
            _summary(games + (games[0],), vectors)
        with self.assertRaisesRegex(BoardStructurePlayerStatisticsError, "reciprocal|differ"):
            _summary(games, vectors[:-1])
        with self.assertRaisesRegex(BoardStructurePlayerStatisticsError, "duplicate"):
            _summary(games, vectors + (vectors[0],))

    def test_outcome_permutation_does_not_change_board_metrics(self) -> None:
        games, vectors = _fixture()
        permuted = (
            replace(games[0], result="1/2-1/2"),
            replace(games[1], result="1-0"),
            games[2],
        )
        original = _summary(games, vectors)
        changed = _summary(permuted, vectors)
        self.assertNotEqual(
            _player(original, "alpha").win_count,
            _player(changed, "alpha").win_count,
        )
        self.assertEqual(
            [item.to_mapping() for item in original.global_statistics.metrics],
            [item.to_mapping() for item in changed.global_statistics.metrics],
        )
        self.assertEqual(
            [item.to_mapping() for item in _player(original, "alpha").metrics],
            [item.to_mapping() for item in _player(changed, "alpha").metrics],
        )

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_PLAYER_STATS") == "1",
        "real read-only player statistics smoke is opt-in",
    )
    def test_real_complete_corpus_smoke(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        initial_source = source_v2._snapshot_manifest_and_generations(manifest)
        plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
        summary = build_board_structure_player_statistics_from_file(
            manifest,
            source_plan=plan,
        )
        global_ = summary.global_statistics
        self.assertEqual((2_023, 4_046, 39), (
            global_.game_count,
            global_.player_game_count,
            len(global_.metrics),
        ))
        self.assertEqual(4_046, sum(item.game_count for item in summary.players))
        self.assertEqual(
            2_023,
            global_.white_win_game_count
            + global_.draw_game_count
            + global_.black_win_game_count,
        )
        final_source = source_v2._snapshot_manifest_and_generations(manifest)
        self.assertEqual(initial_source.manifest_bytes, final_source.manifest_bytes)
        self.assertEqual(initial_source.generation_rows, final_source.generation_rows)
        top_players = sorted(
            summary.players,
            key=lambda item: (-item.game_count, item.player_id),
        )[:5]
        sample_metric_codes = (
            "binary.own_passed_pawn_present.all.share",
            "material_delta_mean.all",
            "focal_castling.kingside",
        )
        print("REAL_PLAYER_STATS=" + json.dumps({
            "global": {
                "black_win_game_count": global_.black_win_game_count,
                "distinct_player_count": global_.distinct_player_count,
                "draw_game_count": global_.draw_game_count,
                "game_count": global_.game_count,
                "largest_pair_game_count": global_.largest_pair_game_count,
                "largest_pair_game_share_ppm": global_.largest_pair_game_share_ppm,
                "largest_pair_player_ids": global_.largest_pair_player_ids,
                "largest_player_game_count": global_.largest_player_game_count,
                "largest_player_game_share_ppm": global_.largest_player_game_share_ppm,
                "largest_player_id": global_.largest_player_id,
                "pair_hhi_ppm": global_.pair_hhi_ppm,
                "player_exposure_hhi_ppm": global_.player_exposure_hhi_ppm,
                "player_game_count": global_.player_game_count,
                "unordered_pair_count": global_.unordered_pair_count,
                "utc_day_count": global_.utc_day_count,
                "white_win_game_count": global_.white_win_game_count,
            },
            "players": [
                {
                    "draw_count": item.draw_count,
                    "game_count": item.game_count,
                    "loss_count": item.loss_count,
                    "player_id": item.player_id,
                    "score_rate_ppm": item.score_rate_ppm,
                    "sample_metrics": {
                        code: _metric(item.metrics, code).to_mapping()
                        for code in sample_metric_codes
                    },
                    "win_count": item.win_count,
                }
                for item in top_players
            ],
            "source_generation_bundle_count": len(final_source.generation_rows),
            "source_plan_v2_id": summary.source_plan_v2_id,
        }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    unittest.main()
