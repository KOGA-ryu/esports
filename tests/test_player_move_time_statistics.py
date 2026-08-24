from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab import player_move_time_statistics as statistics
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from probability_lab.player_move_time_statistics import (
    PlayerMoveTimeStatisticsError,
    build_player_move_time_statistics_from_file,
    render_player_move_time_statistics_for_display,
)


def _game(
    source_game_id: str,
    white: str,
    black: str,
    start: datetime,
) -> statistics._GameContext:
    return statistics._GameContext(
        source_game_id=source_game_id,
        event_start_utc=start,
        utc_day=start.date().isoformat(),
        white_player_id=white,
        black_player_id=black,
        ply_count=4,
    )


def _decision(
    game: statistics._GameContext,
    ply: int,
    *,
    elapsed_ms: int | None,
    elapsed_status: str,
    start_clock_ms: int | None,
    after_clock_ms: int | None,
    phase: str,
    legal_move_count: int = 20,
) -> statistics._DecisionTiming:
    color = "white" if ply % 2 else "black"
    player = game.white_player_id if color == "white" else game.black_player_id
    opponent = game.black_player_id if color == "white" else game.white_player_id
    return statistics._DecisionTiming(
        source_game_id=game.source_game_id,
        event_start_utc=game.event_start_utc,
        player_id=player,
        opponent_id=opponent,
        player_color=color,
        ply=ply,
        move_number=(ply + 1) // 2,
        played_move_san=("e4", "e5", "Nf3", "Nc6")[ply - 1],
        played_move_uci=("e2e4", "e7e5", "g1f3", "b8c6")[ply - 1],
        position_phase=phase,
        forcedness_status=(
            "forced-single-legal-move" if legal_move_count == 1 else "nonforced"
        ),
        legal_move_count=legal_move_count,
        decision_start_clock_ms=start_clock_ms,
        clock_remaining_after_move_ms=after_clock_ms,
        elapsed_move_ms=elapsed_ms,
        elapsed_status=elapsed_status,
    )


def _fixture() -> tuple[
    tuple[statistics._GameContext, ...],
    tuple[statistics._DecisionTiming, ...],
]:
    base = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    games = (
        _game("game-1", "alpha", "beta", base),
        _game("game-2", "beta", "alpha", base + timedelta(days=1)),
        _game("game-3", "alpha", "gamma", base + timedelta(days=2)),
    )
    specifications = (
        (
            (1_000, "derived_clock_difference", 180_000, 179_000, "opening", 20),
            (None, "missing_clock_annotation", None, None, "opening", 20),
            (3_000, "derived_clock_difference", 179_000, 176_000, "opening", 1),
            (2_000, "observed_emt", 180_000, 178_000, "opening", 20),
        ),
        (
            (5_000, "derived_clock_difference", 180_000, 175_000, "opening", 20),
            (4_000, "derived_clock_difference", 180_000, 176_000, "opening", 20),
            (60_000, "observed_emt", 55_000, 50_000, "middlegame", 20),
            (10_000, "observed_emt", 9_000, 0, "middlegame", 1),
        ),
        (
            (
                0,
                "derived_clock_difference_rounded_zero",
                180_000,
                180_000,
                "opening",
                20,
            ),
            (None, "missing_clock_annotation", None, None, "opening", 20),
            (30_000, "observed_emt", 25_000, 0, "endgame", 20),
            (70_000, "observed_emt", 5_000, 0, "endgame", 20),
        ),
    )
    decisions = tuple(
        _decision(
            game,
            ply,
            elapsed_ms=specification[0],
            elapsed_status=specification[1],
            start_clock_ms=specification[2],
            after_clock_ms=specification[3],
            phase=specification[4],
            legal_move_count=specification[5],
        )
        for game, game_specs in zip(games, specifications, strict=True)
        for ply, specification in enumerate(game_specs, start=1)
    )
    return games, decisions


def _summary(
    games: tuple[statistics._GameContext, ...] | None = None,
    decisions: tuple[statistics._DecisionTiming, ...] | None = None,
) -> statistics.PlayerMoveTimeStatisticsSummary:
    default_games, default_decisions = _fixture()
    return statistics._summarize_player_move_times(
        games if games is not None else default_games,
        decisions if decisions is not None else default_decisions,
        source_plan_v2_id="synthetic-plan-v2",
        source_bundle_count=3,
        target_lineage_occurrence_count=4,
        parsed_target_lineage_occurrence_count=4,
    )


def _group(values, name: str):
    return next(value for group, value in values if group == name)


def _player(summary: statistics.PlayerMoveTimeStatisticsSummary, name: str):
    return next(value for value in summary.players if value.player_id == name)


class PlayerMoveTimeStatisticsTests(unittest.TestCase):
    def test_global_population_and_source_conservation(self) -> None:
        self.assertEqual(9, len(statistics.__all__))
        global_ = _summary().global_statistics
        self.assertEqual(
            (3, 4, 4, 3, 12, 3, 2, 3),
            (
                global_.source_bundle_count,
                global_.target_lineage_occurrence_count,
                global_.parsed_target_lineage_occurrence_count,
                global_.game_count,
                global_.decision_count,
                global_.distinct_player_count,
                global_.unordered_pair_count,
                global_.utc_day_count,
            ),
        )
        self.assertEqual(12, sum(item.statistics.decision_count for item in _summary().players))

    def test_elapsed_aggregation_preserves_missingness_and_quantiles(self) -> None:
        aggregate = _summary().global_statistics.statistics
        self.assertEqual(
            (10, 2, 833_333, 185_000, 4_000, 60_000, 70_000),
            (
                aggregate.elapsed_observed_count,
                aggregate.elapsed_missing_count,
                aggregate.elapsed_coverage_ppm,
                aggregate.observed_elapsed_sum_ms,
                aggregate.p50_observed_elapsed_ms,
                aggregate.p90_observed_elapsed_ms,
                aggregate.maximum_observed_elapsed_ms,
            ),
        )
        self.assertEqual(
            {
                "derived_clock_difference": 4,
                "derived_clock_difference_rounded_zero": 1,
                "missing_clock_annotation": 2,
                "observed_emt": 5,
            },
            dict(aggregate.elapsed_status_counts),
        )
        empty = _group(_player(_summary(), "gamma").by_phase, "middlegame")
        self.assertEqual((0, 0, 0, None, None), (
            empty.decision_count,
            empty.elapsed_observed_count,
            empty.elapsed_missing_count,
            empty.elapsed_coverage_ppm,
            empty.observed_elapsed_sum_ms,
        ))

    def test_phase_color_and_forcedness_groups_conserve(self) -> None:
        global_ = _summary().global_statistics
        self.assertEqual((6, 6), (
            _group(global_.by_color, "white").decision_count,
            _group(global_.by_color, "black").decision_count,
        ))
        self.assertEqual((6, 2, 2), tuple(
            _group(global_.by_phase, phase).elapsed_observed_count
            for phase in ("opening", "middlegame", "endgame")
        ))
        self.assertEqual((2, 10), (
            _group(global_.by_forcedness, "forced-single-legal-move").decision_count,
            _group(global_.by_forcedness, "nonforced").decision_count,
        ))

    def test_player_and_opponent_splits_conserve(self) -> None:
        alpha = _player(_summary(), "alpha")
        self.assertEqual((3, 2, 1, 2, 3, 6), (
            alpha.game_count,
            alpha.white_game_count,
            alpha.black_game_count,
            alpha.distinct_opponent_count,
            alpha.distinct_utc_day_count,
            alpha.statistics.decision_count,
        ))
        beta = next(item for item in alpha.opponents if item.opponent_id == "beta")
        gamma = next(item for item in alpha.opponents if item.opponent_id == "gamma")
        self.assertEqual((2, 4, 1, 2), (
            beta.game_count,
            beta.statistics.decision_count,
            gamma.game_count,
            gamma.statistics.decision_count,
        ))

    def test_clock_pressure_uses_observed_start_clock_as_denominator(self) -> None:
        aggregate = _summary().global_statistics.statistics
        self.assertEqual(10, aggregate.decision_start_clock_observed_count)
        self.assertEqual(
            ((1_000, 0), (5_000, 1), (10_000, 2), (30_000, 3), (60_000, 4)),
            aggregate.pressure_counts,
        )

    def test_longest_moves_retain_exact_move_context(self) -> None:
        longest = _summary().global_statistics.longest_observed_moves
        self.assertEqual((70_000, 60_000, 30_000), tuple(
            item.elapsed_move_ms for item in longest[:3]
        ))
        self.assertEqual(("gamma", "alpha", "black", 4, "endgame", "b8c6"), (
            longest[0].player_id,
            longest[0].opponent_id,
            longest[0].player_color,
            longest[0].ply,
            longest[0].position_phase,
            longest[0].played_move_uci,
        ))
        self.assertEqual(5, len(_player(_summary(), "alpha").longest_observed_moves))

    def test_input_order_and_display_are_deterministic(self) -> None:
        games, decisions = _fixture()
        forward = _summary(games, decisions)
        reverse = _summary(tuple(reversed(games)), tuple(reversed(decisions)))
        self.assertEqual(forward.to_mapping(), reverse.to_mapping())
        self.assertEqual(
            render_player_move_time_statistics_for_display(forward),
            render_player_move_time_statistics_for_display(reverse),
        )

    def test_duplicate_missing_foreign_and_malformed_decisions_refuse(self) -> None:
        games, decisions = _fixture()
        attacks = (
            (games + (games[0],), decisions),
            (games, decisions[:-1]),
            (games, decisions + (decisions[0],)),
            (games, (replace(decisions[0], source_game_id="foreign"),) + decisions[1:]),
            (
                games,
                (replace(decisions[0], elapsed_status="missing_clock_annotation"),)
                + decisions[1:],
            ),
        )
        for attack_games, attack_decisions in attacks:
            with self.subTest(attack=(len(attack_games), len(attack_decisions))):
                with self.assertRaises(PlayerMoveTimeStatisticsError):
                    _summary(attack_games, attack_decisions)
        with tempfile.TemporaryDirectory() as raw_directory:
            raw = Path(raw_directory) / "source.pgn"
            payload = b"exact portable path"
            raw.write_bytes(payload)
            self.assertEqual(
                payload,
                statistics._read_exact_pgn_member(
                    raw.resolve(), hashlib.sha256(payload).hexdigest()
                ),
            )

    def test_display_has_honest_non_authenticating_claim_boundary(self) -> None:
        mapping = _summary().to_mapping()
        self.assertEqual(
            "chess-player-move-time-statistics-display-v1",
            mapping["display_schema"],
        )
        claim = mapping["claim_boundary"]
        self.assertEqual("server-accounted-not-cognitive-time", claim["clock_semantics"])
        self.assertFalse(claim["game_outcome_used"])
        self.assertFalse(claim["engine_or_move_quality_joined"])
        self.assertFalse(claim["mapping_authenticates_source_replay"])
        self.assertFalse(claim["model_prediction_or_pregame_feature"])
        self.assertEqual(
            "builder-only-complete-plan-and-exact-pgn-members",
            claim["source_replay_scope"],
        )
        text = json.dumps(mapping, sort_keys=True)
        for prohibited in ("result", "rating", "stockfish"):
            self.assertNotIn(prohibited, text.casefold())

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_MOVE_TIME_STATS") == "1",
        "real read-only move-time statistics smoke is opt-in",
    )
    def test_real_complete_target_corpus_smoke(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        initial_source = source_v2._snapshot_manifest_and_generations(manifest)
        plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
        summary = build_player_move_time_statistics_from_file(
            manifest,
            source_plan=plan,
        )
        global_ = summary.global_statistics
        self.assertEqual((16, 2_099, 2_099), (
            global_.source_bundle_count,
            global_.target_lineage_occurrence_count,
            global_.parsed_target_lineage_occurrence_count,
        ))
        self.assertEqual((2_023, 184_335, 701, 975, 20), (
            global_.game_count,
            global_.decision_count,
            global_.distinct_player_count,
            global_.unordered_pair_count,
            global_.utc_day_count,
        ))
        final_source = source_v2._snapshot_manifest_and_generations(manifest)
        self.assertEqual(initial_source.manifest_bytes, final_source.manifest_bytes)
        self.assertEqual(initial_source.generation_rows, final_source.generation_rows)
        top_players = sorted(
            summary.players,
            key=lambda item: (-item.game_count, item.player_id),
        )[:5]
        print("REAL_MOVE_TIME_STATS=" + json.dumps({
            "global": {
                "decision_count": global_.decision_count,
                "elapsed": global_.statistics.to_mapping(),
                "game_count": global_.game_count,
                "longest_observed_moves": [
                    item.to_mapping() for item in global_.longest_observed_moves[:10]
                ],
                "phase": {
                    name: value.to_mapping() for name, value in global_.by_phase
                },
            },
            "players": [
                {
                    "game_count": item.game_count,
                    "longest_observed_moves": [
                        move.to_mapping() for move in item.longest_observed_moves[:3]
                    ],
                    "player_id": item.player_id,
                    "statistics": item.statistics.to_mapping(),
                }
                for item in top_players
            ],
            "source_plan_v2_id": summary.source_plan_v2_id,
        }, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    unittest.main()
