from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
import unittest

from probability_lab import board_structure_split_readiness as readiness
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from test_board_structure_prior_history import BASE, _pair, _scaled_decision_vector


POLICY = readiness.BoardStructureSplitDiagnosticPolicy(
    evaluation_utc_day_count=2,
    embargo_utc_day_count=1,
    history_window_size=10,
)


def _fixture():
    games = (
        ("game-0", "alpha", "beta"),
        ("game-1", "alpha", "beta"),
        ("game-2", "alpha", "gamma"),
        ("game-3", "delta", "epsilon"),
        ("game-4", "alpha", "beta"),
        ("game-5", "alpha", "zeta"),
    )
    return tuple(
        vector
        for day, (game, white, black) in enumerate(games)
        for vector in _pair(game, white, black, BASE + timedelta(days=day))
    )


def _summary(vectors=None):
    return readiness.analyze_board_structure_split_readiness(
        vectors if vectors is not None else _fixture(),
        source_plan_v2_id="synthetic-source-plan-v2",
        policy=POLICY,
    )


def _metric(summary, code: str):
    return next(
        item
        for item in summary.split_diagnostic.metric_readiness
        if item.metric_code == code
    )


class BoardStructureSplitReadinessTests(unittest.TestCase):
    def test_global_dependence_conserves_and_reports_concentration(self) -> None:
        population = _summary().complete_population
        self.assertEqual((6, 12, 6, 4, 6), (
            population.game_count,
            population.player_game_count,
            population.player_concentration.distinct_cluster_count,
            population.pair_concentration.distinct_cluster_count,
            population.utc_day_concentration.distinct_cluster_count,
        ))
        self.assertEqual(("alpha", 5, 416_667, 263_889, 3_789), (
            population.player_concentration.largest_cluster_key,
            population.player_concentration.largest_cluster_count,
            population.player_concentration.largest_cluster_share_ppm,
            population.player_concentration.hhi_ppm,
            population.player_concentration.concentration_equivalent_cluster_count_milli,
        ))
        self.assertEqual(833_333, population.largest_player_game_share_ppm)
        self.assertEqual((3, 333_333, 3_000), (
            population.pair_concentration.largest_cluster_count,
            population.pair_concentration.hhi_ppm,
            population.pair_concentration.concentration_equivalent_cluster_count_milli,
        ))

    def test_chronological_split_is_disjoint_and_exhaustive(self) -> None:
        split = _summary().split_diagnostic
        self.assertEqual(
            ("2025-01-01", "2025-01-02", "2025-01-03"),
            split.development_utc_days,
        )
        self.assertEqual(("2025-01-04",), split.embargo_utc_days)
        self.assertEqual(("2025-01-05", "2025-01-06"), split.evaluation_utc_days)
        self.assertEqual((3, 1, 2, 6), (
            split.development_population.game_count,
            split.embargo_population.game_count,
            split.evaluation_population.game_count,
            split.development_population.game_count
            + split.embargo_population.game_count
            + split.evaluation_population.game_count,
        ))
        self.assertLess(
            split.development_population.chronology_end_utc,
            split.embargo_population.chronology_start_utc,
        )
        self.assertLess(
            split.embargo_population.chronology_end_utc,
            split.evaluation_population.chronology_start_utc,
        )

    def test_split_overlap_is_player_and_pair_specific(self) -> None:
        overlap = _summary().split_diagnostic.overlap
        self.assertEqual((2, 1, 3, 750_000, 1, 500_000, 1, 500_000), (
            overlap.development_evaluation_shared_player_count,
            overlap.development_evaluation_shared_pair_count,
            overlap.evaluation_player_game_seen_in_development_count,
            overlap.evaluation_player_game_seen_in_development_share_ppm,
            overlap.evaluation_game_both_players_seen_in_development_count,
            overlap.evaluation_game_both_players_seen_in_development_share_ppm,
            overlap.evaluation_game_pair_seen_in_development_count,
            overlap.evaluation_game_pair_seen_in_development_share_ppm,
        ))

    def test_evaluation_history_is_frozen_to_development_only(self) -> None:
        vectors = _fixture()
        changed = tuple(
            _scaled_decision_vector(item, 2, zero_queenless=True)
            if item.source_game_id == "game-4" and item.player_id == "alpha"
            else item
            for item in vectors
        )
        before = _summary(vectors)
        after = _summary(changed)
        self.assertEqual(
            before.split_diagnostic.evaluation_retrospective_history.to_mapping(),
            after.split_diagnostic.evaluation_retrospective_history.to_mapping(),
        )
        self.assertEqual(
            [item.to_mapping() for item in before.split_diagnostic.metric_readiness],
            [item.to_mapping() for item in after.split_diagnostic.metric_readiness],
        )
        self.assertEqual(
            before.split_diagnostic.overlap.to_mapping(),
            after.split_diagnostic.overlap.to_mapping(),
        )

    def test_metric_support_variation_and_missingness_are_typed(self) -> None:
        summary = _summary()
        queenless = _metric(
            summary, "binary.both_queens_absent.all.share"
        )
        endgame = _metric(
            summary, "binary.both_queens_absent.endgame.share"
        )
        castling = _metric(summary, "focal_castling.kingside")
        self.assertEqual((4, 3, 0, 1), (
            queenless.evaluation.target_player_game_count,
            queenless.evaluation.observed_target_player_game_count,
            queenless.evaluation.not_applicable_target_player_game_count,
            queenless.evaluation.missing_history_target_player_game_count,
        ))
        self.assertEqual((0, 3, 1), (
            endgame.evaluation.observed_target_player_game_count,
            endgame.evaluation.not_applicable_target_player_game_count,
            endgame.evaluation.missing_history_target_player_game_count,
        ))
        self.assertEqual((2, 1, 2), (
            castling.evaluation.distinct_observed_value_count,
            castling.evaluation.zero_observed_value_count,
            castling.evaluation.nonzero_observed_value_count,
        ))
        self.assertEqual(
            queenless.evaluation.target_player_game_count,
            queenless.evaluation.observed_target_player_game_count
            + queenless.evaluation.not_applicable_target_player_game_count
            + queenless.evaluation.missing_history_target_player_game_count,
        )

    def test_input_order_is_deterministic_and_mapping_is_nonclaiming(self) -> None:
        vectors = _fixture()
        forward = _summary(vectors)
        reverse = _summary(reversed(vectors))
        self.assertEqual(forward.to_mapping(), reverse.to_mapping())
        claim = forward.to_mapping()["claim_boundary"]
        self.assertFalse(claim["candidate_split_is_sealed_holdout"])
        self.assertFalse(claim["effective_sample_size_estimated"])
        self.assertFalse(claim["fit_probability_or_score"])
        self.assertFalse(claim["outcome_or_rating_used"])
        self.assertTrue(claim["frozen_development_only_history_for_evaluation"])

    def test_missing_or_duplicate_reciprocal_vectors_refuse(self) -> None:
        pair = _pair("one-game", "alpha", "beta", BASE)
        with self.subTest("missing"):
            with self.assertRaises(readiness.BoardStructureSplitReadinessError):
                readiness.analyze_board_structure_split_readiness(
                    pair[:1],
                    source_plan_v2_id="synthetic",
                    policy=POLICY,
                )
        with self.subTest("duplicate"):
            with self.assertRaises(readiness.BoardStructureSplitReadinessError):
                readiness.analyze_board_structure_split_readiness(
                    (*pair, *pair),
                    source_plan_v2_id="synthetic",
                    policy=POLICY,
                )

    def test_invalid_policy_or_insufficient_days_refuses(self) -> None:
        with self.assertRaises(readiness.BoardStructureSplitReadinessError):
            readiness.BoardStructureSplitDiagnosticPolicy(
                evaluation_utc_day_count=0
            )
        with self.assertRaises(readiness.BoardStructureSplitReadinessError):
            readiness.BoardStructureSplitDiagnosticPolicy(
                history_window_size=10.0  # type: ignore[arg-type]
            )
        with self.assertRaises(readiness.BoardStructureSplitReadinessError):
            readiness.BoardStructureSplitDiagnosticPolicy(
                history_scope=type("HostileStr", (str,), {})(
                    "exact_control_all_colors"
                )
            )
        with self.assertRaises(readiness.BoardStructureSplitReadinessError):
            readiness.analyze_board_structure_split_readiness(
                _pair("one-game", "alpha", "beta", BASE),
                source_plan_v2_id="synthetic",
                policy=POLICY,
            )

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_SPLIT_READINESS") == "1",
        "real read-only split-readiness smoke is opt-in",
    )
    def test_real_complete_corpus_smoke(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        before = source_v2._snapshot_manifest_and_generations(manifest)
        plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
        summary = readiness.build_board_structure_split_readiness_from_file(
            manifest,
            source_plan=plan,
        )
        after = source_v2._snapshot_manifest_and_generations(manifest)
        split = summary.split_diagnostic
        self.assertEqual((2_023, 4_046, 701, 975, 20, 39), (
            summary.complete_population.game_count,
            summary.complete_population.player_game_count,
            summary.complete_population.player_concentration.distinct_cluster_count,
            summary.complete_population.pair_concentration.distinct_cluster_count,
            summary.complete_population.utc_day_concentration.distinct_cluster_count,
            len(split.metric_readiness),
        ))
        self.assertEqual(
            2_023,
            split.development_population.game_count
            + split.embargo_population.game_count
            + split.evaluation_population.game_count,
        )
        self.assertEqual(before.manifest_bytes, after.manifest_bytes)
        self.assertEqual(before.generation_rows, after.generation_rows)
        print("REAL_SPLIT_READINESS=" + json.dumps({
            "blockers": summary.blockers,
            "complete_population": summary.complete_population.to_mapping(),
            "development_days": split.development_utc_days,
            "development_games": split.development_population.game_count,
            "embargo_days": split.embargo_utc_days,
            "embargo_games": split.embargo_population.game_count,
            "evaluation_days": split.evaluation_utc_days,
            "evaluation_games": split.evaluation_population.game_count,
            "evaluation_operational_history": (
                split.evaluation_operational_history.to_mapping()
            ),
            "evaluation_retrospective_history": (
                split.evaluation_retrospective_history.to_mapping()
            ),
            "overlap": split.overlap.to_mapping(),
            "source_plan_v2_id": summary.source_plan_v2_id,
        }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
