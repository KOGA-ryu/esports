from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from probability_lab import board_structure_prefit_readiness as prefit
from probability_lab import board_structure_split_readiness as split_readiness
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from test_board_structure_split_readiness import _summary


POLICY_ID = (
    "chess-board-structure-prefit-policy-v1:"
    "b6f977705caf2e2ae8d3bef0dda15db0d180fdc2257712f67f8b3eaaca028de9"
)


def _lax_policy(**changes) -> prefit.BoardStructurePrefitPolicy:
    values = {
        "minimum_development_game_count": 1,
        "minimum_evaluation_game_count": 1,
        "minimum_development_distinct_player_count": 1,
        "minimum_evaluation_distinct_player_count": 1,
        "minimum_development_distinct_pair_count": 1,
        "minimum_evaluation_distinct_pair_count": 1,
        "minimum_development_utc_day_count": 1,
        "minimum_evaluation_utc_day_count": 2,
        "maximum_complete_player_game_share_ppm": 1_000_000,
        "maximum_development_player_game_share_ppm": 1_000_000,
        "maximum_development_pair_game_share_ppm": 1_000_000,
        "maximum_evaluation_player_game_share_ppm": 1_000_000,
        "maximum_evaluation_pair_game_share_ppm": 1_000_000,
        "minimum_evaluation_seen_player_game_share_ppm": 0,
        "minimum_evaluation_both_players_seen_game_share_ppm": 0,
        "minimum_evaluation_seen_pair_game_share_ppm": 0,
        "minimum_evaluation_retrospective_any_history_share_ppm": 0,
        "minimum_evaluation_retrospective_complete_history_share_ppm": 0,
        "minimum_evaluation_operational_any_history_share_ppm": 0,
        "minimum_evaluation_operational_complete_history_share_ppm": 0,
        "bootstrap_block_days": (1,),
    }
    values.update(changes)
    return prefit.BoardStructurePrefitPolicy(**values)


def _all_keys(value):
    if isinstance(value, dict):
        return set(value) | {
            nested for item in value.values() for nested in _all_keys(item)
        }
    if isinstance(value, list):
        return {nested for item in value for nested in _all_keys(item)}
    return set()


class BoardStructurePrefitReadinessTests(unittest.TestCase):
    def test_policy_is_content_addressed_and_freezes_uncertainty_choices(self) -> None:
        policy = prefit.DEFAULT_BOARD_STRUCTURE_PREFIT_POLICY
        mapping = policy.to_mapping()
        self.assertEqual(POLICY_ID, policy.policy_id)
        self.assertEqual(POLICY_ID, mapping["policy_id"])
        self.assertEqual(
            "dyadic-cluster-robust-loss-difference-v1",
            mapping["primary_uncertainty_method"],
        )
        self.assertEqual(
            "paired-utc-day-block-bootstrap-v1",
            mapping["sensitivity_method"],
        )
        self.assertEqual([1, 3, 7], mapping["bootstrap_block_days"])
        self.assertFalse(mapping["raw_n_is_effective_n"])
        self.assertEqual(
            8,
            prefit.DEFAULT_BOARD_STRUCTURE_PREFIT_SPLIT_POLICY.evaluation_utc_day_count,
        )

    def test_policy_rejects_hostile_types_and_incompatible_block_days(self) -> None:
        with self.assertRaises(prefit.BoardStructurePrefitReadinessError):
            prefit.BoardStructurePrefitPolicy(
                minimum_evaluation_game_count=True  # type: ignore[arg-type]
            )
        with self.assertRaises(prefit.BoardStructurePrefitReadinessError):
            prefit.BoardStructurePrefitPolicy(
                minimum_evaluation_utc_day_count=7,
                bootstrap_block_days=(1, 3, 7),
            )
        with self.assertRaises(prefit.BoardStructurePrefitReadinessError):
            prefit.BoardStructurePrefitPolicy(
                primary_uncertainty_method=type("HostileStr", (str,), {})(
                    "dyadic-cluster-robust-loss-difference-v1"
                )
            )

    def test_default_policy_blocks_the_small_diagnostic_honestly(self) -> None:
        result = prefit.evaluate_board_structure_prefit_readiness(_summary())
        self.assertEqual(
            "blocked-structural-thresholds-not-met",
            result.structural_threshold_status,
        )
        self.assertIn(
            "evaluation_utc_day_count_below_policy",
            result.failed_threshold_codes,
        )
        self.assertEqual(
            "expand-outcome-blind-source-chronology-v1",
            result.recommended_next_action,
        )
        self.assertFalse(result.to_mapping()["fit_authorized"])

    def test_lax_structural_thresholds_can_pass_without_authorizing_fit(self) -> None:
        result = prefit.evaluate_board_structure_prefit_readiness(
            _summary(),
            policy=_lax_policy(),
        )
        self.assertEqual((), result.failed_threshold_codes)
        self.assertEqual(
            "structural-thresholds-met-not-fit-authorized",
            result.structural_threshold_status,
        )
        self.assertEqual(
            "design-development-only-feature-transformations-v1",
            result.recommended_next_action,
        )
        self.assertIn("sealed_holdout_partition_not_bound", result.blockers)
        self.assertIn("effective_sample_size_not_estimated", result.blockers)

    def test_threshold_boundary_has_one_exact_failure_code(self) -> None:
        result = prefit.evaluate_board_structure_prefit_readiness(
            _summary(),
            policy=_lax_policy(
                minimum_evaluation_seen_player_game_share_ppm=750_001
            ),
        )
        self.assertEqual(
            ("evaluation_seen_player_game_share_below_policy",),
            result.failed_threshold_codes,
        )

    def test_inconsistent_overlap_share_refuses(self) -> None:
        summary = _summary()
        split = summary.split_diagnostic
        forged_overlap = replace(
            split.overlap,
            evaluation_game_pair_seen_in_development_share_ppm=499_999,
        )
        forged = replace(
            summary,
            split_diagnostic=replace(split, overlap=forged_overlap),
        )
        with self.assertRaises(prefit.BoardStructurePrefitReadinessError):
            prefit.evaluate_board_structure_prefit_readiness(
                forged,
                policy=_lax_policy(),
            )

    def test_mapping_is_deterministic_outcome_blind_and_nonclaiming(self) -> None:
        first = prefit.evaluate_board_structure_prefit_readiness(
            _summary(), policy=_lax_policy()
        )
        second = prefit.evaluate_board_structure_prefit_readiness(
            _summary(), policy=_lax_policy()
        )
        first_mapping = first.to_mapping()
        self.assertEqual(first_mapping, second.to_mapping())
        self.assertEqual(
            prefit.render_board_structure_prefit_readiness_for_display(first),
            prefit.render_board_structure_prefit_readiness_for_display(second),
        )
        self.assertNotIn("result", _all_keys(first_mapping))
        claim = first_mapping["claim_boundary"]
        self.assertFalse(claim["outcome_or_rating_used"])
        self.assertFalse(claim["dependence_or_uncertainty_estimator_executed"])
        self.assertFalse(claim["sealed_holdout_bound"])

    def test_replay_backed_builder_invokes_split_builder_once(self) -> None:
        summary = _summary()
        with patch.object(
            split_readiness,
            "build_board_structure_split_readiness_from_file",
            return_value=summary,
        ) as upstream:
            result = prefit.build_board_structure_prefit_readiness_from_file(
                Path("/synthetic/manifest.json"),
                source_plan=object(),  # type: ignore[arg-type]
                policy=_lax_policy(),
            )
        self.assertEqual(1, upstream.call_count)
        self.assertEqual((), result.failed_threshold_codes)

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_PREFIT_READINESS") == "1",
        "real read-only pre-fit readiness smoke is opt-in",
    )
    def test_real_complete_corpus_readiness(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        before = source_v2._snapshot_manifest_and_generations(manifest)
        plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
        result = prefit.build_board_structure_prefit_readiness_from_file(
            manifest,
            source_plan=plan,
        )
        after = source_v2._snapshot_manifest_and_generations(manifest)
        self.assertEqual(2_023, result.split_readiness.complete_population.game_count)
        self.assertEqual(
            8,
            len(result.split_readiness.split_diagnostic.evaluation_utc_days),
        )
        self.assertEqual(
            (
                "evaluation_both_players_seen_game_share_below_policy",
                "evaluation_operational_any_history_share_below_policy",
                "evaluation_operational_complete_history_share_below_policy",
            ),
            result.failed_threshold_codes,
        )
        self.assertFalse(result.to_mapping()["fit_authorized"])
        self.assertEqual(before.manifest_bytes, after.manifest_bytes)
        self.assertEqual(before.generation_rows, after.generation_rows)
        print("REAL_PREFIT_READINESS=" + json.dumps({
            "failed_threshold_codes": result.failed_threshold_codes,
            "policy_id": result.policy.policy_id,
            "recommended_next_action": result.recommended_next_action,
            "status": result.structural_threshold_status,
            "threshold_checks": [
                item.to_mapping() for item in result.threshold_checks
            ],
        }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
