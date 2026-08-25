from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import unittest

from probability_lab import board_structure_operational_expansion as expansion
from probability_lab import board_structure_prefit_readiness as prefit
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from test_board_structure_prefit_readiness import _lax_policy
from test_board_structure_split_readiness import _fixture, _summary


POLICY_ID = (
    "chess-board-structure-operational-expansion-policy-v1:"
    "91d601f4366e6e637a5b2b11085ef0b1ae029ebe1f621d9b4123cc7203ad1bbf"
)
REAL_PLAN_ID = (
    "chess-board-structure-operational-expansion-plan-v1:"
    "39717e9c57485c3ba28f971f70f23aaea3e99e01108e5d1585aff204a1a814d9"
)


def _context() -> expansion.OperationalExpansionSourceContext:
    return expansion.OperationalExpansionSourceContext(
        source_plan_v2_id="synthetic-source-plan-v2",
        target_game_supports=tuple(
            expansion.OperationalSourceGameSupport(
                source_game_id=f"game-{index}",
                lineage_receipt_ids=(f"lineage-{index}",),
                supporting_bundle_receipt_ids=(f"bundle-{index}",),
            )
            for index in range(6)
        ),
        frozen_player_months=(
            expansion.FrozenOperationalPlayerMonth(
                player_id="alpha",
                month="2025-01",
                bundle_receipt_ids=("bundle-alpha",),
                lineage_receipt_ids=("lineage-alpha",),
                source_game_ids=("game-0", "game-1", "game-2"),
            ),
        ),
        resolved_quarantine_group_count=0,
    )


def _readiness() -> prefit.BoardStructurePrefitReadiness:
    return prefit.evaluate_board_structure_prefit_readiness(
        _summary(),
        policy=_lax_policy(),
    )


def _plan(vectors=None, *, policy=None, context=None):
    return expansion.plan_board_structure_operational_expansion(
        _fixture() if vectors is None else vectors,
        source_context=_context() if context is None else context,
        prefit_readiness=_readiness(),
        policy=(
            expansion.DEFAULT_OPERATIONAL_EXPANSION_POLICY
            if policy is None
            else policy
        ),
    )


def _all_keys(value):
    if isinstance(value, dict):
        return set(value) | {
            nested for item in value.values() for nested in _all_keys(item)
        }
    if isinstance(value, list):
        return {nested for item in value for nested in _all_keys(item)}
    return set()


class BoardStructureOperationalExpansionTests(unittest.TestCase):
    def test_historical_deficits_are_exact_and_irreparable(self) -> None:
        plan = _plan()
        audit = plan.historical_deficits.to_mapping()
        self.assertEqual((2, 4, 1, 1, 1, 4, 0), (
            audit["evaluation_game_count"],
            audit["evaluation_player_game_count"],
            audit["not_both_players_seen_game_count"],
            audit["player_not_seen_player_game_count"],
            audit["no_operational_history_player_game_count"],
            audit["incomplete_operational_window_player_game_count"],
            audit["historical_operational_repairs_possible"],
        ))
        self.assertEqual(["game-5"], audit["not_both_players_seen_source_game_ids"])

    def test_ranking_prefers_missing_player_and_excludes_frozen_month(self) -> None:
        plan = _plan()
        self.assertEqual(["zeta", "beta"], [item.player_id for item in plan.ranked_units])
        first = plan.ranked_units[0]
        self.assertEqual(("2025-01", 1, 1, 1), (
            first.month,
            first.player_not_seen_target_count,
            first.no_operational_history_target_count,
            first.incomplete_operational_window_target_count,
        ))
        self.assertEqual(("lineage-5",), first.supporting_lineage_receipt_ids)
        self.assertEqual(("bundle-5",), first.supporting_bundle_receipt_ids)
        self.assertEqual(("alpha", "2025-01"), (
            plan.frozen_baselines[0].player_id,
            plan.frozen_baselines[0].month,
        ))
        self.assertNotIn("alpha", {item.player_id for item in plan.ranked_units})

    def test_selection_cap_and_input_order_are_deterministic(self) -> None:
        policy = expansion.BoardStructureOperationalExpansionPolicy(
            maximum_selected_player_month_units=1
        )
        forward = _plan(policy=policy)
        reverse = _plan(tuple(reversed(_fixture())), policy=policy)
        self.assertEqual(forward.to_mapping(), reverse.to_mapping())
        self.assertEqual(
            ["selected", "not-selected-cap"],
            [item.selection_status for item in forward.ranked_units],
        )
        self.assertEqual(1, forward.coverage.selected_player_month_count)

    def test_same_time_operational_evidence_is_excluded(self) -> None:
        target_start = next(
            item.event_start_utc
            for item in _fixture()
            if item.source_game_id == "game-4"
        )
        changed = tuple(
            replace(item, source_available_at_utc=target_start)
            if item.source_game_id in {"game-0", "game-1"}
            else item
            for item in _fixture()
        )
        plan = _plan(changed)
        beta = next(item for item in plan.ranked_units if item.player_id == "beta")
        self.assertEqual(1, beta.no_operational_history_target_count)

    def test_missing_or_duplicate_source_support_refuses(self) -> None:
        context = _context()
        with self.subTest("missing"):
            with self.assertRaises(
                expansion.BoardStructureOperationalExpansionError
            ):
                _plan(
                    context=replace(
                        context,
                        target_game_supports=context.target_game_supports[:-1],
                    )
                )
        with self.subTest("duplicate"):
            with self.assertRaises(
                expansion.BoardStructureOperationalExpansionError
            ):
                _plan(
                    context=replace(
                        context,
                        target_game_supports=(
                            *context.target_game_supports,
                            context.target_game_supports[0],
                        ),
                    )
                )

    def test_policy_and_foreign_prefit_context_refuse(self) -> None:
        self.assertEqual(
            POLICY_ID,
            expansion.DEFAULT_OPERATIONAL_EXPANSION_POLICY.policy_id,
        )
        with self.assertRaises(expansion.BoardStructureOperationalExpansionError):
            expansion.BoardStructureOperationalExpansionPolicy(
                maximum_ranked_player_month_units=1,
                maximum_selected_player_month_units=2,
            )
        foreign = replace(_context(), source_plan_v2_id="foreign-plan")
        with self.assertRaises(expansion.BoardStructureOperationalExpansionError):
            _plan(context=foreign)

    def test_mapping_is_nonexecuting_outcome_blind_and_structural_only(self) -> None:
        plan = _plan()
        mapping = plan.to_mapping()
        claim = mapping["claim_boundary"]
        self.assertFalse(claim["acquisition_or_analysis_executed"])
        self.assertFalse(claim["historical_operational_repair_possible"])
        self.assertFalse(claim["plan_id_or_mapping_authenticates_source_replay"])
        self.assertFalse(claim["outcome_opening_rating_engine_or_feature_values_used"])
        self.assertNotIn("result", _all_keys(mapping))
        self.assertEqual(0, mapping["coverage"]["historical_operational_repair_count"])
        self.assertEqual(
            expansion.render_board_structure_operational_expansion_for_display(plan),
            expansion.render_board_structure_operational_expansion_for_display(_plan()),
        )

    def test_context_preserves_exact_frozen_and_target_lineages(self) -> None:
        context = _context()
        context.__post_init__()
        self.assertEqual(("bundle-alpha",), context.frozen_player_months[0].bundle_receipt_ids)
        self.assertEqual(("lineage-alpha",), context.frozen_player_months[0].lineage_receipt_ids)
        self.assertEqual(
            ("lineage-5",),
            context.target_game_supports[-1].lineage_receipt_ids,
        )

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_OPERATIONAL_EXPANSION") == "1",
        "real read-only operational expansion smoke is opt-in",
    )
    def test_real_complete_corpus_plan(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        before = source_v2._snapshot_manifest_and_generations(manifest)
        source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
        plan = expansion.build_board_structure_operational_expansion_from_file(
            manifest,
            source_plan=source_plan,
        )
        after = source_v2._snapshot_manifest_and_generations(manifest)
        audit = plan.historical_deficits.to_mapping()
        self.assertEqual((598, 1_196, 361, 802, 985, 0, 62), (
            audit["evaluation_game_count"],
            audit["evaluation_player_game_count"],
            audit["not_both_players_seen_game_count"],
            audit["no_operational_history_player_game_count"],
            audit["incomplete_operational_window_player_game_count"],
            plan.coverage.historical_operational_repair_count,
            plan.coverage.resolved_quarantine_group_count,
        ))
        self.assertEqual(REAL_PLAN_ID, plan.plan_id)
        self.assertEqual(POLICY_ID, plan.policy.policy_id)
        self.assertEqual(before.manifest_bytes, after.manifest_bytes)
        self.assertEqual(before.generation_rows, after.generation_rows)
        print("REAL_OPERATIONAL_EXPANSION=" + json.dumps({
            "coverage": plan.coverage.to_mapping(),
            "frozen_baseline_count": len(plan.frozen_baselines),
            "historical_deficits": {
                "incomplete_operational_window_player_game_count": audit[
                    "incomplete_operational_window_player_game_count"
                ],
                "no_operational_history_player_game_count": audit[
                    "no_operational_history_player_game_count"
                ],
                "not_both_players_seen_game_count": audit[
                    "not_both_players_seen_game_count"
                ],
            },
            "plan_id": plan.plan_id,
            "policy_id": plan.policy.policy_id,
            "top_units": [
                {
                    "games": len(item.known_overlap_source_game_ids),
                    "incomplete": item.incomplete_operational_window_target_count,
                    "month": item.month,
                    "no_history": item.no_operational_history_target_count,
                    "not_seen": item.player_not_seen_target_count,
                    "player_id": item.player_id,
                    "rank": item.rank,
                }
                for item in plan.ranked_units[:10]
            ],
        }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
