from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from probability_lab import board_structure_operational_acquisition_handoff as handoff
from probability_lab import board_structure_operational_expansion as expansion
from probability_lab import cohort_source_universe_v2 as source_v2


def _unit(
    rank: int,
    player_id: str,
    *,
    selected: bool,
    targets: tuple[str, ...],
    games: tuple[str, ...],
) -> expansion.OperationalExpansionUnit:
    return expansion.OperationalExpansionUnit(
        rank=rank,
        player_id=player_id,
        month="2026-08",
        selection_status="selected" if selected else "not-selected-cap",
        target_structural_player_game_ids=targets,
        known_overlap_source_game_ids=games,
        known_opponent_ids=(f"opponent-{rank}",),
        known_unordered_pair_ids=(f"pair-{rank}",),
        supporting_lineage_receipt_ids=(f"lineage-{rank}",),
        supporting_bundle_receipt_ids=(f"bundle-{rank}",),
        player_not_seen_target_count=len(targets),
        no_operational_history_target_count=len(targets),
        incomplete_operational_window_target_count=len(targets),
        earliest_target_event_start_utc=datetime(
            2026, 8, rank, 12, tzinfo=timezone.utc
        ),
    )


def _source_plan() -> expansion.BoardStructureOperationalExpansionPlan:
    units = (
        _unit(
            1,
            "alpha",
            selected=True,
            targets=("side-alpha-1", "side-alpha-2"),
            games=("game-1", "game-2"),
        ),
        _unit(
            2,
            "beta",
            selected=True,
            targets=("side-beta-1",),
            games=("game-2", "game-3"),
        ),
        _unit(
            3,
            "gamma",
            selected=False,
            targets=("side-gamma-1",),
            games=("game-4",),
        ),
    )
    return expansion.BoardStructureOperationalExpansionPlan(
        policy=expansion.DEFAULT_OPERATIONAL_EXPANSION_POLICY,
        source_plan_v2_id="synthetic-source-plan-v2",
        prefit_policy_id="synthetic-prefit-policy",
        prefit_structural_status="blocked",
        prefit_failed_threshold_codes=("operational-history",),
        historical_deficits=expansion.HistoricalOperationalDeficitAudit(
            evaluation_source_game_ids=("game-1", "game-2", "game-3", "game-4"),
            evaluation_structural_player_game_ids=(
                "side-alpha-1",
                "side-alpha-2",
                "side-beta-1",
                "side-gamma-1",
            ),
            player_not_seen_structural_player_game_ids=("side-alpha-1",),
            not_both_players_seen_source_game_ids=("game-1",),
            no_operational_history_structural_player_game_ids=("side-alpha-1",),
            incomplete_operational_window_structural_player_game_ids=(
                "side-alpha-1",
            ),
        ),
        frozen_baselines=(
            expansion.FrozenOperationalBaselineAudit(
                player_id="delta",
                month="2026-08",
                bundle_receipt_ids=("bundle-delta",),
                deficit_structural_player_game_ids=("side-delta",),
                known_overlap_source_game_ids=("game-delta",),
            ),
        ),
        ranked_units=units,
        coverage=expansion.OperationalExpansionCoverage(
            evaluation_game_count=4,
            evaluation_player_game_count=4,
            deficit_player_count=4,
            frozen_deficit_player_month_count=1,
            candidate_player_month_count=3,
            selected_player_month_count=2,
            selected_deficit_player_game_opportunity_count=3,
            selected_known_overlap_game_opportunity_count=3,
            historical_operational_repair_count=0,
            resolved_quarantine_group_count=0,
        ),
    )


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            nested for item in value.values() for nested in _all_keys(item)
        }
    if isinstance(value, list):
        return {nested for item in value for nested in _all_keys(item)}
    return set()


class BoardStructureOperationalAcquisitionHandoffTests(unittest.TestCase):
    def test_global_conservation_and_serial_json_pgn_order(self) -> None:
        result = handoff.plan_board_structure_operational_acquisition_handoff(
            _source_plan()
        )
        self.assertEqual((2, 4, 3, 3), (
            result.coverage.selected_player_month_count,
            result.coverage.scheduled_request_count,
            result.coverage.selected_deficit_player_game_opportunity_count,
            result.coverage.selected_known_overlap_game_opportunity_count,
        ))
        requests = [request for unit in result.units for request in unit.requests]
        self.assertEqual([1, 2, 3, 4], [item.global_sequence for item in requests])
        self.assertEqual(
            ["month_json", "month_pgn", "month_json", "month_pgn"],
            [item.response_kind for item in requests],
        )
        self.assertTrue(requests[0].canonical_url.endswith("/2026/08"))
        self.assertTrue(requests[1].canonical_url.endswith("/2026/08/pgn"))

    def test_exact_source_justification_is_retained_and_unselected_is_absent(self) -> None:
        result = handoff.plan_board_structure_operational_acquisition_handoff(
            _source_plan()
        )
        self.assertEqual(["alpha", "beta"], [item.source_unit.player_id for item in result.units])
        self.assertEqual(
            ("side-alpha-1", "side-alpha-2"),
            result.units[0].source_unit.target_structural_player_game_ids,
        )
        self.assertEqual(
            ("lineage-1",),
            result.units[0].source_unit.supporting_lineage_receipt_ids,
        )
        self.assertNotIn("gamma", handoff.render_board_structure_operational_acquisition_handoff_for_display(result))
        self.assertNotIn("delta", handoff.render_board_structure_operational_acquisition_handoff_for_display(result))

    def test_repeat_is_deterministic_and_reordered_source_ranks_refuse(self) -> None:
        first = handoff.plan_board_structure_operational_acquisition_handoff(
            _source_plan()
        )
        second = handoff.plan_board_structure_operational_acquisition_handoff(
            _source_plan()
        )
        self.assertEqual(first.handoff_id, second.handoff_id)
        self.assertEqual(first.to_mapping(), second.to_mapping())
        source = _source_plan()
        with self.assertRaises(
            handoff.BoardStructureOperationalAcquisitionHandoffError
        ):
            handoff.plan_board_structure_operational_acquisition_handoff(
                replace(source, ranked_units=tuple(reversed(source.ranked_units)))
            )

    def test_missing_duplicate_or_nonprefix_selection_refuses(self) -> None:
        source = _source_plan()
        mutations = (
            replace(source, ranked_units=source.ranked_units[1:]),
            replace(
                source,
                ranked_units=(
                    source.ranked_units[0],
                    replace(
                        source.ranked_units[1],
                        player_id="alpha",
                        month="2026-08",
                    ),
                    source.ranked_units[2],
                ),
            ),
            replace(
                source,
                ranked_units=(
                    replace(source.ranked_units[0], selection_status="not-selected-cap"),
                    source.ranked_units[1],
                    source.ranked_units[2],
                ),
            ),
        )
        for changed in mutations:
            with self.subTest(changed=changed.ranked_units[0].rank):
                with self.assertRaises(
                    handoff.BoardStructureOperationalAcquisitionHandoffError
                ):
                    handoff.plan_board_structure_operational_acquisition_handoff(
                        changed
                    )

    def test_request_checkpoint_and_store_key_tampering_refuses(self) -> None:
        result = handoff.plan_board_structure_operational_acquisition_handoff(
            _source_plan()
        )
        with self.assertRaises(
            handoff.BoardStructureOperationalAcquisitionHandoffError
        ):
            replace(result.units[0].requests[0], request_id="forged")
        for field in ("checkpoint_key", "store_binding_key"):
            forged_unit = replace(result.units[0], **{field: "forged"})
            with self.subTest(field=field):
                with self.assertRaises(
                    handoff.BoardStructureOperationalAcquisitionHandoffError
                ):
                    replace(result, units=(forged_unit, result.units[1]))

    def test_policy_cap_refuses_without_truncation(self) -> None:
        policy = handoff.BoardStructureOperationalAcquisitionHandoffPolicy(
            maximum_unit_count=1
        )
        with self.assertRaises(
            handoff.BoardStructureOperationalAcquisitionHandoffError
        ):
            handoff.plan_board_structure_operational_acquisition_handoff(
                _source_plan(), policy=policy
            )

    def test_claims_clocks_path_privacy_and_zero_io_are_honest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            before = tuple(Path(directory).iterdir())
            with mock.patch(
                "probability_lab.chesscom.urlopen",
                side_effect=AssertionError("network must not run"),
            ):
                result = handoff.plan_board_structure_operational_acquisition_handoff(
                    _source_plan()
                )
                rendered = handoff.render_board_structure_operational_acquisition_handoff_for_display(result)
            self.assertEqual(before, tuple(Path(directory).iterdir()))
        mapping = json.loads(rendered)
        claim = mapping["claim_boundary"]
        self.assertFalse(claim["acquisition_or_analysis_executed"])
        self.assertFalse(claim["engine_network_or_source_write_authorized"])
        self.assertFalse(claim["historical_operational_repair_possible"])
        self.assertFalse(claim["future_target_cutoff_invented"])
        self.assertNotIn("store_locator", _all_keys(mapping))
        self.assertNotIn("checkpoint_path", _all_keys(mapping))
        self.assertTrue(all(
            item["future_target_eligibility_status"]
            == "unknown-until-exact-retrieval-and-analysis-completion"
            for item in mapping["units"]
        ))

    def test_file_builder_replays_upstream_once(self) -> None:
        source_plan = object.__new__(source_v2.CohortSourceChunkPlanV2)
        with mock.patch.object(
            handoff,
            "build_board_structure_operational_expansion_from_file",
            return_value=_source_plan(),
        ) as build:
            result = handoff.build_board_structure_operational_acquisition_handoff_from_file(
                Path("/tmp/synthetic-manifest.json"),
                source_plan=source_plan,
                expansion_policy=expansion.DEFAULT_OPERATIONAL_EXPANSION_POLICY,
            )
        self.assertEqual(1, build.call_count)
        self.assertEqual(2, len(result.units))

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_OPERATIONAL_HANDOFF") == "1",
        "real read-only operational handoff smoke is opt-in",
    )
    def test_real_dry_run_handoff(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        before = source_v2._snapshot_manifest_and_generations(manifest)
        source_plan = source_v2.build_cohort_source_chunk_plan_v2_from_file(manifest)
        result = handoff.build_board_structure_operational_acquisition_handoff_from_file(
            manifest,
            source_plan=source_plan,
            expansion_policy=expansion.DEFAULT_OPERATIONAL_EXPANSION_POLICY,
        )
        after = source_v2._snapshot_manifest_and_generations(manifest)
        self.assertEqual((32, 64, 169, 169, 0), (
            result.coverage.selected_player_month_count,
            result.coverage.scheduled_request_count,
            result.coverage.selected_deficit_player_game_opportunity_count,
            result.coverage.selected_known_overlap_game_opportunity_count,
            result.coverage.historical_operational_repair_count,
        ))
        self.assertEqual(before.manifest_bytes, after.manifest_bytes)
        self.assertEqual(before.generation_rows, after.generation_rows)
        print("REAL_OPERATIONAL_HANDOFF=" + json.dumps({
            "coverage": result.coverage.to_mapping(),
            "handoff_id": result.handoff_id,
            "policy_id": result.policy.policy_id,
            "top_units": [
                {
                    "month": item.source_unit.month,
                    "player_id": item.source_unit.player_id,
                    "rank": item.source_unit.rank,
                }
                for item in result.units[:10]
            ],
        }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
