from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import probability_lab.temporal_feature_readiness as readiness_module
from probability_lab.canonical import semantic_id
from probability_lab.temporal_evidence_store import (
    TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
    _build_store_plan_and_bytes,
)
from probability_lab.temporal_feature_readiness import (
    DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
    TEMPORAL_FEATURE_READINESS_AUDIT_VERSION,
    TemporalFeatureReadinessAudit,
    TemporalFeatureReadinessError,
    TemporalFeatureReadinessPolicy,
    _Game,
    _PlayerSlice,
    _audit_from_verified_store,
    _build_cohort_temporal_feature_readiness_projection_from_file,
    _earliest_complete_lineage_availability,
    _history_receipts,
    build_cohort_temporal_feature_readiness_from_file,
    build_temporal_feature_readiness_audit,
    render_temporal_feature_readiness_bytes,
    validate_temporal_feature_readiness_bytes,
)
from test_cohort import _prepare_derived_cohort, _tree_snapshot


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            nested
            for item in value.values()
            for nested in _keys(item)
        }
    if isinstance(value, list):
        return {nested for item in value for nested in _keys(item)}
    return set()


class TemporalFeatureReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        _, cls.manifest_path = _prepare_derived_cohort(cls.root)
        cls.work = cls.root / "readiness-work"
        cls.work.mkdir(mode=0o700)
        cls.before = _tree_snapshot(cls.root)
        cls.plan, cls.raw = _build_store_plan_and_bytes(
            cls.manifest_path,
            cls.work,
            policy=readiness_module.DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
        )
        cls.audit = _audit_from_verified_store(
            cls.plan,
            cls.raw,
            policy=DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
        )
        cls.after_build = _tree_snapshot(cls.root)
        cls.mapping = cls.audit.to_mapping()
        cls.after_mapping = _tree_snapshot(cls.root)
        cls.rendered = render_temporal_feature_readiness_bytes(cls.audit)
        cls.after_render = _tree_snapshot(cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_exact_outcome_blind_coverage_and_zero_write(self) -> None:
        self.assertEqual(self.before, self.after_build)
        self.assertEqual(self.before, self.after_mapping)
        self.assertEqual(self.before, self.after_render)
        self.assertEqual(2, self.audit.game_count)
        self.assertEqual(11, self.audit.decision_count)
        self.assertEqual(4, self.audit.target_side_count)
        self.assertEqual(3, len(self.audit.player_coverages))
        self.assertEqual(2, len(self.audit.pair_coverages))
        self.assertEqual(1, self.audit.retrospective_seen_prior_target_side_count)
        self.assertEqual(0, self.audit.operational_seen_prior_target_side_count)
        self.assertIn("operational_evidence_unavailable", self.audit.blockers)
        self.assertFalse(self.mapping["claim_boundary"]["feature_rows_constructed"])
        self.assertFalse(self.mapping["claim_boundary"]["game_outcomes_read"])
        self.assertFalse(
            self.mapping["claim_boundary"]["raw_decision_count_is_effective_sample_size"]
        )
        self.assertTrue(
            {
                "result",
                "rating",
                "fen",
                "pgn",
                "centipawn_loss",
                "probability",
                "outcome",
            }.isdisjoint(_keys(self.mapping))
        )
        self.assertNotIn(str(self.root), json.dumps(self.mapping))
        self.assertEqual(
            self.mapping["audit_id"],
            semantic_id(
                TEMPORAL_FEATURE_READINESS_AUDIT_VERSION,
                self.audit._unchecked_content_mapping(),
            ),
        )

    def test_strict_prior_equal_future_and_input_order_are_exact(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)

        def side(player: str, opponent: str, color: str) -> _PlayerSlice:
            return _PlayerSlice(
                player_id=player,
                opponent_id=opponent,
                color=color,
                decision_count=10,
                elapsed_observed_count=10,
                elapsed_missing_count=0,
                complete_clock_triplet_count=10,
                forced_decision_count=0,
                phase_counts=(("opening", 10),),
            )

        first = _Game(
            source_game_id="game-a",
            event_start_utc=start,
            game_end_utc=start + timedelta(minutes=10),
            complete_evidence_available_at_utc=start + timedelta(minutes=11),
            normalized_control_id="control-a",
            white_player_id="p1",
            black_player_id="p2",
            slices=(side("p1", "p2", "white"), side("p2", "p1", "black")),
        )
        equal = _Game(
            source_game_id="game-b",
            event_start_utc=start + timedelta(minutes=10),
            game_end_utc=start + timedelta(minutes=20),
            complete_evidence_available_at_utc=start + timedelta(minutes=21),
            normalized_control_id="control-a",
            white_player_id="p1",
            black_player_id="p3",
            slices=(side("p1", "p3", "white"), side("p3", "p1", "black")),
        )
        later = _Game(
            source_game_id="game-c",
            event_start_utc=start + timedelta(minutes=11),
            game_end_utc=start + timedelta(minutes=30),
            complete_evidence_available_at_utc=start + timedelta(minutes=31),
            normalized_control_id="control-a",
            white_player_id="p1",
            black_player_id="p4",
            slices=(side("p1", "p4", "white"), side("p4", "p1", "black")),
        )
        forward = _history_receipts(
            (first, equal, later),
            DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
        )
        reverse = _history_receipts(
            (later, equal, first),
            DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
        )
        self.assertEqual(forward, reverse)
        self.assertEqual(1, forward[0])
        self.assertEqual(1, forward[1])
        self.assertEqual(0, forward[2])
        window_10 = forward[-1][0]
        self.assertEqual(0, window_10.retrospective_all_history_target_side_count)
        self.assertEqual(
            0,
            window_10.retrospective_same_control_color_target_side_count,
        )
        self.assertEqual(0, window_10.operational_all_history_target_side_count)

        sequence = tuple(
            _Game(
                source_game_id=f"sequence-{index:02d}",
                event_start_utc=start + timedelta(days=index),
                game_end_utc=start + timedelta(days=index, minutes=1),
                complete_evidence_available_at_utc=(
                    start + timedelta(days=index, minutes=2)
                ),
                normalized_control_id="control-a",
                white_player_id="p1",
                black_player_id=f"opponent-{index:02d}",
                slices=(
                    side("p1", f"opponent-{index:02d}", "white"),
                    side(f"opponent-{index:02d}", "p1", "black"),
                ),
            )
            for index in range(11)
        )
        game_window_10 = _history_receipts(
            sequence,
            DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
        )[-1][0]
        self.assertEqual(10, game_window_10.game_window)
        self.assertEqual(
            1,
            game_window_10.retrospective_all_history_target_side_count,
        )
        self.assertEqual(
            1,
            game_window_10.retrospective_same_control_color_target_side_count,
        )
        self.assertEqual(1, game_window_10.operational_all_history_target_side_count)
        limit_policy = replace(
            DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
            same_control_color_history_limit=10,
        )
        limited = _history_receipts(sequence, limit_policy)
        self.assertEqual(1, limited[4])
        self.assertEqual(1, limited[5])

    def test_crossed_lineages_do_not_combine_availability_halves(self) -> None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        early = start + timedelta(minutes=1)
        late = start + timedelta(minutes=10)
        crossed = ((early, late), (late, early))

        self.assertEqual(
            late,
            _earliest_complete_lineage_availability(crossed),
        )
        self.assertEqual(
            late,
            _earliest_complete_lineage_availability(tuple(reversed(crossed))),
        )

        complete_earlier = (start + timedelta(minutes=2), start + timedelta(minutes=3))
        expanded = crossed + (complete_earlier,)
        self.assertEqual(
            complete_earlier[1],
            _earliest_complete_lineage_availability(expanded),
        )
        self.assertEqual(
            complete_earlier[1],
            _earliest_complete_lineage_availability(tuple(reversed(expanded))),
        )

    def test_relocation_policy_bounds_and_private_one_build_projection(self) -> None:
        relocated = self.root / "relocated-manifest.json"
        relocated.write_bytes(self.manifest_path.read_bytes())
        relocated.chmod(0o600)
        second_work = self.root / "second-work"
        second_work.mkdir(mode=0o700)
        second = build_cohort_temporal_feature_readiness_from_file(
            relocated,
            second_work,
        )
        self.assertEqual(
            self.audit._unchecked_content_mapping(),
            second._unchecked_content_mapping(),
        )

        bounded = replace(
            DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY,
            maximum_games=1,
        )
        with mock.patch.object(
            readiness_module,
            "render_temporal_evidence_store_bytes",
            side_effect=AssertionError("source replay started"),
        ) as replay:
            with self.assertRaisesRegex(
                TemporalFeatureReadinessError,
                "game bound fails before source replay",
            ):
                build_temporal_feature_readiness_audit(
                    self.plan,
                    policy=bounded,
                )
        replay.assert_not_called()

        with mock.patch.object(
            readiness_module,
            "_build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ) as build:
            projected = _build_cohort_temporal_feature_readiness_projection_from_file(
                self.manifest_path,
                self.work,
            )
        build.assert_called_once()
        self.assertEqual(self.mapping["audit_id"], projected["audit_id"])

    def test_public_mapping_render_and_bytes_fail_closed(self) -> None:
        forged = replace(
            self.audit,
            retrospective_seen_prior_target_side_count=(
                self.audit.retrospective_seen_prior_target_side_count + 1
            ),
        )
        with mock.patch.object(
            readiness_module,
            "_build_temporal_feature_readiness_audit",
            return_value=self.audit,
        ), self.assertRaisesRegex(
            TemporalFeatureReadinessError,
            "differs from complete source-store replay",
        ):
            forged.to_mapping()

        bypass = object.__new__(TemporalFeatureReadinessAudit)
        for item in fields(TemporalFeatureReadinessAudit):
            object.__setattr__(bypass, item.name, getattr(self.audit, item.name))
        object.__setattr__(bypass, "source_store_sha256", "f" * 64)
        with self.assertRaises(TemporalFeatureReadinessError):
            bypass.to_mapping()
        with self.assertRaises(TemporalFeatureReadinessError):
            _ = bypass.audit_id
        with self.assertRaises(TemporalFeatureReadinessError):
            render_temporal_feature_readiness_bytes(bypass)

        validate_temporal_feature_readiness_bytes(self.rendered, self.audit)
        with mock.patch.object(
            readiness_module,
            "render_temporal_feature_readiness_bytes",
            return_value=self.rendered,
        ), self.assertRaisesRegex(TemporalFeatureReadinessError, "differ"):
            validate_temporal_feature_readiness_bytes(self.rendered + b" ", self.audit)

        policy = object.__new__(TemporalFeatureReadinessPolicy)
        for item in fields(TemporalFeatureReadinessPolicy):
            object.__setattr__(
                policy,
                item.name,
                getattr(DEFAULT_TEMPORAL_FEATURE_READINESS_POLICY, item.name),
            )
        object.__setattr__(policy, "equality_rule", "caller-asserted-v1")
        with self.assertRaises(TemporalFeatureReadinessError):
            _ = policy.policy_id

    def test_source_plan_receipt_is_bound_without_local_paths(self) -> None:
        self.assertEqual(self.plan._store_id_value, self.audit.source_store_id)
        self.assertEqual(
            semantic_id(
                TEMPORAL_EVIDENCE_STORE_PLAN_VERSION,
                self.plan._unchecked_content_mapping(),
            ),
            self.audit.source_store_plan_id,
        )
        self.assertEqual(self.plan.expected_file_sha256, self.audit.source_store_sha256)
        self.assertEqual(self.plan.expected_file_bytes, self.audit.source_store_bytes)


if __name__ == "__main__":
    unittest.main()
