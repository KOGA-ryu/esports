from __future__ import annotations

from dataclasses import fields, replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from probability_lab.cohort_temporal_source_adapter import (
    DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
    CohortTemporalSourceAdapter,
    CohortTemporalSourceAdapterError,
    TemporalSourceAdapterPolicy,
    _build_cohort_temporal_source_audit_projection_from_file,
    _require_outcome_free_projection_agreement,
    build_cohort_temporal_source_adapter_from_file,
    render_cohort_temporal_source_adapter_manifest_bytes,
    validate_cohort_temporal_source_adapter_manifest_bytes,
)
from test_cohort import _prepare_derived_cohort, _tree_snapshot


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _all_keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _all_keys(item)}
    return set()


class CohortTemporalSourceAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.manifest, cls.manifest_path = _prepare_derived_cohort(cls.root)
        cls.before_build = _tree_snapshot(cls.root)
        cls.value = build_cohort_temporal_source_adapter_from_file(cls.manifest_path)
        cls.after_build = _tree_snapshot(cls.root)
        cls.mapping = cls.value.to_mapping()
        cls.after_mapping = _tree_snapshot(cls.root)
        cls.raw = render_cohort_temporal_source_adapter_manifest_bytes(cls.value)
        cls.after_render = _tree_snapshot(cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_exact_source_binding_is_outcome_free_and_read_only(self) -> None:
        self.assertEqual(self.before_build, self.after_build)
        self.assertEqual(self.before_build, self.after_mapping)
        self.assertEqual(self.before_build, self.after_render)
        self.assertEqual(2, self.value.coverage.acquisition_lineage_count)
        self.assertEqual(2, self.value.coverage.canonical_game_count)
        self.assertEqual(11, self.value.coverage.decision_count)
        self.assertEqual(11, self.value.coverage.source_availability_bound_count)
        self.assertEqual(11, self.value.coverage.move_evidence_identity_bound_count)
        self.assertEqual(0, self.value.coverage.move_quality_value_projected_count)
        self.assertEqual(
            "authenticated-descriptive-evidence-only",
            self.mapping["coverage"]["readiness_status"],
        )
        claim = self.mapping["claim_boundary"]
        self.assertTrue(claim["official_source_origin_replayed"])
        self.assertTrue(claim["candidate_inventory_replayed_from_manifest_stores"])
        self.assertFalse(claim["game_labels_projected"])
        self.assertFalse(claim["move_quality_values_projected"])
        forbidden = {
            "result",
            "outcome",
            "rating",
            "centipawn_loss",
            "wdl_loss_millionths",
            "severity",
            "best_move_uci",
            "pregame",
            "strictly_prior",
            "operational_eligible",
        }
        self.assertTrue(forbidden.isdisjoint(_all_keys(self.mapping)))
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))
        self.assertFalse(tuple(self.root.rglob("*-wal")))
        self.assertFalse(tuple(self.root.rglob("*-shm")))
        self.assertFalse(tuple(self.root.rglob("*-journal")))

    def test_every_decision_binds_exact_lineage_move_pair_and_distinct_clocks(self) -> None:
        for game in self.value.games:
            expected_pairs = tuple(
                sorted((item._binding_id, item.move_evidence_id) for item in game.lineages)
            )
            for decision in game.decisions:
                self.assertEqual(expected_pairs, decision.lineage_move_evidence_bindings)
                self.assertEqual(game.source_game_id, decision.source_game_id)
                self.assertEqual(
                    game.white_player_id if decision.player_color == "white" else game.black_player_id,
                    decision.player_id,
                )
            for lineage in game.lineages:
                self.assertLess(lineage.event_start_utc, lineage.game_end_utc)
                self.assertLessEqual(
                    lineage.game_end_utc,
                    lineage.source_temporal_available_at_utc,
                )
                self.assertLessEqual(
                    lineage.source_temporal_available_at_utc,
                    lineage.authenticated_temporal_available_at_utc,
                )
                self.assertGreaterEqual(
                    lineage.move_evidence_available_at_utc,
                    lineage.source_temporal_available_at_utc,
                )

    def test_duplicate_projection_conflict_is_a_hard_error(self) -> None:
        exact = (({"ply": 1, "elapsed_move_ms": 100},),) * 2
        _require_outcome_free_projection_agreement(exact)
        with self.assertRaisesRegex(
            CohortTemporalSourceAdapterError,
            "duplicate acquisitions contradict",
        ):
            _require_outcome_free_projection_agreement(
                (
                    ({"ply": 1, "elapsed_move_ms": 100},),
                    ({"ply": 1, "elapsed_move_ms": 101},),
                )
            )

    def test_public_mapping_replays_and_rejects_dataclass_and_object_new_forgery(self) -> None:
        game = self.value.games[0]
        decision = replace(game.decisions[0], elapsed_status="invented-but-structural")
        forged_game = replace(game, decisions=(decision, *game.decisions[1:]))
        forged = replace(self.value, games=(forged_game, *self.value.games[1:]))
        with self.assertRaisesRegex(
            CohortTemporalSourceAdapterError,
            "manifest/store replay",
        ):
            forged.to_mapping()

        bypass = object.__new__(CohortTemporalSourceAdapter)
        for item in fields(CohortTemporalSourceAdapter):
            object.__setattr__(bypass, item.name, getattr(self.value, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.root / "nonexistent-manifest.json").resolve(),
        )
        with self.assertRaises(CohortTemporalSourceAdapterError):
            bypass.to_mapping()

        policy = object.__new__(TemporalSourceAdapterPolicy)
        for item in fields(TemporalSourceAdapterPolicy):
            object.__setattr__(
                policy,
                item.name,
                getattr(DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY, item.name),
            )
        object.__setattr__(policy, "label_rule", "outcome-aware-v1")
        with self.assertRaises(CohortTemporalSourceAdapterError):
            _ = policy.policy_id

    def test_canonical_bytes_replay_and_strict_preflight(self) -> None:
        replayed = validate_cohort_temporal_source_adapter_manifest_bytes(
            self.raw,
            manifest_path=self.manifest_path,
        )
        self.assertEqual(
            self.value._unchecked_content_mapping(),
            replayed._unchecked_content_mapping(),
        )

        invalid = (
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode(),
            ("[" * 40 + "0" + "]" * 40).encode(),
        )
        with mock.patch(
            "probability_lab.cohort_temporal_source_adapter._build_cohort_temporal_source_adapter"
        ) as rebuild:
            for raw in invalid:
                with self.subTest(raw=raw[:20]):
                    with self.assertRaises(CohortTemporalSourceAdapterError):
                        validate_cohort_temporal_source_adapter_manifest_bytes(
                            raw,
                            manifest_path=self.manifest_path,
                        )
        rebuild.assert_not_called()

    def test_manifest_relocation_is_private_and_deterministic(self) -> None:
        alternate = self.root / "relocated" / "cohort.json"
        alternate.parent.mkdir()
        alternate.write_bytes(self.manifest_path.read_bytes())
        alternate.chmod(0o600)
        relocated = build_cohort_temporal_source_adapter_from_file(alternate)

        self.assertEqual(
            self.value._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertNotIn(str(alternate), json.dumps(relocated._unchecked_content_mapping()))

    def test_symlink_manifest_is_rejected(self) -> None:
        link = self.root / "linked-cohort.json"
        os.symlink(self.manifest_path, link)
        with self.assertRaises(CohortTemporalSourceAdapterError):
            build_cohort_temporal_source_adapter_from_file(link)

    def test_declared_lineage_bound_fails_before_candidate_replay(self) -> None:
        policy = replace(
            DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
            maximum_acquisition_lineages=1,
        )
        with mock.patch(
            "probability_lab.cohort_temporal_source_adapter._rebuild_cohort_game_candidate_inventory",
            side_effect=AssertionError("expensive candidate replay started"),
        ) as replay:
            with self.assertRaisesRegex(
                CohortTemporalSourceAdapterError,
                "declared lineages exceed policy before candidate replay",
            ):
                build_cohort_temporal_source_adapter_from_file(
                    self.manifest_path,
                    policy=policy,
                )
        replay.assert_not_called()

    def test_declared_minimum_decision_bound_fails_before_candidate_replay(self) -> None:
        policy = replace(
            DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
            maximum_decisions=3,
        )
        with mock.patch(
            "probability_lab.cohort_temporal_source_adapter._rebuild_cohort_game_candidate_inventory",
            side_effect=AssertionError("expensive candidate replay started"),
        ) as replay:
            with self.assertRaisesRegex(
                CohortTemporalSourceAdapterError,
                "minimum decisions exceed policy before candidate replay",
            ):
                build_cohort_temporal_source_adapter_from_file(
                    self.manifest_path,
                    policy=policy,
                )
        replay.assert_not_called()

    def test_private_cli_projection_builds_once_without_public_dto_replay(self) -> None:
        with (
            mock.patch(
                "probability_lab.cohort_temporal_source_adapter._build_cohort_temporal_source_adapter",
                return_value=self.value,
            ) as build,
            mock.patch.object(
                CohortTemporalSourceAdapter,
                "to_mapping",
                side_effect=AssertionError("public DTO replay started"),
            ),
        ):
            projection = _build_cohort_temporal_source_audit_projection_from_file(
                self.manifest_path
            )
        build.assert_called_once_with(
            self.manifest_path,
            policy=DEFAULT_TEMPORAL_SOURCE_ADAPTER_POLICY,
        )
        self.assertEqual(self.mapping["adapter_id"], projection["adapter_id"])
        self.assertEqual(self.mapping["coverage"], projection["coverage"])


if __name__ == "__main__":
    unittest.main()
