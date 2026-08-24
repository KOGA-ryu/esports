from __future__ import annotations

"""Adversarial acceptance for the four-way BoardStructure chunk consumer."""

from dataclasses import fields, replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from probability_lab import board_structure_chunk_exposure as chunk_v1_module
from probability_lab import board_structure_chunk_exposure_v2 as chunk_v2_module
from probability_lab import board_structure_exposure as board_module
from probability_lab import cohort_source_universe as standard_source_module
from probability_lab import cohort_source_universe_v2 as source_v2_module
from probability_lab.board_structure_chunk_exposure import (
    BoardStructureChunkExposureError,
    build_board_structure_chunk_exposure_from_file,
    render_board_structure_chunk_exposure_bytes,
    validate_board_structure_chunk_exposure_bytes,
)
from probability_lab.board_structure_chunk_exposure_v2 import (
    BoardStructureChunkAuthorityV2,
    BoardStructureChunkExposureEvidenceV2,
    BoardStructureChunkExposureV2Error,
    build_board_structure_chunk_exposure_v2_from_file,
    render_board_structure_chunk_exposure_v2_bytes,
    validate_board_structure_chunk_exposure_v2_bytes,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import ChessComCollector, ChessComEvidenceStore
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.cohort import CohortPlayer, load_cohort_manifest, write_cohort_manifest
from probability_lab.cohort_source_universe import (
    DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
    TARGET_CHUNK_RECEIPT_VERSION,
)
from probability_lab.cohort_source_universe_v2 import (
    CohortSourceChunkPlanV2,
    TARGET_CHUNK_RECEIPT_V2_VERSION,
    build_cohort_source_chunk_plan_v2_from_file,
)
from test_board_structure_chunk_exposure import (
    _EvilBytes,
    _cohort_source_for_username,
    _create_username_source_store,
    _one_game_chunk_plan,
    _prepare_manifest as _prepare_two_target_manifest,
    _raw_observation_path,
    _single_duplicate_source_bodies,
    _all_keys,
    _structurally_consistent_nested_evidence_forgery,
    _unchecked_dataclass_copy,
)
from test_chesscom_variant_quarantine import USERNAME, _first_pgn_only
from test_cohort import _manifest, _tree_snapshot
from test_cohort_source_universe_v2 import (
    _create_subset_store,
    _create_subset_v2_manifest,
    _subset_json_body,
)


def _chunk_id(plan: CohortSourceChunkPlanV2, index: int = 0) -> str:
    return plan.chunks[index]._chunk_receipt_id


def _q_manifest_with_distinct_exclusion(root: Path, *, suffix: int) -> Path:
    """Build the same standard target with a distinct Bughouse-only member."""

    root.mkdir(parents=True)
    payload = json.loads(_subset_json_body(exact_target=True))
    quarantine = payload["games"][1]
    quarantine["url"] = f"https://www.chess.com/game/live/100000{suffix:03d}"
    quarantine["uuid"] = f"00000000-0000-4000-8000-{suffix:012d}"
    json_body = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    store_path = (root / "source.sqlite3").resolve()
    _create_subset_store(
        store_path,
        username=USERNAME,
        json_body=json_body,
        pgn_body=_first_pgn_only().replace(
            b'[TimeControl "180+2"]',
            b'[TimeControl "180"]',
        ),
    )
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, _manifest(root, store_path))
    return manifest_path


def _measurement_signature(value: object) -> tuple[object, ...]:
    """Board-only facts, deliberately excluding source/acquisition lineage."""

    return tuple(
        (
            item.source_game_id,
            item.player_id,
            item.opponent_id,
            item.player_color,
            item.ply_count,
            item.source_position_count,
            item.player_move_count,
            item.opponent_move_count,
            item.uci_mainline_sha256,
            item.position_sequence_sha256,
            tuple(receipt._mapping() for receipt in item.binary_exposures),
            tuple(receipt._mapping() for receipt in item.binary_transitions),
            tuple(receipt._mapping() for receipt in item.material_exposures),
            item.material_transition._mapping(),
            item.castling_event._mapping(),
        )
        for item in value.player_games
    )


def _raw_path_for_manifest(manifest_path: Path) -> Path:
    manifest = load_cohort_manifest(manifest_path)
    player = manifest.players[0]
    source = player.sources[0]
    return _raw_observation_path(
        player.store_path,
        acquisition_id=source.json_acquisition_id,
    )


def _identified_evidence_bytes(mapping: dict[str, object]) -> bytes:
    content = {key: value for key, value in mapping.items() if key != "evidence_id"}
    mapping["evidence_id"] = semantic_id(
        chunk_v2_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
        content,
    )
    return (canonical_json(mapping) + "\n").encode("utf-8")


class BoardStructureChunkExposureV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.zero_root = (cls.root / "zero").resolve()
        cls.foreign_root = (cls.root / "foreign").resolve()
        cls.q_root = (cls.root / "ready-q").resolve()
        cls.zero_root.mkdir()
        cls.foreign_root.mkdir()
        cls.zero_manifest = _prepare_two_target_manifest(cls.zero_root)
        cls.foreign_manifest = _prepare_two_target_manifest(
            cls.foreign_root,
            permute_second_outcome_and_ratings=True,
        )
        cls.q_manifest = _create_subset_v2_manifest(
            cls.q_root,
            exact_target=True,
        )
        cls.invalid_q_manifests = tuple(
            _create_subset_v2_manifest(
                (cls.root / name).resolve(),
                **kwargs,
            )
            for name, kwargs in (
                ("null", {"embedded_pgn_state": "explicit_null"}),
                ("pgn-only", {"pgn_quarantine": True, "json_quarantine": False}),
                ("dual", {"pgn_quarantine": True}),
                ("unknown", {"variant": "crazyhouse"}),
            )
        )
        cls.chunk_policy = replace(
            DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            max_chunk_games=1,
        )
        cls.v1_plan = _one_game_chunk_plan(cls.zero_manifest)
        cls.v2_plan = build_cohort_source_chunk_plan_v2_from_file(
            cls.zero_manifest,
            policy=cls.chunk_policy,
        )
        cls.foreign_v2_plan = build_cohort_source_chunk_plan_v2_from_file(
            cls.foreign_manifest,
            policy=cls.chunk_policy,
        )
        cls.q_plan = build_cohort_source_chunk_plan_v2_from_file(cls.q_manifest)

        cls.v1_evidence = build_board_structure_chunk_exposure_from_file(
            cls.zero_manifest,
            source_plan=cls.v1_plan,
            chunk_receipt_id=cls.v1_plan.chunks[0].chunk_receipt_id,
        )
        cls.v2_evidence = build_board_structure_chunk_exposure_v2_from_file(
            cls.zero_manifest,
            source_plan=cls.v2_plan,
            chunk_receipt_v2_id=_chunk_id(cls.v2_plan),
        )
        cls.v2_raw = render_board_structure_chunk_exposure_v2_bytes(
            cls.v2_evidence
        )
        cls.q_evidence = build_board_structure_chunk_exposure_v2_from_file(
            cls.q_manifest,
            source_plan=cls.q_plan,
            chunk_receipt_v2_id=_chunk_id(cls.q_plan),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_zero_quarantine_is_exact_nested_v1_measurement_parity(self) -> None:
        old = self.v1_evidence
        new = self.v2_evidence
        self.assertEqual(
            tuple(item._mapping() for item in old.player_games),
            tuple(item._mapping() for item in new.player_games),
        )
        self.assertEqual(old.coverage._mapping(), new.coverage._mapping())
        self.assertEqual(old.policy.to_mapping(), new.policy.to_mapping())
        self.assertEqual(
            old.metric_registry.to_mapping(),
            new.metric_registry.to_mapping(),
        )
        self.assertEqual(
            old.supporting_source_projection._mapping(),
            new.supporting_source_projection._mapping(),
        )
        self.assertNotEqual(old.evidence_id, new.evidence_id)
        self.assertEqual(
            self.v1_plan.chunks[0].chunk_receipt_id,
            self.v2_plan.chunks[0].standard_chunk_receipt.chunk_receipt_id,
        )
        self.assertEqual(
            self.v1_plan.chunks[0].portable_membership_id,
            self.v2_plan.chunks[0].portable_membership_id,
        )

    def test_ready_quarantine_is_bound_but_produces_no_board_rows_or_resources(self) -> None:
        evidence = self.q_evidence
        authority = evidence.chunk_authority
        source = self.q_plan.source_universe
        quarantine_ids = {
            item.portable_exclusion.source_game_id
            for item in source.quarantine_exclusion_bindings
        }
        self.assertEqual(2, len(evidence.player_games))
        self.assertEqual(("black", "white"), tuple(
            item.player_color for item in evidence.player_games
        ))
        self.assertTrue(
            quarantine_ids.isdisjoint(
                {item.source_game_id for item in evidence.player_games}
            )
        )
        self.assertEqual(1, authority.resolved_quarantine_group_count)
        self.assertEqual(
            1,
            authority.resolved_quarantine_lineage_occurrence_count,
        )
        self.assertEqual(0, authority.fatal_unresolved_quarantine_record_count)
        self.assertFalse(authority.quarantine_exclusions_in_chunk)
        self.assertFalse(authority.quarantine_exclusions_define_reference_history)
        self.assertFalse(authority.quarantine_exclusions_are_board_rows)
        self.assertFalse(authority.chunk_membership_may_define_reference_history)
        self.assertTrue(authority.full_dual_source_universe_validated_before_filter)
        self.assertEqual(
            "after-complete-v2-plan-and-dual-source-replay-validation-v2",
            authority.target_filter_stage,
        )
        self.assertEqual(
            self.q_plan.source_universe.chronological_standard_universe.source_universe_id,
            authority.reference_history_universe_id,
        )
        self.assertNotEqual(
            authority.full_source_universe_id,
            authority.reference_history_universe_id,
        )
        chunk = self.q_plan.chunks[0].standard_chunk_receipt
        self.assertEqual(
            (chunk.ply_count, chunk.position_count),
            (
                evidence.coverage.total_ply_count,
                evidence.coverage.total_position_count,
            ),
        )
        standard_lineages = {
            item.lineage_receipt_id: item
            for item in source.chronological_standard_universe.lineages
        }
        quarantine_game_ids = {
            item.portable_exclusion.source_game_id
            for item in source.quarantine_exclusion_bindings
        }
        for row in evidence.player_games:
            self.assertNotIn(row.source_game_id, quarantine_game_ids)
            for lineage in row.source_lineages:
                matches = tuple(
                    item
                    for item in standard_lineages.values()
                    if item.source_game_id == lineage.source_game_id
                    and item.cohort_player_id == lineage.cohort_player_id
                    and item.json_acquisition_id == lineage.json_acquisition_id
                    and item.pgn_acquisition_id == lineage.pgn_acquisition_id
                )
                self.assertEqual(1, len(matches))
                self.assertEqual(matches[0].json_retrieved_at_utc,
                                 lineage.json_retrieved_at_utc)
                self.assertEqual(matches[0].pgn_retrieved_at_utc,
                                 lineage.pgn_retrieved_at_utc)
                self.assertEqual(matches[0].source_available_at_utc,
                                 lineage.source_available_at_utc)

    def test_truthful_nonzero_bundle_quarantine_counts_are_preserved(self) -> None:
        projection = self.q_evidence.supporting_source_projection
        self.assertEqual(1, len(projection.supporting_bundles))
        projected = projection.supporting_bundles[0]
        standard = self.q_plan.source_universe.chronological_standard_universe
        source_bundle = standard.bundles[0]
        self.assertEqual(1, projected.quarantined_source_game_count)
        self.assertEqual(1, source_bundle.json_quarantined_game_count)
        self.assertEqual(0, source_bundle.pgn_quarantined_game_count)
        self.assertEqual(1, source_bundle.quarantined_source_game_count)
        self.assertEqual(
            source_bundle.admitted_standard_game_lineage_count,
            projected.admitted_standard_game_count,
        )

    def test_unresolved_quarantine_shapes_block_before_legal_board_replay(self) -> None:
        for manifest_path in self.invalid_q_manifests:
            with (
                self.subTest(manifest_path=manifest_path),
                mock.patch.object(
                    chunk_v2_module,
                    "replay_uci_positions",
                    side_effect=AssertionError("unresolved source reached board replay"),
                ) as replay,
                self.assertRaises(BoardStructureChunkExposureV2Error),
            ):
                build_board_structure_chunk_exposure_v2_from_file(
                    manifest_path,
                    source_plan=self.q_plan,
                    chunk_receipt_v2_id=_chunk_id(self.q_plan),
                )
            replay.assert_not_called()

    def test_malformed_unknown_and_inner_v1_chunk_ids_refuse_before_board_replay(self) -> None:
        requested_ids = (
            "malformed",
            TARGET_CHUNK_RECEIPT_V2_VERSION + ":" + "f" * 64,
            TARGET_CHUNK_RECEIPT_VERSION + ":" + "f" * 64,
            self.v1_plan.chunks[0].chunk_receipt_id,
        )
        for requested in requested_ids:
            with (
                self.subTest(requested=requested),
                mock.patch.object(
                    chunk_v2_module,
                    "replay_uci_positions",
                    side_effect=AssertionError("invalid chunk reached board replay"),
                ) as replay,
                self.assertRaises(BoardStructureChunkExposureV2Error),
            ):
                build_board_structure_chunk_exposure_v2_from_file(
                    self.zero_manifest,
                    source_plan=self.v2_plan,
                    chunk_receipt_v2_id=requested,
                )
            replay.assert_not_called()

    def test_foreign_plan_and_unselected_standard_or_quarantine_mutation_refuse(self) -> None:
        with (
            mock.patch.object(chunk_v2_module, "replay_uci_positions") as replay,
            self.assertRaises(BoardStructureChunkExposureV2Error),
        ):
            build_board_structure_chunk_exposure_v2_from_file(
                self.zero_manifest,
                source_plan=self.foreign_v2_plan,
                chunk_receipt_v2_id=_chunk_id(self.foreign_v2_plan),
            )
        replay.assert_not_called()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_two_target_manifest(root)
            plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path,
                policy=self.chunk_policy,
            )
            raw_path = _raw_path_for_manifest(manifest_path)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][1]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with (
                mock.patch.object(chunk_v2_module, "replay_uci_positions") as replay,
                self.assertRaises(BoardStructureChunkExposureV2Error),
            ):
                build_board_structure_chunk_exposure_v2_from_file(
                    manifest_path,
                    source_plan=plan,
                    chunk_receipt_v2_id=_chunk_id(plan),
                )
            replay.assert_not_called()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _create_subset_v2_manifest(
                root / "ready-q",
                exact_target=True,
            )
            plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
            raw_path = _raw_path_for_manifest(manifest_path)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][1]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with (
                mock.patch.object(chunk_v2_module, "replay_uci_positions") as replay,
                self.assertRaises(BoardStructureChunkExposureV2Error),
            ):
                build_board_structure_chunk_exposure_v2_from_file(
                    manifest_path,
                    source_plan=plan,
                    chunk_receipt_v2_id=_chunk_id(plan),
                )
            replay.assert_not_called()

    def test_quarantine_only_change_binds_root_while_board_measurements_stay_equal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            first_path = _q_manifest_with_distinct_exclusion(root / "first", suffix=11)
            second_path = _q_manifest_with_distinct_exclusion(root / "second", suffix=12)
            first_plan = build_cohort_source_chunk_plan_v2_from_file(first_path)
            second_plan = build_cohort_source_chunk_plan_v2_from_file(second_path)
            first = build_board_structure_chunk_exposure_v2_from_file(
                first_path,
                source_plan=first_plan,
                chunk_receipt_v2_id=_chunk_id(first_plan),
            )
            second = build_board_structure_chunk_exposure_v2_from_file(
                second_path,
                source_plan=second_plan,
                chunk_receipt_v2_id=_chunk_id(second_plan),
            )
            first_evidence_id = first.evidence_id
            second_evidence_id = second.evidence_id
            first_clocks = tuple(
                (
                    lineage.json_retrieved_at_utc,
                    lineage.pgn_retrieved_at_utc,
                    lineage.game_end_utc,
                    lineage.source_available_at_utc,
                )
                for lineage in first.player_games[0].source_lineages
            )
            second_clocks = tuple(
                (
                    lineage.json_retrieved_at_utc,
                    lineage.pgn_retrieved_at_utc,
                    lineage.game_end_utc,
                    lineage.source_available_at_utc,
                )
                for lineage in second.player_games[0].source_lineages
            )

        self.assertEqual(_measurement_signature(first), _measurement_signature(second))
        self.assertNotEqual(
            first.chunk_authority.source_quarantine_receipt_id,
            second.chunk_authority.source_quarantine_receipt_id,
        )
        self.assertNotEqual(first.chunk_authority.full_source_universe_id,
                            second.chunk_authority.full_source_universe_id)
        self.assertNotEqual(first_evidence_id, second_evidence_id)
        self.assertEqual(first_clocks, second_clocks)

    def test_selected_outcome_and_postgame_rating_permutation_is_measurement_blind(self) -> None:
        base_chunk = self.v2_plan.chunks[1]
        foreign_chunk = self.foreign_v2_plan.chunks[1]
        self.assertEqual(
            base_chunk.standard_chunk_receipt.member_source_game_ids,
            foreign_chunk.standard_chunk_receipt.member_source_game_ids,
        )
        base = build_board_structure_chunk_exposure_v2_from_file(
            self.zero_manifest,
            source_plan=self.v2_plan,
            chunk_receipt_v2_id=_chunk_id(self.v2_plan, 1),
        )
        foreign = build_board_structure_chunk_exposure_v2_from_file(
            self.foreign_manifest,
            source_plan=self.foreign_v2_plan,
            chunk_receipt_v2_id=_chunk_id(self.foreign_v2_plan, 1),
        )
        self.assertEqual(_measurement_signature(base), _measurement_signature(foreign))
        self.assertNotEqual(base.chunk_authority.source_chunk_plan_v2_id,
                            foreign.chunk_authority.source_chunk_plan_v2_id)
        self.assertNotEqual(base.evidence_id, foreign.evidence_id)
        public_keys = _all_keys(base.to_mapping()) | _all_keys(foreign.to_mapping())
        self.assertNotIn("result", public_keys)
        self.assertNotIn("white_rating_postgame_observed", public_keys)
        self.assertNotIn("black_rating_postgame_observed", public_keys)

    def test_authority_and_claim_boundary_bind_every_outer_and_inner_fact(self) -> None:
        evidence = self.q_evidence
        authority = evidence.chunk_authority
        plan = self.q_plan
        source = plan.source_universe
        standard = source.chronological_standard_universe
        partition = plan.partition_decision
        chunk = plan.chunks[0]
        standard_chunk = chunk.standard_chunk_receipt
        self.assertEqual(
            (
                semantic_id(
                    source_v2_module.SOURCE_CHUNK_PLAN_V2_VERSION,
                    plan._unchecked_content_mapping(),
                ),
                source._full_source_universe_id,
                standard.source_universe_id,
                partition._partition_decision_id,
                partition.standard_partition_decision.partition_decision_id,
                chunk.portable_membership_id,
                chunk._chunk_receipt_id,
                standard_chunk.chunk_receipt_id,
                chunk.chunk_index,
                standard_chunk.member_source_game_ids,
                source.quarantine_receipt.policy.policy_id,
                source_v2_module._structural_quarantine_receipt_id(
                    source.quarantine_receipt
                ),
                source.coverage.resolved_quarantine_group_count,
                source.coverage.resolved_quarantine_lineage_occurrence_count,
                source.coverage.fatal_unresolved_record_count,
                chunk.chronological_standard_universe_id,
            ),
            (
                authority.source_chunk_plan_v2_id,
                authority.full_source_universe_id,
                authority.chronological_standard_universe_id,
                authority.portable_partition_decision_v2_id,
                authority.standard_partition_decision_id,
                authority.portable_membership_id,
                authority.chunk_receipt_v2_id,
                authority.standard_chunk_receipt_id,
                authority.chunk_index,
                authority.member_source_game_ids,
                authority.source_quarantine_policy_id,
                authority.source_quarantine_receipt_id,
                authority.resolved_quarantine_group_count,
                authority.resolved_quarantine_lineage_occurrence_count,
                authority.fatal_unresolved_quarantine_record_count,
                authority.reference_history_universe_id,
            ),
        )
        self.assertEqual(
            (False, False, False, False, True),
            (
                authority.quarantine_exclusions_in_chunk,
                authority.quarantine_exclusions_define_reference_history,
                authority.quarantine_exclusions_are_board_rows,
                authority.chunk_membership_may_define_reference_history,
                authority.full_dual_source_universe_validated_before_filter,
            ),
        )
        claim = evidence.to_mapping()["claim_boundary"]
        expected_false = (
            "game_outcomes_or_postgame_ratings_projected",
            "operational_availability_claimed",
            "quarantine_exclusions_are_board_rows",
            "quarantine_exclusions_define_reference_history",
            "quarantine_exclusions_enter_chunk_resources",
            "statistical_sufficiency_or_effective_sample_size_claimed",
            "target_game_board_measurements_are_same_game_pregame_features",
            "transfer_claimed",
        )
        for name in expected_false:
            self.assertIs(False, claim[name], name)
        self.assertTrue(claim["complete_four_way_source_universe_validated_before_filter"])
        self.assertTrue(claim["chronological_standard_universe_alone_defines_possible_history"])

    def test_target_order_reciprocity_lineages_bundle_union_and_coverage_are_exact(self) -> None:
        evidence = self.v2_evidence
        chunk = self.v2_plan.chunks[0].standard_chunk_receipt
        self.assertEqual(
            chunk.member_source_game_ids,
            evidence.chunk_authority.member_source_game_ids,
        )
        self.assertEqual(
            tuple(chunk.member_source_game_ids),
            tuple(dict.fromkeys(item.source_game_id for item in evidence.player_games)),
        )
        for source_game_id in chunk.member_source_game_ids:
            rows = tuple(
                item for item in evidence.player_games
                if item.source_game_id == source_game_id
            )
            self.assertEqual(("black", "white"), tuple(item.player_color for item in rows))
            self.assertEqual(rows[0].player_id, rows[1].opponent_id)
            self.assertEqual(rows[1].player_id, rows[0].opponent_id)
            self.assertEqual(rows[0].source_lineages, rows[1].source_lineages)
        used_bundles = {
            lineage.bundle_projection_id
            for item in evidence.player_games[::2]
            for lineage in item.source_lineages
        }
        self.assertEqual(
            used_bundles,
            {
                item.bundle_projection_id
                for item in evidence.supporting_source_projection.supporting_bundles
            },
        )
        self.assertEqual(chunk.lineage_count, evidence.coverage.source_game_lineage_count)
        self.assertEqual(chunk.bundle_count, evidence.coverage.source_bundle_count)
        self.assertEqual(chunk.game_count, evidence.coverage.admitted_game_count)

    def test_duplicate_standard_group_preserves_two_lineages_and_bundle_union(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            first_store = (root / "hikaru.sqlite3").resolve()
            second_store = (root / "opponent.sqlite3").resolve()
            json_body, pgn_body = _single_duplicate_source_bodies()
            _create_username_source_store(
                first_store,
                username=USERNAME,
                json_body=json_body,
                pgn_body=pgn_body,
            )
            _create_username_source_store(
                second_store,
                username="opponent-one",
                json_body=json_body,
                pgn_body=pgn_body,
            )
            primary = _manifest(root, first_store)
            manifest = replace(
                primary,
                players=tuple(sorted(
                    (
                        primary.players[0],
                        CohortPlayer(
                            username="opponent-one",
                            store_path=second_store,
                            sources=(
                                _cohort_source_for_username(
                                    second_store,
                                    username="opponent-one",
                                ),
                            ),
                        ),
                    ),
                    key=lambda item: item.username,
                )),
            )
            manifest_path = (root / "cohort.json").resolve()
            write_cohort_manifest(manifest_path, manifest)
            plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
            evidence = build_board_structure_chunk_exposure_v2_from_file(
                manifest_path,
                source_plan=plan,
                chunk_receipt_v2_id=_chunk_id(plan),
            )
            raw = render_board_structure_chunk_exposure_v2_bytes(evidence)
            replayed = validate_board_structure_chunk_exposure_v2_bytes(
                raw,
                manifest_path=manifest_path,
                source_plan=plan,
            )

        self.assertEqual(1, plan.source_universe.coverage.standard_unique_group_count)
        self.assertEqual(2, plan.source_universe.coverage.standard_lineage_occurrence_count)
        self.assertEqual(2, evidence.coverage.source_bundle_count)
        self.assertEqual(2, evidence.coverage.source_game_lineage_count)
        self.assertEqual(2, len(evidence.player_games))
        self.assertEqual(
            evidence.player_games[0].source_lineages,
            evidence.player_games[1].source_lineages,
        )
        self.assertEqual(2, len(evidence.player_games[0].source_lineages))
        self.assertEqual(
            {
                lineage.bundle_projection_id
                for lineage in evidence.player_games[0].source_lineages
            },
            {
                bundle.bundle_projection_id
                for bundle in evidence.supporting_source_projection.supporting_bundles
            },
        )
        self.assertEqual(
            evidence._unchecked_content_mapping(),
            replayed._unchecked_content_mapping(),
        )

    def test_full_dual_replay_and_chunk_resolution_precede_any_board_replay(self) -> None:
        events: list[str] = []
        original_fresh = chunk_v2_module._fresh_plan_and_replay_v2
        original_select = chunk_v2_module._select_chunk_v2
        original_replay = chunk_v2_module.replay_uci_positions

        def fresh(*args: object, **kwargs: object):
            events.append("fresh")
            return original_fresh(*args, **kwargs)

        def select(*args: object, **kwargs: object):
            self.assertIn("fresh", events)
            events.append("select")
            return original_select(*args, **kwargs)

        def replay(*args: object, **kwargs: object):
            self.assertEqual(["fresh", "select"], events[:2])
            events.append("board")
            return original_replay(*args, **kwargs)

        with (
            mock.patch.object(chunk_v2_module, "_fresh_plan_and_replay_v2", side_effect=fresh),
            mock.patch.object(chunk_v2_module, "_select_chunk_v2", side_effect=select),
            mock.patch.object(chunk_v2_module, "replay_uci_positions", side_effect=replay),
        ):
            built = build_board_structure_chunk_exposure_v2_from_file(
                self.zero_manifest,
                source_plan=self.v2_plan,
                chunk_receipt_v2_id=_chunk_id(self.v2_plan),
            )
        self.assertEqual(2, len(built.player_games))
        self.assertEqual("fresh", events[0])
        self.assertEqual("select", events[1])
        self.assertIn("board", events[2:])

    def test_private_preparation_serves_every_chunk_with_one_fresh_replay(self) -> None:
        original_fresh = chunk_v2_module._fresh_plan_and_replay_v2
        original_board_replay = chunk_v2_module.replay_uci_positions
        with (
            mock.patch.object(
                chunk_v2_module,
                "_fresh_plan_and_replay_v2",
                wraps=original_fresh,
            ) as fresh,
            mock.patch.object(
                chunk_v2_module,
                "replay_uci_positions",
                wraps=original_board_replay,
            ) as board_replay,
        ):
            prepared = (
                chunk_v2_module._prepare_board_structure_chunk_replay_v2_from_file(
                    self.zero_manifest,
                    source_plan=self.v2_plan,
                    policy=board_module.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
                )
            )
            self.assertEqual(1, fresh.call_count)
            board_replay.assert_not_called()
            expected_replayable_ids = tuple(
                item.source_game_id
                for item in prepared.source_plan.source_universe
                .chronological_standard_universe.games
                if item.source_replay_status == "replayable"
            )
            self.assertEqual(
                expected_replayable_ids,
                tuple(item.source_game_id for item in prepared.replayable_games),
            )
            self.assertEqual(
                set(expected_replayable_ids),
                set(prepared.replayable_games_by_source_game_id),
            )
            children = tuple(
                chunk_v2_module._derive_board_structure_chunk_exposure_v2_from_prepared(
                    prepared,
                    chunk_receipt_v2_id=chunk._chunk_receipt_id,
                )
                for chunk in prepared.source_plan.chunks
            )
        self.assertEqual(1, fresh.call_count)
        self.assertEqual(
            sum(chunk.standard_chunk_receipt.game_count for chunk in self.v2_plan.chunks),
            board_replay.call_count,
        )
        self.assertEqual(len(self.v2_plan.chunks), len(children))
        self.assertEqual(
            self.v2_evidence._unchecked_content_mapping(),
            children[0]._unchecked_content_mapping(),
        )
        with self.assertRaises(TypeError):
            prepared.replayable_games_by_source_game_id["forged"] = (  # type: ignore[index]
                prepared.replayable_games[0]
            )

    def test_public_builder_prepares_once_derives_once_and_keeps_golden(self) -> None:
        original_prepare = (
            chunk_v2_module._prepare_board_structure_chunk_replay_v2_from_file
        )
        original_derive = (
            chunk_v2_module._derive_board_structure_chunk_exposure_v2_from_prepared
        )
        with (
            mock.patch.object(
                chunk_v2_module,
                "_prepare_board_structure_chunk_replay_v2_from_file",
                wraps=original_prepare,
            ) as prepare,
            mock.patch.object(
                chunk_v2_module,
                "_derive_board_structure_chunk_exposure_v2_from_prepared",
                wraps=original_derive,
            ) as derive,
        ):
            built = build_board_structure_chunk_exposure_v2_from_file(
                self.zero_manifest,
                source_plan=self.v2_plan,
                chunk_receipt_v2_id=_chunk_id(self.v2_plan),
            )
        self.assertEqual(1, prepare.call_count)
        self.assertEqual(1, derive.call_count)
        _, raw = chunk_v2_module._identified_canonical_json_bytes(
            chunk_v2_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            "evidence_id",
            built._unchecked_content_mapping(),
        )
        self.assertEqual(
            "chess-board-structure-chunk-exposure-evidence-v2:"
            "6dc2edfcead9adb6239967866c5e5f905595c7bb017a2a4211b3c891006a36fd",
            semantic_id(
                chunk_v2_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                built._unchecked_content_mapping(),
            ),
        )
        self.assertEqual(
            "b68445a9b5416d3b7e44eb48d7d50160b4bbc78da54da0a24083b66558a0908b",
            sha256(raw).hexdigest(),
        )
        self.assertEqual(59_315, len(raw))
        self.assertEqual(self.v2_raw, raw)

    def test_missing_duplicate_neutral_and_uci_carrier_attacks_fail_closed(self) -> None:
        rebuilt, replayed = chunk_v2_module._fresh_plan_and_replay_v2(
            self.zero_manifest,
            self.v2_plan,
        )
        selected_id = rebuilt.chunks[0].standard_chunk_receipt.member_source_game_ids[0]
        target = next(item for item in replayed if item.source_game_id == selected_id)
        missing = tuple(item for item in replayed if item.source_game_id != selected_id)
        conflicting_duplicate = (*replayed, replace(
            target,
            canonical_game_url="https://www.chess.com/game/live/999999991",
        ))
        neutral_conflict = tuple(
            replace(
                item,
                canonical_game_url="https://www.chess.com/game/live/999999992",
            )
            if item.source_game_id == selected_id
            else item
            for item in replayed
        )
        changed_moves = (
            "d2d4",
            *target.uci_game.moves[1:],
        )
        uci_conflict = tuple(
            replace(item, uci_game=replace(item.uci_game, moves=changed_moves))
            if item.source_game_id == selected_id
            else item
            for item in replayed
        )
        for label, carried in (
            ("missing", missing),
            ("duplicate", conflicting_duplicate),
            ("neutral", neutral_conflict),
            ("uci-hash", uci_conflict),
        ):
            with (
                self.subTest(label=label),
                mock.patch.object(
                    chunk_v2_module,
                    "_fresh_plan_and_replay_v2",
                    return_value=(rebuilt, carried),
                ),
                mock.patch.object(chunk_v2_module, "replay_uci_positions") as board_replay,
                self.assertRaises(BoardStructureChunkExposureV2Error),
            ):
                build_board_structure_chunk_exposure_v2_from_file(
                    self.zero_manifest,
                    source_plan=self.v2_plan,
                    chunk_receipt_v2_id=_chunk_id(self.v2_plan),
                )
            board_replay.assert_not_called()

    def test_illegal_carried_uci_reaches_and_fails_exact_legal_replay(self) -> None:
        rebuilt, replayed = chunk_v2_module._fresh_plan_and_replay_v2(
            self.zero_manifest,
            self.v2_plan,
        )
        selected_id = rebuilt.chunks[0].standard_chunk_receipt.member_source_game_ids[0]
        target = next(item for item in replayed if item.source_game_id == selected_id)
        illegal_moves = ("e2e5", *target.uci_game.moves[1:])
        illegal_game = replace(
            target,
            uci_game=replace(target.uci_game, moves=illegal_moves),
        )
        carried = tuple(
            illegal_game if item.source_game_id == selected_id else item
            for item in replayed
        )
        standard = rebuilt.source_universe.chronological_standard_universe
        receipt = next(item for item in standard.games if item.source_game_id == selected_id)
        forged_receipt = _unchecked_dataclass_copy(
            receipt,
            source_facts_sha256=standard_source_module._hash_mapping(
                board_module._source_neutral_mapping(illegal_game)
            ),
            uci_mainline_sha256=standard_source_module._hash_mapping(
                list(illegal_moves)
            ),
        )
        forged_standard = _unchecked_dataclass_copy(
            standard,
            games=tuple(
                forged_receipt if item.source_game_id == selected_id else item
                for item in standard.games
            ),
        )
        forged_source = _unchecked_dataclass_copy(
            rebuilt.source_universe,
            chronological_standard_universe=forged_standard,
        )
        forged_plan = _unchecked_dataclass_copy(
            rebuilt,
            source_universe=forged_source,
        )
        with (
            mock.patch.object(
                chunk_v2_module,
                "_fresh_plan_and_replay_v2",
                return_value=(forged_plan, carried),
            ),
            mock.patch.object(
                chunk_v2_module,
                "_authority_from_plan",
                return_value=self.v2_evidence.chunk_authority,
            ),
            mock.patch.object(
                chunk_v2_module,
                "replay_uci_positions",
                wraps=chunk_v2_module.replay_uci_positions,
            ) as board_replay,
            self.assertRaisesRegex(
                BoardStructureChunkExposureV2Error,
                "legal UCI replay failed",
            ),
        ):
            build_board_structure_chunk_exposure_v2_from_file(
                self.zero_manifest,
                source_plan=self.v2_plan,
                chunk_receipt_v2_id=_chunk_id(self.v2_plan),
            )
        self.assertEqual(1, board_replay.call_count)

    def test_source_generation_or_manifest_drift_refuses_before_board_replay(self) -> None:
        stable = source_v2_module._snapshot_manifest_and_generations(
            self.zero_manifest
        )
        changed = replace(stable, manifest_bytes=stable.manifest_bytes + b" ")
        for sequence in ((stable, changed), (changed, stable)):
            with (
                mock.patch.object(
                    source_v2_module,
                    "_snapshot_manifest_and_generations",
                    side_effect=sequence,
                ),
                mock.patch.object(chunk_v2_module, "replay_uci_positions") as replay,
                self.assertRaises(BoardStructureChunkExposureV2Error),
            ):
                build_board_structure_chunk_exposure_v2_from_file(
                    self.zero_manifest,
                    source_plan=self.v2_plan,
                    chunk_receipt_v2_id=_chunk_id(self.v2_plan),
                )
            replay.assert_not_called()

    def test_v1_v2_evidence_roots_and_source_chunk_ids_are_mutually_rejected(self) -> None:
        old_raw = render_board_structure_chunk_exposure_bytes(self.v1_evidence)
        with self.assertRaises(BoardStructureChunkExposureV2Error):
            validate_board_structure_chunk_exposure_v2_bytes(
                old_raw,
                manifest_path=self.zero_manifest,
                source_plan=self.v2_plan,
            )
        with self.assertRaises(BoardStructureChunkExposureError):
            validate_board_structure_chunk_exposure_bytes(
                self.v2_raw,
                manifest_path=self.zero_manifest,
                source_plan=self.v1_plan,
            )

    def test_hostile_noncanonical_oversized_and_schema_bytes_refuse_before_source(self) -> None:
        parsed = json.loads(self.v2_raw)
        parsed["extra"] = True
        invalid = (
            _EvilBytes(self.v2_raw.decode("utf-8")),
            self.v2_raw[:-1],
            json.dumps(parsed, separators=(",", ":")).encode("utf-8") + b"\n",
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode("utf-8"),
            ("[" * 40 + "0" + "]" * 40).encode("utf-8"),
            b'"\\ud800"\n',
            b"\xff",
            b"x" * (chunk_v2_module.MAX_CHUNK_ARTIFACT_BYTES_V2 + 1),
        )
        with mock.patch.object(
            chunk_v2_module,
            "_build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("hostile bytes started source replay"),
        ) as rebuild:
            for raw in invalid:
                with self.subTest(raw=bytes(raw)[:20]), self.assertRaises(
                    BoardStructureChunkExposureV2Error
                ):
                    validate_board_structure_chunk_exposure_v2_bytes(
                        raw,
                        manifest_path=self.zero_manifest,
                        source_plan=self.v2_plan,
                    )
        rebuild.assert_not_called()

    def test_nested_extra_and_missing_schema_fields_refuse_before_source_replay(self) -> None:
        mutations = []
        value = json.loads(self.v2_raw)
        value["player_games"][0]["unexpected"] = "forged"
        mutations.append(value)
        value = json.loads(self.v2_raw)
        del value["player_games"][0]["rated"]
        mutations.append(value)
        value = json.loads(self.v2_raw)
        value["player_games"][0]["source_lineages"][0]["unexpected"] = False
        mutations.append(value)
        value = json.loads(self.v2_raw)
        value["supporting_source_projection"]["supporting_bundles"][0][
            "unexpected"
        ] = 0
        mutations.append(value)
        value = json.loads(self.v2_raw)
        del value["coverage"]["total_ply_count"]
        mutations.append(value)
        for path in (
            ("chunk_authority", "authority_id"),
            ("coverage", "coverage_id"),
            ("player_games", 0, "structural_player_game_id"),
            ("player_games", 0, "source_lineages", 0, "lineage_id"),
            (
                "supporting_source_projection",
                "supporting_bundles",
                0,
                "bundle_projection_id",
            ),
        ):
            value = json.loads(self.v2_raw)
            target: object = value
            for component in path[:-1]:
                target = target[component]
            identifier = target[path[-1]]
            target[path[-1]] = identifier.rsplit(":", 1)[0] + ":" + "0" * 64
            mutations.append(value)

        with mock.patch.object(
            chunk_v2_module,
            "_build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("nested schema defect started source replay"),
        ) as rebuild:
            for mapping in mutations:
                raw = _identified_evidence_bytes(mapping)
                with self.subTest(keys=list(mapping)), self.assertRaises(
                    BoardStructureChunkExposureV2Error
                ):
                    validate_board_structure_chunk_exposure_v2_bytes(
                        raw,
                        manifest_path=self.zero_manifest,
                        source_plan=self.v2_plan,
                    )
        rebuild.assert_not_called()

    def test_nested_scalar_types_and_bounds_refuse_before_source_replay(self) -> None:
        mutations: list[dict[str, object]] = []
        coverage_attacks = (
            ("total_ply_count", True),
            ("total_ply_count", board_module.MAX_PLIES + 1),
            ("total_position_count", board_module.MAX_POSITIONS + 1),
            ("source_game_lineage_count", board_module.MAX_GAME_LINEAGES + 1),
            ("source_bundle_count", board_module.MAX_SOURCE_BUNDLES + 1),
            ("player_game_count", board_module.MAX_PLAYER_GAMES + 1),
        )
        for field_name, bad_total in coverage_attacks:
            value = json.loads(self.v2_raw)
            coverage = value["coverage"]
            coverage[field_name] = bad_total
            coverage["coverage_id"] = semantic_id(
                board_module.BOARD_STRUCTURE_COVERAGE_VERSION,
                {
                    key: item
                    for key, item in coverage.items()
                    if key != "coverage_id"
                },
            )
            mutations.append(value)
        player_attacks = (
            ("ply_count", True),
            ("ply_count", board_module.MAX_GAME_PLIES + 1),
            ("source_position_count", board_module.MAX_GAME_POSITIONS + 1),
        )
        for field_name, bad_ply_count in player_attacks:
            value = json.loads(self.v2_raw)
            row = value["player_games"][0]
            row[field_name] = bad_ply_count
            row["structural_player_game_id"] = semantic_id(
                board_module.PLAYER_GAME_BOARD_STRUCTURE_VERSION,
                {
                    key: item
                    for key, item in row.items()
                    if key != "structural_player_game_id"
                },
            )
            mutations.append(value)
        value = json.loads(self.v2_raw)
        row = value["player_games"][0]
        row["source_lineages"] = row["source_lineages"] * (
            board_module.MAX_GAME_LINEAGES + 1
        )
        row["structural_player_game_id"] = semantic_id(
            board_module.PLAYER_GAME_BOARD_STRUCTURE_VERSION,
            {
                key: item
                for key, item in row.items()
                if key != "structural_player_game_id"
            },
        )
        mutations.append(value)
        value = json.loads(self.v2_raw)
        projection = value["supporting_source_projection"]
        projection["supporting_bundles"] = projection["supporting_bundles"] * (
            board_module.MAX_SOURCE_BUNDLES + 1
        )
        projection["projection_id"] = semantic_id(
            chunk_v1_module.CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION,
            {
                key: item
                for key, item in projection.items()
                if key != "projection_id"
            },
        )
        mutations.append(value)

        with mock.patch.object(
            chunk_v2_module,
            "_build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("nested scalar defect started source replay"),
        ) as rebuild:
            for index, mapping in enumerate(mutations):
                with self.subTest(index=index), self.assertRaises(
                    BoardStructureChunkExposureV2Error
                ):
                    validate_board_structure_chunk_exposure_v2_bytes(
                        _identified_evidence_bytes(mapping),
                        manifest_path=self.zero_manifest,
                        source_plan=self.v2_plan,
                    )
        rebuild.assert_not_called()

    def test_public_root_authority_projection_player_game_and_lineage_forgery_fail_closed(self) -> None:
        foreign_full = self.foreign_v2_plan.source_universe._full_source_universe_id
        forged_authority = replace(
            self.v2_evidence.chunk_authority,
            full_source_universe_id=foreign_full,
        )
        forged_projection = replace(
            self.v2_evidence.supporting_source_projection,
            source_universe_id=(
                self.foreign_v2_plan.source_universe
                .chronological_standard_universe.source_universe_id
            ),
        )
        nested = _structurally_consistent_nested_evidence_forgery(
            self.v2_evidence
        )
        forged_values = (
            _unchecked_dataclass_copy(
                self.v2_evidence,
                chunk_authority=forged_authority,
            ),
            _unchecked_dataclass_copy(
                self.v2_evidence,
                supporting_source_projection=forged_projection,
            ),
            nested,
        )
        for forged in forged_values:
            for label, action in (
                ("id", lambda value=forged: value.evidence_id),
                ("mapping", forged.to_mapping),
                ("render", lambda value=forged: render_board_structure_chunk_exposure_v2_bytes(value)),
            ):
                with self.subTest(label=label, forged=type(forged).__name__), self.assertRaises(
                    BoardStructureChunkExposureV2Error
                ):
                    action()

        bypass = object.__new__(BoardStructureChunkExposureEvidenceV2)
        for item in fields(BoardStructureChunkExposureEvidenceV2):
            object.__setattr__(bypass, item.name, getattr(self.v2_evidence, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.zero_root / "missing.json").resolve(),
        )
        for action in (
            lambda: bypass.evidence_id,
            bypass.to_mapping,
            lambda: render_board_structure_chunk_exposure_v2_bytes(bypass),
        ):
            with self.assertRaises(BoardStructureChunkExposureV2Error):
                action()

        authority_bypass = object.__new__(BoardStructureChunkAuthorityV2)
        for item in fields(BoardStructureChunkAuthorityV2):
            object.__setattr__(
                authority_bypass,
                item.name,
                getattr(self.v2_evidence.chunk_authority, item.name),
            )
        object.__setattr__(authority_bypass, "target_filter_stage", "future")
        forged_root = _unchecked_dataclass_copy(
            self.v2_evidence,
            chunk_authority=authority_bypass,
        )
        with self.assertRaises(BoardStructureChunkExposureV2Error):
            forged_root.to_mapping()

    def test_count_position_lineage_and_final_artifact_bounds_refuse_without_truncation(self) -> None:
        coverage = self.v2_evidence.coverage
        for changes in (
            {"player_game_count": board_module.MAX_PLAYER_GAMES + 1},
            {"source_game_lineage_count": board_module.MAX_GAME_LINEAGES + 1},
            {"total_position_count": board_module.MAX_POSITIONS + 1},
            {"total_ply_count": board_module.MAX_PLIES + 1},
        ):
            with self.subTest(changes=changes), self.assertRaises(Exception):
                replace(coverage, **changes)

        with mock.patch.object(
            chunk_v2_module,
            "MAX_CHUNK_ARTIFACT_BYTES_V2",
            len(self.v2_raw) - 1,
        ):
            with self.assertRaises(BoardStructureChunkExposureV2Error):
                render_board_structure_chunk_exposure_v2_bytes(self.v2_evidence)

        too_many_rows = _unchecked_dataclass_copy(
            self.v2_evidence,
            player_games=(self.v2_evidence.player_games * (board_module.MAX_UNIQUE_GAMES + 1)),
        )
        with self.assertRaises(BoardStructureChunkExposureV2Error):
            too_many_rows.to_mapping()

    def test_relocation_is_path_neutral_and_public_bytes_hide_local_paths(self) -> None:
        manifest = load_cohort_manifest(self.zero_manifest)
        relocated_root = (self.zero_root / "relocated").resolve()
        relocated_root.mkdir()
        original_store = manifest.players[0].store_path
        relocated_store = (relocated_root / original_store.name).resolve()
        shutil.copy2(original_store, relocated_store)
        shutil.copytree(
            original_store.parent / f"{original_store.name}.evidence",
            relocated_store.parent / f"{relocated_store.name}.evidence",
        )
        relocated_manifest = replace(
            manifest,
            resolved_source_id="chess-cohort-resolved-sources-v1:" + "d" * 64,
            output_directory=relocated_root,
            players=(replace(manifest.players[0], store_path=relocated_store),),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated_plan = build_cohort_source_chunk_plan_v2_from_file(
            relocated_path,
            policy=self.chunk_policy,
        )
        relocated = build_board_structure_chunk_exposure_v2_from_file(
            relocated_path,
            source_plan=relocated_plan,
            chunk_receipt_v2_id=_chunk_id(relocated_plan),
        )
        relocated_raw = render_board_structure_chunk_exposure_v2_bytes(relocated)
        self.assertEqual(
            self.v2_evidence._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(self.v2_raw, relocated_raw)
        self.assertNotIn(str(self.root), self.v2_raw.decode("utf-8"))
        self.assertNotIn(str(relocated_root), relocated_raw.decode("utf-8"))

    def test_explicit_manifest_is_authority_not_the_plan_private_path(self) -> None:
        missing = (self.zero_root / "missing-private-plan.json").resolve()
        self.assertFalse(missing.exists())
        detached = replace(self.v2_plan, manifest_path=missing)
        accepted = build_board_structure_chunk_exposure_v2_from_file(
            self.zero_manifest,
            source_plan=detached,
            chunk_receipt_v2_id=_chunk_id(detached),
        )
        self.assertEqual(
            self.v2_evidence._unchecked_content_mapping(),
            accepted._unchecked_content_mapping(),
        )
        with (
            mock.patch.object(chunk_v2_module, "replay_uci_positions") as replay,
            self.assertRaises(BoardStructureChunkExposureV2Error),
        ):
            build_board_structure_chunk_exposure_v2_from_file(
                missing,
                source_plan=self.v2_plan,
                chunk_receipt_v2_id=_chunk_id(self.v2_plan),
            )
        replay.assert_not_called()

    def test_build_map_render_validate_are_read_only_and_start_no_external_work(self) -> None:
        before = _tree_snapshot(self.q_root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("consumer attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("consumer attempted engine evidence"),
            ) as engine,
            mock.patch(
                "probability_lab.performance_replay.read_persisted_performance_runs",
                side_effect=AssertionError("consumer read persisted engine evidence"),
            ) as persisted_engine,
            mock.patch.object(
                ChessComEvidenceStore,
                "__init__",
                side_effect=AssertionError("consumer constructed a source store"),
            ) as source_store,
            mock.patch.object(
                ChessComStandardSubsetEvidenceStore,
                "__init__",
                side_effect=AssertionError("consumer constructed a subset store"),
            ) as subset_store,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("consumer attempted writer"),
            ) as writer,
            mock.patch(
                "subprocess.Popen",
                side_effect=AssertionError("consumer attempted subprocess"),
            ) as process,
        ):
            value = build_board_structure_chunk_exposure_v2_from_file(
                self.q_manifest,
                source_plan=self.q_plan,
                chunk_receipt_v2_id=_chunk_id(self.q_plan),
            )
            value.to_mapping()
            raw = render_board_structure_chunk_exposure_v2_bytes(value)
            replayed = validate_board_structure_chunk_exposure_v2_bytes(
                raw,
                manifest_path=self.q_manifest,
                source_plan=self.q_plan,
            )
        self.assertEqual(
            value._unchecked_content_mapping(),
            replayed._unchecked_content_mapping(),
        )
        acquisition.assert_not_called()
        engine.assert_not_called()
        persisted_engine.assert_not_called()
        source_store.assert_not_called()
        subset_store.assert_not_called()
        writer.assert_not_called()
        process.assert_not_called()
        self.assertEqual(before, _tree_snapshot(self.q_root))
        self.assertFalse(tuple(self.q_root.rglob("*-wal")))
        self.assertFalse(tuple(self.q_root.rglob("*-shm")))
        self.assertFalse(tuple(self.q_root.rglob("*-journal")))


if __name__ == "__main__":
    unittest.main()
