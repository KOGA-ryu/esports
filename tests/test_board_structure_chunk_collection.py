from __future__ import annotations

"""Adversarial acceptance for the compact all-chunk BoardStructure receipt."""

from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from probability_lab import board_structure_chunk_collection as collection_module
from probability_lab import board_structure_chunk_exposure_v2 as child_module
from probability_lab import cohort_source_universe_v2 as source_v2_module
from probability_lab.board_structure_chunk_collection import (
    BoardStructureChunkCollectionAuthorityV1,
    BoardStructureChunkCollectionCoverageV1,
    BoardStructureChunkCollectionEntryV1,
    BoardStructureChunkCollectionError,
    BoardStructureChunkCollectionPolicyV1,
    BoardStructureChunkCollectionReceiptV1,
    build_board_structure_chunk_collection_from_file,
    render_board_structure_chunk_collection_bytes,
    validate_board_structure_chunk_collection_bytes,
)
from probability_lab.board_structure_chunk_exposure_v2 import (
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
from probability_lab.cohort import load_cohort_manifest, write_cohort_manifest
from probability_lab.cohort_source_universe import (
    DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
    render_cohort_source_chunk_plan_v2_bytes,
)
from test_board_structure_chunk_exposure import (
    _EvilBytes,
    _SpoofStr,
    _prepare_manifest as _prepare_two_target_manifest,
    _two_target_source_bodies,
    _tree_snapshot,
    _unchecked_dataclass_copy,
)
from test_board_structure_chunk_exposure_v2 import (
    _measurement_signature,
    _raw_path_for_manifest,
)
from test_cohort_source_universe_v2 import _create_subset_v2_manifest
from test_cohort import _manifest
from test_performance_evidence import _create_source_store


def _sha_payload(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _chunk_id(plan: object, index: int) -> str:
    return plan.chunks[index]._chunk_receipt_id


def _child_player_keys(child: object) -> list[list[str]]:
    return [
        [row.source_game_id, row.player_color, row._structural_id]
        for row in child.player_games
    ]


def _identified_mapping_bytes(
    payload: dict[str, object],
    *,
    version: str,
    id_key: str,
) -> bytes:
    content = {key: value for key, value in payload.items() if key != id_key}
    payload[id_key] = semantic_id(version, content)
    return canonical_json(payload).encode("utf-8") + b"\n"


class _SpoofInt(int):
    pass


def _prepare_target_plus_replayable_nontarget_manifest(root: Path) -> Path:
    json_body, pgn_body = _two_target_source_bodies()
    payload = json.loads(json_body)
    payload["games"][1]["time_control"] = "300"
    store_path = (root / "source.sqlite3").resolve()
    _create_source_store(
        store_path,
        json_body=json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        pgn_body=pgn_body,
    )
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, _manifest(root, store_path))
    return manifest_path


class BoardStructureChunkCollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.base_root = (cls.root / "base").resolve()
        cls.foreign_root = (cls.root / "foreign").resolve()
        cls.q_root = (cls.root / "ready-q").resolve()
        cls.base_root.mkdir()
        cls.foreign_root.mkdir()
        cls.base_manifest = _prepare_two_target_manifest(cls.base_root)
        cls.foreign_manifest = _prepare_two_target_manifest(
            cls.foreign_root,
            permute_second_outcome_and_ratings=True,
        )
        cls.source_policy = replace(
            DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            max_chunk_games=1,
        )
        cls.plan = build_cohort_source_chunk_plan_v2_from_file(
            cls.base_manifest,
            policy=cls.source_policy,
        )
        cls.foreign_plan = build_cohort_source_chunk_plan_v2_from_file(
            cls.foreign_manifest,
            policy=cls.source_policy,
        )
        cls.receipt = build_board_structure_chunk_collection_from_file(
            cls.base_manifest,
            source_plan=cls.plan,
        )
        cls.raw = render_board_structure_chunk_collection_bytes(cls.receipt)
        cls.children = tuple(
            build_board_structure_chunk_exposure_v2_from_file(
                cls.base_manifest,
                source_plan=cls.plan,
                chunk_receipt_v2_id=_chunk_id(cls.plan, index),
            )
            for index in range(len(cls.plan.chunks))
        )
        cls.q_manifest = _create_subset_v2_manifest(
            cls.q_root,
            exact_target=True,
        )
        cls.q_plan = build_cohort_source_chunk_plan_v2_from_file(cls.q_manifest)
        cls.q_receipt = build_board_structure_chunk_collection_from_file(
            cls.q_manifest,
            source_plan=cls.q_plan,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_public_surface_and_versions_are_exact(self) -> None:
        self.assertEqual(
            {
                "BoardStructureChunkCollectionAuthorityV1",
                "BoardStructureChunkCollectionCoverageV1",
                "BoardStructureChunkCollectionEntryV1",
                "BoardStructureChunkCollectionError",
                "BoardStructureChunkCollectionPolicyV1",
                "BoardStructureChunkCollectionReceiptV1",
                "build_board_structure_chunk_collection_from_file",
                "render_board_structure_chunk_collection_bytes",
                "validate_board_structure_chunk_collection_bytes",
            },
            set(collection_module.__all__),
        )
        self.assertEqual(
            "chess-board-structure-chunk-collection-policy-v1",
            self.receipt.policy.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-chunk-collection-authority-v1",
            self.receipt.authority.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-chunk-collection-entry-v1",
            self.receipt.entries[0].contract_version,
        )
        self.assertEqual(
            "chess-board-structure-chunk-collection-coverage-v1",
            self.receipt.coverage.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-chunk-collection-receipt-v1",
            self.receipt.contract_version,
        )

    def test_one_preparation_consumes_every_plan_chunk_in_order_once(self) -> None:
        original_prepare = collection_module._prepare_board_structure_chunk_replay_v2_from_file
        original_derive = collection_module._derive_board_structure_chunk_exposure_v2_from_prepared
        prepared_ids: list[int] = []
        requested: list[str] = []

        def prepare(*args: object, **kwargs: object):
            value = original_prepare(*args, **kwargs)
            prepared_ids.append(id(value))
            return value

        def derive(prepared: object, *, chunk_receipt_v2_id: str):
            prepared_ids.append(id(prepared))
            requested.append(chunk_receipt_v2_id)
            return original_derive(
                prepared,
                chunk_receipt_v2_id=chunk_receipt_v2_id,
            )

        with (
            mock.patch.object(collection_module, "_prepare_board_structure_chunk_replay_v2_from_file", side_effect=prepare) as preparation,
            mock.patch.object(collection_module, "_derive_board_structure_chunk_exposure_v2_from_prepared", side_effect=derive) as derivation,
        ):
            rebuilt = build_board_structure_chunk_collection_from_file(
                self.base_manifest,
                source_plan=self.plan,
            )
        self.assertEqual(1, preparation.call_count)
        self.assertEqual(len(self.plan.chunks), derivation.call_count)
        self.assertEqual(
            [_chunk_id(self.plan, index) for index in range(len(self.plan.chunks))],
            requested,
        )
        self.assertEqual(1, len(set(prepared_ids)))
        self.assertEqual(self.receipt._unchecked_content_mapping(), rebuilt._unchecked_content_mapping())

    def test_final_source_generation_snapshot_occurs_after_last_child(self) -> None:
        original_snapshot = source_v2_module._snapshot_manifest_and_generations
        original_prepare = collection_module._prepare_board_structure_chunk_replay_v2_from_file
        original_derive = collection_module._derive_board_structure_chunk_exposure_v2_from_prepared
        events: list[str] = []

        def snapshot(*args: object, **kwargs: object):
            events.append("snapshot")
            return original_snapshot(*args, **kwargs)

        def prepare(*args: object, **kwargs: object):
            events.append("prepare")
            return original_prepare(*args, **kwargs)

        def derive(*args: object, **kwargs: object):
            events.append("derive")
            return original_derive(*args, **kwargs)

        with (
            mock.patch.object(
                source_v2_module,
                "_snapshot_manifest_and_generations",
                side_effect=snapshot,
            ),
            mock.patch.object(
                collection_module,
                "_prepare_board_structure_chunk_replay_v2_from_file",
                side_effect=prepare,
            ),
            mock.patch.object(
                collection_module,
                "_derive_board_structure_chunk_exposure_v2_from_prepared",
                side_effect=derive,
            ),
        ):
            value = build_board_structure_chunk_collection_from_file(
                self.base_manifest,
                source_plan=self.plan,
            )

        derive_indexes = [
            index for index, event in enumerate(events) if event == "derive"
        ]
        snapshot_indexes = [
            index for index, event in enumerate(events) if event == "snapshot"
        ]
        self.assertEqual(len(self.plan.chunks), len(derive_indexes))
        self.assertLess(min(snapshot_indexes), min(derive_indexes))
        self.assertGreater(max(snapshot_indexes), max(derive_indexes))
        self.assertTrue(value.authority.source_generation_rechecked_after_last_chunk)

    def test_missing_repeated_reordered_overlapping_and_foreign_plan_chunks_refuse_before_prepare(self) -> None:
        first, second = self.plan.chunks
        foreign = self.foreign_plan.chunks[0]
        forged_plans = (
            _unchecked_dataclass_copy(self.plan, chunks=(first,)),
            _unchecked_dataclass_copy(self.plan, chunks=(first, first)),
            _unchecked_dataclass_copy(self.plan, chunks=(second, first)),
            _unchecked_dataclass_copy(self.plan, chunks=(first, first, second)),
            _unchecked_dataclass_copy(self.plan, chunks=(first, foreign)),
        )
        with mock.patch.object(
            collection_module,
            "_prepare_board_structure_chunk_replay_v2_from_file",
            side_effect=AssertionError("invalid plan chunks reached preparation"),
        ) as preparation:
            for forged in forged_plans:
                with self.subTest(chunks=forged.chunks), self.assertRaises(
                    BoardStructureChunkCollectionError
                ):
                    build_board_structure_chunk_collection_from_file(
                        self.base_manifest,
                        source_plan=forged,
                    )
        preparation.assert_not_called()

    def test_missing_extra_duplicate_and_nonreciprocal_derived_rows_or_targets_refuse(self) -> None:
        child = self.children[0]
        original_authority = child.chunk_authority
        first_id = original_authority.member_source_game_ids[0]
        second_id = self.plan.chunks[1].standard_chunk_receipt.member_source_game_ids[0]
        authority_cases = (
            _unchecked_dataclass_copy(
                original_authority,
                member_source_game_ids=(),
            ),
            _unchecked_dataclass_copy(
                original_authority,
                member_source_game_ids=(first_id, second_id),
            ),
            _unchecked_dataclass_copy(
                original_authority,
                member_source_game_ids=(first_id, first_id),
            ),
        )
        forged_children = [
            _unchecked_dataclass_copy(child, chunk_authority=item)
            for item in authority_cases
        ]
        black, white = child.player_games
        forged_children.extend((
            _unchecked_dataclass_copy(child, player_games=(black,)),
            _unchecked_dataclass_copy(child, player_games=(black, white, black)),
            _unchecked_dataclass_copy(child, player_games=(black, black)),
            _unchecked_dataclass_copy(child, player_games=(white, black)),
        ))
        for forged in forged_children:
            with (
                self.subTest(forged=forged),
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_chunk_exposure_v2_from_prepared",
                    return_value=forged,
                ),
                self.assertRaises(BoardStructureChunkCollectionError),
            ):
                build_board_structure_chunk_collection_from_file(
                    self.base_manifest,
                    source_plan=self.plan,
                )

    def test_entries_match_accepted_children_and_exact_digests(self) -> None:
        self.assertEqual(len(self.plan.chunks), len(self.receipt.entries))
        first_raw = render_board_structure_chunk_exposure_v2_bytes(self.children[0])
        self.assertEqual(
            "chess-board-structure-chunk-exposure-evidence-v2:"
            "6dc2edfcead9adb6239967866c5e5f905595c7bb017a2a4211b3c891006a36fd",
            self.children[0].evidence_id,
        )
        self.assertEqual(
            "b68445a9b5416d3b7e44eb48d7d50160b4bbc78da54da0a24083b66558a0908b",
            hashlib.sha256(first_raw).hexdigest(),
        )
        self.assertEqual(59_315, len(first_raw))
        for index, (outer, entry, child) in enumerate(
            zip(self.plan.chunks, self.receipt.entries, self.children, strict=True)
        ):
            child_raw = render_board_structure_chunk_exposure_v2_bytes(child)
            standard = outer.standard_chunk_receipt
            self.assertEqual(index, entry.chunk_index)
            self.assertEqual(outer._chunk_receipt_id, entry.chunk_receipt_v2_id)
            self.assertEqual(standard.chunk_receipt_id, entry.standard_chunk_receipt_id)
            self.assertEqual(outer.portable_membership_id, entry.portable_membership_id)
            self.assertEqual(child.chunk_authority.authority_id, entry.chunk_authority_id)
            self.assertEqual(
                child.evidence_id,
                entry.board_structure_chunk_evidence_id,
            )
            self.assertEqual(
                child.supporting_source_projection.projection_id,
                entry.supporting_source_projection_id,
            )
            self.assertEqual(child.coverage.coverage_id, entry.coverage_id)
            self.assertEqual(
                _sha_payload(list(standard.member_source_game_ids)),
                entry.member_source_game_ids_sha256,
            )
            self.assertEqual(
                _sha_payload(_child_player_keys(child)),
                entry.player_game_key_sequence_sha256,
            )
            self.assertEqual(
                hashlib.sha256(child_raw).hexdigest(),
                entry.canonical_chunk_sha256,
            )
            self.assertEqual(len(child_raw), entry.canonical_chunk_byte_count)
            self.assertEqual(standard.game_count, entry.game_count)
            self.assertEqual(2 * standard.game_count, entry.player_game_count)
            self.assertEqual(standard.bundle_count, entry.supporting_bundle_count)
            self.assertEqual(
                standard.lineage_count,
                entry.lineage_occurrence_count,
            )
            self.assertEqual(standard.ply_count, entry.ply_count)
            self.assertEqual(standard.position_count, entry.position_count)
            self.assertEqual(0, entry.quarantine_board_row_count)

    def test_target_conservation_order_overlap_reciprocity_and_coverage(self) -> None:
        ordered_target_ids = tuple(
            source_game_id
            for chunk in self.plan.chunks
            for source_game_id in chunk.standard_chunk_receipt.member_source_game_ids
        )
        self.assertEqual(len(set(ordered_target_ids)), len(ordered_target_ids))
        self.assertEqual(
            tuple(
                item.source_game_id
                for item in self.plan.partition_decision.standard_partition_decision.members
                if item.target_status == "target"
            ),
            ordered_target_ids,
        )
        player_keys = [
            key
            for child in self.children
            for key in _child_player_keys(child)
        ]
        self.assertEqual(2 * len(ordered_target_ids), len(player_keys))
        self.assertEqual(len(player_keys), len({tuple(item) for item in player_keys}))
        for source_game_id in ordered_target_ids:
            rows = [item for item in player_keys if item[0] == source_game_id]
            self.assertEqual(["black", "white"], [item[1] for item in rows])
        coverage = self.receipt.coverage
        self.assertEqual(len(self.plan.chunks), coverage.source_plan_chunk_count)
        self.assertEqual(len(self.receipt.entries), coverage.catalogued_chunk_count)
        self.assertEqual(
            len(ordered_target_ids),
            coverage.source_plan_target_game_count,
        )
        self.assertEqual(
            len(ordered_target_ids),
            coverage.catalogued_unique_target_game_count,
        )
        self.assertEqual(len(player_keys), coverage.catalogued_player_game_count)
        self.assertEqual(_sha_payload(list(ordered_target_ids)), coverage.ordered_target_source_game_ids_sha256)
        self.assertEqual(
            _sha_payload(player_keys),
            coverage.ordered_player_game_key_sequence_sha256,
        )
        supporting_bundles = sorted({
            bundle.bundle_projection_id
            for child in self.children
            for bundle in child.supporting_source_projection.supporting_bundles
        })
        self.assertEqual(
            len(supporting_bundles),
            coverage.supporting_bundle_union_count,
        )
        self.assertEqual(
            _sha_payload(supporting_bundles),
            coverage.supporting_bundle_union_sha256,
        )
        self.assertEqual(
            sum(item.standard_chunk_receipt.lineage_count for item in self.plan.chunks),
            coverage.catalogued_target_lineage_occurrence_count,
        )
        self.assertEqual(
            sum(item.standard_chunk_receipt.ply_count for item in self.plan.chunks),
            coverage.catalogued_target_ply_count,
        )
        self.assertEqual(
            sum(item.standard_chunk_receipt.position_count for item in self.plan.chunks),
            coverage.catalogued_target_position_count,
        )
        self.assertEqual(
            "exact-no-missing-duplicate-or-extra-targets-v1",
            coverage.conservation_status,
        )

    def test_quarantine_is_bound_but_never_a_row_history_or_resource(self) -> None:
        source = self.q_plan.source_universe
        q_ids = {
            item.portable_exclusion.source_game_id
            for item in source.quarantine_exclusion_bindings
        }
        receipt = self.q_receipt
        self.assertEqual(1, receipt.coverage.resolved_quarantine_group_count)
        self.assertEqual(1, receipt.coverage.resolved_quarantine_lineage_occurrence_count)
        self.assertEqual(0, receipt.coverage.quarantine_board_row_count)
        self.assertFalse(receipt.authority.quarantine_exclusions_are_board_rows)
        self.assertFalse(receipt.authority.chunk_membership_may_define_reference_history)
        self.assertEqual(
            receipt.authority.chronological_standard_universe_id,
            receipt.authority.reference_history_universe_id,
        )
        self.assertNotEqual(
            receipt.authority.full_source_universe_id,
            receipt.authority.reference_history_universe_id,
        )
        for entry in receipt.entries:
            self.assertEqual(0, entry.quarantine_board_row_count)
            standard = next(
                item.standard_chunk_receipt
                for item in self.q_plan.chunks
                if item._chunk_receipt_id == entry.chunk_receipt_v2_id
            )
            self.assertTrue(q_ids.isdisjoint(standard.member_source_game_ids))

    def test_quarantine_injected_member_row_lineage_or_resource_refuses(self) -> None:
        q_child = build_board_structure_chunk_exposure_v2_from_file(
            self.q_manifest,
            source_plan=self.q_plan,
            chunk_receipt_v2_id=_chunk_id(self.q_plan, 0),
        )
        q_id = next(iter({
            item.portable_exclusion.source_game_id
            for item in self.q_plan.source_universe.quarantine_exclusion_bindings
        }))
        member_authority = _unchecked_dataclass_copy(
            q_child.chunk_authority,
            member_source_game_ids=(q_id,),
        )
        member_child = _unchecked_dataclass_copy(
            q_child,
            chunk_authority=member_authority,
        )
        first, second = q_child.player_games
        q_row = _unchecked_dataclass_copy(first, source_game_id=q_id)
        row_child = _unchecked_dataclass_copy(
            q_child,
            player_games=(q_row, second),
        )
        q_lineage = _unchecked_dataclass_copy(
            first.source_lineages[0],
            source_game_id=q_id,
        )
        lineage_row = _unchecked_dataclass_copy(
            first,
            source_lineages=(q_lineage,),
        )
        lineage_child = _unchecked_dataclass_copy(
            q_child,
            player_games=(lineage_row, second),
        )
        q_coverage = _unchecked_dataclass_copy(
            q_child.coverage,
            total_ply_count=q_child.coverage.total_ply_count + 1,
        )
        resource_child = _unchecked_dataclass_copy(q_child, coverage=q_coverage)
        for forged in (member_child, row_child, lineage_child, resource_child):
            with (
                self.subTest(forged=forged),
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_chunk_exposure_v2_from_prepared",
                    return_value=forged,
                ),
                self.assertRaises(BoardStructureChunkCollectionError),
            ):
                build_board_structure_chunk_collection_from_file(
                    self.q_manifest,
                    source_plan=self.q_plan,
                )

    def test_selected_outcome_and_postgame_rating_changes_do_not_change_selection(self) -> None:
        foreign = build_board_structure_chunk_collection_from_file(
            self.foreign_manifest,
            source_plan=self.foreign_plan,
        )
        self.assertEqual(
            tuple(item.member_source_game_ids_sha256 for item in self.receipt.entries),
            tuple(item.member_source_game_ids_sha256 for item in foreign.entries),
        )
        foreign_children = tuple(
            build_board_structure_chunk_exposure_v2_from_file(
                self.foreign_manifest,
                source_plan=self.foreign_plan,
                chunk_receipt_v2_id=_chunk_id(self.foreign_plan, index),
            )
            for index in range(len(self.foreign_plan.chunks))
        )
        self.assertEqual(
            tuple(
                (row.source_game_id, row.player_color)
                for child in self.children
                for row in child.player_games
            ),
            tuple(
                (row.source_game_id, row.player_color)
                for child in foreign_children
                for row in child.player_games
            ),
        )
        self.assertEqual(
            tuple(_measurement_signature(item) for item in self.children),
            tuple(_measurement_signature(item) for item in foreign_children),
        )
        self.assertNotEqual(
            self.receipt.receipt_id,
            foreign.receipt_id,
            "source-bound provenance may change even when selection and mechanics do not",
        )

    def test_foreign_or_stale_source_and_drift_between_children_refuse(self) -> None:
        with self.assertRaises(BoardStructureChunkCollectionError):
            build_board_structure_chunk_collection_from_file(
                self.base_manifest,
                source_plan=self.foreign_plan,
            )

        with tempfile.TemporaryDirectory() as temporary:
            selected_root = (Path(temporary) / "selected").resolve()
            selected_root.mkdir()
            manifest_path = _prepare_two_target_manifest(selected_root)
            plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path,
                policy=self.source_policy,
            )
            raw_path = _raw_path_for_manifest(manifest_path)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][0]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_chunk_exposure_v2_from_prepared",
                    side_effect=AssertionError(
                        "stale selected source reached child derivation"
                    ),
                ) as derivation,
                self.assertRaises(BoardStructureChunkCollectionError),
            ):
                build_board_structure_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )
            derivation.assert_not_called()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source_root = root / "source"
            source_root.mkdir()
            manifest_path = _prepare_two_target_manifest(source_root)
            plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path,
                policy=self.source_policy,
            )
            raw_path = _raw_path_for_manifest(manifest_path)
            original_derive = collection_module._derive_board_structure_chunk_exposure_v2_from_prepared
            calls = 0

            def derive(*args: object, **kwargs: object):
                nonlocal calls
                value = original_derive(*args, **kwargs)
                calls += 1
                if calls == 1:
                    raw_path.touch()
                return value

            with (
                mock.patch.object(collection_module, "_derive_board_structure_chunk_exposure_v2_from_prepared", side_effect=derive),
                self.assertRaises(BoardStructureChunkCollectionError),
            ):
                build_board_structure_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )

        with tempfile.TemporaryDirectory() as temporary:
            q_root = (Path(temporary) / "ready-q").resolve()
            q_manifest = _create_subset_v2_manifest(q_root, exact_target=True)
            q_plan = build_cohort_source_chunk_plan_v2_from_file(q_manifest)
            raw_path = _raw_path_for_manifest(q_manifest)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][1]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    child_module,
                    "replay_uci_positions",
                    side_effect=AssertionError(
                        "quarantine drift reached legal board replay"
                    ),
                ) as replay,
                self.assertRaises(BoardStructureChunkCollectionError),
            ):
                build_board_structure_chunk_collection_from_file(
                    q_manifest,
                    source_plan=q_plan,
                )
            replay.assert_not_called()

    def test_replayable_nontarget_standard_source_drift_refuses_before_child_derivation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_target_plus_replayable_nontarget_manifest(root)
            plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
            standard = plan.source_universe.chronological_standard_universe
            self.assertEqual(
                1,
                sum(
                    item.board_structure_population_status == "population_excluded"
                    for item in standard.games
                ),
            )
            raw_path = _raw_path_for_manifest(manifest_path)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][1]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_chunk_exposure_v2_from_prepared",
                    side_effect=AssertionError(
                        "replayable nontarget drift reached child derivation"
                    ),
                ) as derivation,
                self.assertRaises(BoardStructureChunkCollectionError),
            ):
                build_board_structure_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )
            derivation.assert_not_called()

    def test_compact_entry_digest_and_coverage_forgery_fail_public_boundary(self) -> None:
        original = self.receipt.entries[0]
        fake_ids = {
            "chunk_authority_id": (
                child_module.BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION
                + ":"
                + "0" * 64
            ),
            "board_structure_chunk_evidence_id": (
                child_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION
                + ":"
                + "0" * 64
            ),
            "supporting_source_projection_id": (
                "chess-board-structure-chunk-supporting-source-projection-v1:"
                + "0" * 64
            ),
            "coverage_id": (
                "chess-board-structure-coverage-v1:" + "0" * 64
            ),
            "portable_membership_id": (
                "chess-cohort-portable-target-chunk-membership-v1:"
                + "0" * 64
            ),
        }
        entry_changes = (
            *({name: value} for name, value in fake_ids.items()),
            {"member_source_game_ids_sha256": "0" * 64},
            {"player_game_key_sequence_sha256": "0" * 64},
            {"canonical_chunk_sha256": "0" * 64},
            {
                "canonical_chunk_byte_count": (
                    original.canonical_chunk_byte_count + 1
                )
            },
        )
        coverage = replace(
            self.receipt.coverage,
            ordered_target_source_game_ids_sha256="0" * 64,
        )
        forged_coverage_root = _unchecked_dataclass_copy(
            self.receipt,
            coverage=coverage,
        )
        forged_roots = [forged_coverage_root]
        for change in entry_changes:
            entry = replace(original, **change)
            forged_roots.append(_unchecked_dataclass_copy(
                self.receipt,
                entries=(entry, *self.receipt.entries[1:]),
            ))
        for forged in forged_roots:
            for action in (
                lambda value=forged: value.receipt_id,
                forged.to_mapping,
                lambda value=forged: render_board_structure_chunk_collection_bytes(value),
            ):
                with self.assertRaises(BoardStructureChunkCollectionError):
                    action()

    def test_object_new_and_nested_replace_cannot_emit_a_public_claim(self) -> None:
        bypass = object.__new__(BoardStructureChunkCollectionReceiptV1)
        for item in fields(BoardStructureChunkCollectionReceiptV1):
            object.__setattr__(bypass, item.name, getattr(self.receipt, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.root / "missing.json").resolve(),
        )
        forged_authority = replace(
            self.receipt.authority,
            full_source_universe_id=(
                source_v2_module.SOURCE_UNIVERSE_RECEIPT_V2_VERSION + ":" + "f" * 64
            ),
        )
        authority_root = _unchecked_dataclass_copy(
            self.receipt,
            authority=forged_authority,
        )
        for value in (bypass, authority_root):
            for action in (
                lambda current=value: current.receipt_id,
                value.to_mapping,
                lambda current=value: render_board_structure_chunk_collection_bytes(current),
            ):
                with self.assertRaises(BoardStructureChunkCollectionError):
                    action()

    def test_reference_history_cannot_be_rebound_to_full_or_foreign_universe(self) -> None:
        authority = self.receipt.authority
        self.assertEqual(
            authority.chronological_standard_universe_id,
            authority.reference_history_universe_id,
        )
        self.assertNotEqual(
            authority.full_source_universe_id,
            authority.reference_history_universe_id,
        )
        foreign_chronological = (
            self.foreign_plan.source_universe.chronological_standard_universe.source_universe_id
        )
        foreign_authority = replace(
            authority,
            chronological_standard_universe_id=foreign_chronological,
            reference_history_universe_id=foreign_chronological,
        )
        full_confusion = _unchecked_dataclass_copy(
            authority,
            reference_history_universe_id=authority.full_source_universe_id,
        )
        for forged_authority in (foreign_authority, full_confusion):
            forged = _unchecked_dataclass_copy(
                self.receipt,
                authority=forged_authority,
            )
            with self.assertRaises(BoardStructureChunkCollectionError):
                forged.to_mapping()

    def test_primitive_subclass_nested_dtos_fail_closed(self) -> None:
        spoofed_entry = _unchecked_dataclass_copy(
            self.receipt.entries[0],
            canonical_chunk_sha256=_SpoofStr(
                self.receipt.entries[0].canonical_chunk_sha256
            ),
        )
        spoofed_coverage = _unchecked_dataclass_copy(
            self.receipt.coverage,
            catalogued_chunk_count=_SpoofInt(
                self.receipt.coverage.catalogued_chunk_count
            ),
        )
        spoofed_policy = _unchecked_dataclass_copy(
            self.receipt.policy,
            maximum_chunk_count=_SpoofInt(
                self.receipt.policy.maximum_chunk_count
            ),
        )
        forged = (
            _unchecked_dataclass_copy(
                self.receipt,
                entries=(spoofed_entry, *self.receipt.entries[1:]),
            ),
            _unchecked_dataclass_copy(self.receipt, coverage=spoofed_coverage),
            _unchecked_dataclass_copy(self.receipt, policy=spoofed_policy),
        )
        for value in forged:
            with self.assertRaises(BoardStructureChunkCollectionError):
                value.to_mapping()

    def test_every_collection_cap_refuses_without_truncation(self) -> None:
        default = collection_module.DEFAULT_BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_V1
        reductions = (
            {"maximum_chunk_count": 1},
            {"maximum_target_game_count": 1},
            {"maximum_player_game_count": 3},
            {"maximum_target_lineage_occurrence_count": 1},
            {"maximum_total_ply_count": 1},
            {"maximum_total_position_count": 1},
            {"maximum_total_chunk_canonical_bytes": 1},
            {"maximum_collection_receipt_bytes": 1},
        )
        for change in reductions:
            with self.subTest(change=change), self.assertRaises(
                BoardStructureChunkCollectionError
            ):
                build_board_structure_chunk_collection_from_file(
                    self.base_manifest,
                    source_plan=self.plan,
                    policy=replace(default, **change),
                )

    def test_hostile_and_nested_schema_bytes_refuse_before_source_replay(self) -> None:
        parsed = json.loads(self.raw)
        extra = json.loads(self.raw)
        extra["entries"][0]["extra"] = True
        extra["receipt_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            {key: value for key, value in extra.items() if key != "receipt_id"},
        )
        bool_count = json.loads(self.raw)
        bool_count["coverage"]["catalogued_chunk_count"] = True
        bool_count["coverage"]["coverage_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_COVERAGE_VERSION,
            {
                key: value
                for key, value in bool_count["coverage"].items()
                if key != "coverage_id"
            },
        )
        bool_count["receipt_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            {key: value for key, value in bool_count.items() if key != "receipt_id"},
        )
        parsed["extra"] = True
        reversed_root = dict(reversed(list(json.loads(self.raw).items())))
        invalid = (
            _EvilBytes(self.raw.decode("utf-8")),
            self.raw[:-1],
            b" " + self.raw,
            self.raw + b"\n",
            json.dumps(json.loads(self.raw), indent=2).encode("utf-8") + b"\n",
            json.dumps(
                reversed_root,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n",
            canonical_json(parsed).encode("utf-8") + b"\n",
            canonical_json(extra).encode("utf-8") + b"\n",
            canonical_json(bool_count).encode("utf-8") + b"\n",
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode("utf-8"),
            ("[" * 40 + "0" + "]" * 40).encode("utf-8"),
            b'"\\ud800"\n',
            b"\xff",
            b"x" * (
                collection_module.DEFAULT_BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_V1.maximum_collection_receipt_bytes
                + 1
            ),
        )
        with mock.patch.object(
            collection_module,
            "_build_board_structure_chunk_collection_from_file",
            side_effect=AssertionError("hostile bytes reached source replay"),
        ) as rebuild:
            for raw in invalid:
                with self.subTest(raw=bytes(raw)[:30]), self.assertRaises(
                    BoardStructureChunkCollectionError
                ):
                    validate_board_structure_chunk_collection_bytes(
                        raw,
                        manifest_path=self.base_manifest,
                        source_plan=self.plan,
                    )
        rebuild.assert_not_called()

    def test_embedded_low_child_byte_cap_and_additive_mismatch_refuse_before_source(self) -> None:
        low_cap = json.loads(self.raw)
        low_cap["policy"]["maximum_total_chunk_canonical_bytes"] = 1
        low_cap["policy"]["policy_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_VERSION,
            {
                key: value
                for key, value in low_cap["policy"].items()
                if key != "policy_id"
            },
        )
        low_cap_raw = _identified_mapping_bytes(
            low_cap,
            version=collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            id_key="receipt_id",
        )
        mismatch = json.loads(self.raw)
        mismatch["coverage"]["catalogued_target_ply_count"] += 1
        mismatch["coverage"]["coverage_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_COVERAGE_VERSION,
            {
                key: value
                for key, value in mismatch["coverage"].items()
                if key != "coverage_id"
            },
        )
        mismatch_raw = _identified_mapping_bytes(
            mismatch,
            version=collection_module.BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            id_key="receipt_id",
        )
        with mock.patch.object(
            collection_module,
            "_build_board_structure_chunk_collection_from_file",
            side_effect=AssertionError("invalid additive caps reached source replay"),
        ) as rebuild:
            for raw in (low_cap_raw, mismatch_raw):
                with self.subTest(raw=raw[:40]), self.assertRaises(
                    BoardStructureChunkCollectionError
                ):
                    validate_board_structure_chunk_collection_bytes(
                        raw,
                        manifest_path=self.base_manifest,
                        source_plan=self.plan,
                    )
        rebuild.assert_not_called()

    def test_collection_child_and_source_plan_versions_are_mutually_rejected(self) -> None:
        child_raw = render_board_structure_chunk_exposure_v2_bytes(self.children[0])
        source_raw = render_cohort_source_chunk_plan_v2_bytes(self.plan)
        for raw in (child_raw, source_raw):
            with self.assertRaises(BoardStructureChunkCollectionError):
                validate_board_structure_chunk_collection_bytes(
                    raw,
                    manifest_path=self.base_manifest,
                    source_plan=self.plan,
                )
        with self.assertRaises(BoardStructureChunkExposureV2Error):
            validate_board_structure_chunk_exposure_v2_bytes(
                self.raw,
                manifest_path=self.base_manifest,
                source_plan=self.plan,
            )

    def test_relocation_is_path_neutral_and_mapping_hides_local_paths(self) -> None:
        manifest = load_cohort_manifest(self.base_manifest)
        relocated_root = (self.root / "relocated").resolve()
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
            resolved_source_id="chess-cohort-resolved-sources-v1:" + "e" * 64,
            output_directory=relocated_root,
            players=(replace(manifest.players[0], store_path=relocated_store),),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated_plan = build_cohort_source_chunk_plan_v2_from_file(
            relocated_path,
            policy=self.source_policy,
        )
        relocated = build_board_structure_chunk_collection_from_file(
            relocated_path,
            source_plan=relocated_plan,
        )
        relocated_raw = render_board_structure_chunk_collection_bytes(relocated)
        self.assertEqual(
            self.receipt._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(self.raw, relocated_raw)
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))
        self.assertNotIn(str(relocated_root), relocated_raw.decode("utf-8"))

    def test_build_map_render_validate_are_read_only_and_start_no_external_work(self) -> None:
        before = _tree_snapshot(self.q_root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("collection attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("collection attempted engine evidence"),
            ) as engine,
            mock.patch(
                "probability_lab.performance_replay.read_persisted_performance_runs",
                side_effect=AssertionError(
                    "collection read persisted engine evidence"
                ),
            ) as persisted_engine,
            mock.patch.object(
                ChessComEvidenceStore,
                "__init__",
                side_effect=AssertionError(
                    "collection constructed a mutable source store"
                ),
            ) as source_store,
            mock.patch.object(
                ChessComStandardSubsetEvidenceStore,
                "__init__",
                side_effect=AssertionError(
                    "collection constructed a mutable subset store"
                ),
            ) as subset_store,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("collection attempted writer"),
            ) as writer,
            mock.patch(
                "probability_lab.cli.main",
                side_effect=AssertionError("collection attempted CLI execution"),
            ) as cli,
            mock.patch(
                "subprocess.Popen",
                side_effect=AssertionError("collection attempted subprocess"),
            ) as process,
        ):
            value = build_board_structure_chunk_collection_from_file(
                self.q_manifest,
                source_plan=self.q_plan,
            )
            value.to_mapping()
            raw = render_board_structure_chunk_collection_bytes(value)
            replayed = validate_board_structure_chunk_collection_bytes(
                raw,
                manifest_path=self.q_manifest,
                source_plan=self.q_plan,
            )
        self.assertEqual(value._unchecked_content_mapping(), replayed._unchecked_content_mapping())
        acquisition.assert_not_called()
        engine.assert_not_called()
        persisted_engine.assert_not_called()
        source_store.assert_not_called()
        subset_store.assert_not_called()
        writer.assert_not_called()
        cli.assert_not_called()
        process.assert_not_called()
        self.assertEqual(before, _tree_snapshot(self.q_root))
        self.assertFalse(tuple(self.q_root.rglob("*-wal")))
        self.assertFalse(tuple(self.q_root.rglob("*-shm")))
        self.assertFalse(tuple(self.q_root.rglob("*-journal")))


if __name__ == "__main__":
    unittest.main()
