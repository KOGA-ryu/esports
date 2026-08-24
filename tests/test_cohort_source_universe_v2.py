from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import ChessComCollector, ChessComRequest
from probability_lab.chesscom_inventory import (
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.cohort import (
    CohortPlayer,
    load_cohort_manifest,
    write_cohort_manifest,
)
from probability_lab.cohort_source_quarantine import (
    build_cohort_source_quarantine_receipt_from_file,
)
import probability_lab.cohort_source_universe as universe_v1_module
from probability_lab.cohort_source_universe import (
    BoardStructureChunkPlanError,
    build_cohort_source_chunk_plan_from_file,
    render_cohort_source_chunk_plan_bytes,
    validate_cohort_source_chunk_plan_bytes,
)
import probability_lab.cohort_source_universe_v2 as universe_v2_module
from probability_lab.cohort_source_universe_v2 import (
    CohortSourceChunkPlanV2,
    CohortSourceUniverseV2Error,
    build_cohort_source_chunk_plan_v2_from_file,
    render_cohort_source_chunk_plan_v2_bytes,
    validate_cohort_source_chunk_plan_v2_bytes,
)
from probability_lab.domain import utc_text
from test_chesscom_variant_quarantine import (
    MONTH_JSON,
    RETRIEVED,
    USERNAME,
    _SequenceClient,
    _declared_bughouse_pgn,
    _first_pgn_only,
    _response,
)
from test_cohort import _manifest, _tree_snapshot
from test_cohort_source_quarantine import _create_subset_manifest
from test_cohort_source_universe import (
    _EvilBytes,
    _prepare_manifest,
    _recursive_public_strings,
)


_V1_PLAN_ID = (
    "chess-board-structure-source-chunk-plan-v1:"
    "406030866c9d08b95ea79e2de1a664bf2349c7218f48222722a01bc5738f73d2"
)
_V1_SOURCE_UNIVERSE_ID = (
    "chess-board-structure-source-universe-receipt-v1:"
    "ff081c7133fdaeec359a31d3832d3fec6555e4a0c9afd52c914a4a83a85dfa9b"
)
_V1_PARTITION_ID = (
    "chess-cohort-portable-target-partition-decision-v1:"
    "51df5fe8de5c8c2db7e01816e8d28caed050c6565188533948566ebe9cde81ec"
)
_V1_MEMBERSHIP_ID = (
    "chess-cohort-portable-target-chunk-membership-v1:"
    "c5b99a98280f629aa2a01043639e3a3747d1370d971487f3065bbebeae2a24a1"
)
_V1_CHUNK_ID = (
    "chess-board-structure-target-chunk-receipt-v1:"
    "2a38a9e867d990ff9ad5b0f669438c781081c63720d66a71ff91ac3fe5a2549b"
)
_V1_POLICY_ID = (
    "chess-board-structure-source-chunk-policy-v1:"
    "edef977ebbdfed60a08911519692c5168a2dccd243519a917fb4b806634b419d"
)
_V1_BYTES_SHA256 = (
    "13139e4b6090a02435089e4ce0ef25fcb951c1b12eb3929b3fa3151b8c2a98e3"
)
_V1_BYTES_SIZE = 13_833
_V2_ZERO_PLAN_ID = (
    "chess-cohort-source-chunk-plan-v2:"
    "a2f856293cb6edcf590010dd384851ff1ddaf35d7cba680412a9e1f26e2f5ccd"
)
_V2_ZERO_BYTES_SHA256 = (
    "c9a8b8a2c22a353e4742f9be2fb25c3b0b486b4f69331ad7e6beba15200a0a16"
)
_V2_ZERO_BYTES_SIZE = 24_758


class _SpoofStr(str):
    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


def _unchecked_dataclass_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


def _identified_v2_bytes(mapping: dict[str, object]) -> bytes:
    content = {key: value for key, value in mapping.items() if key != "plan_id"}
    mapping["plan_id"] = semantic_id(
        universe_v2_module.SOURCE_CHUNK_PLAN_V2_VERSION,
        content,
    )
    return (canonical_json(mapping) + "\n").encode()


def _subset_json_body(
    *,
    embedded_pgn_state: str = "absent",
    variant: str = "bughouse",
    json_quarantine: bool = True,
    exact_target: bool = False,
) -> bytes:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    first = payload["games"][0]
    if exact_target:
        first["time_control"] = "180"
        first["pgn"] = first["pgn"].replace(
            '[TimeControl "180+2"]', '[TimeControl "180"]'
        )
    if not json_quarantine:
        payload["games"] = payload["games"][:1]
    else:
        game = payload["games"][1]
        game["rules"] = variant
        if embedded_pgn_state == "absent":
            del game["pgn"]
        elif embedded_pgn_state == "explicit_null":
            game["pgn"] = None
        elif embedded_pgn_state != "present":
            raise AssertionError(embedded_pgn_state)
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def _create_subset_store(
    store_path: Path,
    *,
    username: str,
    json_body: bytes,
    pgn_body: bytes,
) -> None:
    json_request = ChessComRequest.month_json(username, 2025, 1)
    pgn_request = ChessComRequest.month_pgn(username, 2025, 1)
    store = ChessComStandardSubsetEvidenceStore(store_path)
    collector = ChessComStandardSubsetCollector(
        _SequenceClient(
            [
                _response(json_request, json_body),
                _response(pgn_request, pgn_body),
            ]
        ),
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(json_request)
    pgn_result = collector.collect(pgn_request)
    store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )


def _source_from_store(store_path: Path, *, username: str, template: object):
    inventory = read_trusted_chesscom_bundle_inventory(
        store_path,
        username=username,
        year=2025,
        month=1,
    )
    row = inventory.bundles[0]
    return replace(
        template,
        bundle_id=row.bundle_id,
        json_acquisition_id=row.json_acquisition_id,
        pgn_acquisition_id=row.pgn_acquisition_id,
        json_content_hash=row.json_content_hash,
        pgn_content_hash=row.pgn_content_hash,
        json_retrieved_at_utc=utc_text(row.json_retrieved_at_utc),
        pgn_retrieved_at_utc=utc_text(row.pgn_retrieved_at_utc),
        game_count=row.game_count,
    )


def _create_subset_v2_manifest(
    root: Path,
    *,
    embedded_pgn_state: str = "absent",
    variant: str = "bughouse",
    pgn_quarantine: bool = False,
    json_quarantine: bool = True,
    exact_target: bool = False,
) -> Path:
    root.mkdir(parents=True)
    store_path = (root / "source.sqlite3").resolve()
    pgn_body = (
        _declared_bughouse_pgn(malformed=True)
        if pgn_quarantine
        else _first_pgn_only()
    )
    if exact_target and not pgn_quarantine:
        pgn_body = pgn_body.replace(
            b'[TimeControl "180+2"]', b'[TimeControl "180"]'
        )
    _create_subset_store(
        store_path,
        username=USERNAME,
        json_body=_subset_json_body(
            embedded_pgn_state=embedded_pgn_state,
            variant=variant,
            json_quarantine=json_quarantine,
            exact_target=exact_target,
        ),
        pgn_body=pgn_body,
    )
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, _manifest(root, store_path))
    return manifest_path


def _second_player_standard_game() -> tuple[dict[str, object], bytes]:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    game = payload["games"][0]
    game["url"] = "https://www.chess.com/game/live/100000003"
    game["uuid"] = "00000000-0000-4000-8000-000000000003"
    game["end_time"] = int(
        datetime(2025, 1, 3, 0, 10, tzinfo=timezone.utc).timestamp()
    )
    game["time_control"] = "180"
    game["white"]["username"] = "opponent-two"
    game["white"]["@id"] = "https://api.chess.com/pub/player/opponent-two"
    game["black"]["username"] = "opponent-three"
    game["black"]["@id"] = "https://api.chess.com/pub/player/opponent-three"
    pgn = str(game["pgn"])
    for old, new in (
        ("2025.01.01", "2025.01.03"),
        ("100000001", "100000003"),
        ('[White "hikaru-fixture"]', '[White "opponent-two"]'),
        ('[Black "opponent-one"]', '[Black "opponent-three"]'),
        ('[TimeControl "180+2"]', '[TimeControl "180"]'),
    ):
        pgn = pgn.replace(old, new)
    game["pgn"] = pgn
    return game, pgn.encode()


def _create_duplicate_quarantine_manifest(root: Path) -> Path:
    root.mkdir(parents=True)
    first_store = (root / "hikaru.sqlite3").resolve()
    first_pgn = _first_pgn_only().replace(
        b'[TimeControl "180+2"]', b'[TimeControl "180"]'
    )
    _create_subset_store(
        first_store,
        username=USERNAME,
        json_body=_subset_json_body(exact_target=True),
        pgn_body=first_pgn,
    )

    second_store = (root / "opponent-two.sqlite3").resolve()
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    quarantine_game = payload["games"][1]
    quarantine_game["rules"] = "bughouse"
    del quarantine_game["pgn"]
    standard_game, standard_pgn = _second_player_standard_game()
    second_json = json.dumps(
        {"games": [quarantine_game, standard_game]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    _create_subset_store(
        second_store,
        username="opponent-two",
        json_body=second_json,
        pgn_body=standard_pgn,
    )

    base = _manifest(root, first_store)
    first_player = base.players[0]
    second_source = _source_from_store(
        second_store,
        username="opponent-two",
        template=first_player.sources[0],
    )
    second_player = CohortPlayer(
        username="opponent-two",
        store_path=second_store,
        sources=(second_source,),
    )
    manifest = replace(
        base,
        resolved_source_id=(
            "chess-cohort-resolved-sources-v1:" + "d" * 64
        ),
        players=tuple(sorted((first_player, second_player), key=lambda item: item.username)),
    )
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, manifest)
    return manifest_path


class CohortSourceUniverseV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.zero_manifest = _prepare_manifest((cls.root / "zero").resolve())
        cls.absent_manifest = _create_subset_v2_manifest(
            (cls.root / "absent").resolve(),
            exact_target=True,
        )
        cls.null_manifest = _create_subset_v2_manifest(
            (cls.root / "null").resolve(),
            embedded_pgn_state="explicit_null",
        )
        cls.pgn_only_manifest = _create_subset_v2_manifest(
            (cls.root / "pgn-only").resolve(),
            pgn_quarantine=True,
            json_quarantine=False,
        )
        cls.dual_manifest = _create_subset_v2_manifest(
            (cls.root / "dual").resolve(),
            pgn_quarantine=True,
        )
        cls.unknown_manifest = _create_subset_v2_manifest(
            (cls.root / "unknown").resolve(),
            variant="crazyhouse",
        )
        cls.duplicate_manifest = _create_duplicate_quarantine_manifest(
            (cls.root / "duplicate").resolve()
        )

        cls.v1_zero = build_cohort_source_chunk_plan_from_file(cls.zero_manifest)
        cls.v1_zero_raw = render_cohort_source_chunk_plan_bytes(cls.v1_zero)
        cls.v2_zero = build_cohort_source_chunk_plan_v2_from_file(cls.zero_manifest)
        cls.v2_zero_raw = render_cohort_source_chunk_plan_v2_bytes(cls.v2_zero)
        cls.v2_absent = build_cohort_source_chunk_plan_v2_from_file(
            cls.absent_manifest
        )
        cls.v2_absent_raw = render_cohort_source_chunk_plan_v2_bytes(
            cls.v2_absent
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_v1_golden_bytes_ids_and_cross_version_rejection(self) -> None:
        value = self.v1_zero
        raw = self.v1_zero_raw
        self.assertEqual(_V1_PLAN_ID, value.plan_id)
        self.assertEqual(_V1_SOURCE_UNIVERSE_ID, value.source_universe.source_universe_id)
        self.assertEqual(_V1_PARTITION_ID, value.partition_decision.partition_decision_id)
        self.assertEqual(_V1_MEMBERSHIP_ID, value.chunks[0].portable_membership_id)
        self.assertEqual(_V1_POLICY_ID, value.policy.policy_id)
        self.assertEqual((_V1_CHUNK_ID,), tuple(item.chunk_receipt_id for item in value.chunks))
        self.assertEqual(_V1_BYTES_SIZE, len(raw))
        self.assertEqual(_V1_BYTES_SHA256, hashlib.sha256(raw).hexdigest())

        with self.assertRaises(CohortSourceUniverseV2Error):
            validate_cohort_source_chunk_plan_v2_bytes(
                raw,
                manifest_path=self.zero_manifest,
            )
        with self.assertRaises(BoardStructureChunkPlanError):
            validate_cohort_source_chunk_plan_bytes(
                self.v2_zero_raw,
                manifest_path=self.zero_manifest,
            )

    def test_private_replay_carrier_preserves_public_plan_and_all_standard_representatives(self) -> None:
        carrier = (
            universe_v2_module._build_cohort_source_chunk_plan_v2_with_replay_from_file(
                self.zero_manifest,
                policy=self.v2_zero.policy,
            )
        )
        self.assertEqual(
            self.v2_zero._unchecked_content_mapping(),
            carrier.plan._unchecked_content_mapping(),
        )
        self.assertEqual(_V2_ZERO_PLAN_ID, carrier.plan.plan_id)
        raw = render_cohort_source_chunk_plan_v2_bytes(carrier.plan)
        self.assertEqual(_V2_ZERO_BYTES_SIZE, len(raw))
        self.assertEqual(_V2_ZERO_BYTES_SHA256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.v2_zero_raw, raw)

        chronological = tuple(
            game
            for game in carrier.plan.source_universe.chronological_standard_universe.games
            if game.source_replay_status == "replayable"
        )
        self.assertEqual(
            tuple(item.source_game_id for item in chronological),
            tuple(item.source_game_id for item in carrier.replayable_games),
        )
        self.assertEqual(
            ("admitted", "population_excluded"),
            tuple(item.board_structure_population_status for item in chronological),
        )
        self.assertEqual(
            tuple(sorted(chronological, key=lambda item: item.ordering_key)),
            chronological,
        )

        with mock.patch.object(
            universe_v2_module,
            "_build_cohort_source_chunk_plan_v2_with_replay_from_file",
            wraps=(
                universe_v2_module._build_cohort_source_chunk_plan_v2_with_replay_from_file
            ),
        ) as replay_builder:
            delegated = build_cohort_source_chunk_plan_v2_from_file(
                self.zero_manifest,
                policy=self.v2_zero.policy,
            )
        self.assertEqual(1, replay_builder.call_count)
        self.assertEqual(
            carrier.plan._unchecked_content_mapping(),
            delegated._unchecked_content_mapping(),
        )

    def test_v1_still_refuses_every_nonzero_quarantine_shape(self) -> None:
        for manifest_path in (
            self.absent_manifest,
            self.null_manifest,
            self.pgn_only_manifest,
            self.dual_manifest,
            self.unknown_manifest,
        ):
            with self.subTest(manifest_path=manifest_path), self.assertRaisesRegex(
                BoardStructureChunkPlanError,
                "quarantined",
            ):
                build_cohort_source_chunk_plan_from_file(manifest_path)

    def test_unresolved_quarantine_blocks_before_standard_replay(self) -> None:
        for manifest_path in (
            self.null_manifest,
            self.pgn_only_manifest,
            self.dual_manifest,
            self.unknown_manifest,
        ):
            with (
                self.subTest(manifest_path=manifest_path),
                mock.patch.object(
                    universe_v2_module,
                    "_build_chronological_standard_universe_v2",
                    side_effect=AssertionError("unresolved input reached standard replay"),
                ) as standard,
                self.assertRaises(CohortSourceUniverseV2Error),
            ):
                build_cohort_source_chunk_plan_v2_from_file(manifest_path)
            standard.assert_not_called()

    def test_zero_quarantine_wraps_but_does_not_change_standard_core(self) -> None:
        v1 = self.v1_zero
        v2 = self.v2_zero
        standard = v2.source_universe.chronological_standard_universe
        self.assertEqual(v1.source_universe._content_mapping(), standard._content_mapping())
        self.assertEqual(
            v1.source_universe.source_universe_id,
            standard.source_universe_id,
        )
        self.assertEqual(
            v1.partition_decision._content_mapping(),
            v2.partition_decision.standard_partition_decision._content_mapping(),
        )
        self.assertEqual(
            _V1_PARTITION_ID,
            v2.partition_decision.standard_partition_decision.partition_decision_id,
        )
        self.assertEqual((), v2.source_universe.quarantine_exclusion_bindings)
        self.assertEqual((), v2.partition_decision.quarantine_exclusions)
        self.assertNotEqual(
            standard.source_universe_id,
            v2.source_universe._full_source_universe_id,
        )
        self.assertNotEqual(v1.plan_id, v2.plan_id)

        self.assertEqual(len(v1.chunks), len(v2.chunks))
        for old, new in zip(v1.chunks, v2.chunks, strict=True):
            self.assertEqual(old._content_mapping(), new.standard_chunk_receipt._content_mapping())
            self.assertEqual(old.chunk_receipt_id, new.standard_chunk_receipt.chunk_receipt_id)
            self.assertEqual(_V1_MEMBERSHIP_ID, new.portable_membership_id)
            self.assertEqual(old.portable_membership_id, new.portable_membership_id)
            self.assertEqual(old.member_source_game_ids, new.standard_chunk_receipt.member_source_game_ids)
            self.assertEqual(old.game_count, new.standard_chunk_receipt.game_count)
            self.assertEqual(old.bundle_count, new.standard_chunk_receipt.bundle_count)
            self.assertEqual(old.lineage_count, new.standard_chunk_receipt.lineage_count)
            self.assertEqual(old.ply_count, new.standard_chunk_receipt.ply_count)
            self.assertEqual(old.position_count, new.standard_chunk_receipt.position_count)
            self.assertEqual(old.estimated_canonical_bytes, new.standard_chunk_receipt.estimated_canonical_bytes)

    def test_four_way_conservation_crosswalk_and_clockless_quarantine(self) -> None:
        plan = self.v2_absent
        universe = plan.source_universe
        coverage = universe.coverage
        quarantine = universe.quarantine_receipt
        standard = universe.chronological_standard_universe

        self.assertEqual("ready", quarantine.coverage.source_universe_v2_input_status)
        self.assertEqual(0, quarantine.coverage.fatal_unresolved_record_count)
        self.assertEqual(1, len(universe.bundle_crosswalk))
        self.assertEqual(1, len(universe.quarantine_exclusion_bindings))
        binding = universe.quarantine_exclusion_bindings[0]
        self.assertEqual("unavailable", binding.portable_exclusion.event_start_status)
        self.assertEqual(1, len(binding.supporting_standard_source_bundle_receipt_ids))
        self.assertEqual(
            set(binding.portable_exclusion.supporting_bundle_lineage_ids),
            {
                row.quarantine_bundle_lineage_id
                for row in universe.bundle_crosswalk
                if row.standard_bundle_receipt_id
                in binding.supporting_standard_source_bundle_receipt_ids
            },
        )

        standard_games = {item.source_game_id for item in standard.games}
        quarantine_games = {
            item.portable_exclusion.source_game_id
            for item in universe.quarantine_exclusion_bindings
        }
        self.assertFalse(standard_games & quarantine_games)
        self.assertEqual(
            coverage.standard_lineage_occurrence_count,
            coverage.target_standard_lineage_occurrence_count
            + coverage.replayable_nontarget_standard_lineage_occurrence_count
            + coverage.adapter_excluded_standard_lineage_occurrence_count,
        )
        self.assertEqual(
            coverage.standard_unique_group_count,
            coverage.target_standard_group_count
            + coverage.replayable_nontarget_standard_group_count
            + coverage.adapter_excluded_standard_group_count,
        )
        self.assertEqual(
            coverage.full_unique_source_group_count,
            coverage.standard_unique_group_count
            + coverage.resolved_quarantine_group_count,
        )
        self.assertEqual(
            coverage.full_source_lineage_occurrence_count,
            coverage.standard_lineage_occurrence_count
            + coverage.resolved_quarantine_lineage_occurrence_count,
        )
        self.assertEqual(
            coverage.full_duplicate_lineage_occurrence_count,
            coverage.full_source_lineage_occurrence_count
            - coverage.full_unique_source_group_count,
        )
        self.assertEqual(
            coverage.raw_member_row_count,
            coverage.json_raw_record_count + coverage.pgn_raw_record_count,
        )
        self.assertEqual(
            quarantine.coverage.raw_member_row_count,
            coverage.raw_member_row_count,
        )

        public = plan.to_mapping()
        quarantine_text = canonical_json(
            public["source_universe"]["quarantine_exclusion_bindings"]
        )
        for forbidden in (
            "event_start_utc",
            "ply_count",
            "position_count",
            "board_structure",
            "reference_history",
        ):
            self.assertNotIn(forbidden, quarantine_text)
        for chunk in plan.chunks:
            self.assertFalse(chunk.quarantine_exclusions_in_chunk)
            self.assertFalse(chunk.quarantine_exclusions_define_reference_history)
            self.assertFalse(chunk.chunk_membership_may_define_reference_history)
            self.assertFalse(
                quarantine_games.intersection(
                    chunk.standard_chunk_receipt.member_source_game_ids
                )
            )

        bundle = standard.bundles[0]
        self.assertEqual(1, bundle.json_quarantined_game_count)
        self.assertEqual(0, bundle.pgn_quarantined_game_count)
        self.assertEqual(1, bundle.quarantined_source_game_count)

        q_lineage_by_id = {
            item._bundle_lineage_id: item
            for item in quarantine.bundle_lineages
        }
        standard_bundle_by_id = {
            item.bundle_receipt_id: item for item in standard.bundles
        }
        for row in universe.bundle_crosswalk:
            q_lineage = q_lineage_by_id[row.quarantine_bundle_lineage_id]
            standard_bundle = standard_bundle_by_id[row.standard_bundle_receipt_id]
            self.assertEqual(
                (
                    row.cohort_player_id,
                    row.year,
                    row.month,
                    row.source_bundle_id,
                ),
                (
                    standard_bundle.cohort_player_id,
                    standard_bundle.year,
                    standard_bundle.month,
                    standard_bundle.source_bundle_id,
                ),
            )
            self.assertEqual(
                (
                    standard_bundle.json_acquisition_id,
                    standard_bundle.pgn_acquisition_id,
                    standard_bundle.json_content_sha256,
                    standard_bundle.pgn_content_sha256,
                    standard_bundle.json_retrieved_at_utc,
                    standard_bundle.pgn_retrieved_at_utc,
                    standard_bundle.json_parser_version,
                    standard_bundle.pgn_parser_version,
                    standard_bundle.trust_contract_version,
                    standard_bundle.assessor_version,
                    standard_bundle.source_classifier_version,
                    standard_bundle.bundle_created_at_utc,
                    standard_bundle.admitted_standard_game_lineage_count,
                    standard_bundle.json_raw_game_count,
                    standard_bundle.pgn_raw_game_count,
                    standard_bundle.json_quarantined_game_count,
                    standard_bundle.pgn_quarantined_game_count,
                    standard_bundle.quarantined_source_game_count,
                ),
                (
                    q_lineage.json_acquisition_id,
                    q_lineage.pgn_acquisition_id,
                    q_lineage.json_content_sha256,
                    q_lineage.pgn_content_sha256,
                    q_lineage.json_retrieved_at_utc,
                    q_lineage.pgn_retrieved_at_utc,
                    q_lineage.json_parser_version,
                    q_lineage.pgn_parser_version,
                    q_lineage.trust_contract_version,
                    q_lineage.assessor_version,
                    q_lineage.source_classifier_version,
                    q_lineage.bundle_created_at_utc,
                    q_lineage.admitted_standard_count,
                    q_lineage.json_raw_record_count,
                    q_lineage.pgn_raw_record_count,
                    q_lineage.json_quarantine_record_count,
                    q_lineage.pgn_quarantine_record_count,
                    q_lineage.quarantine_stable_game_count,
                ),
            )
            standard_ids = {
                item.source_game_id
                for item in standard.lineages
                if item.bundle_receipt_id == standard_bundle.bundle_receipt_id
            }
            self.assertEqual(
                standard_ids,
                {item[1] for item in q_lineage.json_admitted_members},
            )
            self.assertEqual(
                standard_ids,
                {item[1] for item in q_lineage.pgn_admitted_members},
            )

    def test_crosswalk_rejects_provenance_id_set_and_partition_collisions(self) -> None:
        standard = self.v2_absent.source_universe.chronological_standard_universe
        quarantine = self.v2_absent.source_universe.quarantine_receipt
        lineage = quarantine.bundle_lineages[0]

        wrong_hash = replace(lineage, json_content_sha256="0" * 64)
        wrong_hash_receipt = _unchecked_dataclass_copy(
            quarantine,
            bundle_lineages=(wrong_hash,),
        )
        with self.assertRaisesRegex(
            CohortSourceUniverseV2Error,
            "provenance or admitted stable-ID",
        ):
            universe_v2_module._crosswalk_source_lanes(
                standard,
                wrong_hash_receipt,
            )

        foreign_standard_id = "chesscom-game-v1:" + "f" * 64
        wrong_ids = replace(
            lineage,
            json_admitted_members=((1, foreign_standard_id),),
            pgn_admitted_members=((1, foreign_standard_id),),
        )
        wrong_ids_receipt = _unchecked_dataclass_copy(
            quarantine,
            bundle_lineages=(wrong_ids,),
        )
        with self.assertRaisesRegex(
            CohortSourceUniverseV2Error,
            "provenance or admitted stable-ID",
        ):
            universe_v2_module._crosswalk_source_lanes(
                standard,
                wrong_ids_receipt,
            )

        standard_game = standard.games[0]
        collided_exclusion = replace(
            quarantine.resolved_exclusions[0],
            source_game_id=standard_game.source_game_id,
            canonical_game_url="https://www.chess.com/game/live/100000001",
        )
        collided_receipt = _unchecked_dataclass_copy(
            quarantine,
            resolved_exclusions=(collided_exclusion,),
        )
        with self.assertRaisesRegex(
            CohortSourceUniverseV2Error,
            "stable IDs collide",
        ):
            universe_v2_module._crosswalk_source_lanes(
                standard,
                collided_receipt,
            )

    def test_duplicate_quarantine_lineages_are_one_group_with_exact_support(self) -> None:
        plan = build_cohort_source_chunk_plan_v2_from_file(self.duplicate_manifest)
        coverage = plan.source_universe.coverage
        self.assertEqual(2, coverage.standard_lineage_occurrence_count)
        self.assertEqual(2, coverage.standard_unique_group_count)
        self.assertEqual(2, coverage.resolved_quarantine_lineage_occurrence_count)
        self.assertEqual(1, coverage.resolved_quarantine_group_count)
        self.assertEqual(1, coverage.quarantine_duplicate_lineage_occurrence_count)
        self.assertEqual(4, coverage.full_source_lineage_occurrence_count)
        self.assertEqual(3, coverage.full_unique_source_group_count)
        self.assertEqual(1, coverage.full_duplicate_lineage_occurrence_count)
        self.assertEqual(1, len(plan.source_universe.quarantine_exclusion_bindings))
        binding = plan.source_universe.quarantine_exclusion_bindings[0]
        self.assertEqual(2, len(binding.supporting_standard_source_bundle_receipt_ids))
        self.assertEqual(2, len(binding.portable_exclusion.supporting_bundle_lineage_ids))

    def test_paths_are_private_and_relocation_is_semantically_neutral(self) -> None:
        manifest = load_cohort_manifest(self.absent_manifest)
        relocated_root = (self.root / "relocated").resolve()
        relocated_root.mkdir()
        old_store = manifest.players[0].store_path
        new_store = (relocated_root / old_store.name).resolve()
        shutil.copy2(old_store, new_store)
        shutil.copytree(
            old_store.parent / f"{old_store.name}.evidence",
            new_store.parent / f"{new_store.name}.evidence",
        )
        relocated_manifest = replace(
            manifest,
            resolved_source_id="chess-cohort-resolved-sources-v1:" + "e" * 64,
            output_directory=relocated_root,
            players=(replace(manifest.players[0], store_path=new_store),),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated = build_cohort_source_chunk_plan_v2_from_file(relocated_path)
        self.assertEqual(
            self.v2_absent._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.v2_absent_raw,
            render_cohort_source_chunk_plan_v2_bytes(relocated),
        )
        public_strings = _recursive_public_strings(self.v2_absent.to_mapping())
        for locator in (
            str(self.absent_manifest),
            str(old_store),
            str(manifest.output_directory),
            manifest.manifest_id,
            manifest.resolved_source_id,
        ):
            self.assertFalse(any(locator in item for item in public_strings))

    def test_public_claims_replay_and_object_new_nested_forgery_fails_closed(self) -> None:
        missing = replace(
            self.v2_absent,
            manifest_path=(self.root / "missing.json").resolve(),
        )
        for action in (
            lambda: missing.plan_id,
            missing.to_mapping,
            lambda: render_cohort_source_chunk_plan_v2_bytes(missing),
        ):
            with self.assertRaises(CohortSourceUniverseV2Error):
                action()

        spoofed_policy = _unchecked_dataclass_copy(
            self.v2_absent.policy,
            population_rules=_SpoofStr("future"),
        )
        with (
            mock.patch.object(
                universe_v2_module,
                "_snapshot_manifest_and_generations",
                side_effect=AssertionError("hostile policy reached source access"),
            ) as snapshot,
            self.assertRaises(CohortSourceUniverseV2Error),
        ):
            build_cohort_source_chunk_plan_v2_from_file(
                self.absent_manifest,
                policy=spoofed_policy,
            )
        snapshot.assert_not_called()

        bypass = object.__new__(CohortSourceChunkPlanV2)
        for item in fields(CohortSourceChunkPlanV2):
            object.__setattr__(bypass, item.name, getattr(self.v2_absent, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.root / "object-new-missing.json").resolve(),
        )
        for action in (
            lambda: bypass.plan_id,
            bypass.to_mapping,
            lambda: render_cohort_source_chunk_plan_v2_bytes(bypass),
        ):
            with self.assertRaises(CohortSourceUniverseV2Error):
                action()

        binding = self.v2_absent.source_universe.quarantine_exclusion_bindings[0]
        forged_binding = _unchecked_dataclass_copy(
            binding,
            supporting_standard_source_bundle_receipt_ids=(
                "chess-source-universe-bundle-receipt-v1:" + "0" * 64,
            ),
        )
        forged_universe = _unchecked_dataclass_copy(
            self.v2_absent.source_universe,
            quarantine_exclusion_bindings=(forged_binding,),
        )
        forged_plan = _unchecked_dataclass_copy(
            self.v2_absent,
            source_universe=forged_universe,
        )
        for action in (
            lambda: forged_plan.plan_id,
            forged_plan.to_mapping,
            lambda: render_cohort_source_chunk_plan_v2_bytes(forged_plan),
        ):
            with self.assertRaises(CohortSourceUniverseV2Error):
                action()

    def test_hostile_noncanonical_bytes_refuse_before_source_replay(self) -> None:
        parsed = json.loads(self.v2_absent_raw)
        parsed["contract_version"] = "future"
        surrogate = self.v2_absent_raw.replace(
            b'"cohort_key":"fixture-cohort"',
            b'"cohort_key":"\\ud800"',
        )
        invalid = (
            _EvilBytes(self.v2_absent_raw.decode()),
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode(),
            ("[" * 40 + "0" + "]" * 40 + "\n").encode(),
            b"\xff\n",
            (canonical_json(parsed) + "\n").encode(),
            surrogate,
        )
        with mock.patch.object(
            universe_v2_module,
            "_build_cohort_source_chunk_plan_v2_from_file",
            side_effect=AssertionError("invalid bytes started replay"),
        ) as replay:
            for raw in invalid:
                with self.subTest(raw=raw[:20]), self.assertRaises(
                    CohortSourceUniverseV2Error
                ):
                    validate_cohort_source_chunk_plan_v2_bytes(
                        raw,
                        manifest_path=self.absent_manifest,
                    )
        replay.assert_not_called()

    def test_joint_freshness_fence_rejects_manifest_and_generation_drift(self) -> None:
        stable = universe_v2_module._snapshot_manifest_and_generations(
            self.absent_manifest
        )
        changed_manifest = replace(stable, manifest_bytes=stable.manifest_bytes + b" ")
        changed_generation = replace(
            stable,
            generation_rows=(
                (*stable.generation_rows[0][:-1], ("changed",)),
                *stable.generation_rows[1:],
            ),
        )
        for final in (changed_manifest, changed_generation):
            with (
                mock.patch.object(
                    universe_v2_module,
                    "_snapshot_manifest_and_generations",
                    side_effect=(stable, final),
                ),
                self.assertRaisesRegex(CohortSourceUniverseV2Error, "changed"),
            ):
                build_cohort_source_chunk_plan_v2_from_file(self.absent_manifest)

    def test_every_independent_v2_and_inherited_chunk_cap_refuses(self) -> None:
        coverage = self.v2_absent.source_universe.coverage
        coverage_caps = {
            "source_bundle_count": 384,
            "standard_lineage_occurrence_count": 20_000,
            "standard_unique_group_count": 20_000,
            "resolved_quarantine_group_count": 20_000,
            "resolved_quarantine_lineage_occurrence_count": 20_000,
            "full_unique_source_group_count": 40_000,
            "full_source_lineage_occurrence_count": 40_000,
            "standard_total_replayable_ply_count": 1_000_000,
            "standard_total_replayable_position_count": 1_000_000,
        }
        for field_name, maximum in coverage_caps.items():
            with self.subTest(field_name=field_name), self.assertRaises(
                CohortSourceUniverseV2Error
            ):
                replace(coverage, **{field_name: maximum + 1})

        policy = self.v2_absent.policy
        self.assertEqual(
            (400, 400, 800, 280_000, 280_400, 32 * 1024 * 1024),
            (
                policy.max_chunk_games,
                policy.max_chunk_bundles,
                policy.max_chunk_lineages,
                policy.max_chunk_plies,
                policy.max_chunk_positions,
                policy.max_chunk_estimated_canonical_bytes,
            ),
        )
        standard_chunk = self.v2_absent.chunks[0].standard_chunk_receipt
        inherited_caps = {
            "game_count": policy.max_chunk_games,
            "bundle_count": policy.max_chunk_bundles,
            "lineage_count": policy.max_chunk_lineages,
            "ply_count": policy.max_chunk_plies,
            "position_count": policy.max_chunk_positions,
            "estimated_canonical_bytes": policy.max_chunk_estimated_canonical_bytes,
        }
        for field_name, maximum in inherited_caps.items():
            with self.subTest(field_name=field_name), self.assertRaises(
                BoardStructureChunkPlanError
            ):
                replace(standard_chunk, **{field_name: maximum + 1})

        snapshot = universe_v2_module._snapshot_manifest_and_generations(
            self.absent_manifest
        )
        with (
            mock.patch.object(universe_v2_module, "MAX_SOURCE_BUNDLES_V2", 0),
            mock.patch.object(
                universe_v2_module,
                "_source_generation",
                side_effect=AssertionError("bundle cap did not preflight"),
            ) as generation,
            self.assertRaisesRegex(CohortSourceUniverseV2Error, "bundles"),
        ):
            universe_v2_module._snapshot_manifest_and_generations(
                self.absent_manifest
            )
        generation.assert_not_called()
        with (
            mock.patch.object(
                universe_v2_module,
                "MAX_STANDARD_LINEAGE_OCCURRENCES_V2",
                0,
            ),
            mock.patch.object(
                universe_v2_module,
                "_source_generation",
                side_effect=AssertionError("lineage cap did not preflight"),
            ) as generation,
            self.assertRaisesRegex(CohortSourceUniverseV2Error, "lineages"),
        ):
            universe_v2_module._snapshot_manifest_and_generations(
                self.absent_manifest
            )
        generation.assert_not_called()

        with (
            mock.patch.object(universe_v2_module, "MAX_STANDARD_GROUPS_V2", 1),
            self.assertRaisesRegex(CohortSourceUniverseV2Error, "groups"),
        ):
            universe_v2_module._build_chronological_standard_universe_v2(
                universe_v2_module._snapshot_manifest_and_generations(
                    self.zero_manifest
                ).manifest,
                policy=policy,
            )
        for field_name in (
            "MAX_STANDARD_REPLAYABLE_PLIES_V2",
            "MAX_STANDARD_REPLAYABLE_POSITIONS_V2",
        ):
            with (
                self.subTest(field_name=field_name),
                mock.patch.object(universe_v2_module, field_name, 0),
                self.assertRaisesRegex(
                    CohortSourceUniverseV2Error,
                    "positions exceed",
                ),
            ):
                universe_v2_module._build_chronological_standard_universe_v2(
                    snapshot.manifest,
                    policy=policy,
                )

        standard = self.v2_absent.source_universe.chronological_standard_universe
        quarantine = self.v2_absent.source_universe.quarantine_receipt
        for field_name in (
            "MAX_QUARANTINE_GROUPS_V2",
            "MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2",
        ):
            with (
                self.subTest(field_name=field_name),
                mock.patch.object(universe_v2_module, field_name, 0),
                self.assertRaises(CohortSourceUniverseV2Error),
            ):
                universe_v2_module._build_source_universe_receipt_v2(
                    standard,
                    quarantine,
                )

        with (
            mock.patch.object(
                universe_v2_module,
                "_quarantine_receipt_byte_size",
                return_value=universe_v2_module.MAX_QUARANTINE_RECEIPT_BYTES_V2 + 1,
            ),
            self.assertRaisesRegex(
                CohortSourceUniverseV2Error,
                "quarantine receipt exceeds",
            ),
        ):
            universe_v2_module._build_source_universe_receipt_v2(
                standard,
                quarantine,
            )

        with (
            mock.patch.object(
                universe_v2_module,
                "MAX_V2_PLAN_BYTES",
                len(self.v2_absent_raw) - 1,
            ),
            mock.patch.object(
                universe_v2_module,
                "_build_cohort_source_chunk_plan_v2_from_file",
                side_effect=AssertionError("plan cap started replay"),
            ) as replay,
            self.assertRaisesRegex(CohortSourceUniverseV2Error, "excessive"),
        ):
            validate_cohort_source_chunk_plan_v2_bytes(
                self.v2_absent_raw,
                manifest_path=self.absent_manifest,
            )
        replay.assert_not_called()

    def test_noncanonical_bytes_refuse_before_any_source_replay(self) -> None:
        parsed = json.loads(self.v2_absent_raw)
        reversed_root = {
            key: parsed[key]
            for key in reversed(tuple(parsed))
        }
        noncanonical = (
            self.v2_absent_raw[:-1],
            (json.dumps(parsed, indent=1) + "\n").encode(),
            (json.dumps(reversed_root, separators=(",", ":")) + "\n").encode(),
        )
        with mock.patch.object(
            universe_v2_module,
            "_build_cohort_source_chunk_plan_v2_from_file",
            side_effect=AssertionError("noncanonical bytes started source replay"),
        ) as replay:
            for raw in noncanonical:
                with self.subTest(raw=raw[:20]), self.assertRaises(
                    CohortSourceUniverseV2Error
                ):
                    validate_cohort_source_chunk_plan_v2_bytes(
                        raw,
                        manifest_path=self.absent_manifest,
                    )
        replay.assert_not_called()

    def test_nested_collection_bounds_refuse_before_source_replay(self) -> None:
        exact = json.loads(self.v2_absent_raw)
        standard_chunk = exact["chunks"][0]["standard_chunk_receipt"]
        source = exact["source_universe"]
        standard = source["chronological_standard_universe"]
        quarantine = source["quarantine_receipt"]
        partition = exact["partition_decision"]

        cases: list[tuple[str, dict[str, object]]] = []

        def add_case(
            label: str,
            mutate,
        ) -> None:
            value = json.loads(self.v2_absent_raw)
            mutate(value)
            cases.append((label, value))

        add_case(
            "standard chunk member source IDs",
            lambda value: value["chunks"][0]["standard_chunk_receipt"].__setitem__(
                "member_source_game_ids",
                [standard_chunk["member_source_game_ids"][0]] * 401,
            ),
        )
        add_case(
            "standard chunk member universe IDs",
            lambda value: value["chunks"][0]["standard_chunk_receipt"].__setitem__(
                "member_universe_game_ids",
                [standard_chunk["member_universe_game_ids"][0]] * 401,
            ),
        )
        add_case(
            "standard chunk supporting bundles",
            lambda value: value["chunks"][0]["standard_chunk_receipt"].__setitem__(
                "supporting_bundle_receipt_ids",
                [standard_chunk["supporting_bundle_receipt_ids"][0]] * 401,
            ),
        )
        add_case(
            "standard chunk lineages",
            lambda value: value["chunks"][0]["standard_chunk_receipt"].__setitem__(
                "lineage_receipt_ids",
                [standard_chunk["lineage_receipt_ids"][0]] * 801,
            ),
        )
        add_case(
            "one inner target membership",
            lambda value: value["partition_decision"][
                "standard_partition_decision"
            ]["target_chunk_source_game_ids"].__setitem__(
                0,
                [standard_chunk["member_source_game_ids"][0]] * 401,
            ),
        )
        add_case(
            "one standard game lineage support",
            lambda value: value["source_universe"][
                "chronological_standard_universe"
            ]["games"][0].__setitem__(
                "lineage_receipt_ids",
                [standard["games"][0]["lineage_receipt_ids"][0]] * 20_001,
            ),
        )
        add_case(
            "one standard game bundle support",
            lambda value: value["source_universe"][
                "chronological_standard_universe"
            ]["games"][0].__setitem__(
                "supporting_bundle_receipt_ids",
                [standard["games"][0]["supporting_bundle_receipt_ids"][0]] * 385,
            ),
        )
        add_case(
            "one V2 exclusion binding support",
            lambda value: value["source_universe"][
                "quarantine_exclusion_bindings"
            ][0].__setitem__(
                "supporting_standard_source_bundle_receipt_ids",
                [
                    source["quarantine_exclusion_bindings"][0][
                        "supporting_standard_source_bundle_receipt_ids"
                    ][0]
                ]
                * 385,
            ),
        )
        for field_name in (
            "json_admitted_members",
            "pgn_admitted_members",
            "json_quarantine_member_receipt_ids",
            "pgn_quarantine_member_receipt_ids",
            "quarantine_source_game_ids",
        ):
            original = quarantine["bundle_lineages"][0][field_name]
            sample = (
                original[0]
                if original
                else quarantine["member_receipts"][0]["member_receipt_id"]
            )
            add_case(
                f"quarantine lineage {field_name}",
                lambda value, field_name=field_name, sample=sample: value[
                    "source_universe"
                ]["quarantine_receipt"]["bundle_lineages"][0].__setitem__(
                    field_name,
                    [sample] * 20_001,
                ),
            )
        for field_name in (
            "supporting_member_receipt_ids",
            "supporting_bundle_lineage_ids",
        ):
            original = quarantine["resolved_exclusions"][0][field_name]
            maximum = 20_001 if field_name == "supporting_member_receipt_ids" else 385
            add_case(
                f"portable quarantine exclusion {field_name}",
                lambda value, field_name=field_name, original=original, maximum=maximum: value[
                    "source_universe"
                ]["quarantine_receipt"]["resolved_exclusions"][0].__setitem__(
                    field_name,
                    [original[0]] * maximum,
                ),
            )

        with mock.patch.object(
            universe_v2_module,
            "_build_cohort_source_chunk_plan_v2_from_file",
            side_effect=AssertionError("nested oversize started source replay"),
        ) as replay:
            for label, mapping in cases:
                with (
                    self.subTest(label=label),
                    self.assertRaises(CohortSourceUniverseV2Error),
                ):
                    validate_cohort_source_chunk_plan_v2_bytes(
                        _identified_v2_bytes(mapping),
                        manifest_path=self.absent_manifest,
                    )
        replay.assert_not_called()

    def test_top_level_collection_preflights_cover_every_source_lane(self) -> None:
        cases: list[tuple[str, str, object]] = (
            (
                "standard bundles",
                "MAX_SOURCE_BUNDLES_V2",
                lambda value: value["source_universe"][
                    "chronological_standard_universe"
                ].__setitem__(
                    "bundles",
                    value["source_universe"]["chronological_standard_universe"][
                        "bundles"
                    ]
                    * 2,
                ),
            ),
            (
                "standard lineages",
                "MAX_STANDARD_LINEAGE_OCCURRENCES_V2",
                lambda value: value["source_universe"][
                    "chronological_standard_universe"
                ].__setitem__(
                    "lineages",
                    value["source_universe"]["chronological_standard_universe"][
                        "lineages"
                    ]
                    * 2,
                ),
            ),
            (
                "standard games",
                "MAX_STANDARD_GROUPS_V2",
                lambda value: value["source_universe"][
                    "chronological_standard_universe"
                ].__setitem__(
                    "games",
                    value["source_universe"]["chronological_standard_universe"][
                        "games"
                    ]
                    * 2,
                ),
            ),
            (
                "standard partition members",
                "MAX_STANDARD_GROUPS_V2",
                lambda value: value["partition_decision"][
                    "standard_partition_decision"
                ].__setitem__(
                    "members",
                    value["partition_decision"]["standard_partition_decision"][
                        "members"
                    ]
                    * 2,
                ),
            ),
            (
                "bundle crosswalk",
                "MAX_SOURCE_BUNDLES_V2",
                lambda value: value["source_universe"].__setitem__(
                    "bundle_crosswalk",
                    value["source_universe"]["bundle_crosswalk"] * 2,
                ),
            ),
            (
                "quarantine bindings",
                "MAX_QUARANTINE_GROUPS_V2",
                lambda value: value["source_universe"].__setitem__(
                    "quarantine_exclusion_bindings",
                    value["source_universe"]["quarantine_exclusion_bindings"]
                    * 2,
                ),
            ),
            (
                "quarantine bundle lineages",
                "MAX_SOURCE_BUNDLES_V2",
                lambda value: value["source_universe"][
                    "quarantine_receipt"
                ].__setitem__(
                    "bundle_lineages",
                    value["source_universe"]["quarantine_receipt"][
                        "bundle_lineages"
                    ]
                    * 2,
                ),
            ),
            (
                "quarantine member receipts",
                "MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2",
                lambda value: value["source_universe"][
                    "quarantine_receipt"
                ].__setitem__(
                    "member_receipts",
                    value["source_universe"]["quarantine_receipt"][
                        "member_receipts"
                    ]
                    * 2,
                ),
            ),
            (
                "resolved quarantine exclusions",
                "MAX_QUARANTINE_GROUPS_V2",
                lambda value: value["source_universe"][
                    "quarantine_receipt"
                ].__setitem__(
                    "resolved_exclusions",
                    value["source_universe"]["quarantine_receipt"][
                        "resolved_exclusions"
                    ]
                    * 2,
                ),
            ),
            (
                "portable quarantine exclusions",
                "MAX_QUARANTINE_GROUPS_V2",
                lambda value: value["partition_decision"].__setitem__(
                    "quarantine_exclusions",
                    value["partition_decision"]["quarantine_exclusions"] * 2,
                ),
            ),
        )
        with mock.patch.object(
            universe_v2_module,
            "_build_cohort_source_chunk_plan_v2_from_file",
            side_effect=AssertionError("top-level oversize started source replay"),
        ) as replay:
            for label, constant_name, mutate in cases:
                mapping = json.loads(self.v2_absent_raw)
                mutate(mapping)
                with (
                    self.subTest(label=label),
                    mock.patch.object(universe_v2_module, constant_name, 1),
                    self.assertRaises(CohortSourceUniverseV2Error),
                ):
                    validate_cohort_source_chunk_plan_v2_bytes(
                        _identified_v2_bytes(mapping),
                        manifest_path=self.absent_manifest,
                    )

            for label, field_name in (
                ("outer V2 chunks", "chunks"),
                (
                    "standard target membership chunks",
                    "target_chunk_source_game_ids",
                ),
            ):
                mapping = json.loads(self.v2_absent_raw)
                policy = mapping["policy"]
                policy["max_chunks"] = 1
                policy_content = {
                    key: value for key, value in policy.items() if key != "policy_id"
                }
                policy["policy_id"] = semantic_id(
                    universe_v1_module.BOARD_STRUCTURE_CHUNK_POLICY_VERSION,
                    policy_content,
                )
                if field_name == "chunks":
                    mapping["chunks"] = mapping["chunks"] * 2
                else:
                    inner = mapping["partition_decision"][
                        "standard_partition_decision"
                    ]
                    inner[field_name] = inner[field_name] * 2
                with (
                    self.subTest(label=label),
                    mock.patch.object(universe_v1_module, "MAX_CHUNKS", 1),
                    self.assertRaises(CohortSourceUniverseV2Error),
                ):
                    validate_cohort_source_chunk_plan_v2_bytes(
                        _identified_v2_bytes(mapping),
                        manifest_path=self.absent_manifest,
                    )
        replay.assert_not_called()

    def test_nested_schema_scalar_text_and_clock_invention_preflight(self) -> None:
        mutations = (
            (
                "extra standard game key",
                lambda value: value["source_universe"][
                    "chronological_standard_universe"
                ]["games"][0].__setitem__("future_key", "forbidden"),
            ),
            (
                "missing rated",
                lambda value: value["source_universe"][
                    "chronological_standard_universe"
                ]["games"][0].pop("rated"),
            ),
            (
                "coverage standard lineages over bound",
                lambda value: value["source_universe"]["coverage"].__setitem__(
                    "standard_lineage_occurrence_count",
                    20_001,
                ),
            ),
            (
                "oversized source cohort text",
                lambda value: value["source_universe"].__setitem__(
                    "cohort_key",
                    "x" * 1_025,
                ),
            ),
            (
                "oversized nested player text",
                lambda value: value["source_universe"][
                    "tracked_player_ids"
                ].__setitem__(0, "x" * 1_025),
            ),
            (
                "quarantine event clock invention",
                lambda value: value["source_universe"][
                    "quarantine_exclusion_bindings"
                ][0]["portable_exclusion"].__setitem__(
                    "event_start_utc",
                    "1970-01-01T00:00:00Z",
                ),
            ),
        )
        with mock.patch.object(
            universe_v2_module,
            "_build_cohort_source_chunk_plan_v2_from_file",
            side_effect=AssertionError("invalid nested schema started source replay"),
        ) as replay:
            for label, mutate in mutations:
                mapping = json.loads(self.v2_absent_raw)
                mutate(mapping)
                with self.subTest(label=label), self.assertRaises(
                    CohortSourceUniverseV2Error
                ):
                    validate_cohort_source_chunk_plan_v2_bytes(
                        _identified_v2_bytes(mapping),
                        manifest_path=self.absent_manifest,
                    )
        replay.assert_not_called()

    def test_build_render_validate_are_read_only_and_start_no_external_work(self) -> None:
        root = self.absent_manifest.parent
        before = _tree_snapshot(root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("V2 planner attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("V2 planner attempted engine evidence"),
            ) as engine,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("V2 planner attempted a writer"),
            ) as writer,
            mock.patch(
                "subprocess.Popen",
                side_effect=AssertionError("V2 planner attempted a process"),
            ) as process,
        ):
            value = build_cohort_source_chunk_plan_v2_from_file(
                self.absent_manifest
            )
            value.to_mapping()
            raw = render_cohort_source_chunk_plan_v2_bytes(value)
            replayed = validate_cohort_source_chunk_plan_v2_bytes(
                raw,
                manifest_path=self.absent_manifest,
            )
        self.assertEqual(value._unchecked_content_mapping(), replayed._unchecked_content_mapping())
        acquisition.assert_not_called()
        engine.assert_not_called()
        writer.assert_not_called()
        process.assert_not_called()
        self.assertEqual(before, _tree_snapshot(root))
        self.assertFalse(tuple(root.rglob("*-wal")))
        self.assertFalse(tuple(root.rglob("*-shm")))
        self.assertFalse(tuple(root.rglob("*-journal")))


if __name__ == "__main__":
    unittest.main()
