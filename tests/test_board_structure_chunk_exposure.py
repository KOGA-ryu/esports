from __future__ import annotations

from contextlib import closing
from dataclasses import fields, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest import mock

from probability_lab import board_structure_chunk_exposure as chunk_module
from probability_lab import board_structure_exposure as board_module
from probability_lab.board_structure_chunk_exposure import (
    BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
    BoardStructureChunkExposureError,
    BoardStructureChunkExposureEvidence,
    build_board_structure_chunk_exposure_from_file,
    render_board_structure_chunk_exposure_bytes,
    validate_board_structure_chunk_exposure_bytes,
)
from probability_lab.board_structure_exposure import (
    build_board_structure_exposure_from_file,
    render_board_structure_exposure_bytes,
)
from probability_lab.canonical import canonical_json
from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComHttpResponse,
    ChessComRequest,
)
from probability_lab.chesscom_inventory import (
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.cohort import (
    CohortPlayer,
    CohortSource,
    load_cohort_manifest,
    write_cohort_manifest,
)
from probability_lab.cohort_source_universe import (
    BoardStructureChunkPlanError,
    DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
    TARGET_CHUNK_RECEIPT_VERSION,
    CohortSourceChunkPlan,
    build_cohort_source_chunk_plan_from_file,
)
from test_cohort import _manifest, _tree_snapshot
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    USERNAME,
    _create_source_store,
)


def _two_target_source_bodies(
    *,
    permute_second_outcome_and_ratings: bool = False,
) -> tuple[bytes, bytes]:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    pgn = MONTH_PGN.read_text(encoding="utf-8")
    for game in payload["games"]:
        game["time_class"] = "blitz"
        game["time_control"] = "180"

    if permute_second_outcome_and_ratings:
        game = payload["games"][1]
        game["white"]["rating"] += 211
        game["black"]["rating"] += 377
        game["white"]["result"] = "agreed"
        game["black"]["result"] = "agreed"
        game["pgn"] = game["pgn"].replace(
            '[Result "1-0"]',
            '[Result "1/2-1/2"]',
            1,
        ).replace("Qxf7# 1-0", "Qxf7# 1/2-1/2", 1)
        marker = pgn.index('\n[Event "Synthetic Arena"]', 1)
        prefix = pgn[: marker + 1]
        suffix = pgn[marker + 1 :].replace(
            '[Result "1-0"]',
            '[Result "1/2-1/2"]',
            1,
        ).replace("Qxf7# 1-0", "Qxf7# 1/2-1/2", 1)
        pgn = prefix + suffix

    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        pgn.encode("utf-8"),
    )


class _SequenceClient:
    def __init__(self, bodies: list[bytes]) -> None:
        self.bodies = bodies

    def fetch_once(
        self,
        request_contract: ChessComRequest,
        *,
        attempt: int,
    ) -> ChessComHttpResponse:
        body = self.bodies.pop(0)
        content_type = (
            "application/x-chess-pgn"
            if request_contract.canonical_url.endswith("/pgn")
            else "application/json"
        )
        return ChessComHttpResponse(
            request=request_contract,
            attempt=attempt,
            status_code=200,
            content_type=content_type,
            content_length=len(body),
            retry_after=None,
            final_url=request_contract.canonical_url,
            body=body,
        )


def _single_duplicate_source_bodies() -> tuple[bytes, bytes]:
    json_body, pgn_body = _two_target_source_bodies()
    payload = json.loads(json_body)
    payload["games"] = payload["games"][:1]
    pgn_text = pgn_body.decode("utf-8")
    second_game = pgn_text.index('\n[Event "Synthetic Arena"]', 1)
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        (pgn_text[:second_game].rstrip() + "\n").encode("utf-8"),
    )


def _create_username_source_store(
    path: Path,
    *,
    username: str,
    json_body: bytes,
    pgn_body: bytes,
) -> None:
    retrieved = datetime(2025, 2, 1, tzinfo=timezone.utc)
    store = ChessComEvidenceStore(path)
    collector = ChessComCollector(
        _SequenceClient([json_body, pgn_body]),  # type: ignore[arg-type]
        store,
        clock=lambda: retrieved,
    )
    json_result = collector.collect(
        ChessComRequest.month_json(username, 2025, 1)
    )
    pgn_result = collector.collect(
        ChessComRequest.month_pgn(username, 2025, 1)
    )
    store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=retrieved,
    )


def _cohort_source_for_username(
    store_path: Path,
    *,
    username: str,
) -> CohortSource:
    bundle = read_trusted_chesscom_bundle_inventory(
        store_path,
        username=username,
        year=2025,
        month=1,
    ).bundles[0]
    return CohortSource(
        year=bundle.year,
        month=bundle.month,
        bundle_id=bundle.bundle_id,
        json_acquisition_id=bundle.json_acquisition_id,
        pgn_acquisition_id=bundle.pgn_acquisition_id,
        json_content_hash=bundle.json_content_hash,
        pgn_content_hash=bundle.pgn_content_hash,
        json_retrieved_at_utc="2025-02-01T00:00:00Z",
        pgn_retrieved_at_utc="2025-02-01T00:00:00Z",
        game_count=bundle.game_count,
    )


def _prepare_manifest(
    root: Path,
    *,
    permute_second_outcome_and_ratings: bool = False,
) -> Path:
    json_body, pgn_body = _two_target_source_bodies(
        permute_second_outcome_and_ratings=(
            permute_second_outcome_and_ratings
        )
    )
    store = (root / "source.sqlite3").resolve()
    _create_source_store(store, json_body=json_body, pgn_body=pgn_body)
    manifest = _manifest(root, store)
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, manifest)
    return manifest_path


def _one_game_chunk_plan(manifest_path: Path) -> CohortSourceChunkPlan:
    return build_cohort_source_chunk_plan_from_file(
        manifest_path,
        policy=replace(
            DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
            max_chunk_games=1,
        ),
    )


def _raw_observation_path(
    store_path: Path,
    *,
    acquisition_id: str,
) -> Path:
    with closing(sqlite3.connect(store_path)) as connection:
        row = connection.execute(
            "SELECT raw_content_path FROM source_observations_v2 "
            "WHERE acquisition_id = ?",
            (acquisition_id,),
        ).fetchone()
    if row is None:
        raise AssertionError("fixture acquisition has no raw content path")
    return (
        store_path.parent
        / f"{store_path.name}.evidence"
        / str(row[0])
    ).resolve()


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {
            key for nested in value.values() for key in _all_keys(nested)
        }
    if isinstance(value, list):
        return {key for nested in value for key in _all_keys(nested)}
    return set()


class _SpoofStr(str):
    """A string subclass that lies about equality in both directions."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


class _EvilBytes(bytes):
    """Garbage bytes that pretend to decode and compare as trusted bytes."""

    def __new__(cls, decoded_text: str) -> _EvilBytes:
        value = super().__new__(cls, b"underlying-garbage")
        value._decoded_text = decoded_text
        return value

    def decode(self, *args: object, **kwargs: object) -> str:
        return self._decoded_text

    def __ne__(self, other: object) -> bool:
        return False


def _unchecked_dataclass_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


def _structurally_consistent_nested_evidence_forgery(
    evidence: BoardStructureChunkExposureEvidence,
) -> BoardStructureChunkExposureEvidence:
    """Forge neutral-fact IDs while preserving nested DTO algebra."""

    replacement_facts_id = board_module.SOURCE_NEUTRAL_FACTS_VERSION + ":" + "0" * 64
    if evidence.player_games[0].source_neutral_facts_id == replacement_facts_id:
        replacement_facts_id = (
            board_module.SOURCE_NEUTRAL_FACTS_VERSION + ":" + "1" * 64
        )
    player_games = []
    for player_game in evidence.player_games:
        lineages = tuple(
            sorted(
                (
                    replace(
                        lineage,
                        source_neutral_facts_id=replacement_facts_id,
                    )
                    for lineage in player_game.source_lineages
                ),
                key=lambda item: item.lineage_id,
            )
        )
        selected = min(
            lineages,
            key=lambda item: (item.source_available_at_utc, item.lineage_id),
        )
        player_games.append(
            replace(
                player_game,
                source_neutral_facts_id=replacement_facts_id,
                source_lineages=lineages,
                operational_source_lineage_id=selected.lineage_id,
                source_available_at_utc=selected.source_available_at_utc,
            )
        )
    return _unchecked_dataclass_copy(
        evidence,
        player_games=tuple(player_games),
    )  # type: ignore[return-value]


class BoardStructureChunkExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.base_root = (cls.root / "base").resolve()
        cls.foreign_root = (cls.root / "foreign").resolve()
        cls.base_root.mkdir()
        cls.foreign_root.mkdir()
        cls.manifest_path = _prepare_manifest(cls.base_root)
        cls.foreign_manifest_path = _prepare_manifest(
            cls.foreign_root,
            permute_second_outcome_and_ratings=True,
        )
        cls.source_plan = _one_game_chunk_plan(cls.manifest_path)
        cls.foreign_plan = _one_game_chunk_plan(cls.foreign_manifest_path)
        cls.first_chunk = cls.source_plan.chunks[0]
        cls.second_chunk = cls.source_plan.chunks[1]

        cls.legacy_before = build_board_structure_exposure_from_file(
            cls.manifest_path
        )
        cls.legacy_raw_before = render_board_structure_exposure_bytes(
            cls.legacy_before
        )
        cls.before = _tree_snapshot(cls.base_root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("chunk consumer attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("chunk consumer attempted engine evidence"),
            ) as performance,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("chunk consumer attempted cohort writes"),
            ) as cohort,
            mock.patch(
                "subprocess.Popen",
                side_effect=AssertionError("chunk consumer attempted a process"),
            ) as process,
            mock.patch.object(
                board_module,
                "_load_source_replay",
                side_effect=AssertionError(
                    "chunk consumer entered legacy full-manifest 400-game seam"
                ),
            ) as legacy_loader,
        ):
            cls.first = build_board_structure_chunk_exposure_from_file(
                cls.manifest_path,
                source_plan=cls.source_plan,
                chunk_receipt_id=cls.first_chunk.chunk_receipt_id,
            )
            cls.after_build = _tree_snapshot(cls.base_root)
            cls.mapping = cls.first.to_mapping()
            cls.after_mapping = _tree_snapshot(cls.base_root)
            cls.raw = render_board_structure_chunk_exposure_bytes(cls.first)
            cls.after_render = _tree_snapshot(cls.base_root)
            cls.replayed = validate_board_structure_chunk_exposure_bytes(
                cls.raw,
                manifest_path=cls.manifest_path,
                source_plan=cls.source_plan,
            )
            cls.after_validate = _tree_snapshot(cls.base_root)
            acquisition.assert_not_called()
            performance.assert_not_called()
            cohort.assert_not_called()
            process.assert_not_called()
            legacy_loader.assert_not_called()

        cls.second = build_board_structure_chunk_exposure_from_file(
            cls.manifest_path,
            source_plan=cls.source_plan,
            chunk_receipt_id=cls.second_chunk.chunk_receipt_id,
        )
        cls.legacy_after = build_board_structure_exposure_from_file(
            cls.manifest_path
        )
        cls.legacy_raw_after = render_board_structure_exposure_bytes(
            cls.legacy_after
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_exact_plan_chunk_and_authority_ids_control_target_only_derivation(self) -> None:
        authority = self.first.chunk_authority
        self.assertEqual(
            (
                self.source_plan.plan_id,
                self.source_plan.source_universe.source_universe_id,
                self.source_plan.partition_decision.partition_decision_id,
                self.first_chunk.portable_membership_id,
                self.first_chunk.chunk_receipt_id,
                self.first_chunk.chunk_index,
                self.first_chunk.member_source_game_ids,
            ),
            (
                authority.source_chunk_plan_id,
                authority.source_universe_id,
                authority.partition_decision_id,
                authority.portable_membership_id,
                authority.chunk_receipt_id,
                authority.chunk_index,
                authority.member_source_game_ids,
            ),
        )
        self.assertEqual(
            authority.source_universe_id,
            authority.reference_history_universe_id,
        )
        self.assertFalse(authority.chunk_membership_may_define_reference_history)
        self.assertTrue(authority.full_source_universe_validated_before_filter)
        self.assertEqual(
            "after-complete-plan-and-source-replay-validation-v1",
            authority.target_filter_stage,
        )

        self.assertEqual(2, len(self.first.player_games))
        self.assertEqual(
            ("black", "white"),
            tuple(item.player_color for item in self.first.player_games),
        )
        self.assertEqual(
            {self.first_chunk.member_source_game_ids[0]},
            {item.source_game_id for item in self.first.player_games},
        )
        self.assertNotIn(
            self.second_chunk.member_source_game_ids[0],
            {item.source_game_id for item in self.first.player_games},
        )
        self.assertEqual((1, 2, 1, 1, 0), (
            self.first.coverage.admitted_game_count,
            self.first.coverage.player_game_count,
            self.first.coverage.source_unique_game_count,
            self.first.coverage.source_replayable_game_count,
            self.first.coverage.source_adapter_exclusion_count,
        ))

    def test_supporting_projection_is_exact_but_never_a_reduced_manifest_claim(self) -> None:
        projection = self.first.supporting_source_projection
        self.assertEqual(
            self.source_plan.source_universe.source_universe_id,
            projection.source_universe_id,
        )
        self.assertEqual(1, len(projection.supporting_bundles))
        # The source bundle truthfully retains both source game lineages even
        # though this execution chunk derives only one stable game.
        self.assertEqual(
            2,
            projection.supporting_bundles[0].admitted_standard_game_count,
        )
        self.assertEqual(
            self.first_chunk.supporting_bundle_receipt_ids.__len__(),
            len(projection.supporting_bundles),
        )
        scientific_mapping = {
            key: value
            for key, value in self.mapping.items()
            if key != "claim_boundary"
        }
        for forbidden in (
            "manifest_path",
            "store_path",
            "output_directory",
            "resolved_source_id",
        ):
            self.assertNotIn(forbidden, _all_keys(scientific_mapping))
        claim = self.mapping["claim_boundary"]
        self.assertTrue(claim["no_reduced_or_synthetic_manifest_constructed"])
        self.assertTrue(
            claim["full_manifest_and_source_universe_validated_before_filter"]
        )
        self.assertEqual(
            "selected-target-chunk-only-v1",
            claim["embedded_coverage_scope"],
        )
        self.assertTrue(claim["full_universe_exclusions_remain_in_source_plan"])
        self.assertFalse(claim["chunk_membership_defines_temporal_reference_history"])
        self.assertFalse(
            claim["provided_source_plan_private_manifest_path_used_as_authority"]
        )

    def test_selected_duplicate_lineages_conserve_multiple_supporting_bundles(self) -> None:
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
            primary_manifest = _manifest(root, first_store)
            manifest = replace(
                primary_manifest,
                players=tuple(sorted(
                    (
                        primary_manifest.players[0],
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
            source_plan = _one_game_chunk_plan(manifest_path)
            chunk = source_plan.chunks[0]

            self.assertEqual(1, source_plan.source_universe.coverage.unique_game_count)
            self.assertEqual(
                1,
                source_plan.source_universe.coverage.duplicate_game_lineage_count,
            )
            self.assertEqual((2, 2), (chunk.bundle_count, chunk.lineage_count))
            evidence = build_board_structure_chunk_exposure_from_file(
                manifest_path,
                source_plan=source_plan,
                chunk_receipt_id=chunk.chunk_receipt_id,
            )
            raw = render_board_structure_chunk_exposure_bytes(evidence)
            replayed = validate_board_structure_chunk_exposure_bytes(
                raw,
                manifest_path=manifest_path,
                source_plan=source_plan,
            )

        projection = evidence.supporting_source_projection
        self.assertEqual(2, len(projection.supporting_bundles))
        self.assertEqual(
            {USERNAME, "opponent-one"},
            {item.cohort_player_id for item in projection.supporting_bundles},
        )
        self.assertEqual((2, 2), (
            evidence.coverage.source_bundle_count,
            evidence.coverage.source_game_lineage_count,
        ))
        self.assertEqual(2, len(evidence.player_games))
        first_lineages = evidence.player_games[0].source_lineages
        self.assertEqual(2, len(first_lineages))
        self.assertEqual(
            first_lineages,
            evidence.player_games[1].source_lineages,
        )
        self.assertEqual(
            {item.bundle_projection_id for item in projection.supporting_bundles},
            {item.bundle_projection_id for item in first_lineages},
        )
        universe_lineages = {
            (
                item.cohort_player_id,
                item.json_acquisition_id,
                item.pgn_acquisition_id,
            )
            for item in source_plan.source_universe.lineages
        }
        self.assertEqual(
            universe_lineages,
            {
                (
                    item.cohort_player_id,
                    item.json_acquisition_id,
                    item.pgn_acquisition_id,
                )
                for item in first_lineages
            },
        )
        self.assertEqual(
            evidence._unchecked_content_mapping(),
            replayed._unchecked_content_mapping(),
        )

    def test_two_exact_chunks_are_distinct_and_neither_redefines_history(self) -> None:
        self.assertNotEqual(
            self.first.chunk_authority.chunk_receipt_id,
            self.second.chunk_authority.chunk_receipt_id,
        )
        self.assertNotEqual(self.first.evidence_id, self.second.evidence_id)
        self.assertEqual(
            self.second_chunk.member_source_game_ids,
            self.second.chunk_authority.member_source_game_ids,
        )
        self.assertEqual(
            self.first.chunk_authority.source_universe_id,
            self.second.chunk_authority.source_universe_id,
        )
        self.assertEqual(
            self.second.chunk_authority.source_universe_id,
            self.second.chunk_authority.reference_history_universe_id,
        )
        self.assertFalse(
            self.second.chunk_authority.chunk_membership_may_define_reference_history
        )

    def test_wrong_or_unknown_chunk_receipt_refuses_before_board_derivation(self) -> None:
        unknown = TARGET_CHUNK_RECEIPT_VERSION + ":" + "f" * 64
        with (
            mock.patch.object(chunk_module, "_fresh_plan_and_replay") as fresh_replay,
            self.assertRaises(BoardStructureChunkExposureError),
        ):
            build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_id="malformed",
            )
        fresh_replay.assert_not_called()

        for chunk_receipt_id in (unknown,):
            with (
                self.subTest(chunk_receipt_id=chunk_receipt_id),
                mock.patch.object(chunk_module, "replay_uci_positions") as replay,
                self.assertRaises(BoardStructureChunkExposureError),
            ):
                build_board_structure_chunk_exposure_from_file(
                    self.manifest_path,
                    source_plan=self.source_plan,
                    chunk_receipt_id=chunk_receipt_id,
                )
            replay.assert_not_called()

    def test_foreign_plan_refuses_even_when_portable_partition_is_identical(self) -> None:
        self.assertEqual(
            self.source_plan.partition_decision.partition_decision_id,
            self.foreign_plan.partition_decision.partition_decision_id,
        )
        self.assertNotEqual(
            self.source_plan.source_universe.source_universe_id,
            self.foreign_plan.source_universe.source_universe_id,
        )
        with (
            mock.patch.object(chunk_module, "replay_uci_positions") as replay,
            self.assertRaisesRegex(
                BoardStructureChunkExposureError,
                "foreign, stale, forged, or incomplete",
            ),
        ):
            build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=self.foreign_plan,
                chunk_receipt_id=self.foreign_plan.chunks[0].chunk_receipt_id,
            )
        replay.assert_not_called()

    def test_forged_chunk_index_membership_and_authority_fail_closed(self) -> None:
        wrong_index = object.__new__(type(self.first_chunk))
        for item in fields(type(self.first_chunk)):
            object.__setattr__(
                wrong_index,
                item.name,
                getattr(self.first_chunk, item.name),
            )
        object.__setattr__(wrong_index, "chunk_index", 99)
        forged_plan = object.__new__(CohortSourceChunkPlan)
        for item in fields(CohortSourceChunkPlan):
            object.__setattr__(forged_plan, item.name, getattr(self.source_plan, item.name))
        object.__setattr__(
            forged_plan,
            "chunks",
            (wrong_index, *self.source_plan.chunks[1:]),
        )
        with (
            mock.patch.object(chunk_module, "replay_uci_positions") as replay,
            self.assertRaises(BoardStructureChunkExposureError),
        ):
            build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=forged_plan,
                chunk_receipt_id=self.first_chunk.chunk_receipt_id,
            )
        replay.assert_not_called()

        forged_chunk = object.__new__(type(self.first_chunk))
        for item in fields(type(self.first_chunk)):
            object.__setattr__(
                forged_chunk,
                item.name,
                getattr(self.first_chunk, item.name),
            )
        object.__setattr__(
            forged_chunk,
            "member_source_game_ids",
            self.second_chunk.member_source_game_ids,
        )
        membership_plan = object.__new__(CohortSourceChunkPlan)
        for item in fields(CohortSourceChunkPlan):
            object.__setattr__(
                membership_plan,
                item.name,
                getattr(self.source_plan, item.name),
            )
        object.__setattr__(
            membership_plan,
            "chunks",
            (forged_chunk, *self.source_plan.chunks[1:]),
        )
        with self.assertRaises(BoardStructureChunkExposureError):
            build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=membership_plan,
                chunk_receipt_id=self.first_chunk.chunk_receipt_id,
            )

        foreign_authority = replace(
            self.first.chunk_authority,
            source_chunk_plan_id=self.foreign_plan.plan_id,
        )
        forged_evidence = replace(
            self.first,
            chunk_authority=foreign_authority,
        )
        with self.assertRaises(BoardStructureChunkExposureError):
            forged_evidence.to_mapping()
        with self.assertRaises(BoardStructureChunkExposureError):
            render_board_structure_chunk_exposure_bytes(forged_evidence)

    def test_unselected_source_mutation_invalidates_before_selected_game_derivation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_manifest(root)
            source_plan = _one_game_chunk_plan(manifest_path)
            selected_chunk = source_plan.chunks[0]
            selected_id = selected_chunk.member_source_game_ids[0]
            unselected_id = source_plan.chunks[1].member_source_game_ids[0]
            self.assertNotEqual(selected_id, unselected_id)

            manifest = load_cohort_manifest(manifest_path)
            player = manifest.players[0]
            source = player.sources[0]
            raw_path = _raw_observation_path(
                player.store_path,
                acquisition_id=source.json_acquisition_id,
            )
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            # Change only the unselected second game's postgame rating value.
            payload["games"][1]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )

            with (
                mock.patch.object(chunk_module, "replay_uci_positions") as replay,
                self.assertRaises(BoardStructureChunkExposureError),
            ):
                build_board_structure_chunk_exposure_from_file(
                    manifest_path,
                    source_plan=source_plan,
                    chunk_receipt_id=selected_chunk.chunk_receipt_id,
                )
            replay.assert_not_called()

    def test_canonical_render_validate_strict_preflight_and_plan_binding(self) -> None:
        self.assertTrue(self.raw.endswith(b"\n"))
        self.assertEqual(
            self.first._unchecked_content_mapping(),
            self.replayed._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.raw,
            render_board_structure_chunk_exposure_bytes(self.replayed),
        )

        parsed = json.loads(self.raw)
        parsed["contract_version"] = "future"
        invalid_values = (
            (canonical_json(parsed) + "\n").encode("utf-8"),
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode("utf-8"),
            ("[" * 40 + "0" + "]" * 40).encode("utf-8"),
            b"\xff",
        )
        with mock.patch.object(
            chunk_module,
            "_build_board_structure_chunk_exposure_from_file",
            side_effect=AssertionError("invalid bytes started complete replay"),
        ) as rebuild:
            for raw in invalid_values:
                with self.subTest(raw=raw[:20]), self.assertRaises(
                    BoardStructureChunkExposureError
                ):
                    validate_board_structure_chunk_exposure_bytes(
                        raw,
                        manifest_path=self.manifest_path,
                        source_plan=self.source_plan,
                    )
        rebuild.assert_not_called()

        noncanonical = json.dumps(
            json.loads(self.raw),
            indent=1,
            sort_keys=True,
        ).encode("utf-8")
        with self.assertRaisesRegex(
            BoardStructureChunkExposureError,
            "not canonical",
        ):
            validate_board_structure_chunk_exposure_bytes(
                noncanonical,
                manifest_path=self.manifest_path,
                source_plan=self.source_plan,
            )

        with self.assertRaises(BoardStructureChunkExposureError):
            validate_board_structure_chunk_exposure_bytes(
                self.raw,
                manifest_path=self.manifest_path,
                source_plan=self.foreign_plan,
            )

    def test_spoofed_contract_version_cannot_emit_any_public_consumer_claim(self) -> None:
        spoofed = _unchecked_dataclass_copy(
            self.first,
            contract_version=_SpoofStr("future"),
        )
        actions = (
            ("evidence_id", lambda: spoofed.evidence_id),
            ("to_mapping", spoofed.to_mapping),
            ("render", lambda: render_board_structure_chunk_exposure_bytes(spoofed)),
        )
        for label, action in actions:
            with self.subTest(label=label), self.assertRaises(
                BoardStructureChunkExposureError
            ):
                action()

    def test_spoofed_fixed_policy_text_is_rejected_by_consumer(self) -> None:
        spoofed_source_policy = _unchecked_dataclass_copy(
            self.source_plan.policy,
            population_rules=_SpoofStr("future"),
        )
        spoofed_source_plan = _unchecked_dataclass_copy(
            self.source_plan,
            policy=spoofed_source_policy,
        )
        with (
            mock.patch.object(
                chunk_module.source_module,
                "_load_source_universe_with_replay",
            ) as source_replay,
            self.assertRaises(BoardStructureChunkExposureError),
        ):
            build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=spoofed_source_plan,
                chunk_receipt_id=self.first_chunk.chunk_receipt_id,
            )
        source_replay.assert_not_called()

        spoofed_board_policy = _unchecked_dataclass_copy(
            board_module.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
            rules=_SpoofStr("future"),
        )
        with (
            mock.patch.object(chunk_module, "_fresh_plan_and_replay") as fresh_replay,
            self.assertRaises(BoardStructureChunkExposureError),
        ):
            build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_id=self.first_chunk.chunk_receipt_id,
                policy=spoofed_board_policy,
            )
        fresh_replay.assert_not_called()

        spoofed_evidence = _unchecked_dataclass_copy(
            self.first,
            policy=spoofed_board_policy,
        )
        with self.assertRaises(BoardStructureChunkExposureError):
            render_board_structure_chunk_exposure_bytes(spoofed_evidence)

    def test_hostile_bytes_and_oversize_refuse_before_consumer_replay(self) -> None:
        evil = _EvilBytes(self.raw.decode("utf-8"))
        with mock.patch.object(
            chunk_module,
            "_build_board_structure_chunk_exposure_from_file",
            side_effect=AssertionError("hostile bytes started consumer replay"),
        ) as rebuild:
            with self.assertRaises(BoardStructureChunkExposureError):
                validate_board_structure_chunk_exposure_bytes(
                    evil,
                    manifest_path=self.manifest_path,
                    source_plan=self.source_plan,
                )
            oversized = b"x" * (chunk_module.MAX_CHUNK_ARTIFACT_BYTES + 1)
            with self.assertRaises(BoardStructureChunkExposureError):
                validate_board_structure_chunk_exposure_bytes(
                    oversized,
                    manifest_path=self.manifest_path,
                    source_plan=self.source_plan,
                )
        rebuild.assert_not_called()

    def test_supplied_plan_private_manifest_path_is_not_consumer_authority(self) -> None:
        unrelated_missing_path = (
            self.foreign_root / "unrelated-missing-private-plan.json"
        ).resolve()
        self.assertFalse(unrelated_missing_path.exists())
        detached_plan = replace(
            self.source_plan,
            manifest_path=unrelated_missing_path,
        )
        self.assertEqual(
            self.source_plan._unchecked_content_mapping(),
            detached_plan._unchecked_content_mapping(),
        )
        with self.assertRaises(BoardStructureChunkPlanError):
            _ = detached_plan.plan_id

        accepted = build_board_structure_chunk_exposure_from_file(
            self.manifest_path,
            source_plan=detached_plan,
            chunk_receipt_id=self.first_chunk.chunk_receipt_id,
        )
        self.assertEqual(unrelated_missing_path, accepted.source_plan.manifest_path)
        self.assertEqual(
            self.first._unchecked_content_mapping(),
            accepted._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.raw,
            render_board_structure_chunk_exposure_bytes(accepted),
        )

    def test_read_only_execution_and_original_v1_remain_unchanged(self) -> None:
        for snapshot in (
            self.after_build,
            self.after_mapping,
            self.after_render,
            self.after_validate,
        ):
            self.assertEqual(self.before, snapshot)
        self.assertFalse(tuple(self.base_root.rglob("*-wal")))
        self.assertFalse(tuple(self.base_root.rglob("*-shm")))
        self.assertFalse(tuple(self.base_root.rglob("*-journal")))
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))
        self.assertEqual(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
            self.mapping["contract_version"],
        )
        self.assertNotEqual(
            self.first.evidence_id,
            self.legacy_before.evidence_id,
        )
        self.assertEqual(4, len(self.legacy_before.player_games))
        self.assertEqual(4, len(self.legacy_after.player_games))
        self.assertEqual(self.legacy_raw_before, self.legacy_raw_after)
        selected_game_ids = set(self.first_chunk.member_source_game_ids)
        self.assertEqual(
            tuple(
                item._mapping()
                for item in self.legacy_before.player_games
                if item.source_game_id in selected_game_ids
            ),
            tuple(item._mapping() for item in self.first.player_games),
        )
        claim = self.mapping["claim_boundary"]
        self.assertTrue(claim["full_manifest_board_structure_v1_identity_changed"] is False)
        self.assertEqual((0, 0, 0, 0), (
            claim["network_requests"],
            claim["engine_processes_started"],
            claim["engine_evaluations_read"],
            claim["database_writes"],
        ))

    def test_relocation_is_identity_neutral_but_still_uses_original_manifest_shape(self) -> None:
        manifest = load_cohort_manifest(self.manifest_path)
        relocated_root = (self.base_root / "relocated").resolve()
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
            players=(
                replace(manifest.players[0], store_path=relocated_store),
            ),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated_plan = _one_game_chunk_plan(relocated_path)
        relocated = build_board_structure_chunk_exposure_from_file(
            relocated_path,
            source_plan=relocated_plan,
            chunk_receipt_id=relocated_plan.chunks[0].chunk_receipt_id,
        )
        self.assertEqual(
            self.first._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(
            self.raw,
            render_board_structure_chunk_exposure_bytes(relocated),
        )

    def test_object_new_missing_manifest_cannot_emit_public_claim(self) -> None:
        bypass = object.__new__(BoardStructureChunkExposureEvidence)
        for item in fields(BoardStructureChunkExposureEvidence):
            object.__setattr__(bypass, item.name, getattr(self.first, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.base_root / "missing.json").resolve(),
        )
        with self.assertRaises(BoardStructureChunkExposureError):
            _ = bypass.evidence_id
        with self.assertRaises(BoardStructureChunkExposureError):
            bypass.to_mapping()
        with self.assertRaises(BoardStructureChunkExposureError):
            render_board_structure_chunk_exposure_bytes(bypass)

    def test_real_manifest_nested_object_new_forgery_replays_before_claims(self) -> None:
        forged = _structurally_consistent_nested_evidence_forgery(self.first)
        self.assertEqual(self.first.manifest_path, forged.manifest_path)
        self.assertNotEqual(
            self.first._unchecked_content_mapping(),
            forged._unchecked_content_mapping(),
        )
        forged.__post_init__()
        with mock.patch.object(
            chunk_module,
            "_build_board_structure_chunk_exposure_from_file",
            wraps=chunk_module._build_board_structure_chunk_exposure_from_file,
        ) as rebuild:
            for claim in (
                lambda: forged.evidence_id,
                forged.to_mapping,
                lambda: render_board_structure_chunk_exposure_bytes(forged),
            ):
                with self.assertRaisesRegex(
                    BoardStructureChunkExposureError,
                    "differs from complete plan/source replay",
                ):
                    claim()
        self.assertEqual(3, rebuild.call_count)


if __name__ == "__main__":
    unittest.main()
