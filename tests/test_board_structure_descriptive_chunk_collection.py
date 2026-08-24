from __future__ import annotations

"""Adversarial acceptance for the compact all-chunk descriptive receipt."""

from contextlib import closing
from dataclasses import fields, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.request

from probability_lab import board_structure_chunk_collection as board_collection_module
from probability_lab import board_structure_chunk_exposure_v2 as board_chunk_module
from probability_lab import board_structure_descriptive_chunk as descriptive_module
from probability_lab import (
    board_structure_descriptive_chunk_collection as collection_module,
)
from probability_lab import board_structure_descriptive_observations as observations
from probability_lab import cohort_source_universe_v2 as source_v2_module
from probability_lab.board_structure_chunk_collection import (
    BoardStructureChunkCollectionError,
    render_board_structure_chunk_collection_bytes,
    validate_board_structure_chunk_collection_bytes,
)
from probability_lab.board_structure_chunk_exposure_v2 import (
    BoardStructureChunkExposureV2Error,
    build_board_structure_chunk_exposure_v2_from_file,
    render_board_structure_chunk_exposure_v2_bytes,
    validate_board_structure_chunk_exposure_v2_bytes,
)
from probability_lab.board_structure_descriptive_chunk import (
    BoardStructureDescriptiveChunkError,
    build_board_structure_descriptive_chunk_from_file,
    render_board_structure_descriptive_chunk_bytes,
    validate_board_structure_descriptive_chunk_bytes,
)
from probability_lab.board_structure_descriptive_chunk_collection import (
    BoardStructureDescriptiveChunkCollectionAuthorityV1,
    BoardStructureDescriptiveChunkCollectionCoverageV1,
    BoardStructureDescriptiveChunkCollectionEntryV1,
    BoardStructureDescriptiveChunkCollectionError,
    BoardStructureDescriptiveChunkCollectionPolicyV1,
    BoardStructureDescriptiveChunkCollectionReceiptV1,
    build_board_structure_descriptive_chunk_collection_from_file,
    render_board_structure_descriptive_chunk_collection_bytes,
    validate_board_structure_descriptive_chunk_collection_bytes,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComHttpResponse,
    ChessComRequest,
)
from probability_lab.chesscom_inventory import (
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.cohort import (
    CohortAnalysis,
    CohortEngine,
    CohortManifest,
    CohortPlayer,
    CohortSource,
    load_cohort_manifest,
    write_cohort_manifest,
)
from probability_lab.cohort_source_universe import (
    DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
    render_cohort_source_chunk_plan_v2_bytes,
)
from probability_lab.performance import PerformanceEngineContract


USERNAME = "descriptive-collection-fixture"
RETRIEVED = datetime(2025, 2, 1, tzinfo=timezone.utc)
TARGET_GAME_COUNT = 6


def _game(index: int, *, rating_delta: int = 0) -> dict[str, object]:
    date = f"2025.01.{index:02d}"
    game_number = 210_000_000 + index
    canonical_url = f"https://www.chess.com/game/live/{game_number}"
    tracked_is_white = index % 2 == 1
    white = USERNAME if tracked_is_white else f"opponent-{index}"
    black = f"opponent-{index}" if tracked_is_white else USERNAME
    pgn = f'''[Event "Synthetic Collection"]
[Site "Chess.com"]
[Date "{date}"]
[Round "1"]
[White "{white}"]
[Black "{black}"]
[Result "0-1"]
[Link "{canonical_url}"]
[UTCDate "{date}"]
[UTCTime "00:00:00"]
[TimeControl "180"]

1. f3 e5 2. g4 Qh4# 0-1'''
    white_rating = 3_200 + index + rating_delta
    black_rating = 3_100 + index + rating_delta
    return {
        "url": canonical_url,
        "pgn": pgn,
        "time_control": "180",
        "end_time": int(
            datetime(2025, 1, index, 0, 5, tzinfo=timezone.utc).timestamp()
        ),
        "rated": True,
        "uuid": f"00000000-0000-4000-8000-{index:012d}",
        "time_class": "blitz",
        "rules": "chess",
        "white": {
            "rating": white_rating,
            "result": "checkmated",
            "@id": f"https://api.chess.com/pub/player/{white}",
            "username": white,
        },
        "black": {
            "rating": black_rating,
            "result": "win",
            "@id": f"https://api.chess.com/pub/player/{black}",
            "username": black,
        },
    }


def _source_bodies(
    *,
    include_ready_quarantine: bool = False,
    last_game_is_nontarget: bool = False,
    permute_outcome_and_ratings: bool = False,
    rating_delta: int = 0,
) -> tuple[bytes, bytes]:
    games = [
        _game(index, rating_delta=rating_delta)
        for index in range(1, TARGET_GAME_COUNT + 1)
    ]
    if last_game_is_nontarget:
        games[-1]["time_control"] = "300"
        games[-1]["pgn"] = str(games[-1]["pgn"]).replace(
            '[TimeControl "180"]',
            '[TimeControl "300"]',
        )
    if permute_outcome_and_ratings:
        game = games[1]
        game["white"]["rating"] += 211
        game["black"]["rating"] += 377
        game["white"]["result"] = "agreed"
        game["black"]["result"] = "agreed"
        game["pgn"] = str(game["pgn"]).replace(
            '[Result "0-1"]',
            '[Result "1/2-1/2"]',
        ).replace("Qh4# 0-1", "Qh4# 1/2-1/2")
    pgn_body = ("\n\n".join(str(game["pgn"]) for game in games) + "\n").encode(
        "utf-8"
    )
    if include_ready_quarantine:
        quarantine = json.loads(json.dumps(games[0]))
        quarantine["url"] = "https://www.chess.com/game/live/219999999"
        quarantine["uuid"] = "00000000-0000-4000-8000-000000999999"
        quarantine["rules"] = "bughouse"
        quarantine["end_time"] = int(
            datetime(2025, 1, 7, 0, 5, tzinfo=timezone.utc).timestamp()
        )
        del quarantine["pgn"]
        games.append(quarantine)
    return (
        json.dumps(
            {"games": games},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        pgn_body,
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


def _create_store(
    path: Path,
    *,
    include_ready_quarantine: bool = False,
    last_game_is_nontarget: bool = False,
    permute_outcome_and_ratings: bool = False,
    rating_delta: int = 0,
) -> None:
    json_body, pgn_body = _source_bodies(
        include_ready_quarantine=include_ready_quarantine,
        last_game_is_nontarget=last_game_is_nontarget,
        permute_outcome_and_ratings=permute_outcome_and_ratings,
        rating_delta=rating_delta,
    )
    if include_ready_quarantine:
        store = ChessComStandardSubsetEvidenceStore(path)
        collector = ChessComStandardSubsetCollector(
            _SequenceClient([json_body, pgn_body]),  # type: ignore[arg-type]
            store,
            clock=lambda: RETRIEVED,
        )
    else:
        store = ChessComEvidenceStore(path)
        collector = ChessComCollector(
            _SequenceClient([json_body, pgn_body]),  # type: ignore[arg-type]
            store,
            clock=lambda: RETRIEVED,
        )
    json_result = collector.collect(
        ChessComRequest.month_json(USERNAME, 2025, 1)
    )
    pgn_result = collector.collect(
        ChessComRequest.month_pgn(USERNAME, 2025, 1)
    )
    store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )


def _source(store_path: Path) -> CohortSource:
    bundle = read_trusted_chesscom_bundle_inventory(
        store_path,
        username=USERNAME,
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
    include_ready_quarantine: bool = False,
    last_game_is_nontarget: bool = False,
    permute_outcome_and_ratings: bool = False,
    rating_delta: int = 0,
) -> Path:
    store_path = (root / "source.sqlite3").resolve()
    _create_store(
        store_path,
        include_ready_quarantine=include_ready_quarantine,
        last_game_is_nontarget=last_game_is_nontarget,
        permute_outcome_and_ratings=permute_outcome_and_ratings,
        rating_delta=rating_delta,
    )
    contract = PerformanceEngineContract(
        engine_name="Synthetic engine identity only",
        engine_author="fixture",
        engine_binary_sha256="a" * 64,
        engine_resolved_path=str((root / "unused-engine").resolve()),
        node_limit=1_000,
        hash_mebibytes=16,
    )
    manifest = CohortManifest(
        cohort_key="descriptive-collection-fixture",
        resolved_source_id="chess-cohort-resolved-sources-v1:" + "c" * 64,
        output_directory=root,
        engine=CohortEngine(contract=contract, timeout_seconds=30.0),
        analysis=CohortAnalysis(
            batch_games=TARGET_GAME_COUNT,
            max_total_games=20,
            max_total_positions=2_000,
            max_runs_per_player=4,
            move_vocabulary_id="move-vocabulary-v1:" + "d" * 64,
            opening_corpus_id="opening-corpus-v1:" + "e" * 64,
            minimum_group_games=1,
            minimum_group_moves=1,
        ),
        players=(
            CohortPlayer(
                username=USERNAME,
                store_path=store_path,
                sources=(_source(store_path),),
            ),
        ),
    )
    manifest_path = (root / "cohort.json").resolve()
    write_cohort_manifest(manifest_path, manifest)
    return manifest_path


def _tree_snapshot(root: Path) -> tuple[tuple[str, int, str], ...]:
    return tuple(
        (
            str(path.relative_to(root)),
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )


def _raw_observation_path(manifest_path: Path) -> Path:
    manifest = load_cohort_manifest(manifest_path)
    player = manifest.players[0]
    source = player.sources[0]
    with closing(sqlite3.connect(player.store_path)) as connection:
        row = connection.execute(
            "SELECT raw_content_path FROM source_observations_v2 "
            "WHERE acquisition_id = ?",
            (source.json_acquisition_id,),
        ).fetchone()
    if row is None:
        raise AssertionError("fixture acquisition has no raw content path")
    return (
        player.store_path.parent
        / f"{player.store_path.name}.evidence"
        / str(row[0])
    ).resolve()


def _unchecked_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


def _sha_payload(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _identified_bytes(
    payload: dict[str, object],
    *,
    version: str,
    id_key: str,
) -> bytes:
    content = {key: value for key, value in payload.items() if key != id_key}
    payload[id_key] = semantic_id(version, content)
    return canonical_json(payload).encode("utf-8") + b"\n"


def _unchecked_evidence_bytes(value: object, *, version: str) -> bytes:
    content = value._unchecked_content_mapping()
    return canonical_json(
        {"evidence_id": semantic_id(version, content), **content}
    ).encode("utf-8") + b"\n"


def _chunk_id(plan: object, index: int) -> str:
    return plan.chunks[index]._chunk_receipt_id


def _player_keys(value: object) -> list[list[str]]:
    return [
        [row.source_game_id, row.player_color, row._structural_id]
        for row in value.player_games
    ]


class _SpoofStr(str):
    pass


class _SpoofInt(int):
    pass


class _EvilBytes(bytes):
    pass


class BoardStructureDescriptiveChunkCollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.base_root = (cls.root / "base").resolve()
        cls.foreign_root = (cls.root / "foreign").resolve()
        cls.q_root = (cls.root / "ready-q").resolve()
        cls.base_root.mkdir()
        cls.foreign_root.mkdir()
        cls.q_root.mkdir()
        cls.base_manifest = _prepare_manifest(cls.base_root)
        cls.foreign_manifest = _prepare_manifest(
            cls.foreign_root,
            permute_outcome_and_ratings=True,
        )
        cls.q_manifest = _prepare_manifest(
            cls.q_root,
            include_ready_quarantine=True,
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
        cls.q_plan = build_cohort_source_chunk_plan_v2_from_file(
            cls.q_manifest,
            policy=cls.source_policy,
        )
        cls.board_children: list[object] = []
        cls.descriptive_children: list[object] = []
        original_board = (
            collection_module._derive_board_structure_chunk_exposure_v2_from_prepared
        )
        original_descriptive = (
            collection_module._derive_board_structure_descriptive_chunk_from_exact_upstream
        )

        def capture_board(*args: object, **kwargs: object):
            value = original_board(*args, **kwargs)
            cls.board_children.append(value)
            return value

        def capture_descriptive(*args: object, **kwargs: object):
            value = original_descriptive(*args, **kwargs)
            cls.descriptive_children.append(value)
            return value

        with (
            mock.patch.object(
                collection_module,
                "_derive_board_structure_chunk_exposure_v2_from_prepared",
                side_effect=capture_board,
            ),
            mock.patch.object(
                collection_module,
                "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                side_effect=capture_descriptive,
            ),
        ):
            cls.receipt = (
                build_board_structure_descriptive_chunk_collection_from_file(
                    cls.base_manifest,
                    source_plan=cls.plan,
                )
            )
        cls.raw = render_board_structure_descriptive_chunk_collection_bytes(
            cls.receipt
        )
        cls.q_receipt = (
            build_board_structure_descriptive_chunk_collection_from_file(
                cls.q_manifest,
                source_plan=cls.q_plan,
            )
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_public_surface_versions_policy_and_authority_are_exact(self) -> None:
        self.assertEqual(
            {
                "BoardStructureDescriptiveChunkCollectionAuthorityV1",
                "BoardStructureDescriptiveChunkCollectionCoverageV1",
                "BoardStructureDescriptiveChunkCollectionEntryV1",
                "BoardStructureDescriptiveChunkCollectionError",
                "BoardStructureDescriptiveChunkCollectionPolicyV1",
                "BoardStructureDescriptiveChunkCollectionReceiptV1",
                "build_board_structure_descriptive_chunk_collection_from_file",
                "render_board_structure_descriptive_chunk_collection_bytes",
                "validate_board_structure_descriptive_chunk_collection_bytes",
            },
            set(collection_module.__all__),
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-collection-policy-v1",
            self.receipt.policy.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-collection-authority-v1",
            self.receipt.authority.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-collection-entry-v1",
            self.receipt.entries[0].contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-collection-coverage-v1",
            self.receipt.coverage.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-collection-receipt-v1",
            self.receipt.contract_version,
        )
        policy = self.receipt.policy
        self.assertEqual(64, policy.maximum_chunk_count)
        self.assertEqual(5_000, policy.maximum_target_game_count)
        self.assertEqual(10_000, policy.maximum_player_game_count)
        self.assertEqual(39, policy.required_measurements_per_player_game)
        self.assertEqual(390_000, policy.maximum_measurement_count)
        self.assertEqual(
            536_870_912,
            policy.maximum_total_board_chunk_canonical_bytes,
        )
        self.assertEqual(
            536_870_912,
            policy.maximum_total_descriptive_chunk_canonical_bytes,
        )
        self.assertEqual(1_048_576, policy.maximum_collection_receipt_bytes)
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-collection-policy-v1:"
            "395dced6b8d58416c1e3c1775f7f6c56141bef2744ce7c55aaf5d37befe209e4",
            policy.policy_id,
        )
        authority = self.receipt.authority
        self.assertEqual(
            "after-one-complete-v2-board-replay-before-all-descriptive-"
            "chunk-projections-v1",
            authority.derivation_stage,
        )
        self.assertTrue(authority.all_plan_chunks_consumed)
        self.assertTrue(authority.all_chunks_from_one_replay_carrier)
        self.assertTrue(authority.source_generation_rechecked_after_last_chunk)
        self.assertFalse(authority.chunk_membership_may_define_reference_history)
        self.assertFalse(
            authority.target_game_vectors_are_same_game_pregame_features
        )
        self.assertFalse(authority.quarantine_exclusions_are_descriptive_vectors)
        self.assertFalse(authority.child_bodies_embedded)
        self.assertEqual(
            descriptive_module._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1.policy_id,
            authority.descriptive_chunk_policy_id,
        )
        self.assertEqual(
            observations.DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id,
            authority.descriptive_metric_registry_id,
        )

    def test_one_preparation_derives_and_projects_six_chunks_in_order(self) -> None:
        original_prepare = (
            collection_module._prepare_board_structure_chunk_replay_v2_from_file
        )
        original_board = (
            collection_module._derive_board_structure_chunk_exposure_v2_from_prepared
        )
        original_descriptive = (
            collection_module._derive_board_structure_descriptive_chunk_from_exact_upstream
        )
        original_snapshot = collection_module._snapshot_manifest_and_generations
        prepared_ids: list[int] = []
        requested_chunks: list[str] = []
        projected_board_ids: list[str] = []
        events: list[str] = []

        def snapshot(*args: object, **kwargs: object):
            events.append("snapshot")
            return original_snapshot(*args, **kwargs)

        def prepare(*args: object, **kwargs: object):
            events.append("prepare")
            value = original_prepare(*args, **kwargs)
            prepared_ids.append(id(value))
            return value

        def derive(prepared: object, *, chunk_receipt_v2_id: str):
            events.append("board")
            prepared_ids.append(id(prepared))
            requested_chunks.append(chunk_receipt_v2_id)
            return original_board(
                prepared,
                chunk_receipt_v2_id=chunk_receipt_v2_id,
            )

        def project(*args: object, **kwargs: object):
            events.append("descriptive")
            upstream = kwargs["upstream_board_chunk"]
            projected_board_ids.append(
                semantic_id(
                    board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                    upstream._unchecked_content_mapping(),
                )
            )
            return original_descriptive(*args, **kwargs)

        with (
            mock.patch.object(
                collection_module,
                "_snapshot_manifest_and_generations",
                side_effect=snapshot,
            ) as snapshots,
            mock.patch.object(
                collection_module,
                "_prepare_board_structure_chunk_replay_v2_from_file",
                side_effect=prepare,
            ) as preparation,
            mock.patch.object(
                collection_module,
                "_derive_board_structure_chunk_exposure_v2_from_prepared",
                side_effect=derive,
            ) as board_derivation,
            mock.patch.object(
                collection_module,
                "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                side_effect=project,
            ) as descriptive_projection,
            mock.patch.object(
                board_collection_module,
                "build_board_structure_chunk_collection_from_file",
                side_effect=AssertionError("public Board collection was called"),
            ) as public_board_collection,
            mock.patch.object(
                descriptive_module,
                "build_board_structure_descriptive_chunk_from_file",
                side_effect=AssertionError(
                    "public descriptive child builder was called"
                ),
            ) as public_descriptive_child,
        ):
            rebuilt = (
                build_board_structure_descriptive_chunk_collection_from_file(
                    self.base_manifest,
                    source_plan=self.plan,
                )
            )
        self.assertEqual(TARGET_GAME_COUNT, len(self.plan.chunks))
        self.assertEqual(1, preparation.call_count)
        self.assertEqual(TARGET_GAME_COUNT, board_derivation.call_count)
        self.assertEqual(TARGET_GAME_COUNT, descriptive_projection.call_count)
        self.assertEqual(2, snapshots.call_count)
        self.assertEqual("snapshot", events[0])
        self.assertEqual("snapshot", events[-1])
        self.assertGreater(
            max(index for index, event in enumerate(events) if event == "snapshot"),
            max(
                index
                for index, event in enumerate(events)
                if event == "descriptive"
            ),
        )
        self.assertEqual(1, len(set(prepared_ids)))
        self.assertEqual(
            [_chunk_id(self.plan, index) for index in range(TARGET_GAME_COUNT)],
            requested_chunks,
        )
        self.assertEqual(
            [item.upstream_board_chunk_evidence_v2_id for item in rebuilt.entries],
            projected_board_ids,
        )
        self.assertEqual(
            self.receipt._unchecked_content_mapping(),
            rebuilt._unchecked_content_mapping(),
        )
        public_board_collection.assert_not_called()
        public_descriptive_child.assert_not_called()

    def test_each_public_operation_has_one_preparation_and_no_child_public_replay(self) -> None:
        original_prepare = (
            collection_module._prepare_board_structure_chunk_replay_v2_from_file
        )
        original_board = (
            collection_module._derive_board_structure_chunk_exposure_v2_from_prepared
        )
        original_descriptive = (
            collection_module._derive_board_structure_descriptive_chunk_from_exact_upstream
        )
        original_snapshot = collection_module._snapshot_manifest_and_generations
        operations = (
            lambda: build_board_structure_descriptive_chunk_collection_from_file(
                self.base_manifest,
                source_plan=self.plan,
            ),
            lambda: self.receipt.receipt_id,
            self.receipt.to_mapping,
            lambda: render_board_structure_descriptive_chunk_collection_bytes(
                self.receipt
            ),
            lambda: validate_board_structure_descriptive_chunk_collection_bytes(
                self.raw,
                manifest_path=self.base_manifest,
                source_plan=self.plan,
            ),
        )
        for operation in operations:
            with (
                self.subTest(operation=operation),
                mock.patch.object(
                    collection_module,
                    "_prepare_board_structure_chunk_replay_v2_from_file",
                    wraps=original_prepare,
                ) as preparation,
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_chunk_exposure_v2_from_prepared",
                    wraps=original_board,
                ) as board_derivation,
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                    wraps=original_descriptive,
                ) as descriptive_projection,
                mock.patch.object(
                    collection_module,
                    "_snapshot_manifest_and_generations",
                    wraps=original_snapshot,
                ) as snapshots,
                mock.patch.object(
                    board_chunk_module.BoardStructureChunkExposureEvidenceV2,
                    "evidence_id",
                    new_callable=mock.PropertyMock,
                    side_effect=AssertionError("Board child evidence_id replayed"),
                ),
                mock.patch.object(
                    board_chunk_module.BoardStructureChunkExposureEvidenceV2,
                    "to_mapping",
                    side_effect=AssertionError("Board child mapping replayed"),
                ),
                mock.patch.object(
                    board_chunk_module,
                    "render_board_structure_chunk_exposure_v2_bytes",
                    side_effect=AssertionError("Board child renderer replayed"),
                ),
                mock.patch.object(
                    descriptive_module.BoardStructureDescriptiveChunkEvidenceV1,
                    "evidence_id",
                    new_callable=mock.PropertyMock,
                    side_effect=AssertionError(
                        "descriptive child evidence_id replayed"
                    ),
                ),
                mock.patch.object(
                    descriptive_module.BoardStructureDescriptiveChunkEvidenceV1,
                    "to_mapping",
                    side_effect=AssertionError("descriptive child mapping replayed"),
                ),
                mock.patch.object(
                    descriptive_module,
                    "render_board_structure_descriptive_chunk_bytes",
                    side_effect=AssertionError(
                        "descriptive child renderer replayed"
                    ),
                ),
            ):
                operation()
            self.assertEqual(1, preparation.call_count)
            self.assertEqual(TARGET_GAME_COUNT, board_derivation.call_count)
            self.assertEqual(TARGET_GAME_COUNT, descriptive_projection.call_count)
            self.assertEqual(2, snapshots.call_count)

        with mock.patch.object(
            collection_module,
            "_prepare_board_structure_chunk_replay_v2_from_file",
            side_effect=AssertionError("structural construction replayed source"),
        ) as preparation:
            rebuilt = replace(self.receipt)
        preparation.assert_not_called()
        self.assertEqual(
            self.receipt._unchecked_content_mapping(),
            rebuilt._unchecked_content_mapping(),
        )

    def test_entries_match_exact_children_and_canonical_digests(self) -> None:
        self.assertEqual(TARGET_GAME_COUNT, len(self.receipt.entries))
        self.assertEqual(TARGET_GAME_COUNT, len(self.board_children))
        self.assertEqual(TARGET_GAME_COUNT, len(self.descriptive_children))
        for index, (outer, entry, board_child, descriptive_child) in enumerate(
            zip(
                self.plan.chunks,
                self.receipt.entries,
                self.board_children,
                self.descriptive_children,
                strict=True,
            )
        ):
            board_raw = _unchecked_evidence_bytes(
                board_child,
                version=(
                    board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION
                ),
            )
            descriptive_raw = _unchecked_evidence_bytes(
                descriptive_child,
                version=(
                    descriptive_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION
                ),
            )
            board_id = semantic_id(
                board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                board_child._unchecked_content_mapping(),
            )
            descriptive_id = semantic_id(
                descriptive_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
                descriptive_child._unchecked_content_mapping(),
            )
            vectors = descriptive_child.player_game_vectors
            self.assertEqual(index, entry.chunk_index)
            self.assertEqual(outer._chunk_receipt_id, entry.chunk_receipt_v2_id)
            self.assertEqual(
                outer.portable_membership_id,
                entry.portable_membership_id,
            )
            self.assertEqual(
                board_child.chunk_authority.authority_id,
                entry.upstream_board_chunk_authority_id,
            )
            self.assertEqual(board_id, entry.upstream_board_chunk_evidence_v2_id)
            self.assertEqual(
                hashlib.sha256(board_raw).hexdigest(),
                entry.upstream_board_chunk_canonical_sha256,
            )
            self.assertEqual(
                len(board_raw),
                entry.upstream_board_chunk_canonical_byte_count,
            )
            self.assertEqual(
                descriptive_child.authority.authority_id,
                entry.descriptive_chunk_authority_id,
            )
            self.assertEqual(
                descriptive_child.coverage.coverage_id,
                entry.descriptive_chunk_coverage_id,
            )
            self.assertEqual(descriptive_id, entry.descriptive_chunk_evidence_id)
            self.assertEqual(
                hashlib.sha256(descriptive_raw).hexdigest(),
                entry.descriptive_chunk_canonical_sha256,
            )
            self.assertEqual(
                len(descriptive_raw),
                entry.descriptive_chunk_canonical_byte_count,
            )
            self.assertEqual(
                _sha_payload(
                    list(outer.standard_chunk_receipt.member_source_game_ids)
                ),
                entry.member_source_game_ids_sha256,
            )
            self.assertEqual(
                _sha_payload(_player_keys(board_child)),
                entry.player_game_key_sequence_sha256,
            )
            self.assertEqual(
                _sha_payload([item.vector_id for item in vectors]),
                entry.descriptive_vector_id_sequence_sha256,
            )
            self.assertEqual(1, entry.game_count)
            self.assertEqual(2, entry.player_game_count)
            self.assertEqual(78, entry.measurement_count)
            self.assertEqual(
                entry.measurement_count,
                entry.observed_measurement_count
                + entry.not_applicable_measurement_count,
            )
            self.assertEqual(0, entry.resolved_quarantine_group_count)
            self.assertEqual(0, entry.quarantine_vector_count)

    def test_target_vector_measurement_and_digest_conservation_is_exact(self) -> None:
        target_ids = [
            source_game_id
            for outer in self.plan.chunks
            for source_game_id in outer.standard_chunk_receipt.member_source_game_ids
        ]
        player_keys = [
            key
            for child in self.board_children
            for key in _player_keys(child)
        ]
        vector_ids = [
            vector.vector_id
            for child in self.descriptive_children
            for vector in child.player_game_vectors
        ]
        self.assertEqual(TARGET_GAME_COUNT, len(set(target_ids)))
        self.assertEqual(2 * TARGET_GAME_COUNT, len(player_keys))
        self.assertEqual(len(player_keys), len({tuple(item) for item in player_keys}))
        self.assertEqual(len(vector_ids), len(set(vector_ids)))
        for source_game_id in target_ids:
            self.assertEqual(
                ["black", "white"],
                [item[1] for item in player_keys if item[0] == source_game_id],
            )
        coverage = self.receipt.coverage
        self.assertEqual(TARGET_GAME_COUNT, coverage.source_plan_chunk_count)
        self.assertEqual(TARGET_GAME_COUNT, coverage.catalogued_chunk_count)
        self.assertEqual(
            TARGET_GAME_COUNT,
            coverage.source_plan_target_game_count,
        )
        self.assertEqual(
            TARGET_GAME_COUNT,
            coverage.catalogued_unique_target_game_count,
        )
        self.assertEqual(2 * TARGET_GAME_COUNT, coverage.catalogued_player_game_count)
        self.assertEqual(
            39 * 2 * TARGET_GAME_COUNT,
            coverage.catalogued_measurement_count,
        )
        self.assertEqual(
            coverage.catalogued_measurement_count,
            coverage.catalogued_observed_measurement_count
            + coverage.catalogued_not_applicable_measurement_count,
        )
        self.assertEqual(
            _sha_payload(target_ids),
            coverage.ordered_target_source_game_ids_sha256,
        )
        self.assertEqual(
            _sha_payload(player_keys),
            coverage.ordered_player_game_key_sequence_sha256,
        )
        self.assertEqual(
            _sha_payload(vector_ids),
            coverage.ordered_descriptive_vector_id_sequence_sha256,
        )
        self.assertEqual(
            sum(
                item.upstream_board_chunk_canonical_byte_count
                for item in self.receipt.entries
            ),
            coverage.total_board_chunk_canonical_byte_count,
        )
        self.assertEqual(
            sum(
                item.descriptive_chunk_canonical_byte_count
                for item in self.receipt.entries
            ),
            coverage.total_descriptive_chunk_canonical_byte_count,
        )
        self.assertEqual(
            "exact-no-missing-duplicate-or-extra-descriptive-targets-v1",
            coverage.conservation_status,
        )

    def test_ready_quarantine_is_bound_but_never_a_vector_or_measurement(self) -> None:
        universe = self.q_plan.source_universe
        quarantine_ids = {
            item.portable_exclusion.source_game_id
            for item in universe.quarantine_exclusion_bindings
        }
        self.assertEqual(1, len(quarantine_ids))
        self.assertEqual(
            1,
            self.q_receipt.coverage.resolved_quarantine_group_count,
        )
        self.assertEqual(
            1,
            self.q_receipt.coverage.resolved_quarantine_lineage_occurrence_count,
        )
        self.assertEqual(0, self.q_receipt.coverage.quarantine_vector_count)
        nested = self.q_receipt.authority.upstream_board_chunk_collection_authority
        self.assertEqual(
            universe._full_source_universe_id,
            nested.full_source_universe_id,
        )
        self.assertEqual(
            universe.chronological_standard_universe.source_universe_id,
            nested.reference_history_universe_id,
        )
        self.assertNotEqual(
            nested.full_source_universe_id,
            nested.reference_history_universe_id,
        )
        for entry, outer in zip(
            self.q_receipt.entries,
            self.q_plan.chunks,
            strict=True,
        ):
            self.assertEqual(1, entry.resolved_quarantine_group_count)
            self.assertEqual(0, entry.quarantine_vector_count)
            self.assertTrue(
                quarantine_ids.isdisjoint(
                    outer.standard_chunk_receipt.member_source_game_ids
                )
            )

        board_child = build_board_structure_chunk_exposure_v2_from_file(
            self.q_manifest,
            source_plan=self.q_plan,
            chunk_receipt_v2_id=_chunk_id(self.q_plan, 0),
        )
        descriptive_child = (
            descriptive_module._derive_board_structure_descriptive_chunk_from_exact_upstream(
                self.q_manifest,
                source_plan=self.q_plan,
                policy=(
                    descriptive_module._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1
                ),
                upstream_board_chunk=board_child,
            )
        )
        first, second = descriptive_child.player_game_vectors
        quarantine_vector = _unchecked_copy(
            first,
            source_game_id=next(iter(quarantine_ids)),
        )
        forged_child = _unchecked_copy(
            descriptive_child,
            player_game_vectors=(quarantine_vector, second),
        )
        with (
            mock.patch.object(
                collection_module,
                "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                return_value=forged_child,
            ),
            self.assertRaises(BoardStructureDescriptiveChunkCollectionError),
        ):
            build_board_structure_descriptive_chunk_collection_from_file(
                self.q_manifest,
                source_plan=self.q_plan,
            )

    def test_outcome_and_postgame_rating_permutation_preserves_measurements(self) -> None:
        foreign_children: list[object] = []
        original_projection = (
            collection_module._derive_board_structure_descriptive_chunk_from_exact_upstream
        )

        def capture(*args: object, **kwargs: object):
            value = original_projection(*args, **kwargs)
            foreign_children.append(value)
            return value

        with mock.patch.object(
            collection_module,
            "_derive_board_structure_descriptive_chunk_from_exact_upstream",
            side_effect=capture,
        ):
            foreign = (
                build_board_structure_descriptive_chunk_collection_from_file(
                    self.foreign_manifest,
                    source_plan=self.foreign_plan,
                )
            )
        self.assertEqual(TARGET_GAME_COUNT, len(foreign_children))
        self.assertEqual(
            tuple(item.member_source_game_ids_sha256 for item in self.receipt.entries),
            tuple(item.member_source_game_ids_sha256 for item in foreign.entries),
        )

        def measurement_signature(children: list[object]) -> tuple[object, ...]:
            return tuple(
                (
                    vector.source_game_id,
                    vector.player_color,
                    tuple(
                        (
                            item.metric_code,
                            item.status,
                            item.reason_code,
                            item.numerator,
                            item.denominator,
                            item.value_ppm,
                        )
                        for item in vector.measurements
                    ),
                )
                for child in children
                for vector in child.player_game_vectors
            )

        self.assertEqual(
            measurement_signature(self.descriptive_children),
            measurement_signature(foreign_children),
        )
        self.assertNotEqual(
            self.receipt.receipt_id,
            foreign.receipt_id,
            "source-bound provenance may change while measurements remain blind",
        )

    def test_missing_repeated_reordered_and_foreign_plan_chunks_refuse_before_prepare(self) -> None:
        first, second, *remaining = self.plan.chunks
        forged_plans = (
            _unchecked_copy(self.plan, chunks=(first, *remaining)),
            _unchecked_copy(self.plan, chunks=(first, first, *remaining)),
            _unchecked_copy(self.plan, chunks=(second, first, *remaining)),
            _unchecked_copy(
                self.plan,
                chunks=(self.foreign_plan.chunks[0], *self.plan.chunks[1:]),
            ),
        )
        with mock.patch.object(
            collection_module,
            "_prepare_board_structure_chunk_replay_v2_from_file",
            side_effect=AssertionError("invalid chunks reached preparation"),
        ) as preparation:
            for forged in forged_plans:
                with self.subTest(chunks=forged.chunks), self.assertRaises(
                    BoardStructureDescriptiveChunkCollectionError
                ):
                    build_board_structure_descriptive_chunk_collection_from_file(
                        self.base_manifest,
                        source_plan=forged,
                    )
        preparation.assert_not_called()

    def test_missing_extra_duplicate_and_nonreciprocal_vectors_refuse(self) -> None:
        child = self.descriptive_children[0]
        black, white = child.player_game_vectors
        for vectors in (
            (black,),
            (black, white, black),
            (black, black),
            (white, black),
        ):
            forged = _unchecked_copy(child, player_game_vectors=vectors)
            with (
                self.subTest(vectors=vectors),
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                    return_value=forged,
                ),
                self.assertRaises(BoardStructureDescriptiveChunkCollectionError),
            ):
                build_board_structure_descriptive_chunk_collection_from_file(
                    self.base_manifest,
                    source_plan=self.plan,
                )

    def test_compact_entry_coverage_and_authority_forgery_fail_public_boundary(self) -> None:
        entry = self.receipt.entries[0]
        entry_changes = (
            {"upstream_board_chunk_canonical_sha256": "0" * 64},
            {"descriptive_chunk_canonical_sha256": "0" * 64},
            {"member_source_game_ids_sha256": "0" * 64},
            {"player_game_key_sequence_sha256": "0" * 64},
            {"descriptive_vector_id_sequence_sha256": "0" * 64},
            {
                "descriptive_chunk_canonical_byte_count": (
                    entry.descriptive_chunk_canonical_byte_count + 1
                )
            },
        )
        forged_roots: list[object] = []
        for change in entry_changes:
            forged_entry = replace(entry, **change)
            forged_roots.append(
                _unchecked_copy(
                    self.receipt,
                    entries=(forged_entry, *self.receipt.entries[1:]),
                )
            )
        forged_roots.extend((
            _unchecked_copy(
                self.receipt,
                coverage=replace(
                    self.receipt.coverage,
                    ordered_descriptive_vector_id_sequence_sha256="0" * 64,
                ),
            ),
            _unchecked_copy(
                self.receipt,
                authority=_unchecked_copy(
                    self.receipt.authority,
                    descriptive_metric_registry_id=(
                        observations.METRIC_REGISTRY_VERSION + ":" + "0" * 64
                    ),
                ),
            ),
        ))
        for forged in forged_roots:
            for operation in (
                lambda value=forged: value.receipt_id,
                forged.to_mapping,
                lambda value=forged: (
                    render_board_structure_descriptive_chunk_collection_bytes(
                        value
                    )
                ),
            ):
                with self.assertRaises(
                    BoardStructureDescriptiveChunkCollectionError
                ):
                    operation()

    def test_object_new_nested_replace_and_primitive_subclasses_fail_closed(self) -> None:
        bypass = object.__new__(BoardStructureDescriptiveChunkCollectionReceiptV1)
        for item in fields(BoardStructureDescriptiveChunkCollectionReceiptV1):
            object.__setattr__(bypass, item.name, getattr(self.receipt, item.name))
        object.__setattr__(
            bypass,
            "manifest_path",
            (self.root / "missing.json").resolve(),
        )
        spoofed_entry = _unchecked_copy(
            self.receipt.entries[0],
            descriptive_chunk_canonical_sha256=_SpoofStr(
                self.receipt.entries[0].descriptive_chunk_canonical_sha256
            ),
        )
        spoofed_coverage = _unchecked_copy(
            self.receipt.coverage,
            catalogued_chunk_count=_SpoofInt(
                self.receipt.coverage.catalogued_chunk_count
            ),
        )
        spoofed_policy = _unchecked_copy(
            self.receipt.policy,
            maximum_chunk_count=_SpoofInt(
                self.receipt.policy.maximum_chunk_count
            ),
        )
        forged = (
            bypass,
            _unchecked_copy(
                self.receipt,
                entries=(spoofed_entry, *self.receipt.entries[1:]),
            ),
            _unchecked_copy(self.receipt, coverage=spoofed_coverage),
            _unchecked_copy(self.receipt, policy=spoofed_policy),
        )
        for value in forged:
            for operation in (
                lambda current=value: current.receipt_id,
                value.to_mapping,
                lambda current=value: (
                    render_board_structure_descriptive_chunk_collection_bytes(
                        current
                    )
                ),
            ):
                with self.assertRaises(
                    BoardStructureDescriptiveChunkCollectionError
                ):
                    operation()

    def test_every_collection_cap_refuses_without_truncation(self) -> None:
        default = (
            collection_module._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_V1
        )
        reductions = (
            {"maximum_chunk_count": 5},
            {"maximum_target_game_count": 5},
            {"maximum_player_game_count": 11},
            {"maximum_measurement_count": 467},
            {"maximum_total_board_chunk_canonical_bytes": 1},
            {"maximum_total_descriptive_chunk_canonical_bytes": 1},
            {"maximum_collection_receipt_bytes": 1},
        )
        for change in reductions:
            with self.subTest(change=change), self.assertRaises(
                BoardStructureDescriptiveChunkCollectionError
            ):
                build_board_structure_descriptive_chunk_collection_from_file(
                    self.base_manifest,
                    source_plan=self.plan,
                    policy=replace(default, **change),
                )
        with self.assertRaises(BoardStructureDescriptiveChunkCollectionError):
            replace(default, required_measurements_per_player_game=38)

    def test_hostile_noncanonical_nested_and_low_cap_bytes_refuse_before_replay(self) -> None:
        extra = json.loads(self.raw)
        extra["entries"][0]["extra"] = True
        extra_raw = _identified_bytes(
            extra,
            version=(
                collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            id_key="receipt_id",
        )
        low_cap = json.loads(self.raw)
        low_cap["policy"]["maximum_total_descriptive_chunk_canonical_bytes"] = 1
        low_cap["policy"]["policy_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_VERSION,
            {
                key: value
                for key, value in low_cap["policy"].items()
                if key != "policy_id"
            },
        )
        low_cap_raw = _identified_bytes(
            low_cap,
            version=(
                collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            id_key="receipt_id",
        )
        bool_count = json.loads(self.raw)
        bool_count["coverage"]["catalogued_chunk_count"] = True
        bool_count["coverage"]["coverage_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_COVERAGE_VERSION,
            {
                key: value
                for key, value in bool_count["coverage"].items()
                if key != "coverage_id"
            },
        )
        bool_count_raw = _identified_bytes(
            bool_count,
            version=(
                collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            id_key="receipt_id",
        )
        additive = json.loads(self.raw)
        additive["coverage"]["catalogued_observed_measurement_count"] += 1
        additive["coverage"]["coverage_id"] = semantic_id(
            collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_COVERAGE_VERSION,
            {
                key: value
                for key, value in additive["coverage"].items()
                if key != "coverage_id"
            },
        )
        additive_raw = _identified_bytes(
            additive,
            version=(
                collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            id_key="receipt_id",
        )
        long_text = json.loads(self.raw)
        long_text["claim_boundary"]["artifact_kind"] = "x" * 1_025
        long_text_raw = _identified_bytes(
            long_text,
            version=(
                collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            id_key="receipt_id",
        )
        large_list = json.loads(self.raw)
        large_list["entries"] = [{} for _ in range(10_001)]
        large_list_raw = _identified_bytes(
            large_list,
            version=(
                collection_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            id_key="receipt_id",
        )
        reversed_root = dict(reversed(tuple(json.loads(self.raw).items())))
        invalid = (
            _EvilBytes(self.raw),
            self.raw[:-1],
            b" " + self.raw,
            self.raw + b"\n",
            json.dumps(json.loads(self.raw), indent=2).encode("utf-8") + b"\n",
            json.dumps(reversed_root, separators=(",", ":")).encode("utf-8")
            + b"\n",
            extra_raw,
            low_cap_raw,
            bool_count_raw,
            additive_raw,
            long_text_raw,
            large_list_raw,
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode("utf-8"),
            ("[" * 40 + "0" + "]" * 40).encode("utf-8"),
            b'"\\ud800"\n',
            b"\xff",
            b"x" * (collection_module.MAX_COLLECTION_RECEIPT_BYTES + 1),
        )
        with (
            mock.patch.object(
                collection_module,
                "_build_board_structure_descriptive_chunk_collection_from_file",
                side_effect=AssertionError("hostile bytes reached source replay"),
            ) as rebuild,
            mock.patch.object(
                collection_module,
                "_prepare_board_structure_chunk_replay_v2_from_file",
                side_effect=AssertionError("hostile bytes reached preparation"),
            ) as preparation,
            mock.patch.object(
                collection_module,
                "_snapshot_manifest_and_generations",
                side_effect=AssertionError("hostile bytes reached source snapshot"),
            ) as snapshots,
        ):
            for raw in invalid:
                with self.subTest(raw=bytes(raw)[:40]), self.assertRaises(
                    BoardStructureDescriptiveChunkCollectionError
                ):
                    validate_board_structure_descriptive_chunk_collection_bytes(
                        raw,
                        manifest_path=self.base_manifest,
                        source_plan=self.plan,
                    )
        rebuild.assert_not_called()
        preparation.assert_not_called()
        snapshots.assert_not_called()

    def test_source_child_and_collection_versions_are_mutually_rejected(self) -> None:
        board_raw = _unchecked_evidence_bytes(
            self.board_children[0],
            version=board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
        )
        descriptive_raw = _unchecked_evidence_bytes(
            self.descriptive_children[0],
            version=descriptive_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
        )
        source_raw = render_cohort_source_chunk_plan_v2_bytes(self.plan)
        board_collection = (
            board_collection_module.build_board_structure_chunk_collection_from_file(
                self.base_manifest,
                source_plan=self.plan,
            )
        )
        board_collection_raw = render_board_structure_chunk_collection_bytes(
            board_collection
        )
        for raw in (
            board_raw,
            descriptive_raw,
            source_raw,
            board_collection_raw,
        ):
            with self.assertRaises(
                BoardStructureDescriptiveChunkCollectionError
            ):
                validate_board_structure_descriptive_chunk_collection_bytes(
                    raw,
                    manifest_path=self.base_manifest,
                    source_plan=self.plan,
                )
        with self.assertRaises(BoardStructureDescriptiveChunkError):
            validate_board_structure_descriptive_chunk_bytes(
                self.raw,
                manifest_path=self.base_manifest,
                source_plan=self.plan,
            )
        with self.assertRaises(BoardStructureChunkCollectionError):
            validate_board_structure_chunk_collection_bytes(
                self.raw,
                manifest_path=self.base_manifest,
                source_plan=self.plan,
            )
        with self.assertRaises(BoardStructureChunkExposureV2Error):
            validate_board_structure_chunk_exposure_v2_bytes(
                self.raw,
                manifest_path=self.base_manifest,
                source_plan=self.plan,
            )

    def test_foreign_stale_and_mid_collection_source_drift_refuse(self) -> None:
        with self.assertRaises(BoardStructureDescriptiveChunkCollectionError):
            build_board_structure_descriptive_chunk_collection_from_file(
                self.base_manifest,
                source_plan=self.foreign_plan,
            )
        with self.assertRaises(BoardStructureDescriptiveChunkCollectionError):
            build_board_structure_descriptive_chunk_collection_from_file(
                self.foreign_manifest,
                source_plan=self.plan,
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_manifest(root)
            plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path,
                policy=self.source_policy,
            )
            raw_path = _raw_observation_path(manifest_path)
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
                        "stale source reached Board child derivation"
                    ),
                ) as derivation,
                self.assertRaises(BoardStructureDescriptiveChunkCollectionError),
            ):
                build_board_structure_descriptive_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )
            derivation.assert_not_called()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_manifest(root)
            plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path,
                policy=self.source_policy,
            )
            raw_path = _raw_observation_path(manifest_path)
            original_projection = (
                collection_module._derive_board_structure_descriptive_chunk_from_exact_upstream
            )
            calls = 0

            def project(*args: object, **kwargs: object):
                nonlocal calls
                value = original_projection(*args, **kwargs)
                calls += 1
                if calls == len(plan.chunks):
                    raw_path.touch()
                return value

            with (
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                    side_effect=project,
                ),
                self.assertRaises(BoardStructureDescriptiveChunkCollectionError),
            ):
                build_board_structure_descriptive_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_manifest(
                root,
                include_ready_quarantine=True,
            )
            plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path,
                policy=self.source_policy,
            )
            raw_path = _raw_observation_path(manifest_path)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][-1]["white"]["rating"] += 1
            raw_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    collection_module,
                    "_derive_board_structure_chunk_exposure_v2_from_prepared",
                    side_effect=AssertionError(
                        "quarantine drift reached Board child derivation"
                    ),
                ) as derivation,
                self.assertRaises(BoardStructureDescriptiveChunkCollectionError),
            ):
                build_board_structure_descriptive_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )
            derivation.assert_not_called()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest_path = _prepare_manifest(
                root,
                last_game_is_nontarget=True,
            )
            plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
            self.assertEqual(TARGET_GAME_COUNT - 1, len(plan.chunks[0].standard_chunk_receipt.member_source_game_ids))
            raw_path = _raw_observation_path(manifest_path)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            payload["games"][-1]["white"]["rating"] += 1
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
                self.assertRaises(BoardStructureDescriptiveChunkCollectionError),
            ):
                build_board_structure_descriptive_chunk_collection_from_file(
                    manifest_path,
                    source_plan=plan,
                )
            derivation.assert_not_called()

    def test_relocation_is_path_neutral_and_public_mapping_is_compact(self) -> None:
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
            output_directory=relocated_root,
            players=(replace(manifest.players[0], store_path=relocated_store),),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated_plan = build_cohort_source_chunk_plan_v2_from_file(
            relocated_path,
            policy=self.source_policy,
        )
        relocated = (
            build_board_structure_descriptive_chunk_collection_from_file(
                relocated_path,
                source_plan=relocated_plan,
            )
        )
        relocated_raw = (
            render_board_structure_descriptive_chunk_collection_bytes(
                relocated
            )
        )
        self.assertEqual(
            self.receipt._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        self.assertEqual(self.raw, relocated_raw)
        public = json.loads(self.raw)
        self.assertEqual(
            {
                "authority",
                "claim_boundary",
                "contract_version",
                "coverage",
                "entries",
                "policy",
                "receipt_id",
            },
            set(public),
        )
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))
        self.assertNotIn(str(relocated_root), relocated_raw.decode("utf-8"))
        self.assertNotIn("player_game_vectors", public)
        self.assertFalse(public["authority"]["child_bodies_embedded"])
        self.assertFalse(
            public["claim_boundary"][
                "player_game_rows_or_descriptive_vectors_embedded"
            ]
        )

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
                side_effect=AssertionError("collection constructed source store"),
            ) as source_store,
            mock.patch.object(
                ChessComStandardSubsetEvidenceStore,
                "__init__",
                side_effect=AssertionError("collection constructed subset store"),
            ) as subset_store,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("collection attempted writer"),
            ) as writer,
            mock.patch(
                "probability_lab.cli.main",
                side_effect=AssertionError("collection attempted CLI"),
            ) as cli,
            mock.patch.object(
                urllib.request,
                "urlopen",
                side_effect=AssertionError("collection attempted network"),
            ) as network,
            mock.patch.object(
                subprocess,
                "Popen",
                side_effect=AssertionError("collection attempted subprocess"),
            ) as process,
        ):
            value = (
                build_board_structure_descriptive_chunk_collection_from_file(
                    self.q_manifest,
                    source_plan=self.q_plan,
                )
            )
            value.receipt_id
            value.to_mapping()
            raw = render_board_structure_descriptive_chunk_collection_bytes(
                value
            )
            replayed = (
                validate_board_structure_descriptive_chunk_collection_bytes(
                    raw,
                    manifest_path=self.q_manifest,
                    source_plan=self.q_plan,
                )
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
        cli.assert_not_called()
        network.assert_not_called()
        process.assert_not_called()
        self.assertEqual(before, _tree_snapshot(self.q_root))
        self.assertFalse(tuple(self.q_root.rglob("*-wal")))
        self.assertFalse(tuple(self.q_root.rglob("*-shm")))
        self.assertFalse(tuple(self.q_root.rglob("*-journal")))
