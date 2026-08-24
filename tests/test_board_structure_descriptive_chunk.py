from __future__ import annotations

"""Adversarial acceptance for one replay-backed descriptive V2 chunk."""

from dataclasses import fields, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.request

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk_module
from probability_lab import board_structure_descriptive_chunk as chunk_module
from probability_lab import board_structure_descriptive_observations as observations
from probability_lab.board_structure_chunk_exposure_v2 import (
    BoardStructureChunkExposureEvidenceV2,
    BoardStructureChunkExposureV2Error,
    build_board_structure_chunk_exposure_v2_from_file,
    render_board_structure_chunk_exposure_v2_bytes,
    validate_board_structure_chunk_exposure_v2_bytes,
)
from probability_lab.board_structure_descriptive_chunk import (
    BoardStructureDescriptiveChunkAuthorityV1,
    BoardStructureDescriptiveChunkCoverageV1,
    BoardStructureDescriptiveChunkError,
    BoardStructureDescriptiveChunkEvidenceV1,
    BoardStructureDescriptiveChunkPolicyV1,
    build_board_structure_descriptive_chunk_from_file,
    render_board_structure_descriptive_chunk_bytes,
    validate_board_structure_descriptive_chunk_bytes,
)
from probability_lab.board_structure_descriptive_observations import (
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
    project_board_structure_player_game_descriptive_v1,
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
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from probability_lab.performance import PerformanceEngineContract


USERNAME = "descriptive-fixture"
RETRIEVED = datetime(2025, 2, 1, tzinfo=timezone.utc)

GAME_ONE_PGN = """[Event "Synthetic Arena"]
[Site "Chess.com"]
[Date "2025.01.01"]
[Round "1"]
[White "descriptive-fixture"]
[Black "opponent-one"]
[Result "0-1"]
[Link "https://www.chess.com/game/live/200000001"]
[UTCDate "2025.01.01"]
[UTCTime "00:00:00"]

1. f3 e5 2. g4 Qh4# 0-1"""

GAME_TWO_PGN = """[Event "Synthetic Arena"]
[Site "Chess.com"]
[Date "2025.01.02"]
[Round "2"]
[White "opponent-two"]
[Black "descriptive-fixture"]
[Result "1-0"]
[Link "https://www.chess.com/game/live/200000002"]
[UTCDate "2025.01.02"]
[UTCTime "00:00:00"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"""


def _source_bodies(
    *,
    second_rating_delta: int = 0,
    include_ready_quarantine: bool = False,
) -> tuple[bytes, bytes]:
    games = [
        {
            "url": "https://www.chess.com/game/live/200000001",
            "pgn": GAME_ONE_PGN,
            "time_control": "180",
            "end_time": 1_735_690_200,
            "rated": True,
            "uuid": "00000000-0000-4000-8000-000000000011",
            "time_class": "blitz",
            "rules": "chess",
            "white": {
                "rating": 3200,
                "result": "checkmated",
                "@id": "https://api.chess.com/pub/player/descriptive-fixture",
                "username": "descriptive-fixture",
            },
            "black": {
                "rating": 3100,
                "result": "win",
                "@id": "https://api.chess.com/pub/player/opponent-one",
                "username": "opponent-one",
            },
        },
        {
            "url": "https://www.chess.com/game/live/200000002",
            "pgn": GAME_TWO_PGN,
            "time_control": "180",
            "end_time": 1_735_776_600,
            "rated": True,
            "uuid": "00000000-0000-4000-8000-000000000012",
            "time_class": "blitz",
            "rules": "chess",
            "white": {
                "rating": 3000,
                "result": "win",
                "@id": "https://api.chess.com/pub/player/opponent-two",
                "username": "opponent-two",
            },
            "black": {
                "rating": 3210,
                "result": "checkmated",
                "@id": "https://api.chess.com/pub/player/descriptive-fixture",
                "username": "descriptive-fixture",
            },
        },
    ]
    games[1]["white"]["rating"] += second_rating_delta
    if include_ready_quarantine:
        quarantine = json.loads(json.dumps(games[0]))
        quarantine["url"] = "https://www.chess.com/game/live/200000099"
        quarantine["uuid"] = "00000000-0000-4000-8000-000000000099"
        quarantine["end_time"] = 1_735_863_000
        quarantine["rules"] = "bughouse"
        del quarantine["pgn"]
        games.append(quarantine)
    return (
        json.dumps(
            {"games": games},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        (GAME_ONE_PGN + "\n\n" + GAME_TWO_PGN + "\n").encode("utf-8"),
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
    second_rating_delta: int = 0,
    include_ready_quarantine: bool = False,
) -> None:
    json_body, pgn_body = _source_bodies(
        second_rating_delta=second_rating_delta,
        include_ready_quarantine=include_ready_quarantine,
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
    second_rating_delta: int = 0,
    include_ready_quarantine: bool = False,
) -> Path:
    store_path = (root / "source.sqlite3").resolve()
    _create_store(
        store_path,
        second_rating_delta=second_rating_delta,
        include_ready_quarantine=include_ready_quarantine,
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
        cohort_key="descriptive-fixture",
        resolved_source_id="chess-cohort-resolved-sources-v1:" + "c" * 64,
        output_directory=root,
        engine=CohortEngine(contract=contract, timeout_seconds=30.0),
        analysis=CohortAnalysis(
            batch_games=2,
            max_total_games=10,
            max_total_positions=1_000,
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


def _unchecked_copy(value: object, **changes: object) -> object:
    output = object.__new__(type(value))
    for item in fields(type(value)):
        object.__setattr__(
            output,
            item.name,
            changes.get(item.name, getattr(value, item.name)),
        )
    return output


def _all_keys(value: object) -> set[str]:
    if type(value) is dict:
        return set(value) | {
            key for nested in value.values() for key in _all_keys(nested)
        }
    if type(value) is list:
        return {key for nested in value for key in _all_keys(nested)}
    return set()


def _identified_bytes(
    payload: dict[str, object],
    *,
    version: str,
    id_key: str,
) -> bytes:
    content = {key: value for key, value in payload.items() if key != id_key}
    payload[id_key] = semantic_id(version, content)
    return canonical_json(payload).encode("utf-8") + b"\n"


class _SpoofStr(str):
    pass


class _SpoofInt(int):
    pass


class _EvilBytes(bytes):
    pass


class BoardStructureDescriptiveChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        cls.manifest_path = _prepare_manifest(cls.root)
        cls.source_plan = build_cohort_source_chunk_plan_v2_from_file(
            cls.manifest_path
        )
        cls.chunk_receipt_v2_id = cls.source_plan.chunks[0]._chunk_receipt_id
        cls.upstream = build_board_structure_chunk_exposure_v2_from_file(
            cls.manifest_path,
            source_plan=cls.source_plan,
            chunk_receipt_v2_id=cls.chunk_receipt_v2_id,
        )
        cls.evidence = build_board_structure_descriptive_chunk_from_file(
            cls.manifest_path,
            source_plan=cls.source_plan,
            chunk_receipt_v2_id=cls.chunk_receipt_v2_id,
        )
        cls.raw = render_board_structure_descriptive_chunk_bytes(cls.evidence)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_public_surface_versions_policy_and_old_aliases_are_exact(self) -> None:
        self.assertEqual(
            {
                "BoardStructureDescriptiveChunkAuthorityV1",
                "BoardStructureDescriptiveChunkCoverageV1",
                "BoardStructureDescriptiveChunkError",
                "BoardStructureDescriptiveChunkEvidenceV1",
                "BoardStructureDescriptiveChunkPolicyV1",
                "build_board_structure_descriptive_chunk_from_file",
                "render_board_structure_descriptive_chunk_bytes",
                "validate_board_structure_descriptive_chunk_bytes",
            },
            set(chunk_module.__all__),
        )
        policy = self.evidence.policy
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-policy-v1",
            policy.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-authority-v1",
            self.evidence.authority.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-coverage-v1",
            self.evidence.coverage.contract_version,
        )
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-evidence-v1",
            self.evidence.contract_version,
        )
        self.assertEqual(
            (400, 800, 39, 31_200, 67_108_864),
            (
                policy.maximum_target_game_count,
                policy.maximum_player_game_count,
                policy.required_measurements_per_player_game,
                policy.maximum_measurement_count,
                policy.maximum_artifact_bytes,
            ),
        )
        self.assertFalse(hasattr(policy, "max_target_game_count"))
        self.assertFalse(hasattr(self.evidence, "vectors"))
        self.assertTrue(hasattr(self.evidence, "player_game_vectors"))

    def test_authority_registry_and_claim_boundary_are_exact(self) -> None:
        authority = self.evidence.authority
        self.assertEqual(
            self.upstream.chunk_authority,
            authority.upstream_board_chunk_authority,
        )
        self.assertEqual(
            semantic_id(
                board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                self.upstream._unchecked_content_mapping(),
            ),
            authority.upstream_board_chunk_evidence_v2_id,
        )
        self.assertEqual(
            self.upstream.policy.policy_id,
            authority.upstream_board_structure_policy_id,
        )
        self.assertEqual(
            self.upstream.metric_registry.registry_id,
            authority.upstream_board_structure_metric_registry_id,
        )
        self.assertEqual(
            DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id,
            authority.descriptive_metric_registry_id,
        )
        self.assertEqual(
            "after-complete-board-structure-v2-target-replay-v1",
            authority.projection_stage,
        )
        self.assertFalse(authority.chunk_membership_may_define_reference_history)
        self.assertFalse(
            authority.target_game_vectors_are_same_game_pregame_features
        )
        self.assertFalse(authority.quarantine_exclusions_are_descriptive_vectors)
        mapping = self.evidence.to_mapping()
        claim = mapping["claim_boundary"]
        self.assertFalse(claim["history_eligibility_evaluated"])
        self.assertFalse(
            claim["game_outcomes_openings_or_postgame_ratings_projected"]
        )
        self.assertFalse(claim["engine_evaluations_read"])
        self.assertFalse(claim["holdout_consumed"])
        self.assertFalse(
            claim["feature_eligibility_or_predictive_value_claimed"]
        )
        self.assertFalse(
            claim["style_quality_intent_psychology_or_causality_claimed"]
        )
        keys = _all_keys(mapping)
        self.assertFalse({"result", "rating", "opening_code", "engine_score"} & keys)
        self.assertNotIn(str(self.root), self.raw.decode("utf-8"))

    def test_vector_order_parity_reciprocity_and_exact_bindings(self) -> None:
        vectors = self.evidence.player_game_vectors
        self.assertEqual(len(self.upstream.player_games), len(vectors))
        self.assertEqual(
            tuple(
                project_board_structure_player_game_descriptive_v1(row).to_mapping()
                for row in self.upstream.player_games
            ),
            tuple(item.to_mapping() for item in vectors),
        )
        self.assertEqual(
            tuple(
                (row.source_game_id, row.player_color, row._structural_id)
                for row in self.upstream.player_games
            ),
            tuple(
                (
                    vector.source_game_id,
                    vector.player_color,
                    vector.structural_player_game_id,
                )
                for vector in vectors
            ),
        )
        by_game: dict[str, list[object]] = {}
        for vector in vectors:
            by_game.setdefault(vector.source_game_id, []).append(vector)
        self.assertEqual(
            self.upstream.chunk_authority.member_source_game_ids,
            tuple(by_game),
        )
        for rows in by_game.values():
            self.assertEqual(["black", "white"], [item.player_color for item in rows])
            black, white = rows
            self.assertEqual(black.player_id, white.opponent_id)
            self.assertEqual(white.player_id, black.opponent_id)
        for row, vector in zip(
            self.upstream.player_games,
            vectors,
            strict=True,
        ):
            self.assertEqual(row.player_id, vector.player_id)
            self.assertEqual(row.opponent_id, vector.opponent_id)
            self.assertEqual(row.unordered_pair_id, vector.unordered_pair_id)
            self.assertEqual(row.utc_day, vector.utc_day)
            self.assertEqual(row.event_start_utc, vector.event_start_utc)
            self.assertEqual(
                row.retrospective_available_after_utc,
                vector.retrospective_available_after_utc,
            )
            self.assertEqual(row.source_available_at_utc, vector.source_available_at_utc)
            expected_receipts = {
                item.receipt_id for item in row.binary_exposures
            } | {item.receipt_id for item in row.material_exposures} | {
                row.castling_event.receipt_id
            }
            self.assertEqual(
                expected_receipts,
                {item.upstream_receipt_id for item in vector.measurements},
            )

    def test_coverage_exactly_conserves_vectors_and_upstream_counts(self) -> None:
        coverage = self.evidence.coverage
        vectors = self.evidence.player_game_vectors
        self.assertEqual(2, coverage.target_game_count)
        self.assertEqual(4, coverage.player_game_count)
        self.assertEqual(156, coverage.measurement_count)
        self.assertEqual(
            coverage.measurement_count,
            coverage.observed_measurement_count
            + coverage.not_applicable_measurement_count,
        )
        self.assertEqual(2, coverage.manifest_tracked_player_game_count)
        self.assertEqual(2, coverage.opponent_only_player_game_count)
        self.assertEqual(0, coverage.dual_tracked_game_count)
        self.assertEqual(3, coverage.player_count)
        self.assertEqual(2, coverage.pair_count)
        self.assertEqual(2, coverage.utc_day_count)
        self.assertEqual(0, coverage.resolved_quarantine_group_count)
        self.assertEqual(0, coverage.quarantine_vector_count)
        self.assertEqual(
            coverage.measurement_count,
            sum(len(item.measurements) for item in vectors),
        )
        self.assertEqual(
            self.upstream.coverage.admitted_game_count,
            coverage.target_game_count,
        )
        self.assertEqual(
            self.upstream.coverage.player_game_count,
            coverage.player_game_count,
        )

    def test_coverage_allows_zero_opponent_only_rows_for_dual_tracked_games(self) -> None:
        dual_tracked = replace(
            self.evidence.coverage,
            manifest_tracked_player_game_count=4,
            opponent_only_player_game_count=0,
            dual_tracked_game_count=2,
        )
        self.assertEqual(0, dual_tracked.opponent_only_player_game_count)
        self.assertEqual(2, dual_tracked.dual_tracked_game_count)
        self.assertTrue(dual_tracked.coverage_id.startswith(
            "chess-board-structure-descriptive-chunk-coverage-v1:"
        ))

    def test_ready_quarantine_is_bound_and_cannot_enter_descriptive_vectors(self) -> None:
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            quarantine_root = Path(temporary).resolve()
            manifest_path = _prepare_manifest(
                quarantine_root,
                include_ready_quarantine=True,
            )
            source_plan = build_cohort_source_chunk_plan_v2_from_file(
                manifest_path
            )
            chunk_receipt_v2_id = source_plan.chunks[0]._chunk_receipt_id
            evidence = build_board_structure_descriptive_chunk_from_file(
                manifest_path,
                source_plan=source_plan,
                chunk_receipt_v2_id=chunk_receipt_v2_id,
            )
            raw = render_board_structure_descriptive_chunk_bytes(evidence)
            validated = validate_board_structure_descriptive_chunk_bytes(
                raw,
                manifest_path=manifest_path,
                source_plan=source_plan,
            )

            universe = source_plan.source_universe
            source_coverage = universe.coverage
            quarantine_ids = {
                item.portable_exclusion.source_game_id
                for item in universe.quarantine_exclusion_bindings
            }
            self.assertEqual(1, len(quarantine_ids))
            self.assertEqual(1, source_coverage.resolved_quarantine_group_count)
            self.assertEqual(
                1,
                source_coverage.resolved_quarantine_lineage_occurrence_count,
            )
            self.assertEqual(0, source_coverage.fatal_unresolved_record_count)
            self.assertEqual(
                1,
                len(
                    universe.quarantine_exclusion_bindings[
                        0
                    ].portable_exclusion.supporting_bundle_lineage_ids
                ),
            )

            authority = evidence.authority.upstream_board_chunk_authority
            self.assertEqual(1, authority.resolved_quarantine_group_count)
            self.assertEqual(
                1,
                authority.resolved_quarantine_lineage_occurrence_count,
            )
            self.assertEqual(0, authority.fatal_unresolved_quarantine_record_count)
            self.assertEqual(
                universe._full_source_universe_id,
                authority.full_source_universe_id,
            )
            self.assertEqual(
                universe.quarantine_receipt.policy.policy_id,
                authority.source_quarantine_policy_id,
            )
            self.assertEqual(
                universe._content_mapping()["quarantine_receipt_id"],
                authority.source_quarantine_receipt_id,
            )
            self.assertEqual(1, evidence.coverage.resolved_quarantine_group_count)
            self.assertEqual(0, evidence.coverage.quarantine_vector_count)
            self.assertEqual(
                evidence._unchecked_content_mapping(),
                validated._unchecked_content_mapping(),
            )
            self.assertTrue(
                quarantine_ids.isdisjoint(authority.member_source_game_ids)
            )
            self.assertTrue(
                quarantine_ids.isdisjoint(
                    {item.source_game_id for item in evidence.player_game_vectors}
                )
            )
            for source_game_id in quarantine_ids:
                self.assertTrue(
                    all(
                        source_game_id not in canonical_json(item.to_mapping())
                        for item in evidence.player_game_vectors
                    )
                )

            injected = json.loads(raw)
            vector = injected["player_game_vectors"][0]
            vector["source_game_id"] = next(iter(quarantine_ids))
            vector["vector_id"] = semantic_id(
                observations.PLAYER_GAME_VECTOR_VERSION,
                {
                    key: value
                    for key, value in vector.items()
                    if key != "vector_id"
                },
            )
            injected_raw = _identified_bytes(
                injected,
                version=(
                    chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION
                ),
                id_key="evidence_id",
            )
            with mock.patch.object(
                chunk_module,
                "build_board_structure_chunk_exposure_v2_from_file",
                side_effect=AssertionError(
                    "quarantine vector injection reached parent replay"
                ),
            ) as parent_builder:
                with self.assertRaises(BoardStructureDescriptiveChunkError):
                    validate_board_structure_descriptive_chunk_bytes(
                        injected_raw,
                        manifest_path=manifest_path,
                        source_plan=source_plan,
                    )
            parent_builder.assert_not_called()

    def test_each_public_operation_builds_parent_once_without_parent_public_replay(self) -> None:
        original = chunk_module.build_board_structure_chunk_exposure_v2_from_file
        original_post_init = BoardStructureChunkExposureEvidenceV2.__post_init__
        operations = (
            (
                lambda: build_board_structure_descriptive_chunk_from_file(
                    self.manifest_path,
                    source_plan=self.source_plan,
                    chunk_receipt_v2_id=self.chunk_receipt_v2_id,
                ),
                2,
            ),
            (lambda: self.evidence.evidence_id, 3),
            (self.evidence.to_mapping, 3),
            (
                lambda: render_board_structure_descriptive_chunk_bytes(
                    self.evidence
                ),
                3,
            ),
            (
                lambda: validate_board_structure_descriptive_chunk_bytes(
                    self.raw,
                    manifest_path=self.manifest_path,
                    source_plan=self.source_plan,
                ),
                2,
            ),
        )
        for operation, expected_post_init_count in operations:
            post_init_count = 0

            def counted_post_init(
                value: BoardStructureChunkExposureEvidenceV2,
            ) -> None:
                nonlocal post_init_count
                post_init_count += 1
                original_post_init(value)

            with (
                self.subTest(operation=operation),
                mock.patch.object(
                    chunk_module,
                    "build_board_structure_chunk_exposure_v2_from_file",
                    wraps=original,
                ) as parent_builder,
                mock.patch.object(
                    BoardStructureChunkExposureEvidenceV2,
                    "__post_init__",
                    new=counted_post_init,
                ),
                mock.patch.object(
                    BoardStructureChunkExposureEvidenceV2,
                    "evidence_id",
                    new_callable=mock.PropertyMock,
                    side_effect=AssertionError("parent evidence_id replayed"),
                ),
                mock.patch.object(
                    BoardStructureChunkExposureEvidenceV2,
                    "to_mapping",
                    side_effect=AssertionError("parent to_mapping replayed"),
                ),
                mock.patch.object(
                    board_chunk_module,
                    "render_board_structure_chunk_exposure_v2_bytes",
                    side_effect=AssertionError("parent renderer replayed"),
                ),
            ):
                operation()
            self.assertEqual(1, parent_builder.call_count)
            self.assertEqual(expected_post_init_count, post_init_count)

    def test_private_exact_upstream_seam_preserves_single_chunk_goldens(self) -> None:
        original_parent = (
            chunk_module.build_board_structure_chunk_exposure_v2_from_file
        )
        original_projection = (
            chunk_module._derive_board_structure_descriptive_chunk_from_exact_upstream
        )
        with (
            mock.patch.object(
                chunk_module,
                "build_board_structure_chunk_exposure_v2_from_file",
                wraps=original_parent,
            ) as parent_builder,
            mock.patch.object(
                chunk_module,
                "_derive_board_structure_descriptive_chunk_from_exact_upstream",
                wraps=original_projection,
            ) as projection,
        ):
            rebuilt = build_board_structure_descriptive_chunk_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_v2_id=self.chunk_receipt_v2_id,
            )
        self.assertEqual(1, parent_builder.call_count)
        self.assertEqual(1, projection.call_count)
        self.assertEqual(
            self.evidence._unchecked_content_mapping(),
            rebuilt._unchecked_content_mapping(),
        )
        raw = render_board_structure_descriptive_chunk_bytes(rebuilt)
        self.assertEqual(
            "chess-board-structure-descriptive-chunk-evidence-v1:"
            "94a1a622809bbe8ea2de0af58579405c5c9a77e470a5f4d7854331beeb6ebaa3",
            rebuilt.evidence_id,
        )
        self.assertEqual(
            "95bc8f64286755bc27c83ca334324282ea3d0d563665b99331ba26331f9d1635",
            hashlib.sha256(raw).hexdigest(),
        )
        self.assertEqual(137_523, len(raw))

    def test_structural_construction_does_not_replay_parent(self) -> None:
        with mock.patch.object(
            chunk_module,
            "build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("structural construction replayed parent"),
        ) as parent_builder:
            rebuilt = replace(self.evidence)
        parent_builder.assert_not_called()
        self.assertEqual(
            self.evidence._unchecked_content_mapping(),
            rebuilt._unchecked_content_mapping(),
        )

    def test_request_preflight_refuses_before_parent_replay(self) -> None:
        valid_prefix = (
            self.source_plan.chunks[0].contract_version + ":" + "0" * 64
        )
        invalid_requests = (
            {
                "manifest_path": Path("relative.json"),
                "source_plan": self.source_plan,
                "chunk_receipt_v2_id": self.chunk_receipt_v2_id,
            },
            {
                "manifest_path": self.manifest_path,
                "source_plan": object(),
                "chunk_receipt_v2_id": self.chunk_receipt_v2_id,
            },
            {
                "manifest_path": self.manifest_path,
                "source_plan": self.source_plan,
                "chunk_receipt_v2_id": valid_prefix,
            },
            {
                "manifest_path": self.manifest_path,
                "source_plan": self.source_plan,
                "chunk_receipt_v2_id": _SpoofStr(
                    self.chunk_receipt_v2_id
                ),
            },
        )
        with mock.patch.object(
            chunk_module,
            "build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("invalid request reached parent replay"),
        ) as parent_builder:
            for request in invalid_requests:
                with self.subTest(request=request), self.assertRaises(
                    BoardStructureDescriptiveChunkError
                ):
                    build_board_structure_descriptive_chunk_from_file(**request)
        parent_builder.assert_not_called()

    def test_relocation_is_path_neutral_and_uses_one_parent_build(self) -> None:
        original_manifest = load_cohort_manifest(self.manifest_path)
        relocated_root = (self.root / "relocated").resolve()
        relocated_root.mkdir()
        original_store = original_manifest.players[0].store_path
        relocated_store = (relocated_root / original_store.name).resolve()
        shutil.copy2(original_store, relocated_store)
        shutil.copytree(
            original_store.parent / f"{original_store.name}.evidence",
            relocated_store.parent / f"{relocated_store.name}.evidence",
        )
        relocated_manifest = replace(
            original_manifest,
            resolved_source_id=(
                "chess-cohort-resolved-sources-v1:" + "f" * 64
            ),
            output_directory=relocated_root,
            players=(
                replace(
                    original_manifest.players[0],
                    store_path=relocated_store,
                ),
            ),
        )
        relocated_path = (relocated_root / "cohort.json").resolve()
        write_cohort_manifest(relocated_path, relocated_manifest)
        relocated_plan = build_cohort_source_chunk_plan_v2_from_file(
            relocated_path
        )
        relocated_chunk = relocated_plan.chunks[0]._chunk_receipt_id
        original_parent = (
            chunk_module.build_board_structure_chunk_exposure_v2_from_file
        )
        with mock.patch.object(
            chunk_module,
            "build_board_structure_chunk_exposure_v2_from_file",
            wraps=original_parent,
        ) as parent_builder:
            relocated = build_board_structure_descriptive_chunk_from_file(
                relocated_path,
                source_plan=relocated_plan,
                chunk_receipt_v2_id=relocated_chunk,
            )
        self.assertEqual(1, parent_builder.call_count)
        self.assertEqual(
            self.evidence._unchecked_content_mapping(),
            relocated._unchecked_content_mapping(),
        )
        with mock.patch.object(
            chunk_module,
            "build_board_structure_chunk_exposure_v2_from_file",
            wraps=original_parent,
        ) as parent_builder:
            relocated_raw = render_board_structure_descriptive_chunk_bytes(
                relocated
            )
        self.assertEqual(1, parent_builder.call_count)
        self.assertEqual(self.raw, relocated_raw)
        self.assertNotIn(str(self.root), relocated_raw.decode("utf-8"))

    def test_foreign_fresh_plan_or_manifest_path_refuses(self) -> None:
        foreign_root = (self.root / "foreign").resolve()
        foreign_root.mkdir()
        foreign_path = _prepare_manifest(
            foreign_root,
            second_rating_delta=17,
        )
        foreign_plan = build_cohort_source_chunk_plan_v2_from_file(foreign_path)
        foreign_chunk = foreign_plan.chunks[0]._chunk_receipt_id
        requests = (
            {
                "manifest_path": self.manifest_path,
                "source_plan": foreign_plan,
                "chunk_receipt_v2_id": foreign_chunk,
            },
            {
                "manifest_path": foreign_path,
                "source_plan": self.source_plan,
                "chunk_receipt_v2_id": self.chunk_receipt_v2_id,
            },
        )
        original_parent = (
            chunk_module.build_board_structure_chunk_exposure_v2_from_file
        )
        for request in requests:
            with (
                self.subTest(request=request),
                mock.patch.object(
                    chunk_module,
                    "build_board_structure_chunk_exposure_v2_from_file",
                    wraps=original_parent,
                ) as parent_builder,
                self.assertRaises(BoardStructureDescriptiveChunkError),
            ):
                build_board_structure_descriptive_chunk_from_file(**request)
            self.assertEqual(1, parent_builder.call_count)

    def test_upstream_or_projection_failure_and_cross_row_substitution_refuse(self) -> None:
        with (
            mock.patch.object(
                chunk_module,
                "build_board_structure_chunk_exposure_v2_from_file",
                side_effect=BoardStructureChunkExposureV2Error("injected"),
            ) as parent_builder,
            mock.patch.object(
                chunk_module,
                "project_board_structure_player_game_descriptive_v1",
                side_effect=AssertionError("projection ran after parent failure"),
            ) as projector,
            self.assertRaises(BoardStructureDescriptiveChunkError),
        ):
            build_board_structure_descriptive_chunk_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_v2_id=self.chunk_receipt_v2_id,
            )
        parent_builder.assert_called_once()
        projector.assert_not_called()

        with (
            mock.patch.object(
                chunk_module,
                "project_board_structure_player_game_descriptive_v1",
                side_effect=observations.BoardStructureDescriptiveObservationsError(
                    "injected"
                ),
            ),
            self.assertRaises(BoardStructureDescriptiveChunkError),
        ):
            build_board_structure_descriptive_chunk_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_v2_id=self.chunk_receipt_v2_id,
            )

        first, second, *rest = self.evidence.player_game_vectors
        mixed = replace(
            first,
            structural_player_game_id=second.structural_player_game_id,
        )
        forged = _unchecked_copy(
            self.evidence,
            player_game_vectors=(mixed, second, *rest),
        )
        with self.assertRaises(BoardStructureDescriptiveChunkError):
            forged.to_mapping()

    def test_policy_caps_and_exact_input_types_refuse_without_truncation(self) -> None:
        default = self.evidence.policy
        reductions = (
            {"maximum_target_game_count": 1},
            {"maximum_player_game_count": 3},
            {"maximum_measurement_count": 155},
            {"maximum_artifact_bytes": 1},
        )
        for change in reductions:
            with self.subTest(change=change), self.assertRaises(
                BoardStructureDescriptiveChunkError
            ):
                build_board_structure_descriptive_chunk_from_file(
                    self.manifest_path,
                    source_plan=self.source_plan,
                    chunk_receipt_v2_id=self.chunk_receipt_v2_id,
                    policy=replace(default, **change),
                )
        for value in (
            _unchecked_copy(
                default,
                maximum_target_game_count=_SpoofInt(400),
            ),
            _unchecked_copy(
                default,
                contract_version=_SpoofStr(default.contract_version),
            ),
        ):
            with self.assertRaises(BoardStructureDescriptiveChunkError):
                build_board_structure_descriptive_chunk_from_file(
                    self.manifest_path,
                    source_plan=self.source_plan,
                    chunk_receipt_v2_id=self.chunk_receipt_v2_id,
                    policy=value,
                )

    def test_forged_authority_coverage_vector_private_child_and_object_new_refuse(self) -> None:
        forged_authority = _unchecked_copy(
            self.evidence.authority,
            target_game_vectors_are_same_game_pregame_features=True,
        )
        forged_coverage = _unchecked_copy(
            self.evidence.coverage,
            observed_measurement_count=(
                self.evidence.coverage.observed_measurement_count - 1
            ),
            not_applicable_measurement_count=(
                self.evidence.coverage.not_applicable_measurement_count + 1
            ),
        )
        wrong_child = _unchecked_copy(
            self.evidence.upstream_board_chunk,
            player_games=tuple(reversed(self.evidence.upstream_board_chunk.player_games)),
        )
        missing_path = (self.root / "missing.json").resolve()
        forged_roots = (
            _unchecked_copy(self.evidence, authority=forged_authority),
            _unchecked_copy(self.evidence, coverage=forged_coverage),
            _unchecked_copy(self.evidence, upstream_board_chunk=wrong_child),
            _unchecked_copy(self.evidence, manifest_path=missing_path),
        )
        bypass = object.__new__(BoardStructureDescriptiveChunkEvidenceV1)
        for item in fields(BoardStructureDescriptiveChunkEvidenceV1):
            object.__setattr__(
                bypass,
                item.name,
                getattr(self.evidence, item.name),
            )
        object.__setattr__(bypass, "manifest_path", missing_path)
        for value in (*forged_roots, bypass):
            for operation in (
                lambda item=value: item.evidence_id,
                value.to_mapping,
                lambda item=value: render_board_structure_descriptive_chunk_bytes(
                    item
                ),
            ):
                with self.assertRaises(BoardStructureDescriptiveChunkError):
                    operation()

    def test_hostile_noncanonical_nested_and_low_cap_bytes_refuse_before_parent(self) -> None:
        extra = json.loads(self.raw)
        extra["player_game_vectors"][0]["extra"] = True
        extra_raw = _identified_bytes(
            extra,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )
        old_alias = json.loads(self.raw)
        old_alias["vectors"] = old_alias.pop("player_game_vectors")
        old_alias_raw = _identified_bytes(
            old_alias,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )
        low_cap = json.loads(self.raw)
        low_cap["policy"]["maximum_artifact_bytes"] = 1
        low_cap["policy"]["policy_id"] = semantic_id(
            chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_VERSION,
            {
                key: value
                for key, value in low_cap["policy"].items()
                if key != "policy_id"
            },
        )
        low_cap_raw = _identified_bytes(
            low_cap,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )
        bool_count = json.loads(self.raw)
        bool_count["coverage"]["measurement_count"] = True
        bool_count["coverage"]["coverage_id"] = semantic_id(
            chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION,
            {
                key: value
                for key, value in bool_count["coverage"].items()
                if key != "coverage_id"
            },
        )
        bool_count_raw = _identified_bytes(
            bool_count,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )
        reverse_keys = dict(reversed(tuple(json.loads(self.raw).items())))
        invalid = (
            _EvilBytes(self.raw),
            self.raw[:-1],
            b" " + self.raw,
            self.raw + b"\n",
            json.dumps(json.loads(self.raw), indent=2).encode("utf-8") + b"\n",
            json.dumps(reverse_keys, separators=(",", ":")).encode("utf-8")
            + b"\n",
            extra_raw,
            old_alias_raw,
            low_cap_raw,
            bool_count_raw,
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode("utf-8"),
            ("[" * 40 + "0" + "]" * 40).encode("utf-8"),
            b'"\\ud800"\n',
            b"\xff",
            b"x" * (chunk_module.MAX_ARTIFACT_BYTES + 1),
        )
        with mock.patch.object(
            chunk_module,
            "build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("hostile bytes reached parent replay"),
        ) as parent_builder:
            for raw in invalid:
                with self.subTest(raw=bytes(raw)[:40]), self.assertRaises(
                    BoardStructureDescriptiveChunkError
                ):
                    validate_board_structure_descriptive_chunk_bytes(
                        raw,
                        manifest_path=self.manifest_path,
                        source_plan=self.source_plan,
                    )
        parent_builder.assert_not_called()

    def test_serialized_order_reciprocity_and_duplicate_ids_refuse_before_parent(self) -> None:
        reordered = json.loads(self.raw)
        reordered["player_game_vectors"][0], reordered["player_game_vectors"][1] = (
            reordered["player_game_vectors"][1],
            reordered["player_game_vectors"][0],
        )
        reordered_raw = _identified_bytes(
            reordered,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )

        duplicate = json.loads(self.raw)
        duplicate["player_game_vectors"][1] = duplicate[
            "player_game_vectors"
        ][0]
        duplicate_raw = _identified_bytes(
            duplicate,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )

        nonreciprocal = json.loads(self.raw)
        vector = nonreciprocal["player_game_vectors"][0]
        vector["player_color"] = "white"
        vector["vector_id"] = semantic_id(
            observations.PLAYER_GAME_VECTOR_VERSION,
            {key: value for key, value in vector.items() if key != "vector_id"},
        )
        nonreciprocal_raw = _identified_bytes(
            nonreciprocal,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )

        structural_duplicate = json.loads(self.raw)
        first, second = structural_duplicate["player_game_vectors"][:2]
        second["structural_player_game_id"] = first[
            "structural_player_game_id"
        ]
        second["vector_id"] = semantic_id(
            observations.PLAYER_GAME_VECTOR_VERSION,
            {key: value for key, value in second.items() if key != "vector_id"},
        )
        structural_duplicate_raw = _identified_bytes(
            structural_duplicate,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )

        with mock.patch.object(
            chunk_module,
            "build_board_structure_chunk_exposure_v2_from_file",
            side_effect=AssertionError("invalid vector layout reached parent replay"),
        ) as parent_builder:
            for raw in (
                reordered_raw,
                duplicate_raw,
                nonreciprocal_raw,
                structural_duplicate_raw,
            ):
                with self.subTest(raw=raw[:40]), self.assertRaises(
                    BoardStructureDescriptiveChunkError
                ):
                    validate_board_structure_descriptive_chunk_bytes(
                        raw,
                        manifest_path=self.manifest_path,
                        source_plan=self.source_plan,
                    )
        parent_builder.assert_not_called()

    def test_canonical_vector_and_coverage_forgery_replays_once_then_refuses(self) -> None:
        vector_forgery = json.loads(self.raw)
        first = vector_forgery["player_game_vectors"][0]
        first["structural_player_game_id"] = (
            "chess-player-game-board-structure-v1:" + "0" * 64
        )
        first["vector_id"] = semantic_id(
            observations.PLAYER_GAME_VECTOR_VERSION,
            {key: value for key, value in first.items() if key != "vector_id"},
        )
        vector_raw = _identified_bytes(
            vector_forgery,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )

        coverage_forgery = json.loads(self.raw)
        coverage = coverage_forgery["coverage"]
        coverage["observed_measurement_count"] -= 1
        coverage["not_applicable_measurement_count"] += 1
        coverage["coverage_id"] = semantic_id(
            chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION,
            {key: value for key, value in coverage.items() if key != "coverage_id"},
        )
        coverage_raw = _identified_bytes(
            coverage_forgery,
            version=chunk_module.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            id_key="evidence_id",
        )

        original = chunk_module.build_board_structure_chunk_exposure_v2_from_file
        for raw, expected_parent_calls in (
            (vector_raw, 1),
            (coverage_raw, 0),
        ):
            with (
                self.subTest(raw=raw[:40]),
                mock.patch.object(
                    chunk_module,
                    "build_board_structure_chunk_exposure_v2_from_file",
                    wraps=original,
                ) as parent_builder,
                self.assertRaises(BoardStructureDescriptiveChunkError),
            ):
                validate_board_structure_descriptive_chunk_bytes(
                    raw,
                    manifest_path=self.manifest_path,
                    source_plan=self.source_plan,
                )
            self.assertEqual(expected_parent_calls, parent_builder.call_count)

    def test_cross_version_roots_are_rejected(self) -> None:
        parent_raw = render_board_structure_chunk_exposure_v2_bytes(self.upstream)
        with self.assertRaises(BoardStructureDescriptiveChunkError):
            validate_board_structure_descriptive_chunk_bytes(
                parent_raw,
                manifest_path=self.manifest_path,
                source_plan=self.source_plan,
            )
        with self.assertRaises(BoardStructureChunkExposureV2Error):
            validate_board_structure_chunk_exposure_v2_bytes(
                self.raw,
                manifest_path=self.manifest_path,
                source_plan=self.source_plan,
            )

    def test_build_map_render_validate_are_read_only_and_start_no_external_work(self) -> None:
        before = _tree_snapshot(self.root)
        with (
            mock.patch.object(
                ChessComCollector,
                "collect",
                side_effect=AssertionError("descriptive chunk attempted acquisition"),
            ) as acquisition,
            mock.patch(
                "probability_lab.performance_evidence.run_performance_batch",
                side_effect=AssertionError("descriptive chunk started engine evidence"),
            ) as engine,
            mock.patch(
                "probability_lab.performance_replay.read_persisted_performance_runs",
                side_effect=AssertionError("descriptive chunk read persisted engine evidence"),
            ) as persisted_engine,
            mock.patch.object(
                ChessComEvidenceStore,
                "__init__",
                side_effect=AssertionError("descriptive chunk constructed source store"),
            ) as source_store,
            mock.patch.object(
                ChessComStandardSubsetEvidenceStore,
                "__init__",
                side_effect=AssertionError("descriptive chunk constructed subset store"),
            ) as subset_store,
            mock.patch.object(
                urllib.request,
                "urlopen",
                side_effect=AssertionError("descriptive chunk used network"),
            ) as network,
            mock.patch.object(
                subprocess,
                "Popen",
                side_effect=AssertionError("descriptive chunk started process"),
            ) as process,
            mock.patch(
                "probability_lab.cohort.execute_cohort",
                side_effect=AssertionError("descriptive chunk attempted writer"),
            ) as writer,
        ):
            value = build_board_structure_descriptive_chunk_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_v2_id=self.chunk_receipt_v2_id,
            )
            value.to_mapping()
            raw = render_board_structure_descriptive_chunk_bytes(value)
            replayed = validate_board_structure_descriptive_chunk_bytes(
                raw,
                manifest_path=self.manifest_path,
                source_plan=self.source_plan,
            )
        self.assertEqual(
            value._unchecked_content_mapping(),
            replayed._unchecked_content_mapping(),
        )
        for operation in (
            acquisition,
            engine,
            persisted_engine,
            source_store,
            subset_store,
            network,
            process,
            writer,
        ):
            operation.assert_not_called()
        self.assertEqual(before, _tree_snapshot(self.root))
        self.assertFalse(tuple(self.root.rglob("*-wal")))
        self.assertFalse(tuple(self.root.rglob("*-shm")))
        self.assertFalse(tuple(self.root.rglob("*-journal")))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
