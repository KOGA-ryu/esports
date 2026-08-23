from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import replace
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.cohort as cohort_module
import probability_lab.cohort_performance_routing as routing_module
from probability_lab.cohort import (
    CohortAnalysis,
    CohortEngine,
    CohortError,
    CohortExecutionPermissions,
    CohortManifest,
    CohortPlayer,
    CohortSource,
    build_cohort_player_profile_evidence,
    build_cohort_plan,
    execute_cohort,
    inspect_cohort_status,
    load_cohort_manifest,
    parse_cohort_manifest,
    write_cohort_manifest,
)
from probability_lab.chesscom_inventory import (
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.opening_classification import load_bundled_lichess_openings
from probability_lab.performance import PerformanceEngineContract
from probability_lab.stockfish import StockfishConfig
from analysis_integration_support import create_legal_performance_run
from test_performance_evidence import MONTH_JSON, USERNAME, _create_source_store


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


def _source(store: Path) -> CohortSource:
    inventory = read_trusted_chesscom_bundle_inventory(
        store, username=USERNAME, year=2025, month=1
    )
    row = inventory.bundles[0]
    return CohortSource(
        year=row.year,
        month=row.month,
        bundle_id=row.bundle_id,
        json_acquisition_id=row.json_acquisition_id,
        pgn_acquisition_id=row.pgn_acquisition_id,
        json_content_hash=row.json_content_hash,
        pgn_content_hash=row.pgn_content_hash,
        json_retrieved_at_utc="2025-02-01T00:00:00Z",
        pgn_retrieved_at_utc="2025-02-01T00:00:00Z",
        game_count=row.game_count,
    )


@lru_cache(maxsize=1)
def _opening_book():
    return load_bundled_lichess_openings()


def _opening_corpus_id() -> str:
    return _opening_book().corpus_id


def _manifest(root: Path, store: Path, *, batch_games: int = 50) -> CohortManifest:
    contract = PerformanceEngineContract(
        engine_name="Stockfish 18",
        engine_author="the Stockfish developers",
        engine_binary_sha256="a" * 64,
        engine_resolved_path=str((root / "stockfish").resolve()),
        node_limit=1_000,
        hash_mebibytes=16,
    )
    return CohortManifest(
        cohort_key="fixture-cohort",
        resolved_source_id="chess-cohort-resolved-sources-v1:" + "c" * 64,
        output_directory=root.resolve(),
        engine=CohortEngine(contract=contract, timeout_seconds=30.0),
        analysis=CohortAnalysis(
            batch_games=batch_games,
            max_total_games=500,
            max_total_positions=50_000,
            max_runs_per_player=64,
            move_vocabulary_id=DEFAULT_MOVE_VOCABULARY.vocabulary_id,
            opening_corpus_id=_opening_corpus_id(),
            minimum_group_games=1,
            minimum_group_moves=1,
        ),
        players=(
            CohortPlayer(
                username=USERNAME,
                store_path=store.resolve(),
                sources=(_source(store),),
            ),
        ),
    )


def _prepare_derived_cohort(root: Path) -> tuple[CohortManifest, Path]:
    store = root / "source.sqlite3"
    _, engine = create_legal_performance_run(store, max_games=2)
    manifest = replace(
        _manifest(root, store),
        engine=CohortEngine(contract=engine.contract, timeout_seconds=30.0),
    )
    frozen = (root / "cohort.json").resolve()
    write_cohort_manifest(frozen, manifest)
    result = execute_cohort(
        manifest,
        frozen_manifest_path=frozen,
        permissions=CohortExecutionPermissions(allow_derived_writes=True),
        engine_factory=lambda config: (_ for _ in ()).throw(
            AssertionError("derived fixture restarted its complete engine")
        ),
        opening_book=_opening_book(),
    )
    if result.status.players[0].derived_state != "complete":
        raise AssertionError("derived fixture did not reach complete evidence")
    return manifest, frozen


class CohortTests(unittest.TestCase):
    def test_public_profile_bridge_rebuilds_only_a_fully_derived_player(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest, _ = _prepare_derived_cohort(root)
            before = _tree_snapshot(root)

            artifact = build_cohort_player_profile_evidence(
                manifest,
                USERNAME,
                opening_book=_opening_book(),
            )

            self.assertEqual(
                USERNAME, artifact.profile_batch.selection.tracked_username
            )
            self.assertEqual(2, artifact.verified_game_count)
            self.assertEqual(before, _tree_snapshot(root))
            with self.assertRaisesRegex(CohortError, "not present"):
                build_cohort_player_profile_evidence(
                    manifest,
                    "not-in-this-cohort",
                    opening_book=_opening_book(),
                )

    def test_manifest_round_trip_is_canonical_and_tamper_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            engine_path = root / "stockfish"
            engine_path.write_text("fixture", encoding="utf-8")
            engine_path.chmod(0o700)
            manifest = _manifest(root, store)
            path = (root / "cohort.json").resolve()

            interrupted = (root / "interrupted.json").resolve()
            with patch(
                "probability_lab.cohort.os.write",
                side_effect=OSError("injected interrupted write"),
            ):
                with self.assertRaisesRegex(CohortError, "cannot create output"):
                    write_cohort_manifest(interrupted, manifest)
            self.assertFalse(interrupted.exists())
            self.assertFalse(tuple(root.glob(".interrupted.json.*.tmp")))

            count = write_cohort_manifest(path, manifest)

            self.assertEqual(count, path.stat().st_size)
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
            self.assertEqual(manifest, load_cohort_manifest(path))
            alternate_parent = root / "alternate"
            alternate_parent.mkdir()
            alternate_path = alternate_parent / path.name
            alternate_path.write_bytes(path.read_bytes())
            alternate_path.chmod(0o600)
            symlink_parent = root / "symlink-parent"
            os.symlink(alternate_parent, symlink_parent)
            with self.assertRaisesRegex(CohortError, "canonical and direct"):
                load_cohort_manifest(symlink_parent / path.name)
            mapping = json.loads(path.read_text())
            mapping["engine"]["node_limit"] = 2_000
            with self.assertRaisesRegex(CohortError, "config_id"):
                parse_cohort_manifest(mapping)
            with self.assertRaisesRegex(CohortError, "already exists"):
                write_cohort_manifest(path, manifest)
            with self.assertRaisesRegex(CohortError, "minimum_group_games"):
                replace(manifest.analysis, minimum_group_games=6_401)
            CohortEngine(contract=manifest.engine.contract, timeout_seconds=2.0)
            CohortEngine(contract=manifest.engine.contract, timeout_seconds=120.0)
            for timeout in (1.999, 120.001):
                with self.assertRaisesRegex(CohortError, "engine.timeout_seconds"):
                    CohortEngine(
                        contract=manifest.engine.contract,
                        timeout_seconds=timeout,
                    )

    def test_exact_reuse_rebinds_report_and_profile_final_pathnames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report_mapping = {"artifact": "report-rebind-fixture"}
            report_raw = cohort_module._artifact_bytes(report_mapping)
            profile_raw = b'{"artifact":"profile-rebind-fixture"}\n'
            cases = (
                (
                    "report",
                    root / "report.json",
                    report_raw,
                    lambda path: cohort_module._existing_artifact_is_exact(
                        path, report_mapping
                    ),
                ),
                (
                    "profile",
                    root / "profile.json",
                    profile_raw,
                    lambda path: cohort_module._existing_artifact_bytes_are_exact(
                        path,
                        profile_raw,
                        maximum=cohort_module.MAX_COHORT_PROFILE_OUTPUT_BYTES,
                    ),
                ),
            )
            real_read = cohort_module.os.read
            for label, path, expected, verify in cases:
                with self.subTest(label=label):
                    path.write_bytes(expected)
                    path.chmod(0o600)
                    replacement = root / f"{label}-replacement.json"
                    replacement.write_bytes(expected)
                    replacement.chmod(0o600)
                    displaced = root / f"{label}-displaced.json"
                    swapped = False

                    def swap_after_read(descriptor: int, size: int) -> bytes:
                        nonlocal swapped
                        body = real_read(descriptor, size)
                        if not swapped:
                            cohort_module.os.replace(path, displaced)
                            cohort_module.os.replace(replacement, path)
                            swapped = True
                        return body

                    with patch.object(
                        cohort_module.os, "read", side_effect=swap_after_read
                    ):
                        with self.assertRaisesRegex(
                            CohortError,
                            "pathname changed while being verified",
                        ):
                            verify(path)
                    self.assertTrue(swapped)

    def test_plan_verifies_exact_source_and_respects_position_cap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            manifest = _manifest(root, store)

            plan = build_cohort_plan(manifest)

            self.assertEqual(2, plan.total_games)
            self.assertGreaterEqual(plan.total_positions, 4)
            self.assertEqual(1, len(plan.players))
            self.assertEqual(1, len(plan.players[0].windows))
            self.assertLessEqual(
                plan.players[0].windows[0].requested_positions, 5_000
            )

    def test_legacy_cohort_replay_is_bounded_by_sources_not_windows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            manifest = _manifest(root, store, batch_games=1)
            original = (
                routing_module._read_validated_performance_source_bundle_with_inventory_receipt
            )
            with patch.object(
                routing_module,
                "_read_validated_performance_source_bundle_with_inventory_receipt",
                wraps=original,
            ) as reader:
                plan = build_cohort_plan(manifest)

        self.assertEqual(2, len(plan.players[0].windows))
        # One routed replay both selects the persistence contract and
        # materializes the source. Window packing never reparses the month.
        self.assertEqual(1, reader.call_count)

    def test_greedy_window_packing_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            manifest = _manifest(root, store, batch_games=100)
            games = tuple(
                SimpleNamespace(
                    source_game_id=f"game-{index:03d}",
                    uci_game=SimpleNamespace(moves=tuple("x" for _ in range(50))),
                )
                for index in range(101)
            )
            player = manifest.players[0]
            source = player.sources[0]
            first = cohort_module._pack_source_windows(
                player,
                source,
                games,
                batch_games=manifest.analysis.batch_games,
            )
            second = cohort_module._pack_source_windows(
                player,
                source,
                games,
                batch_games=manifest.analysis.batch_games,
            )

            self.assertEqual(first, second)
            windows = first
            self.assertEqual((98, 3), tuple(item.max_games for item in windows))
            self.assertEqual((4_998, 153), tuple(item.requested_positions for item in windows))

    def test_dry_execution_is_read_only_and_never_constructs_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            manifest = _manifest(root, store)
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)

            result = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("engine")
                ),
            )

            self.assertEqual("dry-run-read-only", result.mode)
            self.assertEqual(before, _tree_snapshot(root))
            self.assertEqual("blocked", result.status.profile_state)
            self.assertEqual("unsupported", result.status.comparison_state)
            self.assertEqual(
                "target_event_identity_and_fitted_calibration_required_v1",
                result.status.comparison_reason,
            )
            self.assertEqual("performance_ready", result.status.players[0].state)
            self.assertNotIn("performance_routing", result.to_mapping())

    def test_runtime_engine_mismatch_fails_before_store_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            engine_path = root / "stockfish"
            engine_path.write_text("fixture", encoding="utf-8")
            engine_path.chmod(0o700)
            manifest = _manifest(root, store)
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)
            wrong_contract = replace(
                manifest.engine.contract,
                engine_binary_sha256="b" * 64,
            )

            class FakeContext(AbstractContextManager[object]):
                def __enter__(self) -> object:
                    return SimpleNamespace(contract=wrong_contract)

                def __exit__(self, *args: object) -> None:
                    return None

            with self.assertRaisesRegex(CohortError, "runtime engine contract"):
                execute_cohort(
                    manifest,
                    frozen_manifest_path=frozen,
                    permissions=CohortExecutionPermissions(
                        allow_engine_writes=True
                    ),
                    engine_factory=lambda config: FakeContext(),
                )

            self.assertEqual(before, _tree_snapshot(root))

    def test_existing_runs_plus_pending_windows_are_bounded_before_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, engine = create_legal_performance_run(store, max_games=1)
            baseline = _manifest(root, store)
            manifest = replace(
                baseline,
                engine=CohortEngine(contract=engine.contract, timeout_seconds=30.0),
                analysis=replace(baseline.analysis, max_runs_per_player=1),
            )
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)

            with self.assertRaisesRegex(
                CohortError, "projected authoritative run count.*max_runs_per_player"
            ):
                execute_cohort(
                    manifest,
                    frozen_manifest_path=frozen,
                    permissions=CohortExecutionPermissions(
                        allow_engine_writes=True
                    ),
                    engine_factory=lambda config: (_ for _ in ()).throw(
                        AssertionError("run-capacity failure started the engine")
                    ),
                )

            self.assertEqual(before, _tree_snapshot(root))

    def test_engine_thresholds_are_bounded_and_forwarded_to_default_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            contract = _manifest(root, store).engine.contract

            custom = replace(
                contract,
                wdl_loss_thresholds=(20_000, 50_000, 100_000),
                winning_expectation_millionths=800_000,
            )
            CohortEngine(contract=custom, timeout_seconds=30.0)

            oversized = tuple(range(1, 14_000))
            with self.assertRaisesRegex(CohortError, "64 KiB storage-cell"):
                CohortEngine(
                    contract=replace(contract, wdl_loss_thresholds=oversized),
                    timeout_seconds=30.0,
                )

            engine_path = root / "stockfish-adapter"
            engine_path.write_text("fixture", encoding="utf-8")
            engine_path.chmod(0o700)
            config = StockfishConfig(
                engine_path=engine_path.resolve(),
                node_limit=custom.node_limit,
                hash_mebibytes=custom.hash_mebibytes,
                timeout_seconds=30.0,
            )
            sentinel = object()
            with patch.object(
                cohort_module,
                "CompleteStockfishPerformanceEngine",
                return_value=sentinel,
            ) as constructor:
                result = cohort_module._default_engine_factory(
                    config,
                    wdl_loss_thresholds=custom.wdl_loss_thresholds,
                    winning_expectation_millionths=(
                        custom.winning_expectation_millionths
                    ),
                )
            self.assertIs(sentinel, result)
            constructor.assert_called_once_with(
                config,
                wdl_loss_thresholds=custom.wdl_loss_thresholds,
                winning_expectation_millionths=(
                    custom.winning_expectation_millionths
                ),
            )

    def test_analysis_inputs_and_output_parent_fail_before_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _create_source_store(store)
            baseline = _manifest(root, store)

            cases = (
                (
                    "opening corpus",
                    replace(
                        baseline,
                        analysis=replace(
                            baseline.analysis,
                            opening_corpus_id="opening-corpus-v1:" + "f" * 64,
                        ),
                    ),
                    CohortExecutionPermissions(allow_engine_writes=True),
                ),
                (
                    "move vocabulary",
                    replace(
                        baseline,
                        analysis=replace(
                            baseline.analysis,
                            move_vocabulary_id="move-vocabulary-v1:" + "f" * 64,
                        ),
                    ),
                    CohortExecutionPermissions(allow_engine_writes=True),
                ),
                (
                    "output parent",
                    replace(
                        baseline,
                        output_directory=(root / "missing-output").resolve(),
                    ),
                    CohortExecutionPermissions(
                        allow_engine_writes=True,
                        allow_output_writes=True,
                    ),
                ),
            )
            for label, manifest, permissions in cases:
                with self.subTest(label=label):
                    frozen = (root / f"{label.replace(' ', '-')}.json").resolve()
                    write_cohort_manifest(frozen, manifest)
                    before = _tree_snapshot(root)
                    with self.assertRaises(CohortError):
                        execute_cohort(
                            manifest,
                            frozen_manifest_path=frozen,
                            permissions=permissions,
                            engine_factory=lambda config: (_ for _ in ()).throw(
                                AssertionError(
                                    f"{label} failure started the engine"
                                )
                            ),
                            opening_book=_opening_book(),
                        )
                    self.assertEqual(before, _tree_snapshot(root))

    def test_complete_resume_does_not_start_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, engine = create_legal_performance_run(store, max_games=2)
            manifest = replace(
                _manifest(root, store),
                engine=CohortEngine(
                    contract=engine.contract,
                    timeout_seconds=30.0,
                ),
            )
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)

            result = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                permissions=CohortExecutionPermissions(
                    allow_engine_writes=True
                ),
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("completed cohort restarted the engine")
                ),
            )

            self.assertEqual("performance_complete", result.status.players[0].state)
            self.assertEqual(before, _tree_snapshot(root))

    def test_output_permission_without_derived_permission_returns_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, engine = create_legal_performance_run(store, max_games=2)
            manifest = replace(
                _manifest(root, store),
                engine=CohortEngine(
                    contract=engine.contract,
                    timeout_seconds=30.0,
                ),
            )
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)

            result = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                permissions=CohortExecutionPermissions(
                    allow_output_writes=True
                ),
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("output-only progress started the engine")
                ),
                opening_book=_opening_book(),
            )

            self.assertEqual("performance_complete", result.status.players[0].state)
            self.assertEqual("ready", result.status.players[0].derived_state)
            self.assertEqual("blocked", result.status.players[0].report_state)
            self.assertIsNone(result.final_report_id)
            self.assertEqual(before, _tree_snapshot(root))

    def test_profile_permission_waits_for_complete_derived_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, engine = create_legal_performance_run(store, max_games=2)
            manifest = replace(
                _manifest(root, store),
                engine=CohortEngine(
                    contract=engine.contract,
                    timeout_seconds=30.0,
                ),
            )
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)
            before = _tree_snapshot(root)

            with patch.object(
                cohort_module,
                "build_player_profile_evidence",
                side_effect=AssertionError("profile builder crossed prerequisite"),
            ):
                result = execute_cohort(
                    manifest,
                    frozen_manifest_path=frozen,
                    permissions=CohortExecutionPermissions(
                        allow_profile_writes=True
                    ),
                    engine_factory=lambda config: (_ for _ in ()).throw(
                        AssertionError("profile-only progress started the engine")
                    ),
                    opening_book=_opening_book(),
                )

            self.assertEqual("complete", result.status.players[0].performance_state)
            self.assertEqual("ready", result.status.players[0].derived_state)
            self.assertEqual("blocked", result.status.players[0].profile_state)
            self.assertEqual("blocked", result.status.profile_state)
            self.assertIsNone(result.players[0].profile_artifact_id)
            self.assertEqual(before, _tree_snapshot(root))

    def test_profile_build_failure_is_typed_and_inspection_stays_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, frozen = _prepare_derived_cohort(root)
            before = _tree_snapshot(root)

            with patch.object(
                cohort_module,
                "build_player_profile_evidence",
                side_effect=RuntimeError("deterministic profile fixture failure"),
            ):
                status = inspect_cohort_status(
                    manifest, opening_book=_opening_book()
                )
                self.assertEqual("complete", status.players[0].derived_state)
                self.assertEqual("ready", status.players[0].report_state)
                self.assertEqual("error", status.players[0].profile_state)
                self.assertEqual(
                    "profile_evidence_verification_failed",
                    status.players[0].profile_reason,
                )
                self.assertEqual("error", status.profile_state)
                self.assertEqual(
                    "player_profile_evidence_verification_failed",
                    status.profile_reason,
                )
                self.assertIsNone(status.players[0].profile_artifact_id)
                self.assertIsNone(status.profile_counts)
                self.assertEqual(before, _tree_snapshot(root))

                with self.assertRaisesRegex(
                    CohortError, "profile evidence failed exact verification"
                ):
                    execute_cohort(
                        manifest,
                        frozen_manifest_path=frozen,
                        permissions=CohortExecutionPermissions(
                            allow_profile_writes=True
                        ),
                        engine_factory=lambda config: (_ for _ in ()).throw(
                            AssertionError("profile failure restarted the engine")
                        ),
                        opening_book=_opening_book(),
                    )

            self.assertEqual(before, _tree_snapshot(root))

    def test_profile_build_failure_does_not_block_report_only_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, frozen = _prepare_derived_cohort(root)

            with patch.object(
                cohort_module,
                "build_player_profile_evidence",
                side_effect=RuntimeError("deterministic profile fixture failure"),
            ):
                result = execute_cohort(
                    manifest,
                    frozen_manifest_path=frozen,
                    permissions=CohortExecutionPermissions(
                        allow_output_writes=True
                    ),
                    engine_factory=lambda config: (_ for _ in ()).throw(
                        AssertionError("report-only execution restarted the engine")
                    ),
                    opening_book=_opening_book(),
                )

            self.assertEqual("complete", result.status.players[0].report_state)
            self.assertEqual("complete", result.status.report_state)
            self.assertTrue(result.players[0].report_path.is_file())
            self.assertTrue(result.final_report_path.is_file())
            self.assertEqual("error", result.status.players[0].profile_state)
            self.assertEqual(
                "profile_evidence_verification_failed",
                result.status.players[0].profile_reason,
            )
            self.assertEqual("error", result.status.profile_state)
            self.assertIsNone(result.players[0].profile_artifact_id)

    def test_derived_progress_does_not_require_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, engine = create_legal_performance_run(store, max_games=2)
            manifest = replace(
                _manifest(root, store),
                engine=CohortEngine(
                    contract=engine.contract,
                    timeout_seconds=30.0,
                ),
                output_directory=(root / "not-created-reports").resolve(),
            )
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)

            result = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                permissions=CohortExecutionPermissions(
                    allow_derived_writes=True
                ),
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("derived-only progress started the engine")
                ),
                opening_book=_opening_book(),
            )

            self.assertEqual(2, result.players[0].derived_inserted_games)
            self.assertEqual("derived_complete", result.status.players[0].state)
            self.assertEqual("complete", result.status.players[0].derived_state)
            self.assertEqual("ready", result.status.players[0].report_state)
            self.assertEqual("ready", result.status.players[0].profile_state)
            self.assertEqual("ready", result.status.profile_state)
            self.assertIsNotNone(result.status.players[0].profile_artifact_id)
            self.assertIsNotNone(result.status.players[0].profile_counts)
            self.assertEqual(
                2, result.status.players[0].profile_counts.verified_games
            )
            self.assertEqual(
                2, result.status.players[0].profile_counts.included_games
            )
            self.assertEqual(
                result.status.players[0].profile_counts,
                result.status.profile_counts,
            )
            self.assertFalse(manifest.output_directory.exists())
            self.assertEqual(result.status, inspect_cohort_status(manifest))

    def test_full_fixture_execution_resumes_and_reuses_exact_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            source_payload = json.loads(MONTH_JSON.read_text())
            source_payload["games"][0]["rated"] = False
            _create_source_store(
                store,
                json_body=json.dumps(source_payload, separators=(",", ":")).encode(),
            )
            from analysis_integration_support import LegalPositionEngine

            engine = LegalPositionEngine()
            engine_path = root / "stockfish"
            engine_path.write_text("fixture", encoding="utf-8")
            engine_path.chmod(0o700)
            manifest = replace(
                _manifest(root, store),
                engine=CohortEngine(
                    contract=replace(
                        engine.contract,
                        engine_resolved_path=str(engine_path.resolve()),
                    ),
                    timeout_seconds=30.0,
                ),
            )
            engine._contract = manifest.engine.contract
            frozen = (root / "cohort.json").resolve()
            write_cohort_manifest(frozen, manifest)

            class EngineContext(AbstractContextManager[object]):
                def __enter__(self) -> object:
                    return engine

                def __exit__(self, *args: object) -> None:
                    return None

            permissions = CohortExecutionPermissions(
                allow_engine_writes=True,
                allow_derived_writes=True,
                allow_output_writes=True,
                allow_profile_writes=True,
            )
            first = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                permissions=permissions,
                engine_factory=lambda config: EngineContext(),
                opening_book=_opening_book(),
            )

            self.assertIsNotNone(first.final_report_id)
            self.assertTrue(first.final_report_path.is_file())
            self.assertEqual(2, first.players[0].derived_inserted_games)
            self.assertTrue(first.players[0].report_path.is_file())
            self.assertEqual("analysis_complete", first.status.players[0].state)
            self.assertEqual("complete", first.status.players[0].derived_state)
            self.assertEqual("complete", first.status.players[0].report_state)
            self.assertEqual("complete", first.status.report_state)
            self.assertEqual("complete", first.status.profile_state)
            self.assertEqual("complete", first.status.players[0].profile_state)
            self.assertIsNotNone(first.players[0].profile_artifact_id)
            self.assertTrue(first.players[0].profile_artifact_path.is_file())
            self.assertEqual(
                0o600,
                first.players[0].profile_artifact_path.stat().st_mode & 0o777,
            )
            self.assertEqual(2, first.players[0].profile_counts.verified_games)
            self.assertEqual(1, first.players[0].profile_counts.included_games)
            self.assertEqual(1, first.players[0].profile_counts.excluded_games)
            self.assertEqual(
                first.players[0].profile_counts,
                first.status.profile_counts,
            )
            published_profile = json.loads(
                first.players[0].profile_artifact_path.read_text()
            )
            self.assertEqual(
                first.players[0].profile_artifact_id,
                published_profile["artifact_id"],
            )
            self.assertEqual(
                manifest.manifest_id,
                published_profile["cohort_manifest_id"],
            )
            self.assertEqual(
                1, published_profile["counts"]["excluded_games"]
            )
            self.assertNotIn(
                "derived_evidence_replay_required",
                first.status.players[0].reason_codes,
            )
            reinspected = inspect_cohort_status(manifest)
            self.assertEqual(first.status, reinspected)
            before_repeat = _tree_snapshot(root)

            repeated = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                permissions=permissions,
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("resume restarted completed engine")
                ),
                opening_book=_opening_book(),
            )

            self.assertEqual(first.final_report_id, repeated.final_report_id)
            self.assertEqual(2, repeated.players[0].derived_existing_games)
            self.assertEqual(before_repeat, _tree_snapshot(root))

            dry_reinspection = execute_cohort(
                manifest,
                frozen_manifest_path=frozen,
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("completed dry reinspection started the engine")
                ),
                opening_book=_opening_book(),
            )
            self.assertEqual(first.final_report_id, dry_reinspection.final_report_id)
            self.assertEqual("analysis_complete", dry_reinspection.status.players[0].state)

            assert first.players[0].profile_artifact_path is not None
            first.players[0].profile_artifact_path.chmod(0o644)
            with self.assertRaisesRegex(CohortError, "exact mode 0600"):
                inspect_cohort_status(manifest, opening_book=_opening_book())
            first.players[0].profile_artifact_path.chmod(0o600)

            assert first.players[0].report_path is not None
            first.players[0].report_path.chmod(0o644)
            with self.assertRaisesRegex(CohortError, "exact mode 0600"):
                execute_cohort(
                    manifest,
                    frozen_manifest_path=frozen,
                    engine_factory=lambda config: (_ for _ in ()).throw(
                        AssertionError("invalid output reuse started the engine")
                    ),
                    opening_book=_opening_book(),
                )


if __name__ == "__main__":
    unittest.main()
