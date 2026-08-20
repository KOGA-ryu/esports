from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from probability_lab.cohort import CohortAnalysis, CohortEngine
from probability_lab.chesscom import ChessComCollector, ChessComEvidenceStore
from probability_lab.cohort_automation import (
    COHORT_AUTOMATION_SPEC_VERSION,
    CohortAutomationPermissions,
    CohortAutomationError,
    CohortAutomationSpec,
    automate_chess_cohort,
    load_cohort_automation_spec,
)
from probability_lab.cohort_resolution import (
    COHORT_SOURCE_INTENT_CONTRACT_VERSION,
    parse_cohort_source_intent,
)
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.opening_classification import load_bundled_lichess_openings
from probability_lab.performance import PerformanceEngineContract
from test_cohort_resolution import _RecordingClient, _archive_body
from test_performance_evidence import MONTH_JSON, MONTH_PGN, USERNAME, _create_source_store


OPENING_CORPUS_ID = load_bundled_lichess_openings().corpus_id


def _snapshot(root: Path) -> tuple[tuple[str, int, str], ...]:
    return tuple(
        (
            str(path.relative_to(root)),
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )


def _spec(root: Path, store: Path, bundle_id: str, *, live: bool = False):
    player: dict[str, object] = {
        "username": USERNAME,
        "store_locator": str(store.resolve()),
    }
    if live:
        player["live_latest_months"] = 1
    else:
        player["bundle_ids"] = [bundle_id]
    source_intent = parse_cohort_source_intent(
        {
            "contract_version": COHORT_SOURCE_INTENT_CONTRACT_VERSION,
            "players": [player],
        }
    )
    return CohortAutomationSpec(
        cohort_key="fixture-cohort",
        source_intent=source_intent,
        resolved_sources_path=(root / "resolved-sources.json").resolve(),
        frozen_manifest_path=(root / "analysis-manifest.json").resolve(),
        output_directory=root.resolve(),
        engine=CohortEngine(
            contract=PerformanceEngineContract(
                engine_name="Stockfish 18",
                engine_author="the Stockfish developers",
                engine_binary_sha256="a" * 64,
                engine_resolved_path=str((root / "stockfish").resolve()),
                node_limit=1_000,
                hash_mebibytes=16,
            ),
            timeout_seconds=30.0,
        ),
        analysis=CohortAnalysis(
            batch_games=50,
            max_total_games=100,
            max_total_positions=20_000,
            max_runs_per_player=64,
            move_vocabulary_id=DEFAULT_MOVE_VOCABULARY.vocabulary_id,
            opening_corpus_id=OPENING_CORPUS_ID,
            minimum_group_games=1,
            minimum_group_moves=1,
        ),
    )


class CohortAutomationTests(unittest.TestCase):
    def test_profile_write_permission_is_independent_and_forwarded(self) -> None:
        permissions = CohortAutomationPermissions(allow_profile_writes=True)

        execution = permissions.execution_permissions()

        self.assertTrue(execution.allow_profile_writes)
        self.assertFalse(execution.allow_output_writes)
        self.assertFalse(execution.allow_derived_writes)

    def test_default_dry_run_does_not_touch_source_or_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            spec = _spec(root, store, bundle_id)
            before = _snapshot(root)

            result = automate_chess_cohort(spec)

            self.assertEqual("source_resolution_required", result.phase)
            self.assertEqual(before, _snapshot(root))
            self.assertFalse(spec.resolved_sources_path.exists())
            self.assertFalse(spec.frozen_manifest_path.exists())

    def test_local_contract_mismatch_fails_before_source_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            baseline = _spec(root, store, bundle_id)
            spec = replace(
                baseline,
                analysis=replace(
                    baseline.analysis,
                    opening_corpus_id="opening-corpus-v1:" + "f" * 64,
                ),
            )
            before = _snapshot(root)

            with self.assertRaisesRegex(
                CohortAutomationError, "opening corpus differs"
            ):
                automate_chess_cohort(
                    spec,
                    permissions=CohortAutomationPermissions(
                        allow_source_writes=True,
                        allow_engine_writes=True,
                    ),
                )

            self.assertEqual(before, _snapshot(root))
            self.assertFalse(spec.resolved_sources_path.exists())
            self.assertFalse(spec.frozen_manifest_path.exists())

    def test_output_parent_is_preflighted_before_source_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            baseline = _spec(root, store, bundle_id)
            missing = (root / "missing-output").resolve()
            spec = replace(baseline, output_directory=missing)
            before = _snapshot(root)

            with self.assertRaisesRegex(
                CohortAutomationError, "output directory is unavailable"
            ):
                automate_chess_cohort(
                    spec,
                    permissions=CohortAutomationPermissions(
                        allow_source_writes=True,
                        allow_output_writes=True,
                    ),
                )

            self.assertEqual(before, _snapshot(root))
            self.assertFalse(spec.resolved_sources_path.exists())
            self.assertFalse(spec.frozen_manifest_path.exists())

    def test_exact_sources_freeze_then_reuse_without_network_or_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            spec = _spec(root, store, bundle_id)
            store_before = store.read_bytes()

            first = automate_chess_cohort(
                spec,
                permissions=CohortAutomationPermissions(
                    allow_source_writes=True
                ),
                collector_factory=lambda player: (_ for _ in ()).throw(
                    AssertionError("network")
                ),
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("engine")
                ),
            )

            self.assertEqual("analysis_progress", first.phase)
            self.assertEqual(store_before, store.read_bytes())
            self.assertTrue(spec.resolved_sources_path.is_file())
            self.assertTrue(spec.frozen_manifest_path.is_file())
            self.assertEqual(0o600, spec.resolved_sources_path.stat().st_mode & 0o777)
            self.assertEqual(0o600, spec.frozen_manifest_path.stat().st_mode & 0o777)
            before_repeat = _snapshot(root)

            repeated = automate_chess_cohort(
                spec,
                collector_factory=lambda player: (_ for _ in ()).throw(
                    AssertionError("network")
                ),
                engine_factory=lambda config: (_ for _ in ()).throw(
                    AssertionError("engine")
                ),
            )

            self.assertEqual(first.manifest_id, repeated.manifest_id)
            self.assertEqual(before_repeat, _snapshot(root))
            self.assertEqual("reused-frozen-cohort-sources", repeated.source_resolution.mode)

    def test_live_intent_stops_before_collection_without_network_permission(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            spec = _spec(root, store, bundle_id, live=True)
            before = _snapshot(root)

            result = automate_chess_cohort(
                spec,
                permissions=CohortAutomationPermissions(
                    allow_source_writes=True
                ),
                collector_factory=lambda player: (_ for _ in ()).throw(
                    AssertionError("collector")
                ),
            )

            self.assertEqual("blocked", result.phase)
            self.assertEqual("network_permission_required", result.reason_code)
            self.assertEqual(before, _snapshot(root))

    def test_live_source_freezes_selection_and_builds_analysis_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            spec = _spec(root, store, "", live=True)
            client = _RecordingClient(
                [_archive_body((2025, 1)), MONTH_JSON.read_bytes(), MONTH_PGN.read_bytes()]
            )
            collector = ChessComCollector(
                client,  # type: ignore[arg-type]
                ChessComEvidenceStore(store),
                clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
            )

            result = automate_chess_cohort(
                spec,
                permissions=CohortAutomationPermissions(
                    allow_source_writes=True,
                    allow_network=True,
                ),
                collector_factory=lambda player: collector,
            )

            self.assertEqual("analysis_progress", result.phase)
            self.assertEqual(3, len(client.requests))
            self.assertTrue(spec.resolved_sources_path.is_file())
            self.assertTrue(spec.frozen_manifest_path.is_file())
            source_payload = json.loads(spec.resolved_sources_path.read_text())
            self.assertIn("source_selection", source_payload["players"][0])
            self.assertEqual(
                source_payload["resolved_source_id"],
                result.source_resolution.resolved_sources["resolved_source_id"],
            )

    def test_editable_spec_loads_strictly_and_binds_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            spec = _spec(root, store, bundle_id)
            mapping = spec.identity_payload()
            path = (root / "automation-spec.json").resolve()
            path.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")

            loaded = load_cohort_automation_spec(path)

            self.assertEqual(spec, loaded)
            self.assertEqual(spec.spec_id, loaded.spec_id)

            with self.assertRaisesRegex(CohortAutomationError, "cohort_key"):
                replace(spec, cohort_key="Not Canonical")

            shared_store = parse_cohort_source_intent(
                {
                    "contract_version": COHORT_SOURCE_INTENT_CONTRACT_VERSION,
                    "players": [
                        {
                            "username": USERNAME,
                            "store_locator": str(store.resolve()),
                            "bundle_ids": [bundle_id],
                        },
                        {
                            "username": "second-fixture",
                            "store_locator": str(store.resolve()),
                            "bundle_ids": ["chesscom-month-bundle-v2:" + "b" * 64],
                        },
                    ],
                }
            )
            with self.assertRaisesRegex(CohortAutomationError, "stores must be unique"):
                replace(spec, source_intent=shared_store)


if __name__ == "__main__":
    unittest.main()
