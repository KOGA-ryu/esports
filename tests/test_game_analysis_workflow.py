from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import fields, replace
import io
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import (
    LegalPositionEngine,
    create_legal_performance_run,
    opening_book_for_moves,
    tree_snapshot,
)
from probability_lab.classification_evidence import (
    ClassificationEvidenceStore,
    derive_game_classification_evidence,
)
from probability_lab.cli import main
from probability_lab.game_analysis_workflow import (
    GameAnalysisWorkflowError,
    GameAnalysisWorkflowPlan,
    GameAnalysisWorkflowPolicy,
    build_game_analysis_workflow_plan,
    render_game_analysis_workflow_plan,
    validate_game_analysis_workflow_plan_bytes,
)
import probability_lab.game_analysis_workflow as workflow_module
from probability_lab.move_evidence import MoveEvidenceStore
from probability_lab.move_vocabulary import derive_move_game_evidence
from probability_lab.performance_evidence import run_performance_batch
from probability_lab.performance_replay import read_persisted_performance_runs
from test_performance_evidence import RETRIEVED, USERNAME


def _persist_derived(path: Path, run_id: str, book) -> None:
    persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    analysis = persisted.games[0]
    move = derive_move_game_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        derived_at_utc=persisted.recorded_at_utc,
    )
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        book=book,
        derived_at_utc=persisted.recorded_at_utc,
    )
    MoveEvidenceStore(path).record(move)
    ClassificationEvidenceStore(path).record(
        classified,
        source_analysis=analysis,
        book=book,
    )


def _fixture(path: Path, *, persist_derived: bool = True):
    run_id, _ = create_legal_performance_run(path)
    persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    analysis = persisted.games[0]
    book = opening_book_for_moves(analysis.game.uci_game.moves)
    if persist_derived:
        _persist_derived(path, run_id, book)
    policy = GameAnalysisWorkflowPolicy(opening_corpus_id=book.corpus_id)
    return run_id, analysis.game.canonical_game_url, book, policy


def _second_run(path: Path) -> str:
    with closing(sqlite3.connect(path)) as connection:
        json_acquisition_id = str(
            connection.execute(
                "SELECT json_acquisition_id FROM chesscom_month_bundles_v3 LIMIT 1"
            ).fetchone()[0]
        )
    engine = LegalPositionEngine()
    engine._contract = replace(  # type: ignore[attr-defined]
        engine.contract,
        node_limit=engine.contract.node_limit + 1,
    )
    result = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=json_acquisition_id,
        engine=engine,
        clock=lambda: RETRIEVED,
        game_offset=0,
        max_games=1,
    )
    assert result.run_id is not None
    return result.run_id


def _pgn_raw_path(path: Path, pgn_acquisition_id: str) -> Path:
    with closing(sqlite3.connect(path)) as connection:
        relative = str(
            connection.execute(
                "SELECT raw_content_path FROM source_observations_v2 "
                "WHERE acquisition_id = ?",
                (pgn_acquisition_id,),
            ).fetchone()[0]
        )
    return path.parent / f"{path.name}.evidence" / relative


class GameAnalysisWorkflowTests(unittest.TestCase):
    def test_ready_plan_replays_and_reuses_every_existing_stage_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            run_id, url, book, policy = _fixture(store)
            before = tree_snapshot(root)
            plan = build_game_analysis_workflow_plan(
                store.resolve(),
                game_url=url,
                policy=policy,
                opening_book=book,
            )
            encoded = render_game_analysis_workflow_plan(plan)
            validated = validate_game_analysis_workflow_plan_bytes(
                encoded, replayed=plan
            )
            after = tree_snapshot(root)
        mapping = json.loads(encoded)
        self.assertEqual(before, after)
        self.assertEqual("report_ready", mapping["status"])
        self.assertEqual("selected_ready", mapping["selection"]["status"])
        self.assertEqual(run_id, mapping["selection"]["selected_run_id"])
        self.assertEqual(1, mapping["candidate_count"])
        candidate = mapping["candidates"][0]
        self.assertTrue(candidate["ready_for_existing_evidence_report"])
        self.assertEqual(
            "replay_verified", candidate["stages"]["move_evidence"]["status"]
        )
        self.assertEqual(
            "replay_verified",
            candidate["stages"]["classification_evidence"]["status"],
        )
        self.assertEqual(
            "replay_verified", candidate["stages"]["clock_evidence"]["status"]
        )
        self.assertTrue(candidate["stages"]["report"]["report_id"].startswith(
            "chess-game-analysis-report-v1:"
        ))
        self.assertNotIn(str(store).encode(), encoded)
        self.assertFalse(mapping["claim_boundary"]["local_store_path_published"])
        self.assertIs(plan, validated)

    def test_missing_layers_are_planned_not_silently_derived(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store, persist_derived=False)
            before = tree_snapshot(root)
            with patch("subprocess.Popen", side_effect=AssertionError("engine")), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ):
                mapping = build_game_analysis_workflow_plan(
                    store.resolve(),
                    game_url=url,
                    policy=policy,
                    opening_book=book,
                ).to_mapping()
            after = tree_snapshot(root)
        self.assertEqual(before, after)
        self.assertEqual("analysis_incomplete", mapping["status"])
        self.assertEqual("selected_incomplete", mapping["selection"]["status"])
        candidate = mapping["candidates"][0]
        self.assertEqual("missing", candidate["stages"]["move_evidence"]["status"])
        self.assertEqual(
            "missing", candidate["stages"]["classification_evidence"]["status"]
        )
        self.assertEqual("replay_verified", candidate["stages"]["clock_evidence"]["status"])
        self.assertEqual(
            [
                "derive_and_persist_move_evidence",
                "derive_and_persist_classification_evidence",
            ],
            mapping["required_actions"],
        )

    def test_absent_game_claims_only_store_preflight_not_source_bundle_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "lab.sqlite3"
            _, _, book, policy = _fixture(store, persist_derived=False)
            with patch.object(
                workflow_module,
                "_bundled_opening_book",
                side_effect=AssertionError("opening corpus should stay lazy"),
            ):
                mapping = build_game_analysis_workflow_plan(
                    store.resolve(),
                    game_url="https://www.chess.com/game/live/999999999",
                    policy=policy,
                    opening_book=book,
                ).to_mapping()
        self.assertEqual("game_not_in_frozen_store", mapping["status"])
        self.assertEqual("not_found", mapping["selection"]["status"])
        self.assertTrue(mapping["claim_boundary"]["store_schema_read_only_preflighted"])
        self.assertFalse(
            mapping["claim_boundary"][
                "matching_source_bundle_and_retained_raw_bytes_replayed"
            ]
        )

    def test_url_and_store_relocation_are_canonical_and_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_store = root / "one" / "lab.sqlite3"
            first_store.parent.mkdir()
            _, url, book, policy = _fixture(first_store)
            second_store = root / "two" / "relocated.sqlite3"
            second_store.parent.mkdir()
            shutil.copy2(first_store, second_store)
            shutil.copytree(
                first_store.parent / f"{first_store.name}.evidence",
                second_store.parent / f"{second_store.name}.evidence",
            )
            first = build_game_analysis_workflow_plan(
                first_store.resolve(),
                game_url=url.replace("www.chess.com", "chess.com"),
                policy=policy,
                opening_book=book,
            )
            second = build_game_analysis_workflow_plan(
                second_store.resolve(),
                game_url=url,
                policy=policy,
                opening_book=book,
            )
            first_bytes = render_game_analysis_workflow_plan(first)
            second_bytes = render_game_analysis_workflow_plan(second)
            first_id = first.plan_id
            second_id = second.plan_id
        self.assertEqual(first_id, second_id)
        self.assertEqual(first_bytes, second_bytes)
        self.assertNotIn(str(first_store).encode(), first_bytes)
        self.assertNotIn(str(second_store).encode(), first_bytes)

    def test_multiple_ready_runs_are_ambiguous_and_input_order_independent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "lab.sqlite3"
            first_run, url, book, policy = _fixture(store)
            second_run = _second_run(store)
            _persist_derived(store, second_run, book)
            baseline = build_game_analysis_workflow_plan(
                store.resolve(),
                game_url=url,
                policy=policy,
                opening_book=book,
            )
            original = workflow_module._discover_run_ids

            def reversed_discovery(*args, **kwargs):
                return tuple(reversed(original(*args, **kwargs)))

            with patch.object(
                workflow_module,
                "_discover_run_ids",
                side_effect=reversed_discovery,
            ):
                permuted = build_game_analysis_workflow_plan(
                    store.resolve(),
                    game_url=url,
                    policy=policy,
                    opening_book=book,
                )
                permuted_bytes = render_game_analysis_workflow_plan(permuted)
            baseline_bytes = render_game_analysis_workflow_plan(baseline)
            baseline_id = baseline.plan_id
            permuted_id = permuted.plan_id
        mapping = json.loads(baseline_bytes)
        self.assertEqual("ambiguous_existing_lineages", mapping["status"])
        self.assertEqual("ambiguous", mapping["selection"]["status"])
        self.assertIsNone(mapping["selection"]["selected_run_id"])
        self.assertEqual(
            sorted((first_run, second_run)),
            sorted(item["lineage"]["run_id"] for item in mapping["candidates"]),
        )
        self.assertEqual(baseline_bytes, permuted_bytes)
        self.assertEqual(baseline_id, permuted_id)

    def test_replace_object_new_source_replay_and_symlink_attacks_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store)
            plan = build_game_analysis_workflow_plan(
                store.resolve(),
                game_url=url,
                policy=policy,
                opening_book=book,
            )
            with self.assertRaisesRegex(GameAnalysisWorkflowError, "complete retained-source"):
                replace(plan, _sealed_content_json=b"{}")

            blank_policy = object.__new__(GameAnalysisWorkflowPolicy)
            for item in fields(GameAnalysisWorkflowPolicy):
                object.__setattr__(
                    blank_policy, item.name, getattr(policy, item.name)
                )
            object.__setattr__(blank_policy, "opening_corpus_id", "forged")
            with self.assertRaises(GameAnalysisWorkflowError):
                blank_policy.to_mapping()

            blank = object.__new__(GameAnalysisWorkflowPlan)
            for item in fields(GameAnalysisWorkflowPlan):
                object.__setattr__(blank, item.name, getattr(plan, item.name))
            object.__setattr__(blank, "_database_path", root / "missing.sqlite3")
            with self.assertRaises(GameAnalysisWorkflowError):
                blank.to_mapping()

            symlink = root / "store-link.sqlite3"
            symlink.symlink_to(store)
            with self.assertRaisesRegex(GameAnalysisWorkflowError, "canonical|direct"):
                build_game_analysis_workflow_plan(
                    symlink,
                    game_url=url,
                    policy=policy,
                    opening_book=book,
                )

            mapping = plan.to_mapping()
            pgn_id = mapping["candidates"][0]["lineage"]["pgn_acquisition_id"]
            raw_path = _pgn_raw_path(store, pgn_id)
            raw_path.write_bytes(raw_path.read_bytes() + b"\n")
            with self.assertRaises(GameAnalysisWorkflowError):
                plan.to_mapping()

    def test_byte_validation_rejects_noncanonical_or_changed_claims(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "lab.sqlite3"
            _, url, book, policy = _fixture(store)
            plan = build_game_analysis_workflow_plan(
                store.resolve(),
                game_url=url,
                policy=policy,
                opening_book=book,
            )
            encoded = render_game_analysis_workflow_plan(plan)
            with self.assertRaisesRegex(GameAnalysisWorkflowError, "canonical"):
                validate_game_analysis_workflow_plan_bytes(
                    encoded.replace(
                        b'"status":"report_ready"', b'"status":"forged"'
                    ),
                    replayed=plan,
                )

    def test_cli_is_dry_run_and_creates_no_output_or_database_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, _, _ = _fixture(store, persist_derived=False)
            before = tree_snapshot(root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-game-analysis",
                        "--store",
                        str(store.resolve()),
                        "--game-url",
                        url,
                    ]
                )
            after = tree_snapshot(root)
        self.assertEqual(0, code, stderr.getvalue())
        self.assertEqual(before, after)
        payload = json.loads(stdout.getvalue())
        self.assertEqual("analysis_incomplete", payload["status"])
        self.assertEqual(0, payload["engine_processes_started"])
        self.assertEqual(0, payload["network_requests"])
        self.assertFalse(payload["database_writes"])
        self.assertFalse(payload["store_path_published_in_plan"])


if __name__ == "__main__":
    unittest.main()
