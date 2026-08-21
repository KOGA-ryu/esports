from __future__ import annotations

from contextlib import closing
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import fields, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import (
    create_legal_performance_run,
    later_clock,
    opening_book_for_moves,
    tree_snapshot,
)
from probability_lab.game_analysis_execution import (
    GameAnalysisExecutionError,
    GameAnalysisExecutionPermissions,
    GameAnalysisExecutionResult,
    build_game_analysis_execution_spec,
    execute_game_analysis_workflow,
    render_game_analysis_execution_result,
    validate_game_analysis_execution_result_bytes,
)
import probability_lab.game_analysis_execution as execution_module
from probability_lab.game_analysis_workflow import GameAnalysisWorkflowPolicy
from probability_lab.cli import main
from probability_lab.performance_replay import read_persisted_performance_runs
from test_game_analysis_workflow import (
    _fixture,
    _pgn_raw_path,
    _persist_derived,
    _second_run,
)


def _table_game_ids(path: Path, table: str) -> tuple[str, ...]:
    with closing(sqlite3.connect(path)) as connection:
        present = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        if present is None:
            return ()
        return tuple(
            str(row[0])
            for row in connection.execute(
                f"SELECT source_game_id FROM {table} ORDER BY source_game_id"
            ).fetchall()
        )


class GameAnalysisExecutionTests(unittest.TestCase):
    def test_default_execution_is_a_read_only_replayed_after_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            run_id, url, book, policy = _fixture(store)
            spec = build_game_analysis_execution_spec(
                game_url=url,
                workflow_policy=policy,
            )
            before = tree_snapshot(root)
            with patch("subprocess.Popen", side_effect=AssertionError("engine")), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ):
                result = execute_game_analysis_workflow(
                    store.resolve(),
                    spec=spec,
                    opening_book=book,
                )
                encoded = render_game_analysis_execution_result(result)
                validated = validate_game_analysis_execution_result_bytes(
                    encoded,
                    replayed=result,
                )
            after = tree_snapshot(root)
        mapping = json.loads(encoded)
        self.assertEqual(before, after)
        self.assertEqual("report_ready", mapping["status"])
        self.assertEqual(run_id, mapping["selected"]["run_id"])
        self.assertEqual("not_requested", mapping["publication"]["status"])
        self.assertEqual([], mapping["blockers"])
        self.assertFalse(
            mapping["claim_boundary"]["database_write_history_attested"]
        )
        self.assertFalse(
            mapping["claim_boundary"]["report_creation_or_reuse_history_attested"]
        )
        self.assertNotIn(str(store).encode(), encoded)
        self.assertIs(result, validated)

    def test_explicit_derived_permission_writes_only_the_selected_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(store, max_games=2)
            persisted = read_persisted_performance_runs(
                store,
                run_ids=(run_id,),
            )[0]
            self.assertEqual(2, len(persisted.games))
            selected = persisted.games[0]
            unselected = persisted.games[1]
            book = opening_book_for_moves(selected.game.uci_game.moves)
            policy = GameAnalysisWorkflowPolicy(opening_corpus_id=book.corpus_id)
            spec = build_game_analysis_execution_spec(
                game_url=selected.game.canonical_game_url,
                workflow_policy=policy,
                pinned_performance_run_id=run_id,
            )
            permissions = GameAnalysisExecutionPermissions(
                allow_derived_evidence_write=True,
            )
            with patch("subprocess.Popen", side_effect=AssertionError("engine")), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ):
                result = execute_game_analysis_workflow(
                    store.resolve(),
                    spec=spec,
                    permissions=permissions,
                    opening_book=book,
                    clock=later_clock,
                )
            mapping = result.to_mapping()
            move_games = _table_game_ids(store, "move_game_evidence_sets_v1")
            classification_games = _table_game_ids(
                store,
                "game_classification_evidence_sets_v1",
            )
        self.assertEqual("report_ready", mapping["status"])
        self.assertEqual((selected.game.source_game_id,), move_games)
        self.assertEqual((selected.game.source_game_id,), classification_games)
        self.assertNotIn(unselected.game.source_game_id, move_games)
        self.assertEqual(
            "replay_verified",
            mapping["selected_stages"]["move_evidence"]["status"],
        )

    def test_missing_layers_without_permission_remain_typed_blockers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store, persist_derived=False)
            spec = build_game_analysis_execution_spec(
                game_url=url,
                workflow_policy=policy,
            )
            before = tree_snapshot(root)
            result = execute_game_analysis_workflow(
                store.resolve(),
                spec=spec,
                opening_book=book,
            )
            after = tree_snapshot(root)
            mapping = result.to_mapping()
        self.assertEqual(before, after)
        self.assertEqual("blocked", mapping["status"])
        self.assertEqual(
            ["derived_evidence_write_not_authorized"],
            mapping["blockers"],
        )

    def test_supported_derived_stage_is_not_blocked_by_an_unbound_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "lab.sqlite3"
            run_id, url, book, _ = _fixture(store, persist_derived=False)
            unsupported_vocabulary_id = "move-vocabulary-v1:" + ("0" * 64)
            policy = GameAnalysisWorkflowPolicy(
                opening_corpus_id=book.corpus_id,
                move_vocabulary_id=unsupported_vocabulary_id,
            )
            result = execute_game_analysis_workflow(
                store.resolve(),
                spec=build_game_analysis_execution_spec(
                    game_url=url,
                    workflow_policy=policy,
                    pinned_performance_run_id=run_id,
                ),
                permissions=GameAnalysisExecutionPermissions(
                    allow_derived_evidence_write=True,
                ),
                opening_book=book,
                clock=later_clock,
            )
            mapping = result.to_mapping()
            classification_games = _table_game_ids(
                store,
                "game_classification_evidence_sets_v1",
            )
            move_games = _table_game_ids(store, "move_game_evidence_sets_v1")
        self.assertEqual(1, len(classification_games))
        self.assertEqual((), move_games)
        self.assertIn("move_vocabulary_adapter_not_bound", mapping["blockers"])
        self.assertEqual(
            "replay_verified",
            mapping["selected_stages"]["classification_evidence"]["status"],
        )

    def test_derived_evidence_clock_cannot_predate_source_availability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store, persist_derived=False)
            before = tree_snapshot(root)
            with self.assertRaisesRegex(
                GameAnalysisExecutionError,
                "derived-evidence persistence",
            ):
                execute_game_analysis_workflow(
                    store.resolve(),
                    spec=build_game_analysis_execution_spec(
                        game_url=url,
                        workflow_policy=policy,
                    ),
                    permissions=GameAnalysisExecutionPermissions(
                        allow_derived_evidence_write=True,
                    ),
                    opening_book=book,
                    clock=lambda: datetime(2000, 1, 1, tzinfo=timezone.utc),
                )
            after = tree_snapshot(root)
        self.assertEqual(before, after)

    def test_source_and_engine_permissions_do_not_execute_unbound_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, _, book, policy = _fixture(store, persist_derived=False)
            spec = build_game_analysis_execution_spec(
                game_url="https://www.chess.com/game/live/999999999",
                workflow_policy=policy,
            )
            permissions = GameAnalysisExecutionPermissions(
                allow_source_acquisition=True,
                allow_engine_analysis=True,
            )
            before = tree_snapshot(root)
            with patch("subprocess.Popen", side_effect=AssertionError("engine")), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ):
                result = execute_game_analysis_workflow(
                    store.resolve(),
                    spec=spec,
                    permissions=permissions,
                    opening_book=book,
                )
            after = tree_snapshot(root)
            mapping = result.to_mapping()
        self.assertEqual(before, after)
        self.assertEqual("blocked", mapping["status"])
        self.assertIn("source_acquisition_adapter_not_bound", mapping["blockers"])
        self.assertIn("performance_engine_adapter_not_bound", mapping["blockers"])
        self.assertFalse(
            mapping["claim_boundary"]["source_acquisition_adapter_bound"]
        )

    def test_ambiguous_lineages_require_and_honor_an_exact_run_pin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "lab.sqlite3"
            first_run, url, book, policy = _fixture(store)
            second_run = _second_run(store)
            _persist_derived(store, second_run, book)
            ambiguous = execute_game_analysis_workflow(
                store.resolve(),
                spec=build_game_analysis_execution_spec(
                    game_url=url,
                    workflow_policy=policy,
                ),
                opening_book=book,
            )
            pinned = execute_game_analysis_workflow(
                store.resolve(),
                spec=build_game_analysis_execution_spec(
                    game_url=url,
                    workflow_policy=policy,
                    pinned_performance_run_id=first_run,
                ),
                opening_book=book,
            )
            ambiguous_mapping = ambiguous.to_mapping()
            pinned_mapping = pinned.to_mapping()
        self.assertIn(
            "exact_performance_run_pin_required",
            ambiguous_mapping["blockers"],
        )
        self.assertEqual("report_ready", pinned_mapping["status"])
        self.assertEqual(first_run, pinned_mapping["selected"]["run_id"])

    def test_report_publication_is_exact_mode_0600_and_current_state_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store)
            output = root / "report.json"
            spec = build_game_analysis_execution_spec(
                game_url=url,
                workflow_policy=policy,
            )
            permissions = GameAnalysisExecutionPermissions(
                allow_report_publication=True,
            )
            result = execute_game_analysis_workflow(
                store.resolve(),
                spec=spec,
                permissions=permissions,
                opening_book=book,
                report_output_path=output.resolve(),
            )
            encoded = render_game_analysis_execution_result(result)
            report_bytes = output.read_bytes()
            output_mode = stat.S_IMODE(output.stat().st_mode)
        mapping = json.loads(encoded)
        self.assertEqual("report_verified_present", mapping["status"])
        self.assertEqual("verified_present", mapping["publication"]["status"])
        self.assertEqual(0o600, output_mode)
        self.assertEqual(
            hashlib.sha256(report_bytes).hexdigest(),
            mapping["publication"]["content_sha256"],
        )
        self.assertNotIn("created", encoded.decode("utf-8"))
        self.assertNotIn("reused", encoded.decode("utf-8"))
        self.assertNotIn(str(output).encode(), encoded)

    def test_publication_conflict_is_rejected_before_derived_database_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store, persist_derived=False)
            output = root / "occupied.json"
            output.write_bytes(b"occupied")
            before = tree_snapshot(root)
            with patch.object(
                execution_module,
                "build_game_analysis_workflow_plan",
                side_effect=AssertionError("expensive replay ran before preflight"),
            ):
                with self.assertRaisesRegex(GameAnalysisExecutionError, "already exists"):
                    execute_game_analysis_workflow(
                        store.resolve(),
                        spec=build_game_analysis_execution_spec(
                            game_url=url,
                            workflow_policy=policy,
                        ),
                        permissions=GameAnalysisExecutionPermissions(
                            allow_derived_evidence_write=True,
                            allow_report_publication=True,
                        ),
                        opening_book=book,
                        report_output_path=output.resolve(),
                        clock=later_clock,
                    )
            after = tree_snapshot(root)
        self.assertEqual(before, after)

    def test_public_result_rejects_arbitrary_bytes_missing_paths_and_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store)
            spec = build_game_analysis_execution_spec(
                game_url=url,
                workflow_policy=policy,
            )
            permissions = GameAnalysisExecutionPermissions(
                allow_report_publication=True,
            )
            arbitrary = root / "arbitrary.json"
            arbitrary.write_bytes(b"arbitrary")
            arbitrary.chmod(0o600)
            with self.assertRaises(GameAnalysisExecutionError):
                GameAnalysisExecutionResult(
                    spec=spec,
                    permissions=permissions,
                    _database_path=store.resolve(),
                    _opening_book=book,
                    _report_output_path=arbitrary.resolve(),
                )
            missing = root / "missing.json"
            with self.assertRaises(GameAnalysisExecutionError):
                GameAnalysisExecutionResult(
                    spec=spec,
                    permissions=permissions,
                    _database_path=store.resolve(),
                    _opening_book=book,
                    _report_output_path=missing.resolve(),
                )

            output = root / "report.json"
            result = execute_game_analysis_workflow(
                store.resolve(),
                spec=spec,
                permissions=permissions,
                opening_book=book,
                report_output_path=output.resolve(),
            )
            with self.assertRaisesRegex(GameAnalysisExecutionError, "complete"):
                replace(result, _sealed_content_json=b"{}")

            forged = object.__new__(GameAnalysisExecutionResult)
            for item in fields(GameAnalysisExecutionResult):
                object.__setattr__(forged, item.name, getattr(result, item.name))
            object.__setattr__(forged, "_report_output_path", missing.resolve())
            with self.assertRaises(GameAnalysisExecutionError):
                forged.to_mapping()

            output.write_bytes(output.read_bytes() + b" ")
            with self.assertRaises(GameAnalysisExecutionError):
                result.to_mapping()

    def test_result_replays_the_retained_source_instead_of_trusting_its_seal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store)
            result = execute_game_analysis_workflow(
                store.resolve(),
                spec=build_game_analysis_execution_spec(
                    game_url=url,
                    workflow_policy=policy,
                ),
                opening_book=book,
            )
            mapping = result.to_mapping()
            pgn_id = mapping["selected_stages"]["source_pgn"]
            self.assertEqual("source_replay_verified", pgn_id["status"])
            workflow_plan = execution_module.build_game_analysis_workflow_plan(
                store.resolve(),
                game_url=url,
                policy=policy,
                opening_book=book,
            ).to_mapping()
            acquisition_id = workflow_plan["candidates"][0]["lineage"][
                "pgn_acquisition_id"
            ]
            raw_path = _pgn_raw_path(store, acquisition_id)
            raw_path.write_bytes(raw_path.read_bytes() + b"\n")
            with self.assertRaises(GameAnalysisExecutionError):
                result.to_mapping()

    def test_symlink_output_and_forged_nested_dtos_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "lab.sqlite3"
            _, url, book, policy = _fixture(store)
            spec = build_game_analysis_execution_spec(
                game_url=url,
                workflow_policy=policy,
            )
            target = root / "target.json"
            symlink = root / "report-link.json"
            symlink.symlink_to(target)
            with self.assertRaisesRegex(GameAnalysisExecutionError, "direct|canonical"):
                execute_game_analysis_workflow(
                    store.resolve(),
                    spec=spec,
                    permissions=GameAnalysisExecutionPermissions(
                        allow_report_publication=True,
                    ),
                    opening_book=book,
                    report_output_path=symlink,
                )

            forged_permissions = object.__new__(GameAnalysisExecutionPermissions)
            for item in fields(GameAnalysisExecutionPermissions):
                object.__setattr__(
                    forged_permissions,
                    item.name,
                    getattr(GameAnalysisExecutionPermissions(), item.name),
                )
            object.__setattr__(
                forged_permissions,
                "allow_engine_analysis",
                "yes",
            )
            with self.assertRaises(GameAnalysisExecutionError):
                forged_permissions.to_mapping()

            forged_spec = object.__new__(type(spec))
            for item in fields(type(spec)):
                object.__setattr__(forged_spec, item.name, getattr(spec, item.name))
            object.__setattr__(forged_spec, "canonical_game_url", "forged")
            with self.assertRaises(GameAnalysisExecutionError):
                forged_spec.to_mapping()

    def test_relocation_is_private_and_deterministic(self) -> None:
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
            spec = build_game_analysis_execution_spec(
                game_url=url,
                workflow_policy=policy,
            )
            first = execute_game_analysis_workflow(
                first_store.resolve(),
                spec=spec,
                opening_book=book,
            )
            second = execute_game_analysis_workflow(
                second_store.resolve(),
                spec=spec,
                opening_book=book,
            )
            first_bytes = render_game_analysis_execution_result(first)
            second_bytes = render_game_analysis_execution_result(second)
            first_id = first.result_id
            second_id = second.result_id
        self.assertEqual(first_id, second_id)
        self.assertEqual(first_bytes, second_bytes)
        self.assertNotIn(str(first_store).encode(), first_bytes)
        self.assertNotIn(str(second_store).encode(), first_bytes)

    def test_cli_defaults_to_dry_run_and_rejects_unpermitted_output_paths(self) -> None:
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
                        "execute-game-analysis",
                        "--store",
                        str(store.resolve()),
                        "--game-url",
                        url,
                    ]
                )
            after = tree_snapshot(root)
            output = root / "ignored.json"
            rejected_stdout = io.StringIO()
            rejected_stderr = io.StringIO()
            with redirect_stdout(rejected_stdout), redirect_stderr(rejected_stderr):
                rejected = main(
                    [
                        "execute-game-analysis",
                        "--store",
                        str(store.resolve()),
                        "--game-url",
                        url,
                        "--output",
                        str(output.resolve()),
                    ]
                )
        payload = json.loads(stdout.getvalue())
        self.assertEqual(0, code, stderr.getvalue())
        self.assertEqual(before, after)
        self.assertEqual("not_requested", payload["publication"]["status"])
        self.assertFalse(
            payload["permissions"]["allow_derived_evidence_write"]
        )
        self.assertEqual(2, rejected)
        self.assertIn("explicit publication permission", rejected_stderr.getvalue())
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
