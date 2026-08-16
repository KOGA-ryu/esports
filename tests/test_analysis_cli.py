from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import (
    USERNAME,
    create_legal_performance_run,
    opening_book_for_moves,
    tree_snapshot,
)
from probability_lab.cli import build_parser, main
from probability_lab.performance_replay import read_persisted_performance_runs


class AnalysisCliTests(unittest.TestCase):
    def _invoke(self, arguments: list[str]) -> tuple[int, dict[str, object], str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        payload = json.loads(stdout.getvalue()) if stdout.getvalue() else {}
        return code, payload, stderr.getvalue()

    def test_profile_rated_partition_flags_are_explicit(self) -> None:
        parser = build_parser()
        common = [
            "profile-chess-analysis",
            "player",
            "--store",
            "/tmp/example.sqlite3",
            "--run-id",
            "run",
            "--engine-config",
            "config",
        ]
        self.assertTrue(parser.parse_args([*common, "--rated"]).expected_rated)
        self.assertFalse(parser.parse_args([*common, "--unrated"]).expected_rated)

    def test_annotated_replay_dry_plan_and_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "lab.sqlite3"
            output = (root / "annotated-game.json").resolve()
            run_id, _ = create_legal_performance_run(database)
            persisted = read_persisted_performance_runs(
                database, run_ids=(run_id,)
            )[0]
            game_id = persisted.games[0].game.source_game_id
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            common = [
                "annotate-chess-game",
                "--store",
                str(database),
                "--run-id",
                run_id,
                "--game-id",
                game_id,
                "--output",
                str(output),
                "--max-games",
                "2",
                "--max-positions",
                "20",
                "--max-transitions",
                "20",
            ]
            before = tree_snapshot(root)
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                dry_code, dry, dry_error = self._invoke(common)
            self.assertEqual(0, dry_code)
            self.assertEqual("", dry_error)
            self.assertEqual(before, tree_snapshot(root))
            self.assertFalse(output.exists())
            self.assertEqual(
                "dry-run-read-only-annotated-game-replay", dry["mode"]
            )
            self.assertEqual(game_id, dry["game_id"])
            self.assertEqual(run_id, dry["run_id"])
            self.assertTrue(dry["would_create_output"])
            self.assertFalse(dry["output_created"])
            self.assertFalse(dry["database_writes"])
            self.assertFalse(dry["engine_process_started"])
            self.assertEqual(0, dry["source_network_requests"])

            database_before = database.read_bytes()
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                write_code, written, write_error = self._invoke([*common, "--write"])
            self.assertEqual(0, write_code)
            self.assertEqual("", write_error)
            self.assertEqual(database_before, database.read_bytes())
            self.assertTrue(output.is_file())
            self.assertEqual(
                "atomic-annotated-game-replay", written["mode"]
            )
            self.assertTrue(written["output_created"])
            self.assertFalse(written["database_writes"])
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(written["replay_id"], artifact["replay_id"])

            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                repeat_code, repeat, repeat_error = self._invoke([*common, "--write"])
            self.assertEqual(2, repeat_code)
            self.assertEqual({}, repeat)
            self.assertIn("output already exists", repeat_error)
            self.assertEqual(database_before, database.read_bytes())

    def test_dry_plan_is_read_only_and_write_replay_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(database)
            persisted = read_persisted_performance_runs(
                database, run_ids=(run_id,)
            )[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            common = [
                "derive-chess-analysis",
                "--store",
                str(database),
                "--run-id",
                run_id,
                "--max-games",
                "2",
                "--max-positions",
                "20",
                "--max-transitions",
                "20",
            ]
            before = tree_snapshot(root)
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                dry_code, dry, dry_error = self._invoke(common)
            self.assertEqual(0, dry_code)
            self.assertEqual("", dry_error)
            self.assertEqual(before, tree_snapshot(root))
            self.assertEqual("dry-run-read-only-derived-chess-analysis", dry["mode"])
            self.assertFalse(dry["store_writes"])
            self.assertFalse(dry["engine_process_started"])
            self.assertEqual(0, dry["source_network_requests"])
            self.assertEqual(1, dry["game_count"])

            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                first_code, first, first_error = self._invoke([*common, "--write"])
                second_code, second, second_error = self._invoke([*common, "--write"])
            self.assertEqual((0, 0), (first_code, second_code))
            self.assertEqual(("", ""), (first_error, second_error))
            self.assertEqual((1, 0, 0), (
                first["inserted_games"],
                first["existing_games"],
                first["error_games"],
            ))
            self.assertEqual((0, 1, 0), (
                second["inserted_games"],
                second["existing_games"],
                second["error_games"],
            ))
            self.assertTrue(first["store_writes"])
            self.assertFalse(first["engine_process_started"])
            self.assertEqual(0, first["source_network_requests"])

            before_report = tree_snapshot(root)
            report_code, report, report_error = self._invoke(
                [
                    "describe-chess-analysis",
                    USERNAME,
                    "--store",
                    str(database),
                    "--run-id",
                    run_id,
                    "--opening-corpus-id",
                    book.corpus_id,
                    "--minimum-group-games",
                    "1",
                    "--minimum-group-moves",
                    "1",
                ]
            )
            self.assertEqual(0, report_code)
            self.assertEqual("", report_error)
            self.assertEqual(before_report, tree_snapshot(root))
            self.assertEqual("read-only-descriptive-chess-analysis", report["mode"])
            self.assertEqual(1, report["overall"]["game_count"])
            self.assertFalse(report["database_writes"])
            self.assertFalse(report["engine_process_started"])
            self.assertEqual(0, report["source_network_requests"])
            self.assertTrue(str(report["report_id"]).startswith("descriptive-analysis-report-v1:"))

            before_profile = tree_snapshot(root)
            profile_arguments = [
                "profile-chess-analysis",
                USERNAME,
                "--store",
                str(database),
                "--run-id",
                run_id,
                "--engine-config",
                persisted.engine.config_id,
                "--opening-corpus-id",
                book.corpus_id,
                "--rated",
                "--max-runs",
                "1",
                "--max-games",
                "2",
                "--max-moves",
                "20",
                "--max-positions",
                "20",
                "--max-opening-rows",
                "20",
                "--max-groups",
                "20",
            ]
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                profile_code, profile, profile_error = self._invoke(
                    profile_arguments
                )
            self.assertEqual(0, profile_code)
            self.assertEqual("", profile_error)
            self.assertEqual(before_profile, tree_snapshot(root))
            self.assertEqual(
                "read-only-player-profile-observations", profile["mode"]
            )
            self.assertEqual(1, profile["observation_count"])
            self.assertEqual(52, profile["measurement_cell_count"])
            self.assertTrue(profile["expected_rated"])
            self.assertEqual(persisted.engine.config_id, profile["engine_config_id"])
            self.assertFalse(profile["database_writes"])
            self.assertFalse(profile["engine_process_started"])
            self.assertEqual(0, profile["source_network_requests"])
            self.assertTrue(
                str(profile["batch_id"]).startswith("profile-observation-batch-v1:")
            )

            explicit_empty = list(profile_arguments)
            explicit_empty[explicit_empty.index(book.corpus_id)] = ""
            with patch(
                "probability_lab.cli.load_bundled_lichess_openings",
                return_value=book,
            ):
                empty_code, empty_payload, empty_error = self._invoke(explicit_empty)
            self.assertEqual(2, empty_code)
            self.assertEqual({}, empty_payload)
            self.assertIn("opening_corpus_id is malformed", empty_error)
            self.assertEqual(before_profile, tree_snapshot(root))


if __name__ == "__main__":
    unittest.main()
