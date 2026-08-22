from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.selective_game_report_workflow import (
    SelectiveGameReportWorkflowRequest,
)
from test_selective_game_report_workflow import _request


def _arguments(
    request: SelectiveGameReportWorkflowRequest,
    *,
    engine_pgn: Path,
    clock_pgn: Path,
    output: Path,
) -> list[str]:
    return [
        "report-selective-chess-game-v2",
        "--performance-store",
        str(request.performance_store_path),
        "--performance-run-id",
        request.performance_run_id,
        "--game-id",
        request.source_game_id,
        "--classification-evidence-id",
        request.classification_evidence_id,
        "--engine-pgn",
        str(engine_pgn),
        "--engine-source-id",
        request.engine_source_batch.source_id,
        "--engine-max-games",
        str(request.engine_source_batch.selected_game_count),
        "--engine-game-offset",
        str(request.engine_source_batch.game_offset),
        "--screen-store",
        str(request.screen_store_path),
        "--screen-engine-contract-id",
        request.screen_engine_contract_id,
        "--screen-request-batch-size",
        str(request.screen_execution_policy.request_batch_size),
        "--screen-hash-mebibytes",
        str(request.screen_execution_policy.hash_mebibytes),
        "--screen-timeout-milliseconds",
        str(request.screen_execution_policy.timeout_milliseconds),
        "--deep-store",
        str(request.deep_store_path),
        "--deep-engine-contract-id",
        request.deep_engine_contract_id,
        "--clock-pgn",
        str(clock_pgn),
        "--clock-source-id",
        request.clock_batch.source_id,
        "--clock-max-games",
        str(request.clock_batch.selected_game_count),
        "--clock-game-offset",
        str(request.clock_batch.game_offset),
        "--output",
        str(output),
    ]


class SelectiveGameReportCliTests(unittest.TestCase):
    def _run(
        self,
        argv: list[str],
        request: SelectiveGameReportWorkflowRequest,
    ) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch(
            "probability_lab.cli.load_bundled_lichess_openings",
            return_value=request.opening_book,
        ), patch(
            "probability_lab.cli.load_bundled_engine_opening_prefix_index",
            return_value=request.opening_index,
        ), patch(
            "subprocess.Popen", side_effect=AssertionError("engine process")
        ), patch(
            "urllib.request.urlopen", side_effect=AssertionError("network request")
        ), redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_is_read_only_bounded_and_relocation_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _request(root)
            engine_one = root / "engine-one.pgn"
            engine_two = root / "engine-relocated.pgn"
            clock_one = root / "clock-one.pgn"
            clock_two = root / "clock-relocated.pgn"
            engine_one.write_bytes(request.engine_source_batch.raw_content)
            engine_two.write_bytes(request.engine_source_batch.raw_content)
            clock_one.write_bytes(request.clock_batch.raw_source_content)
            clock_two.write_bytes(request.clock_batch.raw_source_content)
            output = root / "report.json"
            first = _arguments(
                request,
                engine_pgn=engine_one,
                clock_pgn=clock_one,
                output=output,
            )
            second = _arguments(
                request,
                engine_pgn=engine_two,
                clock_pgn=clock_two,
                output=output,
            )
            before = sorted(item.name for item in root.iterdir())
            first_code, first_stdout, first_stderr = self._run(first, request)
            second_code, second_stdout, second_stderr = self._run(second, request)
            after = sorted(item.name for item in root.iterdir())

        self.assertEqual(0, first_code, first_stderr)
        self.assertEqual(0, second_code, second_stderr)
        self.assertEqual(before, after)
        self.assertNotIn(output.name, after)
        first_receipt = json.loads(first_stdout)
        second_receipt = json.loads(second_stdout)
        self.assertEqual("not-requested", first_receipt["publication"]["status"])
        self.assertFalse(first_receipt["publication"]["write_requested"])
        self.assertEqual(0, first_receipt["engine_processes"])
        self.assertEqual(0, first_receipt["network_requests"])
        self.assertFalse(first_receipt["database_writes"])
        self.assertEqual(
            first_receipt["canonical_report"],
            second_receipt["canonical_report"],
        )
        self.assertNotIn(str(engine_one), first_stdout)
        self.assertNotIn(str(clock_one), first_stdout)
        self.assertNotIn(str(request.performance_store_path), first_stdout)

    def test_explicit_write_reports_only_verified_presence_and_exact_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            output = root / "report.json"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output=output,
            )
            first_code, first_stdout, first_stderr = self._run(
                [*argv, "--write"], request
            )
            first_bytes = output.read_bytes()
            second_code, second_stdout, second_stderr = self._run(
                [*argv, "--write"], request
            )

            self.assertEqual(0, first_code, first_stderr)
            self.assertEqual(0, second_code, second_stderr)
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(first_bytes, output.read_bytes())
            for receipt in (json.loads(first_stdout), json.loads(second_stdout)):
                self.assertEqual(
                    "verified-present", receipt["publication"]["status"]
                )
                self.assertTrue(receipt["publication"]["write_requested"])
                self.assertNotIn("created", receipt["publication"])
                self.assertNotIn("reused", receipt["publication"])

            output.write_bytes(b"conflicting bytes\n")
            os.chmod(output, 0o600)
            conflict_code, _conflict_stdout, conflict_stderr = self._run(
                [*argv, "--write"], request
            )
            self.assertEqual(2, conflict_code)
            self.assertIn("conflicting", conflict_stderr)
            self.assertEqual(b"conflicting bytes\n", output.read_bytes())

    def test_symlinked_engine_input_is_rejected_before_workflow_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _request(root)
            direct_engine = root / "engine-direct.pgn"
            linked_engine = root / "engine-linked.pgn"
            clock_pgn = root / "clock.pgn"
            direct_engine.write_bytes(request.engine_source_batch.raw_content)
            linked_engine.symlink_to(direct_engine)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _arguments(
                request,
                engine_pgn=linked_engine,
                clock_pgn=clock_pgn,
                output=root / "report.json",
            )
            with patch(
                "probability_lab.cli."
                "_rebuild_selective_game_analysis_report_and_bytes_from_workflow",
                side_effect=AssertionError("workflow replay"),
            ):
                code, _stdout, stderr = self._run(argv, request)
        self.assertEqual(2, code)
        self.assertIn("canonical direct regular file", stderr)


if __name__ == "__main__":
    unittest.main()
