from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisBatchWorkflowRequest,
    SelectiveAnalysisMultiRunWorkflowRequest,
)
from test_selective_analysis_batch_workflow import _batch_request, _multi_run_request


def _arguments(
    request: SelectiveAnalysisBatchWorkflowRequest
    | SelectiveAnalysisMultiRunWorkflowRequest,
    *,
    engine_pgn: Path,
    clock_pgn: Path,
    report_directory: Path,
) -> list[str]:
    run_ids = (
        (request.performance_run_id,)
        if type(request) is SelectiveAnalysisBatchWorkflowRequest
        else request.performance_run_ids
    )
    arguments = [
        "report-selective-chess-batch-v2",
        "--performance-store",
        str(request.performance_store_path),
    ]
    for run_id in run_ids:
        arguments.extend(("--performance-run-id", run_id))
    arguments.extend(
        [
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
        "--report-directory",
        str(report_directory),
        ]
    )
    return arguments


class SelectiveAnalysisBatchCliTests(unittest.TestCase):
    def _run(
        self,
        argv: list[str],
        request: SelectiveAnalysisBatchWorkflowRequest
        | SelectiveAnalysisMultiRunWorkflowRequest,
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

    def test_repeated_run_pins_share_one_deterministic_dry_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            reversed_request = replace(
                request,
                performance_run_ids=tuple(reversed(request.performance_run_ids)),
            )
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            before = sorted(item.name for item in root.iterdir())
            code, stdout, stderr = self._run(
                _arguments(
                    request,
                    engine_pgn=engine_pgn,
                    clock_pgn=clock_pgn,
                    report_directory=root,
                ),
                request,
            )
            reversed_code, reversed_stdout, reversed_stderr = self._run(
                _arguments(
                    reversed_request,
                    engine_pgn=engine_pgn,
                    clock_pgn=clock_pgn,
                    report_directory=root,
                ),
                reversed_request,
            )
            after = sorted(item.name for item in root.iterdir())

        self.assertEqual(0, code, stderr)
        self.assertEqual(0, reversed_code, reversed_stderr)
        self.assertEqual(stdout, reversed_stdout)
        self.assertEqual(before, after)
        receipt = json.loads(stdout)
        self.assertEqual(
            list(sorted(request.performance_run_ids)),
            receipt["performance_run_ids"],
        )
        self.assertEqual(2, receipt["audit"]["coverage"]["performance_run_count"])
        self.assertEqual(2, receipt["audit"]["coverage"]["report_count"])
        self.assertEqual({}, receipt["audit"]["coverage"]["exclusion_counts"])
        self.assertEqual(2, len(receipt["publication"]["file_names"]))
        self.assertEqual("not-requested", receipt["publication"]["status"])
        self.assertFalse(receipt["publication"]["write_requested"])
        self.assertNotIn(str(engine_pgn), stdout)
        self.assertNotIn(str(clock_pgn), stdout)
        self.assertNotIn(str(request.performance_store_path), stdout)

    def test_duplicate_run_pin_is_rejected_before_batch_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _batch_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                report_directory=root,
            )
            argv.extend(("--performance-run-id", request.performance_run_id))
            with patch(
                "probability_lab.cli._resolve_selective_analysis_multi_run_workflow",
                side_effect=AssertionError("batch replay"),
            ):
                code, _stdout, stderr = self._run(argv, request)

        self.assertEqual(2, code)
        self.assertIn("bounded unique tuple", stderr)

    def test_dry_run_writes_nothing_and_reports_honest_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _batch_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                report_directory=root,
            )
            before = sorted(item.name for item in root.iterdir())
            code, stdout, stderr = self._run(argv, request)
            after = sorted(item.name for item in root.iterdir())

        self.assertEqual(0, code, stderr)
        self.assertEqual(before, after)
        receipt = json.loads(stdout)
        self.assertEqual("not-requested", receipt["publication"]["status"])
        self.assertFalse(receipt["publication"]["write_requested"])
        self.assertEqual(1, receipt["audit"]["coverage"]["report_count"])
        self.assertEqual(0, receipt["engine_processes"])
        self.assertEqual(0, receipt["network_requests"])
        self.assertFalse(receipt["database_writes"])
        self.assertFalse(
            receipt["audit"]["claim_boundary"][
                "batch_receipt_is_durable_evidence"
            ]
        )
        self.assertNotIn(str(engine_pgn), stdout)
        self.assertNotIn(str(clock_pgn), stdout)
        self.assertNotIn(str(request.performance_store_path), stdout)

    def test_write_is_mode_0600_exact_reuse_and_conflict_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _batch_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                report_directory=root,
            )
            first_code, first_stdout, first_stderr = self._run(
                [*argv, "--write"], request
            )
            first_receipt = json.loads(first_stdout)
            output = root / first_receipt["publication"]["file_names"][0]
            original = output.read_bytes()
            second_code, second_stdout, second_stderr = self._run(
                [*argv, "--write"], request
            )

            self.assertEqual(0, first_code, first_stderr)
            self.assertEqual(0, second_code, second_stderr)
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(original, output.read_bytes())
            for receipt in (first_receipt, json.loads(second_stdout)):
                self.assertEqual(
                    "verified-present", receipt["publication"]["status"]
                )
                self.assertTrue(receipt["publication"]["write_requested"])
                self.assertNotIn("created", receipt["publication"])
                self.assertNotIn("reused", receipt["publication"])

            output.write_bytes(b"conflicting bytes\n")
            os.chmod(output, 0o600)
            conflict_code, _stdout, conflict_stderr = self._run(
                [*argv, "--write"], request
            )
            self.assertEqual(2, conflict_code)
            self.assertIn("differs", conflict_stderr)
            self.assertEqual(b"conflicting bytes\n", output.read_bytes())

    def test_symlinked_report_directory_is_rejected_before_batch_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _batch_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            direct = root / "direct-reports"
            linked = root / "linked-reports"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            direct.mkdir()
            linked.symlink_to(direct, target_is_directory=True)
            argv = _arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                report_directory=linked,
            )
            with patch(
                "probability_lab.cli._resolve_selective_analysis_multi_run_workflow",
                side_effect=AssertionError("batch replay"),
            ):
                code, _stdout, stderr = self._run(argv, request)

        self.assertEqual(2, code)
        self.assertIn("canonical direct directory", stderr)


if __name__ == "__main__":
    unittest.main()
