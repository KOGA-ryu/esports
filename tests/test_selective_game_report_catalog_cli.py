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
    SelectiveAnalysisMultiRunWorkflowRequest,
)
from test_selective_analysis_batch_cli import _arguments
from test_selective_analysis_batch_workflow import _multi_run_request


def _catalog_arguments(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    *,
    engine_pgn: Path,
    clock_pgn: Path,
    output: Path,
) -> list[str]:
    arguments = _arguments(
        request,
        engine_pgn=engine_pgn,
        clock_pgn=clock_pgn,
        report_directory=output.parent,
    )
    arguments[0] = "catalog-selective-chess-reports-v1"
    index = arguments.index("--report-directory")
    arguments[index : index + 2] = ["--output", str(output)]
    return arguments


class SelectiveGameReportCatalogCliTests(unittest.TestCase):
    def _run(
        self,
        argv: list[str],
        request: SelectiveAnalysisMultiRunWorkflowRequest,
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

    def test_dry_run_is_deterministic_private_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            reversed_request = replace(
                request,
                performance_run_ids=tuple(reversed(request.performance_run_ids)),
            )
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            output = root / "catalog.json"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _catalog_arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output=output,
            )
            reversed_argv = _catalog_arguments(
                reversed_request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output=output,
            )
            before = sorted(item.name for item in root.iterdir())
            code, stdout, stderr = self._run(argv, request)
            reversed_code, reversed_stdout, reversed_stderr = self._run(
                reversed_argv, reversed_request
            )
            after = sorted(item.name for item in root.iterdir())

        self.assertEqual(0, code, stderr)
        self.assertEqual(0, reversed_code, reversed_stderr)
        self.assertEqual(stdout, reversed_stdout)
        self.assertEqual(before, after)
        receipt = json.loads(stdout)
        self.assertEqual("not-requested", receipt["publication"]["status"])
        self.assertFalse(receipt["publication"]["write_requested"])
        self.assertEqual(2, receipt["replayed_audit"]["coverage"]["report_count"])
        self.assertTrue(
            receipt["canonical_catalog"]["catalog_id"].startswith(
                "chess-selective-game-report-catalog-v1:"
            )
        )
        self.assertEqual(0, receipt["engine_processes"])
        self.assertEqual(0, receipt["network_requests"])
        self.assertFalse(receipt["database_writes"])
        self.assertNotIn(str(engine_pgn), stdout)
        self.assertNotIn(str(clock_pgn), stdout)
        self.assertNotIn(str(request.performance_store_path), stdout)

    def test_write_is_mode_0600_exact_reuse_and_conflict_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            output = root / "catalog.json"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            argv = _catalog_arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output=output,
            )
            first_code, first_stdout, first_stderr = self._run(
                [*argv, "--write"], request
            )
            original = output.read_bytes()
            second_code, second_stdout, second_stderr = self._run(
                [*argv, "--write"], request
            )

            self.assertEqual(0, first_code, first_stderr)
            self.assertEqual(0, second_code, second_stderr)
            self.assertEqual(original, output.read_bytes())
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            for stdout in (first_stdout, second_stdout):
                publication = json.loads(stdout)["publication"]
                self.assertEqual("verified-present", publication["status"])
                self.assertTrue(publication["write_requested"])
                self.assertNotIn("created", publication)
                self.assertNotIn("reused", publication)

            output.write_bytes(b"conflicting bytes\n")
            os.chmod(output, 0o600)
            code, _stdout, stderr = self._run([*argv, "--write"], request)
            self.assertEqual(2, code)
            self.assertIn("publication", stderr)
            self.assertEqual(b"conflicting bytes\n", output.read_bytes())

    def test_symlinked_output_parent_is_rejected_before_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            direct = root / "direct"
            linked = root / "linked"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            direct.mkdir()
            linked.symlink_to(direct, target_is_directory=True)
            argv = _catalog_arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output=linked / "catalog.json",
            )
            with patch(
                "probability_lab.cli._build_selective_game_report_catalog_and_bytes",
                side_effect=AssertionError("catalog replay"),
            ):
                code, _stdout, stderr = self._run(argv, request)

        self.assertEqual(2, code)
        self.assertIn("canonical and direct", stderr)


if __name__ == "__main__":
    unittest.main()
