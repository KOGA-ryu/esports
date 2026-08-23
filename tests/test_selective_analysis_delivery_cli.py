from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from test_selective_analysis_batch_cli import _arguments
from test_selective_analysis_batch_workflow import _multi_run_request


def _delivery_arguments(
    request,
    *,
    engine_pgn: Path,
    clock_pgn: Path,
    output_directory: Path,
) -> list[str]:
    arguments = _arguments(
        request,
        engine_pgn=engine_pgn,
        clock_pgn=clock_pgn,
        report_directory=output_directory,
    )
    arguments[0] = "deliver-selective-chess-analysis-v1"
    index = arguments.index("--report-directory")
    arguments[index] = "--output-directory"
    return arguments


class SelectiveAnalysisDeliveryCliTests(unittest.TestCase):
    def _run(self, argv: list[str], request) -> tuple[int, str, str]:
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
            "urllib.request.urlopen",
            side_effect=AssertionError("network request"),
        ), redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_is_deterministic_path_private_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            output = root / "delivery"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            output.mkdir()
            argv = _delivery_arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output_directory=output,
            )
            before = sorted(item.name for item in output.iterdir())
            code, stdout, stderr = self._run(argv, request)
            second_code, second_stdout, second_stderr = self._run(argv, request)
            after = sorted(item.name for item in output.iterdir())

        self.assertEqual(0, code, stderr)
        self.assertEqual(0, second_code, second_stderr)
        self.assertEqual(stdout, second_stdout)
        self.assertEqual(before, after)
        mapping = json.loads(stdout)
        self.assertEqual("not-requested", mapping["publication"]["status"])
        self.assertFalse(mapping["publication"]["write_requested"])
        self.assertEqual(2, mapping["coverage"]["report_count"])
        self.assertNotIn(str(engine_pgn), stdout)
        self.assertNotIn(str(clock_pgn), stdout)
        self.assertNotIn(str(output), stdout)
        self.assertNotIn(str(request.performance_store_path), stdout)

    def test_explicit_write_publishes_reports_and_catalog_as_mode_0600(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            engine_pgn = root / "engine.pgn"
            clock_pgn = root / "clock.pgn"
            output = root / "delivery"
            engine_pgn.write_bytes(request.engine_source_batch.raw_content)
            clock_pgn.write_bytes(request.clock_batch.raw_source_content)
            output.mkdir()
            argv = _delivery_arguments(
                request,
                engine_pgn=engine_pgn,
                clock_pgn=clock_pgn,
                output_directory=output,
            )
            code, stdout, stderr = self._run([*argv, "--write"], request)
            mapping = json.loads(stdout)
            names = (
                *mapping["publication"]["report_file_names"],
                mapping["publication"]["catalog_file_name"],
            )
            first_bytes = {name: (output / name).read_bytes() for name in names}
            second_code, second_stdout, second_stderr = self._run(
                [*argv, "--write"],
                request,
            )

            self.assertEqual(0, code, stderr)
            self.assertEqual(0, second_code, second_stderr)
            self.assertEqual(stdout, second_stdout)
            self.assertEqual("verified-present", mapping["publication"]["status"])
            self.assertTrue(mapping["publication"]["write_requested"])
            self.assertEqual(3, len(names))
            for name in names:
                path = output / name
                self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
                self.assertEqual(first_bytes[name], path.read_bytes())


if __name__ == "__main__":
    unittest.main()
