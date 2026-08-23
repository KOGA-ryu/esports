from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from test_clock_evidence import SIMPLE


class TemporalDecisionEvidenceCliTests(unittest.TestCase):
    def test_cli_is_compact_read_only_and_starts_no_engine_or_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "clock-source.pgn"
            source.write_bytes(SIMPLE)
            before = sorted(path.relative_to(root) for path in root.rglob("*"))
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch("probability_lab.cli.ChessComCollector") as collector,
                patch("probability_lab.cli.CompleteStockfishPerformanceEngine") as engine,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = main(
                    [
                        "analyze-chess-temporal-decisions",
                        str(source),
                        "--source-id",
                        "portable-temporal-cli-fixture",
                    ]
                )
            self.assertEqual(0, code, stderr.getvalue())
            self.assertEqual("", stderr.getvalue())
            self.assertEqual(before, sorted(path.relative_to(root) for path in root.rglob("*")))
            payload = json.loads(stdout.getvalue())
            self.assertEqual("read-only-raw-temporal-decision-evidence", payload["mode"])
            self.assertEqual(0, payload["output_file_writes"])
            self.assertEqual(6, payload["coverage"]["decision_count"])
            self.assertEqual("raw-evidence-only", payload["coverage"]["readiness_status"])
            self.assertFalse(payload["claim_boundary"]["production_forecast_eligible"])
            self.assertNotIn("games", payload)
            self.assertNotIn(str(root), stdout.getvalue())
            collector.assert_not_called()
            engine.assert_not_called()

    def test_cli_rejects_symlink_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "source.pgn"
            link = root / "link.pgn"
            source.write_bytes(SIMPLE)
            link.symlink_to(source)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = main(["analyze-chess-temporal-decisions", str(link)])
            self.assertEqual(2, code)
            self.assertIn("direct readable file", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
