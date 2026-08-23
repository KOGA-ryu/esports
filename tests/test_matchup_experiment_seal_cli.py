from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.matchup_experiment_seal import (
    canonical_matchup_experiment_seal_filename,
    render_prospective_matchup_experiment_seal_bytes,
)
from test_matchup_experiment_seal import _seal


class MatchupExperimentSealCliTests(unittest.TestCase):
    def _spec(self, root: Path):
        seal = _seal()
        path = root / "prospective-seal-spec.json"
        path.write_bytes(render_prospective_matchup_experiment_seal_bytes(seal))
        path.chmod(0o600)
        return seal, path

    def test_dry_run_is_default_and_invokes_no_execution_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spec_root = root / "spec"
            output_root = root / "output"
            spec_root.mkdir()
            output_root.mkdir()
            seal, spec = self._spec(spec_root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch("probability_lab.cli.ChessComCollector") as collector,
                patch("probability_lab.cli.CompleteStockfishPerformanceEngine") as engine,
                patch(
                    "probability_lab.matchup_experiment_seal._write_direct_canonical_bytes"
                ) as writer,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = main(
                    [
                        "seal-chess-matchup-experiment-v1",
                        "--spec",
                        str(spec),
                        "--output-directory",
                        str(output_root),
                    ]
                )

            self.assertEqual(0, code, stderr.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual("dry-run-read-only", payload["mode"])
            self.assertEqual("not-requested", payload["output"]["status"])
            self.assertEqual(seal.seal_id, payload["seal"]["seal_id"])
            self.assertFalse(
                payload["workflow_claim_boundary"]["fit_artifact_retained"]
            )
            self.assertFalse(
                payload["workflow_claim_boundary"]["matchup_score_retained"]
            )
            self.assertFalse(
                payload["workflow_claim_boundary"][
                    "network_execution_receipt_retained"
                ]
            )
            collector.assert_not_called()
            engine.assert_not_called()
            writer.assert_not_called()
            self.assertEqual([], list(output_root.iterdir()))
            self.assertNotIn(str(root), stdout.getvalue())

    def test_explicit_write_publishes_only_exact_seal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spec_root = root / "spec"
            output_root = root / "output"
            spec_root.mkdir()
            output_root.mkdir()
            seal, spec = self._spec(spec_root)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "seal-chess-matchup-experiment-v1",
                        "--spec",
                        str(spec),
                        "--output-directory",
                        str(output_root),
                        "--write",
                    ]
                )
            self.assertEqual(0, code)
            payload = json.loads(stdout.getvalue())
            self.assertEqual("verified-publication", payload["mode"])
            self.assertEqual("verified-present", payload["output"]["status"])
            path = output_root / canonical_matchup_experiment_seal_filename(seal)
            self.assertEqual(
                render_prospective_matchup_experiment_seal_bytes(seal),
                path.read_bytes(),
            )
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
            self.assertEqual([path], list(output_root.iterdir()))

    def test_spec_must_be_direct_private_canonical_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output_root = root / "output"
            output_root.mkdir()
            _seal_value, spec = self._spec(root)
            spec.chmod(0o644)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = main(
                    [
                        "seal-chess-matchup-experiment-v1",
                        "--spec",
                        str(spec),
                        "--output-directory",
                        str(output_root),
                    ]
                )
            self.assertEqual(2, code)
            self.assertIn("direct private file", stderr.getvalue())
            self.assertEqual([], list(output_root.iterdir()))


if __name__ == "__main__":
    unittest.main()
