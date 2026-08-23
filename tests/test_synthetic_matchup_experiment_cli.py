from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.matchup_experiment_seal import (
    render_prospective_matchup_experiment_seal_bytes,
)
from probability_lab.synthetic_matchup_experiment import (
    default_synthetic_matchup_simulation_policy,
    render_synthetic_matchup_simulation_policy_bytes,
)
from test_matchup_experiment_seal import _seal


class SyntheticMatchupExperimentCliTests(unittest.TestCase):
    def _inputs(self, root: Path):
        seal = _seal()
        policy = default_synthetic_matchup_simulation_policy(
            seal,
            seed_sha256=hashlib.sha256(b"cli-synthetic-seed").hexdigest(),
            development_game_count=40,
            evaluation_game_count=20,
        )
        seal_path = root / "seal.json"
        policy_path = root / "policy.json"
        seal_path.write_bytes(render_prospective_matchup_experiment_seal_bytes(seal))
        policy_path.write_bytes(render_synthetic_matchup_simulation_policy_bytes(policy))
        seal_path.chmod(0o600)
        policy_path.chmod(0o600)
        return seal_path, policy_path

    def test_cli_runs_only_synthetic_dry_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            seal_path, policy_path = self._inputs(root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch("probability_lab.cli.ChessComCollector") as collector,
                patch("probability_lab.cli.CompleteStockfishPerformanceEngine") as engine,
                patch("probability_lab.matchup_calibration.fit_matchup_calibration") as fit,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = main(
                    [
                        "simulate-chess-matchup-experiment-v1",
                        "--seal",
                        str(seal_path),
                        "--policy",
                        str(policy_path),
                    ]
                )
            self.assertEqual(0, code, stderr.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual("synthetic-dry-run", payload["mode"])
            self.assertEqual(60, payload["corpus"]["row_count"])
            self.assertTrue(
                payload["claim_boundary"]["result_is_synthetic_rehearsal_only"]
            )
            self.assertFalse(payload["claim_boundary"]["real_evidence_retained"])
            self.assertFalse(
                payload["claim_boundary"]["artifact_write_receipt_retained"]
            )
            collector.assert_not_called()
            engine.assert_not_called()
            fit.assert_not_called()
            self.assertEqual([policy_path, seal_path], sorted(root.iterdir()))
            self.assertNotIn(str(root), stdout.getvalue())

    def test_cli_rejects_nonprivate_policy_without_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            seal_path, policy_path = self._inputs(root)
            policy_path.chmod(0o644)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = main(
                    [
                        "simulate-chess-matchup-experiment-v1",
                        "--seal",
                        str(seal_path),
                        "--policy",
                        str(policy_path),
                    ]
                )
            self.assertEqual(2, code)
            self.assertIn("direct private file", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
