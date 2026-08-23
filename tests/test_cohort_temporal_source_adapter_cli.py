from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from probability_lab.cli import main


class CohortTemporalSourceAdapterCliTests(unittest.TestCase):
    def test_cli_is_a_thin_compact_read_only_wrapper(self) -> None:
        manifest = Path("/tmp/private-cohort-manifest.json")
        mapping = {
            "adapter_id": "chess-cohort-temporal-source-adapter-v1:" + "a" * 64,
            "claim_boundary": {
                "game_labels_projected": False,
                "move_quality_values_projected": False,
                "network_requests": 0,
            },
            "coverage": {
                "acquisition_lineage_count": 229,
                "canonical_game_count": 228,
                "decision_count": 20_124,
                "readiness_status": "authenticated-descriptive-evidence-only",
            },
            "manifest_id": "chess-cohort-manifest-v1:" + "b" * 64,
            "policy": {
                "policy_id": "chess-temporal-source-adapter-policy-v1:" + "c" * 64,
            },
            "source_inventory_id": "chess-game-candidate-inventory-v1:" + "d" * 64,
        }
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch(
                "probability_lab.cli._build_cohort_temporal_source_audit_projection_from_file",
                return_value={
                    **mapping,
                    "policy_id": mapping["policy"]["policy_id"],
                },
            ) as build,
            patch("probability_lab.cli.ChessComCollector") as collector,
            patch("probability_lab.cli.CompleteStockfishPerformanceEngine") as engine,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(["audit-cohort-temporal-sources", str(manifest)])

        self.assertEqual(0, code, stderr.getvalue())
        self.assertEqual("", stderr.getvalue())
        build.assert_called_once_with(manifest)
        collector.assert_not_called()
        engine.assert_not_called()
        payload = json.loads(stdout.getvalue())
        self.assertEqual(
            "strict-read-only-authenticated-temporal-source-audit",
            payload["mode"],
        )
        self.assertEqual(0, payload["output_file_writes"])
        self.assertEqual(228, payload["coverage"]["canonical_game_count"])
        self.assertNotIn("games", payload)
        self.assertNotIn("lineages", payload)
        self.assertNotIn(str(manifest), stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
