from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from probability_lab.cli import main


class TemporalFeatureReadinessCliTests(unittest.TestCase):
    def test_cli_is_thin_read_only_path_private_and_starts_no_external_work(self) -> None:
        manifest = Path("/private/cohort.json")
        work = Path("/private/readiness-work")
        mapping = {
            "audit_id": "chess-temporal-feature-readiness-audit-v1:" + "a" * 64,
            "blockers": ["effective_sample_size_not_estimated"],
            "claim_boundary": {
                "feature_rows_constructed": False,
                "fit_unlock": False,
                "game_outcomes_read": False,
            },
            "concentration": {"unique_player_count": 79},
            "contract_version": "chess-temporal-feature-readiness-audit-v1",
            "coverage": {
                "complete_clock_triplet_count": 20_123,
                "control_coverages": [],
                "decision_count": 20_124,
                "elapsed_missing_count": 1,
                "elapsed_observed_count": 20_123,
                "game_count": 228,
                "lineage_count": 229,
                "target_side_count": 456,
            },
            "chronology": {
                "operational_seen_prior_target_side_count": 0,
                "retrospective_seen_prior_target_side_count": 300,
            },
            "policy": {
                "policy_id": "chess-temporal-feature-readiness-policy-v1:"
                + "b" * 64,
            },
            "source_store": {
                "store_id": "chess-temporal-evidence-store-v1:" + "c" * 64,
            },
        }
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch(
                "probability_lab.cli._build_cohort_temporal_feature_readiness_projection_from_file",
                return_value=mapping,
            ) as build,
            patch("probability_lab.cli.ChessComCollector") as collector,
            patch("probability_lab.cli.CompleteStockfishPerformanceEngine") as engine,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(
                [
                    "audit-cohort-temporal-feature-readiness",
                    str(manifest),
                    str(work),
                ]
            )
        self.assertEqual(0, code, stderr.getvalue())
        self.assertEqual("", stderr.getvalue())
        build.assert_called_once_with(manifest, work)
        collector.assert_not_called()
        engine.assert_not_called()
        payload = json.loads(stdout.getvalue())
        self.assertEqual("read-only-temporal-feature-readiness", payload["mode"])
        self.assertEqual(0, payload["output_file_writes"])
        self.assertEqual(0, payload["network_requests"])
        self.assertEqual(0, payload["engine_processes_started"])
        self.assertFalse(payload["claim_boundary"]["feature_rows_constructed"])
        self.assertNotIn(str(manifest), stdout.getvalue())
        self.assertNotIn(str(work), stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
