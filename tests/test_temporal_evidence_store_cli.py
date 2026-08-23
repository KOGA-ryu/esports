from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from probability_lab.cli import main


class TemporalEvidenceStoreCliTests(unittest.TestCase):
    def test_cli_is_compact_dry_by_default_and_forwards_explicit_write(self) -> None:
        manifest = Path("/private/cohort.json")
        output = Path("/private/temporal")
        base = {
            "result_id": "chess-cohort-temporal-evidence-store-result-v1:" + "a" * 64,
            "contract_version": "chess-cohort-temporal-evidence-store-result-v1",
            "file_byte_count": None,
            "file_sha256": None,
            "plan": {
                "plan_id": "chess-temporal-evidence-store-plan-v1:" + "b" * 64,
                "coverage": {"decision_count": 20_124},
                "store_id": "chess-temporal-evidence-store-v1:" + "c" * 64,
            },
            "publication_status": "not-requested",
            "write_requested": False,
        }
        for write in (False, True):
            payload = (
                {
                    **base,
                    "file_byte_count": 9_000_000,
                    "file_sha256": "d" * 64,
                    "publication_status": "verified-present",
                    "write_requested": True,
                }
                if write
                else base
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch(
                    "probability_lab.cli._materialize_cohort_temporal_evidence_store_mapping_from_file",
                    return_value=payload,
                ) as materialize,
                patch("probability_lab.cli.ChessComCollector") as collector,
                patch("probability_lab.cli.CompleteStockfishPerformanceEngine") as engine,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                arguments = [
                    "materialize-cohort-temporal-evidence-store",
                    str(manifest),
                    str(output),
                ]
                if write:
                    arguments.append("--write")
                code = main(arguments)
            self.assertEqual(0, code, stderr.getvalue())
            materialize.assert_called_once_with(
                manifest,
                output,
                write_output=write,
            )
            collector.assert_not_called()
            engine.assert_not_called()
            rendered = json.loads(stdout.getvalue())
            self.assertEqual(write, rendered["write_requested"])
            self.assertEqual(write, rendered["output_write_requested"])
            self.assertEqual(0, rendered["network_requests"])
            self.assertEqual(0, rendered["engine_processes_started"])
            self.assertNotIn(str(manifest), stdout.getvalue())
            self.assertNotIn(str(output), stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
