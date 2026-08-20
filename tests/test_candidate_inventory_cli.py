from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from probability_lab import cli


class CandidateInventoryCliTests(unittest.TestCase):
    def test_dry_run_is_default_and_cli_is_thin(self) -> None:
        result = Mock()
        result.to_mapping.return_value = {
            "mode": "dry-run-read-only",
            "permissions": {
                "fit_performed": False,
                "scoring_performed": False,
                "holdout_consumed": False,
            },
        }
        output = io.StringIO()
        with patch.object(
            cli,
            "build_cohort_game_candidate_inventory_from_file",
            return_value=result,
        ) as build, redirect_stdout(output):
            code = cli.main(
                [
                    "audit-chess-candidate-inventory",
                    "--manifest",
                    "/tmp/manifest.json",
                ]
            )
        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            write_output=False,
        )
        self.assertEqual("dry-run-read-only", json.loads(output.getvalue())["mode"])

    def test_write_requires_explicit_flag(self) -> None:
        result = Mock()
        result.to_mapping.return_value = {"mode": "canonical-inventory-publication"}
        with patch.object(
            cli,
            "build_cohort_game_candidate_inventory_from_file",
            return_value=result,
        ) as build, redirect_stdout(io.StringIO()):
            code = cli.main(
                [
                    "audit-chess-candidate-inventory",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--write",
                ]
            )
        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            write_output=True,
        )
