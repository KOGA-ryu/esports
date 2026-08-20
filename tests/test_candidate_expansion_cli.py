from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probability_lab import cli


class CandidateExpansionCliTests(unittest.TestCase):
    def test_dry_run_is_default_and_cli_is_thin(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {"mode": "dry-run-read-only"})
        with (
            patch.object(
                cli,
                "build_cohort_candidate_expansion_from_file",
                return_value=result,
            ) as build,
            patch.object(cli, "_print_json") as output,
        ):
            code = cli.main(
                [
                    "plan-chess-candidate-expansion",
                    "--manifest",
                    "/tmp/manifest.json",
                ]
            )
        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            policy_path=None,
            write_output=False,
        )
        output.assert_called_once_with({"mode": "dry-run-read-only"})

    def test_policy_and_write_require_explicit_flags(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {})
        with (
            patch.object(
                cli,
                "build_cohort_candidate_expansion_from_file",
                return_value=result,
            ) as build,
            patch.object(cli, "_print_json"),
        ):
            code = cli.main(
                [
                    "plan-chess-candidate-expansion",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--policy",
                    "/tmp/policy.json",
                    "--write",
                ]
            )
        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            policy_path=Path("/tmp/policy.json"),
            write_output=True,
        )


if __name__ == "__main__":
    unittest.main()
