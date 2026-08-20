from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probability_lab import cli


class CandidatePartitionCliTests(unittest.TestCase):
    def test_spec_is_required_and_dry_run_is_default(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {"mode": "dry-run-read-only"})
        with (
            patch.object(
                cli,
                "build_cohort_candidate_partition_from_file",
                return_value=result,
            ) as build,
            patch.object(cli, "_print_json") as output,
        ):
            code = cli.main(
                [
                    "audit-chess-candidate-partition",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--spec",
                    "/tmp/partition-spec.json",
                ]
            )

        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            spec_path=Path("/tmp/partition-spec.json"),
            write_output=False,
        )
        output.assert_called_once_with({"mode": "dry-run-read-only"})

    def test_write_is_explicit(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {})
        with (
            patch.object(
                cli,
                "build_cohort_candidate_partition_from_file",
                return_value=result,
            ) as build,
            patch.object(cli, "_print_json"),
        ):
            code = cli.main(
                [
                    "audit-chess-candidate-partition",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--spec",
                    "/tmp/partition-spec.json",
                    "--write",
                ]
            )

        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            spec_path=Path("/tmp/partition-spec.json"),
            write_output=True,
        )

    def test_relative_spec_fails_before_workflow(self) -> None:
        with patch.object(cli, "build_cohort_candidate_partition_from_file") as build:
            code = cli.main(
                [
                    "audit-chess-candidate-partition",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--spec",
                    "partition-spec.json",
                ]
            )

        self.assertEqual(2, code)
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
