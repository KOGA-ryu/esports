from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probability_lab import cli


class CandidateExpansionSourceBindingCliTests(unittest.TestCase):
    def test_dry_run_is_default_and_omitted_store_bindings_stay_unbound(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {"mode": "dry-run-read-only"})
        with (
            patch.object(
                cli,
                "build_cohort_candidate_expansion_source_binding_from_file",
                return_value=result,
            ) as build,
            patch.object(cli, "_print_json") as output,
        ):
            code = cli.main(
                [
                    "audit-chess-candidate-expansion-sources",
                    "--manifest",
                    "/tmp/manifest.json",
                ]
            )

        self.assertEqual(0, code)
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            operator_store_bindings=None,
            write_output=False,
        )
        output.assert_called_once_with({"mode": "dry-run-read-only"})

    def test_explicit_policy_store_bindings_and_write_are_forwarded(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {"mode": "canonical-plan-publication"})
        policy = object()
        bindings = {"player": Path("/tmp/player.sqlite3")}
        with (
            patch.object(
                cli,
                "load_candidate_expansion_source_binding_policy",
                return_value=policy,
            ) as load_policy,
            patch.object(
                cli,
                "load_candidate_expansion_operator_store_bindings",
                return_value=bindings,
            ) as load_bindings,
            patch.object(
                cli,
                "build_cohort_candidate_expansion_source_binding_from_file",
                return_value=result,
            ) as build,
            patch.object(cli, "_print_json"),
        ):
            code = cli.main(
                [
                    "audit-chess-candidate-expansion-sources",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--policy",
                    "/tmp/policy.json",
                    "--store-bindings",
                    "/tmp/bindings.json",
                    "--write",
                ]
            )

        self.assertEqual(0, code)
        load_policy.assert_called_once_with(Path("/tmp/policy.json"))
        load_bindings.assert_called_once_with(Path("/tmp/bindings.json"))
        build.assert_called_once_with(
            Path("/tmp/manifest.json"),
            binding_policy=policy,
            operator_store_bindings=bindings,
            write_output=True,
        )

    def test_relative_paths_fail_before_any_loader_or_workflow(self) -> None:
        with (
            patch.object(cli, "load_candidate_expansion_source_binding_policy") as load,
            patch.object(
                cli, "load_candidate_expansion_operator_store_bindings"
            ) as load_bindings,
            patch.object(
                cli, "build_cohort_candidate_expansion_source_binding_from_file"
            ) as build,
        ):
            code = cli.main(
                [
                    "audit-chess-candidate-expansion-sources",
                    "--manifest",
                    "manifest.json",
                    "--store-bindings",
                    "/tmp/bindings.json",
                ]
            )

        self.assertEqual(2, code)
        load.assert_not_called()
        load_bindings.assert_not_called()
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
