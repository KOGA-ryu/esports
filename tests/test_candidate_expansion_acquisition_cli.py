from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probability_lab import cli
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionPermissions,
)


class CandidateExpansionAcquisitionCliTests(unittest.TestCase):
    def test_dry_run_is_default_and_forwards_no_collector(self) -> None:
        result = SimpleNamespace(to_mapping=lambda: {"mode": "dry-run-read-only"})
        with (
            patch.object(
                cli,
                "execute_cohort_candidate_expansion_acquisition_from_file",
                return_value=result,
            ) as execute,
            patch.object(cli, "_print_json") as output,
        ):
            code = cli.main(
                [
                    "acquire-chess-candidate-expansion-sources",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--checkpoint-directory",
                    "/tmp/checkpoints",
                ]
            )

        self.assertEqual(0, code)
        execute.assert_called_once_with(
            Path("/tmp/manifest.json"),
            checkpoint_directory=Path("/tmp/checkpoints"),
            operator_store_bindings=None,
            permissions=CandidateExpansionAcquisitionPermissions(),
            collector_factory=None,
        )
        output.assert_called_once_with({"mode": "dry-run-read-only"})

    def test_explicit_policies_bindings_and_permissions_are_forwarded(self) -> None:
        result = SimpleNamespace(
            to_mapping=lambda: {
                "mode": "source-checkpoints-verified-after-explicit-request"
            }
        )
        binding_policy = object()
        acquisition_policy = object()
        bindings = {"player": Path("/tmp/player.sqlite3")}
        with (
            patch.object(
                cli,
                "load_candidate_expansion_source_binding_policy",
                return_value=binding_policy,
            ) as load_binding,
            patch.object(
                cli,
                "load_candidate_expansion_acquisition_policy",
                return_value=acquisition_policy,
            ) as load_acquisition,
            patch.object(
                cli,
                "load_candidate_expansion_store_destinations",
                return_value=bindings,
            ) as load_bindings,
            patch.object(
                cli,
                "execute_cohort_candidate_expansion_acquisition_from_file",
                return_value=result,
            ) as execute,
            patch.object(cli, "_print_json"),
        ):
            code = cli.main(
                [
                    "acquire-chess-candidate-expansion-sources",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--checkpoint-directory",
                    "/tmp/checkpoints",
                    "--store-bindings",
                    "/tmp/stores.json",
                    "--binding-policy",
                    "/tmp/binding-policy.json",
                    "--acquisition-policy",
                    "/tmp/acquisition-policy.json",
                    "--freeze-sources",
                    "--live-source",
                    "--contact",
                    "operator@example.com",
                ]
            )

        self.assertEqual(0, code)
        load_binding.assert_called_once_with(Path("/tmp/binding-policy.json"))
        load_acquisition.assert_called_once_with(
            Path("/tmp/acquisition-policy.json")
        )
        load_bindings.assert_called_once_with(Path("/tmp/stores.json"))
        args, kwargs = execute.call_args
        self.assertEqual((Path("/tmp/manifest.json"),), args)
        self.assertEqual(Path("/tmp/checkpoints"), kwargs["checkpoint_directory"])
        self.assertIs(binding_policy, kwargs["binding_policy"])
        self.assertIs(acquisition_policy, kwargs["acquisition_policy"])
        self.assertEqual(bindings, kwargs["operator_store_bindings"])
        self.assertEqual(
            CandidateExpansionAcquisitionPermissions(
                allow_source_writes=True,
                allow_network=True,
            ),
            kwargs["permissions"],
        )
        self.assertTrue(callable(kwargs["collector_factory"]))

    def test_live_source_without_checkpoint_write_permission_fails_closed(self) -> None:
        with patch.object(
            cli,
            "execute_cohort_candidate_expansion_acquisition_from_file",
        ) as execute:
            code = cli.main(
                [
                    "acquire-chess-candidate-expansion-sources",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--checkpoint-directory",
                    "/tmp/checkpoints",
                    "--live-source",
                ]
            )

        self.assertEqual(2, code)
        execute.assert_not_called()

    def test_relative_path_fails_before_loaders_or_workflow(self) -> None:
        with (
            patch.object(
                cli, "load_candidate_expansion_store_destinations"
            ) as load_bindings,
            patch.object(
                cli,
                "execute_cohort_candidate_expansion_acquisition_from_file",
            ) as execute,
        ):
            code = cli.main(
                [
                    "acquire-chess-candidate-expansion-sources",
                    "--manifest",
                    "manifest.json",
                    "--checkpoint-directory",
                    "/tmp/checkpoints",
                ]
            )

        self.assertEqual(2, code)
        load_bindings.assert_not_called()
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
