from __future__ import annotations

import contextlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from probability_lab import cli


class CandidateMasterCliTests(unittest.TestCase):
    def test_required_inputs_emit_exact_master_bytes_and_no_write_option(self) -> None:
        manifest = Path("/tmp/master-manifest.json")
        spec = Path("/tmp/master-partition.json")
        checkpoints = Path("/tmp/master-checkpoints")
        raw = b'{"result_id":"chess-candidate-master-dry-run-v2:' + b"a" * 64 + b'"}\n'
        stdout = io.StringIO()
        with (
            patch.object(
                cli,
                "render_cohort_candidate_master_dry_run_from_files",
                return_value=raw,
            ) as render,
            contextlib.redirect_stdout(stdout),
        ):
            status = cli.main(
                [
                    "audit-chess-candidate-master",
                    "--manifest",
                    str(manifest),
                    "--partition-spec",
                    str(spec),
                    "--checkpoint-directory",
                    str(checkpoints),
                ]
            )
        self.assertEqual(0, status)
        self.assertEqual(raw.decode(), stdout.getvalue())
        render.assert_called_once_with(
            manifest,
            partition_spec_path=spec,
            checkpoint_directory=checkpoints,
            expansion_policy_path=None,
            binding_policy_path=None,
            acquisition_policy_path=None,
            operator_store_bindings_path=None,
        )
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(
                    [
                        "audit-chess-candidate-master",
                        "--manifest",
                        str(manifest),
                        "--partition-spec",
                        str(spec),
                        "--checkpoint-directory",
                        str(checkpoints),
                        "--write",
                    ]
                )

    def test_optional_strict_inputs_are_forwarded_without_execution_flags(self) -> None:
        paths = {
            name: Path(f"/tmp/master-{name}.json")
            for name in (
                "manifest",
                "partition",
                "expansion",
                "binding",
                "acquisition",
                "stores",
            )
        }
        with patch.object(
            cli,
            "render_cohort_candidate_master_dry_run_from_files",
            return_value=b"{}\n",
        ) as render:
            with contextlib.redirect_stdout(io.StringIO()):
                status = cli.main(
                    [
                        "audit-chess-candidate-master",
                        "--manifest",
                        str(paths["manifest"]),
                        "--partition-spec",
                        str(paths["partition"]),
                        "--checkpoint-directory",
                        "/tmp/master-checkpoints",
                        "--expansion-policy",
                        str(paths["expansion"]),
                        "--binding-policy",
                        str(paths["binding"]),
                        "--acquisition-policy",
                        str(paths["acquisition"]),
                        "--store-bindings",
                        str(paths["stores"]),
                    ]
                )
        self.assertEqual(0, status)
        render.assert_called_once_with(
            paths["manifest"],
            partition_spec_path=paths["partition"],
            checkpoint_directory=Path("/tmp/master-checkpoints"),
            expansion_policy_path=paths["expansion"],
            binding_policy_path=paths["binding"],
            acquisition_policy_path=paths["acquisition"],
            operator_store_bindings_path=paths["stores"],
        )

    def test_relative_paths_fail_before_master_replay(self) -> None:
        with patch.object(
            cli,
            "render_cohort_candidate_master_dry_run_from_files",
            side_effect=AssertionError("relative input must fail before replay"),
        ):
            for option in ("--manifest", "--partition-spec"):
                args = [
                    "audit-chess-candidate-master",
                    "--manifest",
                    "/tmp/manifest.json",
                    "--partition-spec",
                    "/tmp/partition.json",
                    "--checkpoint-directory",
                    "/tmp/master-checkpoints",
                ]
                args[args.index(option) + 1] = "relative.json"
                with self.subTest(option=option):
                    self.assertEqual(2, cli.main(args))

            args = [
                "audit-chess-candidate-master",
                "--manifest",
                "/tmp/manifest.json",
                "--partition-spec",
                "/tmp/partition.json",
                "--checkpoint-directory",
                "relative-checkpoints",
            ]
            self.assertEqual(2, cli.main(args))


if __name__ == "__main__":
    unittest.main()
