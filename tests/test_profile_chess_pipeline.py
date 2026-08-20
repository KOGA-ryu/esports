from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).parents[1] / "tools" / "profile_chess_pipeline.py"
SPEC = importlib.util.spec_from_file_location("profile_chess_pipeline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
profile = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = profile
SPEC.loader.exec_module(profile)


class ProfileChessPipelineTests(unittest.TestCase):
    def _request(self, root: Path, **overrides: object) -> object:
        values: dict[str, object] = {
            "mode": "cprofile",
            "output_directory": root / "profile-output",
            "manifest_path": root / "manifest.json",
            "execute": False,
            "create_output_directory": False,
            "smoke": False,
            "timeout_seconds": 12,
            "tool_directory": root / "tools-bin",
        }
        values.update(overrides)
        return profile.ProfileRequest(**values)

    def _manifest(self, root: Path) -> Path:
        manifest = root / "manifest.json"
        manifest.write_text("{}\n", encoding="utf-8")
        return manifest

    def test_dry_plan_has_no_subprocess_or_writes_and_redacts_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            request = self._request(root, manifest_path=manifest)
            with patch.object(profile.subprocess, "run") as run:
                plan = profile.build_profile_plan(request)
            self.assertFalse(run.called)
            self.assertFalse(request.output_directory.exists())
            public = plan.to_public_mapping()
            self.assertNotIn(str(manifest), str(public))
            self.assertNotIn(str(request.output_directory), str(public))
            self.assertEqual("cprofile", public["mode"])
            self.assertIn("-m", plan.command)
            self.assertIn("probability_lab", plan.command)

    def test_fixed_commands_never_accept_shell_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            malicious_name = root / "manifest; echo injected.json"
            manifest.rename(malicious_name)
            request = self._request(root, manifest_path=malicious_name)
            plan = profile.build_profile_plan(request)
            self.assertIn(str(malicious_name), plan.command)
            self.assertNotIn("--write", plan.command)
            self.assertNotIn("acquire", " ".join(plan.command))
            self.assertNotIn("stockfish", " ".join(plan.command))
            self.assertEqual("audit-chess-candidate-expansion-sources", plan.command[-3])

    def test_external_mode_command_construction_is_literal_argv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            executable = root / "py-spy"
            executable.write_text("", encoding="utf-8")
            executable.chmod(0o700)
            request = self._request(root, mode="py-spy", manifest_path=manifest)
            with patch.object(profile, "_find_executable", return_value=executable):
                plan = profile.build_profile_plan(request)
            self.assertEqual(str(executable), plan.command[0])
            self.assertEqual("record", plan.command[1])
            self.assertEqual("100", plan.command[plan.command.index("--rate") + 1])
            self.assertIn("--", plan.command)
            self.assertEqual("audit-chess-candidate-expansion-sources", plan.command[-3])

    def test_scalene_v2_command_uses_run_subcommand_and_python_delimiter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            executable = root / "scalene"
            executable.write_text("", encoding="utf-8")
            executable.chmod(0o700)
            request = self._request(root, mode="scalene", manifest_path=manifest)
            with patch.object(profile, "_find_executable", return_value=executable):
                plan = profile.build_profile_plan(request)
            self.assertEqual((str(executable), "run", "--outfile"), plan.command[:3])
            self.assertIn("---", plan.command)
            self.assertEqual(sys.executable, plan.command[4])
            self.assertEqual("audit-chess-candidate-expansion-sources", plan.command[-3])

    def test_smoke_cprofile_creates_private_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "profile-output"
            request = self._request(
                root,
                manifest_path=None,
                output_directory=output,
                smoke=True,
                execute=True,
                create_output_directory=True,
            )
            result = profile.execute_profile(request)
            artifact = Path(result["artifact"])
            self.assertTrue(artifact.is_file())
            self.assertEqual(0o600, stat.S_IMODE(artifact.stat().st_mode))
            self.assertEqual(0o700, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(0o700, stat.S_IMODE(artifact.parent.stat().st_mode))

    def test_relative_or_symlink_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            with self.assertRaisesRegex(profile.ProfilePlanError, "absolute"):
                profile.build_profile_plan(
                    self._request(root, manifest_path=Path("manifest.json"))
                )
            linked = root / "linked-manifest.json"
            linked.symlink_to(manifest)
            with self.assertRaisesRegex(profile.ProfilePlanError, "symlink"):
                profile.build_profile_plan(self._request(root, manifest_path=linked))

    def test_existing_output_root_requires_mode_0700_before_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "profile-output"
            output.mkdir(mode=0o755)
            output.chmod(0o755)
            request = self._request(
                root,
                manifest_path=None,
                output_directory=output,
                smoke=True,
                execute=True,
            )
            with self.assertRaisesRegex(profile.ProfilePlanError, "mode 0700"):
                profile.execute_profile(request)

    def test_timeout_and_unsupported_or_missing_tools_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            with self.assertRaisesRegex(profile.ProfilePlanError, "between"):
                profile.build_profile_plan(self._request(root, manifest_path=manifest, timeout_seconds=901))
            with self.assertRaisesRegex(profile.ProfilePlanError, "unsupported"):
                profile.build_profile_plan(self._request(root, manifest_path=manifest, mode="unknown"))
            request = self._request(root, manifest_path=manifest, mode="memray", execute=True)
            with patch.object(profile, "_find_executable", return_value=None):
                with self.assertRaises(profile.ProfileToolUnavailable):
                    profile.execute_profile(request)
            self.assertFalse(request.output_directory.exists())

    def test_missing_profiler_artifact_remains_a_hard_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                manifest_path=None,
                output_directory=root / "profile-output",
                smoke=True,
                execute=True,
                create_output_directory=True,
            )
            empty = subprocess.CompletedProcess(("cprofile",), 0, "", "")
            with patch.object(profile, "_run_bounded", return_value=empty):
                with self.assertRaisesRegex(profile.ProfilePlanError, "mode-0600 artifact"):
                    profile.execute_profile(request)

    def test_mac_py_spy_elevation_preflight_does_not_create_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            executable = root / "py-spy"
            executable.write_text("", encoding="utf-8")
            executable.chmod(0o700)
            request = self._request(
                root,
                mode="py-spy",
                manifest_path=None,
                output_directory=root / "profile-output",
                smoke=True,
                execute=True,
                create_output_directory=True,
            )
            with (
                patch.object(profile, "_find_executable", return_value=executable),
                patch.object(profile, "_py_spy_requires_manual_macos_run", return_value=True),
                self.assertRaisesRegex(profile.ProfileToolUnavailable, "outside this wrapper"),
            ):
                profile.execute_profile(request)
            self.assertFalse(request.output_directory.exists())

    def test_root_refusal_precedes_discovery_subprocesses_and_output_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                manifest_path=None,
                output_directory=root / "profile-output",
                smoke=True,
                execute=True,
                create_output_directory=True,
            )
            with (
                patch.object(profile.os, "geteuid", return_value=0),
                patch.object(
                    profile,
                    "_find_executable",
                    side_effect=AssertionError("root refusal must precede discovery"),
                ),
                patch.object(
                    profile.subprocess,
                    "run",
                    side_effect=AssertionError("root refusal must precede subprocesses"),
                ),
                self.assertRaisesRegex(profile.ProfileToolUnavailable, "unprivileged operator"),
            ):
                profile.execute_profile(request)
            self.assertFalse(request.output_directory.exists())


    @unittest.skipUnless(
        shutil.which("py-spy") and sys.platform != "darwin",
        "macOS py-spy execution is intentionally manual-only",
    )
    def test_installed_py_spy_produces_a_strict_smoke_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                mode="py-spy",
                manifest_path=None,
                output_directory=root / "profile-output",
                smoke=True,
                execute=True,
                create_output_directory=True,
            )
            result = profile.execute_profile(request)
            artifact = Path(result["artifact"])
            self.assertGreater(artifact.stat().st_size, 0)
            self.assertEqual(0o600, stat.S_IMODE(artifact.stat().st_mode))

    @unittest.skipUnless(
        (profile.DEFAULT_TOOL_DIRECTORY / "scalene").is_file() or shutil.which("scalene"),
        "Scalene is not installed",
    )
    def test_installed_scalene_produces_a_strict_smoke_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = self._request(
                root,
                mode="scalene",
                manifest_path=None,
                output_directory=root / "profile-output",
                smoke=True,
                execute=True,
                create_output_directory=True,
                tool_directory=profile.DEFAULT_TOOL_DIRECTORY,
            )
            result = profile.execute_profile(request)
            artifact = Path(result["artifact"])
            self.assertGreater(artifact.stat().st_size, 0)
            self.assertEqual(0o600, stat.S_IMODE(artifact.stat().st_mode))

    def test_cli_dry_plan_does_not_expose_local_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            manifest = self._manifest(root)
            output = root / "profile-output"
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                code = profile.main(
                    [
                        "--mode",
                        "cprofile",
                        "--manifest",
                        str(manifest),
                        "--output-dir",
                        str(output),
                    ]
                )
            self.assertEqual(0, code)
            self.assertNotIn(str(manifest), captured.getvalue())
            self.assertNotIn(str(output), captured.getvalue())
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
