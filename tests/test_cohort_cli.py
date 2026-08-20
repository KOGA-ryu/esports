from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from probability_lab.cli import main
from test_cohort_automation import _snapshot, _spec
from test_performance_evidence import _create_source_store


class CohortCliTests(unittest.TestCase):
    def _run(self, arguments: list[str]) -> tuple[int, dict[str, object], str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        payload = json.loads(stdout.getvalue()) if stdout.getvalue() else {}
        return code, payload, stderr.getvalue()

    def _write_spec(self, root: Path) -> tuple[Path, object, Path]:
        store = root / "source.sqlite3"
        _, _, bundle_id = _create_source_store(store)
        spec = _spec(root, store, bundle_id)
        path = root / "automation-spec.json"
        mapping = spec.identity_payload()
        mapping["resolved_sources_path"] = str(root / "resolved-sources.json")
        mapping["frozen_manifest_path"] = str(root / "analysis-manifest.json")
        mapping["output_directory"] = str(root)
        path.write_text(json.dumps(mapping, indent=2) + "\n")
        return path, spec, store

    def test_default_command_is_a_zero_write_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, spec, store = self._write_spec(root)
            before = _snapshot(root)

            code, payload, error = self._run(
                ["automate-chess-cohort", "--spec", str(path)]
            )

            self.assertEqual(0, code, error)
            self.assertEqual("source_resolution_required", payload["phase"])
            self.assertFalse(payload["network_permission"])
            self.assertFalse(payload["engine_permission"])
            self.assertFalse(payload["profile_write_permission"])
            self.assertEqual(before, _snapshot(root))
            self.assertFalse(spec.resolved_sources_path.exists())
            self.assertFalse(spec.frozen_manifest_path.exists())

    def test_exact_source_freeze_is_explicit_and_engine_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, spec, store = self._write_spec(root)
            store_before = store.read_bytes()

            code, payload, error = self._run(
                [
                    "automate-chess-cohort",
                    "--spec",
                    str(path),
                    "--freeze-sources",
                ]
            )

            self.assertEqual(0, code, error)
            self.assertEqual("analysis_progress", payload["phase"])
            self.assertTrue(payload["source_write_permission"])
            self.assertFalse(payload["network_permission"])
            self.assertFalse(payload["engine_permission"])
            self.assertEqual(store_before, store.read_bytes())
            self.assertTrue(spec.resolved_sources_path.is_file())
            self.assertTrue(spec.frozen_manifest_path.is_file())
            self.assertEqual(
                "dry-run-read-only", payload["execution"]["mode"]
            )

    def test_network_permission_requires_source_freeze_permission(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, spec, store = self._write_spec(root)
            before = _snapshot(root)

            code, payload, error = self._run(
                [
                    "automate-chess-cohort",
                    "--spec",
                    str(path),
                    "--live-source",
                ]
            )

            self.assertEqual(2, code)
            self.assertEqual({}, payload)
            self.assertIn("network permission requires source-write", error)
            self.assertEqual(before, _snapshot(root))

    def test_symlinked_automation_spec_is_rejected_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, spec, store = self._write_spec(root)
            link = root / "automation-spec-link.json"
            link.symlink_to(path)
            before = _snapshot(root)

            code, payload, error = self._run(
                [
                    "automate-chess-cohort",
                    "--spec",
                    str(link),
                    "--freeze-sources",
                ]
            )

            self.assertEqual(2, code)
            self.assertEqual({}, payload)
            self.assertIn("cannot be opened directly", error)
            self.assertEqual(before, _snapshot(root))
            self.assertFalse(spec.resolved_sources_path.exists())
            self.assertFalse(spec.frozen_manifest_path.exists())


if __name__ == "__main__":
    unittest.main()
