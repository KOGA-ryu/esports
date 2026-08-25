from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from probability_lab.canonical import canonical_json
from probability_lab.game_review_explanation import GAME_REVIEW_EXPLANATION_VERSION
from probability_lab.game_review_explanation_export import (
    GameReviewExplanationExportError,
    export_game_review_explanation_sidecars,
    main,
)
from tests.test_game_review import _report, _seal


def _write_report(directory: Path, report: dict[str, object]) -> Path:
    digest = str(report["report_id"]).split(":", 1)[1]
    path = directory / f"selective-game-analysis-report-v2-{digest}.json"
    path.write_text(canonical_json(report) + "\n", encoding="utf-8")
    return path


class GameReviewExplanationExportTests(unittest.TestCase):
    def test_dry_run_plans_joinable_sidecar_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            report = _report()
            _write_report(reports, report)
            output = root / "explanations"

            summary = export_game_review_explanation_sidecars(reports, output)
            mapping = summary.to_mapping()
            entry = mapping["entries"][0]

            self.assertFalse(output.exists())
            self.assertEqual(mapping["planned_count"], 1)
            self.assertEqual(mapping["moment_count"], 1)
            self.assertEqual(
                mapping["explanation_schema"], GAME_REVIEW_EXPLANATION_VERSION
            )
            self.assertEqual(entry["source_report_id"], report["report_id"])
            self.assertEqual(
                entry["source_game_id"],
                report["presentation_context"]["game"]["source_game_id"],
            )

    def test_write_creates_private_canonical_file_then_exactly_reuses_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            _write_report(reports, _report())
            output = root / "explanations"

            created = export_game_review_explanation_sidecars(
                reports, output, write=True
            )
            path = output / created.entries[0].filename
            before = path.stat()
            parsed = json.loads(path.read_bytes())
            reused = export_game_review_explanation_sidecars(
                reports, output, write=True
            )
            after = path.stat()

            self.assertEqual(created.entries[0].status, "created")
            self.assertEqual(reused.entries[0].status, "reused")
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(
                parsed["contract_version"], GAME_REVIEW_EXPLANATION_VERSION
            )
            self.assertEqual(
                (before.st_ino, before.st_size, before.st_mtime_ns),
                (after.st_ino, after.st_size, after.st_mtime_ns),
            )

    def test_conflict_and_duplicate_source_game_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            first = _report()
            _write_report(reports, first)
            output = root / "explanations"
            created = export_game_review_explanation_sidecars(
                reports, output, write=True
            )
            path = output / created.entries[0].filename
            path.write_bytes(b"{}\n")
            os.chmod(path, 0o600)
            with self.assertRaises(GameReviewExplanationExportError):
                export_game_review_explanation_sidecars(reports, output, write=True)

            duplicate = deepcopy(first)
            duplicate["presentation_context"]["game"]["start_time_utc"] = (
                "2026-08-24T00:00:01Z"
            )
            _seal(duplicate)
            _write_report(reports, duplicate)
            with self.assertRaises(GameReviewExplanationExportError):
                export_game_review_explanation_sidecars(reports, root / "other")

    def test_filename_report_id_disagreement_and_symlink_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            path = _write_report(reports, _report())
            path.rename(
                reports
                / f"selective-game-analysis-report-v2-{'0' * 64}.json"
            )
            with self.assertRaises(GameReviewExplanationExportError):
                export_game_review_explanation_sidecars(reports, root / "output")

            linked = root / "linked"
            linked.symlink_to(reports, target_is_directory=True)
            with self.assertRaises(GameReviewExplanationExportError):
                export_game_review_explanation_sidecars(linked, root / "output")

    def test_cli_is_dry_run_and_emits_one_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            _write_report(reports, _report())
            output = root / "explanations"
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                status = main(
                    [
                        "--report-directory",
                        str(reports),
                        "--output-directory",
                        str(output),
                    ]
                )

            self.assertEqual(status, 0)
            self.assertFalse(output.exists())
            self.assertEqual(json.loads(stdout.getvalue())["planned_count"], 1)


if __name__ == "__main__":
    unittest.main()
