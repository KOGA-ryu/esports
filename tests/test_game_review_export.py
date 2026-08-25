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
from probability_lab.game_review import GAME_REVIEW_DISPLAY_VERSION
from probability_lab.game_review_export import (
    GameReviewExportError,
    export_game_review_sidecars,
    main,
)
from tests.test_game_review import _report, _seal


def _write_report(directory: Path, report: dict[str, object]) -> Path:
    digest = str(report["report_id"]).split(":", 1)[1]
    path = directory / f"selective-game-analysis-report-v2-{digest}.json"
    path.write_text(canonical_json(report) + "\n", encoding="utf-8")
    return path


class GameReviewExportTests(unittest.TestCase):
    def test_dry_run_plans_exact_sidecar_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            report = _report()
            _write_report(reports, report)
            output = root / "reviews"

            summary = export_game_review_sidecars(reports, output)
            mapping = summary.to_mapping()

            self.assertFalse(output.exists())
            self.assertEqual(mapping["planned_count"], 1)
            self.assertEqual(mapping["created_count"], 0)
            self.assertEqual(mapping["display_schema"], GAME_REVIEW_DISPLAY_VERSION)
            digest = str(report["report_id"]).split(":", 1)[1]
            self.assertEqual(
                mapping["entries"][0]["filename"],
                f"game-review-display-v1-{digest}.json",
            )

    def test_write_creates_private_canonical_file_then_exactly_reuses_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            _write_report(reports, _report())
            output = root / "reviews"

            created = export_game_review_sidecars(reports, output, write=True)
            path = output / created.entries[0].filename
            before = path.stat()
            parsed = json.loads(path.read_bytes())
            reused = export_game_review_sidecars(reports, output, write=True)
            after = path.stat()

            self.assertEqual(created.entries[0].status, "created")
            self.assertEqual(reused.entries[0].status, "reused")
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(parsed["display_schema"], GAME_REVIEW_DISPLAY_VERSION)
            self.assertEqual(
                (before.st_ino, before.st_size, before.st_mtime_ns),
                (after.st_ino, after.st_size, after.st_mtime_ns),
            )

    def test_conflicting_or_nonprivate_existing_sidecar_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            _write_report(reports, _report())
            output = root / "reviews"
            first = export_game_review_sidecars(reports, output, write=True)
            path = output / first.entries[0].filename

            path.write_bytes(b"{}\n")
            os.chmod(path, 0o600)
            with self.assertRaises(GameReviewExportError):
                export_game_review_sidecars(reports, output, write=True)
            os.chmod(path, 0o644)
            with self.assertRaises(GameReviewExportError):
                export_game_review_sidecars(reports, output, write=True)

    def test_duplicate_source_game_under_two_reports_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            first = _report()
            second = deepcopy(first)
            second["presentation_context"]["game"]["start_time_utc"] = (
                "2026-08-24T00:00:01Z"
            )
            _seal(second)
            _write_report(reports, first)
            _write_report(reports, second)

            with self.assertRaises(GameReviewExportError):
                export_game_review_sidecars(reports, root / "reviews")

    def test_cli_is_dry_run_by_default_and_emits_one_json_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            _write_report(reports, _report())
            output = root / "reviews"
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

    def test_symlinked_input_or_output_directory_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir(mode=0o700)
            _write_report(reports, _report())
            report_link = root / "report-link"
            report_link.symlink_to(reports, target_is_directory=True)
            with self.assertRaises(GameReviewExportError):
                export_game_review_sidecars(report_link, root / "reviews")

            output_target = root / "output-target"
            output_target.mkdir(mode=0o700)
            output_link = root / "output-link"
            output_link.symlink_to(output_target, target_is_directory=True)
            with self.assertRaises(GameReviewExportError):
                export_game_review_sidecars(reports, output_link, write=True)


if __name__ == "__main__":
    unittest.main()
