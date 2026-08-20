from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.cohort_training import (
    CohortTrainingChronologyMode,
    CohortTrainingError,
)


class _Result:
    def __init__(self, *, mode: str) -> None:
        self.mode = mode

    def to_mapping(self) -> dict[str, object]:
        return {
            "chronology_mode": "retrospective-research",
            "dataset": {
                "dataset_id": "matchup-chronological-dataset-v1:" + "a" * 64,
                "dispositions": {"admitted": 1, "blocked": 0},
                "readiness": {"blockers": [], "status": "rows_constructed"},
            },
            "mode": self.mode,
            "permissions": {
                "fit_performed": False,
                "network_requests": 0,
                "scoring_performed": False,
            },
        }


class CohortTrainingCliTests(unittest.TestCase):
    def _run(self, arguments: list[str]) -> tuple[int, dict[str, object], str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        payload = json.loads(stdout.getvalue()) if stdout.getvalue() else {}
        return code, payload, stderr.getvalue()

    def test_default_is_read_only_and_absolutizes_the_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            with patch(
                "probability_lab.cli.build_cohort_matchup_training_dataset_from_file",
                return_value=_Result(mode="dry-run-read-only"),
            ) as build:
                code, payload, error = self._run(
                    [
                        "build-chess-matchup-training-dataset",
                        "--manifest",
                        str(manifest),
                        "--mode",
                        "retrospective-research",
                        "--time-class",
                        "blitz",
                        "--time-control",
                        "300",
                        "--window-start",
                        "2026-08-01T00:00:00Z",
                        "--window-end",
                        "2026-09-01T00:00:00Z",
                    ]
                )

        self.assertEqual(0, code, error)
        self.assertEqual("dry-run-read-only", payload["mode"])
        self.assertFalse(payload["permissions"]["fit_performed"])
        self.assertFalse(payload["permissions"]["scoring_performed"])
        build.assert_called_once_with(
            manifest.absolute(),
            chronology_mode=CohortTrainingChronologyMode.RETROSPECTIVE_RESEARCH,
            time_class="blitz",
            time_control="300",
            window_start_utc=datetime(2026, 8, 1, tzinfo=timezone.utc),
            window_end_utc=datetime(2026, 9, 1, tzinfo=timezone.utc),
            write_output=False,
        )

    def test_write_and_operational_alias_are_explicit(self) -> None:
        with patch(
            "probability_lab.cli.build_cohort_matchup_training_dataset_from_file",
            return_value=_Result(mode="canonical-dataset-publication"),
        ) as build:
            code, payload, error = self._run(
                [
                    "build-chess-matchup-training-dataset",
                    "--manifest",
                    "/manifest.json",
                    "--chronology-mode",
                    "operational-replay",
                    "--time-class",
                    "blitz",
                    "--time-control",
                    "300",
                    "--window-start",
                    "2026-08-01T00:00:00+00:00",
                    "--window-end",
                    "2026-09-01T00:00:00+00:00",
                    "--write",
                ]
            )

        self.assertEqual(0, code, error)
        self.assertEqual("canonical-dataset-publication", payload["mode"])
        self.assertEqual("rows_constructed", payload["dataset"]["readiness"]["status"])
        self.assertEqual(
            CohortTrainingChronologyMode.OPERATIONAL_REPLAY,
            build.call_args.kwargs["chronology_mode"],
        )
        self.assertTrue(build.call_args.kwargs["write_output"])
        self.assertNotIn("probabilities", payload)

    def test_domain_failure_returns_two_without_partial_json(self) -> None:
        with patch(
            "probability_lab.cli.build_cohort_matchup_training_dataset_from_file",
            side_effect=CohortTrainingError("window contains no usable rows"),
        ):
            code, payload, error = self._run(
                [
                    "build-chess-matchup-training-dataset",
                    "--manifest",
                    "/manifest.json",
                    "--mode",
                    "retrospective-research",
                    "--time-class",
                    "blitz",
                    "--time-control",
                    "300",
                    "--window-start",
                    "2026-08-01T00:00:00Z",
                    "--window-end",
                    "2026-09-01T00:00:00Z",
                ]
            )
        self.assertEqual(2, code)
        self.assertEqual({}, payload)
        self.assertIn("window contains no usable rows", error)


if __name__ == "__main__":
    unittest.main()
