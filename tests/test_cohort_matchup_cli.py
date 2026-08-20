from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.cohort_matchup import CohortMatchupError


class _Result:
    def __init__(self, *, mode: str) -> None:
        self.mode = mode

    def to_mapping(self) -> dict[str, object]:
        return {
            "calibration_readiness": {
                "artifact_id": "matchup-calibration-readiness-artifact-v1:" + "a" * 64,
                "blockers": ["reciprocal_feature_row_builder_not_implemented"],
                "status": "blocked",
            },
            "mode": self.mode,
            "prepared_matchup": {
                "artifact_id": "prepared-chesscom-matchup-v1:" + "b" * 64,
            },
        }


class CohortMatchupCliTests(unittest.TestCase):
    def _run(self, arguments: list[str]) -> tuple[int, dict[str, object], str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        payload = json.loads(stdout.getvalue()) if stdout.getvalue() else {}
        return code, payload, stderr.getvalue()

    def test_default_is_read_only_and_absolutizes_both_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            target = root / "target.json"
            with patch(
                "probability_lab.cli.prepare_cohort_matchup_from_files",
                return_value=_Result(mode="dry-run-read-only"),
            ) as prepare:
                code, payload, error = self._run(
                    [
                        "prepare-chess-cohort-matchup",
                        "--manifest",
                        str(manifest),
                        "--target-event",
                        str(target),
                    ]
                )

        self.assertEqual(0, code, error)
        self.assertEqual("dry-run-read-only", payload["mode"])
        prepare.assert_called_once_with(
            manifest.absolute(),
            target.absolute(),
            write_outputs=False,
        )

    def test_write_permission_is_explicit_and_still_does_not_score(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            target = root / "target.json"
            with patch(
                "probability_lab.cli.prepare_cohort_matchup_from_files",
                return_value=_Result(mode="canonical-output-publication"),
            ) as prepare:
                code, payload, error = self._run(
                    [
                        "prepare-chess-cohort-matchup",
                        "--manifest",
                        str(manifest),
                        "--target-event",
                        str(target),
                        "--write",
                    ]
                )

        self.assertEqual(0, code, error)
        self.assertEqual("canonical-output-publication", payload["mode"])
        self.assertEqual("blocked", payload["calibration_readiness"]["status"])
        self.assertNotIn("probabilities", payload)
        self.assertTrue(prepare.call_args.kwargs["write_outputs"])

    def test_domain_failure_returns_two_without_partial_json(self) -> None:
        with patch(
            "probability_lab.cli.prepare_cohort_matchup_from_files",
            side_effect=CohortMatchupError("target players do not match"),
        ):
            code, payload, error = self._run(
                [
                    "prepare-chess-cohort-matchup",
                    "--manifest",
                    "/manifest.json",
                    "--target-event",
                    "/target.json",
                ]
            )
        self.assertEqual(2, code)
        self.assertEqual({}, payload)
        self.assertIn("target players do not match", error)


if __name__ == "__main__":
    unittest.main()
