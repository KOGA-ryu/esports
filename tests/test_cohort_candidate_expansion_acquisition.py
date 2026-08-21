from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import cohort_candidate_expansion_acquisition as workflow
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionPermissions,
)
from test_candidate_expansion_source_binding import _source_plan


class CohortCandidateExpansionAcquisitionTests(unittest.TestCase):
    def test_wrapper_rebuilds_manifest_plan_and_remains_dry_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected_players = {
                item.player_id
                for item in source.ranked_units
                if item.selection_status == "selected"
            }
            paths = {
                player: (root / f"{player}.sqlite3").resolve()
                for player in selected_players
            }
            checkpoints = (root / "checkpoints").resolve()
            checkpoints.mkdir(mode=0o700)
            manifest = SimpleNamespace(manifest_id=source.source_inventory.manifest_id)
            with (
                patch.object(workflow, "CohortManifest", object),
                patch.object(
                    workflow,
                    "_rebuild_cohort_candidate_expansion",
                    return_value=(source.source_inventory, source),
                ) as rebuild,
            ):
                result = workflow.execute_cohort_candidate_expansion_acquisition(
                    manifest,
                    checkpoint_directory=checkpoints,
                    operator_store_bindings=paths,
                )

            self.assertEqual("dry-run-read-only", result.mode)
            self.assertEqual(
                CandidateExpansionAcquisitionPermissions(),
                result.permissions,
            )
            self.assertTrue(
                all(item.action == "collect_fixed_month" for item in result.plan.actions)
            )
            rebuild.assert_called_once()


if __name__ == "__main__":
    unittest.main()
