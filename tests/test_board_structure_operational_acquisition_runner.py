from __future__ import annotations

from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from probability_lab import board_structure_operational_acquisition_runner as runner
from probability_lab.board_structure_operational_acquisition_handoff import (
    plan_board_structure_operational_acquisition_handoff,
)
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionPermissions,
)
from test_board_structure_operational_acquisition_handoff import _source_plan


def _handoff():
    return plan_board_structure_operational_acquisition_handoff(_source_plan())


class BoardStructureOperationalAcquisitionRunnerTests(unittest.TestCase):
    def _root(self, stack) -> Path:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        root.chmod(0o700)
        return root

    def test_dry_run_selects_pending_units_without_io(self) -> None:
        with self.subTest("two pending"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                root.chmod(0o700)
                before = tuple(root.iterdir())
                result = runner.execute_board_structure_operational_acquisition_run(
                    _handoff(), output_root=root
                )
                self.assertEqual(before, tuple(root.iterdir()))
        self.assertEqual(("dry-run", 2, 0, 2), (
            result.mode,
            result.selected_pending_unit_count,
            result.network_request_count,
            result.remaining_pending_unit_count,
        ))
        self.assertEqual(
            ["would-collect-fixed-month", "would-collect-fixed-month"],
            [item.action for item in result.units],
        )
        self.assertFalse(result.to_mapping()["claim_boundary"]["network_executed"])
        self.assertFalse(result.to_mapping()["claim_boundary"]["source_write_executed"])

    def test_live_run_collects_serially_and_counts_requests(self) -> None:
        state: dict[Path, runner._BundleAudit] = {}

        def audit(path, unit, *, expected_bundle_id=None):
            value = state.get(path)
            if (
                value is not None
                and expected_bundle_id is not None
                and value.bundle_id != expected_bundle_id
            ):
                raise runner.BoardStructureOperationalAcquisitionRunError("mismatch")
            return value

        def collect(action, *, store_path, collector_factory, **kwargs):
            collector = collector_factory(action.player_id, store_path)
            collector.collect(object())
            collector.collect(object())
            value = runner._BundleAudit(
                bundle_id=f"bundle-{action.player_id}",
                game_count=7,
                json_acquisition_id=f"json-{action.player_id}",
                pgn_acquisition_id=f"pgn-{action.player_id}",
            )
            state[store_path] = value
            return value.bundle_id

        class Collector:
            def __init__(self) -> None:
                self.store = object()
                self.clock = lambda: object()

            def collect(self, request):
                return types.SimpleNamespace(attempts=1)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o700)
            with (
                mock.patch.object(runner, "_audit_store", side_effect=audit),
                mock.patch.object(runner.acquisition, "_collect_unit", side_effect=collect),
            ):
                result = runner.execute_board_structure_operational_acquisition_run(
                    _handoff(),
                    output_root=root,
                    permissions=CandidateExpansionAcquisitionPermissions(
                        allow_source_writes=True,
                        allow_network=True,
                    ),
                    collector_factory=lambda player, path: Collector(),
                )
        self.assertEqual((2, 4, 2, 0), (
            result.selected_pending_unit_count,
            result.network_request_count,
            result.completed_unit_count_after_run,
            result.remaining_pending_unit_count,
        ))
        self.assertTrue(all(item.action == "collected-and-verified" for item in result.units))
        self.assertTrue(result.to_mapping()["claim_boundary"]["network_executed"])
        self.assertTrue(result.to_mapping()["claim_boundary"]["source_write_executed"])

    def test_resume_skips_completed_store_and_selects_next_pending(self) -> None:
        handoff = _handoff()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o700)
            complete_path = runner._store_path(root, handoff.units[0])
            audit = runner._BundleAudit("bundle-alpha", 3, "json-alpha", "pgn-alpha")

            def replay(path, unit, *, expected_bundle_id=None):
                return audit if path == complete_path else None

            with mock.patch.object(runner, "_audit_store", side_effect=replay):
                result = runner.execute_board_structure_operational_acquisition_run(
                    handoff, output_root=root, maximum_units=1
                )
        self.assertEqual((1, 1, "beta"), (
            result.previously_completed_unit_count,
            result.selected_pending_unit_count,
            result.units[0].player_id,
        ))

    def test_live_requires_both_permissions_and_collector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o700)
            with self.assertRaises(runner.BoardStructureOperationalAcquisitionRunError):
                runner.execute_board_structure_operational_acquisition_run(
                    _handoff(),
                    output_root=root,
                    permissions=CandidateExpansionAcquisitionPermissions(
                        allow_source_writes=True,
                        allow_network=False,
                    ),
                )
            with self.assertRaises(runner.BoardStructureOperationalAcquisitionRunError):
                runner.execute_board_structure_operational_acquisition_run(
                    _handoff(),
                    output_root=root,
                    permissions=CandidateExpansionAcquisitionPermissions(
                        allow_source_writes=True,
                        allow_network=True,
                    ),
                )

    def test_root_and_batch_bounds_refuse_without_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o755)
            with self.assertRaises(runner.BoardStructureOperationalAcquisitionRunError):
                runner.execute_board_structure_operational_acquisition_run(
                    _handoff(), output_root=root
                )
            root.chmod(0o700)
            for invalid in (0, 4, True):
                with self.subTest(invalid=invalid):
                    with self.assertRaises(
                        runner.BoardStructureOperationalAcquisitionRunError
                    ):
                        runner.execute_board_structure_operational_acquisition_run(
                            _handoff(), output_root=root, maximum_units=invalid
                        )

    def test_store_names_are_deterministic_and_private_paths_are_not_mapped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o700)
            result = runner.execute_board_structure_operational_acquisition_run(
                _handoff(), output_root=root, maximum_units=1
            )
        mapping = result.to_mapping()
        self.assertEqual(
            "01-alpha-2026-08.sqlite3",
            mapping["units"][0]["store_filename"],
        )
        encoded = str(mapping)
        self.assertNotIn(str(root), encoded)
        self.assertNotIn("contact", encoded)
        self.assertNotIn("email", encoded)

    def test_malformed_existing_store_is_not_treated_as_checkpoint(self) -> None:
        handoff = _handoff()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            root.chmod(0o700)
            path = runner._store_path(root, handoff.units[0])
            path.write_bytes(b"not sqlite")
            path.chmod(0o600)
            with self.assertRaises(runner.BoardStructureOperationalAcquisitionRunError):
                runner.execute_board_structure_operational_acquisition_run(
                    handoff, output_root=root
                )


if __name__ == "__main__":
    unittest.main()
