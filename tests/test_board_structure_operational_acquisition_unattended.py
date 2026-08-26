from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest import mock


MODULE_PATH = (
    Path(__file__).parents[1]
    / "tools"
    / "run_board_structure_operational_acquisition_unattended.py"
)
SPEC = importlib.util.spec_from_file_location(
    "run_board_structure_operational_acquisition_unattended", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
unattended = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = unattended
SPEC.loader.exec_module(unattended)


class UnattendedAcquisitionTests(unittest.TestCase):
    @staticmethod
    def _core_result(mode: str) -> object:
        acquisition = types.SimpleNamespace(to_mapping=lambda: {"mode": mode})
        return unattended._CoreResult(
            acquisition=acquisition,
            operational_reference={"status": "operator-test"},
        )

    def _roots(self, stack):
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        output = root / "stores"
        state = root / "state"
        output.mkdir(mode=0o700)
        state.mkdir(mode=0o700)
        manifest = root / "manifest.json"
        manifest.write_text("{}\n", encoding="utf-8")
        manifest.chmod(0o600)
        return manifest, output, state

    def _start(self, manifest, output, state, *, live=False, contact=None):
        with (
            mock.patch.object(unattended.sys, "platform", "linux"),
            mock.patch.object(
                unattended, "_git_state", return_value=("a" * 40, True)
            ),
            mock.patch.object(unattended, "_manual_runner_active", return_value=False),
            mock.patch.object(unattended, "_launch_tmux") as launch,
        ):
            value = unattended.start(
                manifest=manifest,
                output_root=output,
                state_root=state,
                maximum_units=2,
                live_source=live,
                write_sources=live,
                contact=contact,
            )
        return value, launch

    def test_start_is_detached_private_and_does_not_replay_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            with mock.patch.object(
                unattended, "_snapshot_manifest_and_generations"
            ) as replay:
                value, launch = self._start(manifest, output, state)
            replay.assert_not_called()
            launch.assert_called_once()
            self.assertEqual("launching", value["state"])
            latest = json.loads((state / "latest.json").read_text())
            run = state / latest["run_id"]
            self.assertEqual(0o700, stat.S_IMODE(run.stat().st_mode))
            for name in ("spec.json", "status.json"):
                self.assertEqual(0o600, stat.S_IMODE((run / name).stat().st_mode))
            self.assertFalse((run / "contact.txt").exists())
            with (
                mock.patch.object(unattended.sys, "platform", "linux"),
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, True)
                ),
                mock.patch.object(
                    unattended, "_manual_runner_active", return_value=False
                ),
                mock.patch.object(
                    unattended, "_tmux_session_exists", return_value=False
                ),
                mock.patch.object(unattended, "_launch_tmux"),
            ):
                replacement = unattended.start(
                    manifest=manifest,
                    output_root=output,
                    state_root=state,
                    maximum_units=1,
                    live_source=False,
                    write_sources=False,
                    contact=None,
                )
            self.assertEqual(
                "interrupted-resumable",
                json.loads((run / "status.json").read_text())["state"],
            )
            self.assertNotEqual(value["run_id"], replacement["run_id"])

    def test_live_contact_is_private_and_duplicate_start_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            value, _ = self._start(
                manifest, output, state, live=True, contact="operator@example.com"
            )
            run = state / value["run_id"]
            self.assertEqual(0o600, stat.S_IMODE((run / "contact.txt").stat().st_mode))
            self.assertNotIn("operator@example.com", json.dumps(value))
            with (
                mock.patch.object(unattended.sys, "platform", "linux"),
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, True)
                ),
                mock.patch.object(
                    unattended, "_manual_runner_active", return_value=False
                ),
                mock.patch.object(
                    unattended, "_tmux_session_exists", return_value=True
                ),
                self.assertRaisesRegex(
                    unattended.UnattendedAcquisitionError, "already active"
                ),
            ):
                unattended.start(
                    manifest=manifest,
                    output_root=output,
                    state_root=state,
                    maximum_units=1,
                    live_source=False,
                    write_sources=False,
                    contact=None,
                )

    def test_worker_runs_one_core_operation_and_rechecks_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            launched, _ = self._start(manifest, output, state)
            run = state / launched["run_id"]
            snapshot = types.SimpleNamespace(
                manifest_bytes=b"manifest\n", generation_rows=(("alpha", (1, 2)),)
            )
            result = self._core_result("dry-run")
            with (
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, True)
                ) as git_state,
                mock.patch.object(
                    unattended,
                    "_snapshot_manifest_and_generations",
                    side_effect=(snapshot, snapshot),
                ) as source_snapshot,
                mock.patch.object(unattended, "_core", return_value=result) as core,
            ):
                self.assertEqual(0, unattended.worker(run))
            core.assert_called_once()
            self.assertEqual(2, source_snapshot.call_count)
            self.assertEqual(2, git_state.call_count)
            current = unattended.status(state)
            self.assertEqual("completed", current["state"])
            self.assertTrue(current["result"]["source_unchanged"])
            self.assertEqual("dry-run", current["result"]["run_result"]["mode"])
            self.assertEqual(
                "operator-test",
                current["result"]["operational_reference"]["status"],
            )

    def test_generation_drift_fails_closed_after_core(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            launched, _ = self._start(manifest, output, state)
            run = state / launched["run_id"]
            before = types.SimpleNamespace(
                manifest_bytes=b"manifest\n", generation_rows=((1,),)
            )
            after = types.SimpleNamespace(
                manifest_bytes=b"manifest\n", generation_rows=((2,),)
            )
            result = self._core_result("dry-run")
            with (
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, True)
                ),
                mock.patch.object(
                    unattended,
                    "_snapshot_manifest_and_generations",
                    side_effect=(before, after),
                ),
                mock.patch.object(unattended, "_core", return_value=result),
            ):
                self.assertEqual(1, unattended.worker(run))
            current = unattended.status(state)
            self.assertEqual("failed-closed", current["state"])
            self.assertIn("source generation changed", current["result"]["error"])

    def test_live_worker_consumes_contact_without_publishing_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            launched, _ = self._start(
                manifest, output, state, live=True, contact="operator@example.com"
            )
            run = state / launched["run_id"]
            snapshot = types.SimpleNamespace(
                manifest_bytes=b"manifest\n", generation_rows=((1,),)
            )
            result = self._core_result("live")
            with (
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, True)
                ),
                mock.patch.object(
                    unattended,
                    "_snapshot_manifest_and_generations",
                    side_effect=(snapshot, snapshot),
                ),
                mock.patch.object(unattended, "_core", return_value=result) as core,
            ):
                self.assertEqual(0, unattended.worker(run))
            self.assertEqual("operator@example.com", core.call_args.args[1])
            self.assertFalse((run / "contact.txt").exists())
            self.assertNotIn("operator@example.com", json.dumps(unattended.status(state)))

    def test_status_refuses_a_tampered_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            launched, _ = self._start(manifest, output, state)
            run = state / launched["run_id"]
            snapshot = types.SimpleNamespace(
                manifest_bytes=b"manifest\n", generation_rows=((1,),)
            )
            result = self._core_result("dry-run")
            with (
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, True)
                ),
                mock.patch.object(
                    unattended,
                    "_snapshot_manifest_and_generations",
                    side_effect=(snapshot, snapshot),
                ),
                mock.patch.object(unattended, "_core", return_value=result),
            ):
                self.assertEqual(0, unattended.worker(run))
            (run / "result.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                unattended.UnattendedAcquisitionError, "binding is invalid"
            ):
                unattended.status(state)

    def test_preflight_refuses_unsafe_permission_and_checkout_states(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "stores"
            state = root / "state"
            output.mkdir(mode=0o700)
            state.mkdir(mode=0o700)
            manifest = root / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            manifest.chmod(0o600)
            with (
                mock.patch.object(unattended.sys, "platform", "linux"),
                self.assertRaisesRegex(
                    unattended.UnattendedAcquisitionError, "network and source-write"
                ),
            ):
                unattended.start(
                    manifest=manifest,
                    output_root=output,
                    state_root=state,
                    maximum_units=1,
                    live_source=True,
                    write_sources=False,
                    contact="operator@example.com",
                )
            with (
                mock.patch.object(unattended.sys, "platform", "linux"),
                mock.patch.object(
                    unattended, "_git_state", return_value=("a" * 40, False)
                ),
                self.assertRaisesRegex(
                    unattended.UnattendedAcquisitionError, "clean checkout"
                ),
            ):
                unattended.start(
                    manifest=manifest,
                    output_root=output,
                    state_root=state,
                    maximum_units=1,
                    live_source=False,
                    write_sources=False,
                    contact=None,
                )
            state.chmod(0o755)
            with (
                mock.patch.object(unattended.sys, "platform", "linux"),
                self.assertRaises(unattended.UnattendedAcquisitionError),
            ):
                unattended.start(
                    manifest=manifest,
                    output_root=output,
                    state_root=state,
                    maximum_units=1,
                    live_source=False,
                    write_sources=False,
                    contact=None,
                )

    def test_tmux_launch_uses_literal_argv_and_strips_contact_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory).resolve()
            with (
                mock.patch.object(unattended.shutil, "which", return_value="/usr/bin/tmux"),
                mock.patch.dict(
                    os.environ,
                    {"PROBABILITY_LAB_CHESSCOM_CONTACT": "operator@example.com"},
                ),
                mock.patch.object(
                    unattended.subprocess,
                    "run",
                    return_value=types.SimpleNamespace(returncode=0),
                ) as execute,
            ):
                unattended._launch_tmux(run, "chess-acq-test")
            arguments = execute.call_args.args[0]
            keywords = execute.call_args.kwargs
            self.assertIn("_worker", arguments)
            self.assertFalse(keywords["shell"])
            self.assertNotIn(
                "PROBABILITY_LAB_CHESSCOM_CONTACT", keywords["env"]
            )
            self.assertNotIn("operator@example.com", json.dumps(arguments))

    def test_core_reuses_one_handoff_for_acquisition_and_reference(self) -> None:
        plan = object()
        source_unit = types.SimpleNamespace(player_id="alpha")
        handoff = types.SimpleNamespace(
            handoff_id="handoff-1",
            source_plan_v2_id="plan-1",
            units=(types.SimpleNamespace(source_unit=source_unit),),
        )
        acquisition = types.SimpleNamespace(completed_unit_count_after_run=1)
        coverage = types.SimpleNamespace(
            to_mapping=lambda: {
                "exact_3plus0_unique_game_count": 12,
                "historical_operational_repair_count": 0,
            }
        )
        player_coverage = types.SimpleNamespace(
            player_id="alpha",
            complete_10_game_all_color_window=True,
            complete_10_game_black_window=False,
            complete_10_game_white_window=False,
        )
        player_statistics = types.SimpleNamespace(
            player_id="alpha",
            game_count=12,
            white_game_count=6,
            black_game_count=6,
            win_count=7,
            draw_count=1,
            loss_count=4,
            score_rate_ppm=625000,
            distinct_opponent_count=8,
            largest_opponent_game_share_ppm=166667,
        )
        global_statistics = types.SimpleNamespace(
            game_count=12,
            player_game_count=24,
            distinct_player_count=9,
            unordered_pair_count=10,
            utc_day_count=3,
            white_win_game_count=5,
            draw_game_count=1,
            black_win_game_count=6,
            largest_player_id="alpha",
            largest_player_game_count=12,
            largest_player_game_share_ppm=1000000,
            largest_player_exposure_share_ppm=500000,
            player_exposure_hhi_ppm=280000,
            largest_pair_player_ids=("alpha", "beta"),
            largest_pair_game_count=2,
            largest_pair_game_share_ppm=166667,
            pair_hhi_ppm=90000,
        )
        reference = types.SimpleNamespace(
            handoff_id="handoff-1",
            source_plan_v2_id="plan-1",
            reference_ready_after_utc=unattended.datetime(
                2026, 8, 25, tzinfo=unattended.timezone.utc
            ),
            units=(types.SimpleNamespace(player_id="alpha", status="completed"),),
            coverage=coverage,
            player_coverage=(player_coverage,),
            statistics=types.SimpleNamespace(
                descriptive_metric_registry_id="registry-1",
                global_statistics=global_statistics,
                players=(player_statistics,),
            ),
        )
        spec = {
            "live_source": False,
            "manifest": "/source/manifest.json",
            "maximum_units": 2,
            "output_root": "/operator/stores",
        }
        with (
            mock.patch.object(
                unattended,
                "build_cohort_source_chunk_plan_v2_from_file",
                return_value=plan,
            ) as build_plan,
            mock.patch.object(
                unattended,
                "build_board_structure_operational_acquisition_handoff_from_file",
                return_value=handoff,
            ) as build_handoff,
            mock.patch.object(
                unattended,
                "execute_board_structure_operational_acquisition_run",
                return_value=acquisition,
            ) as acquire,
            mock.patch.object(
                unattended,
                "build_board_structure_operational_reference",
                return_value=reference,
            ) as build_reference,
        ):
            result = unattended._core(spec, None)
        build_plan.assert_called_once()
        build_handoff.assert_called_once()
        self.assertIs(plan, build_handoff.call_args.kwargs["source_plan"])
        self.assertIs(handoff, acquire.call_args.args[0])
        self.assertIs(handoff, build_reference.call_args.args[0])
        self.assertIs(acquisition, result.acquisition)
        self.assertEqual("ready", result.operational_reference["status"])
        self.assertEqual(
            12,
            result.operational_reference["global_statistics"]["game_count"],
        )
        self.assertEqual(
            "alpha",
            result.operational_reference["planned_player_highlights"][0][
                "player_id"
            ],
        )
        compact = json.dumps(result.operational_reference, sort_keys=True)
        self.assertNotIn("vectors", result.operational_reference)
        self.assertNotIn("player_game_vectors", result.operational_reference)
        self.assertNotIn("measurements", result.operational_reference)
        self.assertNotIn("/operator/stores", compact)

    def test_core_skips_reference_when_no_store_is_complete(self) -> None:
        plan = object()
        handoff = types.SimpleNamespace(
            handoff_id="handoff-1",
            source_plan_v2_id="plan-1",
            units=(),
        )
        acquisition = types.SimpleNamespace(completed_unit_count_after_run=0)
        spec = {
            "live_source": False,
            "manifest": "/source/manifest.json",
            "maximum_units": 2,
            "output_root": "/operator/stores",
        }
        with (
            mock.patch.object(
                unattended,
                "build_cohort_source_chunk_plan_v2_from_file",
                return_value=plan,
            ),
            mock.patch.object(
                unattended,
                "build_board_structure_operational_acquisition_handoff_from_file",
                return_value=handoff,
            ),
            mock.patch.object(
                unattended,
                "execute_board_structure_operational_acquisition_run",
                return_value=acquisition,
            ),
            mock.patch.object(
                unattended,
                "build_board_structure_operational_reference",
            ) as build_reference,
        ):
            result = unattended._core(spec, None)
        build_reference.assert_not_called()
        self.assertEqual(
            "not-available-no-completed-store",
            result.operational_reference["status"],
        )
        self.assertFalse(
            result.operational_reference["claim_boundary"]["evidence_authority"]
        )


if __name__ == "__main__":
    unittest.main()
