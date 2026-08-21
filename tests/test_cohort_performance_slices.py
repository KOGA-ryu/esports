from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probability_lab import cohort_performance_slices as slice_module
from probability_lab.cohort_performance_slices import (
    AnalysisStoreClonePolicy,
    CohortAnalysisStoreClonePlan,
    CohortAnalysisStoreCloneResult,
    CohortPerformanceSliceError,
    CohortPerformanceSlicePermissions,
    CohortPerformanceSlicePlan,
    CohortPerformanceSlicePolicy,
    CohortPerformanceSliceResult,
    build_cohort_analysis_store_clone_plan,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    prepare_cohort_analysis_stores,
)
from probability_lab.performance_replay import read_persisted_performance_runs

from test_cohort_performance_routing import _legacy_store, _manifest
from test_performance_evidence import RETRIEVED, USERNAME, _FakeEngine


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fixture(root: Path):
    source = root / "origin.sqlite3"
    bundle_id = _legacy_store(source)
    source.chmod(0o600)
    manifest = _manifest(root, ((USERNAME, source, bundle_id),), batch_games=1)
    clone_root = root / "analysis"
    clone_root.mkdir(mode=0o700)
    clone_root.chmod(0o700)
    plan = build_cohort_analysis_store_clone_plan(manifest, clone_root)
    return source, manifest, clone_root, plan


class CohortPerformanceSlicesTests(unittest.TestCase):
    def test_fresh_plan_witness_is_lexical_single_use_and_drift_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)

            with slice_module._capture_built_cohort_performance_slice_plan_witnesses():
                fresh = build_cohort_performance_slice_plan(
                    clone_plan,
                    clone_root / "analysis-manifest.json",
                )
                with patch.object(
                    slice_module,
                    "validate_cohort_performance_slice_plan",
                    side_effect=AssertionError("fresh plan replayed twice"),
                ):
                    observed = execute_cohort_performance_slice(fresh)
            self.assertEqual("dry-run-read-only", observed.mode)

            with patch.object(
                slice_module,
                "validate_cohort_performance_slice_plan",
                wraps=slice_module.validate_cohort_performance_slice_plan,
            ) as replay:
                execute_cohort_performance_slice(fresh)
            replay.assert_called_once_with(fresh)

            with slice_module._capture_built_cohort_performance_slice_plan_witnesses() as captured:
                poisoned = build_cohort_performance_slice_plan(
                    clone_plan,
                    clone_root / "analysis-manifest.json",
                )
                captured.append(object.__new__(slice_module._FreshSlicePlanWitness))
                with patch.object(
                    slice_module,
                    "validate_cohort_performance_slice_plan",
                    wraps=slice_module.validate_cohort_performance_slice_plan,
                ) as replay:
                    execute_cohort_performance_slice(poisoned)
                replay.assert_called_once_with(poisoned)

            with slice_module._capture_built_cohort_performance_slice_plan_witnesses():
                drifted = build_cohort_performance_slice_plan(
                    clone_plan,
                    clone_root / "analysis-manifest.json",
                )
                clone = clone_root / f"{USERNAME}.sqlite3"
                Path(f"{clone}-wal").write_bytes(b"forbidden live sidecar")
                with self.assertRaises(CohortPerformanceSliceError):
                    execute_cohort_performance_slice(drifted)

    def test_pending_delta_is_route_qualified_for_reciprocal_game_ids(self) -> None:
        shared = "chesscom-game-v1:" + "a" * 64
        player_a = SimpleNamespace(
            username="player-a",
            bundle_id="bundle-a",
            windows=(SimpleNamespace(pending_game_ids=(shared,)),),
        )
        player_b = SimpleNamespace(
            username="player-b",
            bundle_id="bundle-b",
            windows=(SimpleNamespace(pending_game_ids=(shared,)),),
        )
        before = SimpleNamespace(sources=(player_a, player_b))
        after = SimpleNamespace(
            sources=(
                SimpleNamespace(
                    username="player-a",
                    bundle_id="bundle-a",
                    windows=(SimpleNamespace(pending_game_ids=()),),
                ),
                player_b,
            )
        )
        executed = {("player-a", "bundle-a", shared)}
        self.assertEqual(
            slice_module._pending_tokens(before) - executed,
            slice_module._pending_tokens(after),
        )
        self.assertIn(
            ("player-b", "bundle-b", shared),
            slice_module._pending_tokens(after),
        )

    def test_clone_dry_run_exact_materialization_and_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, plan = _fixture(root)
            source_before = (source.stat(), _sha(source))

            dry = prepare_cohort_analysis_stores(plan)
            self.assertEqual("not-requested", dry.status)
            self.assertFalse((clone_root / f"{USERNAME}.sqlite3").exists())
            self.assertFalse((clone_root / "analysis-manifest.json").exists())

            written = prepare_cohort_analysis_stores(plan, write_output=True)
            repeated = prepare_cohort_analysis_stores(plan, write_output=True)
            clone = clone_root / f"{USERNAME}.sqlite3"
            manifest_file = clone_root / "analysis-manifest.json"
            self.assertEqual("verified-present", written.status)
            self.assertEqual(written.to_mapping(), repeated.to_mapping())
            self.assertEqual(_sha(source), _sha(clone))
            self.assertEqual(0o600, clone.stat().st_mode & 0o777)
            self.assertEqual(0o600, manifest_file.stat().st_mode & 0o777)
            self.assertEqual(plan.analysis_manifest.manifest_id, written.to_mapping()["analysis_manifest_id"])
            self.assertEqual(source_before[1], _sha(source))
            self.assertEqual(source_before[0].st_ino, source.stat().st_ino)
            self.assertNotEqual(source.stat().st_ino, clone.stat().st_ino)
            self.assertEqual(manifest.manifest_id, plan.source_manifest.manifest_id)
            for member in plan.entries[0].evidence_members:
                origin_blob = (
                    source.parent
                    / f"{source.name}.evidence"
                    / member.relative_path
                )
                cloned_blob = (
                    clone_root
                    / f"{clone.name}.evidence"
                    / member.relative_path
                )
                self.assertEqual(member.content_hash, _sha(cloned_blob))
                self.assertEqual(0o600, cloned_blob.stat().st_mode & 0o777)
                self.assertNotEqual(origin_blob.stat().st_ino, cloned_blob.stat().st_ino)

    def test_clone_conflict_source_mutation_and_forgery_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest_value, clone_root, plan = _fixture(root)
            conflict = clone_root / f"{USERNAME}.sqlite3"
            conflict.write_bytes(b"conflict\n")
            conflict.chmod(0o600)
            with self.assertRaises(CohortPerformanceSliceError):
                prepare_cohort_analysis_stores(plan, write_output=True)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest_value, _clone_root, plan = _fixture(root)
            with source.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(CohortPerformanceSliceError):
                plan.to_mapping()

        forged = object.__new__(CohortAnalysisStoreClonePlan)
        with self.assertRaises(CohortPerformanceSliceError):
            forged.to_mapping()
        forged_result = object.__new__(CohortAnalysisStoreCloneResult)
        with self.assertRaises(CohortPerformanceSliceError):
            forged_result.to_mapping()

    def test_clone_policy_and_private_root_bounds_fail_before_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, _plan = _fixture(root)
            clone_root.chmod(0o755)
            with self.assertRaises(CohortPerformanceSliceError):
                build_cohort_analysis_store_clone_plan(manifest, clone_root)
            clone_root.chmod(0o700)
            with self.assertRaises(CohortPerformanceSliceError):
                build_cohort_analysis_store_clone_plan(
                    manifest,
                    clone_root,
                    policy=AnalysisStoreClonePolicy(
                        max_store_bytes=max(1024, source.stat().st_size - 1),
                    ),
                )
            with patch.object(
                slice_module,
                "_snapshot_store",
                side_effect=AssertionError("evidence preflight hashed a store"),
            ):
                with self.assertRaises(CohortPerformanceSliceError):
                    build_cohort_analysis_store_clone_plan(
                        manifest,
                        clone_root,
                        policy=AnalysisStoreClonePolicy(max_evidence_members=1),
                    )
            default_plan = build_cohort_analysis_store_clone_plan(
                manifest,
                clone_root,
            )
            total_bytes = sum(
                item.source_byte_count
                + sum(member.byte_count for member in item.evidence_members)
                for item in default_plan.entries
            )
            largest_file = max(
                source.stat().st_size,
                *(member.byte_count for member in default_plan.entries[0].evidence_members),
            )
            with self.assertRaises(CohortPerformanceSliceError):
                build_cohort_analysis_store_clone_plan(
                    manifest,
                    clone_root,
                    policy=AnalysisStoreClonePolicy(
                        max_store_bytes=largest_file,
                        max_total_clone_bytes=total_bytes - 1,
                    ),
                )
            with self.assertRaises(CohortPerformanceSliceError):
                CohortPerformanceSlicePolicy(max_windows_per_invocation=17)
            with self.assertRaises(CohortPerformanceSliceError):
                CohortPerformanceSlicePolicy(
                    max_windows_per_invocation=2,
                    exact_window_ids=("same", "same"),
                )

    def test_default_slice_is_one_canonical_window_and_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            clone = clone_root / f"{USERNAME}.sqlite3"
            before = (_sha(source), _sha(clone))

            plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            with patch(
                "probability_lab.cohort_performance_slices._default_engine_factory",
                side_effect=AssertionError("dry run started engine"),
            ):
                result = execute_cohort_performance_slice(plan)

            self.assertEqual(2, plan.performance_plan.pending_game_count)
            self.assertEqual(1, len(plan.windows))
            self.assertEqual(1, len(plan.windows[0].pending_game_ids))
            self.assertEqual("dry-run-read-only", result.mode)
            self.assertEqual(before, (_sha(source), _sha(clone)))
            self.assertEqual(0, len(result.executions))
            self.assertEqual(result.result_id, result.to_mapping()["result_id"])

    def test_dry_result_reuses_its_plan_workspace_validation_without_changing_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            result = execute_cohort_performance_slice(plan)
            expected_mapping = result.to_mapping()
            expected_result_id = result.result_id
            validate_workspace = slice_module._validate_analysis_workspace

            with patch.object(
                slice_module,
                "_validate_analysis_workspace",
                wraps=validate_workspace,
            ) as workspace_validation:
                self.assertEqual(expected_mapping, result.to_mapping())
                self.assertEqual(1, workspace_validation.call_count)
                workspace_validation.reset_mock()
                self.assertEqual(expected_result_id, result.result_id)
                self.assertEqual(1, workspace_validation.call_count)

    def test_dry_result_workspace_mutations_still_fail_closed(self) -> None:
        for mutation in ("analysis-manifest", "analysis-clone", "origin-source"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                source, _manifest_value, clone_root, clone_plan = _fixture(root)
                prepare_cohort_analysis_stores(clone_plan, write_output=True)
                manifest_path = clone_root / "analysis-manifest.json"
                result = execute_cohort_performance_slice(
                    build_cohort_performance_slice_plan(clone_plan, manifest_path),
                )
                if mutation == "analysis-manifest":
                    manifest_path.write_text("{}\n", encoding="utf-8")
                elif mutation == "analysis-clone":
                    clone = clone_root / f"{USERNAME}.sqlite3"
                    clone.write_bytes(b"changed")
                    clone.chmod(0o600)
                else:
                    with source.open("ab") as stream:
                        stream.write(b"changed")
                with self.assertRaises(CohortPerformanceSliceError):
                    result.to_mapping()

    def test_no_pending_and_persisted_result_workspace_replays_are_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            manifest_path = clone_root / "analysis-manifest.json"

            first_plan = build_cohort_performance_slice_plan(clone_plan, manifest_path)
            persisted = execute_cohort_performance_slice(
                first_plan,
                permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
                engine_factory=lambda _: nullcontext(
                    _FakeEngine(first_plan.analysis_manifest.engine.contract)
                ),  # type: ignore[arg-type]
                clock=lambda: RETRIEVED,
            )
            validate_workspace = slice_module._validate_analysis_workspace
            with patch.object(
                slice_module,
                "_validate_analysis_workspace",
                wraps=validate_workspace,
            ) as workspace_validation:
                persisted.to_mapping()
                self.assertEqual(1, workspace_validation.call_count)

            second_plan = build_cohort_performance_slice_plan(clone_plan, manifest_path)
            execute_cohort_performance_slice(
                second_plan,
                permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
                engine_factory=lambda _: nullcontext(
                    _FakeEngine(second_plan.analysis_manifest.engine.contract)
                ),  # type: ignore[arg-type]
                clock=lambda: RETRIEVED,
            )
            no_pending = execute_cohort_performance_slice(
                build_cohort_performance_slice_plan(clone_plan, manifest_path),
                permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
            )
            with patch.object(
                slice_module,
                "_validate_analysis_workspace",
                wraps=validate_workspace,
            ) as workspace_validation:
                no_pending.to_mapping()
                self.assertEqual(2, workspace_validation.call_count)

    def test_one_ctime_only_clone_churn_replays_again_but_mtime_churn_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            clone = clone_root / f"{USERNAME}.sqlite3"
            actual_metadata = slice_module._metadata_only
            stable = actual_metadata(clone)
            metadata_calls = 0

            def ctime_once(path: Path):
                nonlocal metadata_calls
                if path != clone:
                    return actual_metadata(path)
                metadata_calls += 1
                return stable if metadata_calls == 1 else (*stable[:5], stable[5] + 1)

            with patch.object(
                slice_module,
                "_metadata_only",
                side_effect=ctime_once,
            ), patch.object(
                slice_module,
                "_replay_exact_player_sources",
                wraps=slice_module._replay_exact_player_sources,
            ) as replay:
                build_cohort_performance_slice_plan(
                    clone_plan,
                    clone_root / "analysis-manifest.json",
                )
            self.assertEqual(3, metadata_calls)
            self.assertEqual(2, replay.call_count)

            metadata_calls = 0

            def mtime_once(path: Path):
                nonlocal metadata_calls
                if path != clone:
                    return actual_metadata(path)
                metadata_calls += 1
                return stable if metadata_calls == 1 else (
                    *stable[:4],
                    stable[4] + 1,
                    stable[5] + 1,
                )

            with patch.object(
                slice_module,
                "_metadata_only",
                side_effect=mtime_once,
            ):
                with self.assertRaises(CohortPerformanceSliceError):
                    build_cohort_performance_slice_plan(
                        clone_plan,
                        clone_root / "analysis-manifest.json",
                    )

    def test_one_window_execution_is_truthful_resumable_and_origin_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            clone = clone_root / f"{USERNAME}.sqlite3"
            source_before = (_sha(source), source.stat().st_ino)

            first_plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            engine = _FakeEngine(first_plan.analysis_manifest.engine.contract)
            first = execute_cohort_performance_slice(
                first_plan,
                permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
                engine_factory=lambda _: nullcontext(engine),  # type: ignore[arg-type]
                clock=lambda: RETRIEVED,
            )
            first_mapping = first.to_mapping()
            self.assertEqual("verified-persisted-slice-after-explicit-request", first.mode)
            self.assertEqual(1, first.final_performance_plan.pending_game_count)
            self.assertEqual(1, len(first.executions))
            self.assertEqual(1, len(engine.calls))
            self.assertTrue(first_mapping["claim_boundary"]["remaining_work_may_exist"])
            with self.assertRaises(CohortPerformanceSliceError):
                first_plan.to_mapping()

            second_plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            self.assertNotEqual(first_plan._unchecked_plan_id, second_plan._unchecked_plan_id)
            second_engine = _FakeEngine(second_plan.analysis_manifest.engine.contract)
            second = execute_cohort_performance_slice(
                second_plan,
                permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
                engine_factory=lambda _: nullcontext(second_engine),  # type: ignore[arg-type]
                clock=lambda: RETRIEVED,
            )
            self.assertEqual(0, second.final_performance_plan.pending_game_count)
            self.assertEqual(1, len(second_engine.calls))

            finished = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            self.assertEqual((), finished.windows)
            no_pending = execute_cohort_performance_slice(
                finished,
                permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
                engine_factory=lambda _: (_ for _ in ()).throw(
                    AssertionError("no-pending slice started engine")
                ),
            )
            self.assertEqual("verified-no-pending-slice", no_pending.mode)
            self.assertEqual(
                "no-pending-state-verified",
                no_pending.to_mapping()["claim_boundary"]["database_write_status"],
            )
            self.assertEqual(source_before, (_sha(source), source.stat().st_ino))
            self.assertNotEqual(_sha(source), _sha(clone))
            run_ids = tuple(item.run_id for item in first.executions + second.executions)
            self.assertEqual(2, len(read_persisted_performance_runs(clone, run_ids=run_ids)))
            forged_execution = replace(
                first.executions[0],
                inserted_positions=first.executions[0].inserted_positions + 1,
            )
            with self.assertRaises(CohortPerformanceSliceError):
                replace(first, executions=(forged_execution,)).to_mapping()
            with closing(sqlite3.connect(source)) as connection:
                count = connection.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'performance_analysis_runs_v1'"
                ).fetchone()[0]
            self.assertEqual(0, count)

    def test_exact_window_policy_and_engine_mismatch_reject_without_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            clone = clone_root / f"{USERNAME}.sqlite3"
            base = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
                slice_policy=CohortPerformanceSlicePolicy(max_windows_per_invocation=2),
            )
            target_id = base.windows[1].window_id
            exact = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
                slice_policy=CohortPerformanceSlicePolicy(
                    max_windows_per_invocation=1,
                    exact_window_ids=(target_id,),
                ),
            )
            self.assertEqual(target_id, exact.windows[0].window_id)
            wrong_contract = replace(
                exact.analysis_manifest.engine.contract,
                node_limit=exact.analysis_manifest.engine.contract.node_limit + 1,
            )
            wrong_engine = _FakeEngine(wrong_contract)
            before = _sha(clone)
            with self.assertRaises(CohortPerformanceSliceError):
                execute_cohort_performance_slice(
                    exact,
                    permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
                    engine_factory=lambda _: nullcontext(wrong_engine),  # type: ignore[arg-type]
                )
            self.assertEqual(before, _sha(clone))
            self.assertEqual([], wrong_engine.calls)
            with self.assertRaises(CohortPerformanceSliceError):
                build_cohort_performance_slice_plan(
                    clone_plan,
                    clone_root / "analysis-manifest.json",
                    slice_policy=CohortPerformanceSlicePolicy(
                        exact_window_ids=("missing-window",),
                    ),
                )

    def test_multi_window_failure_preserves_only_completed_atomic_window(self) -> None:
        class _FailSecondEngine(_FakeEngine):
            def analyse_complete_game(self, game):
                if self.calls:
                    raise RuntimeError("synthetic engine failure")
                return super().analyse_complete_game(game)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
                slice_policy=CohortPerformanceSlicePolicy(
                    max_windows_per_invocation=2
                ),
            )
            engine = _FailSecondEngine(plan.analysis_manifest.engine.contract)
            with self.assertRaises(RuntimeError):
                execute_cohort_performance_slice(
                    plan,
                    permissions=CohortPerformanceSlicePermissions(
                        allow_engine_writes=True
                    ),
                    engine_factory=lambda _: nullcontext(engine),  # type: ignore[arg-type]
                    clock=lambda: RETRIEVED,
                )

            resumed = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            self.assertEqual(1, resumed.performance_plan.pending_game_count)
            self.assertEqual(1, len(resumed.windows))
            self.assertEqual(1, len(engine.calls))
            self.assertEqual(_sha(source), clone_plan.entries[0].source_sha256)

    def test_clone_copy_rejects_source_mutation_root_rebind_and_write_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest_value, clone_root, plan = _fixture(root)
            original_copy = slice_module._copy_source_to_stage
            source_inode = source.stat().st_ino

            def mutating_copy(*args, **kwargs):
                original_read = os.read
                changed = False

                def read_and_mutate(descriptor: int, count: int) -> bytes:
                    nonlocal changed
                    data = original_read(descriptor, count)
                    if not changed and os.fstat(descriptor).st_ino == source_inode:
                        changed = True
                        os.utime(source, None)
                    return data

                with patch.object(slice_module.os, "read", side_effect=read_and_mutate):
                    return original_copy(*args, **kwargs)

            with patch.object(
                slice_module,
                "_copy_source_to_stage",
                side_effect=mutating_copy,
            ):
                with self.assertRaises(CohortPerformanceSliceError):
                    prepare_cohort_analysis_stores(plan, write_output=True)
            self.assertFalse((clone_root / f"{USERNAME}.sqlite3").exists())
            self.assertEqual([], list(clone_root.glob(".*.tmp")))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, plan = _fixture(root)
            moved = root / "analysis-before-rebind"
            original_copy = slice_module._copy_source_to_stage

            def rebinding_copy(*args, **kwargs):
                identity = original_copy(*args, **kwargs)
                clone_root.rename(moved)
                clone_root.mkdir(mode=0o700)
                clone_root.chmod(0o700)
                return identity

            with patch.object(
                slice_module,
                "_copy_source_to_stage",
                side_effect=rebinding_copy,
            ):
                with self.assertRaises(CohortPerformanceSliceError):
                    prepare_cohort_analysis_stores(plan, write_output=True)
            self.assertFalse((clone_root / f"{USERNAME}.sqlite3").exists())
            self.assertFalse((moved / f"{USERNAME}.sqlite3").exists())
            self.assertEqual([], list(moved.glob(".*.tmp")))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, plan = _fixture(root)
            original_copy = slice_module._copy_source_to_stage

            def failing_copy(*args, **kwargs):
                with patch.object(
                    slice_module.os,
                    "write",
                    side_effect=OSError("synthetic write failure"),
                ):
                    return original_copy(*args, **kwargs)

            with patch.object(
                slice_module,
                "_copy_source_to_stage",
                side_effect=failing_copy,
            ):
                with self.assertRaises(CohortPerformanceSliceError):
                    prepare_cohort_analysis_stores(plan, write_output=True)
            self.assertFalse((clone_root / f"{USERNAME}.sqlite3").exists())
            self.assertEqual([], list(clone_root.glob(".*.tmp")))

    def test_clone_destination_symlink_and_source_sidecar_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, plan = _fixture(root)
            outside = root / "outside.sqlite3"
            outside.write_bytes(b"do not change\n")
            outside.chmod(0o600)
            destination = clone_root / f"{USERNAME}.sqlite3"
            destination.symlink_to(outside)
            before = outside.read_bytes()
            with self.assertRaises(CohortPerformanceSliceError):
                prepare_cohort_analysis_stores(plan, write_output=True)
            self.assertEqual(before, outside.read_bytes())
            self.assertTrue(destination.is_symlink())

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "origin.sqlite3"
            bundle_id = _legacy_store(source)
            source.chmod(0o600)
            sidecar = Path(str(source) + "-wal")
            sidecar.write_bytes(b"live")
            sidecar.chmod(0o600)
            manifest = _manifest(
                root,
                ((USERNAME, source, bundle_id),),
                batch_games=1,
            )
            clone_root = root / "analysis"
            clone_root.mkdir(mode=0o700)
            clone_root.chmod(0o700)
            with self.assertRaises(CohortPerformanceSliceError):
                build_cohort_analysis_store_clone_plan(manifest, clone_root)

    def test_replace_and_object_new_public_emission_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest_value, clone_root, clone_plan = _fixture(root)
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
            plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
            )
            forged_window = replace(
                plan.windows[0],
                requested_positions_upper_bound=(
                    plan.windows[0].requested_positions_upper_bound + 1
                ),
            )
            forged = replace(plan, windows=(forged_window,))
            with self.assertRaises(CohortPerformanceSliceError):
                forged.to_mapping()
            forged_result = object.__new__(CohortPerformanceSliceResult)
            with self.assertRaises(CohortPerformanceSliceError):
                forged_result.to_mapping()
            forged_plan = object.__new__(CohortPerformanceSlicePlan)
            with self.assertRaises(CohortPerformanceSliceError):
                forged_plan.to_mapping()


if __name__ == "__main__":
    unittest.main()
