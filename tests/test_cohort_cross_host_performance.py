from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from probability_lab import cli
from probability_lab import cohort_cross_host_performance as cross_host
from probability_lab import cohort_performance_slices as slices
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortSourceContract,
)
from probability_lab.cohort_performance_slices import (
    CohortPerformanceSlicePermissions,
    build_cohort_analysis_store_clone_plan,
    prepare_cohort_analysis_stores,
)

from test_cohort_performance_slices import _fixture
from test_performance_evidence import RETRIEVED, _FakeEngine


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> tuple[int, int, int, int, int, int, str]:
    metadata = path.stat()
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        _sha(path),
    )


class CrossHostCohortPerformanceTests(unittest.TestCase):
    def _chain(self, root: Path):
        source, manifest, clone_root, _ = _fixture(root)
        engine = root / "linux-stockfish"
        engine.write_bytes(b"host-specific executable\n")
        engine.chmod(0o700)
        contract = object.__new__(ExpandedCohortSourceContract)
        readiness = object.__new__(ExpandedCohortAnalysisReadiness)
        object.__setattr__(readiness, "source_contract", contract)
        object.__setattr__(readiness, "runtime_manifest", manifest)
        object.__setattr__(readiness, "performance_plan", object())
        object.__setattr__(readiness, "routing_status", "cohort_routing_ready")
        return source, manifest, clone_root, engine, contract, readiness

    def _patch_chain(self, contract, readiness, manifest):
        return (
            patch.object(
                cross_host,
                "_build_source_contract_from_frozen_inputs",
                return_value=contract,
            ),
            patch.object(
                cross_host,
                "_require_ready_runtime",
                return_value=(contract, readiness, manifest),
            ),
        )

    def _prepare_analysis(self, manifest, clone_root: Path, engine: Path):
        runtime = cross_host._analysis_runtime_manifest(manifest, engine)
        plan = build_cohort_analysis_store_clone_plan(runtime, clone_root)
        prepare_cohort_analysis_stores(plan, write_output=True)
        return plan

    def test_dry_run_separates_engines_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, engine, contract, readiness = self._chain(root)
            prepared = self._prepare_analysis(manifest, clone_root, engine)
            clone = clone_root / prepared.entries[0].destination_name
            before = (_binding(source), _binding(clone))
            source_patch, ready_patch = self._patch_chain(contract, readiness, manifest)
            with (
                source_patch,
                ready_patch,
                patch.object(
                    slices,
                    "run_performance_batch",
                    side_effect=AssertionError("dry run reached a writer"),
                ),
                patch.object(
                    slices,
                    "run_performance_source_batch",
                    side_effect=AssertionError("dry run reached a writer"),
                ),
            ):
                result = cross_host.run_cross_host_cohort_performance_from_frozen_inputs(
                    manifest,
                    object(),  # frozen builder is replaced by the synthetic chain
                    {},
                    clone_root,
                    engine,
                )
            after = (_binding(source), _binding(clone))
            self.assertEqual(before, after)
            self.assertEqual("dry-run-read-only", result.slice_result.mode)
            self.assertNotEqual(
                manifest.engine.contract.config_id,
                result.analysis_runtime_manifest.engine.contract.config_id,
            )
            self.assertEqual(
                _sha(engine),
                result.analysis_runtime_manifest.engine.contract.engine_binary_sha256,
            )
            self.assertEqual(manifest.players, result.analysis_runtime_manifest.players)

            with (
                patch.object(
                    ExpandedCohortAnalysisReadiness,
                    "_unchecked_public_mapping",
                    return_value={"readiness_id": "synthetic-readiness"},
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_unchecked_contract_id",
                    new_callable=PropertyMock,
                    return_value="synthetic-source-contract",
                ),
            ):
                mapping = result.to_mapping()
            self.assertNotIn(str(root), json.dumps(mapping, sort_keys=True))
            self.assertFalse(mapping["permissions"]["allow_engine_writes"])

    def test_clone_preparation_is_independent_from_engine_permission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, engine, contract, readiness = self._chain(root)
            source_before = _binding(source)
            source_patch, ready_patch = self._patch_chain(contract, readiness, manifest)
            with source_patch, ready_patch:
                result = cross_host.run_cross_host_cohort_performance_from_frozen_inputs(
                    manifest,
                    object(),
                    {},
                    clone_root,
                    engine,
                    permissions=cross_host.CrossHostCohortPerformancePermissions(
                        prepare_analysis_clones=True
                    ),
                )
            self.assertEqual("prepared-or-exactly-reused", result.clone_status)
            self.assertEqual("dry-run-read-only", result.slice_result.mode)
            self.assertTrue((clone_root / "analysis-manifest.json").is_file())
            self.assertEqual(source_before, _binding(source))

    def test_explicit_execution_uses_one_slice_and_verifies_pending_delta(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, engine, contract, readiness = self._chain(root)
            self._prepare_analysis(manifest, clone_root, engine)
            calls = 0

            def execute(plan, *, permissions):
                nonlocal calls
                calls += 1
                self.assertTrue(permissions.allow_engine_writes)
                fake = _FakeEngine(plan.analysis_manifest.engine.contract)
                return slices.execute_cohort_performance_slice(
                    plan,
                    permissions=CohortPerformanceSlicePermissions(
                        allow_engine_writes=True
                    ),
                    engine_factory=lambda _: nullcontext(fake),  # type: ignore[arg-type]
                    clock=lambda: RETRIEVED,
                )

            source_patch, ready_patch = self._patch_chain(contract, readiness, manifest)
            with (
                source_patch,
                ready_patch,
                patch.object(
                    cross_host,
                    "execute_cohort_performance_slice",
                    side_effect=execute,
                ),
            ):
                result = cross_host.run_cross_host_cohort_performance_from_frozen_inputs(
                    manifest,
                    object(),
                    {},
                    clone_root,
                    engine,
                    permissions=cross_host.CrossHostCohortPerformancePermissions(
                        allow_engine_writes=True
                    ),
                )
            self.assertEqual(1, calls)
            self.assertEqual(
                "verified-persisted-slice-after-explicit-request",
                result.slice_result.mode,
            )
            analysed = sum(
                item.analysed_game_count for item in result.slice_result.executions
            )
            self.assertGreater(analysed, 0)
            self.assertEqual(
                result.slice_result.slice_plan.performance_plan.pending_game_count
                - analysed,
                result.slice_result.final_performance_plan.pending_game_count,
            )
            self.assertEqual(_sha(source), result.origins_after[0].sha256)

    def test_foreign_clone_manifest_and_noncanonical_engine_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, engine, contract, readiness = self._chain(root)
            selection_plan = build_cohort_analysis_store_clone_plan(manifest, clone_root)
            prepare_cohort_analysis_stores(selection_plan, write_output=True)
            source_patch, ready_patch = self._patch_chain(contract, readiness, manifest)
            with source_patch, ready_patch:
                with self.assertRaises(cross_host.CrossHostCohortPerformanceError):
                    cross_host.run_cross_host_cohort_performance_from_frozen_inputs(
                        manifest,
                        object(),
                        {},
                        clone_root,
                        engine,
                    )

            nested = root / "nested"
            nested.mkdir()
            noncanonical = nested / ".." / engine.name
            with self.assertRaisesRegex(
                cross_host.CrossHostCohortPerformanceError,
                "canonical and direct",
            ):
                cross_host._analysis_runtime_manifest(manifest, noncanonical)
            with self.assertRaises(cross_host.CrossHostCohortPerformanceError):
                cross_host.CrossHostCohortPerformancePermissions(
                    prepare_analysis_clones=1  # type: ignore[arg-type]
                )

    def test_origin_drift_is_checked_after_a_failed_or_successful_operation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, engine, contract, readiness = self._chain(root)
            self._prepare_analysis(manifest, clone_root, engine)

            def mutate_origin(plan, *, permissions):
                result = slices.execute_cohort_performance_slice(
                    plan,
                    permissions=permissions,
                )
                source.write_bytes(source.read_bytes() + b"changed")
                source.chmod(0o600)
                return result

            source_patch, ready_patch = self._patch_chain(contract, readiness, manifest)
            with (
                source_patch,
                ready_patch,
                patch.object(
                    cross_host,
                    "execute_cohort_performance_slice",
                    side_effect=mutate_origin,
                ),
            ):
                with self.assertRaisesRegex(
                    cross_host.CrossHostCohortPerformanceError,
                    "origin",
                ):
                    cross_host.run_cross_host_cohort_performance_from_frozen_inputs(
                        manifest,
                        object(),
                        {},
                        clone_root,
                        engine,
                    )

    def test_cli_is_dry_by_default_and_forwards_explicit_permissions(self) -> None:
        class _Result:
            def to_mapping(self):
                return {"mode": "dry-run-read-only"}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            paths = {
                name: root / name
                for name in ("manifest", "policy", "bindings", "clones", "engine")
            }
            with (
                patch.object(cli, "load_cohort_manifest", return_value=object()),
                patch.object(
                    cli,
                    "load_candidate_expansion_source_binding_policy",
                    return_value=object(),
                ),
                patch.object(
                    cli,
                    "load_candidate_expansion_operator_store_bindings",
                    return_value={},
                ),
                patch.object(
                    cli,
                    "run_cross_host_cohort_performance_from_frozen_inputs",
                    return_value=_Result(),
                ) as run,
            ):
                status = cli.main(
                    [
                        "run-chess-cohort-cross-host-performance",
                        "--manifest",
                        str(paths["manifest"]),
                        "--binding-policy",
                        str(paths["policy"]),
                        "--store-bindings",
                        str(paths["bindings"]),
                        "--clone-root",
                        str(paths["clones"]),
                        "--analysis-engine",
                        str(paths["engine"]),
                        "--prepare-analysis-clones",
                        "--allow-engine-writes",
                    ]
                )
            self.assertEqual(0, status)
            permissions = run.call_args.kwargs["permissions"]
            self.assertTrue(permissions.prepare_analysis_clones)
            self.assertTrue(permissions.allow_engine_writes)


if __name__ == "__main__":
    unittest.main()
