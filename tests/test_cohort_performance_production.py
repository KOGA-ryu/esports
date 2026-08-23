from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

from probability_lab import cli
from probability_lab import cohort_candidate_expansion_source_binding as binding_wrapper
from probability_lab import cohort_expanded_sources as expanded_sources
from probability_lab import cohort_performance_slices as slices
from probability_lab import cohort_performance_production as production
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortSourceContract,
)
from probability_lab.cohort_performance_production import (
    CohortPerformanceProductionSliceError,
    CohortPerformanceProductionSlicePermissions,
)
from probability_lab.cohort_performance_slices import (
    CohortPerformanceSliceError,
    CohortPerformanceSlicePermissions,
    CohortPerformanceSlicePolicy,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    snapshot_cohort_analysis_store_origins,
    prepare_cohort_analysis_stores,
)

from test_cohort_performance_slices import _fixture
from test_cohort_expanded_sources import _contract_fixture
from test_performance_evidence import RETRIEVED, _FakeEngine


class CohortPerformanceProductionTests(unittest.TestCase):
    def test_no_unvalidated_executor_bypass_is_exposed(self) -> None:
        self.assertFalse(
            hasattr(slices, "_execute_cohort_performance_slice_after_fresh_plan")
        )
        self.assertNotIn(
            "_capture_built_cohort_performance_slice_plan_witnesses",
            slices.__all__,
        )

    def _synthetic_ready_chain(self, root: Path):
        source, manifest, clone_root, clone_plan = _fixture(root)
        prepare_cohort_analysis_stores(clone_plan, write_output=True)
        contract = object.__new__(ExpandedCohortSourceContract)
        readiness = object.__new__(ExpandedCohortAnalysisReadiness)
        object.__setattr__(readiness, "source_contract", contract)
        object.__setattr__(readiness, "runtime_manifest", manifest)
        object.__setattr__(readiness, "performance_plan", object())
        return source, manifest, clone_root, contract, readiness

    def _complete_pending_clone_windows(self, clone_plan) -> None:
        plan = build_cohort_performance_slice_plan(
            clone_plan,
            clone_plan.clone_root / "analysis-manifest.json",
            slice_policy=CohortPerformanceSlicePolicy(max_windows_per_invocation=16),
        )
        engine = _FakeEngine(plan.analysis_manifest.engine.contract)
        result = execute_cohort_performance_slice(
            plan,
            permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
            engine_factory=lambda _: nullcontext(engine),  # type: ignore[arg-type]
            clock=lambda: RETRIEVED,
        )
        self.assertEqual(
            "verified-persisted-slice-after-explicit-request",
            result.mode,
        )
        return result

    def test_frozen_input_builder_consumes_fresh_binding_without_second_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _contract_fixture(root) as (manifest, binding, _contract):
                paths = {
                    item.player_id: item.path
                    for item in binding._operator_store_bindings
                }
                with (
                    patch.object(
                        binding_wrapper,
                        "_rebuild_cohort_candidate_expansion",
                        return_value=(
                            binding.source_plan.source_inventory,
                            binding.source_plan,
                        ),
                    ),
                    patch.object(
                        production,
                        "build_expanded_cohort_source_contract",
                        side_effect=AssertionError(
                            "fresh binding replayed before expanded derivation"
                        ),
                    ),
                ):
                    observed = production._build_source_contract_from_frozen_inputs(
                        manifest,
                        binding.policy,
                        paths,
                    )
                expected_id = _contract._unchecked_contract_id
                observed_id = observed._unchecked_contract_id

        self.assertEqual(expected_id, observed_id)
        self.assertNotIn(
            "_build_expanded_cohort_source_contract_from_validated_binding",
            expanded_sources.__all__,
        )

    def test_frozen_input_builder_missing_witness_falls_back_to_public_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with _contract_fixture(root) as (manifest, binding, _contract):
                paths = {
                    item.player_id: item.path
                    for item in binding._operator_store_bindings
                }
                with patch.object(
                    binding_wrapper,
                    "_rebuild_cohort_candidate_expansion",
                    return_value=(
                        binding.source_plan.source_inventory,
                        binding.source_plan,
                    ),
                ):
                    detached = (
                        binding_wrapper.build_cohort_candidate_expansion_source_binding(
                            manifest,
                            binding_policy=binding.policy,
                            operator_store_bindings=paths,
                        )
                    )
                original = production.build_expanded_cohort_source_contract
                with (
                    patch.object(
                        production,
                        "_build_cohort_candidate_expansion_source_binding_plan",
                        return_value=detached.binding_result.plan,
                    ),
                    patch.object(
                        production,
                        "build_expanded_cohort_source_contract",
                        wraps=original,
                    ) as replay,
                ):
                    observed = production._build_source_contract_from_frozen_inputs(
                        manifest,
                        binding.policy,
                        paths,
                    )
                observed_id = observed._unchecked_contract_id
                expected_id = _contract._unchecked_contract_id

        self.assertEqual(expected_id, observed_id)
        replay.assert_called_once_with(manifest, detached.binding_result.plan)

    def test_synthetic_runner_dry_run_and_explicit_permission_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            clone_plan = slices.build_cohort_analysis_store_clone_plan(
                manifest,
                clone_root,
            )
            seen: list[bool] = []

            def execute(plan, *, permissions):
                seen.append(permissions.allow_engine_writes)
                return slices.execute_cohort_performance_slice(
                    plan,
                    permissions=permissions,
                )

            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    production,
                    "execute_cohort_performance_slice",
                    side_effect=execute,
                ),
            ):
                result = production.run_cohort_performance_production_slice(
                    contract,
                    clone_root,
                )
                self._complete_pending_clone_windows(clone_plan)
                explicit = production.run_cohort_performance_production_slice(
                    contract,
                    clone_root,
                    permissions=CohortPerformanceProductionSlicePermissions(
                        allow_engine_writes=True
                    ),
                )
            self.assertEqual("dry-run-read-only", result.slice_result.mode)
            self.assertEqual("verified-no-pending-slice", explicit.slice_result.mode)
            self.assertTrue(explicit.engine_write_permission_requested)
            self.assertEqual([False, True], seen)

    def test_actual_synthetic_dry_runner_cannot_reach_engine_or_writers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    slices,
                    "_default_engine_factory",
                    side_effect=AssertionError("dry runner started engine"),
                ),
                patch.object(
                    slices,
                    "run_performance_batch",
                    side_effect=AssertionError("dry runner reached legacy writer"),
                ),
                patch.object(
                    slices,
                    "run_performance_source_batch",
                    side_effect=AssertionError("dry runner reached v2 writer"),
                ),
                patch.object(
                    slices,
                    "validate_cohort_performance_slice_plan",
                    side_effect=AssertionError(
                        "production runner replayed its freshly built slice plan"
                    ),
                ),
            ):
                result = production.run_cohort_performance_production_slice(
                    contract,
                    clone_root,
                )
            self.assertEqual("dry-run-read-only", result.slice_result.mode)

    def test_synthetic_runner_checks_origins_in_finally_after_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            actual_snapshot = production.snapshot_cohort_analysis_store_origins
            calls = 0

            def snapshots(plan):
                nonlocal calls
                calls += 1
                current = actual_snapshot(plan)
                if calls == 2:
                    return (replace(current[0], ctime_ns=current[0].ctime_ns + 1),)
                return current

            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(production, "snapshot_cohort_analysis_store_origins", side_effect=snapshots),
            ):
                with self.assertRaisesRegex(
                    CohortPerformanceProductionSliceError,
                    "origin stores changed",
                ):
                    production.run_cohort_performance_production_slice(
                        contract,
                        clone_root,
                    )
            self.assertEqual(2, calls)

    def test_postcondition_replacement_and_missing_origin_fail_without_path_leak(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)

            def replace_origin(plan, *, permissions):
                result = slices.execute_cohort_performance_slice(
                    plan,
                    permissions=permissions,
                )
                replacement = root / "replacement.sqlite3"
                replacement.write_bytes(source.read_bytes())
                replacement.chmod(0o600)
                source.unlink()
                replacement.rename(source)
                return result

            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    production,
                    "execute_cohort_performance_slice",
                    side_effect=replace_origin,
                ),
            ):
                with self.assertRaisesRegex(
                    CohortPerformanceProductionSliceError,
                    "origin stores changed",
                ):
                    production.run_cohort_performance_production_slice(
                        contract,
                        clone_root,
                    )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)

            def remove_origin(plan, *, permissions):
                result = slices.execute_cohort_performance_slice(
                    plan,
                    permissions=permissions,
                )
                source.unlink()
                return result

            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    production,
                    "execute_cohort_performance_slice",
                    side_effect=remove_origin,
                ),
            ):
                with self.assertRaises(CohortPerformanceProductionSliceError) as caught:
                    production.run_cohort_performance_production_slice(
                        contract,
                        clone_root,
                    )
            self.assertEqual("production origin postcondition failed", str(caught.exception))
            self.assertNotIn(str(source), str(caught.exception))

    def test_primary_and_postcondition_failures_are_both_retained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            snapshots = production.snapshot_cohort_analysis_store_origins
            calls = 0

            def postcondition_failure(plan):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return snapshots(plan)
                raise CohortPerformanceSliceError("origin store snapshot failed")

            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    production,
                    "execute_cohort_performance_slice",
                    side_effect=RuntimeError("primary failure"),
                ),
                patch.object(
                    production,
                    "snapshot_cohort_analysis_store_origins",
                    side_effect=postcondition_failure,
                ),
            ):
                with self.assertRaisesRegex(
                    CohortPerformanceProductionSliceError,
                    "operation and origin postcondition failed",
                ) as caught:
                    production.run_cohort_performance_production_slice(
                        contract,
                        clone_root,
                    )
            self.assertIsInstance(caught.exception.__cause__, ExceptionGroup)
            self.assertEqual(2, len(caught.exception.__cause__.exceptions))

    def test_primary_failure_and_changed_snapshot_are_both_retained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            snapshots = production.snapshot_cohort_analysis_store_origins
            calls = 0

            def changed_snapshot(plan):
                nonlocal calls
                calls += 1
                current = snapshots(plan)
                return (
                    (replace(current[0], ctime_ns=current[0].ctime_ns + 1),)
                    if calls == 2
                    else current
                )

            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    production,
                    "execute_cohort_performance_slice",
                    side_effect=RuntimeError("primary failure"),
                ),
                patch.object(
                    production,
                    "snapshot_cohort_analysis_store_origins",
                    side_effect=changed_snapshot,
                ),
            ):
                with self.assertRaisesRegex(
                    CohortPerformanceProductionSliceError,
                    "operation and origin postcondition failed",
                ) as caught:
                    production.run_cohort_performance_production_slice(
                        contract,
                        clone_root,
                    )
            self.assertIsInstance(caught.exception.__cause__, ExceptionGroup)
            self.assertEqual(2, len(caught.exception.__cause__.exceptions))

    def test_origin_receipts_bind_path_metadata_digest_and_sidecar_absence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest, _clone_root, plan = _fixture(root)
            first = snapshot_cohort_analysis_store_origins(plan)
            self.assertEqual(source, first[0].path)
            self.assertEqual(1, len(first))

            source.chmod(0o600)
            metadata_changed = snapshot_cohort_analysis_store_origins(plan)
            self.assertNotEqual(first, metadata_changed)

            replacement = root / "replacement.sqlite3"
            replacement.write_bytes(source.read_bytes())
            replacement.chmod(0o600)
            source.unlink()
            replacement.rename(source)
            rebound = snapshot_cohort_analysis_store_origins(plan)
            self.assertNotEqual(metadata_changed, rebound)

            sidecar = source.with_name(f"{source.name}-wal")
            sidecar.write_bytes(b"live")
            with self.assertRaises(CohortPerformanceSliceError):
                snapshot_cohort_analysis_store_origins(plan)

    def test_public_origin_snapshot_replays_evidence_members_not_just_structure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest, _clone_root, plan = _fixture(root)
            self.assertGreater(len(plan.entries[0].evidence_members), 1)
            forged_entry = replace(
                plan.entries[0],
                evidence_members=plan.entries[0].evidence_members[:1],
            )
            forged_plan = replace(plan, entries=(forged_entry,))
            forged_plan.__post_init__()

            with self.assertRaisesRegex(
                CohortPerformanceSliceError,
                "differs from source replay",
            ):
                snapshot_cohort_analysis_store_origins(forged_plan)

    def test_deterministic_selection_bounds_and_explicit_permission_are_typed(self) -> None:
        exact = ("window-a", "window-b")
        policy = CohortPerformanceSlicePolicy(
            max_windows_per_invocation=16,
            exact_window_ids=exact,
        )
        self.assertEqual(exact, policy.exact_window_ids)
        self.assertFalse(CohortPerformanceProductionSlicePermissions().allow_engine_writes)
        self.assertTrue(
            CohortPerformanceProductionSlicePermissions(
                allow_engine_writes=True
            ).allow_engine_writes
        )
        with self.assertRaises(CohortPerformanceSliceError):
            CohortPerformanceSlicePolicy(max_windows_per_invocation=17)
        with self.assertRaises(CohortPerformanceSliceError):
            CohortPerformanceSlicePolicy(
                max_windows_per_invocation=2,
                exact_window_ids=("window-b", "window-a"),
            )
        with self.assertRaises(CohortPerformanceProductionSliceError):
            CohortPerformanceProductionSlicePermissions(allow_engine_writes=1)  # type: ignore[arg-type]

    def test_snapshot_rejects_origin_byte_mutation_against_clone_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, _manifest, _clone_root, plan = _fixture(root)
            source.write_bytes(source.read_bytes() + b"mutation")
            source.chmod(0o600)
            with self.assertRaises(CohortPerformanceSliceError):
                snapshot_cohort_analysis_store_origins(plan)

    def test_cli_dry_run_passes_no_engine_permission_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            manifest = root / "manifest.json"
            policy = root / "policy.json"
            bindings = root / "bindings.json"
            clone_root = root / "analysis"
            clone_root.mkdir()
            before = tuple(root.iterdir())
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
                    "_run_cohort_performance_production_slice_mapping_from_frozen_inputs",
                    return_value={"mode": "dry-run-read-only"},
                ) as run,
            ):
                status = cli.main(
                    [
                        "run-chess-cohort-performance-slice",
                        "--manifest",
                        str(manifest),
                        "--binding-policy",
                        str(policy),
                        "--store-bindings",
                        str(bindings),
                        "--clone-root",
                        str(clone_root),
                    ]
                )
            self.assertEqual(0, status)
            self.assertEqual(before, tuple(root.iterdir()))
            self.assertFalse(run.call_args.kwargs["permissions"].allow_engine_writes)

    def test_same_call_mapping_matches_public_replay_without_replaying_twice(self) -> None:
        self.assertIsNone(production._PRODUCTION_RESULT_CAPTURE.get())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_content_mapping",
                    return_value={"synthetic": "contract"},
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_unchecked_contract_id",
                    new_callable=PropertyMock,
                    return_value="synthetic-contract-id",
                ),
                patch.object(
                    ExpandedCohortAnalysisReadiness,
                    "_content_mapping",
                    return_value={"synthetic": "readiness"},
                ),
            ):
                expected = production.run_cohort_performance_production_slice(
                    contract,
                    clone_root,
                ).to_mapping()
                with patch.object(
                    production,
                    "validate_cohort_performance_production_slice_result",
                    side_effect=AssertionError("same-call mapping replayed result"),
                ):
                    actual = production._run_cohort_performance_production_slice_mapping(
                        contract,
                        clone_root,
                    )
            self.assertEqual(expected, actual)
        self.assertIsNone(production._PRODUCTION_RESULT_CAPTURE.get())

    def test_forged_origin_snapshot_cannot_pass_its_typed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, _manifest, _clone_root, plan = _fixture(root)
            snapshot = snapshot_cohort_analysis_store_origins(plan)[0]
            with self.assertRaises(CohortPerformanceSliceError):
                replace(snapshot, path=Path("relative.sqlite3"))._mapping()
            forged = object.__new__(type(snapshot))
            with self.assertRaises((AttributeError, CohortPerformanceSliceError)):
                forged._mapping()

    def test_public_production_receipt_rejects_object_new_and_replaced_state(self) -> None:
        forged = object.__new__(production.CohortPerformanceProductionSliceResult)
        with self.assertRaises((AttributeError, CohortPerformanceProductionSliceError)):
            forged.to_mapping()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_content_mapping",
                    return_value={"synthetic": "contract"},
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_unchecked_contract_id",
                    new_callable=PropertyMock,
                    return_value="synthetic-contract-id",
                ),
                patch.object(
                    ExpandedCohortAnalysisReadiness,
                    "_content_mapping",
                    return_value={"synthetic": "readiness"},
                ),
            ):
                result = production.run_cohort_performance_production_slice(
                    contract,
                    clone_root,
                )
                mapping = result.to_mapping()
                self.assertEqual("dry-run-read-only", mapping["mode"])
                selected = mapping["selected"]
                expected_windows = result.slice_result.slice_plan.windows
                self.assertEqual(len(expected_windows), selected["window_count"])
                self.assertEqual(len(expected_windows), len(selected["windows"]))
                self.assertEqual(
                    [item.window_id for item in expected_windows],
                    [item["window_id"] for item in selected["windows"]],
                )
                self.assertNotIn("pending_game_ids", selected["windows"][0])
                self.assertNotIn(str(root), str(selected["windows"]))
                boundary = mapping["claim_boundary"]
                self.assertTrue(boundary["current_origin_store_bindings_verified"])
                self.assertTrue(
                    boundary["permissions_are_requests_not_side_effect_receipts"]
                )
                self.assertFalse(boundary["network_execution_history_attested"])
                self.assertFalse(boundary["origin_store_write_history_attested"])
                self.assertNotIn("network_requests", boundary)
                self.assertNotIn("origin_stores_written", boundary)
                self.assertNotIn("output_artifacts_written", boundary)
            with self.assertRaises(CohortPerformanceProductionSliceError):
                replace(
                    result,
                    engine_write_permission_requested=True,
                ).to_mapping()

    def test_persisted_receipt_emission_uses_persisted_replay_not_current_pending_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            _source, manifest, clone_root, contract, readiness = self._synthetic_ready_chain(root)
            clone_plan = slices.build_cohort_analysis_store_clone_plan(
                manifest,
                clone_root,
            )
            persisted_slice_result = self._complete_pending_clone_windows(clone_plan)
            origins = snapshot_cohort_analysis_store_origins(clone_plan)
            persisted = production.CohortPerformanceProductionSliceResult(
                source_contract=contract,
                readiness=readiness,
                clone_plan=clone_plan,
                slice_result=persisted_slice_result,
                origins_before=origins,
                origins_after=origins,
                engine_write_permission_requested=True,
            )
            with (
                patch.object(
                    production,
                    "_require_ready_runtime",
                    return_value=(contract, readiness, manifest),
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_content_mapping",
                    return_value={"synthetic": "contract"},
                ),
                patch.object(
                    ExpandedCohortSourceContract,
                    "_unchecked_contract_id",
                    new_callable=PropertyMock,
                    return_value="synthetic-contract-id",
                ),
                patch.object(
                    ExpandedCohortAnalysisReadiness,
                    "_content_mapping",
                    return_value={"synthetic": "readiness"},
                ),
            ):
                self.assertEqual(
                    "verified-persisted-slice-after-explicit-request",
                    persisted.to_mapping()["mode"],
                )
