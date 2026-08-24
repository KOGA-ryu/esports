"""Lean cross-host orchestration for bounded cohort performance analysis.

Selection provenance remains bound to the engine evidence in the frozen source
contract.  A separately hashed local engine is used only for an independent
analysis workspace.  The runner is dry-run by default and delegates all writes
to the existing clone and bounded-slice APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Mapping

from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
)
from probability_lab.cohort import CohortEngine, CohortManifest
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortSourceContract,
    _capture_built_expanded_source_contract_witnesses,
)
from probability_lab.cohort_performance_production import (
    _build_source_contract_from_frozen_inputs,
    _require_ready_runtime,
)
from probability_lab.cohort_performance_slices import (
    MAX_SLICE_WINDOWS,
    CohortAnalysisOriginStoreSnapshot,
    CohortAnalysisStoreClonePlan,
    CohortPerformanceSlicePermissions,
    CohortPerformanceSlicePolicy,
    CohortPerformanceSliceResult,
    _capture_built_cohort_performance_slice_plan_witnesses,
    _snapshot_cohort_analysis_store_origins_unchecked,
    build_cohort_analysis_store_clone_plan,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    prepare_cohort_analysis_stores,
)
from probability_lab.domain import DomainValidationError
from probability_lab.stockfish import StockfishConfig, binary_sha256


CROSS_HOST_COHORT_PERFORMANCE_VERSION: Final = (
    "chess-cohort-cross-host-performance-session-v1"
)


class CrossHostCohortPerformanceError(DomainValidationError):
    """A cross-host analysis session could not preserve its boundaries."""


@dataclass(frozen=True, slots=True)
class CrossHostCohortPerformancePermissions:
    """Independent permissions for clone preparation and engine writes."""

    prepare_analysis_clones: bool = False
    allow_engine_writes: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.prepare_analysis_clones) is not bool
            or type(self.allow_engine_writes) is not bool
        ):
            raise CrossHostCohortPerformanceError(
                "cross-host permissions must be exact booleans"
            )


def _engine_only_manifest_change(
    selection: CohortManifest,
    analysis: CohortManifest,
) -> bool:
    selection_contract = selection.engine.contract
    analysis_contract = analysis.engine.contract
    return (
        replace(analysis, engine=selection.engine) == selection
        and analysis.engine.timeout_seconds == selection.engine.timeout_seconds
        and replace(
            analysis_contract,
            engine_binary_sha256=selection_contract.engine_binary_sha256,
            engine_resolved_path=selection_contract.engine_resolved_path,
        )
        == selection_contract
    )


def _analysis_runtime_manifest(
    selection: CohortManifest,
    analysis_engine_path: Path,
) -> CohortManifest:
    if not isinstance(analysis_engine_path, Path) or not analysis_engine_path.is_absolute():
        raise CrossHostCohortPerformanceError(
            "analysis engine must be an absolute Path"
        )
    selection_contract = selection.engine.contract
    try:
        config = StockfishConfig(
            engine_path=analysis_engine_path,
            node_limit=selection_contract.node_limit,
            hash_mebibytes=selection_contract.hash_mebibytes,
            timeout_seconds=selection.engine.timeout_seconds,
        )
        resolved_path = config.engine_path
        if resolved_path != analysis_engine_path:
            raise CrossHostCohortPerformanceError(
                "analysis engine path must already be canonical and direct"
            )
        analysis_contract = replace(
            selection_contract,
            engine_binary_sha256=binary_sha256(resolved_path),
            engine_resolved_path=str(resolved_path),
        )
        analysis = replace(
            selection,
            engine=CohortEngine(
                contract=analysis_contract,
                timeout_seconds=selection.engine.timeout_seconds,
            ),
        )
    except CrossHostCohortPerformanceError:
        raise
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CrossHostCohortPerformanceError(
            "analysis engine could not be pinned"
        ) from exc
    if not _engine_only_manifest_change(selection, analysis):
        raise CrossHostCohortPerformanceError(
            "analysis runtime changed more than the engine binding"
        )
    return analysis


@dataclass(frozen=True, slots=True)
class CrossHostCohortPerformanceResult:
    """Same-call operational summary; deliberately not a durable receipt."""

    source_contract: ExpandedCohortSourceContract = field(repr=False, compare=False)
    selection_readiness: ExpandedCohortAnalysisReadiness = field(
        repr=False, compare=False
    )
    analysis_runtime_manifest: CohortManifest = field(repr=False, compare=False)
    clone_plan: CohortAnalysisStoreClonePlan = field(repr=False, compare=False)
    slice_result: CohortPerformanceSliceResult = field(repr=False, compare=False)
    origins_before: tuple[CohortAnalysisOriginStoreSnapshot, ...] = field(
        repr=False, compare=False
    )
    origins_after: tuple[CohortAnalysisOriginStoreSnapshot, ...] = field(
        repr=False, compare=False
    )
    permissions: CrossHostCohortPerformancePermissions
    clone_status: str
    contract_version: str = CROSS_HOST_COHORT_PERFORMANCE_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CROSS_HOST_COHORT_PERFORMANCE_VERSION:
            raise CrossHostCohortPerformanceError(
                "cross-host session version is unsupported"
            )
        if not isinstance(self.permissions, CrossHostCohortPerformancePermissions):
            raise CrossHostCohortPerformanceError(
                "cross-host permissions are not typed"
            )
        self.permissions.__post_init__()
        selection = self.selection_readiness.runtime_manifest
        if (
            not isinstance(self.source_contract, ExpandedCohortSourceContract)
            or not isinstance(
                self.selection_readiness, ExpandedCohortAnalysisReadiness
            )
            or not isinstance(selection, CohortManifest)
            or self.selection_readiness.source_contract is not self.source_contract
            or self.selection_readiness.routing_status != "cohort_routing_ready"
            or not isinstance(self.analysis_runtime_manifest, CohortManifest)
            or not _engine_only_manifest_change(
                selection, self.analysis_runtime_manifest
            )
        ):
            raise CrossHostCohortPerformanceError(
                "cross-host selection and analysis lineage disagree"
            )
        if (
            not isinstance(self.clone_plan, CohortAnalysisStoreClonePlan)
            or self.clone_plan.source_manifest is not self.analysis_runtime_manifest
            or not isinstance(self.slice_result, CohortPerformanceSliceResult)
            or self.slice_result.slice_plan.clone_plan is not self.clone_plan
            or self.slice_result.slice_plan.analysis_manifest
            != self.clone_plan.analysis_manifest
        ):
            raise CrossHostCohortPerformanceError(
                "cross-host clone and slice lineage disagree"
            )
        expected_clone_status = (
            "prepared-or-exactly-reused"
            if self.permissions.prepare_analysis_clones
            else "existing-exact-clones-verified"
        )
        if self.clone_status != expected_clone_status:
            raise CrossHostCohortPerformanceError(
                "cross-host clone status differs from permission"
            )
        if (
            type(self.origins_before) is not tuple
            or type(self.origins_after) is not tuple
            or self.origins_before != self.origins_after
            or len(self.origins_before) != len(self.clone_plan.entries)
            or tuple(item.username for item in self.origins_before)
            != tuple(item.username for item in self.clone_plan.entries)
        ):
            raise CrossHostCohortPerformanceError(
                "cross-host origin snapshots are incomplete or changed"
            )
        if self.permissions.allow_engine_writes:
            allowed_modes = {
                "verified-no-pending-slice",
                "verified-persisted-slice-after-explicit-request",
            }
        else:
            allowed_modes = {"dry-run-read-only"}
        if self.slice_result.mode not in allowed_modes:
            raise CrossHostCohortPerformanceError(
                "cross-host result mode differs from engine permission"
            )

    def to_mapping(self) -> dict[str, object]:
        """Return a compact deterministic display mapping without replay."""

        self.__post_init__()
        selection = self.selection_readiness.runtime_manifest
        assert selection is not None
        plan = self.slice_result.slice_plan
        final = self.slice_result.final_performance_plan
        readiness_id = self.selection_readiness._unchecked_public_mapping()[
            "readiness_id"
        ]
        return {
            "analysis": {
                "engine_binary_sha256": (
                    self.analysis_runtime_manifest.engine.contract.engine_binary_sha256
                ),
                "engine_config_id": (
                    self.analysis_runtime_manifest.engine.contract.config_id
                ),
                "manifest_id": self.analysis_runtime_manifest.manifest_id,
            },
            "claim_boundary": {
                "analysis_clones_present_after_session": True,
                "engine_execution_completed": bool(self.slice_result.executions),
                "fitting_scoring_or_holdout_use": False,
                "network_requests": 0,
                "origin_sources_unchanged_during_session": True,
                "selection_engine_evidence_relabelled_as_analysis_engine": False,
                "summary_is_same_call_observation_not_authenticated_artifact": True,
            },
            "clone": {
                "clone_count": len(self.clone_plan.entries),
                "plan_id": self.clone_plan._unchecked_plan_id,
                "status": self.clone_status,
            },
            "contract_version": self.contract_version,
            "executions": [
                item._unchecked_mapping() for item in self.slice_result.executions
            ],
            "mode": self.slice_result.mode,
            "origins": [item._mapping() for item in self.origins_after],
            "pending": {
                "after": final.pending_game_count,
                "before": plan.performance_plan.pending_game_count,
            },
            "permissions": {
                "allow_engine_writes": self.permissions.allow_engine_writes,
                "prepare_analysis_clones": (
                    self.permissions.prepare_analysis_clones
                ),
            },
            "selected": {
                "game_count": sum(len(item.pending_game_ids) for item in plan.windows),
                "position_upper_bound": sum(
                    item.requested_positions_upper_bound for item in plan.windows
                ),
                "window_count": len(plan.windows),
                "windows": [
                    {
                        "bundle_id": item.bundle_id,
                        "game_count": len(item.pending_game_ids),
                        "game_offset": item.game_offset,
                        "month": item.month,
                        "position_upper_bound": item.requested_positions_upper_bound,
                        "username": item.username,
                        "window_id": item.window_id,
                    }
                    for item in plan.windows
                ],
            },
            "selection": {
                "engine_binary_sha256": (
                    selection.engine.contract.engine_binary_sha256
                ),
                "engine_config_id": selection.engine.contract.config_id,
                "manifest_id": selection.manifest_id,
                "readiness_id": readiness_id,
                "source_contract_id": self.source_contract._unchecked_contract_id,
            },
            "slice_plan_id": plan._unchecked_plan_id,
        }


def _snapshot_origins(
    plan: CohortAnalysisStoreClonePlan,
) -> tuple[CohortAnalysisOriginStoreSnapshot, ...]:
    try:
        return _snapshot_cohort_analysis_store_origins_unchecked(plan)
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CrossHostCohortPerformanceError(
            "cross-host origin snapshot failed"
        ) from exc


def run_cross_host_cohort_performance_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    analysis_engine_path: Path,
    *,
    exact_window_ids: tuple[str, ...] = (),
    max_windows: int = MAX_SLICE_WINDOWS,
    permissions: CrossHostCohortPerformancePermissions = (
        CrossHostCohortPerformancePermissions()
    ),
) -> CrossHostCohortPerformanceResult:
    """Prepare, dry-run, or execute one bounded cross-host engine session.

    The frozen input replay always uses its accepted selection engine.  The
    local engine path changes only the analysis workspace manifest.  Up to 16
    exact windows share the one authenticated slice plan and one engine context.
    """

    if not isinstance(permissions, CrossHostCohortPerformancePermissions):
        raise CrossHostCohortPerformanceError(
            "cross-host permissions are not typed"
        )
    permissions.__post_init__()
    if type(exact_window_ids) is not tuple or type(max_windows) is not int:
        raise CrossHostCohortPerformanceError(
            "cross-host window selection is invalid"
        )
    try:
        with _capture_built_expanded_source_contract_witnesses():
            source_contract = _build_source_contract_from_frozen_inputs(
                base_manifest,
                binding_policy,
                operator_store_bindings,
            )
            source_contract, readiness, selection_manifest = _require_ready_runtime(
                source_contract
            )
        analysis_manifest = _analysis_runtime_manifest(
            selection_manifest,
            analysis_engine_path,
        )
        clone_plan = build_cohort_analysis_store_clone_plan(
            analysis_manifest,
            clone_root,
        )
        origins_before = _snapshot_origins(clone_plan)
    except CrossHostCohortPerformanceError:
        raise
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CrossHostCohortPerformanceError(
            "cross-host frozen-input preparation failed"
        ) from exc

    primary_failure: Exception | None = None
    slice_result: CohortPerformanceSliceResult | None = None
    try:
        if permissions.prepare_analysis_clones:
            prepare_cohort_analysis_stores(clone_plan, write_output=True)
        policy = CohortPerformanceSlicePolicy(
            max_windows_per_invocation=max_windows,
            exact_window_ids=exact_window_ids,
        )
        with _capture_built_cohort_performance_slice_plan_witnesses():
            slice_plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_root / "analysis-manifest.json",
                slice_policy=policy,
            )
            slice_result = execute_cohort_performance_slice(
                slice_plan,
                permissions=CohortPerformanceSlicePermissions(
                    allow_engine_writes=permissions.allow_engine_writes
                ),
            )
    except Exception as exc:
        primary_failure = exc

    try:
        origins_after = _snapshot_origins(clone_plan)
    except Exception as postcondition_failure:
        if primary_failure is not None:
            raise CrossHostCohortPerformanceError(
                "cross-host operation and origin postcondition failed"
            ) from ExceptionGroup(
                "cross-host operation and origin postcondition failures",
                [primary_failure, postcondition_failure],
            )
        raise
    if origins_before != origins_after:
        changed = CrossHostCohortPerformanceError(
            "origin stores changed during cross-host session"
        )
        if primary_failure is not None:
            raise CrossHostCohortPerformanceError(
                "cross-host operation and origin postcondition failed"
            ) from ExceptionGroup(
                "cross-host operation and origin postcondition failures",
                [primary_failure, changed],
            )
        raise changed
    if primary_failure is not None:
        raise CrossHostCohortPerformanceError(
            "cross-host operation failed"
        ) from primary_failure
    if slice_result is None:
        raise CrossHostCohortPerformanceError(
            "cross-host operation produced no slice result"
        )
    return CrossHostCohortPerformanceResult(
        source_contract=source_contract,
        selection_readiness=readiness,
        analysis_runtime_manifest=analysis_manifest,
        clone_plan=clone_plan,
        slice_result=slice_result,
        origins_before=origins_before,
        origins_after=origins_after,
        permissions=permissions,
        clone_status=(
            "prepared-or-exactly-reused"
            if permissions.prepare_analysis_clones
            else "existing-exact-clones-verified"
        ),
    )


__all__ = [
    "CROSS_HOST_COHORT_PERFORMANCE_VERSION",
    "CrossHostCohortPerformanceError",
    "CrossHostCohortPerformancePermissions",
    "CrossHostCohortPerformanceResult",
    "run_cross_host_cohort_performance_from_frozen_inputs",
]
