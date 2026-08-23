"""Dry-run-default orchestration for one bounded expanded-cohort engine slice.

This module is intentionally a thin control-plane wrapper.  It rebuilds the
accepted frozen-source chain, refuses missing analysis clones, and delegates
the only possible writer to the existing bounded slice contract.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterator, Mapping

from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
)
from probability_lab.canonical import semantic_id
from probability_lab.cohort import CohortManifest
from probability_lab.cohort_candidate_expansion_source_binding import (
    _build_cohort_candidate_expansion_source_binding_plan,
    _capture_built_cohort_candidate_expansion_source_binding_plan_witnesses,
    _consume_fresh_cohort_source_binding_plan,
)
from probability_lab.cohort_expanded_sources import (
    ExpandedCohortAnalysisReadiness,
    ExpandedCohortError,
    ExpandedCohortSourceContract,
    _build_expanded_cohort_source_contract_from_validated_binding,
    _capture_built_expanded_source_contract_witnesses,
    build_expanded_cohort_analysis_readiness,
    build_expanded_cohort_source_contract,
)
from probability_lab.cohort_performance_slices import (
    MAX_SLICE_WINDOWS,
    CohortAnalysisOriginStoreSnapshot,
    CohortAnalysisStoreClonePlan,
    CohortPerformanceSliceError,
    CohortPerformanceSlicePermissions,
    CohortPerformanceSlicePolicy,
    CohortPerformanceSliceResult,
    _capture_built_cohort_performance_slice_plan_witnesses,
    _snapshot_cohort_analysis_store_origins_unchecked,
    build_cohort_analysis_store_clone_plan,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    validate_cohort_performance_slice_result,
)
from probability_lab.domain import DomainValidationError


# The public snapshot API performs a complete clone-plan source replay. This
# runner has already completed that replay immediately before each use, so its
# local seam keeps the before/after hot path to origin-only observations. The
# alias also gives tests one narrow postcondition fault-injection point.
snapshot_cohort_analysis_store_origins = (
    _snapshot_cohort_analysis_store_origins_unchecked
)


COHORT_PERFORMANCE_PRODUCTION_SLICE_VERSION: Final = (
    "chess-cohort-performance-production-slice-v1"
)


class CohortPerformanceProductionSliceError(DomainValidationError):
    """A production slice cannot prove its frozen read/write boundary."""


@dataclass(frozen=True, slots=True)
class CohortPerformanceProductionSlicePermissions:
    """Separate authority for the only operation that may write analysis rows."""

    allow_engine_writes: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_engine_writes) is not bool:
            raise CohortPerformanceProductionSliceError(
                "production engine-write permission is invalid"
            )


@dataclass(frozen=True, slots=True)
class CohortPerformanceProductionSliceResult:
    """Compact receipt for a fully rebuilt bounded production invocation."""

    source_contract: ExpandedCohortSourceContract
    readiness: ExpandedCohortAnalysisReadiness
    clone_plan: CohortAnalysisStoreClonePlan
    slice_result: CohortPerformanceSliceResult
    origins_before: tuple[CohortAnalysisOriginStoreSnapshot, ...]
    origins_after: tuple[CohortAnalysisOriginStoreSnapshot, ...]
    engine_write_permission_requested: bool
    contract_version: str = COHORT_PERFORMANCE_PRODUCTION_SLICE_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != COHORT_PERFORMANCE_PRODUCTION_SLICE_VERSION:
            raise CohortPerformanceProductionSliceError(
                "production slice version is unsupported"
            )
        if not isinstance(self.source_contract, ExpandedCohortSourceContract):
            raise CohortPerformanceProductionSliceError("source contract is not typed")
        if not isinstance(self.readiness, ExpandedCohortAnalysisReadiness):
            raise CohortPerformanceProductionSliceError("readiness is not typed")
        if not isinstance(self.clone_plan, CohortAnalysisStoreClonePlan):
            raise CohortPerformanceProductionSliceError("clone plan is not typed")
        if not isinstance(self.slice_result, CohortPerformanceSliceResult):
            raise CohortPerformanceProductionSliceError("slice result is not typed")
        if type(self.engine_write_permission_requested) is not bool:
            raise CohortPerformanceProductionSliceError(
                "engine-write permission state is invalid"
            )
        expected_engine_write_permission = (
            self.slice_result.mode
            != "dry-run-read-only"
        )
        if (
            self.engine_write_permission_requested
            != expected_engine_write_permission
        ):
            raise CohortPerformanceProductionSliceError(
                "engine-write permission differs from slice mode"
            )
        if (
            self.readiness.source_contract is not self.source_contract
            or self.readiness.runtime_manifest != self.clone_plan.source_manifest
            or self.slice_result.slice_plan.clone_plan is not self.clone_plan
            or self.slice_result.slice_plan.analysis_manifest
            != self.clone_plan.analysis_manifest
        ):
            raise CohortPerformanceProductionSliceError(
                "production receipt lineage is inconsistent"
            )
        if (
            type(self.origins_before) is not tuple
            or type(self.origins_after) is not tuple
            or len(self.origins_before) != len(self.clone_plan.entries)
            or self.origins_before != self.origins_after
            or any(
                not isinstance(item, CohortAnalysisOriginStoreSnapshot)
                for item in (*self.origins_before, *self.origins_after)
            )
        ):
            raise CohortPerformanceProductionSliceError(
                "origin snapshot receipt is incomplete or changed"
            )
        if tuple(item.username for item in self.origins_before) != tuple(
            item.username for item in self.clone_plan.entries
        ):
            raise CohortPerformanceProductionSliceError(
                "origin snapshots differ from clone plan"
            )

    def _content_mapping(self) -> dict[str, object]:
        plan = self.slice_result.slice_plan
        final = self.slice_result.final_performance_plan
        return {
            "analysis_manifest_id": self.clone_plan.analysis_manifest.manifest_id,
            "clone_plan_id": self.clone_plan._unchecked_plan_id,
            "contract_version": self.contract_version,
            "engine_write_permission_requested": (
                self.engine_write_permission_requested
            ),
            "expanded_readiness_id": self.readiness._unchecked_public_mapping()[
                "readiness_id"
            ],
            "expanded_source_contract_id": self.source_contract._unchecked_contract_id,
            "final_pending_game_count": final.pending_game_count,
            "mode": self.slice_result.mode,
            "origin_stores": [item._mapping() for item in self.origins_after],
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
                        "persistence_route": item.persistence_route,
                        "position_upper_bound": (
                            item.requested_positions_upper_bound
                        ),
                        "username": item.username,
                        "window_id": item.window_id,
                    }
                    for item in plan.windows
                ],
            },
            "slice_plan_id": plan._unchecked_plan_id,
            "slice_result_id": semantic_id(
                self.slice_result.contract_version,
                self.slice_result._content_mapping(),
            ),
            "total_pending_game_count_before": plan.performance_plan.pending_game_count,
        }

    def _performance_clone_write_status(self) -> str:
        if self.slice_result.mode == "dry-run-read-only":
            return "not-requested"
        if self.slice_result.mode == "verified-no-pending-slice":
            return "no-pending-state-verified"
        return "persisted-runs-replayed-and-verified"

    def _unchecked_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {
            "claim_boundary": {
                "analysis_clone_materialization_history_attested": False,
                "current_origin_store_bindings_verified": True,
                "derived_evidence_write_history_attested": False,
                "fitting_or_scoring_history_attested": False,
                "network_execution_history_attested": False,
                "origin_store_write_history_attested": False,
                "output_artifact_write_history_attested": False,
                "performance_analysis_clone_state": (
                    self._performance_clone_write_status()
                ),
                "permissions_are_requests_not_side_effect_receipts": True,
            },
            "result_id": semantic_id(
                COHORT_PERFORMANCE_PRODUCTION_SLICE_VERSION,
                content,
            ),
            **content,
        }

    @property
    def result_id(self) -> str:
        validate_cohort_performance_production_slice_result(self)
        return semantic_id(
            COHORT_PERFORMANCE_PRODUCTION_SLICE_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        """Return the receipt already replayed by :func:`run_*`.

        Public emission is intentionally expensive: it replays the complete
        retained-source/clone/slice chain and rechecks live origin bindings.
        Internal runner code uses private unchecked fields only after that
        boundary has been established.
        """

        validate_cohort_performance_production_slice_result(self)
        return self._unchecked_mapping()


@dataclass(frozen=True, slots=True)
class _CapturedProductionResult:
    """One same-call public mapping from a freshly completed invocation."""

    result: CohortPerformanceProductionSliceResult
    mapping: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.result, CohortPerformanceProductionSliceResult):
            raise CohortPerformanceProductionSliceError(
                "captured production result is not typed"
            )
        self.result.__post_init__()
        if not isinstance(self.mapping, Mapping):
            raise CohortPerformanceProductionSliceError(
                "captured production mapping is invalid"
            )


_PRODUCTION_RESULT_CAPTURE: ContextVar[list[_CapturedProductionResult] | None] = (
    ContextVar("cohort_performance_production_result_capture", default=None)
)


@contextmanager
def _capture_production_results() -> Iterator[list[_CapturedProductionResult]]:
    """Capture fresh result mappings only within one private lexical stack."""

    captured: list[_CapturedProductionResult] = []
    token = _PRODUCTION_RESULT_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _PRODUCTION_RESULT_CAPTURE.reset(token)


def _record_production_result(
    result: CohortPerformanceProductionSliceResult,
) -> None:
    captured = _PRODUCTION_RESULT_CAPTURE.get()
    if captured is not None:
        captured.append(
            _CapturedProductionResult(
                result=result,
                mapping=result._unchecked_mapping(),
            )
        )


def _require_ready_runtime(
    source_contract: ExpandedCohortSourceContract,
) -> tuple[ExpandedCohortSourceContract, ExpandedCohortAnalysisReadiness, CohortManifest]:
    try:
        readiness = build_expanded_cohort_analysis_readiness(source_contract)
        contract = readiness.source_contract
    except (ExpandedCohortError, CohortPerformanceSliceError) as exc:
        raise CohortPerformanceProductionSliceError(
            "expanded frozen-source replay failed"
        ) from exc
    if (
        readiness.routing_status != "cohort_routing_ready"
        or readiness.runtime_manifest is None
        or readiness.performance_plan is None
    ):
        raise CohortPerformanceProductionSliceError(
            "expanded readiness does not authorize a routable runtime manifest"
        )
    return contract, readiness, readiness.runtime_manifest


def validate_cohort_performance_production_slice_result(
    value: CohortPerformanceProductionSliceResult,
) -> CohortPerformanceProductionSliceResult:
    """Fail closed unless every public production receipt still replays."""

    if not isinstance(value, CohortPerformanceProductionSliceResult):
        raise CohortPerformanceProductionSliceError("production result is not typed")
    try:
        value.__post_init__()
        contract, readiness, runtime_manifest = _require_ready_runtime(
            value.source_contract
        )
        clone_plan = build_cohort_analysis_store_clone_plan(
            runtime_manifest,
            value.clone_plan.clone_root,
        )
        if clone_plan._content_mapping() != value.clone_plan._content_mapping():
            raise CohortPerformanceProductionSliceError(
                "production clone plan differs from complete replay"
            )
        current_before = snapshot_cohort_analysis_store_origins(clone_plan)
        if current_before != value.origins_before or current_before != value.origins_after:
            raise CohortPerformanceProductionSliceError(
                "production origin binding differs from receipt"
            )
        if value.slice_result.mode != "verified-persisted-slice-after-explicit-request":
            current_slice_plan = build_cohort_performance_slice_plan(
                clone_plan,
                clone_plan.clone_root / "analysis-manifest.json",
                slice_policy=value.slice_result.slice_plan.slice_policy,
                routing_policy=value.slice_result.slice_plan.routing_policy,
            )
            if (
                current_slice_plan._content_mapping()
                != value.slice_result.slice_plan._content_mapping()
            ):
                raise CohortPerformanceProductionSliceError(
                    "production slice plan differs from complete replay"
                )
        validate_cohort_performance_slice_result(value.slice_result)
        if (
            readiness._content_mapping() != value.readiness._content_mapping()
            or contract._content_mapping() != value.source_contract._content_mapping()
        ):
            raise CohortPerformanceProductionSliceError(
                "production expanded readiness differs from complete replay"
            )
    except CohortPerformanceProductionSliceError:
        raise
    except (AttributeError, DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortPerformanceProductionSliceError(
            "production result complete replay failed"
        ) from exc
    return value


def run_cohort_performance_production_slice(
    source_contract: ExpandedCohortSourceContract,
    clone_root: Path,
    *,
    exact_window_ids: tuple[str, ...] = (),
    max_windows: int = MAX_SLICE_WINDOWS,
    permissions: CohortPerformanceProductionSlicePermissions = (
        CohortPerformanceProductionSlicePermissions()
    ),
) -> CohortPerformanceProductionSliceResult:
    """Replay frozen inputs and dry-run or execute exactly one bounded slice.

    Analysis clones must already exist. The runner never creates them, never
    writes an origin, and never performs acquisition, derivation, reporting,
    fitting, or scoring. ``allow_engine_writes`` is the distinct explicit
    permission required before the delegated slice may append performance rows.
    """

    if not isinstance(permissions, CohortPerformanceProductionSlicePermissions):
        raise CohortPerformanceProductionSliceError(
            "production permissions are not typed"
        )
    permissions.__post_init__()
    if type(exact_window_ids) is not tuple or type(max_windows) is not int:
        raise CohortPerformanceProductionSliceError("production selection is invalid")
    contract, readiness, runtime_manifest = _require_ready_runtime(source_contract)
    try:
        clone_plan = build_cohort_analysis_store_clone_plan(runtime_manifest, clone_root)
        before = snapshot_cohort_analysis_store_origins(clone_plan)
    except CohortPerformanceSliceError as exc:
        raise CohortPerformanceProductionSliceError(
            "production origin precondition failed"
        ) from exc
    primary_failure: Exception | None = None
    slice_result: CohortPerformanceSliceResult | None = None
    try:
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
        after = snapshot_cohort_analysis_store_origins(clone_plan)
    except Exception as postcondition_failure:
        if primary_failure is not None:
            failures = ExceptionGroup(
                "production operation and origin postcondition failures",
                [primary_failure, postcondition_failure],
            )
            raise CohortPerformanceProductionSliceError(
                "production operation and origin postcondition failed"
            ) from failures
        raise CohortPerformanceProductionSliceError(
            "production origin postcondition failed"
        ) from postcondition_failure
    if before != after:
        postcondition_failure = CohortPerformanceProductionSliceError(
            "production origin binding changed"
        )
        if primary_failure is not None:
            failures = ExceptionGroup(
                "production operation and origin postcondition failures",
                [primary_failure, postcondition_failure],
            )
            raise CohortPerformanceProductionSliceError(
                "production operation and origin postcondition failed"
            ) from failures
        raise CohortPerformanceProductionSliceError(
            "origin stores changed across production invocation"
        )
    if primary_failure is not None:
        raise CohortPerformanceProductionSliceError(
            "production operation failed"
        ) from primary_failure
    if slice_result is None:
        raise CohortPerformanceProductionSliceError(
            "production operation produced no result"
        )
    result = CohortPerformanceProductionSliceResult(
        source_contract=contract,
        readiness=readiness,
        clone_plan=clone_plan,
        slice_result=slice_result,
        origins_before=before,
        origins_after=after,
        engine_write_permission_requested=permissions.allow_engine_writes,
    )
    _record_production_result(result)
    return result


def _run_cohort_performance_production_slice_mapping(
    source_contract: ExpandedCohortSourceContract,
    clone_root: Path,
    *,
    exact_window_ids: tuple[str, ...] = (),
    max_windows: int = MAX_SLICE_WINDOWS,
    permissions: CohortPerformanceProductionSlicePermissions = (
        CohortPerformanceProductionSlicePermissions()
    ),
) -> Mapping[str, object]:
    """Return the mapping captured by this exact completed invocation.

    This private CLI seam avoids a second immediate full replay. It accepts no
    preconstructed result and retains no witness after the lexical call.
    """

    with _capture_production_results() as captured:
        result = run_cohort_performance_production_slice(
            source_contract,
            clone_root,
            exact_window_ids=exact_window_ids,
            max_windows=max_windows,
            permissions=permissions,
        )
    matching = tuple(item for item in captured if item.result is result)
    if len(matching) != 1:
        raise CohortPerformanceProductionSliceError(
            "production invocation did not emit one lexical result witness"
        )
    return matching[0].mapping


def _build_source_contract_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
) -> ExpandedCohortSourceContract:
    if not isinstance(base_manifest, CohortManifest):
        raise CohortPerformanceProductionSliceError("base manifest is not typed")
    if not isinstance(binding_policy, CandidateExpansionSourceBindingPolicy):
        raise CohortPerformanceProductionSliceError("binding policy is not typed")
    try:
        with _capture_built_cohort_candidate_expansion_source_binding_plan_witnesses():
            binding_plan = _build_cohort_candidate_expansion_source_binding_plan(
                base_manifest,
                binding_policy=binding_policy,
                operator_store_bindings=operator_store_bindings,
            )
            fresh_plan = _consume_fresh_cohort_source_binding_plan(
                base_manifest,
                binding_plan,
            )
            source_contract = (
                _build_expanded_cohort_source_contract_from_validated_binding(
                    base_manifest,
                    fresh_plan,
                )
                if fresh_plan is not None
                else build_expanded_cohort_source_contract(
                    base_manifest,
                    binding_plan,
                )
            )
    except (DomainValidationError, ValueError, TypeError) as exc:
        raise CohortPerformanceProductionSliceError(
            "base manifest/binding replay failed"
        ) from exc
    return source_contract


def run_cohort_performance_production_slice_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    *,
    exact_window_ids: tuple[str, ...] = (),
    max_windows: int = MAX_SLICE_WINDOWS,
    permissions: CohortPerformanceProductionSlicePermissions = (
        CohortPerformanceProductionSlicePermissions()
    ),
) -> CohortPerformanceProductionSliceResult:
    """Rebuild the exact binding contract before one production invocation."""

    with _capture_built_expanded_source_contract_witnesses():
        source_contract = _build_source_contract_from_frozen_inputs(
            base_manifest,
            binding_policy,
            operator_store_bindings,
        )
        return run_cohort_performance_production_slice(
            source_contract,
            clone_root,
            exact_window_ids=exact_window_ids,
            max_windows=max_windows,
            permissions=permissions,
        )


def _run_cohort_performance_production_slice_mapping_from_frozen_inputs(
    base_manifest: CohortManifest,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path],
    clone_root: Path,
    *,
    exact_window_ids: tuple[str, ...] = (),
    max_windows: int = MAX_SLICE_WINDOWS,
    permissions: CohortPerformanceProductionSlicePermissions = (
        CohortPerformanceProductionSlicePermissions()
    ),
) -> Mapping[str, object]:
    """Rebuild frozen bindings and emit one same-call production mapping."""

    with _capture_built_expanded_source_contract_witnesses():
        source_contract = _build_source_contract_from_frozen_inputs(
            base_manifest,
            binding_policy,
            operator_store_bindings,
        )
        return _run_cohort_performance_production_slice_mapping(
            source_contract,
            clone_root,
            exact_window_ids=exact_window_ids,
            max_windows=max_windows,
            permissions=permissions,
        )


__all__ = [
    "COHORT_PERFORMANCE_PRODUCTION_SLICE_VERSION",
    "CohortPerformanceProductionSliceError",
    "CohortPerformanceProductionSlicePermissions",
    "CohortPerformanceProductionSliceResult",
    "run_cohort_performance_production_slice",
    "run_cohort_performance_production_slice_from_frozen_inputs",
    "validate_cohort_performance_production_slice_result",
]
