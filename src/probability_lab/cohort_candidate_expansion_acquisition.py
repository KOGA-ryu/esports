"""Frozen-manifest orchestration for fixed-month expansion acquisition."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from probability_lab.candidate_expansion import (
    CandidateExpansionBounds,
    CandidateExpansionPolicy,
    DEFAULT_CANDIDATE_EXPANSION_POLICY,
)
from probability_lab.candidate_expansion_acquisition import (
    CollectorFactory,
    CandidateExpansionAcquisitionError,
    CandidateExpansionAcquisitionPermissions,
    CandidateExpansionAcquisitionPolicy,
    CandidateExpansionAcquisitionResult,
    DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY,
    execute_candidate_expansion_acquisition,
)
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
)
from probability_lab.cohort import CohortManifest, load_cohort_manifest
from probability_lab.cohort_candidate_expansion import (
    _rebuild_cohort_candidate_expansion,
)
from probability_lab.domain import DomainValidationError


class CohortCandidateExpansionAcquisitionError(DomainValidationError):
    """A manifest-replayed fixed-month acquisition workflow failed."""


def execute_cohort_candidate_expansion_acquisition(
    manifest: CohortManifest,
    *,
    checkpoint_directory: Path,
    expansion_policy: CandidateExpansionPolicy = (
        DEFAULT_CANDIDATE_EXPANSION_POLICY
    ),
    expansion_bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
    binding_policy: CandidateExpansionSourceBindingPolicy = (
        CandidateExpansionSourceBindingPolicy()
    ),
    acquisition_policy: CandidateExpansionAcquisitionPolicy = (
        DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY
    ),
    operator_store_bindings: Mapping[str, Path] | None = None,
    permissions: CandidateExpansionAcquisitionPermissions = (
        CandidateExpansionAcquisitionPermissions()
    ),
    collector_factory: CollectorFactory | None = None,
) -> CandidateExpansionAcquisitionResult:
    """Rebuild the candidate plan, then collect only its fixed selected units."""

    if not isinstance(manifest, CohortManifest):
        raise CohortCandidateExpansionAcquisitionError(
            "acquisition manifest must be typed"
        )
    try:
        _, expansion_plan = _rebuild_cohort_candidate_expansion(
            manifest,
            policy=expansion_policy,
            bounds=expansion_bounds,
        )
        return execute_candidate_expansion_acquisition(
            expansion_plan,
            checkpoint_directory=checkpoint_directory,
            binding_policy=binding_policy,
            policy=acquisition_policy,
            operator_store_bindings=operator_store_bindings,
            permissions=permissions,
            collector_factory=collector_factory,
        )
    except (CandidateExpansionAcquisitionError, DomainValidationError) as exc:
        raise CohortCandidateExpansionAcquisitionError(
            "manifest-replayed fixed-month acquisition failed"
        ) from exc


def execute_cohort_candidate_expansion_acquisition_from_file(
    manifest_path: Path,
    **kwargs: object,
) -> CandidateExpansionAcquisitionResult:
    return execute_cohort_candidate_expansion_acquisition(
        load_cohort_manifest(manifest_path),
        **kwargs,
    )


__all__ = [
    "CohortCandidateExpansionAcquisitionError",
    "execute_cohort_candidate_expansion_acquisition",
    "execute_cohort_candidate_expansion_acquisition_from_file",
]
