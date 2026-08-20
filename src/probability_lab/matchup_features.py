"""Coefficient-free matchup features shared by training and scoring.

The kernel consumes only strictly-prior profile snapshots.  It does not use a
target game's opening classification to select evidence: only exact terminal
paths present in both historical snapshots can contribute.  Calibration
coefficients and outcome labels are deliberately outside this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import re
from types import MappingProxyType
from typing import Mapping

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.matchup_calibration import (
    MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
    MAX_MATCHUP_SCORING_WORK,
    MatchupCalibrationFeatureDefinition,
)
from probability_lab.player_profiles import (
    OpeningStatus,
    PlayerProfileSnapshot,
    ProfileColor,
    ProfileSegmentKey,
    SegmentMetricEstimate,
)


MAX_MATCHUP_FEATURES = 32
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")


class MatchupFeatureStatus(str, Enum):
    OBSERVED = "observed"
    NO_PAIRED_EVIDENCE = "no_paired_evidence"


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value.strip() != value or _IDENTIFIER.fullmatch(value) is None:
        raise DomainValidationError(f"{field_name} must be an exact identifier")
    return value


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainValidationError(f"{field_name} must be a finite number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise DomainValidationError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise DomainValidationError(f"{field_name} must be a finite number")
    return converted


def _count(value: object, field_name: str, *, maximum: int = MAX_MATCHUP_SCORING_WORK) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise DomainValidationError(
            f"{field_name} must be an integer from zero to {maximum}"
        )
    return value


def _ids(value: object, field_name: str) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > MAX_MATCHUP_SCORING_WORK:
        raise DomainValidationError(f"{field_name} must be a bounded immutable tuple")
    result = tuple(_identifier(item, f"{field_name} item") for item in value)
    if result != tuple(sorted(set(result))):
        raise DomainValidationError(f"{field_name} must be sorted and unique")
    return result


def _path(value: object, field_name: str, *, allow_empty: bool) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > 64:
        raise DomainValidationError(f"{field_name} must be a bounded immutable tuple")
    result = tuple(_identifier(item, f"{field_name} item") for item in value)
    if not allow_empty and not result:
        raise DomainValidationError(f"{field_name} must be non-empty")
    if len(set(result)) != len(result):
        raise DomainValidationError(f"{field_name} must not repeat nodes")
    return result


def _normalize_quality(estimate: SegmentMetricEstimate) -> float:
    normalized = (estimate.posterior_mean - estimate.lower_bound) / (
        estimate.upper_bound - estimate.lower_bound
    )
    normalized = max(0.0, min(1.0, normalized))
    return normalized if estimate.higher_is_better else 1.0 - normalized


@dataclass(frozen=True, slots=True)
class MatchupKernelOpeningPathAudit:
    status: OpeningStatus
    opening_path: tuple[str, ...]
    side_a_count: int
    side_a_eligible_count: int
    side_a_smoothed_share: float
    side_b_count: int
    side_b_eligible_count: int
    side_b_smoothed_share: float
    compatibility_weight: float
    exact_terminal_match: bool
    side_a_observation_ids: tuple[str, ...]
    side_b_observation_ids: tuple[str, ...]
    side_a_eligible_observation_ids: tuple[str, ...]
    side_b_eligible_observation_ids: tuple[str, ...]
    side_a_profile_snapshot_id: str
    side_b_profile_snapshot_id: str
    profile_config_id: str
    normalized_control_id: str
    side_a_color: ProfileColor
    side_b_color: ProfileColor
    opening_vocabulary_id: str
    opening_corpus_id: str
    opening_classifier_id: str
    opening_prior_strength: float
    opening_key_count: int
    compatibility_normalizer: float
    reliability_weight: float

    def __post_init__(self) -> None:
        if not isinstance(self.status, OpeningStatus):
            raise DomainValidationError("status must be OpeningStatus")
        path = _path(self.opening_path, "opening_path", allow_empty=True)
        if (self.status is OpeningStatus.CLASSIFIED) is (not path):
            raise DomainValidationError("opening status and path disagree")
        count_a = _count(self.side_a_count, "side_a_count")
        count_b = _count(self.side_b_count, "side_b_count")
        eligible_a = _count(self.side_a_eligible_count, "side_a_eligible_count")
        eligible_b = _count(self.side_b_eligible_count, "side_b_eligible_count")
        ids_a = _ids(self.side_a_observation_ids, "side_a_observation_ids")
        ids_b = _ids(self.side_b_observation_ids, "side_b_observation_ids")
        eligible_ids_a = _ids(
            self.side_a_eligible_observation_ids,
            "side_a_eligible_observation_ids",
        )
        eligible_ids_b = _ids(
            self.side_b_eligible_observation_ids,
            "side_b_eligible_observation_ids",
        )
        if (
            len(ids_a) != count_a
            or len(ids_b) != count_b
            or len(eligible_ids_a) != eligible_a
            or len(eligible_ids_b) != eligible_b
            or not set(ids_a) <= set(eligible_ids_a)
            or not set(ids_b) <= set(eligible_ids_b)
        ):
            raise DomainValidationError("opening counts disagree with exact lineage")
        for field_name in (
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "profile_config_id",
            "normalized_control_id",
            "opening_vocabulary_id",
            "opening_corpus_id",
            "opening_classifier_id",
        ):
            object.__setattr__(
                self,
                field_name,
                _identifier(getattr(self, field_name), field_name),
            )
        if self.side_a_profile_snapshot_id == self.side_b_profile_snapshot_id:
            raise DomainValidationError("opening audit snapshot identities must differ")
        if (
            not isinstance(self.side_a_color, ProfileColor)
            or not isinstance(self.side_b_color, ProfileColor)
            or self.side_a_color.opposite is not self.side_b_color
        ):
            raise DomainValidationError("opening audit colors must be reciprocal")
        prior = _finite(self.opening_prior_strength, "opening_prior_strength")
        if not 0.0 < prior <= 1_000_000.0:
            raise DomainValidationError("opening_prior_strength must be positive")
        key_count = _count(self.opening_key_count, "opening_key_count")
        if key_count == 0:
            raise DomainValidationError("opening_key_count must be positive")
        normalizer = _finite(self.compatibility_normalizer, "compatibility_normalizer")
        reliability = _finite(self.reliability_weight, "reliability_weight")
        share_a = _finite(self.side_a_smoothed_share, "side_a_smoothed_share")
        share_b = _finite(self.side_b_smoothed_share, "side_b_smoothed_share")
        weight = _finite(self.compatibility_weight, "compatibility_weight")
        if (
            not 0.0 < normalizer <= 1.0
            or not 0.0 <= reliability <= 1.0
            or not 0.0 <= share_a <= 1.0
            or not 0.0 <= share_b <= 1.0
            or not 0.0 <= weight <= 1.0
        ):
            raise DomainValidationError("opening weights are outside their unit bounds")
        prior_per_key = prior / key_count
        expected_share_a = (count_a + prior_per_key) / (eligible_a + prior)
        expected_share_b = (count_b + prior_per_key) / (eligible_b + prior)
        expected_reliability = min(
            eligible_a / (eligible_a + prior),
            eligible_b / (eligible_b + prior),
        )
        expected_weight = (
            expected_reliability * math.sqrt(expected_share_a * expected_share_b) / normalizer
        )
        for observed, expected, label in (
            (share_a, expected_share_a, "side_a_smoothed_share"),
            (share_b, expected_share_b, "side_b_smoothed_share"),
            (reliability, expected_reliability, "reliability_weight"),
            (weight, expected_weight, "compatibility_weight"),
        ):
            if not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise DomainValidationError(f"{label} disagrees with the feature formula")
        expected_match = self.status is OpeningStatus.CLASSIFIED and count_a > 0 and count_b > 0
        if type(self.exact_terminal_match) is not bool or self.exact_terminal_match != expected_match:
            raise DomainValidationError("exact_terminal_match disagrees with exact lineage")
        object.__setattr__(self, "opening_path", path)
        object.__setattr__(self, "side_a_count", count_a)
        object.__setattr__(self, "side_b_count", count_b)
        object.__setattr__(self, "side_a_eligible_count", eligible_a)
        object.__setattr__(self, "side_b_eligible_count", eligible_b)
        object.__setattr__(self, "side_a_observation_ids", ids_a)
        object.__setattr__(self, "side_b_observation_ids", ids_b)
        object.__setattr__(self, "side_a_eligible_observation_ids", eligible_ids_a)
        object.__setattr__(self, "side_b_eligible_observation_ids", eligible_ids_b)
        object.__setattr__(self, "side_a_smoothed_share", share_a)
        object.__setattr__(self, "side_b_smoothed_share", share_b)
        object.__setattr__(self, "compatibility_weight", weight)
        object.__setattr__(self, "opening_prior_strength", prior)
        object.__setattr__(self, "opening_key_count", key_count)
        object.__setattr__(self, "compatibility_normalizer", normalizer)
        object.__setattr__(self, "reliability_weight", reliability)

    @property
    def audit_id(self) -> str:
        return semantic_id("matchup-feature-opening-path-audit-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "compatibility_normalizer": self.compatibility_normalizer,
            "compatibility_weight": self.compatibility_weight,
            "exact_terminal_match": self.exact_terminal_match,
            "normalized_control_id": self.normalized_control_id,
            "opening_classifier_id": self.opening_classifier_id,
            "opening_corpus_id": self.opening_corpus_id,
            "opening_key_count": self.opening_key_count,
            "opening_path": list(self.opening_path),
            "opening_prior_strength": self.opening_prior_strength,
            "opening_vocabulary_id": self.opening_vocabulary_id,
            "profile_config_id": self.profile_config_id,
            "reliability_weight": self.reliability_weight,
            "side_a_color": self.side_a_color.value,
            "side_a_count": self.side_a_count,
            "side_a_eligible_count": self.side_a_eligible_count,
            "side_a_eligible_observation_ids": list(self.side_a_eligible_observation_ids),
            "side_a_observation_ids": list(self.side_a_observation_ids),
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_a_smoothed_share": self.side_a_smoothed_share,
            "side_b_color": self.side_b_color.value,
            "side_b_count": self.side_b_count,
            "side_b_eligible_count": self.side_b_eligible_count,
            "side_b_eligible_observation_ids": list(self.side_b_eligible_observation_ids),
            "side_b_observation_ids": list(self.side_b_observation_ids),
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "side_b_smoothed_share": self.side_b_smoothed_share,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class MatchupFeatureComponent:
    opening_path: tuple[str, ...]
    phase: str | None
    metric_name: str
    metric_definition_id: str
    side_a_posterior_mean: float
    side_b_posterior_mean: float
    side_a_normalized_quality: float
    side_b_normalized_quality: float
    quality_difference: float
    side_a_observed_count: int
    side_b_observed_count: int
    side_a_missing_count: int
    side_b_missing_count: int
    side_a_not_applicable_count: int
    side_b_not_applicable_count: int
    side_a_shrinkage_weight: float
    side_b_shrinkage_weight: float
    paired_evidence_weight: float
    opening_compatibility_weight: float
    value: float
    side_a_observation_ids: tuple[str, ...]
    side_b_observation_ids: tuple[str, ...]
    side_a_eligible_count: int
    side_b_eligible_count: int
    side_a_eligible_observation_ids: tuple[str, ...]
    side_b_eligible_observation_ids: tuple[str, ...]
    side_a_missing_observation_ids: tuple[str, ...]
    side_b_missing_observation_ids: tuple[str, ...]
    side_a_not_applicable_observation_ids: tuple[str, ...]
    side_b_not_applicable_observation_ids: tuple[str, ...]
    side_a_profile_snapshot_id: str
    side_b_profile_snapshot_id: str
    profile_config_id: str
    normalized_control_id: str
    opening_path_audit_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "opening_path", _path(self.opening_path, "opening_path", allow_empty=False))
        if self.phase is not None:
            object.__setattr__(self, "phase", _identifier(self.phase, "phase"))
        for field_name in (
            "metric_name",
            "metric_definition_id",
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "profile_config_id",
            "normalized_control_id",
            "opening_path_audit_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.side_a_profile_snapshot_id == self.side_b_profile_snapshot_id:
            raise DomainValidationError("feature component snapshot identities must differ")
        for field_name in (
            "side_a_posterior_mean",
            "side_b_posterior_mean",
            "side_a_normalized_quality",
            "side_b_normalized_quality",
            "quality_difference",
            "side_a_shrinkage_weight",
            "side_b_shrinkage_weight",
            "paired_evidence_weight",
            "opening_compatibility_weight",
            "value",
        ):
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name))
        for field_name in (
            "side_a_normalized_quality",
            "side_b_normalized_quality",
            "side_a_shrinkage_weight",
            "side_b_shrinkage_weight",
            "paired_evidence_weight",
            "opening_compatibility_weight",
        ):
            if not 0.0 <= getattr(self, field_name) <= 1.0:
                raise DomainValidationError(f"{field_name} must be from zero to one")
        for field_name in (
            "side_a_observed_count",
            "side_b_observed_count",
            "side_a_missing_count",
            "side_b_missing_count",
            "side_a_not_applicable_count",
            "side_b_not_applicable_count",
            "side_a_eligible_count",
            "side_b_eligible_count",
        ):
            object.__setattr__(self, field_name, _count(getattr(self, field_name), field_name))
        lineage_fields = (
            "side_a_observation_ids",
            "side_b_observation_ids",
            "side_a_eligible_observation_ids",
            "side_b_eligible_observation_ids",
            "side_a_missing_observation_ids",
            "side_b_missing_observation_ids",
            "side_a_not_applicable_observation_ids",
            "side_b_not_applicable_observation_ids",
        )
        for field_name in lineage_fields:
            object.__setattr__(self, field_name, _ids(getattr(self, field_name), field_name))
        for side in ("side_a", "side_b"):
            observed = getattr(self, f"{side}_observation_ids")
            missing = getattr(self, f"{side}_missing_observation_ids")
            not_applicable = getattr(self, f"{side}_not_applicable_observation_ids")
            eligible = getattr(self, f"{side}_eligible_observation_ids")
            if (
                len(observed) != getattr(self, f"{side}_observed_count")
                or len(missing) != getattr(self, f"{side}_missing_count")
                or len(not_applicable) != getattr(self, f"{side}_not_applicable_count")
                or len(eligible) != getattr(self, f"{side}_eligible_count")
                or set(observed) | set(missing) | set(not_applicable) != set(eligible)
                or len(observed) + len(missing) + len(not_applicable) != len(eligible)
            ):
                raise DomainValidationError(f"{side} feature lineage does not partition eligibility")
        if self.side_a_observed_count == 0 or self.side_b_observed_count == 0:
            raise DomainValidationError("feature components require paired observed evidence")
        expected_difference = self.side_a_normalized_quality - self.side_b_normalized_quality
        expected_paired = min(self.side_a_shrinkage_weight, self.side_b_shrinkage_weight)
        expected_value = self.opening_compatibility_weight * expected_paired * expected_difference
        for observed, expected, label in (
            (self.quality_difference, expected_difference, "quality_difference"),
            (self.paired_evidence_weight, expected_paired, "paired_evidence_weight"),
            (self.value, expected_value, "value"),
        ):
            if not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise DomainValidationError(f"feature component {label} disagrees with formula")

    @property
    def component_id(self) -> str:
        return semantic_id("matchup-feature-component-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "metric_definition_id": self.metric_definition_id,
            "metric_name": self.metric_name,
            "normalized_control_id": self.normalized_control_id,
            "opening_compatibility_weight": self.opening_compatibility_weight,
            "opening_path": list(self.opening_path),
            "opening_path_audit_id": self.opening_path_audit_id,
            "paired_evidence_weight": self.paired_evidence_weight,
            "phase": self.phase,
            "profile_config_id": self.profile_config_id,
            "quality_difference": self.quality_difference,
            "side_a_eligible_count": self.side_a_eligible_count,
            "side_a_eligible_observation_ids": list(self.side_a_eligible_observation_ids),
            "side_a_missing_count": self.side_a_missing_count,
            "side_a_missing_observation_ids": list(self.side_a_missing_observation_ids),
            "side_a_normalized_quality": self.side_a_normalized_quality,
            "side_a_not_applicable_count": self.side_a_not_applicable_count,
            "side_a_not_applicable_observation_ids": list(self.side_a_not_applicable_observation_ids),
            "side_a_observation_ids": list(self.side_a_observation_ids),
            "side_a_observed_count": self.side_a_observed_count,
            "side_a_posterior_mean": self.side_a_posterior_mean,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_a_shrinkage_weight": self.side_a_shrinkage_weight,
            "side_b_eligible_count": self.side_b_eligible_count,
            "side_b_eligible_observation_ids": list(self.side_b_eligible_observation_ids),
            "side_b_missing_count": self.side_b_missing_count,
            "side_b_missing_observation_ids": list(self.side_b_missing_observation_ids),
            "side_b_normalized_quality": self.side_b_normalized_quality,
            "side_b_not_applicable_count": self.side_b_not_applicable_count,
            "side_b_not_applicable_observation_ids": list(self.side_b_not_applicable_observation_ids),
            "side_b_observation_ids": list(self.side_b_observation_ids),
            "side_b_observed_count": self.side_b_observed_count,
            "side_b_posterior_mean": self.side_b_posterior_mean,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "side_b_shrinkage_weight": self.side_b_shrinkage_weight,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class MatchupFeatureReceipt:
    metric_name: str
    metric_definition_id: str
    value: float
    component_count: int
    component_ids: tuple[str, ...]
    status: MatchupFeatureStatus
    side_a_profile_snapshot_id: str
    side_b_profile_snapshot_id: str
    profile_config_id: str
    normalized_control_id: str
    feature_formula_id: str = MATCHUP_CALIBRATION_FEATURE_FORMULA_ID

    def __post_init__(self) -> None:
        for field_name in (
            "metric_name",
            "metric_definition_id",
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "profile_config_id",
            "normalized_control_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID:
            raise DomainValidationError("feature receipt formula is unsupported")
        if not isinstance(self.status, MatchupFeatureStatus):
            raise DomainValidationError("feature receipt status must be typed")
        value = _finite(self.value, "feature receipt value")
        count = _count(self.component_count, "component_count")
        component_ids = _ids(self.component_ids, "component_ids")
        if count != len(component_ids):
            raise DomainValidationError("component_count disagrees with component_ids")
        if self.status is MatchupFeatureStatus.NO_PAIRED_EVIDENCE:
            if count != 0 or value != 0.0:
                raise DomainValidationError("no-evidence receipt must be an explicit zero")
        elif count == 0:
            raise DomainValidationError("observed feature receipt requires components")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "component_count", count)
        object.__setattr__(self, "component_ids", component_ids)

    @property
    def receipt_id(self) -> str:
        return semantic_id("matchup-feature-receipt-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "component_count": self.component_count,
            "component_ids": list(self.component_ids),
            "feature_formula_id": self.feature_formula_id,
            "metric_definition_id": self.metric_definition_id,
            "metric_name": self.metric_name,
            "normalized_control_id": self.normalized_control_id,
            "profile_config_id": self.profile_config_id,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "status": self.status.value,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class MatchupFeatureKernel:
    feature_formula_id: str
    side_a_profile_snapshot_id: str
    side_b_profile_snapshot_id: str
    side_a_eligible_count: int
    side_b_eligible_count: int
    profile_config_id: str
    normalized_control_id: str
    opening_prior_strength: float
    max_work: int
    work: int
    lineage_work: int
    opening_path_audits: tuple[MatchupKernelOpeningPathAudit, ...]
    components: tuple[MatchupFeatureComponent, ...]
    features: tuple[MatchupFeatureReceipt, ...]
    shared_ancestor_paths: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        if self.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID:
            raise DomainValidationError("matchup feature kernel formula is unsupported")
        for field_name in (
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "profile_config_id",
            "normalized_control_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        prior = _finite(self.opening_prior_strength, "opening_prior_strength")
        if not 0.0 < prior <= 1_000_000.0:
            raise DomainValidationError("opening_prior_strength must be positive")
        cap = _count(self.max_work, "max_work")
        work = _count(self.work, "work")
        lineage_work = _count(self.lineage_work, "lineage_work")
        side_a_eligible_count = _count(
            self.side_a_eligible_count,
            "side_a_eligible_count",
        )
        side_b_eligible_count = _count(
            self.side_b_eligible_count,
            "side_b_eligible_count",
        )
        if cap == 0 or work > cap or lineage_work > cap:
            raise DomainValidationError("feature kernel work exceeds its configured cap")
        for field_name, value, expected_type in (
            ("opening_path_audits", self.opening_path_audits, MatchupKernelOpeningPathAudit),
            ("components", self.components, MatchupFeatureComponent),
            ("features", self.features, MatchupFeatureReceipt),
        ):
            if type(value) is not tuple or any(not isinstance(item, expected_type) for item in value):
                raise DomainValidationError(f"{field_name} must be an immutable typed tuple")
        if len(self.features) == 0 or len(self.features) > MAX_MATCHUP_FEATURES:
            raise DomainValidationError("feature kernel must contain a bounded feature vocabulary")
        if tuple(sorted(self.opening_path_audits, key=lambda item: (item.status.value, item.opening_path))) != self.opening_path_audits:
            raise DomainValidationError("opening path audits must be canonical")
        if tuple(sorted(self.components, key=lambda item: (item.opening_path, item.metric_name, item.phase or ""))) != self.components:
            raise DomainValidationError("feature components must be canonical")
        if tuple(sorted(self.features, key=lambda item: item.metric_name)) != self.features:
            raise DomainValidationError("feature receipts must be canonical")
        ancestor_paths = tuple(
            _path(item, "shared_ancestor_path", allow_empty=False)
            for item in self.shared_ancestor_paths
        )
        if ancestor_paths != tuple(sorted(set(ancestor_paths))):
            raise DomainValidationError("shared ancestor paths must be canonical")
        bindings = (
            self.side_a_profile_snapshot_id,
            self.side_b_profile_snapshot_id,
            self.profile_config_id,
            self.normalized_control_id,
        )
        for item in (*self.opening_path_audits, *self.components, *self.features):
            if (
                item.side_a_profile_snapshot_id,
                item.side_b_profile_snapshot_id,
                item.profile_config_id,
                item.normalized_control_id,
            ) != bindings:
                raise DomainValidationError("feature kernel records disagree with kernel bindings")
        audits = {item.audit_id: item for item in self.opening_path_audits}
        if len(audits) != len(self.opening_path_audits):
            raise DomainValidationError("feature kernel repeats an opening audit")
        if self.opening_path_audits:
            comparable_a = self.opening_path_audits[0].side_a_eligible_observation_ids
            comparable_b = self.opening_path_audits[0].side_b_eligible_observation_ids
            if (
                len(comparable_a) > side_a_eligible_count
                or len(comparable_b) > side_b_eligible_count
                or any(
                    item.side_a_eligible_observation_ids != comparable_a
                    or item.side_b_eligible_observation_ids != comparable_b
                    for item in self.opening_path_audits
                )
            ):
                raise DomainValidationError("opening audits disagree on comparable lineage")
        for component in self.components:
            audit = audits.get(component.opening_path_audit_id)
            if audit is None or not audit.exact_terminal_match or audit.opening_path != component.opening_path:
                raise DomainValidationError("feature component names an incompatible opening audit")
            if (
                component.side_a_eligible_count > side_a_eligible_count
                or component.side_b_eligible_count > side_b_eligible_count
            ):
                raise DomainValidationError("feature component eligibility exceeds its snapshot")
        receipts = {item.metric_name: item for item in self.features}
        if len(receipts) != len(self.features):
            raise DomainValidationError("feature kernel repeats a metric receipt")
        for metric_name, receipt in receipts.items():
            matching = tuple(item for item in self.components if item.metric_name == metric_name)
            if any(item.metric_definition_id != receipt.metric_definition_id for item in matching):
                raise DomainValidationError("feature component definition disagrees with receipt")
            expected_ids = tuple(sorted(item.component_id for item in matching))
            expected_value = math.fsum(item.value for item in matching)
            expected_status = (
                MatchupFeatureStatus.OBSERVED
                if matching
                else MatchupFeatureStatus.NO_PAIRED_EVIDENCE
            )
            if (
                receipt.component_ids != expected_ids
                or receipt.component_count != len(matching)
                or receipt.status is not expected_status
                or not math.isclose(receipt.value, expected_value, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise DomainValidationError("feature receipt disagrees with exact components")
        if any(item.metric_name not in receipts for item in self.components):
            raise DomainValidationError("feature component has no declared receipt")
        expected_lineage_work = _constructed_lineage_work(
            self.opening_path_audits,
            self.components,
            side_a_eligible_count=side_a_eligible_count,
            side_b_eligible_count=side_b_eligible_count,
        )
        if expected_lineage_work != lineage_work:
            raise DomainValidationError("feature kernel lineage work does not replay")
        object.__setattr__(self, "opening_prior_strength", prior)
        object.__setattr__(self, "max_work", cap)
        object.__setattr__(self, "work", work)
        object.__setattr__(self, "lineage_work", lineage_work)
        object.__setattr__(self, "side_a_eligible_count", side_a_eligible_count)
        object.__setattr__(self, "side_b_eligible_count", side_b_eligible_count)
        object.__setattr__(self, "shared_ancestor_paths", ancestor_paths)

    @property
    def feature_values(self) -> Mapping[str, float]:
        return MappingProxyType({item.metric_name: item.value for item in self.features})

    @property
    def opening_path_audit_ids(self) -> tuple[str, ...]:
        return tuple(item.audit_id for item in self.opening_path_audits)

    @property
    def kernel_id(self) -> str:
        return semantic_id("matchup-feature-kernel-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "components": [item.to_mapping() for item in self.components],
            "feature_formula_id": self.feature_formula_id,
            "features": [item.to_mapping() for item in self.features],
            "lineage_work": self.lineage_work,
            "max_work": self.max_work,
            "normalized_control_id": self.normalized_control_id,
            "opening_path_audits": [item.to_mapping() for item in self.opening_path_audits],
            "opening_prior_strength": self.opening_prior_strength,
            "profile_config_id": self.profile_config_id,
            "shared_ancestor_paths": [list(item) for item in self.shared_ancestor_paths],
            "side_a_eligible_count": self.side_a_eligible_count,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_b_eligible_count": self.side_b_eligible_count,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "work": self.work,
        }


def _validate_profile_pair(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
) -> None:
    if not isinstance(side_a, PlayerProfileSnapshot) or not isinstance(side_b, PlayerProfileSnapshot):
        raise DomainValidationError("both kernel inputs must be PlayerProfileSnapshot values")
    a = side_a.target
    b = side_b.target
    if not (
        a.player_id == b.opponent_id
        and a.opponent_id == b.player_id
        and a.event_id == b.event_id
        and a.source_authority_id == b.source_authority_id
        and a.event_start_utc == b.event_start_utc
        and a.environment is b.environment
        and a.competition_context_id == b.competition_context_id
        and a.rated is b.rated
        and a.normalized_control_policy_id == b.normalized_control_policy_id
        and a.normalized_control_id == b.normalized_control_id
        and a.color.opposite is b.color
        and a.opening == b.opening
    ):
        raise DomainValidationError("profile targets do not describe reciprocal matchup perspectives")
    if side_a.config != side_b.config:
        raise DomainValidationError("matchup profiles must use the same profile config")
    if side_a.snapshot_id == side_b.snapshot_id:
        raise DomainValidationError("matchup feature snapshots must have distinct identities")


def _validate_feature_definitions(
    side_a: PlayerProfileSnapshot,
    feature_definitions: tuple[MatchupCalibrationFeatureDefinition, ...],
) -> tuple[MatchupCalibrationFeatureDefinition, ...]:
    if type(feature_definitions) is not tuple:
        raise DomainValidationError("feature_definitions must be an immutable tuple")
    if (
        not feature_definitions
        or len(feature_definitions) > MAX_MATCHUP_FEATURES
        or any(not isinstance(item, MatchupCalibrationFeatureDefinition) for item in feature_definitions)
        or tuple(sorted(feature_definitions, key=lambda item: item.metric_name)) != feature_definitions
        or len({item.metric_name for item in feature_definitions}) != len(feature_definitions)
    ):
        raise DomainValidationError("feature_definitions must be non-empty, typed, unique, and canonical")
    specs = {item.name: item for item in side_a.config.all_metric_specs if item.name != "score"}
    for feature in feature_definitions:
        spec = specs.get(feature.metric_name)
        if spec is None or spec.definition_id != feature.metric_definition_id:
            raise DomainValidationError(
                "feature definition does not exactly match the profile metric definition"
            )
        if feature.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID:
            raise DomainValidationError("feature formula is unsupported")
    return feature_definitions


def _classified_paths(profile: PlayerProfileSnapshot) -> tuple[tuple[str, ...], ...]:
    return tuple(
        sorted(
            item.terminal_path
            for item in profile.opening_frequencies
            if item.status is OpeningStatus.CLASSIFIED
        )
    )


def _shared_ancestor_paths(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
) -> tuple[tuple[str, ...], ...]:
    ancestors: set[tuple[str, ...]] = set()
    for path_a in _classified_paths(side_a):
        for path_b in _classified_paths(side_b):
            if path_a == path_b:
                continue
            common_length = 0
            for left, right in zip(path_a, path_b, strict=False):
                if left != right:
                    break
                common_length += 1
            for length in range(1, common_length + 1):
                ancestors.add(path_a[:length])
    return tuple(sorted(ancestors))


def _structural_work(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    definitions: tuple[MatchupCalibrationFeatureDefinition, ...],
) -> int:
    paths_a = _classified_paths(side_a)
    paths_b = _classified_paths(side_b)
    path_keys = {
        (item.status, item.terminal_path)
        for profile in (side_a, side_b)
        for item in profile.opening_frequencies
    }
    specs = {item.name: item for item in side_a.config.all_metric_specs}
    metric_phase_cells = sum(
        max(1, len(specs[item.metric_name].phases)) for item in definitions
    )
    return (
        len(paths_a) * len(paths_b) * 64
        + len(path_keys)
        + len(set(paths_a) & set(paths_b)) * metric_phase_cells
    )


def _preflight_lineage_work(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    definitions: tuple[MatchupCalibrationFeatureDefinition, ...],
    max_work: int,
) -> int:
    eligible_a = len(side_a.eligible_observation_ids)
    eligible_b = len(side_b.eligible_observation_ids)
    comparable_a = len(side_a.comparable_context_observation_ids)
    comparable_b = len(side_b.comparable_context_observation_ids)
    frequency_keys = {
        (item.status, item.terminal_path)
        for profile in (side_a, side_b)
        for item in profile.opening_frequencies
    }
    work = eligible_a + eligible_b
    work += len(frequency_keys) * (comparable_a + comparable_b)
    work += comparable_a + comparable_b
    if work > max_work:
        return work
    specs = {item.name: item for item in side_a.config.all_metric_specs}
    for opening_path in sorted(set(_classified_paths(side_a)) & set(_classified_paths(side_b))):
        for feature in definitions:
            spec = specs[feature.metric_name]
            phases: tuple[str | None, ...] = spec.phases if spec.phases else (None,)
            for phase in phases:
                estimate_a = side_a.estimate(
                    ProfileSegmentKey(
                        normalized_control_id=side_a.target.normalized_control_id,
                        color=side_a.target.color,
                        opening_path=opening_path,
                        phase=phase,
                    ),
                    feature.metric_name,
                )
                estimate_b = side_b.estimate(
                    ProfileSegmentKey(
                        normalized_control_id=side_b.target.normalized_control_id,
                        color=side_b.target.color,
                        opening_path=opening_path,
                        phase=phase,
                    ),
                    feature.metric_name,
                )
                if (
                    estimate_a is None
                    or estimate_b is None
                    or estimate_a.observed_count == 0
                    or estimate_b.observed_count == 0
                ):
                    continue
                work += 2 * (estimate_a.eligible_count + estimate_b.eligible_count)
                work += estimate_a.observed_count + estimate_b.observed_count
                if work > max_work:
                    return work
    return work


def _opening_audits(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    opening_prior_strength: float,
) -> tuple[MatchupKernelOpeningPathAudit, ...]:
    by_key_a = {
        (item.status, item.terminal_path): (item.count, item.observation_ids)
        for item in side_a.opening_frequencies
    }
    by_key_b = {
        (item.status, item.terminal_path): (item.count, item.observation_ids)
        for item in side_b.opening_frequencies
    }
    keys = tuple(sorted(set(by_key_a) | set(by_key_b), key=lambda item: (item[0].value, item[1])))
    if not keys:
        return ()
    eligible_a = len(side_a.comparable_context_observation_ids)
    eligible_b = len(side_b.comparable_context_observation_ids)
    prior_per_key = opening_prior_strength / len(keys)
    raw: list[tuple[OpeningStatus, tuple[str, ...], float, float, float]] = []
    for status, path in keys:
        observed_a = by_key_a.get((status, path), (0, ()))[0]
        observed_b = by_key_b.get((status, path), (0, ()))[0]
        share_a = (observed_a + prior_per_key) / (eligible_a + opening_prior_strength)
        share_b = (observed_b + prior_per_key) / (eligible_b + opening_prior_strength)
        raw.append((status, path, share_a, share_b, math.sqrt(share_a * share_b)))
    denominator = math.fsum(item[4] for item in raw)
    reliability = min(
        eligible_a / (eligible_a + opening_prior_strength),
        eligible_b / (eligible_b + opening_prior_strength),
    )
    return tuple(
        MatchupKernelOpeningPathAudit(
            status=status,
            opening_path=path,
            side_a_count=by_key_a.get((status, path), (0, ()))[0],
            side_a_eligible_count=eligible_a,
            side_a_smoothed_share=share_a,
            side_b_count=by_key_b.get((status, path), (0, ()))[0],
            side_b_eligible_count=eligible_b,
            side_b_smoothed_share=share_b,
            compatibility_weight=reliability * compatibility / denominator,
            exact_terminal_match=(
                status is OpeningStatus.CLASSIFIED
                and (status, path) in by_key_a
                and (status, path) in by_key_b
            ),
            side_a_observation_ids=by_key_a.get((status, path), (0, ()))[1],
            side_b_observation_ids=by_key_b.get((status, path), (0, ()))[1],
            side_a_eligible_observation_ids=side_a.comparable_context_observation_ids,
            side_b_eligible_observation_ids=side_b.comparable_context_observation_ids,
            side_a_profile_snapshot_id=side_a.snapshot_id,
            side_b_profile_snapshot_id=side_b.snapshot_id,
            profile_config_id=side_a.config.config_id,
            normalized_control_id=side_a.target.normalized_control_id,
            side_a_color=side_a.target.color,
            side_b_color=side_b.target.color,
            opening_vocabulary_id=side_a.config.opening_vocabulary_id,
            opening_corpus_id=side_a.config.opening_corpus_id,
            opening_classifier_id=side_a.config.opening_classifier_id,
            opening_prior_strength=opening_prior_strength,
            opening_key_count=len(keys),
            compatibility_normalizer=denominator,
            reliability_weight=reliability,
        )
        for status, path, share_a, share_b, compatibility in raw
    )


def _feature_components(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    definitions: tuple[MatchupCalibrationFeatureDefinition, ...],
    opening_audits: tuple[MatchupKernelOpeningPathAudit, ...],
) -> tuple[MatchupFeatureComponent, ...]:
    components: list[MatchupFeatureComponent] = []
    specs = {item.name: item for item in side_a.config.all_metric_specs}
    for opening in opening_audits:
        if not opening.exact_terminal_match:
            continue
        for feature in definitions:
            spec = specs[feature.metric_name]
            phases: tuple[str | None, ...] = spec.phases if spec.phases else (None,)
            for phase in phases:
                estimate_a = side_a.estimate(
                    ProfileSegmentKey(
                        normalized_control_id=side_a.target.normalized_control_id,
                        color=side_a.target.color,
                        opening_path=opening.opening_path,
                        phase=phase,
                    ),
                    feature.metric_name,
                )
                estimate_b = side_b.estimate(
                    ProfileSegmentKey(
                        normalized_control_id=side_b.target.normalized_control_id,
                        color=side_b.target.color,
                        opening_path=opening.opening_path,
                        phase=phase,
                    ),
                    feature.metric_name,
                )
                if (
                    estimate_a is None
                    or estimate_b is None
                    or estimate_a.observed_count == 0
                    or estimate_b.observed_count == 0
                ):
                    continue
                quality_a = _normalize_quality(estimate_a)
                quality_b = _normalize_quality(estimate_b)
                paired_weight = min(estimate_a.shrinkage_weight, estimate_b.shrinkage_weight)
                value = opening.compatibility_weight * paired_weight * (quality_a - quality_b)
                components.append(
                    MatchupFeatureComponent(
                        opening_path=opening.opening_path,
                        phase=phase,
                        metric_name=feature.metric_name,
                        metric_definition_id=feature.metric_definition_id,
                        side_a_posterior_mean=estimate_a.posterior_mean,
                        side_b_posterior_mean=estimate_b.posterior_mean,
                        side_a_normalized_quality=quality_a,
                        side_b_normalized_quality=quality_b,
                        quality_difference=quality_a - quality_b,
                        side_a_observed_count=estimate_a.observed_count,
                        side_b_observed_count=estimate_b.observed_count,
                        side_a_missing_count=estimate_a.missing_count,
                        side_b_missing_count=estimate_b.missing_count,
                        side_a_not_applicable_count=estimate_a.not_applicable_count,
                        side_b_not_applicable_count=estimate_b.not_applicable_count,
                        side_a_shrinkage_weight=estimate_a.shrinkage_weight,
                        side_b_shrinkage_weight=estimate_b.shrinkage_weight,
                        paired_evidence_weight=paired_weight,
                        opening_compatibility_weight=opening.compatibility_weight,
                        value=value,
                        side_a_observation_ids=estimate_a.observation_ids,
                        side_b_observation_ids=estimate_b.observation_ids,
                        side_a_eligible_count=estimate_a.eligible_count,
                        side_b_eligible_count=estimate_b.eligible_count,
                        side_a_eligible_observation_ids=estimate_a.eligible_observation_ids,
                        side_b_eligible_observation_ids=estimate_b.eligible_observation_ids,
                        side_a_missing_observation_ids=estimate_a.missing_observation_ids,
                        side_b_missing_observation_ids=estimate_b.missing_observation_ids,
                        side_a_not_applicable_observation_ids=estimate_a.not_applicable_observation_ids,
                        side_b_not_applicable_observation_ids=estimate_b.not_applicable_observation_ids,
                        side_a_profile_snapshot_id=side_a.snapshot_id,
                        side_b_profile_snapshot_id=side_b.snapshot_id,
                        profile_config_id=side_a.config.config_id,
                        normalized_control_id=side_a.target.normalized_control_id,
                        opening_path_audit_id=opening.audit_id,
                    )
                )
    return tuple(
        sorted(components, key=lambda item: (item.opening_path, item.metric_name, item.phase or ""))
    )


def _constructed_lineage_work(
    opening_audits: tuple[MatchupKernelOpeningPathAudit, ...],
    components: tuple[MatchupFeatureComponent, ...],
    *,
    side_a_eligible_count: int,
    side_b_eligible_count: int,
) -> int:
    work = side_a_eligible_count + side_b_eligible_count
    for item in opening_audits:
        work += (
            item.side_a_eligible_count
            + item.side_b_eligible_count
            + item.side_a_count
            + item.side_b_count
        )
    for item in components:
        work += 2 * (item.side_a_eligible_count + item.side_b_eligible_count)
        work += item.side_a_observed_count + item.side_b_observed_count
    return work


def build_matchup_feature_kernel(
    side_a_snapshot: PlayerProfileSnapshot,
    side_b_snapshot: PlayerProfileSnapshot,
    feature_definitions: tuple[MatchupCalibrationFeatureDefinition, ...],
    *,
    opening_prior_strength: float,
    max_work: int,
) -> MatchupFeatureKernel:
    """Build the exact coefficient-free feature vector and its evidence receipts."""

    _validate_profile_pair(side_a_snapshot, side_b_snapshot)
    definitions = _validate_feature_definitions(side_a_snapshot, feature_definitions)
    prior = _finite(opening_prior_strength, "opening_prior_strength")
    if not 0.0 < prior <= 1_000_000.0:
        raise DomainValidationError("opening_prior_strength must be positive")
    cap = _count(max_work, "max_work")
    if cap == 0:
        raise DomainValidationError("max_work must be positive")
    work = _structural_work(side_a_snapshot, side_b_snapshot, definitions)
    if work > cap:
        raise DomainValidationError(
            f"matchup scoring work {work} exceeds configured cap {cap}"
        )
    lineage_work = _preflight_lineage_work(
        side_a_snapshot,
        side_b_snapshot,
        definitions,
        cap,
    )
    if lineage_work > cap:
        raise DomainValidationError(
            f"matchup preflight aggregate lineage work {lineage_work} exceeds configured cap {cap}"
        )
    opening_audits = _opening_audits(side_a_snapshot, side_b_snapshot, prior)
    components = _feature_components(
        side_a_snapshot,
        side_b_snapshot,
        definitions,
        opening_audits,
    )
    constructed_lineage_work = _constructed_lineage_work(
        opening_audits,
        components,
        side_a_eligible_count=len(side_a_snapshot.eligible_observation_ids),
        side_b_eligible_count=len(side_b_snapshot.eligible_observation_ids),
    )
    if constructed_lineage_work != lineage_work:
        raise DomainValidationError(
            "matchup lineage work disagrees with its preflight cardinality graph"
        )
    features = tuple(
        MatchupFeatureReceipt(
            metric_name=feature.metric_name,
            metric_definition_id=feature.metric_definition_id,
            value=math.fsum(
                item.value for item in components if item.metric_name == feature.metric_name
            ),
            component_count=sum(
                item.metric_name == feature.metric_name for item in components
            ),
            component_ids=tuple(
                sorted(
                    item.component_id
                    for item in components
                    if item.metric_name == feature.metric_name
                )
            ),
            status=(
                MatchupFeatureStatus.OBSERVED
                if any(item.metric_name == feature.metric_name for item in components)
                else MatchupFeatureStatus.NO_PAIRED_EVIDENCE
            ),
            side_a_profile_snapshot_id=side_a_snapshot.snapshot_id,
            side_b_profile_snapshot_id=side_b_snapshot.snapshot_id,
            profile_config_id=side_a_snapshot.config.config_id,
            normalized_control_id=side_a_snapshot.target.normalized_control_id,
        )
        for feature in definitions
    )
    return MatchupFeatureKernel(
        feature_formula_id=MATCHUP_CALIBRATION_FEATURE_FORMULA_ID,
        side_a_profile_snapshot_id=side_a_snapshot.snapshot_id,
        side_b_profile_snapshot_id=side_b_snapshot.snapshot_id,
        side_a_eligible_count=len(side_a_snapshot.eligible_observation_ids),
        side_b_eligible_count=len(side_b_snapshot.eligible_observation_ids),
        profile_config_id=side_a_snapshot.config.config_id,
        normalized_control_id=side_a_snapshot.target.normalized_control_id,
        opening_prior_strength=prior,
        max_work=cap,
        work=work,
        lineage_work=lineage_work,
        opening_path_audits=opening_audits,
        components=components,
        features=features,
        shared_ancestor_paths=_shared_ancestor_paths(side_a_snapshot, side_b_snapshot),
    )


__all__ = [
    "MATCHUP_CALIBRATION_FEATURE_FORMULA_ID",
    "MatchupFeatureComponent",
    "MatchupFeatureKernel",
    "MatchupFeatureReceipt",
    "MatchupFeatureStatus",
    "MatchupKernelOpeningPathAudit",
    "build_matchup_feature_kernel",
]
