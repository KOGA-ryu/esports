"""Strict development-fit evidence and readiness for profile matchup scoring.

The real profile corpora currently stop at evidence preparation.  This module
therefore makes two states explicit:

* a content-addressed readiness artifact derived from the exact typed corpora;
* a fitted development artifact which can exist only when bounded historical
  rows pass the readiness gates and a deterministic fit can be replayed.

Shared games are not treated as training rows.  Actual observation timestamps,
reciprocal source facts, pregame ratings, and a separately implemented feature
row builder all have to agree first.  Holdout identity is metadata only and is
never consumed by the fitter.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
from types import MappingProxyType
from typing import Any, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    WdlProbabilities,
    parse_utc_text,
    require_utc,
    utc_text,
)
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    PlayEnvironment,
    PlayerProfileConfig,
    ProfileColor,
    ProfileMetricSpec,
    ProfileOutcome,
)
from probability_lab.profile_evidence import PlayerProfileEvidenceArtifact


MATCHUP_CALIBRATION_READINESS_CONTRACT_VERSION = (
    "matchup-calibration-readiness-v1"
)
MATCHUP_CALIBRATION_FIT_CONTRACT_VERSION = "matchup-calibration-development-fit-v1"
MATCHUP_CALIBRATION_ALGORITHM_ID = "bounded-coordinate-grid-log-loss-ridge-v1"
MATCHUP_CALIBRATION_CODE_VERSION = "matchup-calibration-fit-code-v1"
MATCHUP_CALIBRATION_FEATURE_FORMULA_ID = (
    "matchup-unscaled-metric-contribution-sum-v1"
)
MATCHUP_CALIBRATION_CLAIM_BOUNDARY_VERSION = (
    "development-fit-is-not-holdout-validation-v1"
)
MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID = "matchup-readiness-audit-context-v1"
EXACT_TERMINAL_POLICY = "exact-terminal-v1"
MAX_CALIBRATION_FEATURES = 32
MAX_CALIBRATION_EXAMPLES = 10_000
MAX_CALIBRATION_FIT_WORK = 5_000_000
MAX_CALIBRATION_ARTIFACT_BYTES = 32 * 1024 * 1024
MAX_MATCHUP_SCORING_WORK = 250_000

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_METRIC = re.compile(r"[a-z][a-z0-9_.-]{0,95}")


class MatchupCalibrationError(DomainValidationError):
    """Raised when calibration evidence is incomplete or inconsistent."""


class MatchupCalibrationReadinessStatus(str, Enum):
    BLOCKED = "blocked"
    READY_FOR_DEVELOPMENT_FIT = "ready_for_development_fit"


class MatchupCalibrationHoldoutStatus(str, Enum):
    NO_HOLDOUT = "no_holdout"
    SEALED_UNTOUCHED = "sealed_untouched"


class MatchupCalibrationFitStatus(str, Enum):
    DEVELOPMENT_FIT_UNVALIDATED = "development_fit_unvalidated"


class MatchupCalibrationWriteStatus(str, Enum):
    CREATED = "created"
    REUSED = "reused"


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise MatchupCalibrationError(f"{field_name} must be a string")
    clean = value.strip()
    if clean != value or _IDENTIFIER.fullmatch(clean) is None:
        raise MatchupCalibrationError(f"{field_name} must be an exact identifier")
    return clean


def _metric_name(value: object, field_name: str) -> str:
    clean = _identifier(value, field_name)
    if _METRIC.fullmatch(clean) is None or clean == "score":
        raise MatchupCalibrationError(
            f"{field_name} must be a calibrated metric identifier other than score"
        )
    return clean


def _finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MatchupCalibrationError(f"{field_name} must be a finite number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise MatchupCalibrationError(
            f"{field_name} must be a finite number"
        ) from exc
    if not math.isfinite(converted):
        raise MatchupCalibrationError(f"{field_name} must be a finite number")
    return converted


def _count(value: object, field_name: str, *, maximum: int = MAX_CALIBRATION_EXAMPLES) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise MatchupCalibrationError(
            f"{field_name} must be an integer from zero to {maximum}"
        )
    return value


def _exact_tuple(
    value: object,
    field_name: str,
    expected_type: type,
    *,
    maximum: int,
) -> tuple:
    if type(value) is not tuple:
        raise MatchupCalibrationError(f"{field_name} must be an immutable tuple")
    if len(value) > maximum or any(not isinstance(item, expected_type) for item in value):
        raise MatchupCalibrationError(
            f"{field_name} must contain at most {maximum} {expected_type.__name__} values"
        )
    return value


def _exact_keys(value: Mapping[str, Any], keys: set[str], field_name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise MatchupCalibrationError(f"{field_name} has an unsupported schema")


@dataclass(frozen=True, slots=True)
class MatchupCalibrationHoldout:
    status: MatchupCalibrationHoldoutStatus
    dataset_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, MatchupCalibrationHoldoutStatus):
            raise MatchupCalibrationError("holdout status must be typed")
        if self.status is MatchupCalibrationHoldoutStatus.NO_HOLDOUT:
            if self.dataset_id is not None:
                raise MatchupCalibrationError("no-holdout status cannot name a dataset")
        elif self.dataset_id is None:
            raise MatchupCalibrationError("sealed holdout requires its frozen dataset ID")
        else:
            object.__setattr__(self, "dataset_id", _identifier(self.dataset_id, "holdout dataset_id"))

    @classmethod
    def no_holdout(cls) -> "MatchupCalibrationHoldout":
        return cls(status=MatchupCalibrationHoldoutStatus.NO_HOLDOUT)

    def to_mapping(self) -> dict[str, object]:
        return {"dataset_id": self.dataset_id, "status": self.status.value}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationHoldout":
        _exact_keys(value, {"dataset_id", "status"}, "holdout")
        try:
            status = MatchupCalibrationHoldoutStatus(value["status"])
        except (TypeError, ValueError) as exc:
            raise MatchupCalibrationError("holdout status is unsupported") from exc
        dataset_id = value["dataset_id"]
        if dataset_id is not None and not isinstance(dataset_id, str):
            raise MatchupCalibrationError("holdout dataset_id must be a string or null")
        return cls(status=status, dataset_id=dataset_id)


@dataclass(frozen=True, slots=True)
class MatchupCalibrationFeatureDefinition:
    metric_name: str
    metric_definition_id: str
    feature_formula_id: str = MATCHUP_CALIBRATION_FEATURE_FORMULA_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_name", _metric_name(self.metric_name, "metric_name"))
        object.__setattr__(
            self,
            "metric_definition_id",
            _identifier(self.metric_definition_id, "metric_definition_id"),
        )
        if self.feature_formula_id != MATCHUP_CALIBRATION_FEATURE_FORMULA_ID:
            raise MatchupCalibrationError("feature formula is unsupported")

    @classmethod
    def from_metric_spec(cls, spec: ProfileMetricSpec) -> "MatchupCalibrationFeatureDefinition":
        if not isinstance(spec, ProfileMetricSpec):
            raise MatchupCalibrationError("feature definition requires ProfileMetricSpec")
        return cls(metric_name=spec.name, metric_definition_id=spec.definition_id)

    def to_mapping(self) -> dict[str, str]:
        return {
            "feature_formula_id": self.feature_formula_id,
            "metric_definition_id": self.metric_definition_id,
            "metric_name": self.metric_name,
        }

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any]
    ) -> "MatchupCalibrationFeatureDefinition":
        _exact_keys(
            value,
            {"feature_formula_id", "metric_definition_id", "metric_name"},
            "feature definition",
        )
        return cls(
            metric_name=value["metric_name"],
            metric_definition_id=value["metric_definition_id"],
            feature_formula_id=value["feature_formula_id"],
        )


@dataclass(frozen=True, slots=True)
class MatchupCalibrationContext:
    """Every scoring semantic that a fit is allowed to unlock."""

    audit_context_id: str
    profile_config_id: str
    metric_vocabulary_id: str
    source_authority_id: str
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
    normalized_control_id: str
    rating_authority_id: str
    rating_pool_id: str
    rating_context_id: str
    opening_vocabulary_id: str
    opening_corpus_id: str
    opening_classifier_id: str
    rating_scale: float
    base_draw_probability: float
    draw_rating_decay: float
    opening_prior_strength: float
    max_abs_logit_adjustment: float
    minimum_probability: float
    max_scoring_work: int
    opening_match_policy: str = EXACT_TERMINAL_POLICY

    def __post_init__(self) -> None:
        if self.audit_context_id != MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID:
            raise MatchupCalibrationError("calibration audit context is unsupported")
        for field_name in (
            "profile_config_id",
            "metric_vocabulary_id",
            "source_authority_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
            "rating_authority_id",
            "rating_pool_id",
            "rating_context_id",
            "opening_vocabulary_id",
            "opening_corpus_id",
            "opening_classifier_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if not isinstance(self.environment, PlayEnvironment):
            raise MatchupCalibrationError("environment must be PlayEnvironment")
        if type(self.rated) is not bool:
            raise MatchupCalibrationError("rated must be boolean")
        if self.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY:
            raise MatchupCalibrationError("normalized control policy is unsupported")
        if self.opening_match_policy != EXACT_TERMINAL_POLICY:
            raise MatchupCalibrationError("opening match policy is unsupported")
        for field_name, lower, upper in (
            ("rating_scale", 1.0, 100_000.0),
            ("draw_rating_decay", 1.0, 100_000.0),
            ("opening_prior_strength", 1e-12, 1_000_000.0),
            ("max_abs_logit_adjustment", 0.0, 100.0),
        ):
            converted = _finite(getattr(self, field_name), field_name)
            if not lower <= converted <= upper:
                raise MatchupCalibrationError(f"{field_name} is outside its closed bound")
            object.__setattr__(self, field_name, converted)
        draw = _finite(self.base_draw_probability, "base_draw_probability")
        minimum = _finite(self.minimum_probability, "minimum_probability")
        if not 0.0 <= draw < 1.0 or not 0.0 < minimum < 1.0 / 3.0:
            raise MatchupCalibrationError("probability constants are outside their bounds")
        work = _count(
            self.max_scoring_work,
            "max_scoring_work",
            maximum=MAX_MATCHUP_SCORING_WORK,
        )
        if work == 0:
            raise MatchupCalibrationError("max_scoring_work must be positive")
        object.__setattr__(self, "base_draw_probability", draw)
        object.__setattr__(self, "minimum_probability", minimum)
        object.__setattr__(self, "max_scoring_work", work)

    @classmethod
    def from_profile_config(
        cls,
        profile_config: PlayerProfileConfig,
        *,
        audit_context_id: str,
        normalized_control_id: str,
        base_draw_probability: float,
        draw_rating_decay: float,
        opening_prior_strength: float,
        max_abs_logit_adjustment: float,
        minimum_probability: float = 1e-12,
        max_scoring_work: int = 250_000,
    ) -> "MatchupCalibrationContext":
        if not isinstance(profile_config, PlayerProfileConfig):
            raise MatchupCalibrationError("profile_config must be PlayerProfileConfig")
        return cls(
            audit_context_id=audit_context_id,
            profile_config_id=profile_config.config_id,
            metric_vocabulary_id=profile_config.metric_vocabulary_id,
            source_authority_id=profile_config.source_authority_id,
            environment=profile_config.environment,
            competition_context_id=profile_config.competition_context_id,
            rated=profile_config.rated,
            normalized_control_policy_id=profile_config.normalized_control_policy_id,
            normalized_control_id=normalized_control_id,
            rating_authority_id=profile_config.rating_authority_id,
            rating_pool_id=profile_config.rating_pool_id,
            rating_context_id=profile_config.rating_context_id,
            opening_vocabulary_id=profile_config.opening_vocabulary_id,
            opening_corpus_id=profile_config.opening_corpus_id,
            opening_classifier_id=profile_config.opening_classifier_id,
            rating_scale=profile_config.rating_scale,
            base_draw_probability=base_draw_probability,
            draw_rating_decay=draw_rating_decay,
            opening_prior_strength=opening_prior_strength,
            max_abs_logit_adjustment=max_abs_logit_adjustment,
            minimum_probability=minimum_probability,
            max_scoring_work=max_scoring_work,
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "audit_context_id": self.audit_context_id,
            "base_draw_probability": self.base_draw_probability,
            "competition_context_id": self.competition_context_id,
            "draw_rating_decay": self.draw_rating_decay,
            "environment": self.environment.value,
            "max_abs_logit_adjustment": self.max_abs_logit_adjustment,
            "max_scoring_work": self.max_scoring_work,
            "metric_vocabulary_id": self.metric_vocabulary_id,
            "minimum_probability": self.minimum_probability,
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "opening_classifier_id": self.opening_classifier_id,
            "opening_corpus_id": self.opening_corpus_id,
            "opening_match_policy": self.opening_match_policy,
            "opening_prior_strength": self.opening_prior_strength,
            "opening_vocabulary_id": self.opening_vocabulary_id,
            "profile_config_id": self.profile_config_id,
            "rated": self.rated,
            "rating_authority_id": self.rating_authority_id,
            "rating_context_id": self.rating_context_id,
            "rating_pool_id": self.rating_pool_id,
            "rating_scale": self.rating_scale,
            "source_authority_id": self.source_authority_id,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationContext":
        keys = {
            "audit_context_id", "base_draw_probability", "competition_context_id", "draw_rating_decay",
            "environment", "max_abs_logit_adjustment", "max_scoring_work",
            "metric_vocabulary_id", "minimum_probability",
            "normalized_control_id", "normalized_control_policy_id", "opening_classifier_id",
            "opening_corpus_id", "opening_match_policy", "opening_prior_strength",
            "opening_vocabulary_id", "profile_config_id", "rated",
            "rating_authority_id", "rating_context_id", "rating_pool_id",
            "rating_scale", "source_authority_id",
        }
        _exact_keys(value, keys, "calibration context")
        try:
            environment = PlayEnvironment(value["environment"])
        except (TypeError, ValueError) as exc:
            raise MatchupCalibrationError("calibration environment is unsupported") from exc
        return cls(environment=environment, **{key: value[key] for key in keys if key != "environment"})


def rating_only_probabilities_for_context(
    side_a_rating: float,
    side_b_rating: float,
    context: MatchupCalibrationContext,
) -> WdlProbabilities:
    """Replay the calibration-bound Elo/draw baseline without fitted coefficients."""

    if not isinstance(context, MatchupCalibrationContext):
        raise MatchupCalibrationError("context must be MatchupCalibrationContext")
    side_a = _finite(side_a_rating, "side_a_rating")
    side_b = _finite(side_b_rating, "side_b_rating")
    if not 0.0 < side_a <= 100_000.0 or not 0.0 < side_b <= 100_000.0:
        raise MatchupCalibrationError("ratings must be positive and at most 100000")
    exponent = max(-50.0, min(50.0, (side_b - side_a) / context.rating_scale))
    expected = 1.0 / (1.0 + 10.0**exponent)
    raw_draw = context.base_draw_probability * math.exp(
        -abs(side_a - side_b) / context.draw_rating_decay
    )
    draw = min(raw_draw, 2.0 * expected, 2.0 * (1.0 - expected))
    return WdlProbabilities(
        side_a_win=expected - 0.5 * draw,
        draw=draw,
        side_b_win=1.0 - expected - 0.5 * draw,
    )


@dataclass(frozen=True, slots=True)
class MatchupCalibrationReadinessPolicy:
    minimum_examples_absolute: int = 30
    minimum_examples_per_feature: int = 20
    minimum_each_outcome: int = 5

    def __post_init__(self) -> None:
        for field_name in (
            "minimum_examples_absolute",
            "minimum_examples_per_feature",
            "minimum_each_outcome",
        ):
            value = _count(getattr(self, field_name), field_name, maximum=10_000)
            if value == 0:
                raise MatchupCalibrationError(f"{field_name} must be positive")

    def required_examples(self, feature_count: int) -> int:
        return max(self.minimum_examples_absolute, self.minimum_examples_per_feature * feature_count)

    def to_mapping(self) -> dict[str, int]:
        return {
            "minimum_each_outcome": self.minimum_each_outcome,
            "minimum_examples_absolute": self.minimum_examples_absolute,
            "minimum_examples_per_feature": self.minimum_examples_per_feature,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationReadinessPolicy":
        _exact_keys(
            value,
            {"minimum_each_outcome", "minimum_examples_absolute", "minimum_examples_per_feature"},
            "readiness policy",
        )
        return cls(**dict(value))


@dataclass(frozen=True, slots=True)
class MatchupCalibrationCorpusAudit:
    shared_source_game_count: int
    reciprocal_verified_game_count: int
    retrospective_rating_complete_count: int
    actual_chronology_eligible_count: int
    constructed_feature_row_count: int
    side_a_win_count: int
    draw_count: int
    side_b_win_count: int
    shared_source_game_ids: tuple[str, ...] = ()
    reciprocal_verified_game_ids: tuple[str, ...] = ()
    chronology_eligible_game_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "shared_source_game_count", "reciprocal_verified_game_count",
            "retrospective_rating_complete_count", "actual_chronology_eligible_count",
            "constructed_feature_row_count", "side_a_win_count", "draw_count",
            "side_b_win_count",
        ):
            object.__setattr__(self, field_name, _count(getattr(self, field_name), field_name))
        for field_name, count_field in (
            ("shared_source_game_ids", "shared_source_game_count"),
            ("reciprocal_verified_game_ids", "reciprocal_verified_game_count"),
            ("chronology_eligible_game_ids", "actual_chronology_eligible_count"),
        ):
            values = _exact_tuple(getattr(self, field_name), field_name, str, maximum=MAX_CALIBRATION_EXAMPLES)
            values = tuple(_identifier(item, f"{field_name} item") for item in values)
            if values != tuple(sorted(set(values))) or len(values) != getattr(self, count_field):
                raise MatchupCalibrationError(f"{field_name} must be canonical and match its count")
            object.__setattr__(self, field_name, values)
        chain = (
            self.constructed_feature_row_count,
            self.actual_chronology_eligible_count,
            self.retrospective_rating_complete_count,
            self.reciprocal_verified_game_count,
            self.shared_source_game_count,
        )
        if tuple(sorted(chain)) != chain:
            raise MatchupCalibrationError("corpus readiness counts violate subset monotonicity")
        if self.side_a_win_count + self.draw_count + self.side_b_win_count != self.constructed_feature_row_count:
            raise MatchupCalibrationError("outcome counts must partition constructed feature rows")

    def to_mapping(self) -> dict[str, object]:
        return {
            "actual_chronology_eligible_count": self.actual_chronology_eligible_count,
            "chronology_eligible_game_ids": list(self.chronology_eligible_game_ids),
            "constructed_feature_row_count": self.constructed_feature_row_count,
            "draw_count": self.draw_count,
            "reciprocal_verified_game_count": self.reciprocal_verified_game_count,
            "reciprocal_verified_game_ids": list(self.reciprocal_verified_game_ids),
            "retrospective_rating_complete_count": self.retrospective_rating_complete_count,
            "shared_source_game_count": self.shared_source_game_count,
            "shared_source_game_ids": list(self.shared_source_game_ids),
            "side_a_win_count": self.side_a_win_count,
            "side_b_win_count": self.side_b_win_count,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationCorpusAudit":
        keys = {
            "actual_chronology_eligible_count", "chronology_eligible_game_ids",
            "constructed_feature_row_count", "draw_count",
            "reciprocal_verified_game_count", "reciprocal_verified_game_ids",
            "retrospective_rating_complete_count", "shared_source_game_count",
            "shared_source_game_ids", "side_a_win_count", "side_b_win_count",
        }
        _exact_keys(value, keys, "corpus audit")
        converted = dict(value)
        for key in (
            "chronology_eligible_game_ids", "reciprocal_verified_game_ids", "shared_source_game_ids"
        ):
            if not isinstance(converted[key], list):
                raise MatchupCalibrationError(f"{key} must be an array")
            converted[key] = tuple(converted[key])
        return cls(**converted)


def _readiness_blockers(
    audit: MatchupCalibrationCorpusAudit,
    policy: MatchupCalibrationReadinessPolicy,
    feature_count: int,
    *,
    feature_row_builder_available: bool,
    holdout: MatchupCalibrationHoldout,
) -> tuple[str, ...]:
    blockers: set[str] = set()
    required = policy.required_examples(feature_count)
    if audit.reciprocal_verified_game_count < required:
        blockers.add("insufficient_reciprocal_examples")
    if audit.retrospective_rating_complete_count < audit.reciprocal_verified_game_count:
        blockers.add("incomplete_pregame_ratings")
    if audit.actual_chronology_eligible_count < audit.retrospective_rating_complete_count:
        blockers.add("retrospective_profile_timeline_not_available")
    if not feature_row_builder_available:
        blockers.add("reciprocal_feature_row_builder_not_implemented")
    if holdout.status is not MatchupCalibrationHoldoutStatus.SEALED_UNTOUCHED:
        blockers.add("sealed_untouched_holdout_required")
    if audit.constructed_feature_row_count < required:
        blockers.add("insufficient_constructed_feature_rows")
    for name, count in (
        ("side_a_wins", audit.side_a_win_count),
        ("draws", audit.draw_count),
        ("side_b_wins", audit.side_b_win_count),
    ):
        if count < policy.minimum_each_outcome:
            blockers.add(f"insufficient_{name}")
    return tuple(sorted(blockers))


@dataclass(frozen=True, slots=True)
class MatchupCalibrationReadinessArtifact:
    contract_version: str
    source_profile_artifact_ids: tuple[str, ...]
    source_profile_selection_ids: tuple[str, ...]
    context: MatchupCalibrationContext
    features: tuple[MatchupCalibrationFeatureDefinition, ...]
    development_window_start_utc: datetime
    development_window_end_utc: datetime
    holdout: MatchupCalibrationHoldout
    policy: MatchupCalibrationReadinessPolicy
    corpus_audit: MatchupCalibrationCorpusAudit
    feature_row_builder_available: bool
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_CALIBRATION_READINESS_CONTRACT_VERSION:
            raise MatchupCalibrationError("readiness contract version is unsupported")
        for field_name in ("source_profile_artifact_ids", "source_profile_selection_ids"):
            values = _exact_tuple(getattr(self, field_name), field_name, str, maximum=64)
            values = tuple(_identifier(item, f"{field_name} item") for item in values)
            if len(values) != 2 or values != tuple(sorted(set(values))):
                raise MatchupCalibrationError(f"{field_name} must contain two canonical IDs")
            object.__setattr__(self, field_name, values)
        if not isinstance(self.context, MatchupCalibrationContext):
            raise MatchupCalibrationError("context must be MatchupCalibrationContext")
        features = _exact_tuple(
            self.features, "features", MatchupCalibrationFeatureDefinition,
            maximum=MAX_CALIBRATION_FEATURES,
        )
        if not features or features != tuple(sorted(features, key=lambda item: item.metric_name)):
            raise MatchupCalibrationError("features must be non-empty and canonical")
        if len({item.metric_name for item in features}) != len(features):
            raise MatchupCalibrationError("features repeat a metric name")
        require_utc(self.development_window_start_utc, "development_window_start_utc")
        require_utc(self.development_window_end_utc, "development_window_end_utc")
        if self.development_window_start_utc >= self.development_window_end_utc:
            raise MatchupCalibrationError("development window must have positive duration")
        if not isinstance(self.holdout, MatchupCalibrationHoldout):
            raise MatchupCalibrationError("holdout must be MatchupCalibrationHoldout")
        if not isinstance(self.policy, MatchupCalibrationReadinessPolicy):
            raise MatchupCalibrationError("policy must be MatchupCalibrationReadinessPolicy")
        if not isinstance(self.corpus_audit, MatchupCalibrationCorpusAudit):
            raise MatchupCalibrationError("corpus_audit must be MatchupCalibrationCorpusAudit")
        if type(self.feature_row_builder_available) is not bool:
            raise MatchupCalibrationError("feature_row_builder_available must be boolean")
        if self.feature_row_builder_available:
            raise MatchupCalibrationError(
                "readiness v1 has no reciprocal feature-row builder"
            )
        expected = _readiness_blockers(
            self.corpus_audit,
            self.policy,
            len(features),
            feature_row_builder_available=self.feature_row_builder_available,
            holdout=self.holdout,
        )
        blockers = _exact_tuple(self.blockers, "blockers", str, maximum=32)
        blockers = tuple(_identifier(item, "blocker") for item in blockers)
        if blockers != expected:
            raise MatchupCalibrationError("readiness blockers disagree with exact corpus audit")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "blockers", blockers)

    @property
    def status(self) -> MatchupCalibrationReadinessStatus:
        return (
            MatchupCalibrationReadinessStatus.BLOCKED
            if self.blockers
            else MatchupCalibrationReadinessStatus.READY_FOR_DEVELOPMENT_FIT
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "claim_boundary": {
                "calibrated_matchup_probability_available": False,
                "claim_boundary_version": MATCHUP_CALIBRATION_CLAIM_BOUNDARY_VERSION,
                "development_coefficients_available": False,
                "holdout_was_consumed": False,
            },
            "context": self.context.to_mapping(),
            "contract_version": self.contract_version,
            "corpus_audit": self.corpus_audit.to_mapping(),
            "development_window": {
                "end_utc": utc_text(self.development_window_end_utc),
                "start_utc": utc_text(self.development_window_start_utc),
            },
            "feature_row_builder_available": self.feature_row_builder_available,
            "features": [item.to_mapping() for item in self.features],
            "holdout": self.holdout.to_mapping(),
            "policy": self.policy.to_mapping(),
            "source_profile_artifact_ids": list(self.source_profile_artifact_ids),
            "source_profile_selection_ids": list(self.source_profile_selection_ids),
            "status": self.status.value,
        }

    @property
    def artifact_id(self) -> str:
        return semantic_id("matchup-calibration-readiness-artifact-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"artifact_id": self.artifact_id, **self._content_mapping()}


def _features_from_config(
    profile_config: PlayerProfileConfig,
    metric_names: tuple[str, ...],
) -> tuple[MatchupCalibrationFeatureDefinition, ...]:
    if type(metric_names) is not tuple or not metric_names:
        raise MatchupCalibrationError("metric_names must be a non-empty immutable tuple")
    names = tuple(sorted(_metric_name(item, "metric_names item") for item in metric_names))
    if len(set(names)) != len(names):
        raise MatchupCalibrationError("metric_names must be unique")
    result = []
    for name in names:
        spec = profile_config.metric_spec(name)
        if spec is None:
            raise MatchupCalibrationError(f"profile config does not declare metric {name}")
        result.append(MatchupCalibrationFeatureDefinition.from_metric_spec(spec))
    return tuple(result)


def _reciprocal_outcome(first: ProfileOutcome, second: ProfileOutcome) -> bool:
    return (
        (first is ProfileOutcome.WIN and second is ProfileOutcome.LOSS)
        or (first is ProfileOutcome.LOSS and second is ProfileOutcome.WIN)
        or (first is ProfileOutcome.DRAW and second is ProfileOutcome.DRAW)
    )


def _same_replayed_game_facts(first: object, second: object) -> bool:
    """Compare source-neutral facts; acquisition/perspective fingerprints may differ."""

    fields = (
        "source_game_id",
        "engine_config_id",
        "event_start_utc",
        "game_end_utc",
        "white_player_id",
        "black_player_id",
        "rated",
    )
    return all(getattr(first, field) == getattr(second, field) for field in fields)


def assess_profile_pair_calibration_readiness(
    side_a_artifact: PlayerProfileEvidenceArtifact,
    side_b_artifact: PlayerProfileEvidenceArtifact,
    *,
    profile_config: PlayerProfileConfig,
    metric_names: tuple[str, ...],
    context: MatchupCalibrationContext,
    holdout: MatchupCalibrationHoldout | None = None,
    policy: MatchupCalibrationReadinessPolicy = MatchupCalibrationReadinessPolicy(),
) -> MatchupCalibrationReadinessArtifact:
    """Derive the current strict readiness state from two exact profile corpora.

    The current implementation deliberately does not backdate post-hoc profile
    evidence and does not manufacture coefficient-ready feature rows.  It still
    audits exact shared games, reciprocity, ratings, and actual chronology so a
    blocked artifact is useful automation evidence rather than a prose claim.
    """

    if not isinstance(side_a_artifact, PlayerProfileEvidenceArtifact) or not isinstance(
        side_b_artifact, PlayerProfileEvidenceArtifact
    ):
        raise MatchupCalibrationError("readiness requires two profile evidence artifacts")
    if side_a_artifact.artifact_id == side_b_artifact.artifact_id:
        raise MatchupCalibrationError("readiness requires two distinct profile corpora")
    if not isinstance(profile_config, PlayerProfileConfig):
        raise MatchupCalibrationError("profile_config must be PlayerProfileConfig")
    if not isinstance(context, MatchupCalibrationContext) or context.profile_config_id != profile_config.config_id:
        raise MatchupCalibrationError("context must bind the exact profile config")
    if not isinstance(policy, MatchupCalibrationReadinessPolicy):
        raise MatchupCalibrationError("policy must be MatchupCalibrationReadinessPolicy")
    holdout = holdout or MatchupCalibrationHoldout.no_holdout()
    if not isinstance(holdout, MatchupCalibrationHoldout):
        raise MatchupCalibrationError("holdout must be MatchupCalibrationHoldout")
    features = _features_from_config(profile_config, metric_names)

    artifacts = (side_a_artifact, side_b_artifact)
    artifact_ids = tuple(sorted(item.artifact_id for item in artifacts))
    selection_ids = tuple(sorted(item.profile_batch.selection.selection_id for item in artifacts))
    for artifact in artifacts:
        batch = artifact.profile_batch
        if batch.vocabulary.metric_vocabulary_id != profile_config.metric_vocabulary_id:
            raise MatchupCalibrationError("profile corpus metric vocabulary differs from config")
        if any(
            observation.source_authority_id != profile_config.source_authority_id
            or observation.environment is not profile_config.environment
            or observation.competition_context_id != profile_config.competition_context_id
            or observation.rated is not profile_config.rated
            or observation.normalized_control_policy_id
            != profile_config.normalized_control_policy_id
            for observation in batch.observations
        ):
            raise MatchupCalibrationError("profile corpus context differs from profile config")

    replay_maps = [
        {item.source_game_id: item for item in artifact.performance_replay}
        for artifact in artifacts
    ]
    shared_ids = tuple(sorted(set(replay_maps[0]) & set(replay_maps[1])))
    observation_maps = [
        {item.event_id: item for item in artifact.profile_batch.observations}
        for artifact in artifacts
    ]
    reciprocal_ids: list[str] = []
    for game_id in shared_ids:
        left_replay = replay_maps[0][game_id]
        right_replay = replay_maps[1][game_id]
        if not _same_replayed_game_facts(left_replay, right_replay):
            raise MatchupCalibrationError(
                "shared source game replay facts disagree across profile corpora"
            )
        event_id = semantic_id("chess-game-event-v1", {"source_game_id": game_id})
        left = observation_maps[0].get(event_id)
        right = observation_maps[1].get(event_id)
        if left is None or right is None:
            continue
        if (
            left.normalized_control_id != context.normalized_control_id
            or right.normalized_control_id != context.normalized_control_id
        ):
            continue
        if (
            left.event_start_utc != right.event_start_utc
            or left.player_id != right.opponent_id
            or left.opponent_id != right.player_id
            or left.color is not right.color.opposite
            or not _reciprocal_outcome(left.outcome, right.outcome)
            or left.opening != right.opening
            or left.normalized_control_id != right.normalized_control_id
        ):
            raise MatchupCalibrationError(
                "shared source game observation facts disagree across profile corpora"
            )
        reciprocal_ids.append(game_id)

    rating_maps = []
    for artifact in artifacts:
        rating_maps.append(
            {
                (item.target.source_game_id, item.target.subject_player_id): item
                for item in artifact.retrospective_ratings.resolutions
            }
        )
    rating_complete_ids: list[str] = []
    chronology_ids: list[str] = []
    for game_id in reciprocal_ids:
        event_id = semantic_id("chess-game-event-v1", {"source_game_id": game_id})
        left = observation_maps[0][event_id]
        right = observation_maps[1][event_id]
        keys = (
            (game_id, left.player_id),
            (game_id, right.player_id),
        )
        if any(
            rating_maps[index].get(key) is None
            or rating_maps[index][key].evidence is None
            for index in range(2)
            for key in keys
        ):
            continue
        rating_complete_ids.append(game_id)
        target_start = left.event_start_utc
        has_left_history = any(
            item.player_id == left.player_id and item.observed_at_utc < target_start
            for item in artifacts[0].profile_batch.observations
        )
        has_right_history = any(
            item.player_id == right.player_id and item.observed_at_utc < target_start
            for item in artifacts[1].profile_batch.observations
        )
        if has_left_history and has_right_history:
            chronology_ids.append(game_id)

    all_starts = [item.event_start_utc for artifact in artifacts for item in artifact.performance_replay]
    all_ends = [item.game_end_utc for artifact in artifacts for item in artifact.performance_replay]
    if not all_starts or not all_ends:
        raise MatchupCalibrationError("profile corpora do not contain a development window")
    audit = MatchupCalibrationCorpusAudit(
        shared_source_game_count=len(shared_ids),
        reciprocal_verified_game_count=len(reciprocal_ids),
        retrospective_rating_complete_count=len(rating_complete_ids),
        actual_chronology_eligible_count=len(chronology_ids),
        constructed_feature_row_count=0,
        side_a_win_count=0,
        draw_count=0,
        side_b_win_count=0,
        shared_source_game_ids=shared_ids,
        reciprocal_verified_game_ids=tuple(reciprocal_ids),
        chronology_eligible_game_ids=tuple(chronology_ids),
    )
    blockers = _readiness_blockers(
        audit,
        policy,
        len(features),
        feature_row_builder_available=False,
        holdout=holdout,
    )
    return MatchupCalibrationReadinessArtifact(
        contract_version=MATCHUP_CALIBRATION_READINESS_CONTRACT_VERSION,
        source_profile_artifact_ids=artifact_ids,
        source_profile_selection_ids=selection_ids,
        context=context,
        features=features,
        development_window_start_utc=min(all_starts),
        development_window_end_utc=max(all_ends),
        holdout=holdout,
        policy=policy,
        corpus_audit=audit,
        feature_row_builder_available=False,
        blockers=blockers,
    )


def render_matchup_calibration_readiness_bytes(
    artifact: MatchupCalibrationReadinessArtifact,
) -> bytes:
    if not isinstance(artifact, MatchupCalibrationReadinessArtifact):
        raise MatchupCalibrationError("artifact must be MatchupCalibrationReadinessArtifact")
    rendered = canonical_json(artifact.to_mapping()).encode("utf-8") + b"\n"
    if len(rendered) > MAX_CALIBRATION_ARTIFACT_BYTES:
        raise MatchupCalibrationError("readiness artifact exceeds its serialization bound")
    return rendered


def _load_json_mapping(data: bytes, *, label: str) -> Mapping[str, Any]:
    if not isinstance(data, bytes) or not data or len(data) > MAX_CALIBRATION_ARTIFACT_BYTES:
        raise MatchupCalibrationError(f"{label} bytes are empty or exceed their bound")
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise MatchupCalibrationError(f"{label} contains a duplicate JSON key")
            result[key] = value
        return result
    def reject_constant(value: str) -> None:
        raise MatchupCalibrationError(f"{label} contains non-finite JSON number {value}")
    try:
        parsed = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except MatchupCalibrationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise MatchupCalibrationError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, Mapping):
        raise MatchupCalibrationError(f"{label} must be a JSON object")
    stack: list[tuple[object, int]] = [(parsed, 1)]
    while stack:
        item, depth = stack.pop()
        if depth > 32:
            raise MatchupCalibrationError(f"{label} exceeds the JSON nesting bound")
        if isinstance(item, Mapping):
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth + 1) for child in item)
    return parsed


def load_matchup_calibration_readiness_bytes(
    data: bytes,
) -> MatchupCalibrationReadinessArtifact:
    value = _load_json_mapping(data, label="readiness artifact")
    keys = {
        "artifact_id", "blockers", "claim_boundary", "context", "contract_version",
        "corpus_audit", "development_window", "feature_row_builder_available", "features",
        "holdout", "policy", "source_profile_artifact_ids",
        "source_profile_selection_ids", "status",
    }
    _exact_keys(value, keys, "readiness artifact")
    expected_claim = {
        "calibrated_matchup_probability_available": False,
        "claim_boundary_version": MATCHUP_CALIBRATION_CLAIM_BOUNDARY_VERSION,
        "development_coefficients_available": False,
        "holdout_was_consumed": False,
    }
    if value["claim_boundary"] != expected_claim:
        raise MatchupCalibrationError("readiness claim boundary is unsupported")
    window = value["development_window"]
    _exact_keys(window, {"end_utc", "start_utc"}, "development window")
    if not all(isinstance(value[key], list) for key in (
        "blockers", "features", "source_profile_artifact_ids", "source_profile_selection_ids"
    )):
        raise MatchupCalibrationError("readiness arrays have invalid types")
    artifact = MatchupCalibrationReadinessArtifact(
        contract_version=value["contract_version"],
        source_profile_artifact_ids=tuple(value["source_profile_artifact_ids"]),
        source_profile_selection_ids=tuple(value["source_profile_selection_ids"]),
        context=MatchupCalibrationContext.from_mapping(value["context"]),
        features=tuple(MatchupCalibrationFeatureDefinition.from_mapping(item) for item in value["features"]),
        development_window_start_utc=parse_utc_text(window["start_utc"], "development start"),
        development_window_end_utc=parse_utc_text(window["end_utc"], "development end"),
        holdout=MatchupCalibrationHoldout.from_mapping(value["holdout"]),
        policy=MatchupCalibrationReadinessPolicy.from_mapping(value["policy"]),
        corpus_audit=MatchupCalibrationCorpusAudit.from_mapping(value["corpus_audit"]),
        feature_row_builder_available=value["feature_row_builder_available"],
        blockers=tuple(value["blockers"]),
    )
    if value["artifact_id"] != artifact.artifact_id or value["status"] != artifact.status.value:
        raise MatchupCalibrationError("readiness identity or status does not replay")
    if render_matchup_calibration_readiness_bytes(artifact) != data:
        raise MatchupCalibrationError("readiness artifact is not canonical")
    return artifact


@dataclass(frozen=True, slots=True)
class MatchupCalibrationWriteResult:
    status: MatchupCalibrationWriteStatus
    path: Path
    artifact_id: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, MatchupCalibrationWriteStatus):
            raise MatchupCalibrationError("write status must be typed")
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise MatchupCalibrationError("write path must be absolute")
        if self.path != self.path.resolve(strict=False):
            raise MatchupCalibrationError("write path must be canonical and direct")
        _identifier(self.artifact_id, "artifact_id")
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise MatchupCalibrationError("write SHA-256 is invalid")
        if not 1 <= _count(
            self.byte_count,
            "write byte_count",
            maximum=MAX_CALIBRATION_ARTIFACT_BYTES,
        ) <= MAX_CALIBRATION_ARTIFACT_BYTES:
            raise MatchupCalibrationError("write byte_count is outside its bound")


def _open_direct_parent(path: Path, *, label: str) -> int:
    """Pin a canonical parent while refusing every component symlink."""

    if not isinstance(path, Path) or not path.is_absolute():
        raise MatchupCalibrationError(f"{label} path must be absolute")
    if path != path.resolve(strict=False):
        raise MatchupCalibrationError(f"{label} path must be canonical and direct")
    if not path.name:
        raise MatchupCalibrationError(f"{label} path must name a file")
    try:
        expected_parent = os.lstat(path.parent)
    except OSError as exc:
        raise MatchupCalibrationError(f"{label} parent is unavailable") from exc
    if stat.S_ISLNK(expected_parent.st_mode) or not stat.S_ISDIR(expected_parent.st_mode):
        raise MatchupCalibrationError(f"{label} parent must be a direct directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        descriptor = os.open(path.anchor, flags)
        for component in path.parent.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except BaseException:
                os.close(descriptor)
                raise
            os.close(descriptor)
            descriptor = child
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_dev != expected_parent.st_dev
            or metadata.st_ino != expected_parent.st_ino
        ):
            os.close(descriptor)
            raise MatchupCalibrationError(f"{label} parent was rebound while being opened")
        return descriptor
    except MatchupCalibrationError:
        raise
    except OSError as exc:
        raise MatchupCalibrationError(f"{label} parent cannot be opened directly") from exc


def _binding_matches(
    path: Path,
    *,
    parent_descriptor: int,
    file_metadata: os.stat_result,
    label: str,
) -> bool:
    rebound_parent = _open_direct_parent(path, label=label)
    try:
        original_parent = os.fstat(parent_descriptor)
        current_parent = os.fstat(rebound_parent)
        if (
            current_parent.st_dev != original_parent.st_dev
            or current_parent.st_ino != original_parent.st_ino
        ):
            return False
        try:
            rebound = os.stat(
                path.name,
                dir_fd=rebound_parent,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return (
            stat.S_ISREG(rebound.st_mode)
            and rebound.st_dev == file_metadata.st_dev
            and rebound.st_ino == file_metadata.st_ino
            and rebound.st_mode == file_metadata.st_mode
            and rebound.st_size == file_metadata.st_size
            and rebound.st_mtime_ns == file_metadata.st_mtime_ns
        )
    finally:
        os.close(rebound_parent)


def _read_direct_readiness_at(
    parent_descriptor: int,
    name: str,
) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        raise MatchupCalibrationError("readiness artifact cannot be opened directly") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or stat.S_IMODE(before.st_mode) != 0o600:
            raise MatchupCalibrationError("readiness artifact must be a direct mode-0600 regular file")
        if not 1 <= before.st_size <= MAX_CALIBRATION_ARTIFACT_BYTES:
            raise MatchupCalibrationError("readiness artifact size is outside its bound")
        chunks: list[bytes] = []
        remaining = MAX_CALIBRATION_ARTIFACT_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        if (
            len(raw) != before.st_size
            or after.st_dev != before.st_dev
            or after.st_ino != before.st_ino
            or after.st_mode != before.st_mode
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            raise MatchupCalibrationError("readiness artifact changed while being read")
        return raw, after
    finally:
        os.close(descriptor)


def _existing_readiness_at(
    parent_descriptor: int,
    name: str,
) -> tuple[bytes, os.stat_result] | None:
    try:
        return _read_direct_readiness_at(parent_descriptor, name)
    except MatchupCalibrationError as exc:
        try:
            os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError:
            raise exc
        raise


def _unlink_created_file(
    parent_descriptor: int,
    name: str,
    expected: os.stat_result,
) -> None:
    try:
        current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    if current.st_dev == expected.st_dev and current.st_ino == expected.st_ino:
        os.unlink(name, dir_fd=parent_descriptor)
        os.fsync(parent_descriptor)


def write_matchup_calibration_readiness_artifact(
    path: Path,
    artifact: MatchupCalibrationReadinessArtifact,
) -> MatchupCalibrationWriteResult:
    """Crash-safe create or exact reuse of one private canonical artifact."""

    rendered = render_matchup_calibration_readiness_bytes(artifact)
    digest = hashlib.sha256(rendered).hexdigest()
    parent_descriptor = _open_direct_parent(path, label="readiness output")
    temporary: str | None = None
    staging_descriptor: int | None = None
    created_metadata: os.stat_result | None = None
    status_value: MatchupCalibrationWriteStatus
    try:
        existing = _existing_readiness_at(parent_descriptor, path.name)
        if existing is not None:
            existing_raw, existing_metadata = existing
            if existing_raw != rendered:
                raise MatchupCalibrationError("readiness path already contains different bytes")
            if not _binding_matches(
                path,
                parent_descriptor=parent_descriptor,
                file_metadata=existing_metadata,
                label="existing readiness artifact",
            ):
                raise MatchupCalibrationError("existing readiness pathname was rebound")
            return MatchupCalibrationWriteResult(
                status=MatchupCalibrationWriteStatus.REUSED,
                path=path,
                artifact_id=artifact.artifact_id,
                sha256=digest,
                byte_count=len(rendered),
            )

        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                staging_descriptor = os.open(
                    candidate,
                    flags,
                    0o600,
                    dir_fd=parent_descriptor,
                )
            except FileExistsError:
                continue
            temporary = candidate
            break
        else:
            raise MatchupCalibrationError("cannot allocate a unique readiness staging file")
        try:
            view = memoryview(rendered)
            written = 0
            while written < len(view):
                count = os.write(staging_descriptor, view[written:])
                if count <= 0:
                    raise MatchupCalibrationError("readiness staging write did not progress")
                written += count
            os.fsync(staging_descriptor)
            staged_metadata = os.fstat(staging_descriptor)
        except BaseException:
            os.close(staging_descriptor)
            staging_descriptor = None
            raise
        try:
            os.link(
                temporary,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            concurrent = _existing_readiness_at(parent_descriptor, path.name)
            if concurrent is None or concurrent[0] != rendered:
                raise MatchupCalibrationError("concurrent readiness publication conflicts")
            status_value = MatchupCalibrationWriteStatus.REUSED
        else:
            created_metadata = os.stat(
                path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            current_staged_metadata = os.fstat(staging_descriptor)
            if (
                created_metadata.st_dev != staged_metadata.st_dev
                or created_metadata.st_ino != staged_metadata.st_ino
                or stat.S_IMODE(created_metadata.st_mode) != 0o600
                or created_metadata.st_size != len(rendered)
                or current_staged_metadata.st_mode != staged_metadata.st_mode
                or current_staged_metadata.st_size != staged_metadata.st_size
                or current_staged_metadata.st_mtime_ns != staged_metadata.st_mtime_ns
                or created_metadata.st_mtime_ns != staged_metadata.st_mtime_ns
            ):
                raise MatchupCalibrationError("readiness publication changed its staged inode")
            status_value = MatchupCalibrationWriteStatus.CREATED
        os.unlink(temporary, dir_fd=parent_descriptor)
        temporary = None
        os.fsync(parent_descriptor)
        published = _existing_readiness_at(parent_descriptor, path.name)
        if published is None or published[0] != rendered:
            raise MatchupCalibrationError("published readiness artifact failed exact verification")
        if not _binding_matches(
            path,
            parent_descriptor=parent_descriptor,
            file_metadata=published[1],
            label="published readiness artifact",
        ):
            if created_metadata is not None:
                _unlink_created_file(parent_descriptor, path.name, created_metadata)
            raise MatchupCalibrationError("readiness output parent or pathname was rebound")
    except BaseException:
        if created_metadata is not None:
            _unlink_created_file(parent_descriptor, path.name, created_metadata)
        raise
    finally:
        if staging_descriptor is not None:
            os.close(staging_descriptor)
        if temporary is not None:
            try:
                os.unlink(temporary, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        os.close(parent_descriptor)
    return MatchupCalibrationWriteResult(
        status=status_value,
        path=path,
        artifact_id=artifact.artifact_id,
        sha256=digest,
        byte_count=len(rendered),
    )


def _freeze_feature_values(
    value: Mapping[str, float],
    *,
    expected_names: tuple[str, ...] | None = None,
) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise MatchupCalibrationError("feature_values must be an object")
    frozen: dict[str, float] = {}
    for raw_name, raw_value in value.items():
        if len(frozen) >= MAX_CALIBRATION_FEATURES:
            raise MatchupCalibrationError("feature_values exceed their bound")
        name = _metric_name(raw_name, "feature_values key")
        if name in frozen:
            raise MatchupCalibrationError("feature_values repeat a metric")
        converted = _finite(raw_value, f"feature_values[{name}]")
        if abs(converted) > 1_000.0:
            raise MatchupCalibrationError("feature value exceeds its safe absolute bound")
        frozen[name] = converted
    if not frozen:
        raise MatchupCalibrationError("feature_values cannot be empty")
    names = tuple(sorted(frozen))
    if expected_names is not None and names != expected_names:
        raise MatchupCalibrationError("feature_values do not exactly cover declared features")
    return MappingProxyType(dict(sorted(frozen.items())))


@dataclass(frozen=True, slots=True)
class MatchupCalibrationDevelopmentRow:
    event_id: str
    event_start_utc: datetime
    outcome_observed_at_utc: datetime
    side_a_player_id: str
    side_b_player_id: str
    side_a_profile_snapshot_id: str
    side_b_profile_snapshot_id: str
    side_a_source_profile_artifact_id: str
    side_b_source_profile_artifact_id: str
    outcome: Outcome
    baseline_probabilities: WdlProbabilities
    feature_values: Mapping[str, float]
    feature_evidence_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "event_id", "side_a_player_id", "side_b_player_id",
            "side_a_profile_snapshot_id", "side_b_profile_snapshot_id",
            "side_a_source_profile_artifact_id", "side_b_source_profile_artifact_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.side_a_player_id == self.side_b_player_id:
            raise MatchupCalibrationError("development row players must differ")
        if self.side_a_source_profile_artifact_id == self.side_b_source_profile_artifact_id:
            raise MatchupCalibrationError("development row requires two profile artifacts")
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.outcome_observed_at_utc, "outcome_observed_at_utc")
        if self.outcome_observed_at_utc <= self.event_start_utc:
            raise MatchupCalibrationError("development outcome must resolve after event start")
        if not isinstance(self.outcome, Outcome):
            raise MatchupCalibrationError("development outcome must be Outcome")
        if not isinstance(self.baseline_probabilities, WdlProbabilities):
            raise MatchupCalibrationError("baseline_probabilities must be WdlProbabilities")
        object.__setattr__(self, "feature_values", _freeze_feature_values(self.feature_values))
        evidence = _exact_tuple(
            self.feature_evidence_ids,
            "feature_evidence_ids",
            str,
            maximum=MAX_CALIBRATION_FEATURES * 64,
        )
        evidence = tuple(_identifier(item, "feature_evidence_id") for item in evidence)
        if not evidence or evidence != tuple(sorted(set(evidence))):
            raise MatchupCalibrationError("feature evidence IDs must be non-empty and canonical")
        object.__setattr__(self, "feature_evidence_ids", evidence)

    @property
    def row_id(self) -> str:
        return semantic_id("matchup-calibration-development-row-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "baseline_probabilities": {
                "draw": self.baseline_probabilities.draw,
                "side_a_win": self.baseline_probabilities.side_a_win,
                "side_b_win": self.baseline_probabilities.side_b_win,
            },
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "feature_evidence_ids": list(self.feature_evidence_ids),
            "feature_values": dict(self.feature_values),
            "outcome": self.outcome.value,
            "outcome_observed_at_utc": utc_text(self.outcome_observed_at_utc),
            "side_a_player_id": self.side_a_player_id,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_a_source_profile_artifact_id": self.side_a_source_profile_artifact_id,
            "side_b_player_id": self.side_b_player_id,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "side_b_source_profile_artifact_id": self.side_b_source_profile_artifact_id,
        }

    def to_mapping(self) -> dict[str, object]:
        return {"row_id": self.row_id, **self._content_mapping()}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationDevelopmentRow":
        keys = {
            "baseline_probabilities", "event_id", "event_start_utc",
            "feature_evidence_ids", "feature_values", "outcome",
            "outcome_observed_at_utc", "row_id", "side_a_player_id",
            "side_a_profile_snapshot_id", "side_a_source_profile_artifact_id",
            "side_b_player_id", "side_b_profile_snapshot_id",
            "side_b_source_profile_artifact_id",
        }
        _exact_keys(value, keys, "development row")
        baseline = value["baseline_probabilities"]
        _exact_keys(baseline, {"draw", "side_a_win", "side_b_win"}, "row baseline")
        if not isinstance(value["feature_evidence_ids"], list) or not isinstance(value["feature_values"], Mapping):
            raise MatchupCalibrationError("development row feature payload is malformed")
        try:
            outcome = Outcome(value["outcome"])
        except (TypeError, ValueError) as exc:
            raise MatchupCalibrationError("development row outcome is unsupported") from exc
        row = cls(
            event_id=value["event_id"],
            event_start_utc=parse_utc_text(value["event_start_utc"], "row event start"),
            outcome_observed_at_utc=parse_utc_text(
                value["outcome_observed_at_utc"], "row outcome observed"
            ),
            side_a_player_id=value["side_a_player_id"],
            side_b_player_id=value["side_b_player_id"],
            side_a_profile_snapshot_id=value["side_a_profile_snapshot_id"],
            side_b_profile_snapshot_id=value["side_b_profile_snapshot_id"],
            side_a_source_profile_artifact_id=value["side_a_source_profile_artifact_id"],
            side_b_source_profile_artifact_id=value["side_b_source_profile_artifact_id"],
            outcome=outcome,
            baseline_probabilities=WdlProbabilities(
                side_a_win=baseline["side_a_win"],
                draw=baseline["draw"],
                side_b_win=baseline["side_b_win"],
            ),
            feature_values=dict(value["feature_values"]),
            feature_evidence_ids=tuple(value["feature_evidence_ids"]),
        )
        if value["row_id"] != row.row_id:
            raise MatchupCalibrationError("development row identity does not replay")
        return row


@dataclass(frozen=True, slots=True)
class MatchupCalibrationDevelopmentDataset:
    context: MatchupCalibrationContext
    features: tuple[MatchupCalibrationFeatureDefinition, ...]
    source_profile_artifact_ids: tuple[str, ...]
    development_window_start_utc: datetime
    development_window_end_utc: datetime
    holdout: MatchupCalibrationHoldout
    readiness_policy: MatchupCalibrationReadinessPolicy
    rows: tuple[MatchupCalibrationDevelopmentRow, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.context, MatchupCalibrationContext):
            raise MatchupCalibrationError("dataset context must be MatchupCalibrationContext")
        features = _exact_tuple(
            self.features, "dataset features", MatchupCalibrationFeatureDefinition,
            maximum=MAX_CALIBRATION_FEATURES,
        )
        if not features or features != tuple(sorted(features, key=lambda item: item.metric_name)):
            raise MatchupCalibrationError("dataset features must be non-empty and canonical")
        names = tuple(item.metric_name for item in features)
        if len(set(names)) != len(names):
            raise MatchupCalibrationError("dataset features repeat a metric")
        source_ids = _exact_tuple(
            self.source_profile_artifact_ids, "source_profile_artifact_ids", str, maximum=64
        )
        source_ids = tuple(_identifier(item, "source profile artifact ID") for item in source_ids)
        if len(source_ids) < 2 or source_ids != tuple(sorted(set(source_ids))):
            raise MatchupCalibrationError("dataset requires canonical distinct profile artifact IDs")
        require_utc(self.development_window_start_utc, "development_window_start_utc")
        require_utc(self.development_window_end_utc, "development_window_end_utc")
        if self.development_window_start_utc >= self.development_window_end_utc:
            raise MatchupCalibrationError("development window must have positive duration")
        if not isinstance(self.holdout, MatchupCalibrationHoldout):
            raise MatchupCalibrationError("dataset holdout must be MatchupCalibrationHoldout")
        if not isinstance(self.readiness_policy, MatchupCalibrationReadinessPolicy):
            raise MatchupCalibrationError("dataset readiness_policy must be typed")
        rows = _exact_tuple(
            self.rows, "development rows", MatchupCalibrationDevelopmentRow,
            maximum=MAX_CALIBRATION_EXAMPLES,
        )
        if tuple(sorted(rows, key=lambda item: (item.event_start_utc, item.event_id))) != rows:
            raise MatchupCalibrationError("development rows must be in canonical chronology")
        if len({item.event_id for item in rows}) != len(rows):
            raise MatchupCalibrationError("development rows repeat an event")
        for row in rows:
            if not (
                self.development_window_start_utc <= row.event_start_utc
                and row.outcome_observed_at_utc <= self.development_window_end_utc
            ):
                raise MatchupCalibrationError("development row falls outside its frozen window")
            if not {
                row.side_a_source_profile_artifact_id,
                row.side_b_source_profile_artifact_id,
            } <= set(source_ids):
                raise MatchupCalibrationError("development row names an unbound profile artifact")
            _freeze_feature_values(row.feature_values, expected_names=names)
        required = self.readiness_policy.required_examples(len(features))
        if len(rows) < required:
            raise MatchupCalibrationError(
                f"development dataset requires at least {required} complete rows"
            )
        outcome_counts = {outcome: sum(row.outcome is outcome for row in rows) for outcome in Outcome}
        if any(
            outcome_counts[outcome] < self.readiness_policy.minimum_each_outcome
            for outcome in Outcome
        ):
            raise MatchupCalibrationError("development dataset lacks required W/D/L diversity")
        for name in names:
            values = {row.feature_values[name] for row in rows}
            if len(values) < 2:
                raise MatchupCalibrationError(f"development feature {name} has no variation")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "source_profile_artifact_ids", source_ids)
        object.__setattr__(self, "rows", rows)

    @property
    def dataset_id(self) -> str:
        return semantic_id("matchup-calibration-development-dataset-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        counts = {outcome.value: sum(row.outcome is outcome for row in self.rows) for outcome in Outcome}
        return {
            "context": self.context.to_mapping(),
            "development_window": {
                "end_utc": utc_text(self.development_window_end_utc),
                "start_utc": utc_text(self.development_window_start_utc),
            },
            "features": [item.to_mapping() for item in self.features],
            "holdout": self.holdout.to_mapping(),
            "outcome_counts": counts,
            "readiness_policy": self.readiness_policy.to_mapping(),
            "row_count": len(self.rows),
            "rows": [item.to_mapping() for item in self.rows],
            "source_profile_artifact_ids": list(self.source_profile_artifact_ids),
        }

    def to_mapping(self) -> dict[str, object]:
        return {"dataset_id": self.dataset_id, **self._content_mapping()}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationDevelopmentDataset":
        keys = {
            "context", "dataset_id", "development_window", "features", "holdout",
            "outcome_counts", "readiness_policy", "row_count", "rows",
            "source_profile_artifact_ids",
        }
        _exact_keys(value, keys, "development dataset")
        window = value["development_window"]
        _exact_keys(window, {"end_utc", "start_utc"}, "dataset development window")
        if not all(isinstance(value[key], list) for key in ("features", "rows", "source_profile_artifact_ids")):
            raise MatchupCalibrationError("development dataset arrays are malformed")
        dataset = cls(
            context=MatchupCalibrationContext.from_mapping(value["context"]),
            features=tuple(MatchupCalibrationFeatureDefinition.from_mapping(item) for item in value["features"]),
            source_profile_artifact_ids=tuple(value["source_profile_artifact_ids"]),
            development_window_start_utc=parse_utc_text(window["start_utc"], "dataset start"),
            development_window_end_utc=parse_utc_text(window["end_utc"], "dataset end"),
            holdout=MatchupCalibrationHoldout.from_mapping(value["holdout"]),
            readiness_policy=MatchupCalibrationReadinessPolicy.from_mapping(value["readiness_policy"]),
            rows=tuple(MatchupCalibrationDevelopmentRow.from_mapping(item) for item in value["rows"]),
        )
        replay = dataset.to_mapping()
        if value["dataset_id"] != dataset.dataset_id or value["row_count"] != len(dataset.rows) or value["outcome_counts"] != replay["outcome_counts"]:
            raise MatchupCalibrationError("development dataset summaries do not replay")
        return dataset


@dataclass(frozen=True, slots=True)
class MatchupCalibrationAlgorithmConfig:
    coefficient_candidates: tuple[float, ...]
    coordinate_rounds: int
    l2_penalty: float
    max_fit_work: int = MAX_CALIBRATION_FIT_WORK
    algorithm_id: str = MATCHUP_CALIBRATION_ALGORITHM_ID
    code_version: str = MATCHUP_CALIBRATION_CODE_VERSION

    def __post_init__(self) -> None:
        if self.algorithm_id != MATCHUP_CALIBRATION_ALGORITHM_ID or self.code_version != MATCHUP_CALIBRATION_CODE_VERSION:
            raise MatchupCalibrationError("calibration algorithm or code version is unsupported")
        if type(self.coefficient_candidates) is not tuple:
            raise MatchupCalibrationError("coefficient_candidates must be an immutable tuple")
        candidates = tuple(_finite(item, "coefficient candidate") for item in self.coefficient_candidates)
        if not 3 <= len(candidates) <= 101 or candidates != tuple(sorted(set(candidates))):
            raise MatchupCalibrationError("coefficient candidates must be canonical and unique")
        if 0.0 not in candidates or any(abs(item) > 100.0 for item in candidates):
            raise MatchupCalibrationError("coefficient grid must explicitly contain zero within safe bounds")
        rounds = _count(self.coordinate_rounds, "coordinate_rounds", maximum=100)
        if rounds == 0:
            raise MatchupCalibrationError("coordinate_rounds must be positive")
        penalty = _finite(self.l2_penalty, "l2_penalty")
        if not 0.0 <= penalty <= 1_000.0:
            raise MatchupCalibrationError("l2_penalty is outside its bound")
        work = _count(self.max_fit_work, "max_fit_work", maximum=MAX_CALIBRATION_FIT_WORK)
        if work == 0:
            raise MatchupCalibrationError("max_fit_work must be positive")
        object.__setattr__(self, "coefficient_candidates", candidates)
        object.__setattr__(self, "coordinate_rounds", rounds)
        object.__setattr__(self, "l2_penalty", penalty)
        object.__setattr__(self, "max_fit_work", work)

    def to_mapping(self) -> dict[str, object]:
        return {
            "algorithm_id": self.algorithm_id,
            "code_version": self.code_version,
            "coefficient_candidates": list(self.coefficient_candidates),
            "coordinate_rounds": self.coordinate_rounds,
            "l2_penalty": self.l2_penalty,
            "max_fit_work": self.max_fit_work,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationAlgorithmConfig":
        _exact_keys(
            value,
            {"algorithm_id", "code_version", "coefficient_candidates", "coordinate_rounds", "l2_penalty", "max_fit_work"},
            "algorithm config",
        )
        if not isinstance(value["coefficient_candidates"], list):
            raise MatchupCalibrationError("coefficient_candidates must be an array")
        return cls(
            coefficient_candidates=tuple(value["coefficient_candidates"]),
            coordinate_rounds=value["coordinate_rounds"],
            l2_penalty=value["l2_penalty"],
            max_fit_work=value["max_fit_work"],
            algorithm_id=value["algorithm_id"],
            code_version=value["code_version"],
        )


def _adjust_for_fit(
    baseline: WdlProbabilities,
    adjustment: float,
    context: MatchupCalibrationContext,
) -> WdlProbabilities:
    applied = max(-context.max_abs_logit_adjustment, min(context.max_abs_logit_adjustment, adjustment))
    if applied == 0.0:
        return WdlProbabilities(*baseline.ordered())
    logits = (
        math.log(max(context.minimum_probability, baseline.side_a_win)) + applied,
        math.log(max(context.minimum_probability, baseline.draw)),
        math.log(max(context.minimum_probability, baseline.side_b_win)) - applied,
    )
    maximum = max(logits)
    weights = tuple(math.exp(item - maximum) for item in logits)
    denominator = math.fsum(weights)
    return WdlProbabilities(*(item / denominator for item in weights))


def _row_probability(row: MatchupCalibrationDevelopmentRow, coefficients: Mapping[str, float], context: MatchupCalibrationContext) -> WdlProbabilities:
    adjustment = math.fsum(row.feature_values[name] * coefficients[name] for name in sorted(coefficients))
    return _adjust_for_fit(row.baseline_probabilities, adjustment, context)


def _metrics(rows: tuple[MatchupCalibrationDevelopmentRow, ...], coefficients: Mapping[str, float], context: MatchupCalibrationContext) -> tuple[float, float]:
    log_losses: list[float] = []
    briers: list[float] = []
    outcomes = (Outcome.SIDE_A_WIN, Outcome.DRAW, Outcome.SIDE_B_WIN)
    for row in rows:
        probability = _row_probability(row, coefficients, context)
        values = probability.ordered()
        selected = values[outcomes.index(row.outcome)]
        log_losses.append(-math.log(max(context.minimum_probability, selected)))
        briers.append(math.fsum((value - (1.0 if outcome is row.outcome else 0.0)) ** 2 for value, outcome in zip(values, outcomes)))
    return math.fsum(log_losses) / len(rows), math.fsum(briers) / len(rows)


@dataclass(frozen=True, slots=True)
class MatchupCalibrationFitDiagnostics:
    row_count: int
    side_a_win_count: int
    draw_count: int
    side_b_win_count: int
    baseline_mean_log_loss: float
    fitted_mean_log_loss: float
    baseline_mean_brier_score: float
    fitted_mean_brier_score: float
    regularized_objective: float
    rounds_completed: int
    candidate_evaluations: int

    def __post_init__(self) -> None:
        for field_name in (
            "row_count", "side_a_win_count", "draw_count", "side_b_win_count",
            "rounds_completed", "candidate_evaluations",
        ):
            object.__setattr__(self, field_name, _count(getattr(self, field_name), field_name, maximum=MAX_CALIBRATION_FIT_WORK))
        if self.side_a_win_count + self.draw_count + self.side_b_win_count != self.row_count:
            raise MatchupCalibrationError("fit outcome counts do not partition rows")
        for field_name in (
            "baseline_mean_log_loss", "fitted_mean_log_loss",
            "baseline_mean_brier_score", "fitted_mean_brier_score",
            "regularized_objective",
        ):
            value = _finite(getattr(self, field_name), field_name)
            if value < 0.0:
                raise MatchupCalibrationError(f"{field_name} cannot be negative")
            object.__setattr__(self, field_name, value)

    def to_mapping(self) -> dict[str, object]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MatchupCalibrationFitDiagnostics":
        keys = set(cls.__dataclass_fields__)
        _exact_keys(value, keys, "fit diagnostics")
        return cls(**dict(value))


def _fit_payload(
    dataset: MatchupCalibrationDevelopmentDataset,
    algorithm: MatchupCalibrationAlgorithmConfig,
) -> tuple[Mapping[str, float], MatchupCalibrationFitDiagnostics]:
    names = tuple(item.metric_name for item in dataset.features)
    work_bound = len(dataset.rows) * len(names) * len(algorithm.coefficient_candidates) * algorithm.coordinate_rounds
    if work_bound > algorithm.max_fit_work:
        raise MatchupCalibrationError("calibration fit exceeds its explicit work bound")
    coefficients = {name: 0.0 for name in names}
    baseline_log, baseline_brier = _metrics(dataset.rows, coefficients, dataset.context)
    evaluations = 0
    rounds_completed = 0
    for round_index in range(algorithm.coordinate_rounds):
        changed = False
        for name in names:
            candidates: list[tuple[float, float, float]] = []
            for candidate in algorithm.coefficient_candidates:
                trial = dict(coefficients)
                trial[name] = candidate
                log_loss, _ = _metrics(dataset.rows, trial, dataset.context)
                objective = log_loss + algorithm.l2_penalty * math.fsum(value * value for value in trial.values())
                candidates.append((objective, abs(candidate), candidate))
                evaluations += 1
            selected = min(candidates)[2]
            if selected != coefficients[name]:
                coefficients[name] = selected
                changed = True
        rounds_completed = round_index + 1
        if not changed:
            break
    fitted_log, fitted_brier = _metrics(dataset.rows, coefficients, dataset.context)
    objective = fitted_log + algorithm.l2_penalty * math.fsum(value * value for value in coefficients.values())
    diagnostics = MatchupCalibrationFitDiagnostics(
        row_count=len(dataset.rows),
        side_a_win_count=sum(row.outcome is Outcome.SIDE_A_WIN for row in dataset.rows),
        draw_count=sum(row.outcome is Outcome.DRAW for row in dataset.rows),
        side_b_win_count=sum(row.outcome is Outcome.SIDE_B_WIN for row in dataset.rows),
        baseline_mean_log_loss=baseline_log,
        fitted_mean_log_loss=fitted_log,
        baseline_mean_brier_score=baseline_brier,
        fitted_mean_brier_score=fitted_brier,
        regularized_objective=objective,
        rounds_completed=rounds_completed,
        candidate_evaluations=evaluations,
    )
    return MappingProxyType(dict(sorted(coefficients.items()))), diagnostics


@dataclass(frozen=True, slots=True)
class FittedMatchupCalibrationArtifact:
    contract_version: str
    dataset: MatchupCalibrationDevelopmentDataset
    algorithm: MatchupCalibrationAlgorithmConfig
    coefficients: Mapping[str, float]
    diagnostics: MatchupCalibrationFitDiagnostics
    fit_status: MatchupCalibrationFitStatus = MatchupCalibrationFitStatus.DEVELOPMENT_FIT_UNVALIDATED

    def __post_init__(self) -> None:
        if self.contract_version != MATCHUP_CALIBRATION_FIT_CONTRACT_VERSION:
            raise MatchupCalibrationError("fitted calibration contract is unsupported")
        if not isinstance(self.dataset, MatchupCalibrationDevelopmentDataset):
            raise MatchupCalibrationError("fitted calibration requires a development dataset")
        if not isinstance(self.algorithm, MatchupCalibrationAlgorithmConfig):
            raise MatchupCalibrationError("fitted calibration requires its exact algorithm")
        if self.fit_status is not MatchupCalibrationFitStatus.DEVELOPMENT_FIT_UNVALIDATED:
            raise MatchupCalibrationError("fitted calibration claim status is unsupported")
        expected_coefficients, expected_diagnostics = _fit_payload(self.dataset, self.algorithm)
        supplied = _freeze_feature_values(
            self.coefficients,
            expected_names=tuple(item.metric_name for item in self.dataset.features),
        )
        if dict(supplied) != dict(expected_coefficients) or self.diagnostics != expected_diagnostics:
            raise MatchupCalibrationError("fitted coefficients or diagnostics do not replay")
        object.__setattr__(self, "coefficients", expected_coefficients)

    @property
    def context(self) -> MatchupCalibrationContext:
        return self.dataset.context

    def _content_mapping(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm.to_mapping(),
            "claim_boundary": {
                "calibrated_matchup_probability_available": False,
                "claim_boundary_version": MATCHUP_CALIBRATION_CLAIM_BOUNDARY_VERSION,
                "development_coefficients_available": True,
                "fit_status": self.fit_status.value,
                "holdout_was_consumed": False,
                "production_forecast_eligible": False,
            },
            "coefficients": dict(self.coefficients),
            "contract_version": self.contract_version,
            "dataset": self.dataset.to_mapping(),
            "diagnostics": self.diagnostics.to_mapping(),
            "fit_status": self.fit_status.value,
            "holdout": self.dataset.holdout.to_mapping(),
        }

    @property
    def artifact_id(self) -> str:
        return semantic_id("fitted-matchup-calibration-artifact-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"artifact_id": self.artifact_id, **self._content_mapping()}


def fit_matchup_calibration(
    dataset: MatchupCalibrationDevelopmentDataset,
    algorithm: MatchupCalibrationAlgorithmConfig,
) -> FittedMatchupCalibrationArtifact:
    if not isinstance(dataset, MatchupCalibrationDevelopmentDataset) or not isinstance(
        algorithm, MatchupCalibrationAlgorithmConfig
    ):
        raise MatchupCalibrationError("fit requires typed dataset and algorithm")
    coefficients, diagnostics = _fit_payload(dataset, algorithm)
    return FittedMatchupCalibrationArtifact(
        contract_version=MATCHUP_CALIBRATION_FIT_CONTRACT_VERSION,
        dataset=dataset,
        algorithm=algorithm,
        coefficients=coefficients,
        diagnostics=diagnostics,
    )


def render_fitted_matchup_calibration_bytes(
    artifact: FittedMatchupCalibrationArtifact,
) -> bytes:
    if not isinstance(artifact, FittedMatchupCalibrationArtifact):
        raise MatchupCalibrationError("artifact must be FittedMatchupCalibrationArtifact")
    rendered = canonical_json(artifact.to_mapping()).encode("utf-8") + b"\n"
    if len(rendered) > MAX_CALIBRATION_ARTIFACT_BYTES:
        raise MatchupCalibrationError("fitted artifact exceeds its serialization bound")
    return rendered


def load_fitted_matchup_calibration_bytes(data: bytes) -> FittedMatchupCalibrationArtifact:
    value = _load_json_mapping(data, label="fitted calibration artifact")
    keys = {
        "algorithm", "artifact_id", "claim_boundary", "coefficients",
        "contract_version", "dataset", "diagnostics", "fit_status", "holdout",
    }
    _exact_keys(value, keys, "fitted calibration artifact")
    if not isinstance(value["coefficients"], Mapping):
        raise MatchupCalibrationError("fitted coefficients must be an object")
    try:
        fit_status = MatchupCalibrationFitStatus(value["fit_status"])
    except (TypeError, ValueError) as exc:
        raise MatchupCalibrationError("fit status is unsupported") from exc
    artifact = FittedMatchupCalibrationArtifact(
        contract_version=value["contract_version"],
        dataset=MatchupCalibrationDevelopmentDataset.from_mapping(value["dataset"]),
        algorithm=MatchupCalibrationAlgorithmConfig.from_mapping(value["algorithm"]),
        coefficients=dict(value["coefficients"]),
        diagnostics=MatchupCalibrationFitDiagnostics.from_mapping(value["diagnostics"]),
        fit_status=fit_status,
    )
    if value["artifact_id"] != artifact.artifact_id or value["holdout"] != artifact.dataset.holdout.to_mapping() or value["claim_boundary"] != artifact._content_mapping()["claim_boundary"]:
        raise MatchupCalibrationError("fitted artifact identity or claims do not replay")
    if render_fitted_matchup_calibration_bytes(artifact) != data:
        raise MatchupCalibrationError("fitted calibration artifact is not canonical")
    return artifact


__all__ = [
    "EXACT_TERMINAL_POLICY",
    "MATCHUP_CALIBRATION_ALGORITHM_ID",
    "MATCHUP_CALIBRATION_AUDIT_CONTEXT_ID",
    "MATCHUP_CALIBRATION_CLAIM_BOUNDARY_VERSION",
    "MATCHUP_CALIBRATION_CODE_VERSION",
    "MATCHUP_CALIBRATION_FEATURE_FORMULA_ID",
    "MATCHUP_CALIBRATION_FIT_CONTRACT_VERSION",
    "MATCHUP_CALIBRATION_READINESS_CONTRACT_VERSION",
    "MAX_CALIBRATION_ARTIFACT_BYTES",
    "MatchupCalibrationContext",
    "MatchupCalibrationCorpusAudit",
    "MatchupCalibrationAlgorithmConfig",
    "MatchupCalibrationDevelopmentDataset",
    "MatchupCalibrationDevelopmentRow",
    "MatchupCalibrationError",
    "MatchupCalibrationFeatureDefinition",
    "MatchupCalibrationFitDiagnostics",
    "MatchupCalibrationFitStatus",
    "MatchupCalibrationHoldout",
    "MatchupCalibrationHoldoutStatus",
    "MatchupCalibrationReadinessArtifact",
    "MatchupCalibrationReadinessPolicy",
    "MatchupCalibrationReadinessStatus",
    "MatchupCalibrationWriteResult",
    "MatchupCalibrationWriteStatus",
    "FittedMatchupCalibrationArtifact",
    "assess_profile_pair_calibration_readiness",
    "fit_matchup_calibration",
    "load_fitted_matchup_calibration_bytes",
    "load_matchup_calibration_readiness_bytes",
    "rating_only_probabilities_for_context",
    "render_fitted_matchup_calibration_bytes",
    "render_matchup_calibration_readiness_bytes",
    "write_matchup_calibration_readiness_artifact",
]
