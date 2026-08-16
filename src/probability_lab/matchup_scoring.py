"""Evidence-weighted, auditable player-matchup probabilities.

The rating-only forecast is always computed first and preserved separately.
Opening/profile evidence can move its logits only through coefficients carrying
an explicit external ``calibration_id``.  This module does not fit those
coefficients and does not call descriptive associations causal effects.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from types import MappingProxyType
from typing import Mapping

from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    DomainValidationError,
    WdlProbabilities,
    parse_utc_text,
    require_nonempty,
    utc_text,
)
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    OpeningStatus,
    PlayEnvironment,
    PlayerProfileConfig,
    PlayerProfileSnapshot,
    ProfileColor,
    ProfileSegmentKey,
    RatingEvidence,
    SegmentMetricEstimate,
)


MATCHUP_SCORER_VERSION = "opening-profile-matchup-v1"
EXACT_TERMINAL_POLICY = "exact-terminal-v1"
MATCHUP_ADJUSTMENT_FORMULA_ID = "baseline-symmetric-logit-adjustment-v1"
MATCHUP_ADJUSTMENT_FORMULA = "softmax(log(baseline)+[adjustment,0,-adjustment])"
MATCHUP_FALLBACK_POLICY_ID = "explicit-matchup-fallback-reasons-v1"
MAX_MATCHUP_SCORING_WORK = 250_000
_METRIC = re.compile(r"[a-z][a-z0-9_.-]{0,95}")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")


def _text(value: object, field_name: str, *, maximum: int = 512) -> str:
    if not isinstance(value, str):
        raise DomainValidationError(f"{field_name} must be a string")
    clean = require_nonempty(value, field_name)
    if len(clean) > maximum:
        raise DomainValidationError(f"{field_name} exceeds {maximum} characters")
    return clean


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


def _identifier(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if _IDENTIFIER.fullmatch(clean) is None:
        raise DomainValidationError(f"{field_name} must be an identifier")
    return clean


def _integer(value: object, field_name: str, *, maximum: int = MAX_MATCHUP_SCORING_WORK) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise DomainValidationError(f"{field_name} must be an integer from zero to {maximum}")
    return value


def _unit(value: object, field_name: str) -> float:
    converted = _finite(value, field_name)
    if not 0.0 <= converted <= 1.0:
        raise DomainValidationError(f"{field_name} must be from zero to one")
    return converted


def _ids(value: object, field_name: str, *, maximum: int = MAX_MATCHUP_SCORING_WORK) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise DomainValidationError(f"{field_name} must be an iterable of identifiers")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DomainValidationError(f"{field_name} must be iterable") from exc
    result: list[str] = []
    for raw in iterator:
        if len(result) >= maximum:
            raise DomainValidationError(f"{field_name} exceeds its {maximum}-item bound")
        result.append(_identifier(raw, f"{field_name} item"))
    frozen = tuple(result)
    if tuple(sorted(set(frozen))) != frozen:
        raise DomainValidationError(f"{field_name} must be sorted and unique")
    return frozen


def _path(value: object, field_name: str, *, allow_empty: bool) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise DomainValidationError(f"{field_name} must be an iterable of identifiers")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DomainValidationError(f"{field_name} must be iterable") from exc
    result: list[str] = []
    for raw in iterator:
        if len(result) >= 64:
            raise DomainValidationError(f"{field_name} exceeds its 64-item bound")
        result.append(_identifier(raw, f"{field_name} item"))
    frozen = tuple(result)
    if not allow_empty and not frozen:
        raise DomainValidationError(f"{field_name} must be non-empty")
    if len(set(frozen)) != len(frozen):
        raise DomainValidationError(f"{field_name} must not repeat nodes")
    return frozen


def _typed_tuple(
    value: object,
    field_name: str,
    expected_type: type,
    *,
    maximum: int,
) -> tuple:
    if isinstance(value, (str, bytes, bytearray)):
        raise DomainValidationError(f"{field_name} must be iterable")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DomainValidationError(f"{field_name} must be iterable") from exc
    result: list[object] = []
    for item in iterator:
        if len(result) >= maximum:
            raise DomainValidationError(f"{field_name} exceeds its {maximum}-item bound")
        if not isinstance(item, expected_type):
            raise DomainValidationError(
                f"{field_name} must contain {expected_type.__name__}"
            )
        result.append(item)
    return tuple(result)


def _identifier_pair(value: object, field_name: str) -> tuple[str, str]:
    if isinstance(value, (str, bytes, bytearray)):
        raise DomainValidationError(f"{field_name} must contain two identifiers")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DomainValidationError(f"{field_name} must be iterable") from exc
    result: list[str] = []
    for raw in iterator:
        if len(result) >= 2:
            raise DomainValidationError(f"{field_name} must contain exactly two identifiers")
        result.append(_identifier(raw, f"{field_name} item"))
    if len(result) != 2 or result[0] == result[1]:
        raise DomainValidationError(f"{field_name} must contain two distinct identifiers")
    return (result[0], result[1])


def _rating_pair(value: object, field_name: str) -> tuple[float, float]:
    if isinstance(value, (str, bytes, bytearray)):
        raise DomainValidationError(f"{field_name} must contain two rating values")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DomainValidationError(f"{field_name} must be iterable") from exc
    result: list[float] = []
    for raw in iterator:
        if len(result) >= 2:
            raise DomainValidationError(f"{field_name} must contain exactly two ratings")
        converted = _finite(raw, f"{field_name} item")
        if not 0.0 < converted <= 100_000.0:
            raise DomainValidationError(f"{field_name} contains an out-of-range rating")
        result.append(converted)
    if len(result) != 2:
        raise DomainValidationError(f"{field_name} must contain exactly two ratings")
    return (result[0], result[1])


def _rating_evidence_pair(
    value: object,
    field_name: str,
) -> tuple[RatingEvidence, RatingEvidence]:
    result = _typed_tuple(value, field_name, RatingEvidence, maximum=2)
    if len(result) != 2:
        raise DomainValidationError(f"{field_name} must contain exactly two RatingEvidence values")
    return (result[0], result[1])


def _freeze_scales(value: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise DomainValidationError("metric_logit_scales must be an object")
    frozen: dict[str, float] = {}
    try:
        iterator = iter(value.items())
    except (AttributeError, TypeError) as exc:
        raise DomainValidationError("metric_logit_scales must expose bounded items") from exc
    for entry in iterator:
        if len(frozen) >= 256:
            raise DomainValidationError("metric_logit_scales exceeds its 256-item bound")
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise DomainValidationError("metric_logit_scales contains a malformed item")
        raw_name, raw_scale = entry
        name = _text(raw_name, "metric_logit_scales key", maximum=96)
        if _METRIC.fullmatch(name) is None:
            raise DomainValidationError("metric_logit_scales keys must be metric identifiers")
        if name == "score":
            raise DomainValidationError(
                "raw score is not accepted as a matchup adjustment; use rating_residual"
            )
        scale = _finite(raw_scale, f"metric_logit_scales[{name!r}]")
        if abs(scale) > 100.0:
            raise DomainValidationError("metric logit scales must have absolute value at most 100")
        if name in frozen:
            raise DomainValidationError(f"metric_logit_scales contains duplicate normalized key {name}")
        frozen[name] = scale
    if not frozen:
        raise DomainValidationError("at least one calibrated metric logit scale is required")
    return MappingProxyType(dict(sorted(frozen.items())))


@dataclass(frozen=True, slots=True)
class MatchupScoringConfig:
    """Frozen parameters selected outside the matches being evaluated."""

    calibration_id: str
    expected_profile_config_id: str
    expected_metric_vocabulary_id: str
    expected_source_authority_id: str
    expected_environment: PlayEnvironment
    expected_competition_context_id: str
    expected_rated: bool
    expected_normalized_control_policy_id: str
    expected_rating_authority_id: str
    expected_rating_pool_id: str
    expected_rating_context_id: str
    expected_opening_vocabulary_id: str
    expected_opening_corpus_id: str
    expected_opening_classifier_id: str
    metric_logit_scales: Mapping[str, float]
    opening_match_policy: str = EXACT_TERMINAL_POLICY
    rating_scale: float = 400.0
    base_draw_probability: float = 0.25
    draw_rating_decay: float = 400.0
    opening_prior_strength: float = 20.0
    max_abs_logit_adjustment: float = 1.5
    minimum_probability: float = 1e-12
    max_scoring_work: int = MAX_MATCHUP_SCORING_WORK

    def __post_init__(self) -> None:
        for field_name in (
            "calibration_id",
            "expected_profile_config_id",
            "expected_metric_vocabulary_id",
            "expected_source_authority_id",
            "expected_competition_context_id",
            "expected_normalized_control_policy_id",
            "expected_rating_authority_id",
            "expected_rating_pool_id",
            "expected_rating_context_id",
            "expected_opening_vocabulary_id",
            "expected_opening_corpus_id",
            "expected_opening_classifier_id",
            "opening_match_policy",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if not isinstance(self.expected_environment, PlayEnvironment):
            raise DomainValidationError("expected_environment must be PlayEnvironment")
        if not isinstance(self.expected_rated, bool):
            raise DomainValidationError("expected_rated must be bool")
        if self.expected_normalized_control_policy_id != NORMALIZED_CONTROL_POLICY:
            raise DomainValidationError(
                f"expected_normalized_control_policy_id must be {NORMALIZED_CONTROL_POLICY}"
            )
        if self.opening_match_policy != EXACT_TERMINAL_POLICY:
            raise DomainValidationError("opening_match_policy must be exact-terminal-v1")
        object.__setattr__(self, "metric_logit_scales", _freeze_scales(self.metric_logit_scales))
        for field_name, lower, upper in (
            ("rating_scale", 1.0, 100_000.0),
            ("draw_rating_decay", 1.0, 100_000.0),
            ("opening_prior_strength", 1e-12, 1_000_000.0),
            ("max_abs_logit_adjustment", 0.0, 100.0),
        ):
            converted = _finite(getattr(self, field_name), field_name)
            if not lower <= converted <= upper:
                raise DomainValidationError(f"{field_name} must be from {lower} to {upper}")
            object.__setattr__(self, field_name, converted)
        draw = _finite(self.base_draw_probability, "base_draw_probability")
        if not 0.0 <= draw < 1.0:
            raise DomainValidationError("base_draw_probability must be from zero up to one")
        minimum = _finite(self.minimum_probability, "minimum_probability")
        if not 0.0 < minimum < 1.0 / 3.0:
            raise DomainValidationError("minimum_probability must be between zero and one third")
        object.__setattr__(self, "base_draw_probability", draw)
        object.__setattr__(self, "minimum_probability", minimum)
        work = _integer(self.max_scoring_work, "max_scoring_work")
        if work == 0:
            raise DomainValidationError("max_scoring_work must be positive")
        object.__setattr__(self, "max_scoring_work", work)

    @property
    def config_id(self) -> str:
        return semantic_id("matchup-scoring-config-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "base_draw_probability": self.base_draw_probability,
            "calibration_id": self.calibration_id,
            "draw_rating_decay": self.draw_rating_decay,
            "expected_competition_context_id": self.expected_competition_context_id,
            "expected_environment": self.expected_environment.value,
            "expected_metric_vocabulary_id": self.expected_metric_vocabulary_id,
            "expected_normalized_control_policy_id": self.expected_normalized_control_policy_id,
            "expected_opening_classifier_id": self.expected_opening_classifier_id,
            "expected_opening_corpus_id": self.expected_opening_corpus_id,
            "expected_opening_vocabulary_id": self.expected_opening_vocabulary_id,
            "expected_profile_config_id": self.expected_profile_config_id,
            "expected_rated": self.expected_rated,
            "expected_rating_authority_id": self.expected_rating_authority_id,
            "expected_rating_context_id": self.expected_rating_context_id,
            "expected_rating_pool_id": self.expected_rating_pool_id,
            "expected_source_authority_id": self.expected_source_authority_id,
            "max_abs_logit_adjustment": self.max_abs_logit_adjustment,
            "max_scoring_work": self.max_scoring_work,
            "metric_logit_scales": dict(self.metric_logit_scales),
            "minimum_probability": self.minimum_probability,
            "opening_match_policy": self.opening_match_policy,
            "opening_prior_strength": self.opening_prior_strength,
            "rating_scale": self.rating_scale,
            "scorer_version": MATCHUP_SCORER_VERSION,
        }


@dataclass(frozen=True, slots=True)
class OpeningPathAudit:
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
    scoring_config_id: str
    event_id: str
    side_a_player_id: str
    side_b_player_id: str
    source_authority_id: str
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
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
        if self.status is OpeningStatus.CLASSIFIED and not path:
            raise DomainValidationError("classified audit requires an opening path")
        if self.status is not OpeningStatus.CLASSIFIED and path:
            raise DomainValidationError("closed opening audit cannot carry a path")
        count_a = _integer(self.side_a_count, "side_a_count")
        count_b = _integer(self.side_b_count, "side_b_count")
        eligible_a = _integer(self.side_a_eligible_count, "side_a_eligible_count")
        eligible_b = _integer(self.side_b_eligible_count, "side_b_eligible_count")
        if count_a > eligible_a or count_b > eligible_b:
            raise DomainValidationError("opening count cannot exceed eligible context count")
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
        if len(ids_a) != count_a or len(ids_b) != count_b:
            raise DomainValidationError("opening counts disagree with evidence lineage")
        if len(eligible_ids_a) != eligible_a or len(eligible_ids_b) != eligible_b:
            raise DomainValidationError(
                "opening eligible counts disagree with exact context lineage"
            )
        if not set(ids_a) <= set(eligible_ids_a) or not set(ids_b) <= set(eligible_ids_b):
            raise DomainValidationError("opening evidence lineage must be context eligible")
        share_a = _unit(self.side_a_smoothed_share, "side_a_smoothed_share")
        share_b = _unit(self.side_b_smoothed_share, "side_b_smoothed_share")
        weight = _unit(self.compatibility_weight, "compatibility_weight")
        for field_name in (
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "profile_config_id",
            "scoring_config_id",
            "event_id",
            "side_a_player_id",
            "side_b_player_id",
            "source_authority_id",
            "competition_context_id",
            "normalized_control_policy_id",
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
            raise DomainValidationError("opening audit profile snapshot identities must differ")
        if self.side_a_player_id == self.side_b_player_id:
            raise DomainValidationError("opening audit player identities must differ")
        if not isinstance(self.environment, PlayEnvironment):
            raise DomainValidationError("environment must be PlayEnvironment")
        if not isinstance(self.rated, bool):
            raise DomainValidationError("rated must be bool")
        if self.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY:
            raise DomainValidationError(
                f"normalized_control_policy_id must be {NORMALIZED_CONTROL_POLICY}"
            )
        if not isinstance(self.side_a_color, ProfileColor) or not isinstance(
            self.side_b_color,
            ProfileColor,
        ):
            raise DomainValidationError("opening audit colors must be ProfileColor")
        if self.side_a_color.opposite is not self.side_b_color:
            raise DomainValidationError("opening audit colors must be reciprocal")
        prior = _finite(self.opening_prior_strength, "opening_prior_strength")
        if not 0.0 < prior <= 1_000_000.0:
            raise DomainValidationError("opening_prior_strength must be positive")
        key_count = _integer(self.opening_key_count, "opening_key_count")
        if key_count == 0:
            raise DomainValidationError("opening_key_count must be positive")
        normalizer = _unit(self.compatibility_normalizer, "compatibility_normalizer")
        if normalizer == 0.0:
            raise DomainValidationError("compatibility_normalizer must be positive")
        reliability = _unit(self.reliability_weight, "reliability_weight")
        prior_per_key = prior / key_count
        expected_share_a = (count_a + prior_per_key) / (eligible_a + prior)
        expected_share_b = (count_b + prior_per_key) / (eligible_b + prior)
        if not math.isclose(share_a, expected_share_a, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("side_a_smoothed_share disagrees with exact prior formula")
        if not math.isclose(share_b, expected_share_b, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("side_b_smoothed_share disagrees with exact prior formula")
        expected_reliability = min(
            eligible_a / (eligible_a + prior),
            eligible_b / (eligible_b + prior),
        )
        if not math.isclose(
            reliability,
            expected_reliability,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise DomainValidationError("reliability_weight disagrees with exact evidence formula")
        expected_weight = reliability * math.sqrt(share_a * share_b) / normalizer
        if not math.isclose(weight, expected_weight, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("compatibility_weight disagrees with exact overlap formula")
        if not isinstance(self.exact_terminal_match, bool):
            raise DomainValidationError("exact_terminal_match must be bool")
        expected_match = self.status is OpeningStatus.CLASSIFIED and count_a > 0 and count_b > 0
        if self.exact_terminal_match is not expected_match:
            raise DomainValidationError("exact_terminal_match disagrees with exact evidence counts")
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
    def terminal_opening_id(self) -> str | None:
        return self.opening_path[-1] if self.opening_path else None

    @property
    def audit_id(self) -> str:
        return semantic_id("matchup-opening-path-audit-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "compatibility_weight": self.compatibility_weight,
            "compatibility_normalizer": self.compatibility_normalizer,
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "event_id": self.event_id,
            "exact_terminal_match": self.exact_terminal_match,
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "opening_classifier_id": self.opening_classifier_id,
            "opening_corpus_id": self.opening_corpus_id,
            "opening_key_count": self.opening_key_count,
            "opening_path": list(self.opening_path),
            "opening_prior_strength": self.opening_prior_strength,
            "opening_vocabulary_id": self.opening_vocabulary_id,
            "profile_config_id": self.profile_config_id,
            "rated": self.rated,
            "reliability_weight": self.reliability_weight,
            "scoring_config_id": self.scoring_config_id,
            "side_a_count": self.side_a_count,
            "side_a_color": self.side_a_color.value,
            "side_a_eligible_count": self.side_a_eligible_count,
            "side_a_eligible_observation_ids": list(
                self.side_a_eligible_observation_ids
            ),
            "side_a_observation_ids": list(self.side_a_observation_ids),
            "side_a_player_id": self.side_a_player_id,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_a_smoothed_share": self.side_a_smoothed_share,
            "side_b_count": self.side_b_count,
            "side_b_color": self.side_b_color.value,
            "side_b_eligible_count": self.side_b_eligible_count,
            "side_b_eligible_observation_ids": list(
                self.side_b_eligible_observation_ids
            ),
            "side_b_observation_ids": list(self.side_b_observation_ids),
            "side_b_player_id": self.side_b_player_id,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "side_b_smoothed_share": self.side_b_smoothed_share,
            "source_authority_id": self.source_authority_id,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class MatchupContribution:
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
    calibrated_logit_scale: float
    logit_contribution: float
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
    scoring_config_id: str
    opening_audit_id: str
    event_id: str
    side_a_player_id: str
    side_b_player_id: str
    source_authority_id: str
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
    normalized_control_id: str
    side_a_color: ProfileColor
    side_b_color: ProfileColor

    def __post_init__(self) -> None:
        path = _path(self.opening_path, "opening_path", allow_empty=False)
        object.__setattr__(self, "opening_path", path)
        if self.phase is not None:
            object.__setattr__(self, "phase", _identifier(self.phase, "phase"))
        object.__setattr__(self, "metric_name", _identifier(self.metric_name, "metric_name"))
        object.__setattr__(
            self,
            "metric_definition_id",
            _identifier(self.metric_definition_id, "metric_definition_id"),
        )
        for field_name in (
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "profile_config_id",
            "scoring_config_id",
            "opening_audit_id",
            "event_id",
            "side_a_player_id",
            "side_b_player_id",
            "source_authority_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
        ):
            object.__setattr__(
                self,
                field_name,
                _identifier(getattr(self, field_name), field_name),
            )
        if self.side_a_profile_snapshot_id == self.side_b_profile_snapshot_id:
            raise DomainValidationError("contribution profile snapshot identities must differ")
        if self.side_a_player_id == self.side_b_player_id:
            raise DomainValidationError("contribution player identities must differ")
        if not isinstance(self.environment, PlayEnvironment):
            raise DomainValidationError("environment must be PlayEnvironment")
        if not isinstance(self.rated, bool):
            raise DomainValidationError("rated must be bool")
        if self.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY:
            raise DomainValidationError(
                f"normalized_control_policy_id must be {NORMALIZED_CONTROL_POLICY}"
            )
        if not isinstance(self.side_a_color, ProfileColor) or not isinstance(
            self.side_b_color,
            ProfileColor,
        ):
            raise DomainValidationError("contribution colors must be ProfileColor")
        if self.side_a_color.opposite is not self.side_b_color:
            raise DomainValidationError("contribution colors must be reciprocal")
        finite_fields = (
            "side_a_posterior_mean",
            "side_b_posterior_mean",
            "quality_difference",
            "calibrated_logit_scale",
            "logit_contribution",
        )
        for field_name in finite_fields:
            object.__setattr__(self, field_name, _finite(getattr(self, field_name), field_name))
        if abs(self.calibrated_logit_scale) > 100.0:
            raise DomainValidationError("calibrated_logit_scale has absolute value above 100")
        for field_name in (
            "side_a_normalized_quality",
            "side_b_normalized_quality",
            "side_a_shrinkage_weight",
            "side_b_shrinkage_weight",
            "paired_evidence_weight",
            "opening_compatibility_weight",
        ):
            object.__setattr__(self, field_name, _unit(getattr(self, field_name), field_name))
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
            object.__setattr__(self, field_name, _integer(getattr(self, field_name), field_name))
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
        missing_ids_a = _ids(
            self.side_a_missing_observation_ids,
            "side_a_missing_observation_ids",
        )
        missing_ids_b = _ids(
            self.side_b_missing_observation_ids,
            "side_b_missing_observation_ids",
        )
        not_applicable_ids_a = _ids(
            self.side_a_not_applicable_observation_ids,
            "side_a_not_applicable_observation_ids",
        )
        not_applicable_ids_b = _ids(
            self.side_b_not_applicable_observation_ids,
            "side_b_not_applicable_observation_ids",
        )
        if len(ids_a) != self.side_a_observed_count or len(ids_b) != self.side_b_observed_count:
            raise DomainValidationError("contribution observed counts disagree with lineage")
        if (
            len(missing_ids_a) != self.side_a_missing_count
            or len(missing_ids_b) != self.side_b_missing_count
            or len(not_applicable_ids_a) != self.side_a_not_applicable_count
            or len(not_applicable_ids_b) != self.side_b_not_applicable_count
            or len(eligible_ids_a) != self.side_a_eligible_count
            or len(eligible_ids_b) != self.side_b_eligible_count
        ):
            raise DomainValidationError("contribution status counts disagree with exact lineage")
        for side, eligible_ids, observed_ids, missing_ids, not_applicable_ids in (
            (
                "side_a",
                eligible_ids_a,
                ids_a,
                missing_ids_a,
                not_applicable_ids_a,
            ),
            (
                "side_b",
                eligible_ids_b,
                ids_b,
                missing_ids_b,
                not_applicable_ids_b,
            ),
        ):
            status_ids = set(observed_ids) | set(missing_ids) | set(not_applicable_ids)
            if (
                len(status_ids)
                != len(observed_ids) + len(missing_ids) + len(not_applicable_ids)
                or status_ids != set(eligible_ids)
            ):
                raise DomainValidationError(
                    f"{side} contribution status lineages must exactly partition eligibility"
                )
        if not math.isclose(
            self.paired_evidence_weight,
            min(self.side_a_shrinkage_weight, self.side_b_shrinkage_weight),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise DomainValidationError("paired_evidence_weight disagrees with side weights")
        expected_difference = self.side_a_normalized_quality - self.side_b_normalized_quality
        if not math.isclose(self.quality_difference, expected_difference, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("quality_difference disagrees with normalized qualities")
        expected_contribution = (
            self.calibrated_logit_scale
            * self.opening_compatibility_weight
            * self.paired_evidence_weight
            * self.quality_difference
        )
        if not math.isclose(self.logit_contribution, expected_contribution, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("logit_contribution disagrees with exact formula")
        object.__setattr__(self, "side_a_observation_ids", ids_a)
        object.__setattr__(self, "side_b_observation_ids", ids_b)
        object.__setattr__(self, "side_a_eligible_observation_ids", eligible_ids_a)
        object.__setattr__(self, "side_b_eligible_observation_ids", eligible_ids_b)
        object.__setattr__(self, "side_a_missing_observation_ids", missing_ids_a)
        object.__setattr__(self, "side_b_missing_observation_ids", missing_ids_b)
        object.__setattr__(
            self,
            "side_a_not_applicable_observation_ids",
            not_applicable_ids_a,
        )
        object.__setattr__(
            self,
            "side_b_not_applicable_observation_ids",
            not_applicable_ids_b,
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "calibrated_logit_scale": self.calibrated_logit_scale,
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "event_id": self.event_id,
            "logit_contribution": self.logit_contribution,
            "metric_definition_id": self.metric_definition_id,
            "metric_name": self.metric_name,
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "opening_audit_id": self.opening_audit_id,
            "opening_compatibility_weight": self.opening_compatibility_weight,
            "opening_path": list(self.opening_path),
            "paired_evidence_weight": self.paired_evidence_weight,
            "phase": self.phase,
            "profile_config_id": self.profile_config_id,
            "quality_difference": self.quality_difference,
            "rated": self.rated,
            "scoring_config_id": self.scoring_config_id,
            "side_a_color": self.side_a_color.value,
            "side_a_eligible_count": self.side_a_eligible_count,
            "side_a_eligible_observation_ids": list(
                self.side_a_eligible_observation_ids
            ),
            "side_a_missing_count": self.side_a_missing_count,
            "side_a_missing_observation_ids": list(
                self.side_a_missing_observation_ids
            ),
            "side_a_not_applicable_count": self.side_a_not_applicable_count,
            "side_a_not_applicable_observation_ids": list(
                self.side_a_not_applicable_observation_ids
            ),
            "side_a_normalized_quality": self.side_a_normalized_quality,
            "side_a_observation_ids": list(self.side_a_observation_ids),
            "side_a_observed_count": self.side_a_observed_count,
            "side_a_player_id": self.side_a_player_id,
            "side_a_posterior_mean": self.side_a_posterior_mean,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_a_shrinkage_weight": self.side_a_shrinkage_weight,
            "side_b_color": self.side_b_color.value,
            "side_b_eligible_count": self.side_b_eligible_count,
            "side_b_eligible_observation_ids": list(
                self.side_b_eligible_observation_ids
            ),
            "side_b_missing_count": self.side_b_missing_count,
            "side_b_missing_observation_ids": list(
                self.side_b_missing_observation_ids
            ),
            "side_b_not_applicable_count": self.side_b_not_applicable_count,
            "side_b_not_applicable_observation_ids": list(
                self.side_b_not_applicable_observation_ids
            ),
            "side_b_normalized_quality": self.side_b_normalized_quality,
            "side_b_observation_ids": list(self.side_b_observation_ids),
            "side_b_observed_count": self.side_b_observed_count,
            "side_b_player_id": self.side_b_player_id,
            "side_b_posterior_mean": self.side_b_posterior_mean,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "side_b_shrinkage_weight": self.side_b_shrinkage_weight,
            "source_authority_id": self.source_authority_id,
        }


@dataclass(frozen=True, slots=True)
class MatchupAudit:
    side_a_profile_snapshot_id: str
    side_b_profile_snapshot_id: str
    side_a_eligible_observation_ids: tuple[str, ...]
    side_b_eligible_observation_ids: tuple[str, ...]
    used_observation_ids: tuple[str, ...]
    baseline_rating_evidence_ids: tuple[str, str]
    baseline_rating_values: tuple[float, float]
    shared_ancestor_paths: tuple[tuple[str, ...], ...]
    scoring_work: int
    scoring_work_cap: int
    fallback_reasons: tuple[str, ...]
    event_id: str
    event_start_utc_text: str
    side_a_player_id: str
    side_b_player_id: str
    side_a_color: ProfileColor
    side_b_color: ProfileColor
    source_authority_id: str
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
    normalized_control_id: str
    profile_config_id: str
    scoring_config_id: str
    baseline_rating_evidence: tuple[RatingEvidence, RatingEvidence]
    lineage_work: int
    lineage_work_cap: int
    formula_id: str = MATCHUP_ADJUSTMENT_FORMULA_ID
    formula: str = MATCHUP_ADJUSTMENT_FORMULA
    fallback_policy_id: str = MATCHUP_FALLBACK_POLICY_ID
    opening_match_policy: str = EXACT_TERMINAL_POLICY

    def __post_init__(self) -> None:
        for field_name in (
            "side_a_profile_snapshot_id",
            "side_b_profile_snapshot_id",
            "event_id",
            "side_a_player_id",
            "side_b_player_id",
            "source_authority_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
            "profile_config_id",
            "scoring_config_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.side_a_profile_snapshot_id == self.side_b_profile_snapshot_id:
            raise DomainValidationError("audit profile snapshot identities must differ")
        if self.side_a_player_id == self.side_b_player_id:
            raise DomainValidationError("audit player identities must differ")
        event_text = _text(self.event_start_utc_text, "event_start_utc_text")
        event_start = parse_utc_text(event_text, "event_start_utc_text")
        if utc_text(event_start) != event_text:
            raise DomainValidationError("event_start_utc_text must be canonical UTC text")
        if not isinstance(self.side_a_color, ProfileColor) or not isinstance(
            self.side_b_color,
            ProfileColor,
        ):
            raise DomainValidationError("audit colors must be ProfileColor")
        if self.side_a_color.opposite is not self.side_b_color:
            raise DomainValidationError("audit colors must be reciprocal")
        if not isinstance(self.environment, PlayEnvironment):
            raise DomainValidationError("environment must be PlayEnvironment")
        if not isinstance(self.rated, bool):
            raise DomainValidationError("rated must be bool")
        if self.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY:
            raise DomainValidationError(
                f"normalized_control_policy_id must be {NORMALIZED_CONTROL_POLICY}"
            )
        for field_name in (
            "side_a_eligible_observation_ids",
            "side_b_eligible_observation_ids",
            "used_observation_ids",
        ):
            object.__setattr__(self, field_name, _ids(getattr(self, field_name), field_name))
        if not set(self.used_observation_ids) <= (
            set(self.side_a_eligible_observation_ids) | set(self.side_b_eligible_observation_ids)
        ):
            raise DomainValidationError("used observation lineage must be eligible")
        evidence_ids = _identifier_pair(
            self.baseline_rating_evidence_ids,
            "baseline_rating_evidence_ids",
        )
        rating_values = _rating_pair(self.baseline_rating_values, "baseline_rating_values")
        rating_evidence = _rating_evidence_pair(
            self.baseline_rating_evidence,
            "baseline_rating_evidence",
        )
        if (
            tuple(item.evidence_id for item in rating_evidence) != evidence_ids
            or tuple(item.value for item in rating_evidence) != rating_values
        ):
            raise DomainValidationError(
                "baseline rating IDs and values disagree with typed evidence"
            )
        if (
            rating_evidence[0].subject_player_id != self.side_a_player_id
            or rating_evidence[1].subject_player_id != self.side_b_player_id
        ):
            raise DomainValidationError("baseline rating evidence has the wrong player subjects")
        if any(item.as_of_utc > event_start for item in rating_evidence):
            raise DomainValidationError("baseline rating evidence must be pregame")
        if (
            rating_evidence[0].source_authority_id
            != rating_evidence[1].source_authority_id
            or rating_evidence[0].rating_pool_id != rating_evidence[1].rating_pool_id
            or rating_evidence[0].competition_context_id
            != rating_evidence[1].competition_context_id
        ):
            raise DomainValidationError("baseline rating evidence has incompatible provenance")
        ancestors: list[tuple[str, ...]] = []
        try:
            iterator = iter(self.shared_ancestor_paths)
        except TypeError as exc:
            raise DomainValidationError("shared_ancestor_paths must be iterable") from exc
        for raw_path in iterator:
            if len(ancestors) >= MAX_MATCHUP_SCORING_WORK:
                raise DomainValidationError("shared_ancestor_paths exceeds its bound")
            path = _path(raw_path, "shared ancestor path", allow_empty=False)
            ancestors.append(path)
        frozen_ancestors = tuple(ancestors)
        if tuple(sorted(set(frozen_ancestors))) != frozen_ancestors:
            raise DomainValidationError("shared_ancestor_paths must be sorted and unique")
        work = _integer(self.scoring_work, "scoring_work")
        cap = _integer(self.scoring_work_cap, "scoring_work_cap")
        if cap == 0 or work > cap:
            raise DomainValidationError("scoring work must be within its positive cap")
        lineage_work = _integer(self.lineage_work, "lineage_work")
        lineage_cap = _integer(self.lineage_work_cap, "lineage_work_cap")
        if lineage_cap == 0 or lineage_work > lineage_cap:
            raise DomainValidationError("aggregate lineage work must be within its positive cap")
        reasons = _ids(self.fallback_reasons, "fallback_reasons", maximum=128)
        formula_id = _identifier(self.formula_id, "formula_id")
        if formula_id != MATCHUP_ADJUSTMENT_FORMULA_ID:
            raise DomainValidationError(
                f"formula_id must be {MATCHUP_ADJUSTMENT_FORMULA_ID}"
            )
        formula = _text(self.formula, "formula", maximum=512)
        if formula != MATCHUP_ADJUSTMENT_FORMULA:
            raise DomainValidationError("audit formula must be the exact v1 adjustment formula")
        fallback_policy = _identifier(self.fallback_policy_id, "fallback_policy_id")
        if fallback_policy != MATCHUP_FALLBACK_POLICY_ID:
            raise DomainValidationError(
                f"fallback_policy_id must be {MATCHUP_FALLBACK_POLICY_ID}"
            )
        policy = _identifier(self.opening_match_policy, "opening_match_policy")
        if policy != EXACT_TERMINAL_POLICY:
            raise DomainValidationError("opening_match_policy must be exact-terminal-v1")
        object.__setattr__(self, "baseline_rating_evidence_ids", evidence_ids)
        object.__setattr__(self, "baseline_rating_values", rating_values)
        object.__setattr__(self, "baseline_rating_evidence", rating_evidence)
        object.__setattr__(self, "shared_ancestor_paths", frozen_ancestors)
        object.__setattr__(self, "scoring_work", work)
        object.__setattr__(self, "scoring_work_cap", cap)
        object.__setattr__(self, "lineage_work", lineage_work)
        object.__setattr__(self, "lineage_work_cap", lineage_cap)
        object.__setattr__(self, "fallback_reasons", reasons)
        object.__setattr__(self, "event_start_utc_text", event_text)
        object.__setattr__(self, "formula_id", formula_id)
        object.__setattr__(self, "formula", formula)
        object.__setattr__(self, "fallback_policy_id", fallback_policy)
        object.__setattr__(self, "opening_match_policy", policy)

    def to_mapping(self) -> dict[str, object]:
        return {
            "baseline_rating_evidence": [
                item.to_mapping() for item in self.baseline_rating_evidence
            ],
            "baseline_rating_evidence_ids": list(self.baseline_rating_evidence_ids),
            "baseline_rating_values": list(self.baseline_rating_values),
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "event_id": self.event_id,
            "event_start_utc": self.event_start_utc_text,
            "fallback_reasons": list(self.fallback_reasons),
            "fallback_policy_id": self.fallback_policy_id,
            "formula": self.formula,
            "formula_id": self.formula_id,
            "lineage_work": self.lineage_work,
            "lineage_work_cap": self.lineage_work_cap,
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "opening_match_policy": self.opening_match_policy,
            "profile_config_id": self.profile_config_id,
            "rated": self.rated,
            "scoring_config_id": self.scoring_config_id,
            "scoring_work": self.scoring_work,
            "scoring_work_cap": self.scoring_work_cap,
            "shared_ancestor_paths": [list(item) for item in self.shared_ancestor_paths],
            "side_a_color": self.side_a_color.value,
            "side_a_eligible_observation_ids": list(self.side_a_eligible_observation_ids),
            "side_a_player_id": self.side_a_player_id,
            "side_a_profile_snapshot_id": self.side_a_profile_snapshot_id,
            "side_b_color": self.side_b_color.value,
            "side_b_eligible_observation_ids": list(self.side_b_eligible_observation_ids),
            "side_b_player_id": self.side_b_player_id,
            "side_b_profile_snapshot_id": self.side_b_profile_snapshot_id,
            "source_authority_id": self.source_authority_id,
            "used_observation_ids": list(self.used_observation_ids),
        }


@dataclass(frozen=True, slots=True)
class MatchupScore:
    event_id: str
    side_a_player_id: str
    side_b_player_id: str
    event_start_utc_text: str
    normalized_control_id: str
    baseline_probabilities: WdlProbabilities
    adjusted_probabilities: WdlProbabilities
    opening_paths: tuple[OpeningPathAudit, ...]
    contributions: tuple[MatchupContribution, ...]
    raw_logit_adjustment: float
    applied_logit_adjustment: float
    side_a_profile: PlayerProfileSnapshot
    side_b_profile: PlayerProfileSnapshot
    config: MatchupScoringConfig
    audit: MatchupAudit

    def __post_init__(self) -> None:
        for field_name in ("event_id", "side_a_player_id", "side_b_player_id", "normalized_control_id"):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.side_a_player_id == self.side_b_player_id:
            raise DomainValidationError("matchup players must differ")
        event_text = _text(self.event_start_utc_text, "event_start_utc_text")
        parsed_event = parse_utc_text(event_text, "event_start_utc_text")
        if utc_text(parsed_event) != event_text:
            raise DomainValidationError("event_start_utc_text must be canonical UTC text")
        object.__setattr__(self, "event_start_utc_text", event_text)
        if not isinstance(self.baseline_probabilities, WdlProbabilities) or not isinstance(
            self.adjusted_probabilities, WdlProbabilities
        ):
            raise DomainValidationError("baseline and adjusted values must be WdlProbabilities")
        if self.baseline_probabilities is self.adjusted_probabilities:
            raise DomainValidationError("baseline and adjusted probabilities must remain separate")
        if not isinstance(self.config, MatchupScoringConfig):
            raise DomainValidationError("config must be MatchupScoringConfig")
        if not isinstance(self.audit, MatchupAudit):
            raise DomainValidationError("audit must be MatchupAudit")
        if not isinstance(self.side_a_profile, PlayerProfileSnapshot) or not isinstance(
            self.side_b_profile,
            PlayerProfileSnapshot,
        ):
            raise DomainValidationError("score profiles must be PlayerProfileSnapshot values")
        rating_a, rating_b = _validate_profile_pair(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
        )
        _validate_declared_metrics(self.side_a_profile, self.config)
        _validate_matchup_rating_evidence_collisions(
            self.side_a_profile,
            self.side_b_profile,
        )
        target_a = self.side_a_profile.target
        target_b = self.side_b_profile.target
        if (
            self.event_id != target_a.event_id
            or self.side_a_player_id != target_a.player_id
            or self.side_b_player_id != target_b.player_id
            or event_text != utc_text(target_a.event_start_utc)
            or self.normalized_control_id != target_a.normalized_control_id
        ):
            raise DomainValidationError(
                "score event, player, or normalized-control binding disagrees with exact profiles"
            )
        preflight_lineage_work = _preflight_matchup_lineage_work(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
        )
        if preflight_lineage_work > self.config.max_scoring_work:
            raise DomainValidationError(
                f"matchup preflight aggregate lineage work {preflight_lineage_work} "
                f"exceeds configured cap {self.config.max_scoring_work}"
            )
        audit_rating_a, audit_rating_b = self.audit.baseline_rating_evidence
        expected_baseline = rating_only_probabilities(
            audit_rating_a.value,
            audit_rating_b.value,
            self.config,
        )
        if self.baseline_probabilities != expected_baseline:
            raise DomainValidationError(
                "baseline probabilities disagree with typed rating evidence"
            )
        paths = _typed_tuple(
            self.opening_paths,
            "opening_paths",
            OpeningPathAudit,
            maximum=self.config.max_scoring_work,
        )
        contributions = _typed_tuple(
            self.contributions,
            "contributions",
            MatchupContribution,
            maximum=self.config.max_scoring_work,
        )
        lineage_work = _matchup_lineage_work(
            self.side_a_profile,
            self.side_b_profile,
            paths,
            contributions,
        )
        if lineage_work > self.config.max_scoring_work:
            raise DomainValidationError(
                f"matchup aggregate lineage work {lineage_work} exceeds configured cap "
                f"{self.config.max_scoring_work}"
            )
        if lineage_work != preflight_lineage_work:
            raise DomainValidationError(
                "matchup lineage work disagrees with its preflight cardinality graph"
            )
        path_keys = tuple((item.status, item.opening_path) for item in paths)
        contribution_keys = tuple((item.opening_path, item.metric_name, item.phase) for item in contributions)
        if len(set(path_keys)) != len(path_keys) or len(set(contribution_keys)) != len(contribution_keys):
            raise DomainValidationError("score contains duplicate audit or contribution identities")
        if tuple(sorted(paths, key=lambda item: (item.status.value, item.opening_path))) != paths:
            raise DomainValidationError("opening_paths must use canonical order")
        if tuple(
            sorted(
                contributions,
                key=lambda item: (item.opening_path, item.metric_name, item.phase or ""),
            )
        ) != contributions:
            raise DomainValidationError("contributions must use canonical order")
        scoring_work = _scoring_work(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
        )
        if scoring_work > self.config.max_scoring_work:
            raise DomainValidationError(
                f"matchup scoring work {scoring_work} exceeds configured cap "
                f"{self.config.max_scoring_work}"
            )
        expected_paths = _opening_path_audits(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
        )
        if paths != expected_paths:
            raise DomainValidationError(
                "opening audits disagree with exact profile frequencies or compatibility graph"
            )
        expected_contributions = _matchup_contributions(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
            expected_paths,
        )
        if contributions != expected_contributions:
            raise DomainValidationError(
                "contributions disagree with exact profile estimates, status lineage, or config"
            )
        raw = _finite(self.raw_logit_adjustment, "raw_logit_adjustment")
        applied = _finite(self.applied_logit_adjustment, "applied_logit_adjustment")
        expected_raw = math.fsum(item.logit_contribution for item in expected_contributions)
        expected_applied = max(
            -self.config.max_abs_logit_adjustment,
            min(self.config.max_abs_logit_adjustment, expected_raw),
        )
        if not math.isclose(applied, expected_applied, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("applied_logit_adjustment disagrees with configured cap")
        if not math.isclose(raw, expected_raw, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("raw_logit_adjustment disagrees with contributions")
        expected_adjusted = (
            WdlProbabilities(
                side_a_win=self.baseline_probabilities.side_a_win,
                draw=self.baseline_probabilities.draw,
                side_b_win=self.baseline_probabilities.side_b_win,
            )
            if applied == 0.0
            else _adjust_probabilities(
                self.baseline_probabilities,
                applied,
                self.config.minimum_probability,
            )
        )
        if self.adjusted_probabilities != expected_adjusted:
            raise DomainValidationError("adjusted probabilities disagree with scoring formula")
        shared_ancestors = _shared_ancestor_paths(
            self.side_a_profile,
            self.side_b_profile,
        )
        fallback_reasons = _fallback_reasons(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
            expected_paths,
            expected_contributions,
            expected_raw,
            shared_ancestors,
        )
        expected_audit = _make_matchup_audit(
            self.side_a_profile,
            self.side_b_profile,
            self.config,
            rating_a,
            rating_b,
            expected_contributions,
            shared_ancestors,
            scoring_work,
            lineage_work,
            fallback_reasons,
        )
        if self.audit != expected_audit:
            raise DomainValidationError(
                "score audit disagrees with exact profiles, ratings, lineage, or fallback graph"
            )
        object.__setattr__(self, "opening_paths", paths)
        object.__setattr__(self, "contributions", contributions)
        object.__setattr__(self, "raw_logit_adjustment", raw)
        object.__setattr__(self, "applied_logit_adjustment", applied)

    @property
    def used_profile_evidence(self) -> bool:
        return any(abs(item.logit_contribution) > 0.0 for item in self.contributions)

    @property
    def score_id(self) -> str:
        return semantic_id("player-matchup-score-v1", self.to_mapping(include_id=False))

    def to_mapping(self, *, include_id: bool = True) -> dict[str, object]:
        result: dict[str, object] = {
            "adjusted_probabilities": {
                "draw": self.adjusted_probabilities.draw,
                "side_a_win": self.adjusted_probabilities.side_a_win,
                "side_b_win": self.adjusted_probabilities.side_b_win,
            },
            "applied_logit_adjustment": self.applied_logit_adjustment,
            "audit": self.audit.to_mapping(),
            "baseline_probabilities": {
                "draw": self.baseline_probabilities.draw,
                "side_a_win": self.baseline_probabilities.side_a_win,
                "side_b_win": self.baseline_probabilities.side_b_win,
            },
            "config": self.config.to_mapping(),
            "config_id": self.config.config_id,
            "contributions": [item.to_mapping() for item in self.contributions],
            "event_start_utc": self.event_start_utc_text,
            "event_id": self.event_id,
            "opening_paths": [item.to_mapping() for item in self.opening_paths],
            "raw_logit_adjustment": self.raw_logit_adjustment,
            "side_a_player_id": self.side_a_player_id,
            "side_b_player_id": self.side_b_player_id,
            "normalized_control_id": self.normalized_control_id,
            "side_a_profile_snapshot_id": self.side_a_profile.snapshot_id,
            "side_b_profile_snapshot_id": self.side_b_profile.snapshot_id,
            "used_profile_evidence": self.used_profile_evidence,
        }
        if include_id:
            result["score_id"] = self.score_id
        return result


def rating_only_probabilities(
    side_a_rating: float,
    side_b_rating: float,
    config: MatchupScoringConfig,
) -> WdlProbabilities:
    """Return a three-way baseline whose expected score equals Elo expectation."""

    if not isinstance(config, MatchupScoringConfig):
        raise DomainValidationError("config must be MatchupScoringConfig")
    side_a = _finite(side_a_rating, "side_a_rating")
    side_b = _finite(side_b_rating, "side_b_rating")
    if not 0.0 < side_a <= 100_000.0 or not 0.0 < side_b <= 100_000.0:
        raise DomainValidationError("ratings must be positive and at most 100000")
    exponent = max(-50.0, min(50.0, (side_b - side_a) / config.rating_scale))
    expected = 1.0 / (1.0 + 10.0**exponent)
    raw_draw = config.base_draw_probability * math.exp(
        -abs(side_a - side_b) / config.draw_rating_decay
    )
    draw = min(raw_draw, 2.0 * expected, 2.0 * (1.0 - expected))
    side_a_win = expected - 0.5 * draw
    side_b_win = 1.0 - expected - 0.5 * draw
    return WdlProbabilities(side_a_win=side_a_win, draw=draw, side_b_win=side_b_win)


def _normalize_quality(estimate: SegmentMetricEstimate) -> float:
    normalized = (estimate.posterior_mean - estimate.lower_bound) / (
        estimate.upper_bound - estimate.lower_bound
    )
    normalized = max(0.0, min(1.0, normalized))
    return normalized if estimate.higher_is_better else 1.0 - normalized


def _adjust_probabilities(
    baseline: WdlProbabilities,
    adjustment: float,
    minimum: float,
) -> WdlProbabilities:
    logits = (
        math.log(max(minimum, baseline.side_a_win)) + adjustment,
        math.log(max(minimum, baseline.draw)),
        math.log(max(minimum, baseline.side_b_win)) - adjustment,
    )
    maximum = max(logits)
    weights = tuple(math.exp(item - maximum) for item in logits)
    denominator = math.fsum(weights)
    values = tuple(item / denominator for item in weights)
    return WdlProbabilities(side_a_win=values[0], draw=values[1], side_b_win=values[2])


def _validate_profile_pair(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
) -> tuple[RatingEvidence, RatingEvidence]:
    if not isinstance(side_a, PlayerProfileSnapshot) or not isinstance(side_b, PlayerProfileSnapshot):
        raise DomainValidationError("both inputs must be PlayerProfileSnapshot values")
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
    profile_config: PlayerProfileConfig = side_a.config
    expected_bindings = (
        (profile_config.config_id, config.expected_profile_config_id, "profile config"),
        (
            profile_config.metric_vocabulary_id,
            config.expected_metric_vocabulary_id,
            "metric vocabulary",
        ),
        (
            profile_config.source_authority_id,
            config.expected_source_authority_id,
            "source authority",
        ),
        (
            profile_config.competition_context_id,
            config.expected_competition_context_id,
            "competition context",
        ),
        (
            profile_config.normalized_control_policy_id,
            config.expected_normalized_control_policy_id,
            "normalized-control policy",
        ),
        (
            profile_config.rating_authority_id,
            config.expected_rating_authority_id,
            "rating authority",
        ),
        (profile_config.rating_pool_id, config.expected_rating_pool_id, "rating pool"),
        (
            profile_config.rating_context_id,
            config.expected_rating_context_id,
            "rating context",
        ),
        (
            profile_config.opening_vocabulary_id,
            config.expected_opening_vocabulary_id,
            "opening vocabulary",
        ),
        (
            profile_config.opening_corpus_id,
            config.expected_opening_corpus_id,
            "opening corpus",
        ),
        (
            profile_config.opening_classifier_id,
            config.expected_opening_classifier_id,
            "opening classifier",
        ),
    )
    for observed, expected, label in expected_bindings:
        if observed != expected:
            raise DomainValidationError(f"matchup config expected a different {label} identity")
    if profile_config.environment is not config.expected_environment:
        raise DomainValidationError("matchup config expected a different environment")
    if profile_config.rated is not config.expected_rated:
        raise DomainValidationError("matchup config expected a different rated context")
    if profile_config.rating_scale != config.rating_scale:
        raise DomainValidationError("rating scale disagrees between profile and scorer")
    if (
        a.player_rating_evidence is None
        or a.opponent_rating_evidence is None
        or b.player_rating_evidence is None
        or b.opponent_rating_evidence is None
    ):
        raise DomainValidationError("matchup scoring requires typed pregame rating evidence")
    if (
        a.player_rating_evidence != b.opponent_rating_evidence
        or b.player_rating_evidence != a.opponent_rating_evidence
    ):
        raise DomainValidationError("reciprocal rating evidence conflicts")
    for evidence in (a.player_rating_evidence, b.player_rating_evidence):
        if (
            evidence.rating_pool_id != config.expected_rating_pool_id
            or evidence.source_authority_id != config.expected_rating_authority_id
            or evidence.competition_context_id != config.expected_rating_context_id
            or evidence.as_of_utc > a.event_start_utc
        ):
            raise DomainValidationError("rating evidence has incompatible or post-event provenance")
    return a.player_rating_evidence, b.player_rating_evidence


def _validate_matchup_rating_evidence_collisions(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
) -> None:
    seen: dict[str, RatingEvidence] = {}
    for profile in (side_a, side_b):
        for record in (profile.target, *profile.eligible_observations):
            for evidence in (
                record.player_rating_evidence,
                record.opponent_rating_evidence,
            ):
                if evidence is None:
                    continue
                previous = seen.setdefault(evidence.evidence_id, evidence)
                if previous != evidence:
                    raise DomainValidationError(
                        "rating evidence ID collision has conflicting exact content across profiles"
                    )


def _validate_declared_metrics(
    profile: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
) -> None:
    declared_metrics = {
        item.name for item in profile.config.all_metric_specs if item.name != "score"
    }
    unknown = config.metric_logit_scales.keys() - declared_metrics
    if unknown:
        raise DomainValidationError(
            "matchup config references profile metrics not declared in the profile config: "
            + ", ".join(sorted(unknown))
        )


def _opening_path_audits(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
) -> tuple[OpeningPathAudit, ...]:
    by_key_a = {
        (item.status, item.terminal_path): (item.count, item.observation_ids)
        for item in side_a.opening_frequencies
    }
    by_key_b = {
        (item.status, item.terminal_path): (item.count, item.observation_ids)
        for item in side_b.opening_frequencies
    }
    keys = tuple(
        sorted(
            set(by_key_a) | set(by_key_b),
            key=lambda item: (item[0].value, item[1]),
        )
    )
    if not keys:
        return ()
    count_a = len(side_a.comparable_context_observation_ids)
    count_b = len(side_b.comparable_context_observation_ids)
    prior_per_key = config.opening_prior_strength / len(keys)
    raw: list[tuple[OpeningStatus, tuple[str, ...], float, float, float]] = []
    for status, path in keys:
        frequency_a = by_key_a.get((status, path))
        frequency_b = by_key_b.get((status, path))
        observed_a = 0 if frequency_a is None else frequency_a[0]
        observed_b = 0 if frequency_b is None else frequency_b[0]
        share_a = (observed_a + prior_per_key) / (count_a + config.opening_prior_strength)
        share_b = (observed_b + prior_per_key) / (count_b + config.opening_prior_strength)
        raw.append((status, path, share_a, share_b, math.sqrt(share_a * share_b)))
    denominator = math.fsum(item[4] for item in raw)
    reliability = min(
        count_a / (count_a + config.opening_prior_strength),
        count_b / (count_b + config.opening_prior_strength),
    )
    return tuple(
        OpeningPathAudit(
            status=status,
            opening_path=path,
            side_a_count=0 if by_key_a.get((status, path)) is None else by_key_a[(status, path)][0],
            side_a_eligible_count=count_a,
            side_a_smoothed_share=share_a,
            side_b_count=0 if by_key_b.get((status, path)) is None else by_key_b[(status, path)][0],
            side_b_eligible_count=count_b,
            side_b_smoothed_share=share_b,
            compatibility_weight=reliability * compatibility / denominator,
            exact_terminal_match=(
                status is OpeningStatus.CLASSIFIED
                and by_key_a.get((status, path)) is not None
                and by_key_b.get((status, path)) is not None
            ),
            side_a_observation_ids=()
            if by_key_a.get((status, path)) is None
            else by_key_a[(status, path)][1],
            side_b_observation_ids=()
            if by_key_b.get((status, path)) is None
            else by_key_b[(status, path)][1],
            side_a_eligible_observation_ids=side_a.comparable_context_observation_ids,
            side_b_eligible_observation_ids=side_b.comparable_context_observation_ids,
            side_a_profile_snapshot_id=side_a.snapshot_id,
            side_b_profile_snapshot_id=side_b.snapshot_id,
            profile_config_id=side_a.config.config_id,
            scoring_config_id=config.config_id,
            event_id=side_a.target.event_id,
            side_a_player_id=side_a.target.player_id,
            side_b_player_id=side_b.target.player_id,
            source_authority_id=side_a.target.source_authority_id,
            environment=side_a.target.environment,
            competition_context_id=side_a.target.competition_context_id,
            rated=side_a.target.rated,
            normalized_control_policy_id=side_a.target.normalized_control_policy_id,
            normalized_control_id=side_a.target.normalized_control_id,
            side_a_color=side_a.target.color,
            side_b_color=side_b.target.color,
            opening_vocabulary_id=side_a.config.opening_vocabulary_id,
            opening_corpus_id=side_a.config.opening_corpus_id,
            opening_classifier_id=side_a.config.opening_classifier_id,
            opening_prior_strength=config.opening_prior_strength,
            opening_key_count=len(keys),
            compatibility_normalizer=denominator,
            reliability_weight=reliability,
        )
        for status, path, share_a, share_b, compatibility in raw
    )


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


def _scoring_work(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
) -> int:
    paths_a = _classified_paths(side_a)
    paths_b = _classified_paths(side_b)
    path_keys: set[tuple[OpeningStatus, tuple[str, ...]]] = set()
    for profile in (side_a, side_b):
        for item in profile.opening_frequencies:
            path_keys.add((item.status, item.terminal_path))
    specs = {item.name: item for item in side_a.config.all_metric_specs}
    metric_phase_cells = 0
    for metric_name in config.metric_logit_scales:
        spec = specs.get(metric_name)
        if spec is not None:
            metric_phase_cells += max(1, len(spec.phases))
    return (
        len(paths_a) * len(paths_b) * 64
        + len(path_keys)
        + len(set(paths_a) & set(paths_b)) * metric_phase_cells
    )


def _preflight_matchup_lineage_work(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
) -> int:
    """Compute lineage allocation work without constructing audit records."""

    eligible_a = len(side_a.eligible_observation_ids)
    eligible_b = len(side_b.eligible_observation_ids)
    comparable_a = len(side_a.comparable_context_observation_ids)
    comparable_b = len(side_b.comparable_context_observation_ids)
    frequency_keys: set[tuple[OpeningStatus, tuple[str, ...]]] = set()
    for profile in (side_a, side_b):
        for item in profile.opening_frequencies:
            frequency_keys.add((item.status, item.terminal_path))
    work = eligible_a + eligible_b
    work += len(frequency_keys) * (comparable_a + comparable_b)
    # Across all keys, per-path observation counts exactly partition each side.
    work += comparable_a + comparable_b
    if work > config.max_scoring_work:
        return work

    common_paths = set(_classified_paths(side_a)) & set(_classified_paths(side_b))
    specs = {item.name: item for item in side_a.config.all_metric_specs}
    for opening_path in sorted(common_paths):
        for metric_name in config.metric_logit_scales:
            spec = specs[metric_name]
            phases: tuple[str | None, ...] = spec.phases if spec.phases else (None,)
            for phase in phases:
                estimate_a = side_a.estimate(
                    ProfileSegmentKey(
                        normalized_control_id=side_a.target.normalized_control_id,
                        color=side_a.target.color,
                        opening_path=opening_path,
                        phase=phase,
                    ),
                    metric_name,
                )
                estimate_b = side_b.estimate(
                    ProfileSegmentKey(
                        normalized_control_id=side_b.target.normalized_control_id,
                        color=side_b.target.color,
                        opening_path=opening_path,
                        phase=phase,
                    ),
                    metric_name,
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
                if work > config.max_scoring_work:
                    return work
    return work


def _matchup_contributions(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
    opening_paths: tuple[OpeningPathAudit, ...],
) -> tuple[MatchupContribution, ...]:
    contributions: list[MatchupContribution] = []
    specs = {item.name: item for item in side_a.config.all_metric_specs}
    for opening in opening_paths:
        if not opening.exact_terminal_match:
            continue
        for metric_name, scale in config.metric_logit_scales.items():
            spec = specs[metric_name]
            phases: tuple[str | None, ...] = spec.phases if spec.phases else (None,)
            for phase in phases:
                segment_a = ProfileSegmentKey(
                    normalized_control_id=side_a.target.normalized_control_id,
                    color=side_a.target.color,
                    opening_path=opening.opening_path,
                    phase=phase,
                )
                segment_b = ProfileSegmentKey(
                    normalized_control_id=side_b.target.normalized_control_id,
                    color=side_b.target.color,
                    opening_path=opening.opening_path,
                    phase=phase,
                )
                estimate_a = side_a.estimate(segment_a, metric_name)
                estimate_b = side_b.estimate(segment_b, metric_name)
                if estimate_a is None or estimate_b is None:
                    continue
                if estimate_a.observed_count == 0 or estimate_b.observed_count == 0:
                    continue
                quality_a = _normalize_quality(estimate_a)
                quality_b = _normalize_quality(estimate_b)
                difference = quality_a - quality_b
                paired_weight = min(
                    estimate_a.shrinkage_weight,
                    estimate_b.shrinkage_weight,
                )
                contribution = (
                    scale
                    * opening.compatibility_weight
                    * paired_weight
                    * difference
                )
                contributions.append(
                    MatchupContribution(
                        opening_path=opening.opening_path,
                        phase=phase,
                        metric_name=metric_name,
                        metric_definition_id=spec.definition_id,
                        side_a_posterior_mean=estimate_a.posterior_mean,
                        side_b_posterior_mean=estimate_b.posterior_mean,
                        side_a_normalized_quality=quality_a,
                        side_b_normalized_quality=quality_b,
                        quality_difference=difference,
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
                        calibrated_logit_scale=scale,
                        logit_contribution=contribution,
                        side_a_observation_ids=estimate_a.observation_ids,
                        side_b_observation_ids=estimate_b.observation_ids,
                        side_a_eligible_count=estimate_a.eligible_count,
                        side_b_eligible_count=estimate_b.eligible_count,
                        side_a_eligible_observation_ids=estimate_a.eligible_observation_ids,
                        side_b_eligible_observation_ids=estimate_b.eligible_observation_ids,
                        side_a_missing_observation_ids=estimate_a.missing_observation_ids,
                        side_b_missing_observation_ids=estimate_b.missing_observation_ids,
                        side_a_not_applicable_observation_ids=(
                            estimate_a.not_applicable_observation_ids
                        ),
                        side_b_not_applicable_observation_ids=(
                            estimate_b.not_applicable_observation_ids
                        ),
                        side_a_profile_snapshot_id=side_a.snapshot_id,
                        side_b_profile_snapshot_id=side_b.snapshot_id,
                        profile_config_id=side_a.config.config_id,
                        scoring_config_id=config.config_id,
                        opening_audit_id=opening.audit_id,
                        event_id=side_a.target.event_id,
                        side_a_player_id=side_a.target.player_id,
                        side_b_player_id=side_b.target.player_id,
                        source_authority_id=side_a.target.source_authority_id,
                        environment=side_a.target.environment,
                        competition_context_id=side_a.target.competition_context_id,
                        rated=side_a.target.rated,
                        normalized_control_policy_id=(
                            side_a.target.normalized_control_policy_id
                        ),
                        normalized_control_id=side_a.target.normalized_control_id,
                        side_a_color=side_a.target.color,
                        side_b_color=side_b.target.color,
                    )
                )
    return tuple(
        sorted(
            contributions,
            key=lambda item: (item.opening_path, item.metric_name, item.phase or ""),
        )
    )


def _fallback_reasons(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
    opening_paths: tuple[OpeningPathAudit, ...],
    contributions: tuple[MatchupContribution, ...],
    raw_adjustment: float,
    shared_ancestors: tuple[tuple[str, ...], ...],
) -> tuple[str, ...]:
    reasons: list[str] = []
    if not side_a.comparable_context_observation_ids:
        reasons.append("side_a_unseen_normalized_control_color")
    if not side_b.comparable_context_observation_ids:
        reasons.append("side_b_unseen_normalized_control_color")
    if not opening_paths:
        reasons.append("no_comparable_opening_paths")
    elif not any(item.status is OpeningStatus.CLASSIFIED for item in opening_paths):
        reasons.append("no_classified_opening_paths")
    elif not any(item.exact_terminal_match for item in opening_paths):
        reasons.append("no_exact_terminal_opening_overlap")
    if shared_ancestors:
        reasons.append("shared_opening_ancestors_audit_only")
    if not contributions:
        reasons.append("no_paired_metric_evidence")
    elif raw_adjustment == 0.0:
        reasons.append("paired_evidence_net_zero")
    if config.max_abs_logit_adjustment == 0.0:
        reasons.append("adjustment_disabled_by_cap")
    return tuple(sorted(set(reasons)))


def _matchup_lineage_work(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    opening_paths: tuple[OpeningPathAudit, ...],
    contributions: tuple[MatchupContribution, ...],
) -> int:
    """Count aggregate lineage visits before any cross-record flattening."""

    work = len(side_a.eligible_observation_ids) + len(side_b.eligible_observation_ids)
    for item in opening_paths:
        work += (
            item.side_a_eligible_count
            + item.side_b_eligible_count
            + item.side_a_count
            + item.side_b_count
        )
    for item in contributions:
        # Each side's eligible tuple plus its three exact status partitions.
        work += 2 * (item.side_a_eligible_count + item.side_b_eligible_count)
        # Upper-bound the visits needed to construct the deduplicated used lineage.
        work += item.side_a_observed_count + item.side_b_observed_count
    return work


def _used_observation_ids(
    contributions: tuple[MatchupContribution, ...],
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                evidence_id
                for item in contributions
                for evidence_id in (
                    *item.side_a_observation_ids,
                    *item.side_b_observation_ids,
                )
            }
        )
    )


def _make_matchup_audit(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
    rating_a: RatingEvidence,
    rating_b: RatingEvidence,
    contributions: tuple[MatchupContribution, ...],
    shared_ancestors: tuple[tuple[str, ...], ...],
    scoring_work: int,
    lineage_work: int,
    fallback_reasons: tuple[str, ...],
) -> MatchupAudit:
    return MatchupAudit(
        side_a_profile_snapshot_id=side_a.snapshot_id,
        side_b_profile_snapshot_id=side_b.snapshot_id,
        side_a_eligible_observation_ids=side_a.eligible_observation_ids,
        side_b_eligible_observation_ids=side_b.eligible_observation_ids,
        used_observation_ids=_used_observation_ids(contributions),
        baseline_rating_evidence_ids=(rating_a.evidence_id, rating_b.evidence_id),
        baseline_rating_values=(rating_a.value, rating_b.value),
        shared_ancestor_paths=shared_ancestors,
        scoring_work=scoring_work,
        scoring_work_cap=config.max_scoring_work,
        fallback_reasons=fallback_reasons,
        event_id=side_a.target.event_id,
        event_start_utc_text=utc_text(side_a.target.event_start_utc),
        side_a_player_id=side_a.target.player_id,
        side_b_player_id=side_b.target.player_id,
        side_a_color=side_a.target.color,
        side_b_color=side_b.target.color,
        source_authority_id=side_a.target.source_authority_id,
        environment=side_a.target.environment,
        competition_context_id=side_a.target.competition_context_id,
        rated=side_a.target.rated,
        normalized_control_policy_id=side_a.target.normalized_control_policy_id,
        normalized_control_id=side_a.target.normalized_control_id,
        profile_config_id=side_a.config.config_id,
        scoring_config_id=config.config_id,
        baseline_rating_evidence=(rating_a, rating_b),
        lineage_work=lineage_work,
        lineage_work_cap=config.max_scoring_work,
    )


def score_player_matchup(
    side_a: PlayerProfileSnapshot,
    side_b: PlayerProfileSnapshot,
    config: MatchupScoringConfig,
) -> MatchupScore:
    """Apply bounded exact-terminal associations to a separate rating baseline."""

    if not isinstance(config, MatchupScoringConfig):
        raise DomainValidationError("config must be MatchupScoringConfig")
    rating_a, rating_b = _validate_profile_pair(side_a, side_b, config)
    _validate_matchup_rating_evidence_collisions(side_a, side_b)
    _validate_declared_metrics(side_a, config)
    scoring_work = _scoring_work(side_a, side_b, config)
    if scoring_work > config.max_scoring_work:
        raise DomainValidationError(
            f"matchup scoring work {scoring_work} exceeds configured cap {config.max_scoring_work}"
        )
    lineage_work = _preflight_matchup_lineage_work(side_a, side_b, config)
    if lineage_work > config.max_scoring_work:
        raise DomainValidationError(
            f"matchup preflight aggregate lineage work {lineage_work} exceeds configured cap "
            f"{config.max_scoring_work}"
        )
    baseline = rating_only_probabilities(rating_a.value, rating_b.value, config)
    opening_paths = _opening_path_audits(side_a, side_b, config)
    shared_ancestors = _shared_ancestor_paths(side_a, side_b)
    contributions = _matchup_contributions(side_a, side_b, config, opening_paths)
    constructed_lineage_work = _matchup_lineage_work(
        side_a,
        side_b,
        opening_paths,
        contributions,
    )
    if constructed_lineage_work != lineage_work:
        raise DomainValidationError(
            "matchup lineage work disagrees with its preflight cardinality graph"
        )
    raw_adjustment = math.fsum(item.logit_contribution for item in contributions)
    applied_adjustment = max(
        -config.max_abs_logit_adjustment,
        min(config.max_abs_logit_adjustment, raw_adjustment),
    )
    adjusted = (
        WdlProbabilities(
            side_a_win=baseline.side_a_win,
            draw=baseline.draw,
            side_b_win=baseline.side_b_win,
        )
        if applied_adjustment == 0.0
        else _adjust_probabilities(baseline, applied_adjustment, config.minimum_probability)
    )
    fallback_reasons = _fallback_reasons(
        side_a,
        side_b,
        config,
        opening_paths,
        contributions,
        raw_adjustment,
        shared_ancestors,
    )
    audit = _make_matchup_audit(
        side_a,
        side_b,
        config,
        rating_a,
        rating_b,
        contributions,
        shared_ancestors,
        scoring_work,
        lineage_work,
        fallback_reasons,
    )
    return MatchupScore(
        event_id=side_a.target.event_id,
        side_a_player_id=side_a.target.player_id,
        side_b_player_id=side_b.target.player_id,
        event_start_utc_text=utc_text(side_a.target.event_start_utc),
        normalized_control_id=side_a.target.normalized_control_id,
        baseline_probabilities=baseline,
        adjusted_probabilities=adjusted,
        opening_paths=opening_paths,
        contributions=contributions,
        raw_logit_adjustment=raw_adjustment,
        applied_logit_adjustment=applied_adjustment,
        side_a_profile=side_a,
        side_b_profile=side_b,
        config=config,
        audit=audit,
    )


__all__ = [
    "EXACT_TERMINAL_POLICY",
    "MAX_MATCHUP_SCORING_WORK",
    "MATCHUP_SCORER_VERSION",
    "MatchupAudit",
    "MatchupContribution",
    "MatchupScore",
    "MatchupScoringConfig",
    "OpeningPathAudit",
    "rating_only_probabilities",
    "score_player_matchup",
]
