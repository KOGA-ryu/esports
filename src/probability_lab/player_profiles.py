"""Strict, chronological player-profile evidence for matchup research.

This module owns the typed boundary between resolved game evidence and a
pregame profile.  Inputs are immutable, provenance-carrying records; profile
compilation is bounded and excludes every observation that was not available
strictly before the target event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import math
import re
from types import MappingProxyType
from typing import Iterable, Mapping

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_nonempty, require_utc, utc_text


PROFILE_COMPILER_VERSION = "player-profile-v2"
ARITHMETIC_MEAN_AGGREGATION = "arithmetic-mean-v1"
NORMALIZED_CONTROL_POLICY = "exact-normalized-control-v1"
MAX_PROFILE_OBSERVATIONS = 100_000
MAX_PROFILE_WORK = 2_000_000
MAX_WALK_FORWARD_OBSERVATIONS = 250
MAX_OBSERVATION_MEASUREMENTS = 1_024
MEASUREMENT_FORMULA_ID = "numerator-over-denominator-v1"
MEASUREMENT_FORMULA = "numerator / denominator"
RATING_EXPECTATION_FORMULA_ID = "elo-expected-score-v1"
SCORE_FORMULA_ID = "resolved-result-score-v1"
SCORE_FORMULA = "win=1;draw=0.5;loss=0"
RATING_RESIDUAL_FORMULA_ID = "rating-residual-elo-v1"
RATING_RESIDUAL_FORMULA = "result_score-elo_expected_score"

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_METRIC_IDENTIFIER = re.compile(r"[a-z][a-z0-9_.-]{0,95}")


def _text(value: object, field_name: str, *, maximum: int = 512) -> str:
    if not isinstance(value, str):
        raise DomainValidationError(f"{field_name} must be a string")
    clean = require_nonempty(value, field_name)
    if len(clean) > maximum:
        raise DomainValidationError(f"{field_name} exceeds {maximum} characters")
    return clean


def _identifier(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if _IDENTIFIER.fullmatch(clean) is None:
        raise DomainValidationError(f"{field_name} must be an identifier")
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


def _count(value: object, field_name: str, *, maximum: int = MAX_PROFILE_WORK) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise DomainValidationError(f"{field_name} must be an integer from zero to {maximum}")
    return value


def _enum(value: object, expected: type[Enum], field_name: str) -> Enum:
    if not isinstance(value, expected):
        raise DomainValidationError(f"{field_name} must be a {expected.__name__}")
    return value


def _bounded_tuple(value: object, field_name: str, expected: type, *, maximum: int) -> tuple:
    if isinstance(value, (str, bytes, bytearray)):
        raise DomainValidationError(f"{field_name} must be an iterable of {expected.__name__}")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise DomainValidationError(f"{field_name} must be iterable") from exc
    items: list[object] = []
    for item in iterator:
        if len(items) >= maximum:
            raise DomainValidationError(f"{field_name} exceeds its {maximum}-item bound")
        if not isinstance(item, expected):
            raise DomainValidationError(f"{field_name} must contain {expected.__name__}")
        items.append(item)
    return tuple(items)


class ProfileColor(str, Enum):
    WHITE = "white"
    BLACK = "black"

    @property
    def opposite(self) -> "ProfileColor":
        return ProfileColor.BLACK if self is ProfileColor.WHITE else ProfileColor.WHITE


class ProfileOutcome(str, Enum):
    WIN = "win"
    DRAW = "draw"
    LOSS = "loss"

    @property
    def score(self) -> float:
        return {ProfileOutcome.WIN: 1.0, ProfileOutcome.DRAW: 0.5, ProfileOutcome.LOSS: 0.0}[self]


class PlayEnvironment(str, Enum):
    ONLINE = "online"
    OTB = "otb"
    OVER_THE_BOARD = "otb"


class MeasurementStatus(str, Enum):
    OBSERVED = "observed"
    NOT_APPLICABLE = "not_applicable"
    MISSING = "missing"


class OpeningStatus(str, Enum):
    CLASSIFIED = "classified"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class ProfileMetricSpec:
    name: str
    metric_vocabulary_id: str
    definition_version: str
    formula_id: str
    formula: str
    unit: str
    denominator_id: str
    lower_bound: float
    upper_bound: float
    prior_mean: float
    higher_is_better: bool
    phases: tuple[str, ...] = ()
    aggregation: str = ARITHMETIC_MEAN_AGGREGATION

    def __post_init__(self) -> None:
        for field_name in ("name", "metric_vocabulary_id", "definition_version", "formula_id", "unit", "denominator_id"):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if _METRIC_IDENTIFIER.fullmatch(self.name) is None:
            raise DomainValidationError("name must be a lowercase metric identifier")
        object.__setattr__(self, "formula", _text(self.formula, "formula", maximum=2_048))
        if self.aggregation != ARITHMETIC_MEAN_AGGREGATION:
            raise DomainValidationError("aggregation must be arithmetic-mean-v1")
        lower = _finite(self.lower_bound, "lower_bound")
        upper = _finite(self.upper_bound, "upper_bound")
        prior = _finite(self.prior_mean, "prior_mean")
        if not lower < upper:
            raise DomainValidationError("metric lower_bound must be below upper_bound")
        if not math.isfinite(upper - lower):
            raise DomainValidationError("metric bound span must be finite")
        if not lower <= prior <= upper:
            raise DomainValidationError("metric prior_mean must be within its bounds")
        if not isinstance(self.higher_is_better, bool):
            raise DomainValidationError("higher_is_better must be bool")
        phases = tuple(_identifier(item, "phase") for item in _bounded_tuple(self.phases, "phases", str, maximum=32))
        if len(set(phases)) != len(phases):
            raise DomainValidationError("phases must be unique")
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)
        object.__setattr__(self, "prior_mean", prior)
        object.__setattr__(self, "phases", phases)

    @property
    def definition_id(self) -> str:
        return semantic_id("profile-metric-definition-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "aggregation": self.aggregation,
            "definition_version": self.definition_version,
            "denominator_id": self.denominator_id,
            "formula": self.formula,
            "formula_id": self.formula_id,
            "higher_is_better": self.higher_is_better,
            "lower_bound": self.lower_bound,
            "metric_vocabulary_id": self.metric_vocabulary_id,
            "name": self.name,
            "phases": list(self.phases),
            "prior_mean": self.prior_mean,
            "unit": self.unit,
            "upper_bound": self.upper_bound,
        }


@dataclass(frozen=True, slots=True)
class ProfileMeasurement:
    metric_name: str
    phase: str | None
    status: MeasurementStatus
    numerator: float | None = None
    denominator: float | None = None
    value: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric_name", _identifier(self.metric_name, "metric_name"))
        if _METRIC_IDENTIFIER.fullmatch(self.metric_name) is None:
            raise DomainValidationError("metric_name must be a lowercase metric identifier")
        if self.phase is not None:
            object.__setattr__(self, "phase", _identifier(self.phase, "phase"))
        _enum(self.status, MeasurementStatus, "status")
        if self.status is MeasurementStatus.OBSERVED:
            if self.reason is not None:
                raise DomainValidationError("an observed measurement must not carry a reason")
            numerator = _finite(self.numerator, "numerator")
            denominator = _finite(self.denominator, "denominator")
            value = _finite(self.value, "value")
            if denominator <= 0.0:
                raise DomainValidationError("an observed measurement denominator must be positive")
            expected = numerator / denominator
            if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise DomainValidationError(
                    "observed measurement value must equal numerator divided by denominator"
                )
            object.__setattr__(self, "numerator", numerator)
            object.__setattr__(self, "denominator", denominator)
            object.__setattr__(self, "value", value)
        else:
            if any(item is not None for item in (self.numerator, self.denominator, self.value)):
                raise DomainValidationError("a closed measurement must not carry numeric evidence")
            object.__setattr__(self, "reason", _identifier(self.reason, "reason"))

    def to_mapping(self) -> dict[str, object]:
        return {
            "denominator": self.denominator,
            "metric_name": self.metric_name,
            "numerator": self.numerator,
            "phase": self.phase,
            "reason": self.reason,
            "status": self.status.value,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class RatingEvidence:
    subject_player_id: str
    value: float
    evidence_id: str
    source_authority_id: str
    rating_pool_id: str
    competition_context_id: str
    normalized_control_policy_id: str
    normalized_control_id: str
    as_of_utc: datetime

    def __post_init__(self) -> None:
        for field_name in (
            "subject_player_id",
            "evidence_id",
            "source_authority_id",
            "rating_pool_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        converted = _finite(self.value, "value")
        if not 0.0 < converted <= 100_000.0:
            raise DomainValidationError("rating value must be positive and at most 100000")
        object.__setattr__(self, "value", converted)
        require_utc(self.as_of_utc, "as_of_utc")

    def to_mapping(self) -> dict[str, object]:
        return {
            "as_of_utc": utc_text(self.as_of_utc),
            "competition_context_id": self.competition_context_id,
            "evidence_id": self.evidence_id,
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "rating_pool_id": self.rating_pool_id,
            "source_authority_id": self.source_authority_id,
            "subject_player_id": self.subject_player_id,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class OpeningEvidence:
    status: OpeningStatus
    opening_vocabulary_id: str
    opening_corpus_id: str
    opening_classifier_id: str
    terminal_path: tuple[str, ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        _enum(self.status, OpeningStatus, "status")
        for field_name in ("opening_vocabulary_id", "opening_corpus_id", "opening_classifier_id"):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        path = tuple(_identifier(item, "terminal_path item") for item in _bounded_tuple(self.terminal_path, "terminal_path", str, maximum=64))
        if len(set(path)) != len(path):
            raise DomainValidationError("terminal_path nodes must be unique")
        if self.status is OpeningStatus.CLASSIFIED:
            if not path:
                raise DomainValidationError("classified opening requires a terminal path")
            if self.reason is not None:
                raise DomainValidationError("classified opening must not carry a reason")
        else:
            if path:
                raise DomainValidationError("unclassified opening must not carry a terminal path")
            object.__setattr__(self, "reason", _identifier(self.reason, "reason"))
        object.__setattr__(self, "terminal_path", path)

    @property
    def terminal_id(self) -> str | None:
        return self.terminal_path[-1] if self.terminal_path else None

    def to_mapping(self) -> dict[str, object]:
        return {
            "opening_classifier_id": self.opening_classifier_id,
            "opening_corpus_id": self.opening_corpus_id,
            "opening_vocabulary_id": self.opening_vocabulary_id,
            "reason": self.reason,
            "status": self.status.value,
            "terminal_path": list(self.terminal_path),
        }


@dataclass(frozen=True, slots=True)
class PlayerProfileObservation:
    """One resolved event from exactly one player's perspective."""

    source_record_id: str
    event_id: str
    source_authority_id: str
    player_id: str
    opponent_id: str
    event_start_utc: datetime
    observed_at_utc: datetime
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
    normalized_control_id: str
    color: ProfileColor
    outcome: ProfileOutcome
    opening: OpeningEvidence
    player_rating_evidence: RatingEvidence | None
    opponent_rating_evidence: RatingEvidence | None
    measurements: tuple[ProfileMeasurement, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "source_record_id",
            "event_id",
            "source_authority_id",
            "player_id",
            "opponent_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.observed_at_utc, "observed_at_utc")
        if self.observed_at_utc < self.event_start_utc:
            raise DomainValidationError("an observation cannot resolve before its event starts")
        if self.player_id == self.opponent_id:
            raise DomainValidationError("an observation player cannot face itself")
        _enum(self.environment, PlayEnvironment, "environment")
        _enum(self.color, ProfileColor, "color")
        _enum(self.outcome, ProfileOutcome, "outcome")
        if not isinstance(self.rated, bool):
            raise DomainValidationError("rated must be bool")
        if not isinstance(self.opening, OpeningEvidence):
            raise DomainValidationError("opening must be OpeningEvidence")
        for field_name, evidence, subject in (
            ("player_rating_evidence", self.player_rating_evidence, self.player_id),
            ("opponent_rating_evidence", self.opponent_rating_evidence, self.opponent_id),
        ):
            if evidence is not None:
                if not isinstance(evidence, RatingEvidence):
                    raise DomainValidationError(f"{field_name} must be RatingEvidence or None")
                if evidence.subject_player_id != subject:
                    raise DomainValidationError(f"{field_name} has the wrong subject")
                if evidence.as_of_utc >= self.event_start_utc:
                    raise DomainValidationError(f"{field_name} must be pregame evidence")
                if (
                    evidence.normalized_control_policy_id
                    != self.normalized_control_policy_id
                    or evidence.normalized_control_id != self.normalized_control_id
                ):
                    raise DomainValidationError(
                        f"{field_name} normalized control disagrees with observation"
                    )
        measurements = _bounded_tuple(
            self.measurements,
            "measurements",
            ProfileMeasurement,
            maximum=MAX_OBSERVATION_MEASUREMENTS,
        )
        keys = tuple((item.metric_name, item.phase) for item in measurements)
        if len(set(keys)) != len(keys):
            raise DomainValidationError("measurements contain duplicate metric/phase identities")
        object.__setattr__(
            self,
            "measurements",
            tuple(sorted(measurements, key=lambda item: (item.metric_name, item.phase or ""))),
        )

    @property
    def observation_id(self) -> str:
        return semantic_id("player-profile-observation-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "color": self.color.value,
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "measurements": [item.to_mapping() for item in self.measurements],
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "observed_at_utc": utc_text(self.observed_at_utc),
            "opening": self.opening.to_mapping(),
            "opponent_id": self.opponent_id,
            "opponent_rating_evidence": None
            if self.opponent_rating_evidence is None
            else self.opponent_rating_evidence.to_mapping(),
            "outcome": self.outcome.value,
            "player_id": self.player_id,
            "player_rating_evidence": None
            if self.player_rating_evidence is None
            else self.player_rating_evidence.to_mapping(),
            "rated": self.rated,
            "source_authority_id": self.source_authority_id,
            "source_record_id": self.source_record_id,
        }


@dataclass(frozen=True, slots=True)
class PlayerProfileTarget:
    """Pregame target carrying the exact identities used for comparison."""

    target_id: str
    event_id: str
    source_authority_id: str
    player_id: str
    opponent_id: str
    event_start_utc: datetime
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
    normalized_control_id: str
    color: ProfileColor
    opening: OpeningEvidence
    player_rating_evidence: RatingEvidence | None
    opponent_rating_evidence: RatingEvidence | None

    def __post_init__(self) -> None:
        for field_name in (
            "target_id",
            "event_id",
            "source_authority_id",
            "player_id",
            "opponent_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        require_utc(self.event_start_utc, "event_start_utc")
        if self.player_id == self.opponent_id:
            raise DomainValidationError("a target player cannot face itself")
        _enum(self.environment, PlayEnvironment, "environment")
        _enum(self.color, ProfileColor, "color")
        if not isinstance(self.rated, bool):
            raise DomainValidationError("rated must be bool")
        if not isinstance(self.opening, OpeningEvidence):
            raise DomainValidationError("opening must be OpeningEvidence")
        for field_name, evidence, subject in (
            ("player_rating_evidence", self.player_rating_evidence, self.player_id),
            ("opponent_rating_evidence", self.opponent_rating_evidence, self.opponent_id),
        ):
            if evidence is not None:
                if not isinstance(evidence, RatingEvidence):
                    raise DomainValidationError(f"{field_name} must be RatingEvidence or None")
                if evidence.subject_player_id != subject:
                    raise DomainValidationError(f"{field_name} has the wrong subject")
                if evidence.as_of_utc >= self.event_start_utc:
                    raise DomainValidationError(f"{field_name} must be pregame evidence")
                if (
                    evidence.normalized_control_policy_id
                    != self.normalized_control_policy_id
                    or evidence.normalized_control_id != self.normalized_control_id
                ):
                    raise DomainValidationError(
                        f"{field_name} normalized control disagrees with target"
                    )

    def to_mapping(self) -> dict[str, object]:
        return {
            "color": self.color.value,
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "opening": self.opening.to_mapping(),
            "opponent_id": self.opponent_id,
            "opponent_rating_evidence": None
            if self.opponent_rating_evidence is None
            else self.opponent_rating_evidence.to_mapping(),
            "player_id": self.player_id,
            "player_rating_evidence": None
            if self.player_rating_evidence is None
            else self.player_rating_evidence.to_mapping(),
            "rated": self.rated,
            "source_authority_id": self.source_authority_id,
            "target_id": self.target_id,
        }


@dataclass(frozen=True, slots=True)
class PlayerProfileConfig:
    """Exact evidence identities and shrinkage parameters for one profile family."""

    metric_vocabulary_id: str
    source_authority_id: str
    environment: PlayEnvironment
    competition_context_id: str
    rated: bool
    normalized_control_policy_id: str
    rating_authority_id: str
    rating_pool_id: str
    rating_context_id: str
    opening_vocabulary_id: str
    opening_corpus_id: str
    opening_classifier_id: str
    metric_specs: tuple[ProfileMetricSpec, ...] = ()
    global_prior_strength: float = 20.0
    segment_prior_strength: float = 20.0
    rating_scale: float = 400.0
    rating_expectation_formula_id: str = RATING_EXPECTATION_FORMULA_ID

    def __post_init__(self) -> None:
        for field_name in (
            "metric_vocabulary_id",
            "source_authority_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "rating_authority_id",
            "rating_pool_id",
            "rating_context_id",
            "opening_vocabulary_id",
            "opening_corpus_id",
            "opening_classifier_id",
            "rating_expectation_formula_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        _enum(self.environment, PlayEnvironment, "environment")
        if not isinstance(self.rated, bool):
            raise DomainValidationError("rated must be bool")
        if self.normalized_control_policy_id != NORMALIZED_CONTROL_POLICY:
            raise DomainValidationError(
                f"normalized_control_policy_id must be {NORMALIZED_CONTROL_POLICY}"
            )
        if self.rating_expectation_formula_id != RATING_EXPECTATION_FORMULA_ID:
            raise DomainValidationError(
                f"rating_expectation_formula_id must be {RATING_EXPECTATION_FORMULA_ID}"
            )
        specs = _bounded_tuple(
            self.metric_specs,
            "metric_specs",
            ProfileMetricSpec,
            maximum=256,
        )
        names = tuple(item.name for item in specs)
        if len(set(names)) != len(names):
            raise DomainValidationError("metric_specs contain duplicate metric names")
        if {"score", "rating_residual"} & set(names):
            raise DomainValidationError("built-in profile metric names cannot be overridden")
        if any(item.metric_vocabulary_id != self.metric_vocabulary_id for item in specs):
            raise DomainValidationError("metric spec vocabulary disagrees with profile config")
        if any(
            item.formula_id != MEASUREMENT_FORMULA_ID
            or item.formula != MEASUREMENT_FORMULA
            for item in specs
        ):
            raise DomainValidationError(
                "configured measurements require the exact numerator-over-denominator-v1 formula"
            )
        measurement_cells = sum(max(1, len(item.phases)) for item in specs)
        if measurement_cells > MAX_OBSERVATION_MEASUREMENTS:
            raise DomainValidationError(
                "metric specs exceed the per-observation measurement-cell bound"
            )
        definition_ids = tuple(item.definition_id for item in specs)
        if len(set(definition_ids)) != len(definition_ids):
            raise DomainValidationError("metric_specs contain duplicate exact definitions")
        object.__setattr__(self, "metric_specs", tuple(sorted(specs, key=lambda item: item.name)))
        for field_name in ("global_prior_strength", "segment_prior_strength"):
            converted = _finite(getattr(self, field_name), field_name)
            if not 0.0 < converted <= 1_000_000.0:
                raise DomainValidationError(f"{field_name} must be positive and at most 1000000")
            object.__setattr__(self, field_name, converted)
        scale = _finite(self.rating_scale, "rating_scale")
        if not 1.0 <= scale <= 100_000.0:
            raise DomainValidationError("rating_scale must be from 1 to 100000")
        object.__setattr__(self, "rating_scale", scale)

    @property
    def config_id(self) -> str:
        return semantic_id("player-profile-config-v1", self.to_mapping())

    @property
    def all_metric_specs(self) -> tuple[ProfileMetricSpec, ...]:
        return (_score_spec(self.metric_vocabulary_id), _rating_residual_spec(self.metric_vocabulary_id), *self.metric_specs)

    def metric_spec(self, name: str) -> ProfileMetricSpec | None:
        clean = _identifier(name, "metric_name")
        return next((item for item in self.all_metric_specs if item.name == clean), None)

    def to_mapping(self) -> dict[str, object]:
        return {
            "built_in_metric_specs": [
                _score_spec(self.metric_vocabulary_id).to_mapping(),
                _rating_residual_spec(self.metric_vocabulary_id).to_mapping(),
            ],
            "compiler_version": PROFILE_COMPILER_VERSION,
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "global_prior_strength": self.global_prior_strength,
            "metric_specs": [item.to_mapping() for item in self.metric_specs],
            "metric_vocabulary_id": self.metric_vocabulary_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "opening_classifier_id": self.opening_classifier_id,
            "opening_corpus_id": self.opening_corpus_id,
            "opening_vocabulary_id": self.opening_vocabulary_id,
            "rated": self.rated,
            "rating_authority_id": self.rating_authority_id,
            "rating_context_id": self.rating_context_id,
            "rating_expectation_formula_id": self.rating_expectation_formula_id,
            "rating_pool_id": self.rating_pool_id,
            "rating_scale": self.rating_scale,
            "segment_prior_strength": self.segment_prior_strength,
            "source_authority_id": self.source_authority_id,
        }


@dataclass(frozen=True, slots=True)
class ProfileSegmentKey:
    normalized_control_id: str | None = None
    color: ProfileColor | None = None
    opening_path: tuple[str, ...] | None = None
    phase: str | None = None

    def __post_init__(self) -> None:
        if self.normalized_control_id is not None:
            object.__setattr__(
                self,
                "normalized_control_id",
                _identifier(self.normalized_control_id, "normalized_control_id"),
            )
        if self.color is not None:
            _enum(self.color, ProfileColor, "color")
        if self.opening_path is not None:
            path = tuple(
                _identifier(item, "opening_path item")
                for item in _bounded_tuple(
                    self.opening_path,
                    "opening_path",
                    str,
                    maximum=64,
                )
            )
            if not path:
                raise DomainValidationError("opening_path must be non-empty when present")
            if len(set(path)) != len(path):
                raise DomainValidationError("opening_path nodes must be unique")
            if self.normalized_control_id is None or self.color is None:
                raise DomainValidationError(
                    "an opening segment requires normalized control and color"
                )
            object.__setattr__(self, "opening_path", path)
        if self.phase is not None:
            object.__setattr__(self, "phase", _identifier(self.phase, "phase"))
        if (self.normalized_control_id is None) != (self.color is None):
            raise DomainValidationError("normalized control and color must be specified together")

    @property
    def terminal_opening_id(self) -> str | None:
        return None if self.opening_path is None else self.opening_path[-1]

    def to_mapping(self) -> dict[str, object]:
        return {
            "color": None if self.color is None else self.color.value,
            "normalized_control_id": self.normalized_control_id,
            "opening_path": None if self.opening_path is None else list(self.opening_path),
            "phase": self.phase,
        }


@dataclass(frozen=True, slots=True)
class SegmentMetricEstimate:
    segment: ProfileSegmentKey
    metric_name: str
    metric_definition_id: str
    aggregation: str
    eligible_count: int
    observed_count: int
    not_applicable_count: int
    missing_count: int
    eligible_observation_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    not_applicable_observation_ids: tuple[str, ...]
    missing_observation_ids: tuple[str, ...]
    raw_mean: float | None
    posterior_mean: float
    parent_prior: float
    prior_strength: float
    shrinkage_weight: float
    lower_bound: float
    upper_bound: float
    higher_is_better: bool
    sample_standard_error: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.segment, ProfileSegmentKey):
            raise DomainValidationError("segment must be ProfileSegmentKey")
        object.__setattr__(self, "metric_name", _identifier(self.metric_name, "metric_name"))
        if _METRIC_IDENTIFIER.fullmatch(self.metric_name) is None:
            raise DomainValidationError("metric_name must be a lowercase metric identifier")
        object.__setattr__(
            self,
            "metric_definition_id",
            _identifier(self.metric_definition_id, "metric_definition_id"),
        )
        if self.aggregation != ARITHMETIC_MEAN_AGGREGATION:
            raise DomainValidationError("estimate aggregation must be arithmetic-mean-v1")
        counts = {
            name: _count(getattr(self, name), name)
            for name in (
                "eligible_count",
                "observed_count",
                "not_applicable_count",
                "missing_count",
            )
        }
        if counts["eligible_count"] != (
            counts["observed_count"]
            + counts["not_applicable_count"]
            + counts["missing_count"]
        ):
            raise DomainValidationError("estimate status counts must partition eligible_count")
        id_fields = (
            ("eligible_observation_ids", self.eligible_observation_ids, counts["eligible_count"]),
            ("observation_ids", self.observation_ids, counts["observed_count"]),
            (
                "not_applicable_observation_ids",
                self.not_applicable_observation_ids,
                counts["not_applicable_count"],
            ),
            ("missing_observation_ids", self.missing_observation_ids, counts["missing_count"]),
        )
        frozen_ids: dict[str, tuple[str, ...]] = {}
        for field_name, raw_ids, expected_count in id_fields:
            ids = tuple(
                _identifier(item, f"{field_name} item")
                for item in _bounded_tuple(raw_ids, field_name, str, maximum=MAX_PROFILE_OBSERVATIONS)
            )
            if len(ids) != expected_count:
                raise DomainValidationError(f"{field_name} length disagrees with its count")
            if tuple(sorted(set(ids))) != ids:
                raise DomainValidationError(f"{field_name} must be sorted and unique")
            frozen_ids[field_name] = ids
            object.__setattr__(self, field_name, ids)
        status_union = set(frozen_ids["observation_ids"]) | set(
            frozen_ids["not_applicable_observation_ids"]
        ) | set(frozen_ids["missing_observation_ids"])
        if len(status_union) != counts["eligible_count"] or status_union != set(
            frozen_ids["eligible_observation_ids"]
        ):
            raise DomainValidationError("estimate status lineages must exactly partition eligibility")
        lower = _finite(self.lower_bound, "lower_bound")
        upper = _finite(self.upper_bound, "upper_bound")
        if not lower < upper:
            raise DomainValidationError("estimate lower_bound must be below upper_bound")
        if not math.isfinite(upper - lower):
            raise DomainValidationError("estimate bound span must be finite")
        parent = _finite(self.parent_prior, "parent_prior")
        posterior = _finite(self.posterior_mean, "posterior_mean")
        if not lower <= parent <= upper or not lower <= posterior <= upper:
            raise DomainValidationError("estimate prior and posterior must lie within bounds")
        if self.raw_mean is None:
            if counts["observed_count"] != 0:
                raise DomainValidationError("raw_mean is required when observations exist")
        else:
            raw = _finite(self.raw_mean, "raw_mean")
            if counts["observed_count"] == 0:
                raise DomainValidationError("raw_mean must be absent without observations")
            if not lower <= raw <= upper:
                raise DomainValidationError("raw_mean lies outside metric bounds")
            object.__setattr__(self, "raw_mean", raw)
        strength = _finite(self.prior_strength, "prior_strength")
        if not 0.0 < strength <= 1_000_000.0:
            raise DomainValidationError("prior_strength must be positive and at most 1000000")
        weight = _finite(self.shrinkage_weight, "shrinkage_weight")
        expected_weight = counts["observed_count"] / (counts["observed_count"] + strength)
        if not math.isclose(weight, expected_weight, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("shrinkage_weight disagrees with count and prior strength")
        expected_posterior = (
            parent
            if self.raw_mean is None
            else weight * self.raw_mean + (1.0 - weight) * parent
        )
        if not math.isclose(posterior, expected_posterior, rel_tol=1e-12, abs_tol=1e-12):
            raise DomainValidationError("posterior_mean disagrees with shrinkage formula")
        if self.sample_standard_error is None:
            if counts["observed_count"] >= 2:
                raise DomainValidationError("sample_standard_error is required for two or more values")
        else:
            error = _finite(self.sample_standard_error, "sample_standard_error")
            if counts["observed_count"] < 2 or error < 0.0:
                raise DomainValidationError("sample_standard_error is invalid for its sample")
            object.__setattr__(self, "sample_standard_error", error)
        if not isinstance(self.higher_is_better, bool):
            raise DomainValidationError("higher_is_better must be bool")
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)
        object.__setattr__(self, "parent_prior", parent)
        object.__setattr__(self, "posterior_mean", posterior)
        object.__setattr__(self, "prior_strength", strength)
        object.__setattr__(self, "shrinkage_weight", weight)

    def to_mapping(self) -> dict[str, object]:
        return {
            "aggregation": self.aggregation,
            "eligible_count": self.eligible_count,
            "eligible_observation_ids": list(self.eligible_observation_ids),
            "higher_is_better": self.higher_is_better,
            "lower_bound": self.lower_bound,
            "metric_definition_id": self.metric_definition_id,
            "metric_name": self.metric_name,
            "missing_count": self.missing_count,
            "missing_observation_ids": list(self.missing_observation_ids),
            "not_applicable_count": self.not_applicable_count,
            "not_applicable_observation_ids": list(self.not_applicable_observation_ids),
            "observation_ids": list(self.observation_ids),
            "observed_count": self.observed_count,
            "parent_prior": self.parent_prior,
            "posterior_mean": self.posterior_mean,
            "prior_strength": self.prior_strength,
            "raw_mean": self.raw_mean,
            "sample_standard_error": self.sample_standard_error,
            "segment": self.segment.to_mapping(),
            "shrinkage_weight": self.shrinkage_weight,
            "upper_bound": self.upper_bound,
        }


@dataclass(frozen=True, slots=True)
class OpeningFrequency:
    status: OpeningStatus
    terminal_path: tuple[str, ...]
    count: int
    observation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _enum(self.status, OpeningStatus, "status")
        path = tuple(
            _identifier(item, "terminal_path item")
            for item in _bounded_tuple(
                self.terminal_path,
                "terminal_path",
                str,
                maximum=64,
            )
        )
        if len(set(path)) != len(path):
            raise DomainValidationError("terminal_path nodes must be unique")
        if self.status is OpeningStatus.CLASSIFIED and not path:
            raise DomainValidationError("classified opening frequency requires a terminal path")
        if self.status is not OpeningStatus.CLASSIFIED and path:
            raise DomainValidationError("closed opening frequency cannot carry a terminal path")
        count = _count(self.count, "count", maximum=MAX_PROFILE_OBSERVATIONS)
        if count == 0:
            raise DomainValidationError("opening frequency count must be positive")
        ids = tuple(
            _identifier(item, "observation_ids item")
            for item in _bounded_tuple(
                self.observation_ids,
                "observation_ids",
                str,
                maximum=MAX_PROFILE_OBSERVATIONS,
            )
        )
        if len(ids) != count:
            raise DomainValidationError("opening frequency count disagrees with lineage")
        if tuple(sorted(set(ids))) != ids:
            raise DomainValidationError("opening frequency lineage must be sorted and unique")
        object.__setattr__(self, "terminal_path", path)
        object.__setattr__(self, "count", count)
        object.__setattr__(self, "observation_ids", ids)

    def to_mapping(self) -> dict[str, object]:
        return {
            "count": self.count,
            "observation_ids": list(self.observation_ids),
            "status": self.status.value,
            "terminal_path": list(self.terminal_path),
        }


@dataclass(frozen=True, slots=True)
class PlayerProfileSnapshot:
    player_id: str
    target: PlayerProfileTarget
    config: PlayerProfileConfig
    input_observation_count: int
    same_event_count: int
    foreign_perspective_count: int
    not_strictly_prior_count: int
    eligible_observation_ids: tuple[str, ...]
    comparable_context_observation_ids: tuple[str, ...]
    opening_frequencies: tuple[OpeningFrequency, ...]
    estimates: tuple[SegmentMetricEstimate, ...]
    eligible_observations: tuple[PlayerProfileObservation, ...] = ()
    input_observation_ids: tuple[str, ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    same_event_observations: tuple[PlayerProfileObservation, ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    foreign_perspective_observations: tuple[PlayerProfileObservation, ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    not_strictly_prior_observations: tuple[PlayerProfileObservation, ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    _estimate_index: Mapping[tuple[ProfileSegmentKey, str], SegmentMetricEstimate] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "player_id", _identifier(self.player_id, "player_id"))
        if not isinstance(self.target, PlayerProfileTarget):
            raise DomainValidationError("target must be PlayerProfileTarget")
        if not isinstance(self.config, PlayerProfileConfig):
            raise DomainValidationError("config must be PlayerProfileConfig")
        if self.player_id != self.target.player_id:
            raise DomainValidationError("snapshot player disagrees with target")
        _validate_record_binding(self.target, self.config, "snapshot target")
        counts = {
            field_name: _count(
                getattr(self, field_name),
                field_name,
                maximum=MAX_PROFILE_OBSERVATIONS,
            )
            for field_name in (
                "input_observation_count",
                "same_event_count",
                "foreign_perspective_count",
                "not_strictly_prior_count",
            )
        }
        eligible_observations = _bounded_tuple(
            self.eligible_observations,
            "eligible_observations",
            PlayerProfileObservation,
            maximum=MAX_PROFILE_OBSERVATIONS,
        )
        eligible_observations = tuple(
            sorted(eligible_observations, key=_observation_sort_key)
        )
        same_event_observations = tuple(
            sorted(
                _bounded_tuple(
                    self.same_event_observations,
                    "same_event_observations",
                    PlayerProfileObservation,
                    maximum=MAX_PROFILE_OBSERVATIONS,
                ),
                key=_observation_sort_key,
            )
        )
        foreign_observations = tuple(
            sorted(
                _bounded_tuple(
                    self.foreign_perspective_observations,
                    "foreign_perspective_observations",
                    PlayerProfileObservation,
                    maximum=MAX_PROFILE_OBSERVATIONS,
                ),
                key=_observation_sort_key,
            )
        )
        not_prior_observations = tuple(
            sorted(
                _bounded_tuple(
                    self.not_strictly_prior_observations,
                    "not_strictly_prior_observations",
                    PlayerProfileObservation,
                    maximum=MAX_PROFILE_OBSERVATIONS,
                ),
                key=_observation_sort_key,
            )
        )
        total_partition_count = (
            len(eligible_observations)
            + len(same_event_observations)
            + len(foreign_observations)
            + len(not_prior_observations)
        )
        if total_partition_count > MAX_PROFILE_OBSERVATIONS:
            raise DomainValidationError(
                f"snapshot observation partitions exceed the {MAX_PROFILE_OBSERVATIONS}-item bound"
            )
        all_observations = (
            *eligible_observations,
            *same_event_observations,
            *foreign_observations,
            *not_prior_observations,
        )
        all_observation_ids = tuple(item.observation_id for item in all_observations)
        if len(set(all_observation_ids)) != len(all_observation_ids):
            raise DomainValidationError(
                "snapshot observation partitions contain a duplicate observation"
            )
        input_observation_ids = tuple(
            _identifier(item, "input_observation_ids item")
            for item in _bounded_tuple(
                self.input_observation_ids,
                "input_observation_ids",
                str,
                maximum=MAX_PROFILE_OBSERVATIONS,
            )
        )
        if tuple(sorted(set(input_observation_ids))) != input_observation_ids:
            raise DomainValidationError("input_observation_ids must be sorted and unique")
        if input_observation_ids != tuple(sorted(all_observation_ids)):
            raise DomainValidationError(
                "input observation IDs disagree with exact observation partitions"
            )
        for observation in eligible_observations:
            if observation.player_id != self.player_id:
                raise DomainValidationError(
                    "eligible observation belongs to a different snapshot player"
                )
            if observation.observed_at_utc >= self.target.event_start_utc:
                raise DomainValidationError(
                    "eligible observation must resolve strictly before the target event"
                )
            if observation.event_id == self.target.event_id:
                raise DomainValidationError(
                    "eligible observation cannot be the target event"
                )
        for observation in same_event_observations:
            if observation.event_id != self.target.event_id:
                raise DomainValidationError(
                    "same-event partition contains another canonical event"
                )
        for observation in foreign_observations:
            if observation.player_id == self.player_id:
                raise DomainValidationError(
                    "foreign-perspective partition contains the snapshot player"
                )
            if observation.event_id == self.target.event_id:
                raise DomainValidationError(
                    "foreign-perspective partition contains the target event"
                )
        for observation in not_prior_observations:
            if observation.player_id != self.player_id:
                raise DomainValidationError(
                    "not-strictly-prior partition belongs to a different snapshot player"
                )
            if observation.observed_at_utc < self.target.event_start_utc:
                raise DomainValidationError(
                    "not-strictly-prior observation resolved before the target event"
                )
            if observation.event_id == self.target.event_id:
                raise DomainValidationError(
                    "not-strictly-prior partition contains the target event"
                )
        for observation in all_observations:
            _validate_record_binding(observation, self.config, "snapshot observation")
            _validate_measurements(observation, self.config)
        _validate_source_record_event_collisions(all_observations)
        _validate_reciprocal_observations(all_observations)
        _validate_rating_evidence_collisions((self.target, *all_observations))
        if counts["input_observation_count"] != total_partition_count:
            raise DomainValidationError(
                "input_observation_count disagrees with exact observation partitions"
            )
        if counts["foreign_perspective_count"] != len(foreign_observations):
            raise DomainValidationError(
                "foreign_perspective_count disagrees with its exact partition"
            )
        if counts["same_event_count"] != len(same_event_observations):
            raise DomainValidationError(
                "same_event_count disagrees with its exact partition"
            )
        if counts["not_strictly_prior_count"] != len(not_prior_observations):
            raise DomainValidationError(
                "not_strictly_prior_count disagrees with its exact partition"
            )
        observation_ids = tuple(item.observation_id for item in eligible_observations)
        eligible = tuple(
            _identifier(item, "eligible_observation_ids item")
            for item in _bounded_tuple(
                self.eligible_observation_ids,
                "eligible_observation_ids",
                str,
                maximum=MAX_PROFILE_OBSERVATIONS,
            )
        )
        comparable = tuple(
            _identifier(item, "comparable_context_observation_ids item")
            for item in _bounded_tuple(
                self.comparable_context_observation_ids,
                "comparable_context_observation_ids",
                str,
                maximum=MAX_PROFILE_OBSERVATIONS,
            )
        )
        for field_name, ids in (
            ("eligible_observation_ids", eligible),
            ("comparable_context_observation_ids", comparable),
        ):
            if tuple(sorted(set(ids))) != ids:
                raise DomainValidationError(f"{field_name} must be sorted and unique")
        if not set(comparable) <= set(eligible):
            raise DomainValidationError("comparable context lineage must be eligible")
        if tuple(sorted(observation_ids)) != eligible:
            raise DomainValidationError(
                "eligible observation objects disagree with snapshot eligibility lineage"
            )
        frequencies = _bounded_tuple(
            self.opening_frequencies,
            "opening_frequencies",
            OpeningFrequency,
            maximum=MAX_PROFILE_OBSERVATIONS,
        )
        frequencies = tuple(
            sorted(frequencies, key=lambda item: (item.status.value, item.terminal_path))
        )
        frequency_keys = tuple((item.status, item.terminal_path) for item in frequencies)
        if len(set(frequency_keys)) != len(frequency_keys):
            raise DomainValidationError("opening_frequencies contain duplicate identities")
        frequency_lineage_work = 0
        for item in frequencies:
            frequency_lineage_work += item.count
            if frequency_lineage_work > MAX_PROFILE_WORK:
                raise DomainValidationError(
                    f"opening-frequency aggregate lineage exceeds the {MAX_PROFILE_WORK}-item bound"
                )
        frequency_ids = tuple(item_id for item in frequencies for item_id in item.observation_ids)
        if len(frequency_ids) != len(set(frequency_ids)) or set(frequency_ids) != set(comparable):
            raise DomainValidationError("opening frequencies must partition comparable context lineage")
        estimates = _bounded_tuple(
            self.estimates,
            "estimates",
            SegmentMetricEstimate,
            maximum=MAX_PROFILE_WORK,
        )
        estimates = tuple(
            sorted(
                estimates,
                key=lambda item: (
                    item.metric_name,
                    item.segment.phase or "",
                    item.segment.normalized_control_id or "",
                    "" if item.segment.color is None else item.segment.color.value,
                    ()
                    if item.segment.opening_path is None
                    else item.segment.opening_path,
                ),
            )
        )
        estimate_lineage_work = 0
        for estimate in estimates:
            estimate_lineage_work += estimate.eligible_count
            if estimate_lineage_work > MAX_PROFILE_WORK:
                raise DomainValidationError(
                    f"estimate aggregate lineage exceeds the {MAX_PROFILE_WORK}-item bound"
                )
        index: dict[tuple[ProfileSegmentKey, str], SegmentMetricEstimate] = {}
        declared = {item.name: item for item in self.config.all_metric_specs}
        eligible_set = set(eligible)
        for estimate in estimates:
            key = (estimate.segment, estimate.metric_name)
            if key in index:
                raise DomainValidationError("estimates contain duplicate segment/metric identities")
            spec = declared.get(estimate.metric_name)
            if spec is None or spec.definition_id != estimate.metric_definition_id:
                raise DomainValidationError("estimate metric definition disagrees with profile config")
            if (
                estimate.aggregation != spec.aggregation
                or estimate.lower_bound != spec.lower_bound
                or estimate.upper_bound != spec.upper_bound
                or estimate.higher_is_better is not spec.higher_is_better
                or estimate.segment.phase
                not in (spec.phases if spec.phases else (None,))
            ):
                raise DomainValidationError("estimate semantics disagree with exact metric definition")
            if not set(estimate.eligible_observation_ids) <= eligible_set:
                raise DomainValidationError("estimate lineage is outside snapshot eligibility")
            index[key] = estimate
        required_keys = {
            (ProfileSegmentKey(phase=phase), spec.name)
            for spec in self.config.all_metric_specs
            for phase in (spec.phases if spec.phases else (None,))
        } | {
            (
                ProfileSegmentKey(
                    normalized_control_id=self.target.normalized_control_id,
                    color=self.target.color,
                    phase=phase,
                ),
                spec.name,
            )
            for spec in self.config.all_metric_specs
            for phase in (spec.phases if spec.phases else (None,))
        }
        if not required_keys <= index.keys():
            raise DomainValidationError("snapshot omits a required overall or target-context estimate")
        (
            expected_comparable,
            expected_frequencies,
            expected_estimates,
        ) = _derive_profile_payload(eligible_observations, self.target, self.config)
        if comparable != expected_comparable:
            raise DomainValidationError(
                "comparable context lineage disagrees with exact eligible observations"
            )
        if frequencies != expected_frequencies:
            raise DomainValidationError(
                "opening frequencies disagree with exact eligible observation lineage"
            )
        if estimates != expected_estimates:
            raise DomainValidationError(
                "profile estimates disagree with exact segment eligibility, status, or prior chain"
            )
        object.__setattr__(self, "eligible_observation_ids", eligible)
        object.__setattr__(self, "comparable_context_observation_ids", comparable)
        object.__setattr__(self, "opening_frequencies", frequencies)
        object.__setattr__(self, "estimates", estimates)
        object.__setattr__(self, "eligible_observations", eligible_observations)
        object.__setattr__(self, "input_observation_ids", input_observation_ids)
        object.__setattr__(
            self,
            "same_event_observations",
            same_event_observations,
        )
        object.__setattr__(
            self,
            "foreign_perspective_observations",
            foreign_observations,
        )
        object.__setattr__(
            self,
            "not_strictly_prior_observations",
            not_prior_observations,
        )
        object.__setattr__(self, "_estimate_index", MappingProxyType(index))

    @property
    def snapshot_id(self) -> str:
        return semantic_id("player-profile-snapshot-v2", self.to_mapping())

    @property
    def foreign_perspective_observation_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(item.observation_id for item in self.foreign_perspective_observations)
        )

    @property
    def same_event_observation_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(item.observation_id for item in self.same_event_observations)
        )

    @property
    def not_strictly_prior_observation_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(item.observation_id for item in self.not_strictly_prior_observations)
        )

    @property
    def estimate_index(self) -> Mapping[tuple[ProfileSegmentKey, str], SegmentMetricEstimate]:
        """The immutable O(1) lookup used by matchup scoring."""

        return self._estimate_index

    def estimate(
        self,
        segment: ProfileSegmentKey,
        metric_name: str,
    ) -> SegmentMetricEstimate | None:
        if not isinstance(segment, ProfileSegmentKey):
            raise DomainValidationError("segment must be ProfileSegmentKey")
        return self._estimate_index.get((segment, _identifier(metric_name, "metric_name")))

    def to_mapping(self) -> dict[str, object]:
        return {
            "comparable_context_observation_ids": list(
                self.comparable_context_observation_ids
            ),
            "config": self.config.to_mapping(),
            "config_id": self.config.config_id,
            "eligible_observation_ids": list(self.eligible_observation_ids),
            "eligible_observations": [
                item.to_mapping() for item in self.eligible_observations
            ],
            "estimates": [item.to_mapping() for item in self.estimates],
            "excluded_observation_partitions": {
                "same_event": [
                    _excluded_observation_reference_mapping(item)
                    for item in self.same_event_observations
                ],
                "foreign_perspective": [
                    _excluded_observation_reference_mapping(item)
                    for item in self.foreign_perspective_observations
                ],
                "not_strictly_prior": [
                    _excluded_observation_reference_mapping(item)
                    for item in self.not_strictly_prior_observations
                ],
            },
            "foreign_perspective_count": self.foreign_perspective_count,
            "input_observation_count": self.input_observation_count,
            "not_strictly_prior_count": self.not_strictly_prior_count,
            "same_event_count": self.same_event_count,
            "opening_frequencies": [item.to_mapping() for item in self.opening_frequencies],
            "player_id": self.player_id,
            "target": self.target.to_mapping(),
        }


def _score_spec(metric_vocabulary_id: str) -> ProfileMetricSpec:
    return ProfileMetricSpec(
        name="score",
        metric_vocabulary_id=metric_vocabulary_id,
        definition_version="v1",
        formula_id=SCORE_FORMULA_ID,
        formula=SCORE_FORMULA,
        unit="score",
        denominator_id="resolved-event",
        lower_bound=0.0,
        upper_bound=1.0,
        prior_mean=0.5,
        higher_is_better=True,
    )


def _rating_residual_spec(metric_vocabulary_id: str) -> ProfileMetricSpec:
    return ProfileMetricSpec(
        name="rating_residual",
        metric_vocabulary_id=metric_vocabulary_id,
        definition_version="v1",
        formula_id=RATING_RESIDUAL_FORMULA_ID,
        formula=RATING_RESIDUAL_FORMULA,
        unit="score-residual",
        denominator_id="rated-event-with-compatible-pregame-ratings",
        lower_bound=-1.0,
        upper_bound=1.0,
        prior_mean=0.0,
        higher_is_better=True,
    )


def _validate_opening_binding(
    opening: OpeningEvidence,
    config: PlayerProfileConfig,
    field_name: str,
) -> None:
    if (
        opening.opening_vocabulary_id != config.opening_vocabulary_id
        or opening.opening_corpus_id != config.opening_corpus_id
        or opening.opening_classifier_id != config.opening_classifier_id
    ):
        raise DomainValidationError(f"{field_name} opening identities disagree with profile config")


def _validate_rating_binding(
    evidence: RatingEvidence | None,
    config: PlayerProfileConfig,
    field_name: str,
) -> None:
    if evidence is None:
        return
    if (
        evidence.source_authority_id != config.rating_authority_id
        or evidence.rating_pool_id != config.rating_pool_id
        or evidence.competition_context_id != config.rating_context_id
        or evidence.normalized_control_policy_id
        != config.normalized_control_policy_id
    ):
        raise DomainValidationError(f"{field_name} rating identities disagree with profile config")


def _validate_record_binding(
    value: PlayerProfileObservation | PlayerProfileTarget,
    config: PlayerProfileConfig,
    field_name: str,
) -> None:
    if (
        value.source_authority_id != config.source_authority_id
        or value.environment is not config.environment
        or value.competition_context_id != config.competition_context_id
        or value.rated is not config.rated
        or value.normalized_control_policy_id != config.normalized_control_policy_id
    ):
        raise DomainValidationError(f"{field_name} context identities disagree with profile config")
    _validate_opening_binding(value.opening, config, field_name)
    _validate_rating_binding(value.player_rating_evidence, config, field_name)
    _validate_rating_binding(value.opponent_rating_evidence, config, field_name)


def _measurement_keys(config: PlayerProfileConfig) -> set[tuple[str, str | None]]:
    return {
        (spec.name, phase)
        for spec in config.metric_specs
        for phase in (spec.phases if spec.phases else (None,))
    }


def _validate_measurements(
    observation: PlayerProfileObservation,
    config: PlayerProfileConfig,
) -> None:
    expected = _measurement_keys(config)
    by_key = {(item.metric_name, item.phase): item for item in observation.measurements}
    missing = expected - by_key.keys()
    extra = by_key.keys() - expected
    if missing:
        raise DomainValidationError(
            "observation omits explicit measurement status for: "
            + ", ".join(f"{name}/{phase or '-'}" for name, phase in sorted(missing))
        )
    if extra:
        raise DomainValidationError(
            "observation contains undeclared metric/phase measurements: "
            + ", ".join(f"{name}/{phase or '-'}" for name, phase in sorted(extra))
        )
    specs = {item.name: item for item in config.metric_specs}
    for measurement in observation.measurements:
        if measurement.status is MeasurementStatus.OBSERVED:
            spec = specs[measurement.metric_name]
            if measurement.value is None:
                raise DomainValidationError(
                    "observed measurement is missing its validated value"
                )
            if not spec.lower_bound <= measurement.value <= spec.upper_bound:
                raise DomainValidationError(
                    f"measurement {measurement.metric_name!r} lies outside its exact definition bounds"
                )


def _observation_sort_key(
    item: PlayerProfileObservation,
) -> tuple[object, ...]:
    return (
        item.event_start_utc,
        item.observed_at_utc,
        item.event_id,
        item.player_id,
        item.source_record_id,
        item.observation_id,
    )


def _excluded_observation_reference_mapping(
    item: PlayerProfileObservation,
) -> dict[str, object]:
    """Bind exclusion membership without admitting future result features."""

    return {
        "event_id": item.event_id,
        "event_start_utc": utc_text(item.event_start_utc),
        "observed_at_utc": utc_text(item.observed_at_utc),
        "opponent_id": item.opponent_id,
        "player_id": item.player_id,
        "source_authority_id": item.source_authority_id,
        "source_record_id": item.source_record_id,
    }


def _validate_rating_evidence_collisions(
    values: Iterable[PlayerProfileObservation | PlayerProfileTarget],
) -> None:
    """Allow evidence reuse only when an ID denotes exactly the same content."""

    seen: dict[str, RatingEvidence] = {}
    for value in values:
        for evidence in (
            value.player_rating_evidence,
            value.opponent_rating_evidence,
        ):
            if evidence is None:
                continue
            previous = seen.setdefault(evidence.evidence_id, evidence)
            if previous != evidence:
                raise DomainValidationError(
                    "rating evidence ID collision has conflicting exact content"
                )


def _validate_source_record_event_collisions(
    observations: Iterable[PlayerProfileObservation],
) -> None:
    source_events: dict[tuple[str, str], str] = {}
    for item in observations:
        source_key = (item.source_authority_id, item.source_record_id)
        prior_event = source_events.setdefault(source_key, item.event_id)
        if prior_event != item.event_id:
            raise DomainValidationError(
                "one source record identity is reused across canonical events"
            )


def _validate_reciprocal_observations(
    observations: tuple[PlayerProfileObservation, ...],
) -> None:
    by_event: dict[str, dict[str, PlayerProfileObservation]] = {}
    for item in observations:
        perspectives = by_event.setdefault(item.event_id, {})
        previous = perspectives.get(item.player_id)
        if previous is not None:
            raise DomainValidationError(
                "conflicting player perspectives share one canonical event identity"
            )
        perspectives[item.player_id] = item
        if len(perspectives) > 2:
            raise DomainValidationError("canonical event has more than two player perspectives")
    reciprocal_outcome = {
        ProfileOutcome.WIN: ProfileOutcome.LOSS,
        ProfileOutcome.DRAW: ProfileOutcome.DRAW,
        ProfileOutcome.LOSS: ProfileOutcome.WIN,
    }
    for perspectives in by_event.values():
        if len(perspectives) != 2:
            continue
        left, right = perspectives.values()
        if not (
            left.player_id == right.opponent_id
            and left.opponent_id == right.player_id
            and left.source_authority_id == right.source_authority_id
            and left.event_start_utc == right.event_start_utc
            and left.observed_at_utc == right.observed_at_utc
            and left.environment is right.environment
            and left.competition_context_id == right.competition_context_id
            and left.rated is right.rated
            and left.normalized_control_policy_id == right.normalized_control_policy_id
            and left.normalized_control_id == right.normalized_control_id
            and left.color.opposite is right.color
            and reciprocal_outcome[left.outcome] is right.outcome
            and left.opening == right.opening
            and left.player_rating_evidence == right.opponent_rating_evidence
            and left.opponent_rating_evidence == right.player_rating_evidence
        ):
            raise DomainValidationError(
                "conflicting player perspectives disagree for one canonical event"
            )


def _segment_sort_key(segment: ProfileSegmentKey) -> tuple[object, ...]:
    return (
        segment.phase or "",
        segment.normalized_control_id or "",
        "" if segment.color is None else segment.color.value,
        () if segment.opening_path is None else segment.opening_path,
    )


def _sample_standard_error(values: tuple[float, ...]) -> float | None:
    if len(values) < 2:
        return None
    mean = _arithmetic_mean(values, "measurement values")
    distance = 0.0
    for item in values:
        distance = math.hypot(distance, item - mean)
    error = distance / math.sqrt(len(values) * (len(values) - 1))
    if not math.isfinite(error):
        raise DomainValidationError("sample standard error is not finite")
    return error


def _arithmetic_mean(values: tuple[float, ...], field_name: str) -> float:
    if not values:
        raise DomainValidationError(f"{field_name} has no observed values")
    try:
        result = math.fsum(values) / len(values)
    except OverflowError as exc:
        raise DomainValidationError(f"{field_name} arithmetic mean is not finite") from exc
    if not math.isfinite(result):
        raise DomainValidationError(f"{field_name} arithmetic mean is not finite")
    return result


def _make_estimate(
    segment: ProfileSegmentKey,
    spec: ProfileMetricSpec,
    states: tuple[tuple[str, MeasurementStatus, float | None], ...],
    parent_prior: float,
    prior_strength: float,
) -> SegmentMetricEstimate:
    eligible_ids = tuple(sorted(item[0] for item in states))
    observed_pairs = tuple(sorted((item[0], item[2]) for item in states if item[1] is MeasurementStatus.OBSERVED))
    observed_ids = tuple(item[0] for item in observed_pairs)
    values = tuple(item[1] for item in observed_pairs)
    if any(item is None for item in values):
        raise DomainValidationError("observed measurement is missing its value")
    numeric_values = tuple(float(item) for item in values)
    not_applicable_ids = tuple(sorted(item[0] for item in states if item[1] is MeasurementStatus.NOT_APPLICABLE))
    missing_ids = tuple(sorted(item[0] for item in states if item[1] is MeasurementStatus.MISSING))
    raw = None if not numeric_values else _arithmetic_mean(numeric_values, "measurement values")
    weight = len(numeric_values) / (len(numeric_values) + prior_strength)
    if raw is None:
        posterior = parent_prior
    else:
        try:
            posterior = math.fsum((weight * raw, (1.0 - weight) * parent_prior))
        except OverflowError as exc:
            raise DomainValidationError("shrunk posterior is not finite") from exc
        if not math.isfinite(posterior):
            raise DomainValidationError("shrunk posterior is not finite")
    return SegmentMetricEstimate(
        segment=segment,
        metric_name=spec.name,
        metric_definition_id=spec.definition_id,
        aggregation=ARITHMETIC_MEAN_AGGREGATION,
        eligible_count=len(states),
        observed_count=len(observed_ids),
        not_applicable_count=len(not_applicable_ids),
        missing_count=len(missing_ids),
        eligible_observation_ids=eligible_ids,
        observation_ids=observed_ids,
        not_applicable_observation_ids=not_applicable_ids,
        missing_observation_ids=missing_ids,
        raw_mean=raw,
        posterior_mean=posterior,
        parent_prior=parent_prior,
        prior_strength=prior_strength,
        shrinkage_weight=weight,
        lower_bound=spec.lower_bound,
        upper_bound=spec.upper_bound,
        higher_is_better=spec.higher_is_better,
        sample_standard_error=_sample_standard_error(numeric_values),
    )


def _metric_state(
    observation: PlayerProfileObservation,
    spec: ProfileMetricSpec,
    phase: str | None,
    config: PlayerProfileConfig,
) -> tuple[MeasurementStatus, float | None]:
    if spec.name == "score":
        return (MeasurementStatus.OBSERVED, observation.outcome.score)
    if spec.name == "rating_residual":
        if not observation.rated:
            return (MeasurementStatus.NOT_APPLICABLE, None)
        player_rating = observation.player_rating_evidence
        opponent_rating = observation.opponent_rating_evidence
        if player_rating is None or opponent_rating is None:
            return (MeasurementStatus.MISSING, None)
        exponent = max(
            -50.0,
            min(50.0, (opponent_rating.value - player_rating.value) / config.rating_scale),
        )
        expected_score = 1.0 / (1.0 + 10.0**exponent)
        return (MeasurementStatus.OBSERVED, observation.outcome.score - expected_score)
    measurement = next(
        item
        for item in observation.measurements
        if item.metric_name == spec.name and item.phase == phase
    )
    return (measurement.status, measurement.value)


def _derive_profile_payload(
    eligible: tuple[PlayerProfileObservation, ...],
    target: PlayerProfileTarget,
    config: PlayerProfileConfig,
) -> tuple[
    tuple[str, ...],
    tuple[OpeningFrequency, ...],
    tuple[SegmentMetricEstimate, ...],
]:
    """Derive the complete deterministic segment, status, and prior graph."""

    semantic_work = len(eligible) * max(
        1,
        3 * len(config.all_metric_specs) + 3 * len(_measurement_keys(config)),
    )
    if semantic_work > MAX_PROFILE_WORK:
        raise DomainValidationError(
            f"profile derivation work exceeds the {MAX_PROFILE_WORK}-cell bound"
        )
    buckets: dict[
        tuple[ProfileSegmentKey, str],
        list[tuple[str, MeasurementStatus, float | None]],
    ] = {}
    specs_and_phases = tuple(
        (spec, phase)
        for spec in config.all_metric_specs
        for phase in (spec.phases if spec.phases else (None,))
    )
    for spec, phase in specs_and_phases:
        overall = ProfileSegmentKey(phase=phase)
        context = ProfileSegmentKey(
            normalized_control_id=target.normalized_control_id,
            color=target.color,
            phase=phase,
        )
        buckets.setdefault((overall, spec.name), [])
        buckets.setdefault((context, spec.name), [])
    for item in eligible:
        observation_id = item.observation_id
        for spec, phase in specs_and_phases:
            status, value = _metric_state(item, spec, phase, config)
            state = (observation_id, status, value)
            segments = [
                ProfileSegmentKey(phase=phase),
                ProfileSegmentKey(
                    normalized_control_id=item.normalized_control_id,
                    color=item.color,
                    phase=phase,
                ),
            ]
            if item.opening.status is OpeningStatus.CLASSIFIED:
                segments.append(
                    ProfileSegmentKey(
                        normalized_control_id=item.normalized_control_id,
                        color=item.color,
                        opening_path=item.opening.terminal_path,
                        phase=phase,
                    )
                )
            for segment in segments:
                buckets.setdefault((segment, spec.name), []).append(state)

    spec_by_name = {item.name: item for item in config.all_metric_specs}
    overall_posteriors: dict[tuple[str, str | None], float] = {}
    estimates: list[SegmentMetricEstimate] = []
    overall_keys = sorted(
        (key for key in buckets if key[0].normalized_control_id is None),
        key=lambda key: (key[1], _segment_sort_key(key[0])),
    )
    for segment, metric_name in overall_keys:
        spec = spec_by_name[metric_name]
        estimate = _make_estimate(
            segment,
            spec,
            tuple(buckets[(segment, metric_name)]),
            spec.prior_mean,
            config.global_prior_strength,
        )
        overall_posteriors[(metric_name, segment.phase)] = estimate.posterior_mean
        estimates.append(estimate)
    specific_keys = sorted(
        (key for key in buckets if key[0].normalized_control_id is not None),
        key=lambda key: (key[1], _segment_sort_key(key[0])),
    )
    for segment, metric_name in specific_keys:
        spec = spec_by_name[metric_name]
        estimates.append(
            _make_estimate(
                segment,
                spec,
                tuple(buckets[(segment, metric_name)]),
                overall_posteriors[(metric_name, segment.phase)],
                config.segment_prior_strength,
            )
        )

    comparable = tuple(
        item
        for item in eligible
        if item.normalized_control_id == target.normalized_control_id
        and item.color is target.color
    )
    frequency_buckets: dict[tuple[OpeningStatus, tuple[str, ...]], list[str]] = {}
    for item in comparable:
        key = (item.opening.status, item.opening.terminal_path)
        frequency_buckets.setdefault(key, []).append(item.observation_id)
    frequencies = tuple(
        OpeningFrequency(
            status=status,
            terminal_path=path,
            count=len(ids),
            observation_ids=tuple(sorted(ids)),
        )
        for (status, path), ids in sorted(
            frequency_buckets.items(),
            key=lambda item: (item[0][0].value, item[0][1]),
        )
    )
    return (
        tuple(sorted(item.observation_id for item in comparable)),
        frequencies,
        tuple(
            sorted(
                estimates,
                key=lambda item: (item.metric_name, _segment_sort_key(item.segment)),
            )
        ),
    )


def compile_player_profile(
    observations: Iterable[PlayerProfileObservation],
    target: PlayerProfileTarget,
    config: PlayerProfileConfig,
) -> PlayerProfileSnapshot:
    """Compile an immutable profile from evidence available strictly pregame."""

    if not isinstance(target, PlayerProfileTarget):
        raise DomainValidationError("target must be PlayerProfileTarget")
    if not isinstance(config, PlayerProfileConfig):
        raise DomainValidationError("config must be PlayerProfileConfig")
    _validate_record_binding(target, config, "target")
    bounded = _bounded_tuple(
        observations,
        "observations",
        PlayerProfileObservation,
        maximum=MAX_PROFILE_OBSERVATIONS,
    )
    observation_ids = tuple(item.observation_id for item in bounded)
    if len(set(observation_ids)) != len(observation_ids):
        raise DomainValidationError("observations contain a duplicate observation")
    for item in bounded:
        _validate_record_binding(item, config, "observation")
        _validate_measurements(item, config)
    _validate_source_record_event_collisions(bounded)
    _validate_rating_evidence_collisions((target, *bounded))
    _validate_reciprocal_observations(bounded)
    semantic_work = len(bounded) * max(1, 3 * len(config.all_metric_specs) + 3 * len(_measurement_keys(config)))
    if semantic_work > MAX_PROFILE_WORK:
        raise DomainValidationError(
            f"profile segment/metric work exceeds the {MAX_PROFILE_WORK}-cell bound"
        )
    ordered = tuple(
        sorted(bounded, key=_observation_sort_key)
    )
    same_event_items = tuple(item for item in ordered if item.event_id == target.event_id)
    remaining = tuple(item for item in ordered if item.event_id != target.event_id)
    player_items = tuple(item for item in remaining if item.player_id == target.player_id)
    foreign_items = tuple(item for item in remaining if item.player_id != target.player_id)
    eligible = tuple(item for item in player_items if item.observed_at_utc < target.event_start_utc)
    not_prior_items = tuple(
        item for item in player_items if item.observed_at_utc >= target.event_start_utc
    )
    comparable_ids, frequencies, estimates = _derive_profile_payload(
        eligible,
        target,
        config,
    )
    return PlayerProfileSnapshot(
        player_id=target.player_id,
        target=target,
        config=config,
        input_observation_count=len(ordered),
        same_event_count=len(same_event_items),
        foreign_perspective_count=len(foreign_items),
        not_strictly_prior_count=len(not_prior_items),
        eligible_observation_ids=tuple(sorted(item.observation_id for item in eligible)),
        comparable_context_observation_ids=comparable_ids,
        opening_frequencies=frequencies,
        estimates=estimates,
        eligible_observations=eligible,
        input_observation_ids=tuple(sorted(item.observation_id for item in ordered)),
        same_event_observations=same_event_items,
        foreign_perspective_observations=foreign_items,
        not_strictly_prior_observations=not_prior_items,
    )


def compile_walk_forward_profiles(
    observations: Iterable[PlayerProfileObservation],
    config: PlayerProfileConfig,
) -> tuple[PlayerProfileSnapshot, ...]:
    """Compile bounded chronological snapshots without admitting the target result."""

    if not isinstance(config, PlayerProfileConfig):
        raise DomainValidationError("config must be PlayerProfileConfig")
    bounded = _bounded_tuple(
        observations,
        "walk-forward observations",
        PlayerProfileObservation,
        maximum=MAX_WALK_FORWARD_OBSERVATIONS,
    )
    ordered = tuple(
        sorted(
            bounded,
            key=lambda item: (
                item.event_start_utc,
                item.event_id,
                item.player_id,
                item.source_record_id,
                item.observation_id,
            ),
        )
    )
    results: list[PlayerProfileSnapshot] = []
    for item in ordered:
        target = PlayerProfileTarget(
            target_id=semantic_id(
                "walk-forward-player-target-v1",
                {"event_id": item.event_id, "player_id": item.player_id},
            ),
            event_id=item.event_id,
            source_authority_id=item.source_authority_id,
            player_id=item.player_id,
            opponent_id=item.opponent_id,
            event_start_utc=item.event_start_utc,
            environment=item.environment,
            competition_context_id=item.competition_context_id,
            rated=item.rated,
            normalized_control_policy_id=item.normalized_control_policy_id,
            normalized_control_id=item.normalized_control_id,
            color=item.color,
            opening=OpeningEvidence(
                status=OpeningStatus.MISSING,
                opening_vocabulary_id=item.opening.opening_vocabulary_id,
                opening_corpus_id=item.opening.opening_corpus_id,
                opening_classifier_id=item.opening.opening_classifier_id,
                reason="pregame-opening-unavailable",
            ),
            player_rating_evidence=item.player_rating_evidence,
            opponent_rating_evidence=item.opponent_rating_evidence,
        )
        results.append(compile_player_profile(ordered, target, config))
    return tuple(results)


__all__ = [
    "ARITHMETIC_MEAN_AGGREGATION",
    "MAX_PROFILE_OBSERVATIONS",
    "MAX_PROFILE_WORK",
    "MAX_WALK_FORWARD_OBSERVATIONS",
    "MEASUREMENT_FORMULA",
    "MEASUREMENT_FORMULA_ID",
    "MeasurementStatus",
    "NORMALIZED_CONTROL_POLICY",
    "OpeningEvidence",
    "OpeningFrequency",
    "OpeningStatus",
    "PlayEnvironment",
    "PlayerProfileConfig",
    "PlayerProfileObservation",
    "PlayerProfileSnapshot",
    "PlayerProfileTarget",
    "ProfileColor",
    "ProfileMeasurement",
    "ProfileMetricSpec",
    "ProfileOutcome",
    "ProfileSegmentKey",
    "RATING_EXPECTATION_FORMULA_ID",
    "RATING_RESIDUAL_FORMULA_ID",
    "RatingEvidence",
    "SegmentMetricEstimate",
    "compile_player_profile",
    "compile_walk_forward_profiles",
]
