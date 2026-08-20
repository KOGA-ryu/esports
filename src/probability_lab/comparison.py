"""Leakage-safe walk-forward comparison of rating and numeric-feature models.

This module deliberately consumes small, source-agnostic immutable records.  A
Chess.com, Stockfish, esports, or market adapter can build the records without
giving the forecasting code access to its source store or post-event evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import heapq
import math
import re
from types import MappingProxyType
from typing import Iterable, Mapping

from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    WdlProbabilities,
    require_finite,
    require_nonempty,
    require_utc,
    utc_text,
)


_OUTCOMES = (Outcome.SIDE_A_WIN, Outcome.DRAW, Outcome.SIDE_B_WIN)
_LOG_LOSS_FLOOR = 1e-15
_INTERPRETATION = "predictive_association_not_causal"
_NO_CLAIM = "descriptive_only_no_generalization_or_significance_claim"
_EMPTY_TRAINING_LINEAGE_ID = semantic_id(
    "training-lineage-root-v1", {"training_count": 0}
)
_SAFE_FEATURE_NAME = re.compile(
    r"(?:pregame|prior)_[a-z0-9]+(?:_[a-z0-9]+)*\Z"
)
_FORBIDDEN_FEATURE_MARKERS = (
    "current",
    "outcome",
    "post_game",
    "postgame",
    "result",
    "target",
)


def _number_text(value: float) -> str:
    return format(float(value), ".17g")


def _clip(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def _freeze_numeric_mapping(
    values: Mapping[str, float], field_name: str
) -> Mapping[str, float]:
    if not isinstance(values, Mapping):
        raise DomainValidationError(f"{field_name} must be a mapping")
    frozen: dict[str, float] = {}
    for key, value in values.items():
        clean_key = require_nonempty(key, f"{field_name} key")
        if clean_key in frozen:
            raise DomainValidationError(f"duplicate {field_name} key: {clean_key}")
        if isinstance(value, bool):
            raise DomainValidationError(f"{field_name}[{clean_key!r}] must be numeric")
        frozen[clean_key] = require_finite(value, f"{field_name}[{clean_key!r}]")
    return MappingProxyType(dict(sorted(frozen.items())))


@dataclass(frozen=True, slots=True)
class ChronologicalMatchTarget:
    """One forecast target and the later availability boundary of its result."""

    match_id: str
    event_start_utc: datetime
    side_a_competitor_id: str
    side_b_competitor_id: str
    outcome: Outcome | None = None
    observed_at_utc: datetime | None = None
    session_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "match_id", require_nonempty(self.match_id, "match_id"))
        object.__setattr__(
            self,
            "side_a_competitor_id",
            require_nonempty(self.side_a_competitor_id, "side_a_competitor_id"),
        )
        object.__setattr__(
            self,
            "side_b_competitor_id",
            require_nonempty(self.side_b_competitor_id, "side_b_competitor_id"),
        )
        if self.side_a_competitor_id == self.side_b_competitor_id:
            raise DomainValidationError("a competitor cannot play itself")
        require_utc(self.event_start_utc, "event_start_utc")
        if (self.outcome is None) != (self.observed_at_utc is None):
            raise DomainValidationError(
                "outcome and observed_at_utc must either both be present or both be absent"
            )
        if self.outcome is not None and not isinstance(self.outcome, Outcome):
            raise DomainValidationError("outcome must be an Outcome or None")
        if self.observed_at_utc is not None:
            require_utc(self.observed_at_utc, "observed_at_utc")
            if self.observed_at_utc < self.event_start_utc:
                raise DomainValidationError("an outcome cannot be observed before the event starts")
        if self.session_id is not None:
            object.__setattr__(
                self, "session_id", require_nonempty(self.session_id, "session_id")
            )


@dataclass(frozen=True, slots=True)
class PregameNumericSnapshot:
    """Numeric information frozen no later than the target event."""

    snapshot_id: str
    match_id: str
    as_of_utc: datetime
    event_start_utc: datetime
    numeric_features: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "snapshot_id", require_nonempty(self.snapshot_id, "snapshot_id")
        )
        object.__setattr__(self, "match_id", require_nonempty(self.match_id, "match_id"))
        require_utc(self.as_of_utc, "as_of_utc")
        require_utc(self.event_start_utc, "event_start_utc")
        if self.as_of_utc > self.event_start_utc:
            raise DomainValidationError("a pregame snapshot cannot be later than the event")
        object.__setattr__(
            self,
            "numeric_features",
            _freeze_numeric_mapping(self.numeric_features, "numeric_features"),
        )


@dataclass(frozen=True, slots=True)
class NumericFeatureSpec:
    name: str
    family: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", require_nonempty(self.name, "feature name"))
        object.__setattr__(self, "family", require_nonempty(self.family, "feature family"))
        if not _SAFE_FEATURE_NAME.fullmatch(self.name):
            raise DomainValidationError(
                "feature name must use a strict pregame_ or prior_ lowercase namespace"
            )
        suffix = self.name.split("_", 1)[1]
        if any(marker in suffix for marker in _FORBIDDEN_FEATURE_MARKERS):
            raise DomainValidationError(
                "feature name cannot claim target/current/postgame/result/outcome evidence"
            )


@dataclass(frozen=True, slots=True)
class RatingOnlyConfig:
    """Transparent Davidson rating-only W/D/L baseline."""

    initial_rating: float = 1500.0
    rating_scale: float = 400.0
    k_factor: float = 20.0
    side_a_advantage: float = 35.0
    draw_parameter: float = 0.6
    logit_bound: float = 30.0

    def __post_init__(self) -> None:
        for name in (
            "initial_rating",
            "rating_scale",
            "k_factor",
            "side_a_advantage",
            "draw_parameter",
            "logit_bound",
        ):
            object.__setattr__(self, name, require_finite(getattr(self, name), name))
        if self.rating_scale <= 0.0:
            raise DomainValidationError("rating_scale must be positive")
        if self.k_factor < 0.0:
            raise DomainValidationError("k_factor cannot be negative")
        if self.draw_parameter <= 0.0:
            raise DomainValidationError("draw_parameter must be positive")
        if self.logit_bound <= 0.0:
            raise DomainValidationError("logit_bound must be positive")

    def parameters(self) -> dict[str, str]:
        return {
            "draw_parameter": _number_text(self.draw_parameter),
            "initial_rating": _number_text(self.initial_rating),
            "k_factor": _number_text(self.k_factor),
            "logit_bound": _number_text(self.logit_bound),
            "rating_scale": _number_text(self.rating_scale),
            "side_a_advantage": _number_text(self.side_a_advantage),
        }


@dataclass(frozen=True, slots=True)
class OnlineSoftmaxConfig:
    """Fixed optimizer and numerical limits for the residual softmax model."""

    learning_rate: float = 0.08
    l2_regularization: float = 0.002
    logit_bound: float = 30.0
    parameter_bound: float = 40.0
    maximum_raw_abs: float = 1e12
    maximum_standardized_abs: float = 8.0
    minimum_variance: float = 1e-8

    def __post_init__(self) -> None:
        for name in (
            "learning_rate",
            "l2_regularization",
            "logit_bound",
            "parameter_bound",
            "maximum_raw_abs",
            "maximum_standardized_abs",
            "minimum_variance",
        ):
            object.__setattr__(self, name, require_finite(getattr(self, name), name))
        if self.learning_rate <= 0.0:
            raise DomainValidationError("learning_rate must be positive")
        if self.l2_regularization < 0.0:
            raise DomainValidationError("l2_regularization cannot be negative")
        if self.learning_rate * self.l2_regularization > 1.0:
            raise DomainValidationError("learning_rate * l2_regularization cannot exceed one")
        for name in (
            "logit_bound",
            "parameter_bound",
            "maximum_raw_abs",
            "maximum_standardized_abs",
            "minimum_variance",
        ):
            if getattr(self, name) <= 0.0:
                raise DomainValidationError(f"{name} must be positive")

    def parameters(self) -> dict[str, str]:
        return {
            "l2_regularization": _number_text(self.l2_regularization),
            "learning_rate": _number_text(self.learning_rate),
            "logit_bound": _number_text(self.logit_bound),
            "maximum_raw_abs": _number_text(self.maximum_raw_abs),
            "maximum_standardized_abs": _number_text(self.maximum_standardized_abs),
            "minimum_variance": _number_text(self.minimum_variance),
            "parameter_bound": _number_text(self.parameter_bound),
            "standardization": "running_sample_variance_prior_observed_rows_only",
            "update": "forecast_probability_residual_batch_by_observed_at",
        }


@dataclass(frozen=True, slots=True)
class WalkForwardComparisonConfig:
    feature_specs: tuple[NumericFeatureSpec, ...]
    rating: RatingOnlyConfig = RatingOnlyConfig()
    online: OnlineSoftmaxConfig = OnlineSoftmaxConfig()
    calibration_bin_count: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_specs", tuple(self.feature_specs))
        if not all(isinstance(item, NumericFeatureSpec) for item in self.feature_specs):
            raise DomainValidationError("feature_specs must contain NumericFeatureSpec values")
        names = [item.name for item in self.feature_specs]
        if len(set(names)) != len(names):
            raise DomainValidationError("feature names must be unique")
        if not isinstance(self.rating, RatingOnlyConfig):
            raise DomainValidationError("rating must be RatingOnlyConfig")
        if not isinstance(self.online, OnlineSoftmaxConfig):
            raise DomainValidationError("online must be OnlineSoftmaxConfig")
        if (
            isinstance(self.calibration_bin_count, bool)
            or not isinstance(self.calibration_bin_count, int)
            or self.calibration_bin_count < 1
            or self.calibration_bin_count > 100
        ):
            raise DomainValidationError("calibration_bin_count must be an integer from 1 to 100")

    @property
    def feature_order(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.feature_specs)

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(sorted({item.family for item in self.feature_specs}))

    def parameters(self) -> dict[str, object]:
        return {
            "calibration_bin_count": self.calibration_bin_count,
            "feature_specs": [
                {"family": item.family, "name": item.name} for item in self.feature_specs
            ],
            "online": self.online.parameters(),
            "rating": self.rating.parameters(),
        }


@dataclass(frozen=True, slots=True)
class ForecastFeatureValue:
    name: str
    raw_value: float
    standardized_value: float


@dataclass(frozen=True, slots=True)
class ForecastAudit:
    config_id: str
    state_id: str
    fit_training_count: int
    fit_training_lineage_id: str
    eligible_prior_outcome_count: int
    eligible_prior_outcome_lineage_id: str
    side_a_internal_rating: float
    side_b_internal_rating: float
    active_feature_order: tuple[str, ...]
    feature_values: tuple[ForecastFeatureValue, ...]

@dataclass(frozen=True, slots=True)
class WalkForwardForecast:
    forecast_id: str
    match_id: str
    snapshot_id: str
    model_id: str
    as_of_utc: datetime
    event_start_utc: datetime
    probabilities: WdlProbabilities
    audit: ForecastAudit


@dataclass(frozen=True, slots=True)
class ComparisonCalibrationBin:
    outcome_class: Outcome
    bin_index: int
    lower_bound: float
    upper_bound: float
    count: int
    mean_probability: float | None
    empirical_frequency: float | None


@dataclass(frozen=True, slots=True)
class BlockedMetricSummary:
    block_kind: str
    block_key: str
    count: int
    mean_brier_score: float
    mean_log_loss: float


@dataclass(frozen=True, slots=True)
class CoefficientEstimate:
    outcome_class: Outcome
    term: str
    value: float
    interpretation: str = _INTERPRETATION


@dataclass(frozen=True, slots=True)
class TrainingLineageEntry:
    prefix_count: int
    match_id: str
    observed_at_utc: datetime
    outcome: Outcome
    observation_batch_id: str
    previous_lineage_id: str
    lineage_id: str


@dataclass(frozen=True, slots=True)
class ModelRunCounts:
    input_target_count: int
    forecast_count: int
    evaluated_count: int
    unresolved_count: int
    final_fit_training_count: int
    terminal_unapplied_outcome_count: int


@dataclass(frozen=True, slots=True)
class WalkForwardModelReport:
    label: str
    model_id: str
    config_id: str
    config_parameters: tuple[tuple[str, str], ...]
    active_feature_order: tuple[str, ...]
    counts: ModelRunCounts
    forecasts: tuple[WalkForwardForecast, ...]
    mean_brier_score: float | None
    mean_log_loss: float | None
    calibration_bins: tuple[ComparisonCalibrationBin, ...]
    blocked_summaries: tuple[BlockedMetricSummary, ...]
    final_coefficients: tuple[CoefficientEstimate, ...]
    interpretation: str = _INTERPRETATION


@dataclass(frozen=True, slots=True)
class DescriptiveModelDelta:
    label: str
    comparison_model_id: str
    reference_model_id: str
    mean_brier_change_vs_reference: float | None
    mean_log_loss_change_vs_reference: float | None
    interpretation: str = _INTERPRETATION
    claim_status: str = _NO_CLAIM


@dataclass(frozen=True, slots=True)
class ProbabilityComparisonReport:
    report_id: str
    config_id: str
    rating_baseline: WalkForwardModelReport
    enriched: WalkForwardModelReport
    feature_family_ablations: tuple[WalkForwardModelReport, ...]
    comparisons: tuple[DescriptiveModelDelta, ...]
    training_lineage: tuple[TrainingLineageEntry, ...]
    claim_status: str = _NO_CLAIM


@dataclass(frozen=True, slots=True)
class _PreparedRow:
    target: ChronologicalMatchTarget
    snapshot: PregameNumericSnapshot


@dataclass(frozen=True, slots=True)
class _PendingExample:
    match_id: str
    observed_at_utc: datetime
    outcome: Outcome
    side_a_competitor_id: str
    side_b_competitor_id: str
    raw_values: tuple[float, ...]
    standardized_values: tuple[float, ...]
    forecast_probabilities: WdlProbabilities
    rating_probabilities: WdlProbabilities


@dataclass(frozen=True, slots=True)
class _TrainingLineageIndex:
    entries: tuple[TrainingLineageEntry, ...]
    prefix_ids: tuple[str, ...]

    def id_for_count(self, count: int) -> str:
        if isinstance(count, bool) or not isinstance(count, int):
            raise DomainValidationError("training lineage count must be an integer")
        if count < 0 or count >= len(self.prefix_ids):
            raise DomainValidationError("training lineage count is outside the exact lineage")
        return self.prefix_ids[count]

    def require_next_batch(
        self, current_count: int, examples: tuple[_PendingExample, ...]
    ) -> None:
        ordered = tuple(sorted(examples, key=lambda item: item.match_id))
        expected = self.entries[current_count : current_count + len(ordered)]
        actual_identity = tuple(
            (item.match_id, item.observed_at_utc, item.outcome) for item in ordered
        )
        expected_identity = tuple(
            (item.match_id, item.observed_at_utc, item.outcome) for item in expected
        )
        if actual_identity != expected_identity:
            raise DomainValidationError("model update diverged from exact training lineage")


class _RunningStandardizer:
    def __init__(self, feature_count: int, config: OnlineSoftmaxConfig) -> None:
        self.count = 0
        self.means = [0.0] * feature_count
        self.m2 = [0.0] * feature_count
        self.config = config

    def transform(self, raw_values: tuple[float, ...]) -> tuple[float, ...]:
        if len(raw_values) != len(self.means):
            raise DomainValidationError("feature vector length does not match standardizer")
        if self.count < 2:
            return (0.0,) * len(raw_values)
        result: list[float] = []
        for index, value in enumerate(raw_values):
            variance = max(
                self.m2[index] / (self.count - 1), self.config.minimum_variance
            )
            standardized = (value - self.means[index]) / math.sqrt(variance)
            result.append(
                _clip(
                    standardized,
                    -self.config.maximum_standardized_abs,
                    self.config.maximum_standardized_abs,
                )
            )
        return tuple(result)

    def update_batch(self, raw_rows: Iterable[tuple[float, ...]]) -> None:
        for values in raw_rows:
            if len(values) != len(self.means):
                raise DomainValidationError("feature vector length does not match standardizer")
            self.count += 1
            for index, value in enumerate(values):
                delta = value - self.means[index]
                self.means[index] += delta / self.count
                delta_after = value - self.means[index]
                self.m2[index] += delta * delta_after

    def identity_payload(self) -> dict[str, object]:
        return {
            "count": self.count,
            "m2": [_number_text(value) for value in self.m2],
            "means": [_number_text(value) for value in self.means],
        }


def _rating_probabilities(
    rating_a: float, rating_b: float, config: RatingOnlyConfig
) -> WdlProbabilities:
    rating_a = require_finite(rating_a, "side_a_rating")
    rating_b = require_finite(rating_b, "side_b_rating")
    difference = rating_a - rating_b + config.side_a_advantage
    x = math.log(10.0) * difference / (2.0 * config.rating_scale)
    logits = (
        _clip(x, -config.logit_bound, config.logit_bound),
        _clip(
            math.log(2.0 * config.draw_parameter),
            -config.logit_bound,
            config.logit_bound,
        ),
        _clip(-x, -config.logit_bound, config.logit_bound),
    )
    return _probabilities_from_logits(logits)


def _probabilities_from_logits(logits: tuple[float, float, float]) -> WdlProbabilities:
    maximum = max(logits)
    weights = tuple(math.exp(value - maximum) for value in logits)
    denominator = sum(weights)
    return WdlProbabilities(*(value / denominator for value in weights))


class _InternalRatingState:
    """Delayed-label Davidson-Elo state with simultaneous observation batches."""

    def __init__(self, config: RatingOnlyConfig) -> None:
        self.config = config
        self.ratings: dict[str, float] = {}
        self.trained_match_ids: set[str] = set()
        self.training_count = 0
        self._state_id = semantic_id(
            "internal-rating-state-root-v2", {"rating": config.parameters()}
        )

    def rating(self, competitor_id: str) -> float:
        return self.ratings.get(competitor_id, self.config.initial_rating)

    @property
    def state_id(self) -> str:
        return self._state_id

    def update_batch(self, examples: tuple[_PendingExample, ...]) -> None:
        if not examples:
            return
        ordered = tuple(sorted(examples, key=lambda item: item.match_id))
        duplicate = self.trained_match_ids.intersection(item.match_id for item in ordered)
        if duplicate:
            raise DomainValidationError(
                f"rating state trained more than once: {sorted(duplicate)[0]}"
            )
        deltas: dict[str, float] = {}
        for example in ordered:
            actual_score = {
                Outcome.SIDE_A_WIN: 1.0,
                Outcome.DRAW: 0.5,
                Outcome.SIDE_B_WIN: 0.0,
            }[example.outcome]
            expected_score = (
                example.rating_probabilities.side_a_win
                + 0.5 * example.rating_probabilities.draw
            )
            adjustment = self.config.k_factor * (actual_score - expected_score)
            deltas[example.side_a_competitor_id] = (
                deltas.get(example.side_a_competitor_id, 0.0) + adjustment
            )
            deltas[example.side_b_competitor_id] = (
                deltas.get(example.side_b_competitor_id, 0.0) - adjustment
            )
        updated_ratings: list[dict[str, str]] = []
        for competitor_id in sorted(deltas):
            new_rating = self.rating(competitor_id) + deltas[competitor_id]
            self.ratings[competitor_id] = new_rating
            updated_ratings.append(
                {
                    "competitor_id": competitor_id,
                    "new_rating": _number_text(new_rating),
                }
            )
        self._state_id = semantic_id(
            "internal-rating-state-step-v2",
            {
                "batch": [
                    {
                        "match_id": item.match_id,
                        "outcome": item.outcome.value,
                        "rating_probabilities": [
                            _number_text(value)
                            for value in item.rating_probabilities.ordered()
                        ],
                    }
                    for item in ordered
                ],
                "previous_state_id": self._state_id,
                "updated_ratings": updated_ratings,
            },
        )
        self.trained_match_ids.update(item.match_id for item in ordered)
        self.training_count += len(ordered)


class _OnlineResidualSoftmax:
    def __init__(
        self,
        *,
        feature_specs: tuple[NumericFeatureSpec, ...],
        rating_config: RatingOnlyConfig,
        online_config: OnlineSoftmaxConfig,
        label: str,
    ) -> None:
        self.feature_specs = feature_specs
        self.rating_config = rating_config
        self.online_config = online_config
        self.label = label
        self.standardizer = _RunningStandardizer(len(feature_specs), online_config)
        self.biases = [0.0, 0.0, 0.0]
        self.weights = [[0.0] * len(feature_specs) for _ in _OUTCOMES]
        self.trained_match_ids: set[str] = set()
        self.training_count = 0
        parameters = {
            "active_features": [
                {"family": item.family, "name": item.name} for item in feature_specs
            ],
            "family": "online_residual_multinomial_softmax_v1",
            "online": online_config.parameters(),
            "rating_offset": rating_config.parameters(),
        }
        self.config_id = semantic_id("walk-forward-model-config-v1", parameters)
        self.model_id = semantic_id(
            "walk-forward-model-v1", {"config_id": self.config_id, "label": label}
        )
        self.config_parameters = _flatten_parameters(parameters)

    @property
    def active_feature_order(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.feature_specs)

    def raw_vector(self, snapshot: PregameNumericSnapshot) -> tuple[float, ...]:
        return tuple(snapshot.numeric_features[item.name] for item in self.feature_specs)

    def state_id(self, training_lineage_id: str) -> str:
        return semantic_id(
            "online-softmax-state-v1",
            {
                "biases": [_number_text(value) for value in self.biases],
                "config_id": self.config_id,
                "standardizer": self.standardizer.identity_payload(),
                "training_count": self.training_count,
                "training_lineage_id": training_lineage_id,
                "weights": [
                    [_number_text(value) for value in outcome_weights]
                    for outcome_weights in self.weights
                ],
            },
        )

    def predict(
        self,
        snapshot: PregameNumericSnapshot,
        rating_probabilities: WdlProbabilities,
    ) -> tuple[WdlProbabilities, tuple[float, ...], tuple[float, ...]]:
        raw = self.raw_vector(snapshot)
        standardized = self.standardizer.transform(raw)
        logits: list[float] = []
        for outcome_index, base_probability in enumerate(rating_probabilities.ordered()):
            residual = self.biases[outcome_index] + sum(
                weight * value
                for weight, value in zip(
                    self.weights[outcome_index], standardized, strict=True
                )
            )
            logits.append(
                _clip(
                    math.log(max(_LOG_LOSS_FLOOR, base_probability)) + residual,
                    -self.online_config.logit_bound,
                    self.online_config.logit_bound,
                )
            )
        return _probabilities_from_logits(tuple(logits)), raw, standardized  # type: ignore[arg-type]

    def update_batch(self, examples: tuple[_PendingExample, ...]) -> None:
        if not examples:
            return
        ordered = tuple(sorted(examples, key=lambda item: item.match_id))
        duplicate = self.trained_match_ids.intersection(item.match_id for item in ordered)
        if duplicate:
            raise DomainValidationError(f"match trained more than once: {sorted(duplicate)[0]}")
        count = len(ordered)
        gradients_bias = [0.0, 0.0, 0.0]
        gradients_weight = [[0.0] * len(self.feature_specs) for _ in _OUTCOMES]
        for example in ordered:
            actual_index = _OUTCOMES.index(example.outcome)
            for outcome_index, probability in enumerate(
                example.forecast_probabilities.ordered()
            ):
                residual = probability - (1.0 if outcome_index == actual_index else 0.0)
                gradients_bias[outcome_index] += residual / count
                for feature_index, value in enumerate(example.standardized_values):
                    gradients_weight[outcome_index][feature_index] += residual * value / count
        learning_rate = self.online_config.learning_rate
        decay = 1.0 - learning_rate * self.online_config.l2_regularization
        bound = self.online_config.parameter_bound
        for outcome_index in range(3):
            self.biases[outcome_index] = _clip(
                self.biases[outcome_index] - learning_rate * gradients_bias[outcome_index],
                -bound,
                bound,
            )
            for feature_index in range(len(self.feature_specs)):
                self.weights[outcome_index][feature_index] = _clip(
                    decay * self.weights[outcome_index][feature_index]
                    - learning_rate * gradients_weight[outcome_index][feature_index],
                    -bound,
                    bound,
                )
        self.standardizer.update_batch(item.raw_values for item in ordered)
        self.trained_match_ids.update(item.match_id for item in ordered)
        self.training_count += len(ordered)

    def coefficients(self) -> tuple[CoefficientEstimate, ...]:
        result: list[CoefficientEstimate] = []
        for outcome_index, outcome in enumerate(_OUTCOMES):
            result.append(CoefficientEstimate(outcome, "intercept", self.biases[outcome_index]))
            for spec, value in zip(
                self.feature_specs, self.weights[outcome_index], strict=True
            ):
                result.append(CoefficientEstimate(outcome, spec.name, value))
        return tuple(result)


def _flatten_parameters(value: Mapping[str, object], prefix: str = "") -> tuple[tuple[str, str], ...]:
    flattened: list[tuple[str, str]] = []
    for key in sorted(value):
        item = value[key]
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(item, Mapping):
            flattened.extend(_flatten_parameters(item, path))
        elif isinstance(item, list):
            for index, member in enumerate(item):
                if isinstance(member, Mapping):
                    flattened.extend(_flatten_parameters(member, f"{path}[{index}]"))
                else:
                    flattened.append((f"{path}[{index}]", str(member)))
        else:
            flattened.append((path, str(item)))
    return tuple(flattened)


def _validate_and_prepare(
    targets: Iterable[ChronologicalMatchTarget],
    snapshots: Iterable[PregameNumericSnapshot],
    config: WalkForwardComparisonConfig,
) -> tuple[tuple[_PreparedRow, ...], int]:
    target_items = tuple(targets)
    snapshot_items = tuple(snapshots)
    target_by_id: dict[str, ChronologicalMatchTarget] = {}
    for target in target_items:
        if not isinstance(target, ChronologicalMatchTarget):
            raise DomainValidationError("targets must contain ChronologicalMatchTarget values")
        if target.match_id in target_by_id:
            raise DomainValidationError(f"duplicate or conflicting target match_id: {target.match_id}")
        target_by_id[target.match_id] = target
    snapshot_by_match: dict[str, PregameNumericSnapshot] = {}
    snapshot_ids: set[str] = set()
    expected_features = set(config.feature_order)
    for snapshot in snapshot_items:
        if not isinstance(snapshot, PregameNumericSnapshot):
            raise DomainValidationError("snapshots must contain PregameNumericSnapshot values")
        if snapshot.snapshot_id in snapshot_ids:
            raise DomainValidationError(f"duplicate snapshot_id: {snapshot.snapshot_id}")
        snapshot_ids.add(snapshot.snapshot_id)
        if snapshot.match_id in snapshot_by_match:
            raise DomainValidationError(
                f"duplicate or conflicting snapshot for match_id: {snapshot.match_id}"
            )
        if snapshot.match_id not in target_by_id:
            raise DomainValidationError(f"snapshot has no target: {snapshot.match_id}")
        actual_features = set(snapshot.numeric_features)
        missing = sorted(expected_features - actual_features)
        unknown = sorted(actual_features - expected_features)
        if missing or unknown:
            details: list[str] = []
            if missing:
                details.append(f"missing={missing}")
            if unknown:
                details.append(f"unknown={unknown}")
            raise DomainValidationError(
                f"snapshot feature contract mismatch for {snapshot.match_id}: "
                + ", ".join(details)
            )
        for feature_name, value in snapshot.numeric_features.items():
            if abs(value) > config.online.maximum_raw_abs:
                raise DomainValidationError(
                    f"snapshot feature exceeds maximum_raw_abs for {snapshot.match_id}: "
                    f"{feature_name}"
                )
        snapshot_by_match[snapshot.match_id] = snapshot
    missing_snapshot_ids = sorted(set(target_by_id) - set(snapshot_by_match))
    if missing_snapshot_ids:
        raise DomainValidationError(
            "every target requires exactly one pregame snapshot; missing for: "
            + ", ".join(missing_snapshot_ids)
        )
    prepared: list[_PreparedRow] = []
    for target in target_items:
        snapshot = snapshot_by_match[target.match_id]
        if snapshot.event_start_utc != target.event_start_utc:
            raise DomainValidationError(
                f"target and snapshot event_start_utc differ for {target.match_id}"
            )
        prepared.append(_PreparedRow(target, snapshot))
    prepared.sort(key=lambda row: (row.target.event_start_utc, row.target.match_id))
    return tuple(prepared), len(target_items)


def _forecast_identity(
    *,
    row: _PreparedRow,
    model_id: str,
    probabilities: WdlProbabilities,
    audit: ForecastAudit,
) -> str:
    return semantic_id(
        "walk-forward-forecast-v1",
        {
            "audit": {
                "active_feature_order": audit.active_feature_order,
                "config_id": audit.config_id,
                "eligible_prior_outcome_count": audit.eligible_prior_outcome_count,
                "eligible_prior_outcome_lineage_id": (
                    audit.eligible_prior_outcome_lineage_id
                ),
                "side_a_internal_rating": _number_text(audit.side_a_internal_rating),
                "side_b_internal_rating": _number_text(audit.side_b_internal_rating),
                "feature_values": [
                    {
                        "name": item.name,
                        "raw": _number_text(item.raw_value),
                        "standardized": _number_text(item.standardized_value),
                    }
                    for item in audit.feature_values
                ],
                "fit_training_count": audit.fit_training_count,
                "fit_training_lineage_id": audit.fit_training_lineage_id,
                "state_id": audit.state_id,
            },
            "as_of_utc": utc_text(row.snapshot.as_of_utc),
            "event_start_utc": utc_text(row.target.event_start_utc),
            "match_id": row.target.match_id,
            "model_id": model_id,
            "side_a_competitor_id": row.target.side_a_competitor_id,
            "side_b_competitor_id": row.target.side_b_competitor_id,
            "probabilities": [_number_text(value) for value in probabilities.ordered()],
            "snapshot_id": row.snapshot.snapshot_id,
        },
    )


def _rating_report(
    rows: tuple[_PreparedRow, ...],
    input_count: int,
    config: WalkForwardComparisonConfig,
    lineage: _TrainingLineageIndex,
) -> WalkForwardModelReport:
    parameters = {
        "family": "fixed_rating_only_davidson_v1",
        "rating": config.rating.parameters(),
    }
    config_id = semantic_id("walk-forward-model-config-v1", parameters)
    model_id = semantic_id(
        "walk-forward-model-v1", {"config_id": config_id, "label": "rating_only"}
    )
    rating_state = _InternalRatingState(config.rating)
    forecasts: list[WalkForwardForecast] = []
    pending: list[tuple[datetime, str, _PendingExample]] = []
    for event_time, group in _event_groups(rows):
        eligible: list[_PendingExample] = []
        while pending and pending[0][0] < event_time:
            eligible.append(heapq.heappop(pending)[2])
        for _, observation_block in _observation_groups(eligible):
            lineage.require_next_batch(rating_state.training_count, observation_block)
            rating_state.update_batch(observation_block)
        lineage_id = lineage.id_for_count(rating_state.training_count)
        for row in group:
            rating_a = rating_state.rating(row.target.side_a_competitor_id)
            rating_b = rating_state.rating(row.target.side_b_competitor_id)
            probabilities = _rating_probabilities(rating_a, rating_b, config.rating)
            audit = ForecastAudit(
                config_id=config_id,
                state_id=rating_state.state_id,
                fit_training_count=rating_state.training_count,
                fit_training_lineage_id=lineage_id,
                eligible_prior_outcome_count=rating_state.training_count,
                eligible_prior_outcome_lineage_id=lineage_id,
                side_a_internal_rating=rating_a,
                side_b_internal_rating=rating_b,
                active_feature_order=(),
                feature_values=(),
            )
            forecasts.append(
                WalkForwardForecast(
                    forecast_id=_forecast_identity(
                        row=row,
                        model_id=model_id,
                        probabilities=probabilities,
                        audit=audit,
                    ),
                    match_id=row.target.match_id,
                    snapshot_id=row.snapshot.snapshot_id,
                    model_id=model_id,
                    as_of_utc=row.snapshot.as_of_utc,
                    event_start_utc=row.target.event_start_utc,
                    probabilities=probabilities,
                    audit=audit,
                )
            )
            if row.target.outcome is not None and row.target.observed_at_utc is not None:
                example = _PendingExample(
                    match_id=row.target.match_id,
                    observed_at_utc=row.target.observed_at_utc,
                    outcome=row.target.outcome,
                    side_a_competitor_id=row.target.side_a_competitor_id,
                    side_b_competitor_id=row.target.side_b_competitor_id,
                    raw_values=(),
                    standardized_values=(),
                    forecast_probabilities=probabilities,
                    rating_probabilities=probabilities,
                )
                heapq.heappush(
                    pending, (example.observed_at_utc, example.match_id, example)
                )
    if rating_state.training_count != len(lineage.entries):
        raise DomainValidationError("rating model did not consume the exact training lineage")
    return _assemble_report(
        label="rating_only",
        model_id=model_id,
        config_id=config_id,
        config_parameters=_flatten_parameters(parameters),
        feature_order=(),
        forecasts=tuple(forecasts),
        rows=rows,
        input_count=input_count,
        final_fit_count=rating_state.training_count,
        terminal_unapplied=len(pending),
        coefficients=(),
        bin_count=config.calibration_bin_count,
    )


def _online_report(
    rows: tuple[_PreparedRow, ...],
    input_count: int,
    config: WalkForwardComparisonConfig,
    lineage: _TrainingLineageIndex,
    *,
    active_specs: tuple[NumericFeatureSpec, ...],
    label: str,
) -> WalkForwardModelReport:
    model = _OnlineResidualSoftmax(
        feature_specs=active_specs,
        rating_config=config.rating,
        online_config=config.online,
        label=label,
    )
    forecasts: list[WalkForwardForecast] = []
    pending: list[tuple[datetime, str, _PendingExample]] = []
    rating_state = _InternalRatingState(config.rating)
    for event_time, group in _event_groups(rows):
        eligible: list[_PendingExample] = []
        while pending and pending[0][0] < event_time:
            eligible.append(heapq.heappop(pending)[2])
        for _, observation_block in _observation_groups(eligible):
            lineage.require_next_batch(model.training_count, observation_block)
            model.update_batch(observation_block)
            rating_state.update_batch(observation_block)
        if model.training_count != rating_state.training_count:
            raise DomainValidationError("rating and enriched training lineages diverged")
        lineage_id = lineage.id_for_count(model.training_count)
        for row in group:
            rating_a = rating_state.rating(row.target.side_a_competitor_id)
            rating_b = rating_state.rating(row.target.side_b_competitor_id)
            rating_probabilities = _rating_probabilities(rating_a, rating_b, config.rating)
            probabilities, raw_values, standardized = model.predict(
                row.snapshot, rating_probabilities
            )
            feature_values = tuple(
                ForecastFeatureValue(spec.name, raw, scaled)
                for spec, raw, scaled in zip(
                    active_specs, raw_values, standardized, strict=True
                )
            )
            combined_state_id = semantic_id(
                "enriched-walk-forward-state-v1",
                {
                    "internal_rating_state_id": rating_state.state_id,
                    "residual_model_state_id": model.state_id(lineage_id),
                },
            )
            audit = ForecastAudit(
                config_id=model.config_id,
                state_id=combined_state_id,
                fit_training_count=model.training_count,
                fit_training_lineage_id=lineage_id,
                eligible_prior_outcome_count=model.training_count,
                eligible_prior_outcome_lineage_id=lineage_id,
                side_a_internal_rating=rating_a,
                side_b_internal_rating=rating_b,
                active_feature_order=model.active_feature_order,
                feature_values=feature_values,
            )
            forecast = WalkForwardForecast(
                forecast_id=_forecast_identity(
                    row=row,
                    model_id=model.model_id,
                    probabilities=probabilities,
                    audit=audit,
                ),
                match_id=row.target.match_id,
                snapshot_id=row.snapshot.snapshot_id,
                model_id=model.model_id,
                as_of_utc=row.snapshot.as_of_utc,
                event_start_utc=row.target.event_start_utc,
                probabilities=probabilities,
                audit=audit,
            )
            forecasts.append(forecast)
            if row.target.outcome is not None and row.target.observed_at_utc is not None:
                example = _PendingExample(
                    match_id=row.target.match_id,
                    observed_at_utc=row.target.observed_at_utc,
                    outcome=row.target.outcome,
                    side_a_competitor_id=row.target.side_a_competitor_id,
                    side_b_competitor_id=row.target.side_b_competitor_id,
                    raw_values=raw_values,
                    standardized_values=standardized,
                    forecast_probabilities=probabilities,
                    rating_probabilities=rating_probabilities,
                )
                heapq.heappush(
                    pending, (example.observed_at_utc, example.match_id, example)
                )
    if model.training_count != len(lineage.entries):
        raise DomainValidationError("enriched model did not consume the exact training lineage")
    return _assemble_report(
        label=label,
        model_id=model.model_id,
        config_id=model.config_id,
        config_parameters=model.config_parameters,
        feature_order=model.active_feature_order,
        forecasts=tuple(forecasts),
        rows=rows,
        input_count=input_count,
        final_fit_count=model.training_count,
        terminal_unapplied=len(pending),
        coefficients=model.coefficients(),
        bin_count=config.calibration_bin_count,
    )


def _event_groups(
    rows: tuple[_PreparedRow, ...],
) -> tuple[tuple[datetime, tuple[_PreparedRow, ...]], ...]:
    result: list[tuple[datetime, tuple[_PreparedRow, ...]]] = []
    index = 0
    while index < len(rows):
        event_time = rows[index].target.event_start_utc
        end = index + 1
        while end < len(rows) and rows[end].target.event_start_utc == event_time:
            end += 1
        result.append((event_time, rows[index:end]))
        index = end
    return tuple(result)


def _build_training_lineage(rows: tuple[_PreparedRow, ...]) -> _TrainingLineageIndex:
    entries: list[TrainingLineageEntry] = []
    prefix_ids = [_EMPTY_TRAINING_LINEAGE_ID]
    pending: list[tuple[datetime, str, _PreparedRow]] = []
    for event_time, group in _event_groups(rows):
        eligible: list[_PreparedRow] = []
        while pending and pending[0][0] < event_time:
            eligible.append(heapq.heappop(pending)[2])
        index = 0
        while index < len(eligible):
            observed_at = eligible[index].target.observed_at_utc
            if observed_at is None:
                raise DomainValidationError("resolved lineage row lacks observation time")
            end = index + 1
            while end < len(eligible) and eligible[end].target.observed_at_utc == observed_at:
                end += 1
            observation_block = eligible[index:end]
            batch_id = semantic_id(
                "training-observation-batch-v1",
                {
                    "match_ids": [row.target.match_id for row in observation_block],
                    "observed_at_utc": utc_text(observed_at),
                },
            )
            for row in observation_block:
                outcome = row.target.outcome
                if outcome is None:
                    raise DomainValidationError("resolved lineage row lacks outcome")
                previous = prefix_ids[-1]
                lineage_id = semantic_id(
                    "training-lineage-step-v1",
                    {
                        "match_id": row.target.match_id,
                        "observation_batch_id": batch_id,
                        "observed_at_utc": utc_text(observed_at),
                        "outcome": outcome.value,
                        "prefix_count": len(entries) + 1,
                        "previous_lineage_id": previous,
                    },
                )
                entries.append(
                    TrainingLineageEntry(
                        prefix_count=len(entries) + 1,
                        match_id=row.target.match_id,
                        observed_at_utc=observed_at,
                        outcome=outcome,
                        observation_batch_id=batch_id,
                        previous_lineage_id=previous,
                        lineage_id=lineage_id,
                    )
                )
                prefix_ids.append(lineage_id)
            index = end
        for row in group:
            if row.target.outcome is not None and row.target.observed_at_utc is not None:
                heapq.heappush(
                    pending,
                    (row.target.observed_at_utc, row.target.match_id, row),
                )
    return _TrainingLineageIndex(tuple(entries), tuple(prefix_ids))


def _observation_groups(
    examples: Iterable[_PendingExample],
) -> tuple[tuple[datetime, tuple[_PendingExample, ...]], ...]:
    ordered = sorted(examples, key=lambda item: (item.observed_at_utc, item.match_id))
    result: list[tuple[datetime, tuple[_PendingExample, ...]]] = []
    index = 0
    while index < len(ordered):
        observed_at = ordered[index].observed_at_utc
        end = index + 1
        while end < len(ordered) and ordered[end].observed_at_utc == observed_at:
            end += 1
        result.append((observed_at, tuple(ordered[index:end])))
        index = end
    return tuple(result)


def _score(
    probabilities: WdlProbabilities, outcome: Outcome
) -> tuple[float, float]:
    values = probabilities.ordered()
    actual_index = _OUTCOMES.index(outcome)
    brier = sum(
        (value - (1.0 if index == actual_index else 0.0)) ** 2
        for index, value in enumerate(values)
    )
    return brier, -math.log(max(_LOG_LOSS_FLOOR, values[actual_index]))


def _assemble_report(
    *,
    label: str,
    model_id: str,
    config_id: str,
    config_parameters: tuple[tuple[str, str], ...],
    feature_order: tuple[str, ...],
    forecasts: tuple[WalkForwardForecast, ...],
    rows: tuple[_PreparedRow, ...],
    input_count: int,
    final_fit_count: int,
    terminal_unapplied: int,
    coefficients: tuple[CoefficientEstimate, ...],
    bin_count: int,
) -> WalkForwardModelReport:
    row_by_match = {row.target.match_id: row for row in rows}
    scored: list[tuple[WalkForwardForecast, ChronologicalMatchTarget, float, float]] = []
    unresolved_count = 0
    for forecast in forecasts:
        target = row_by_match[forecast.match_id].target
        if target.outcome is None:
            unresolved_count += 1
            continue
        brier, log_loss = _score(forecast.probabilities, target.outcome)
        scored.append((forecast, target, brier, log_loss))
    calibration: list[ComparisonCalibrationBin] = []
    for outcome_class in _OUTCOMES:
        for bin_index in range(bin_count):
            members: list[tuple[float, float]] = []
            for forecast, target, _, _ in scored:
                probability = forecast.probabilities.for_outcome(outcome_class)
                actual_bin = min(int(probability * bin_count), bin_count - 1)
                if actual_bin == bin_index:
                    members.append(
                        (probability, 1.0 if target.outcome is outcome_class else 0.0)
                    )
            member_count = len(members)
            calibration.append(
                ComparisonCalibrationBin(
                    outcome_class=outcome_class,
                    bin_index=bin_index,
                    lower_bound=bin_index / bin_count,
                    upper_bound=(bin_index + 1) / bin_count,
                    count=member_count,
                    mean_probability=(
                        sum(item[0] for item in members) / member_count
                        if member_count
                        else None
                    ),
                    empirical_frequency=(
                        sum(item[1] for item in members) / member_count
                        if member_count
                        else None
                    ),
                )
            )
    blocked: list[BlockedMetricSummary] = []
    block_members: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for forecast, target, brier, log_loss in scored:
        day = forecast.event_start_utc.date().isoformat()
        block_members.setdefault(("utc_day", day), []).append((brier, log_loss))
        if target.session_id is not None:
            block_members.setdefault(("session", target.session_id), []).append(
                (brier, log_loss)
            )
    for (kind, key), members in sorted(block_members.items()):
        blocked.append(
            BlockedMetricSummary(
                block_kind=kind,
                block_key=key,
                count=len(members),
                mean_brier_score=sum(item[0] for item in members) / len(members),
                mean_log_loss=sum(item[1] for item in members) / len(members),
            )
        )
    evaluated_count = len(scored)
    counts = ModelRunCounts(
        input_target_count=input_count,
        forecast_count=len(forecasts),
        evaluated_count=evaluated_count,
        unresolved_count=unresolved_count,
        final_fit_training_count=final_fit_count,
        terminal_unapplied_outcome_count=terminal_unapplied,
    )
    return WalkForwardModelReport(
        label=label,
        model_id=model_id,
        config_id=config_id,
        config_parameters=config_parameters,
        active_feature_order=feature_order,
        counts=counts,
        forecasts=forecasts,
        mean_brier_score=(
            sum(item[2] for item in scored) / evaluated_count if evaluated_count else None
        ),
        mean_log_loss=(
            sum(item[3] for item in scored) / evaluated_count if evaluated_count else None
        ),
        calibration_bins=tuple(calibration),
        blocked_summaries=tuple(blocked),
        final_coefficients=coefficients,
    )


def _delta(
    label: str,
    comparison: WalkForwardModelReport,
    reference: WalkForwardModelReport,
) -> DescriptiveModelDelta:
    brier = (
        comparison.mean_brier_score - reference.mean_brier_score
        if comparison.mean_brier_score is not None
        and reference.mean_brier_score is not None
        else None
    )
    log_loss = (
        comparison.mean_log_loss - reference.mean_log_loss
        if comparison.mean_log_loss is not None
        and reference.mean_log_loss is not None
        else None
    )
    return DescriptiveModelDelta(
        label=label,
        comparison_model_id=comparison.model_id,
        reference_model_id=reference.model_id,
        mean_brier_change_vs_reference=brier,
        mean_log_loss_change_vs_reference=log_loss,
    )


def compare_walk_forward_models(
    targets: Iterable[ChronologicalMatchTarget],
    snapshots: Iterable[PregameNumericSnapshot],
    config: WalkForwardComparisonConfig,
) -> ProbabilityComparisonReport:
    """Forecast all matches chronologically, then compare fixed model variants.

    An outcome is eligible for training only when ``observed_at_utc`` is
    strictly earlier than the next event time.  Equal event times are forecast
    as one block, and equal observation times are updated as one batch.
    """

    if not isinstance(config, WalkForwardComparisonConfig):
        raise DomainValidationError("config must be WalkForwardComparisonConfig")
    rows, input_count = _validate_and_prepare(targets, snapshots, config)
    lineage = _build_training_lineage(rows)
    config_id = semantic_id("walk-forward-comparison-config-v1", config.parameters())
    baseline = _rating_report(rows, input_count, config, lineage)
    enriched = _online_report(
        rows,
        input_count,
        config,
        lineage,
        active_specs=config.feature_specs,
        label="enriched_all_features",
    )
    ablations: list[WalkForwardModelReport] = []
    for family in config.families:
        active = tuple(item for item in config.feature_specs if item.family != family)
        ablations.append(
            _online_report(
                rows,
                input_count,
                config,
                lineage,
                active_specs=active,
                label=f"ablation_without:{family}",
            )
        )
    comparisons = [_delta("enriched_vs_rating_only", enriched, baseline)]
    comparisons.extend(
        _delta(f"{report.label}_vs_enriched", report, enriched) for report in ablations
    )
    report_id = semantic_id(
        "walk-forward-comparison-report-v1",
        {
            "comparison_model_ids": [item.comparison_model_id for item in comparisons],
            "config_id": config_id,
            "forecast_ids": {
                report.label: [item.forecast_id for item in report.forecasts]
                for report in (baseline, enriched, *ablations)
            },
            "reference_model_ids": [item.reference_model_id for item in comparisons],
            "inputs": [
                {
                    "snapshot": {
                        "as_of_utc": utc_text(row.snapshot.as_of_utc),
                        "event_start_utc": utc_text(row.snapshot.event_start_utc),
                        "match_id": row.snapshot.match_id,
                        "numeric_features": {
                            key: _number_text(value)
                            for key, value in row.snapshot.numeric_features.items()
                        },
                        "snapshot_id": row.snapshot.snapshot_id,
                    },
                    "target": {
                        "event_start_utc": utc_text(row.target.event_start_utc),
                        "match_id": row.target.match_id,
                        "observed_at_utc": (
                            utc_text(row.target.observed_at_utc)
                            if row.target.observed_at_utc is not None
                            else None
                        ),
                        "outcome": row.target.outcome.value if row.target.outcome else None,
                        "session_id": row.target.session_id,
                        "side_a_competitor_id": row.target.side_a_competitor_id,
                        "side_b_competitor_id": row.target.side_b_competitor_id,
                    },
                }
                for row in rows
            ],
            "skipped_targets": [],
            "training_lineage_ids": [item.lineage_id for item in lineage.entries],
        },
    )
    return ProbabilityComparisonReport(
        report_id=report_id,
        config_id=config_id,
        rating_baseline=baseline,
        enriched=enriched,
        feature_family_ablations=tuple(ablations),
        comparisons=tuple(comparisons),
        training_lineage=lineage.entries,
    )


def replay_selected_walk_forward_variant(
    targets: Iterable[ChronologicalMatchTarget],
    snapshots: Iterable[PregameNumericSnapshot],
    config: WalkForwardComparisonConfig,
    *,
    selected_label: str,
) -> ProbabilityComparisonReport:
    """Replay only the rating baseline and one previously selected variant.

    This is intentionally separate from :func:`compare_walk_forward_models`.
    Holdout evaluation must not inspect alternative feature variants after the
    holdout labels are available.  ``config.feature_specs`` is therefore the
    exact frozen feature set, not a candidate vocabulary.
    """

    if not isinstance(config, WalkForwardComparisonConfig):
        raise DomainValidationError("config must be WalkForwardComparisonConfig")
    label = require_nonempty(selected_label, "selected_label")
    if label == "rating_only" or (
        not label.startswith("ablation_without:")
        and label != "enriched_all_features"
    ):
        raise DomainValidationError("selected_label is not a supported frozen variant")
    rows, input_count = _validate_and_prepare(targets, snapshots, config)
    lineage = _build_training_lineage(rows)
    baseline = _rating_report(rows, input_count, config, lineage)
    selected = _online_report(
        rows,
        input_count,
        config,
        lineage,
        active_specs=config.feature_specs,
        label=label,
    )
    delta = _delta("selected_vs_rating_only", selected, baseline)
    config_id = semantic_id(
        "selected-walk-forward-replay-config-v1",
        {
            "comparison": config.parameters(),
            "selected_label": label,
        },
    )
    report_id = semantic_id(
        "selected-walk-forward-replay-report-v1",
        {
            "baseline_forecast_ids": [item.forecast_id for item in baseline.forecasts],
            "config_id": config_id,
            "selected_forecast_ids": [item.forecast_id for item in selected.forecasts],
            "training_lineage_ids": [item.lineage_id for item in lineage.entries],
        },
    )
    return ProbabilityComparisonReport(
        report_id=report_id,
        config_id=config_id,
        rating_baseline=baseline,
        enriched=selected,
        feature_family_ablations=(),
        comparisons=(delta,),
        training_lineage=lineage.entries,
    )


__all__ = [
    "BlockedMetricSummary",
    "ChronologicalMatchTarget",
    "CoefficientEstimate",
    "ComparisonCalibrationBin",
    "DescriptiveModelDelta",
    "ForecastAudit",
    "ForecastFeatureValue",
    "ModelRunCounts",
    "NumericFeatureSpec",
    "OnlineSoftmaxConfig",
    "PregameNumericSnapshot",
    "ProbabilityComparisonReport",
    "RatingOnlyConfig",
    "TrainingLineageEntry",
    "WalkForwardComparisonConfig",
    "WalkForwardForecast",
    "WalkForwardModelReport",
    "compare_walk_forward_models",
    "replay_selected_walk_forward_variant",
]
