"""Deterministic forecast scoring and fixed-bin calibration summaries."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    ProbabilityForecast,
    ResolvedOutcome,
)


LOG_LOSS_EPSILON = 1e-15
_OUTCOMES = (Outcome.SIDE_A_WIN, Outcome.DRAW, Outcome.SIDE_B_WIN)


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    evaluation_id: str
    forecast_id: str
    match_id: str
    outcome: Outcome
    brier_score: float
    log_loss: float
    correct: bool


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    outcome_class: Outcome
    bin_index: int
    lower_bound: float
    upper_bound: float
    count: int
    mean_probability: float | None
    empirical_frequency: float | None


@dataclass(frozen=True, slots=True)
class MetricReport:
    forecast_count: int
    mean_brier_score: float | None
    mean_log_loss: float | None
    accuracy: float | None
    calibration_bins: tuple[CalibrationBin, ...]


def evaluate_forecast(
    forecast: ProbabilityForecast,
    outcome: ResolvedOutcome,
    *,
    epsilon: float = LOG_LOSS_EPSILON,
) -> EvaluationRecord:
    if forecast.match_id != outcome.match_id:
        raise DomainValidationError("forecast and outcome match IDs differ")
    if outcome.observed_at_utc < forecast.as_of_utc:
        raise DomainValidationError("outcome was observed before the forecast as_of boundary")
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 1.0:
        raise DomainValidationError("epsilon must be finite and between zero and one")
    probabilities = forecast.probabilities.ordered()
    actual_index = _OUTCOMES.index(outcome.outcome)
    brier = sum(
        (probability - (1.0 if index == actual_index else 0.0)) ** 2
        for index, probability in enumerate(probabilities)
    )
    actual_probability = probabilities[actual_index]
    log_loss = -math.log(max(epsilon, min(1.0, actual_probability)))
    predicted_index = max(range(3), key=lambda index: probabilities[index])
    identity = {
        "epsilon": format(epsilon, ".17g"),
        "forecast_id": forecast.forecast_id,
        "outcome": outcome.outcome.value,
    }
    return EvaluationRecord(
        evaluation_id=semantic_id("evaluation-v1", identity),
        forecast_id=forecast.forecast_id,
        match_id=forecast.match_id,
        outcome=outcome.outcome,
        brier_score=brier,
        log_loss=log_loss,
        correct=predicted_index == actual_index,
    )


def summarize_metrics(
    forecasts_and_outcomes: Iterable[tuple[ProbabilityForecast, ResolvedOutcome]],
    *,
    bin_count: int = 10,
) -> MetricReport:
    if isinstance(bin_count, bool) or not isinstance(bin_count, int) or bin_count < 1:
        raise DomainValidationError("bin_count must be a positive integer")
    pairs = tuple(forecasts_and_outcomes)
    evaluations = tuple(evaluate_forecast(forecast, outcome) for forecast, outcome in pairs)
    accumulator: dict[tuple[Outcome, int], list[tuple[float, float]]] = {}
    for forecast, outcome in pairs:
        for outcome_class, probability in zip(_OUTCOMES, forecast.probabilities.ordered(), strict=True):
            bin_index = min(int(probability * bin_count), bin_count - 1)
            accumulator.setdefault((outcome_class, bin_index), []).append(
                (probability, 1.0 if outcome.outcome is outcome_class else 0.0)
            )
    calibration: list[CalibrationBin] = []
    for outcome_class in _OUTCOMES:
        for bin_index in range(bin_count):
            members = accumulator.get((outcome_class, bin_index), [])
            count = len(members)
            calibration.append(
                CalibrationBin(
                    outcome_class=outcome_class,
                    bin_index=bin_index,
                    lower_bound=bin_index / bin_count,
                    upper_bound=(bin_index + 1) / bin_count,
                    count=count,
                    mean_probability=(
                        sum(probability for probability, _ in members) / count if count else None
                    ),
                    empirical_frequency=(
                        sum(actual for _, actual in members) / count if count else None
                    ),
                )
            )
    count = len(evaluations)
    return MetricReport(
        forecast_count=count,
        mean_brier_score=(sum(item.brier_score for item in evaluations) / count if count else None),
        mean_log_loss=(sum(item.log_loss for item in evaluations) / count if count else None),
        accuracy=(sum(item.correct for item in evaluations) / count if count else None),
        calibration_bins=tuple(calibration),
    )
