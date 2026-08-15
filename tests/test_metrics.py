from __future__ import annotations

from datetime import datetime, timezone
import math
import unittest

from probability_lab.domain import (
    Outcome,
    ProbabilityForecast,
    ResolvedOutcome,
    WdlProbabilities,
)
from probability_lab.metrics import LOG_LOSS_EPSILON, evaluate_forecast, summarize_metrics


NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _pair(
    identifier: str,
    probabilities: tuple[float, float, float],
    outcome: Outcome,
) -> tuple[ProbabilityForecast, ResolvedOutcome]:
    forecast = ProbabilityForecast(
        forecast_id=f"forecast:{identifier}",
        match_id=f"match:{identifier}",
        model_id="model:test",
        snapshot_id=f"snapshot:{identifier}",
        as_of_utc=NOW,
        event_start_utc=NOW,
        probabilities=WdlProbabilities(*probabilities),
        model_parameters={"test": "true"},
    )
    resolved = ResolvedOutcome(
        match_id=f"match:{identifier}",
        event_start_utc=NOW,
        observed_at_utc=NOW,
        outcome=outcome,
    )
    return forecast, resolved


class MetricTests(unittest.TestCase):
    def test_multiclass_brier_log_loss_and_accuracy(self) -> None:
        forecast, outcome = _pair("one", (0.7, 0.2, 0.1), Outcome.SIDE_A_WIN)
        evaluation = evaluate_forecast(forecast, outcome)
        self.assertAlmostEqual(evaluation.brier_score, 0.14)
        self.assertAlmostEqual(evaluation.log_loss, -math.log(0.7))
        self.assertTrue(evaluation.correct)

    def test_log_loss_is_bounded_for_zero_actual_probability(self) -> None:
        forecast, outcome = _pair("zero", (0.0, 0.5, 0.5), Outcome.SIDE_A_WIN)
        evaluation = evaluate_forecast(forecast, outcome)
        self.assertAlmostEqual(evaluation.log_loss, -math.log(LOG_LOSS_EPSILON))

    def test_fixed_bin_calibration_is_deterministic(self) -> None:
        pairs = (
            _pair("one", (0.8, 0.1, 0.1), Outcome.SIDE_A_WIN),
            _pair("two", (0.6, 0.2, 0.2), Outcome.DRAW),
        )
        report = summarize_metrics(pairs, bin_count=2)
        self.assertEqual(report.forecast_count, 2)
        side_a_high = next(
            item
            for item in report.calibration_bins
            if item.outcome_class is Outcome.SIDE_A_WIN and item.bin_index == 1
        )
        self.assertEqual(side_a_high.count, 2)
        self.assertAlmostEqual(side_a_high.mean_probability or 0.0, 0.7)
        self.assertAlmostEqual(side_a_high.empirical_frequency or 0.0, 0.5)
        self.assertEqual(len(report.calibration_bins), 6)

    def test_empty_report_is_explicit(self) -> None:
        report = summarize_metrics((), bin_count=3)
        self.assertEqual(report.forecast_count, 0)
        self.assertIsNone(report.mean_brier_score)
        self.assertIsNone(report.mean_log_loss)
        self.assertIsNone(report.accuracy)
        self.assertEqual(len(report.calibration_bins), 9)


if __name__ == "__main__":
    unittest.main()
