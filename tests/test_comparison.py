from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
import math
import unittest
from unittest.mock import patch

import probability_lab.comparison as comparison_module
from probability_lab.comparison import (
    ChronologicalMatchTarget,
    NumericFeatureSpec,
    OnlineSoftmaxConfig,
    PregameNumericSnapshot,
    WalkForwardComparisonConfig,
    compare_walk_forward_models,
)
from probability_lab.domain import DomainValidationError, Outcome


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _config() -> WalkForwardComparisonConfig:
    return WalkForwardComparisonConfig(
        feature_specs=(
            NumericFeatureSpec("prior_form_signal", "form"),
            NumericFeatureSpec("prior_error_rate", "engine_history"),
        ),
        online=OnlineSoftmaxConfig(learning_rate=0.12, l2_regularization=0.001),
        calibration_bin_count=5,
    )


def _target(
    index: int,
    outcome: Outcome | None,
    *,
    start_hours: float | None = None,
    observed_hours: float | None = None,
    session: str | None = None,
    side_a: str = "hikaru",
    side_b: str | None = None,
) -> ChronologicalMatchTarget:
    event = START + timedelta(hours=index if start_hours is None else start_hours)
    observed = (
        None
        if outcome is None
        else START
        + timedelta(
            hours=(index + 0.25 if observed_hours is None else observed_hours)
        )
    )
    return ChronologicalMatchTarget(
        match_id=f"match-{index:04d}",
        event_start_utc=event,
        side_a_competitor_id=side_a,
        side_b_competitor_id=side_b or f"opponent-{index % 7}",
        outcome=outcome,
        observed_at_utc=observed,
        session_id=session,
    )


def _snapshot(
    target: ChronologicalMatchTarget,
    *,
    form: float,
    error: float = 0.0,
    snapshot_id: str | None = None,
    extra: dict[str, float] | None = None,
) -> PregameNumericSnapshot:
    features = {"prior_form_signal": form, "prior_error_rate": error}
    if extra:
        features.update(extra)
    return PregameNumericSnapshot(
        snapshot_id=snapshot_id or f"snapshot-{target.match_id}",
        match_id=target.match_id,
        as_of_utc=target.event_start_utc,
        event_start_utc=target.event_start_utc,
        numeric_features=features,
    )


def _sequential_signal_rows(
    count: int,
) -> tuple[list[ChronologicalMatchTarget], list[PregameNumericSnapshot]]:
    targets: list[ChronologicalMatchTarget] = []
    snapshots: list[PregameNumericSnapshot] = []
    for index in range(count):
        positive = index % 2 == 0
        target = _target(
            index,
            Outcome.SIDE_A_WIN if positive else Outcome.SIDE_B_WIN,
            side_b="fixed-opponent",
        )
        targets.append(target)
        snapshots.append(_snapshot(target, form=1.0 if positive else -1.0))
    return targets, snapshots


class WalkForwardComparisonTests(unittest.TestCase):
    def test_rating_baseline_is_internal_and_updates_only_after_observation(self) -> None:
        first = _target(0, Outcome.SIDE_A_WIN, observed_hours=2.0, side_b="rival")
        overlap = _target(1, Outcome.SIDE_B_WIN, observed_hours=1.5, side_b="rival")
        later = _target(3, Outcome.DRAW, observed_hours=3.5, side_b="rival")
        report = compare_walk_forward_models(
            [later, overlap, first],
            [
                _snapshot(first, form=0.0),
                _snapshot(overlap, form=0.0),
                _snapshot(later, form=0.0),
            ],
            _config(),
        )
        baseline = report.rating_baseline.forecasts
        self.assertEqual(baseline[0].audit.fit_training_count, 0)
        self.assertEqual(baseline[1].audit.fit_training_count, 0)
        self.assertEqual(
            tuple(item.match_id for item in report.training_lineage),
            (overlap.match_id, first.match_id),
        )
        self.assertEqual(baseline[2].audit.fit_training_count, 2)
        self.assertEqual(
            baseline[2].audit.fit_training_lineage_id,
            report.training_lineage[-1].lineage_id,
        )
        self.assertNotEqual(
            baseline[0].probabilities.ordered(), baseline[2].probabilities.ordered()
        )

    def test_equal_event_and_observation_boundaries_are_batched(self) -> None:
        first = _target(0, Outcome.SIDE_A_WIN, start_hours=0, observed_hours=0)
        second = _target(1, Outcome.SIDE_B_WIN, start_hours=0, observed_hours=0)
        equal_boundary = _target(2, Outcome.DRAW, start_hours=0, observed_hours=0)
        later = _target(3, Outcome.SIDE_A_WIN, start_hours=1, observed_hours=1.2)
        rows = [first, second, equal_boundary, later]
        report = compare_walk_forward_models(
            reversed(rows),
            reversed([_snapshot(row, form=float(index)) for index, row in enumerate(rows)]),
            _config(),
        )
        same_time = report.enriched.forecasts[:3]
        self.assertTrue(all(item.audit.fit_training_count == 0 for item in same_time))
        self.assertTrue(all(item.audit.state_id == same_time[0].audit.state_id for item in same_time))
        self.assertEqual(report.enriched.forecasts[3].audit.fit_training_count, 3)

    def test_future_outcome_and_feature_mutations_do_not_change_earlier_forecasts(self) -> None:
        targets, snapshots = _sequential_signal_rows(8)
        original = compare_walk_forward_models(targets, snapshots, _config())
        changed_targets = list(targets)
        changed_targets[-1] = replace(
            changed_targets[-1], outcome=Outcome.DRAW
        )
        changed_snapshots = list(snapshots)
        changed_snapshots[-1] = _snapshot(
            changed_targets[-1], form=999.0, snapshot_id="changed-future"
        )
        mutated = compare_walk_forward_models(changed_targets, changed_snapshots, _config())
        self.assertEqual(
            [item.forecast_id for item in original.enriched.forecasts[:-1]],
            [item.forecast_id for item in mutated.enriched.forecasts[:-1]],
        )
        self.assertEqual(
            [item.probabilities for item in original.rating_baseline.forecasts],
            [item.probabilities for item in mutated.rating_baseline.forecasts],
        )
        self.assertEqual(
            original.rating_baseline.forecasts[-1].audit.state_id,
            mutated.rating_baseline.forecasts[-1].audit.state_id,
        )
        self.assertNotEqual(
            original.enriched.forecasts[-1].forecast_id,
            mutated.enriched.forecasts[-1].forecast_id,
        )

    def test_chesscom_target_postgame_rating_has_no_accepted_feature_path(self) -> None:
        self.assertEqual(
            NumericFeatureSpec("pregame_is_white", "context").name,
            "pregame_is_white",
        )
        for name in (
            "form_signal",
            "pregame_target_rating",
            "pregame_current_rating",
            "pregame_postgame_rating",
            "pregame_result_code",
            "pregame_outcome_code",
            "prior_target_rating",
            "prior_current_game_rating",
            "prior_postgame_rating",
            "prior_post_game_rating",
            "prior_result_rating",
            "prior_outcome_rating",
        ):
            with self.subTest(name=name), self.assertRaises(DomainValidationError):
                NumericFeatureSpec(name, "unsafe")
        target = _target(0, Outcome.SIDE_A_WIN)
        leaking = _snapshot(
            target,
            form=0.0,
            extra={"prior_target_postgame_rating": 3210.0},
        )
        with self.assertRaisesRegex(DomainValidationError, "unknown"):
            compare_walk_forward_models([target], [leaking], _config())

    def test_probabilities_are_normalized_and_finite_at_numeric_limits(self) -> None:
        targets, snapshots = _sequential_signal_rows(20)
        bounded = [
            _snapshot(
                target,
                form=1e12 if index % 2 else -1e12,
                error=-1e12 if index % 3 else 1e12,
            )
            for index, target in enumerate(targets)
        ]
        report = compare_walk_forward_models(targets, bounded, _config())
        for model_report in (
            report.rating_baseline,
            report.enriched,
            *report.feature_family_ablations,
        ):
            for forecast in model_report.forecasts:
                values = forecast.probabilities.ordered()
                self.assertTrue(all(math.isfinite(value) for value in values))
                self.assertTrue(all(0.0 <= value <= 1.0 for value in values))
                self.assertAlmostEqual(sum(values), 1.0)
        too_large = _snapshot(targets[0], form=1.0001e12)
        with self.assertRaisesRegex(DomainValidationError, "maximum_raw_abs"):
            compare_walk_forward_models([targets[0]], [too_large], _config())

    def test_deterministic_replay_is_independent_of_input_order(self) -> None:
        targets, snapshots = _sequential_signal_rows(40)
        first = compare_walk_forward_models(targets, snapshots, _config())
        second = compare_walk_forward_models(reversed(targets), reversed(snapshots), _config())
        self.assertEqual(first, second)
        self.assertEqual(first.report_id, second.report_id)

    def test_enriched_model_learns_strong_synthetic_signal(self) -> None:
        targets, snapshots = _sequential_signal_rows(160)
        report = compare_walk_forward_models(targets, snapshots, _config())
        self.assertIsNotNone(report.rating_baseline.mean_log_loss)
        self.assertIsNotNone(report.enriched.mean_log_loss)
        self.assertLess(
            report.enriched.mean_log_loss or math.inf,
            report.rating_baseline.mean_log_loss or 0.0,
        )
        self.assertLess(
            report.enriched.mean_brier_score or math.inf,
            report.rating_baseline.mean_brier_score or 0.0,
        )
        without_form = next(
            item
            for item in report.feature_family_ablations
            if item.label == "ablation_without:form"
        )
        self.assertGreater(
            without_form.mean_log_loss or 0.0, report.enriched.mean_log_loss or math.inf
        )
        self.assertTrue(
            all(
                item.interpretation == "predictive_association_not_causal"
                for item in report.enriched.final_coefficients
            )
        )

    def test_null_signal_report_makes_no_generalization_claim(self) -> None:
        targets: list[ChronologicalMatchTarget] = []
        snapshots: list[PregameNumericSnapshot] = []
        cycle = (Outcome.SIDE_A_WIN, Outcome.DRAW, Outcome.SIDE_B_WIN)
        for index in range(90):
            target = _target(index, cycle[index % 3], side_b="fixed-opponent")
            targets.append(target)
            snapshots.append(_snapshot(target, form=0.0, error=0.0))
        report = compare_walk_forward_models(targets, snapshots, _config())
        self.assertEqual(
            report.claim_status,
            "descriptive_only_no_generalization_or_significance_claim",
        )
        self.assertTrue(all(item.claim_status == report.claim_status for item in report.comparisons))

    def test_missing_snapshot_fails_closed_before_any_report(self) -> None:
        resolved = _target(0, Outcome.SIDE_A_WIN, session="arena-1")
        unresolved = _target(1, None, session="arena-1")
        missing = _target(2, Outcome.DRAW, session="arena-2")
        with self.assertRaisesRegex(DomainValidationError, "every target requires"):
            compare_walk_forward_models(
                [resolved, unresolved, missing],
                [_snapshot(resolved, form=1.0), _snapshot(unresolved, form=-1.0)],
                _config(),
            )

    def test_reports_counts_calibration_and_day_session_blocks(self) -> None:
        resolved = _target(0, Outcome.SIDE_A_WIN, session="arena-1")
        unresolved = _target(1, None, session="arena-1")
        report = compare_walk_forward_models(
            [resolved, unresolved],
            [_snapshot(resolved, form=1.0), _snapshot(unresolved, form=-1.0)],
            _config(),
        )
        counts = report.enriched.counts
        self.assertEqual(counts.input_target_count, 2)
        self.assertEqual(counts.forecast_count, 2)
        self.assertEqual(counts.evaluated_count, 1)
        self.assertEqual(counts.unresolved_count, 1)
        self.assertEqual(len(report.enriched.calibration_bins), 15)
        self.assertEqual(
            {(item.block_kind, item.block_key) for item in report.enriched.blocked_summaries},
            {("session", "arena-1"), ("utc_day", "2026-01-01")},
        )

    def test_forecast_audit_records_exact_state_features_and_training_ids(self) -> None:
        targets, snapshots = _sequential_signal_rows(5)
        report = compare_walk_forward_models(targets, snapshots, _config())
        last = report.enriched.forecasts[-1]
        self.assertEqual(last.audit.fit_training_count, len(targets) - 1)
        self.assertEqual(last.audit.eligible_prior_outcome_count, last.audit.fit_training_count)
        self.assertEqual(
            last.audit.fit_training_lineage_id,
            report.training_lineage[last.audit.fit_training_count - 1].lineage_id,
        )
        self.assertEqual(
            last.audit.eligible_prior_outcome_lineage_id,
            last.audit.fit_training_lineage_id,
        )
        self.assertEqual(last.audit.active_feature_order, ("prior_form_signal", "prior_error_rate"))
        self.assertEqual(tuple(item.name for item in last.audit.feature_values), last.audit.active_feature_order)
        self.assertTrue(math.isfinite(last.audit.side_a_internal_rating))
        self.assertTrue(math.isfinite(last.audit.side_b_internal_rating))
        self.assertTrue(last.audit.config_id.startswith("walk-forward-model-config-v1:"))
        self.assertTrue(last.audit.state_id.startswith("enriched-walk-forward-state-v1:"))

    def test_invalid_nan_unknown_missing_and_conflicting_inputs_fail_closed(self) -> None:
        target = _target(0, Outcome.DRAW)
        with self.assertRaisesRegex(DomainValidationError, "finite"):
            _snapshot(target, form=math.nan)
        missing = PregameNumericSnapshot(
            snapshot_id="missing-feature",
            match_id=target.match_id,
            as_of_utc=target.event_start_utc,
            event_start_utc=target.event_start_utc,
            numeric_features={"prior_form_signal": 0.0},
        )
        with self.assertRaisesRegex(DomainValidationError, "missing"):
            compare_walk_forward_models([target], [missing], _config())
        good = _snapshot(target, form=0.0)
        with self.assertRaisesRegex(DomainValidationError, "duplicate or conflicting target"):
            compare_walk_forward_models([target, replace(target, outcome=Outcome.SIDE_A_WIN)], [good], _config())
        with self.assertRaisesRegex(DomainValidationError, "conflicting snapshot"):
            compare_walk_forward_models(
                [target],
                [good, replace(good, snapshot_id="another")],
                _config(),
            )
        other_time = replace(good, event_start_utc=target.event_start_utc + timedelta(seconds=1))
        with self.assertRaisesRegex(DomainValidationError, "event_start_utc differ"):
            compare_walk_forward_models([target], [other_time], _config())

    def test_input_and_forecast_records_are_immutable(self) -> None:
        target = _target(0, Outcome.SIDE_A_WIN)
        snapshot = _snapshot(target, form=1.0)
        forecast = compare_walk_forward_models([target], [snapshot], _config()).enriched.forecasts[0]
        with self.assertRaises(FrozenInstanceError):
            forecast.match_id = "changed"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            snapshot.numeric_features["prior_form_signal"] = 2.0  # type: ignore[index]

    def test_report_identity_binds_complete_target_and_snapshot_inputs(self) -> None:
        targets, snapshots = _sequential_signal_rows(3)
        original = compare_walk_forward_models(targets, snapshots, _config())
        target_changes = (
            replace(targets[-1], outcome=Outcome.DRAW),
            replace(targets[-1], session_id="changed-session"),
            replace(targets[-1], side_b_competitor_id="changed-opponent"),
        )
        for changed in target_changes:
            mutated_targets = [*targets[:-1], changed]
            mutated = compare_walk_forward_models(mutated_targets, snapshots, _config())
            self.assertNotEqual(original.report_id, mutated.report_id)
        changed_snapshot = replace(
            snapshots[-1],
            as_of_utc=snapshots[-1].as_of_utc - timedelta(seconds=1),
        )
        mutated = compare_walk_forward_models(
            targets, [*snapshots[:-1], changed_snapshot], _config()
        )
        self.assertNotEqual(original.report_id, mutated.report_id)

    def test_training_lineage_and_semantic_work_scale_linearly(self) -> None:
        original_semantic_id = comparison_module.semantic_id

        def call_count(size: int) -> tuple[int, object]:
            targets, snapshots = _sequential_signal_rows(size)
            with patch(
                "probability_lab.comparison.semantic_id",
                wraps=original_semantic_id,
            ) as tracked:
                report = compare_walk_forward_models(targets, snapshots, _config())
            return tracked.call_count, report

        small_calls, small_report = call_count(60)
        large_calls, large_report = call_count(120)
        self.assertLess(large_calls, small_calls * 2.25)
        self.assertEqual(len(small_report.training_lineage), 59)  # type: ignore[attr-defined]
        self.assertEqual(len(large_report.training_lineage), 119)  # type: ignore[attr-defined]
        for forecast in large_report.enriched.forecasts:  # type: ignore[attr-defined]
            self.assertIsInstance(forecast.audit.fit_training_count, int)
            self.assertIsInstance(forecast.audit.fit_training_lineage_id, str)
            self.assertFalse(hasattr(forecast.audit, "fit_training_match_ids"))


if __name__ == "__main__":
    unittest.main()
