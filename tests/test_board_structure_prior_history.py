from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import unittest

from probability_lab import board_structure_prior_history as history
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab.board_structure_descriptive_observations import (
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from test_board_structure_player_statistics import _vector


BASE = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)


def _pair(
    source_game_id: str,
    white: str,
    black: str,
    start: datetime,
    *,
    retrospective_at: datetime | None = None,
    source_at: datetime | None = None,
):
    retrospective = retrospective_at or start + timedelta(minutes=10)
    source = source_at or start + timedelta(minutes=12)
    return (
        replace(
            _vector(
                source_game_id,
                black,
                white,
                "black",
                start,
                castling="queenside",
            ),
            retrospective_available_after_utc=retrospective,
            source_available_at_utc=source,
        ),
        replace(
            _vector(
                source_game_id,
                white,
                black,
                "white",
                start,
                castling="kingside",
            ),
            retrospective_available_after_utc=retrospective,
            source_available_at_utc=source,
        ),
    )


def _scaled_decision_vector(vector, factor: int, *, zero_queenless: bool = False):
    definitions = {
        item.metric_code: item
        for item in DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
    }
    measurements = []
    for item in vector.measurements:
        definition = definitions[item.metric_code]
        if item.status == "observed" and definition.opportunity_unit != "complete_player_game":
            numerator = item.numerator * factor
            value_ppm = item.value_ppm
            if zero_queenless and item.metric_code.startswith(
                "binary.both_queens_absent."
            ):
                numerator = 0
                value_ppm = 0
            item = replace(
                item,
                numerator=numerator,
                denominator=item.denominator * factor,
                value_ppm=value_ppm,
            )
        measurements.append(item)
    return replace(vector, measurements=tuple(measurements))


def _row(rows, game: str, player: str, clock: str, scope: str, window: int):
    return next(
        item
        for item in rows
        if (
            item.target_source_game_id,
            item.player_id,
            item.clock_policy,
            item.history_scope,
            item.window_size,
        )
        == (game, player, clock, scope, window)
    )


class BoardStructurePriorHistoryTests(unittest.TestCase):
    def test_strict_event_and_clock_boundaries_are_separate(self) -> None:
        target_start = BASE + timedelta(days=1)
        vectors = (
            *_pair(
                "game-prior",
                "alpha",
                "beta",
                BASE,
                retrospective_at=target_start - timedelta(seconds=1),
                source_at=target_start + timedelta(seconds=1),
            ),
            *_pair(
                "game-equal-clock",
                "alpha",
                "gamma",
                BASE + timedelta(hours=12),
                retrospective_at=target_start,
                source_at=target_start + timedelta(seconds=2),
            ),
            *_pair("game-target", "alpha", "delta", target_start),
        )
        rows = tuple(history.iter_board_structure_prior_history_rows(vectors))
        retrospective = _row(
            rows,
            "game-target",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        operational = _row(
            rows,
            "game-target",
            "alpha",
            "operational",
            "exact_control_all_colors",
            10,
        )
        self.assertEqual(
            tuple(item.source_game_id for item in retrospective.history_members),
            ("game-prior",),
        )
        self.assertEqual(0, operational.eligible_history_vector_count)
        self.assertEqual((), operational.history_members)

    def test_aggregates_sum_numerators_and_denominators(self) -> None:
        first = list(_pair("game-1", "alpha", "beta", BASE))
        second = list(
            _pair("game-2", "alpha", "gamma", BASE + timedelta(days=1))
        )
        second = [
            _scaled_decision_vector(item, 2, zero_queenless=item.player_id == "alpha")
            for item in second
        ]
        target = _pair("game-3", "alpha", "delta", BASE + timedelta(days=2))
        row = _row(
            tuple(
                history.iter_board_structure_prior_history_rows(
                    (*first, *second, *target)
                )
            ),
            "game-3",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        metric = row.metric("binary.both_queens_absent.all.share")
        self.assertEqual((1, 384, 2_604), (
            metric.numerator_sum,
            metric.denominator_sum,
            metric.aggregate_value_ppm,
        ))
        self.assertNotEqual(3_906, metric.aggregate_value_ppm)

    def test_missing_history_not_applicable_and_observed_zero_stay_distinct(self) -> None:
        vectors = (
            *_pair("game-1", "alpha", "beta", BASE),
            *_pair("game-2", "alpha", "beta", BASE + timedelta(days=1)),
        )
        rows = tuple(history.iter_board_structure_prior_history_rows(vectors))
        first = _row(
            rows,
            "game-1",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        second = _row(
            rows,
            "game-2",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        self.assertEqual(
            "missing_history",
            first.metric("binary.both_queens_absent.all.share").aggregate_status,
        )
        self.assertEqual(
            "not_applicable",
            second.metric("binary.both_queens_absent.endgame.share").aggregate_status,
        )
        observed_zero = second.metric("focal_castling.queenside")
        self.assertEqual(("observed", 0, 1, 0), (
            observed_zero.aggregate_status,
            observed_zero.numerator_sum,
            observed_zero.denominator_sum,
            observed_zero.aggregate_value_ppm,
        ))

    def test_exact_control_color_and_opponent_scopes(self) -> None:
        vectors = (
            *_pair("game-1", "alpha", "gamma", BASE),
            *_pair("game-2", "beta", "alpha", BASE + timedelta(days=1)),
            *_pair("game-3", "alpha", "beta", BASE + timedelta(days=2)),
        )
        rows = tuple(history.iter_board_structure_prior_history_rows(vectors))
        counts = {
            scope: _row(
                rows,
                "game-3",
                "alpha",
                "retrospective",
                scope,
                10,
            ).eligible_history_vector_count
            for scope in history.HISTORY_SCOPES
        }
        self.assertEqual(
            {
                "exact_control_all_colors": 2,
                "exact_control_same_color": 1,
                "exact_control_same_opponent": 1,
            },
            counts,
        )

    def test_windows_and_output_are_input_order_deterministic(self) -> None:
        vectors = tuple(
            vector
            for index in range(13)
            for vector in _pair(
                f"game-{index:02d}",
                "alpha",
                f"opponent-{index:02d}",
                BASE + timedelta(days=index),
            )
        )
        forward = tuple(history.iter_board_structure_prior_history_rows(vectors))
        reverse = tuple(history.iter_board_structure_prior_history_rows(reversed(vectors)))
        self.assertEqual(
            tuple(item.to_mapping() for item in forward),
            tuple(item.to_mapping() for item in reverse),
        )
        window_10 = _row(
            forward,
            "game-12",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        window_50 = _row(
            forward,
            "game-12",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            50,
        )
        self.assertEqual(
            tuple(f"game-{index:02d}" for index in range(2, 12)),
            tuple(item.source_game_id for item in window_10.history_members),
        )
        self.assertTrue(window_10.window_complete)
        self.assertEqual(12, len(window_50.history_members))
        self.assertFalse(window_50.window_complete)

    def test_missing_or_duplicate_reciprocal_rows_refuse(self) -> None:
        pair = _pair("game-1", "alpha", "beta", BASE)
        with self.subTest("missing"):
            with self.assertRaises(history.BoardStructurePriorHistoryError):
                tuple(history.iter_board_structure_prior_history_rows(pair[:1]))
        with self.subTest("duplicate"):
            with self.assertRaises(history.BoardStructurePriorHistoryError):
                tuple(
                    history.iter_board_structure_prior_history_rows(
                        (*pair, *pair)
                    )
                )

    def test_target_measurement_cannot_enter_its_own_history(self) -> None:
        vectors = [
            *_pair("game-1", "alpha", "beta", BASE),
            *_pair("game-2", "alpha", "beta", BASE + timedelta(days=1)),
            *_pair("game-3", "alpha", "beta", BASE + timedelta(days=2)),
        ]
        changed = [
            _scaled_decision_vector(item, 2, zero_queenless=True)
            if item.source_game_id == "game-2" and item.player_id == "alpha"
            else item
            for item in vectors
        ]
        original_rows = tuple(history.iter_board_structure_prior_history_rows(vectors))
        changed_rows = tuple(history.iter_board_structure_prior_history_rows(changed))
        target_before = _row(
            original_rows,
            "game-2",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        target_after = _row(
            changed_rows,
            "game-2",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        later_before = _row(
            original_rows,
            "game-3",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        later_after = _row(
            changed_rows,
            "game-3",
            "alpha",
            "retrospective",
            "exact_control_all_colors",
            10,
        )
        self.assertEqual(
            tuple(item.to_mapping() for item in target_before.history_members),
            tuple(item.to_mapping() for item in target_after.history_members),
        )
        self.assertEqual(
            tuple(item.to_mapping() for item in target_before.metric_aggregates),
            tuple(item.to_mapping() for item in target_after.metric_aggregates),
        )
        self.assertNotEqual(
            later_before.metric("binary.both_queens_absent.all.share").to_mapping(),
            later_after.metric("binary.both_queens_absent.all.share").to_mapping(),
        )

    def test_summary_conserves_grid_and_reports_operational_zero(self) -> None:
        future_source = datetime(2030, 1, 1, tzinfo=timezone.utc)
        vectors = tuple(
            vector
            for index in range(3)
            for vector in _pair(
                f"game-{index}",
                "alpha",
                "beta",
                BASE + timedelta(days=index),
                source_at=future_source,
            )
        )
        summary = history.summarize_board_structure_prior_history(
            reversed(vectors), source_plan_v2_id="synthetic-plan-v2"
        )
        retrospective = next(
            item
            for item in summary.coverage
            if (
                item.clock_policy,
                item.history_scope,
                item.window_size,
            )
            == ("retrospective", "exact_control_all_colors", 10)
        )
        operational = next(
            item
            for item in summary.coverage
            if (
                item.clock_policy,
                item.history_scope,
                item.window_size,
            )
            == ("operational", "exact_control_all_colors", 10)
        )
        self.assertEqual((3, 6, 108, 18), (
            summary.target_game_count,
            summary.target_player_game_count,
            summary.history_row_count,
            len(summary.coverage),
        ))
        self.assertEqual(4, retrospective.any_history_target_player_game_count)
        self.assertEqual(0, operational.any_history_target_player_game_count)
        self.assertIn("operational_evidence_unavailable", summary.blockers)
        self.assertEqual(
            history.render_board_structure_prior_history_summary_for_display(summary),
            history.render_board_structure_prior_history_summary_for_display(summary),
        )

    @unittest.skipUnless(
        os.environ.get("PROBABILITY_LAB_RUN_REAL_PRIOR_HISTORY") == "1",
        "real read-only prior-history smoke is opt-in",
    )
    def test_real_complete_corpus_smoke(self) -> None:
        manifest = Path(
            os.environ.get(
                "PROBABILITY_LAB_REAL_MANIFEST",
                "work/cohort-engine-analysis-2026-08-21/analysis-manifest.json",
            )
        ).resolve()
        before = source_v2._snapshot_manifest_and_generations(manifest)
        plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
        summary = history.build_board_structure_prior_history_summary_from_file(
            manifest,
            source_plan=plan,
        )
        after = source_v2._snapshot_manifest_and_generations(manifest)
        self.assertEqual((2_023, 4_046, 72_828, 18), (
            summary.target_game_count,
            summary.target_player_game_count,
            summary.history_row_count,
            len(summary.coverage),
        ))
        self.assertEqual(before.manifest_bytes, after.manifest_bytes)
        self.assertEqual(before.generation_rows, after.generation_rows)
        useful = [
            {
                "all_metrics_observed": (
                    item.all_metrics_observed_target_player_game_count
                ),
                "any_history": item.any_history_target_player_game_count,
                "clock": item.clock_policy,
                "complete_window": item.complete_window_target_player_game_count,
                "maximum_eligible": item.maximum_eligible_history_vector_count,
                "scope": item.history_scope,
                "selected_occurrences": (
                    item.selected_history_vector_occurrence_count
                ),
            }
            for item in summary.coverage
            if item.window_size == 10
        ]
        print("REAL_PRIOR_HISTORY=" + json.dumps({
            "blockers": summary.blockers,
            "coverage_w10": useful,
            "player_count": summary.distinct_player_count,
            "source_plan_v2_id": summary.source_plan_v2_id,
        }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
