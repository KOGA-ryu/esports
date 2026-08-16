from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import builtins
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.chronological_features as features_module
from probability_lab.chronological_features import (
    FeatureCompilerConfig,
    MAX_JSONL_LINE_BYTES,
    OptionalParquetDependencyError,
    PlayerColor,
    PlayerGameObservation,
    PlayerOutcome,
    compile_chronological_snapshots,
    dump_observation_jsonl,
    dump_snapshot_jsonl,
    load_observation_jsonl,
    load_snapshot_jsonl,
    model_feature_rows,
    write_snapshot_jsonl,
    write_snapshot_parquet,
)
from probability_lab.domain import DomainValidationError


UTC = timezone.utc
T0 = datetime(2026, 6, 1, 12, tzinfo=UTC)


def _observation(
    index: int,
    *,
    player: str = "hikaru",
    opponent: str | None = None,
    start_hours: float | None = None,
    duration_hours: float = 0.5,
    outcome: PlayerOutcome = PlayerOutcome.WIN,
    color: PlayerColor = PlayerColor.WHITE,
    time_class: str = "blitz",
    time_control: str = "180+2",
    postgame_rating: float = 2800.0,
    opponent_postgame_rating: float = 2700.0,
    measurements: dict[str, float] | None = None,
) -> PlayerGameObservation:
    start = T0 + timedelta(hours=index if start_hours is None else start_hours)
    return PlayerGameObservation(
        source_game_id=f"game-{index}",
        tracked_player=player,
        opponent=opponent or f"opponent-{index}",
        color=color,
        event_start_utc=start,
        observed_at_utc=start + timedelta(hours=duration_hours),
        postgame_rating=postgame_rating,
        opponent_postgame_rating=opponent_postgame_rating,
        time_class=time_class,
        time_control=time_control,
        outcome=outcome,
        performance_measurements=measurements or {},
    )


class ChronologicalFeatureTests(unittest.TestCase):
    def test_future_and_overlapping_observations_never_enter_history(self) -> None:
        long_game = _observation(0, start_hours=0, duration_hours=3)
        overlapping = _observation(1, start_hours=1, duration_hours=0.5)
        later = _observation(2, start_hours=4, duration_hours=0.5)

        snapshots = compile_chronological_snapshots((later, long_game, overlapping))
        by_game = {item.source_game_id: item for item in snapshots}
        self.assertEqual((), by_game["game-0"].history_observation_ids)
        self.assertNotIn(
            long_game.observation_id,
            by_game["game-1"].history_observation_ids,
        )
        self.assertEqual(
            (overlapping.observation_id, long_game.observation_id),
            by_game["game-2"].history_observation_ids,
        )

    def test_equal_start_games_are_independent_and_deterministically_ordered(self) -> None:
        first = _observation(1, start_hours=1, duration_hours=1)
        second = _observation(2, start_hours=1, duration_hours=0.25)
        snapshots = compile_chronological_snapshots((second, first))
        self.assertEqual(["game-1", "game-2"], [item.source_game_id for item in snapshots])
        self.assertTrue(all(not item.history_observation_ids for item in snapshots))

        tied_completion = replace(second, observed_at_utc=first.observed_at_utc)
        with self.assertRaisesRegex(DomainValidationError, "observation-time tie"):
            compile_chronological_snapshots((first, tied_completion))

    def test_draws_and_missing_history_are_explicit_finite_values(self) -> None:
        draw = _observation(1, outcome=PlayerOutcome.DRAW)
        target = _observation(2)
        first, second = compile_chronological_snapshots((draw, target))
        self.assertEqual(1.0, first.numeric_features["history.eligible_missing"])
        self.assertEqual(0.0, first.numeric_features["history.all.w10.score_mean"])
        self.assertEqual(1.0, second.numeric_features["history.all.w10.draw_rate"])
        self.assertEqual(0.5, second.numeric_features["history.all.w10.score_mean"])
        self.assertTrue(
            all(value == value and abs(value) != float("inf") for value in second.numeric_features.values())
        )

    def test_exact_rolling_windows_and_performance_means(self) -> None:
        history: list[PlayerGameObservation] = []
        for index in range(201):
            if index >= 191:
                outcome = PlayerOutcome.WIN
            elif index >= 151:
                outcome = PlayerOutcome.LOSS
            else:
                outcome = PlayerOutcome.DRAW
            history.append(
                _observation(
                    index,
                    opponent="recurring-opponent",
                    outcome=outcome,
                    measurements={"error_rate": float(index)},
                )
            )
        target = _observation(300, opponent="recurring-opponent")
        config = FeatureCompilerConfig(performance_metric_names=("error_rate",))
        snapshot = compile_chronological_snapshots((*history, target), config=config)[-1]
        values = snapshot.numeric_features
        self.assertEqual(10.0, values["history.all.w10.count"])
        self.assertEqual(50.0, values["history.all.w50.count"])
        self.assertEqual(200.0, values["history.all.w200.count"])
        self.assertEqual(1.0, values["history.all.w10.score_mean"])
        self.assertAlmostEqual(0.2, values["history.all.w50.score_mean"])
        self.assertAlmostEqual(0.425, values["history.all.w200.score_mean"])
        self.assertAlmostEqual(
            sum(range(191, 201)) / 10,
            values["history.all.w10.performance.error_rate.mean"],
        )

    def test_head_to_head_residual_is_explicitly_shrunk(self) -> None:
        first = _observation(
            1,
            opponent="same-opponent",
            postgame_rating=1500,
            opponent_postgame_rating=1500,
        )
        second = _observation(
            2,
            opponent="same-opponent",
            postgame_rating=1500,
            opponent_postgame_rating=1500,
        )
        target = _observation(3, opponent="same-opponent")
        config = FeatureCompilerConfig(head_to_head_prior_strength=2.0)
        snapshot = compile_chronological_snapshots((first, second, target), config=config)[-1]
        values = snapshot.numeric_features
        # Both earlier games had a pregame expectation of 0.5 and were wins.
        self.assertEqual(2.0, values["history.opponent.h2h_residual_count"])
        self.assertAlmostEqual(0.25, values["history.opponent.h2h_residual_shrunk"])
        self.assertAlmostEqual(0.5, values["history.opponent.h2h_shrinkage_weight"])

    def test_target_postgame_rating_cannot_change_its_own_features(self) -> None:
        first = _observation(
            1,
            postgame_rating=2800,
            opponent_postgame_rating=2700,
        )
        later = _observation(2)
        original = compile_chronological_snapshots((first, later))
        mutated = compile_chronological_snapshots(
            (
                replace(
                    first,
                    postgame_rating=9999,
                    opponent_postgame_rating=111,
                ),
                later,
            )
        )
        self.assertEqual(original[0].numeric_features, mutated[0].numeric_features)
        self.assertNotEqual(
            original[1].numeric_features["target.tracked_pregame_rating"],
            mutated[1].numeric_features["target.tracked_pregame_rating"],
        )

    def test_target_performance_measurement_only_affects_later_rows(self) -> None:
        first = _observation(1, measurements={"error_rate": 0.1})
        later = _observation(2)
        config = FeatureCompilerConfig(performance_metric_names=("error_rate",))
        original = compile_chronological_snapshots((first, later), config=config)
        mutated = compile_chronological_snapshots(
            (replace(first, performance_measurements={"error_rate": 0.9}), later),
            config=config,
        )
        self.assertEqual(original[0].numeric_features, mutated[0].numeric_features)
        self.assertEqual(
            0.1,
            original[1].numeric_features[
                "history.all.w10.performance.error_rate.mean"
            ],
        )
        self.assertEqual(
            0.9,
            mutated[1].numeric_features[
                "history.all.w10.performance.error_rate.mean"
            ],
        )

    def test_same_time_class_prior_rating_is_preferred(self) -> None:
        bullet = _observation(
            1,
            time_class="bullet",
            postgame_rating=2500,
        )
        blitz = _observation(
            2,
            time_class="blitz",
            postgame_rating=2800,
        )
        target = _observation(3, time_class="bullet")
        snapshot = compile_chronological_snapshots((bullet, blitz, target))[-1]
        self.assertEqual(2500.0, snapshot.numeric_features["target.tracked_pregame_rating"])
        self.assertEqual(1.0, snapshot.numeric_features["target.tracked_rating_same_time_class"])
        self.assertEqual(2.0, snapshot.numeric_features["target.tracked_rating_history_count"])

    def test_duplicates_conflicts_and_inconsistent_pairs_fail_closed(self) -> None:
        item = _observation(1)
        with self.assertRaisesRegex(DomainValidationError, "duplicate observation"):
            compile_chronological_snapshots((item, item))
        with self.assertRaisesRegex(DomainValidationError, "conflicting observation"):
            compile_chronological_snapshots((item, replace(item, outcome=PlayerOutcome.LOSS)))

        reverse = PlayerGameObservation(
            source_game_id=item.source_game_id,
            tracked_player=item.opponent,
            opponent=item.tracked_player,
            color=PlayerColor.BLACK,
            event_start_utc=item.event_start_utc,
            observed_at_utc=item.observed_at_utc,
            postgame_rating=item.opponent_postgame_rating,
            opponent_postgame_rating=item.postgame_rating,
            time_class=item.time_class,
            time_control=item.time_control,
            outcome=PlayerOutcome.WIN,
        )
        with self.assertRaisesRegex(DomainValidationError, "conflicting player perspectives"):
            compile_chronological_snapshots((item, reverse))

    def test_undeclared_and_nonfinite_measurements_fail_closed(self) -> None:
        item = _observation(1, measurements={"error_rate": 0.2})
        with self.assertRaisesRegex(DomainValidationError, "undeclared"):
            compile_chronological_snapshots((item,))
        with self.assertRaisesRegex(DomainValidationError, "finite"):
            replace(item, performance_measurements={"error_rate": float("nan")})

    def test_deterministic_replay_and_model_seam(self) -> None:
        records = (
            _observation(1, measurements={"error_rate": 0.1}),
            _observation(2, outcome=PlayerOutcome.LOSS),
            _observation(3, time_class="bullet"),
        )
        config = FeatureCompilerConfig(performance_metric_names=("error_rate",))
        forward = compile_chronological_snapshots(records, config=config)
        reverse = compile_chronological_snapshots(reversed(records), config=config)
        self.assertEqual(
            [item.to_mapping() for item in forward],
            [item.to_mapping() for item in reverse],
        )
        rows = model_feature_rows(forward)
        self.assertEqual("blitz", rows[0].categorical_features["target.time_class"])
        self.assertNotIn("outcome", rows[0].numeric_features)

    def test_strict_jsonl_round_trip_duplicate_keys_and_bounds(self) -> None:
        records = (_observation(1), _observation(2))
        stream = io.StringIO()
        self.assertEqual(2, dump_observation_jsonl(reversed(records), stream))
        loaded = load_observation_jsonl(io.StringIO(stream.getvalue()))
        self.assertEqual(
            [item.to_mapping() for item in records],
            [item.to_mapping() for item in loaded],
        )
        snapshots = compile_chronological_snapshots(records)
        snapshot_stream = io.StringIO()
        dump_snapshot_jsonl(snapshots, snapshot_stream)
        self.assertEqual(
            [item.to_mapping() for item in snapshots],
            [item.to_mapping() for item in load_snapshot_jsonl(io.StringIO(snapshot_stream.getvalue()))],
        )

        duplicate = json.dumps(records[0].to_mapping(), separators=(",", ":"))
        duplicate = duplicate[:-1] + ',"schema":"duplicate"}'
        with self.assertRaisesRegex(DomainValidationError, "duplicate JSON key"):
            load_observation_jsonl(io.StringIO(duplicate + "\n"))
        with self.assertRaisesRegex(DomainValidationError, "too large"):
            load_observation_jsonl(io.StringIO(" " * MAX_JSONL_LINE_BYTES + "\n"))

    def test_jsonl_export_is_no_overwrite(self) -> None:
        snapshots = compile_chronological_snapshots((_observation(1),))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshots.jsonl"
            self.assertEqual(1, write_snapshot_jsonl(path, snapshots))
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_snapshot_jsonl(path, snapshots)
            self.assertEqual(original, path.read_bytes())

    def test_missing_parquet_dependency_fails_before_creating_output(self) -> None:
        snapshots = compile_chronological_snapshots((_observation(1),))
        real_import = builtins.__import__

        def blocked_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "pyarrow" or name.startswith("pyarrow."):
                error = ModuleNotFoundError("No module named 'pyarrow'")
                error.name = "pyarrow"
                raise error
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.parquet"
            with patch("builtins.__import__", side_effect=blocked_import):
                with self.assertRaisesRegex(OptionalParquetDependencyError, "pyarrow"):
                    write_snapshot_parquet(path, snapshots)
            self.assertFalse(path.exists())
            self.assertEqual([], list(Path(directory).iterdir()))

    def test_jsonl_line_and_record_constants_are_enforced_dynamically(self) -> None:
        line = json.dumps(_observation(1).to_mapping()) + "\n"
        with patch.object(features_module, "MAX_JSONL_TOTAL_BYTES", len(line.encode()) - 1):
            with self.assertRaisesRegex(DomainValidationError, "aggregate"):
                load_observation_jsonl(io.StringIO(line))
        with patch.object(features_module, "MAX_JSONL_RECORDS", 1):
            with self.assertRaisesRegex(DomainValidationError, "record limit"):
                load_observation_jsonl(io.StringIO(line + line))


if __name__ == "__main__":
    unittest.main()
