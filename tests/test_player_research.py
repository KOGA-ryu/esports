from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.canonical import semantic_id
from probability_lab.cli import main
from probability_lab.comparison import compare_walk_forward_models
from probability_lab.domain import DomainValidationError
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PerformanceEngineContract,
)
from probability_lab.performance_evidence import ChronologicalPlayerPerformanceRow
from probability_lab.player_research import (
    MAX_PLAYER_RESEARCH_GAMES,
    MAX_STRICT_SOURCE_MANIFEST_GAMES,
    StrictSourceManifest,
    build_player_research_inputs,
    describe_player_performance,
    performance_rows_to_observations,
    research_input_summary,
    read_strict_source_manifest,
    run_player_research,
    write_player_study_report,
)


UTC = timezone.utc


def _row(
    index: int,
    *,
    opponent: str = "opponent",
    outcome: str = "win",
    color: str = "white",
    time_class: str = "blitz",
    cp: bool = True,
    engine_sha256: str = "a" * 64,
    wdl_thresholds: tuple[int, ...] = (25_000, 50_000, 100_000),
) -> ChronologicalPlayerPerformanceRow:
    start = datetime(2026, 6, 1, 12, 0, tzinfo=UTC) + timedelta(
        minutes=index * 10
    )
    end = start + timedelta(minutes=5)
    batch_start = datetime(2026, 6, 1, 12, 0, tzinfo=UTC) + timedelta(
        minutes=(index // 2) * 20
    )
    retrieved = batch_start + timedelta(minutes=16)
    analysed = batch_start + timedelta(minutes=17)
    canonical_game_url = f"https://www.chess.com/game/live/{1000 + index}"
    if color == "white":
        result = {"win": "1-0", "draw": "1/2-1/2", "loss": "0-1"}[outcome]
    else:
        result = {"win": "0-1", "draw": "1/2-1/2", "loss": "1-0"}[outcome]
    engine_contract = PerformanceEngineContract(
        engine_name="Stockfish 18",
        engine_author="the Stockfish developers",
        engine_binary_sha256=engine_sha256,
        engine_resolved_path="/opt/homebrew/bin/stockfish",
        node_limit=1_000,
        hash_mebibytes=16,
        wdl_loss_thresholds=wdl_thresholds,
        winning_expectation_millionths=750_000,
    )
    return ChronologicalPlayerPerformanceRow(
        config_id=engine_contract.config_id,
        run_id=f"performance-run:{index // 2}",
        source_game_id=semantic_id(
            "chesscom-game-v1", {"canonical_game_url": canonical_game_url}
        ),
        bundle_id=f"bundle:{index // 2}",
        json_acquisition_id=f"json-acquisition:{index // 2}",
        pgn_acquisition_id=f"pgn-acquisition:{index // 2}",
        canonical_game_url=canonical_game_url,
        start_time_utc=start,
        end_time_utc=end,
        retrospective_features_eligible_at_utc=end,
        features_available_at_utc=analysed,
        ratings_observed_for_game_at_utc=end,
        json_source_retrieved_at_utc=retrieved,
        pgn_source_retrieved_at_utc=retrieved,
        analysis_recorded_at_utc=analysed,
        strict_bundle_item_count=709,
        username="Hikaru",
        player_color=color,
        opponent_username=opponent,
        result=result,
        player_outcome=outcome,
        time_class=time_class,
        time_control="180+0",
        player_rating_postgame_observed=3200 + index,
        opponent_rating_postgame_observed=2800 + index,
        move_count=20,
        mean_wdl_loss_millionths=25_000.0 + index,
        max_wdl_loss_millionths=200_000 + index,
        p90_wdl_loss_millionths=75_000 + index,
        mean_centipawn_loss=(35.0 + index if cp else None),
        max_centipawn_loss=(140 + index if cp else None),
        wdl_loss_threshold_counts=(6, 4, 2),
        missed_winning_advantages=1,
        missed_forced_mates=0,
        source_adapter_version=PERFORMANCE_ADAPTER_VERSION,
        contract_version=str(engine_contract.identity_payload()["contract_version"]),
        engine_name="Stockfish 18",
        engine_author="the Stockfish developers",
        engine_adapter_version="stockfish-complete-position-v1",
        engine_binary_sha256=engine_sha256,
        engine_resolved_path="/opt/homebrew/bin/stockfish",
        node_limit=1_000,
        threads=1,
        hash_mebibytes=16,
        wdl_loss_thresholds=wdl_thresholds,
        winning_expectation_millionths=750_000,
    )


class PlayerResearchTests(unittest.TestCase):
    def test_performance_cli_dry_run_is_read_only_and_does_not_start_engine(self) -> None:
        selected = SimpleNamespace(
            pgn_acquisition_id="pgn:exact",
            source_game_id="chesscom-game-v1:" + "1" * 64,
            uci_game=SimpleNamespace(moves=("e2e4", "e7e5", "g1f3")),
        )
        stdout = io.StringIO()
        with patch(
            "probability_lab.cli.read_validated_performance_games",
            return_value=(selected,),
        ) as reader, patch(
            "probability_lab.cli.CompleteStockfishPerformanceEngine"
        ) as engine, redirect_stdout(stdout):
            code = main(
                [
                    "analyse-chesscom-performance",
                    "hikaru",
                    "--store",
                    "/does/not/need/to/exist.sqlite3",
                    "--acquisition",
                    "json:exact",
                    "--bundle",
                    "bundle:exact",
                    "--pgn-acquisition",
                    "pgn:exact",
                    "--engine",
                    "/bin/echo",
                    "--max-games",
                    "1",
                ]
            )
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["mode"], "dry-run-read-only-performance-plan")
        self.assertEqual(payload["requested_positions"], 4)
        self.assertFalse(payload["store_writes"])
        reader.assert_called_once()
        engine.assert_not_called()

    def test_player_research_cli_dry_run_and_explicit_report_write(self) -> None:
        rows = (_row(0), _row(1, outcome="loss"), _row(2, outcome="draw"))
        source_rows = tuple(
            {"source_game_id": row.source_game_id, "username": "hikaru"}
            for row in rows
        )
        run_ids = sorted({row.run_id for row in rows})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "study.json"
            base_arguments = [
                "compare-player-research",
                "hikaru",
                "--store",
                str(root / "mocked.sqlite3"),
                "--config",
                rows[0].config_id,
                "--output",
                str(output),
            ]
            for run_id in run_ids:
                base_arguments.extend(("--run-id", run_id))
            dry_stdout = io.StringIO()
            with patch(
                "probability_lab.cli.read_chronological_player_performance",
                return_value=rows,
            ), patch(
                "probability_lab.player_research.read_chesscom_player_game_ids",
                return_value=tuple(row["source_game_id"] for row in source_rows),
            ), redirect_stdout(dry_stdout), redirect_stderr(io.StringIO()):
                dry_code = main(base_arguments)
            self.assertEqual(dry_code, 0)
            self.assertFalse(output.exists())
            dry_payload = json.loads(dry_stdout.getvalue())
            self.assertEqual(
                dry_payload["mode"], "dry-run-read-only-player-study"
            )
            self.assertEqual(dry_payload["coverage_status"], "complete")

            write_stdout = io.StringIO()
            with patch(
                "probability_lab.cli.read_chronological_player_performance",
                return_value=rows,
            ), patch(
                "probability_lab.player_research.read_chesscom_player_game_ids",
                return_value=tuple(row["source_game_id"] for row in source_rows),
            ), redirect_stdout(write_stdout), redirect_stderr(io.StringIO()):
                write_code = main([*base_arguments, "--write"])
            self.assertEqual(write_code, 0)
            self.assertTrue(output.is_file())
            write_payload = json.loads(write_stdout.getvalue())
            self.assertTrue(write_payload["wrote_output"])
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["report_id"],
                write_payload["report_id"],
            )

    def test_performance_rows_become_postgame_observations_and_rates(self) -> None:
        first = _row(0, cp=False)
        observation = performance_rows_to_observations((first,))[0]
        self.assertEqual(
            observation.observed_at_utc,
            first.retrospective_features_eligible_at_utc,
        )
        self.assertEqual(observation.postgame_rating, 3200.0)
        self.assertEqual(observation.performance_measurements["wdl_loss_mean"], 0.025)
        self.assertEqual(
            observation.performance_measurements["wdl_loss_ge_100000_rate"], 0.1
        )
        self.assertEqual(
            observation.performance_measurements["centipawn_loss_available"], 0.0
        )
        self.assertNotIn(
            "centipawn_loss_mean_pawns", observation.performance_measurements
        )
        outlier_shape = replace(
            first,
            mean_wdl_loss_millionths=10_000.0,
            p90_wdl_loss_millionths=0,
            max_wdl_loss_millionths=100_000,
            wdl_loss_threshold_counts=(2, 2, 2),
        )
        self.assertEqual(
            performance_rows_to_observations((outlier_shape,))[0]
            .performance_measurements["wdl_loss_p90"],
            0.0,
        )

    def test_target_postgame_rating_cannot_change_its_own_snapshot(self) -> None:
        rows = (_row(0), _row(1, outcome="loss"), _row(2))
        original = build_player_research_inputs(rows)
        mutated = build_player_research_inputs(
            (replace(rows[0], player_rating_postgame_observed=3999), *rows[1:])
        )
        self.assertEqual(
            original.model_snapshots[0].numeric_features,
            mutated.model_snapshots[0].numeric_features,
        )
        self.assertEqual(
            original.model_snapshots[0].snapshot_id,
            mutated.model_snapshots[0].snapshot_id,
        )
        original_comparison = compare_walk_forward_models(
            original.targets,
            original.model_snapshots,
            original.comparison_config,
        )
        mutated_comparison = compare_walk_forward_models(
            mutated.targets,
            mutated.model_snapshots,
            mutated.comparison_config,
        )
        self.assertEqual(
            original_comparison.enriched.forecasts[0].forecast_id,
            mutated_comparison.enriched.forecasts[0].forecast_id,
        )
        self.assertEqual(
            original_comparison.enriched.forecasts[0].probabilities,
            mutated_comparison.enriched.forecasts[0].probabilities,
        )
        self.assertNotEqual(original.dataset_id, mutated.dataset_id)
        self.assertNotEqual(
            original.chronological_snapshots[1].numeric_features[
                "target.tracked_pregame_rating"
            ],
            mutated.chronological_snapshots[1].numeric_features[
                "target.tracked_pregame_rating"
            ],
        )
        self.assertNotIn("rating", " ".join(original.model_snapshots[0].numeric_features))
        self.assertTrue(
            all(
                name.startswith(("pregame_", "prior_"))
                for name in original.model_snapshots[0].numeric_features
            )
        )

    def test_walk_forward_seam_namespaces_time_class_and_uses_zero_advantage(self) -> None:
        rows = (
            _row(0, time_class="blitz"),
            _row(1, time_class="bullet", opponent="fast"),
            _row(2, time_class="blitz", outcome="draw"),
        )
        inputs = build_player_research_inputs(rows)
        self.assertEqual(inputs.comparison_config.rating.side_a_advantage, 0.0)
        self.assertEqual(
            inputs.targets[0].side_a_competitor_id, "chesscom:hikaru:blitz"
        )
        self.assertEqual(
            inputs.targets[1].side_a_competitor_id, "chesscom:hikaru:bullet"
        )
        self.assertIsNone(inputs.targets[0].session_id)
        self.assertEqual(
            set(inputs.model_snapshots[0].numeric_features),
            set(inputs.comparison_config.feature_order),
        )
        report = compare_walk_forward_models(
            inputs.targets, inputs.model_snapshots, inputs.comparison_config
        )
        self.assertEqual(report.rating_baseline.counts.forecast_count, 3)
        self.assertEqual(report.enriched.counts.evaluated_count, 3)

    def test_mixed_authority_and_invalid_counts_fail_closed(self) -> None:
        with self.assertRaisesRegex(DomainValidationError, "one engine/source"):
            build_player_research_inputs(
                (_row(0), _row(1, engine_sha256="b" * 64))
            )
        row_zero = _row(0)
        row_one = _row(1)
        with self.assertRaisesRegex(DomainValidationError, "run has contradictory"):
            build_player_research_inputs(
                (row_zero, replace(row_one, bundle_id="bundle:different"))
            )
        with self.assertRaisesRegex(DomainValidationError, "bundle has contradictory"):
            build_player_research_inputs(
                (
                    row_zero,
                    replace(
                        row_one,
                        run_id="performance-run:different",
                        strict_bundle_item_count=710,
                    ),
                )
            )
        rows = (_row(0), _row(1), _row(2), _row(3))
        early = datetime(2026, 6, 1, 15, 0, tzinfo=UTC)
        late = datetime(2026, 6, 1, 16, 0, tzinfo=UTC)
        first_assignment = tuple(
            replace(
                row,
                analysis_recorded_at_utc=(early if index < 2 else late),
                features_available_at_utc=(early if index < 2 else late),
            )
            for index, row in enumerate(rows)
        )
        swapped_assignment = tuple(
            replace(
                row,
                analysis_recorded_at_utc=(late if index < 2 else early),
                features_available_at_utc=(late if index < 2 else early),
            )
            for index, row in enumerate(rows)
        )
        first_inputs = build_player_research_inputs(first_assignment)
        swapped_inputs = build_player_research_inputs(swapped_assignment)
        self.assertNotEqual(first_inputs.dataset_id, swapped_inputs.dataset_id)
        self.assertNotEqual(
            research_input_summary(first_inputs)["run_provenance"],
            research_input_summary(swapped_inputs)["run_provenance"],
        )
        with self.assertRaisesRegex(DomainValidationError, "monotone"):
            build_player_research_inputs(
                (replace(_row(0), wdl_loss_threshold_counts=(2, 4, 1)),)
            )
        with self.assertRaisesRegex(DomainValidationError, "requires the"):
            build_player_research_inputs(
                (_row(0, wdl_thresholds=(10_000, 50_000, 100_000)),)
            )
        with self.assertRaisesRegex(DomainValidationError, "must be an integer"):
            build_player_research_inputs(
                (replace(_row(0), p90_wdl_loss_millionths=100_000.5),)
            )
        with self.assertRaisesRegex(DomainValidationError, "maximum WDL"):
            build_player_research_inputs(
                (
                    replace(
                        _row(0),
                        max_wdl_loss_millionths=90_000,
                        p90_wdl_loss_millionths=80_000,
                    ),
                )
            )
        with self.assertRaisesRegex(DomainValidationError, "centipawn"):
            build_player_research_inputs(
                (replace(_row(0), mean_centipawn_loss=True),)
            )
        with self.assertRaisesRegex(DomainValidationError, "integer bound"):
            build_player_research_inputs(
                (replace(_row(0), move_count=20.5),)
            )
        with self.assertRaisesRegex(DomainValidationError, "integer bound"):
            build_player_research_inputs(
                (replace(_row(0), player_rating_postgame_observed=3200.5),)
            )
        with self.assertRaisesRegex(DomainValidationError, "integer bound"):
            build_player_research_inputs(
                (replace(_row(0), strict_bundle_item_count=709.5),)
            )
        with self.assertRaisesRegex(DomainValidationError, "mean contradicts"):
            build_player_research_inputs(
                (replace(_row(0), mean_wdl_loss_millionths=0.0),)
            )
        with self.assertRaisesRegex(DomainValidationError, "upper bound"):
            build_player_research_inputs(
                (
                    replace(
                        _row(0),
                        mean_wdl_loss_millionths=190_000.0,
                        p90_wdl_loss_millionths=0,
                        wdl_loss_threshold_counts=(1, 1, 1),
                    ),
                )
            )
        with self.assertRaisesRegex(DomainValidationError, "mean contradicts"):
            build_player_research_inputs(
                (replace(_row(0), mean_wdl_loss_millionths=22_500.0),)
            )
        with self.assertRaisesRegex(DomainValidationError, "upper bound"):
            build_player_research_inputs(
                (replace(_row(0), mean_wdl_loss_millionths=50_000.0),)
            )
        with self.assertRaisesRegex(DomainValidationError, "integer WDL"):
            build_player_research_inputs(
                (replace(_row(0), mean_wdl_loss_millionths=25_000.01),)
            )
        with self.assertRaisesRegex(DomainValidationError, "bounded"):
            build_player_research_inputs(
                (_row(0) for _ in range(MAX_PLAYER_RESEARCH_GAMES + 100))
            )

    def test_descriptive_groups_are_count_then_lexical_and_noncausal(self) -> None:
        rows = (
            _row(0, opponent="zeta", outcome="win"),
            _row(1, opponent="alpha", outcome="loss", cp=False),
            _row(2, opponent="zeta", outcome="draw"),
            _row(3, opponent="beta", outcome="win", time_class="bullet"),
        )
        inputs = build_player_research_inputs(rows)
        groups = describe_player_performance(inputs, opponent_limit=2)
        opponents = [item for item in groups if item.group_kind == "opponent"]
        self.assertEqual([item.group_key for item in opponents], ["zeta", "alpha"])
        self.assertEqual(opponents[0].game_count, 2)
        self.assertEqual(opponents[0].draw_count, 1)
        summary = research_input_summary(inputs)
        self.assertEqual(
            summary["claim_status"], "descriptive_only_predictive_not_causal"
        )
        self.assertEqual(summary["analyzed_game_count"], 4)

    def test_report_is_deterministic_explicit_and_no_overwrite(self) -> None:
        inputs = build_player_research_inputs(
            (_row(0), _row(1, outcome="loss"), _row(2, outcome="draw"))
        )
        manifest = StrictSourceManifest(
            tracked_player="hikaru",
            source_game_ids=tuple(
                [row.source_game_id for row in inputs.observations]
                + [
                    f"chesscom-game-v1:{10_000 + index:064x}"
                    for index in range(7)
                ]
            ),
        )
        first = run_player_research(inputs, strict_source_manifest=manifest)
        second = run_player_research(inputs, strict_source_manifest=manifest)
        self.assertEqual(first.report, second.report)
        self.assertEqual(
            first.report["coverage"]["coverage_status"],
            "caller_asserted_denominator",
        )
        self.assertIsNone(first.report["coverage"]["analyzed_fraction"])
        self.assertEqual(
            first.report["coverage"]["strict_source_manifest_id"],
            manifest.manifest_id,
        )
        self.assertEqual(
            tuple(first.report["coverage"]["strict_source_manifest_game_ids"]),
            manifest.source_game_ids,
        )
        self.assertEqual(
            first.report["comparison"]["rating_baseline"]["counts"][
                "forecast_count"
            ],
            3,
        )
        forecast = first.report["comparison"]["enriched"]["forecasts"][0]
        self.assertEqual(forecast["actual_outcome"], "side_a_win")
        self.assertIsNotNone(forecast["outcome_observed_at_utc"])
        self.assertEqual(
            len(first.report["comparison"]["terminal_unapplied_match_ids"]), 1
        )
        ablation = first.report["comparison"]["feature_family_ablations"][0]
        self.assertEqual(len(ablation["forecast_scores"]), 3)
        self.assertIn("actual_outcome", ablation["forecast_scores"][0])
        with self.assertRaises(TypeError):
            first.report["coverage"]["analyzed_game_count"] = -1
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "study.json"
            byte_count = write_player_study_report(output, first)
            self.assertEqual(byte_count, output.stat().st_size)
            parsed = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(parsed["report_id"], first.report["report_id"])
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            with self.assertRaisesRegex(DomainValidationError, "already exists"):
                write_player_study_report(output, first)

    def test_source_manifest_iterable_is_bounded_before_sorting(self) -> None:
        with patch(
            "probability_lab.player_research.MAX_STRICT_SOURCE_MANIFEST_GAMES",
            2,
        ), self.assertRaisesRegex(DomainValidationError, "too large"):
            StrictSourceManifest(
                tracked_player="hikaru",
                source_game_ids=(
                    f"chesscom-game-v1:{index:064x}" for index in range(100)
                ),
            )
        manual = StrictSourceManifest(
            tracked_player="hikaru",
            source_game_ids=(f"chesscom-game-v1:{1:064x}",),
        )
        self.assertEqual(manual.authority, "caller_asserted_game_set")

    def test_strict_source_manifest_uses_read_only_chesscom_seam(self) -> None:
        game_id = _row(0).source_game_id
        with patch(
            "probability_lab.player_research.read_chesscom_player_game_ids",
            return_value=(game_id,),
        ) as reader:
            manifest = read_strict_source_manifest(
                Path("does-not-need-to-exist-under-mock.sqlite3"),
                tracked_player="HIKARU",
            )
        reader.assert_called_once_with(
            Path("does-not-need-to-exist-under-mock.sqlite3"),
            username="hikaru",
            max_rows=MAX_STRICT_SOURCE_MANIFEST_GAMES + 1,
        )
        self.assertEqual(manifest.source_game_ids, (game_id,))
        self.assertEqual(
            manifest.authority,
            "chesscom_strict_v3_normalized_game_set",
        )
        with patch(
            "probability_lab.player_research.MAX_STRICT_SOURCE_MANIFEST_GAMES",
            2,
        ), patch(
            "probability_lab.player_research.read_chesscom_player_game_ids",
            return_value=tuple(
                f"chesscom-game-v1:{index:064x}" for index in range(3)
            ),
        ) as bounded_reader, self.assertRaisesRegex(
            DomainValidationError, "too large"
        ):
            read_strict_source_manifest(
                Path("bounded-before-fetchall.sqlite3"), tracked_player="hikaru"
            )
        bounded_reader.assert_called_once_with(
            Path("bounded-before-fetchall.sqlite3"),
            username="hikaru",
            max_rows=3,
        )


if __name__ == "__main__":
    unittest.main()
