from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest

from probability_lab.canonical import semantic_id
from probability_lab.cli import build_parser
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.holdout import (
    BOOTSTRAP_REPLICATES,
    StrictBundleGameEvidence,
    StrictBundleGameManifest,
    TemporalHoldoutWindows,
    evaluate_player_holdout,
    partition_player_research_rows,
    read_player_holdout_seal,
    seal_player_holdout,
    write_player_holdout_report,
    write_player_holdout_seal,
)
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PerformanceEngineContract,
)
from probability_lab.performance_evidence import ChronologicalPlayerPerformanceRow


UTC = timezone.utc


def _row(index: int, start: datetime, *, outcome: str) -> ChronologicalPlayerPerformanceRow:
    end = start + timedelta(minutes=5)
    retrieved = end + timedelta(hours=1)
    analysed = retrieved + timedelta(minutes=1)
    url = f"https://www.chess.com/game/live/{900000 + index}"
    contract = PerformanceEngineContract(
        engine_name="Stockfish 18",
        engine_author="the Stockfish developers",
        engine_binary_sha256="a" * 64,
        engine_resolved_path="/opt/homebrew/bin/stockfish",
        node_limit=1_000,
        hash_mebibytes=16,
    )
    result = {"win": "1-0", "draw": "1/2-1/2", "loss": "0-1"}[outcome]
    return ChronologicalPlayerPerformanceRow(
        config_id=contract.config_id,
        run_id=semantic_id("performance-analysis-run-v1", {"index": index}),
        source_game_id=semantic_id(
            "chesscom-game-v1", {"canonical_game_url": url}
        ),
        bundle_id=semantic_id("chesscom-month-bundle-v2", {"index": index}),
        json_acquisition_id=semantic_id(
            "source-observation-v2", {"format": "json", "index": index}
        ),
        pgn_acquisition_id=semantic_id(
            "source-observation-v2", {"format": "pgn", "index": index}
        ),
        canonical_game_url=url,
        start_time_utc=start,
        end_time_utc=end,
        retrospective_features_eligible_at_utc=end,
        features_available_at_utc=analysed,
        ratings_observed_for_game_at_utc=end,
        json_source_retrieved_at_utc=retrieved,
        pgn_source_retrieved_at_utc=retrieved,
        analysis_recorded_at_utc=analysed,
        strict_bundle_item_count=1,
        username="Hikaru",
        player_color="white",
        opponent_username=f"opponent-{index % 3}",
        result=result,
        player_outcome=outcome,
        time_class="blitz",
        time_control="180+0",
        player_rating_postgame_observed=3200 + index,
        opponent_rating_postgame_observed=2800 + index,
        move_count=20,
        mean_wdl_loss_millionths=25_000.0 + index,
        max_wdl_loss_millionths=200_000,
        p90_wdl_loss_millionths=75_000,
        mean_centipawn_loss=35.0,
        max_centipawn_loss=140,
        wdl_loss_threshold_counts=(6, 4, 2),
        missed_winning_advantages=1,
        missed_forced_mates=0,
        source_adapter_version=PERFORMANCE_ADAPTER_VERSION,
        contract_version=str(contract.identity_payload()["contract_version"]),
        engine_name=contract.engine_name,
        engine_author=contract.engine_author,
        engine_adapter_version=contract.adapter_version,
        engine_binary_sha256=contract.engine_binary_sha256,
        engine_resolved_path=contract.engine_resolved_path,
        node_limit=contract.node_limit,
        threads=contract.threads,
        hash_mebibytes=contract.hash_mebibytes,
        wdl_loss_thresholds=contract.wdl_loss_thresholds,
        winning_expectation_millionths=contract.winning_expectation_millionths,
    )


def _manifest(rows: tuple[ChronologicalPlayerPerformanceRow, ...]) -> StrictBundleGameManifest:
    return StrictBundleGameManifest(
        tracked_player="hikaru",
        bundle_ids=tuple(row.bundle_id for row in rows),
        bundle_months=tuple(
            (row.bundle_id, row.start_time_utc.year, row.start_time_utc.month)
            for row in rows
        ),
        json_acquisition_ids=tuple(row.json_acquisition_id for row in rows),
        pgn_acquisition_ids=tuple(row.pgn_acquisition_id for row in rows),
        games=tuple(
            StrictBundleGameEvidence(
                row.bundle_id,
                row.source_game_id,
                row.json_acquisition_id,
                row.pgn_acquisition_id,
                "chesscom-json-game-row-v1:" + "b" * 64,
                utc_text(row.end_time_utc),
            )
            for row in rows
        ),
    )


class HoldoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.windows = TemporalHoldoutWindows(
            datetime(2026, 6, 1, tzinfo=UTC),
            datetime(2026, 8, 1, tzinfo=UTC),
            datetime(2026, 9, 1, tzinfo=UTC),
        )
        self.development = tuple(
            _row(
                index,
                (
                    datetime(2026, 6, 1, tzinfo=UTC) + timedelta(days=index)
                    if index < 4
                    else datetime(2026, 7, 1, tzinfo=UTC)
                    + timedelta(days=index - 4)
                ),
                outcome=("win", "loss", "draw")[index % 3],
            )
            for index in range(8)
        )
        self.holdout = tuple(
            _row(
                100 + index,
                datetime(2026, 8, 1, tzinfo=UTC) + timedelta(days=index),
                outcome=("loss", "win", "draw")[index % 3],
            )
            for index in range(4)
        )

    def _seal(self):
        return seal_player_holdout(
            self.development,
            source_manifest=_manifest(self.development),
            windows=self.windows,
            sealed_at_utc=datetime(2026, 8, 15, tzinfo=UTC),
            selected_variant_label="ablation_without:opponent_history",
        )

    def _evaluate(self, holdout=None):
        values = self.holdout if holdout is None else holdout
        return evaluate_player_holdout(
            (*self.development, *values),
            seal=self._seal(),
            development_source_manifest=_manifest(self.development),
            holdout_source_manifest=_manifest(values),
            evaluated_at_utc=datetime(2026, 8, 15, tzinfo=UTC),
        )

    def test_manifest_requires_live_normalized_game_identity_shape(self) -> None:
        row = self.development[0]
        with self.assertRaisesRegex(
            DomainValidationError, "strict game normalized hash is invalid"
        ):
            StrictBundleGameManifest(
                tracked_player="hikaru",
                bundle_ids=(row.bundle_id,),
                bundle_months=(
                    (row.bundle_id, row.start_time_utc.year, row.start_time_utc.month),
                ),
                json_acquisition_ids=(row.json_acquisition_id,),
                pgn_acquisition_ids=(row.pgn_acquisition_id,),
                games=(
                    StrictBundleGameEvidence(
                        row.bundle_id,
                        row.source_game_id,
                        row.json_acquisition_id,
                        row.pgn_acquisition_id,
                        "b" * 64,
                        utc_text(row.end_time_utc),
                    ),
                ),
            )

    def test_half_open_cutoff_and_utc_are_enforced(self) -> None:
        boundary = _row(500, self.windows.holdout_start_utc, outcome="win")
        development, holdout = partition_player_research_rows(
            (*self.development, boundary), self.windows
        )
        self.assertEqual(len(development), len(self.development))
        self.assertEqual(holdout, (boundary,))
        with self.assertRaises(DomainValidationError):
            TemporalHoldoutWindows(
                datetime(2026, 6, 1),
                self.windows.holdout_start_utc,
                self.windows.holdout_end_utc,
            )

    def test_seal_contains_only_development_and_explicit_selection(self) -> None:
        seal = self._seal()
        self.assertEqual(
            seal.payload["selected_variant"]["variant_label"],
            "ablation_without:opponent_history",
        )
        serialized = json.dumps(
            seal.payload,
            default=lambda value: dict(value),
            sort_keys=True,
        )
        for row in self.holdout:
            self.assertNotIn(row.source_game_id, serialized)
        self.assertEqual(
            seal.payload["development"]["lineage_at_holdout_start"]["training_count"],
            len(self.development),
        )
        self.assertEqual(
            seal.payload["development"]["development_only_replay_boundary"]["final_fit_training_count"],
            len(self.development) - 1,
        )

    def test_seal_time_cannot_predate_development_analysis(self) -> None:
        with self.assertRaisesRegex(
            DomainValidationError, "seal time predates development analysis"
        ):
            seal_player_holdout(
                self.development,
                source_manifest=_manifest(self.development),
                windows=self.windows,
                sealed_at_utc=datetime(2026, 6, 1, tzinfo=UTC),
                selected_variant_label="ablation_without:opponent_history",
            )

    def test_development_coverage_and_mutation_fail_closed(self) -> None:
        with self.assertRaisesRegex(DomainValidationError, "coverage is not exact"):
            seal_player_holdout(
                self.development,
                source_manifest=_manifest(self.development[:-1]),
                windows=self.windows,
                sealed_at_utc=datetime(2026, 8, 15, tzinfo=UTC),
            )
        seal = self._seal()
        changed = (replace(self.development[0], mean_wdl_loss_millionths=30_000.0), *self.development[1:])
        with self.assertRaisesRegex(DomainValidationError, "development inputs"):
            evaluate_player_holdout(
                (*changed, *self.holdout),
                seal=seal,
                development_source_manifest=_manifest(self.development),
                holdout_source_manifest=_manifest(self.holdout),
                evaluated_at_utc=datetime(2026, 8, 15, tzinfo=UTC),
            )

    def test_evaluation_is_interim_two_model_and_holdout_only(self) -> None:
        result = self._evaluate()
        self.assertEqual(result.report["status"], "locked_retrospective_interim")
        self.assertFalse(result.replay.feature_family_ablations)
        self.assertEqual(result.report["holdout"]["game_count"], len(self.holdout))
        self.assertEqual(
            len(result.report["holdout"]["selected"]["forecasts"]),
            len(self.holdout),
        )
        first = min(
            (
                item
                for item in result.replay.enriched.forecasts
                if item.event_start_utc >= self.windows.holdout_start_utc
            ),
            key=lambda item: item.event_start_utc,
        )
        self.assertEqual(first.audit.fit_training_count, len(self.development))
        self.assertEqual(result.report["bootstrap"]["replicate_count"], BOOTSTRAP_REPLICATES)

    def test_first_holdout_outcome_cannot_change_its_own_forecast(self) -> None:
        original = self._evaluate()
        first = self.holdout[0]
        changed_first = replace(first, player_outcome="win", result="1-0")
        changed = self._evaluate((changed_first, *self.holdout[1:]))
        first_id = first.source_game_id
        original_forecasts = {
            item.match_id: item for item in original.replay.enriched.forecasts
        }
        changed_forecasts = {
            item.match_id: item for item in changed.replay.enriched.forecasts
        }
        self.assertEqual(
            original_forecasts[first_id].probabilities,
            changed_forecasts[first_id].probabilities,
        )

    def test_bootstrap_is_byte_deterministic(self) -> None:
        first = self._evaluate().report
        second = self._evaluate().report
        self.assertEqual(first["bootstrap"], second["bootstrap"])
        self.assertEqual(first["report_id"], second["report_id"])

    def test_seal_and_report_writers_are_no_overwrite_mode_0600(self) -> None:
        seal = self._seal()
        result = self._evaluate()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seal_path = root / "seal.json"
            report_path = root / "report.json"
            write_player_holdout_seal(seal_path, seal)
            self.assertEqual(os.stat(seal_path).st_mode & 0o777, 0o600)
            self.assertEqual(read_player_holdout_seal(seal_path).seal_id, seal.seal_id)
            with self.assertRaisesRegex(DomainValidationError, "already exists"):
                write_player_holdout_seal(seal_path, seal)
            write_player_holdout_report(report_path, result)
            self.assertEqual(os.stat(report_path).st_mode & 0o777, 0o600)

    def test_seal_reader_rejects_overflow_json_number(self) -> None:
        seal = self._seal()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overflow.json"
            payload = json.loads(json.dumps(dict(seal.payload), default=dict))
            payload["development"]["candidate_metrics"][0]["mean_log_loss"] = float(
                "inf"
            )
            body = json.dumps(payload, allow_nan=True).replace("Infinity", "1e999")
            path.write_text(body, encoding="utf-8")
            with self.assertRaisesRegex(
                DomainValidationError, "out-of-range floating-point number"
            ):
                read_player_holdout_seal(path)

    def test_seal_reader_rejects_rehashed_malformed_nested_contracts(self) -> None:
        seal = self._seal()
        original = json.loads(json.dumps(dict(seal.payload), default=dict))

        def empty_development(payload):
            payload["development"] = {}

        def empty_identity(payload):
            payload["development"]["identity"] = {}

        def empty_manifest(payload):
            payload["development"]["source_manifest"] = {}

        def bad_manifest_identity(payload):
            payload["development"]["source_manifest_id"] = (
                "strict-bundle-game-manifest-v1:" + "0" * 64
            )

        def empty_candidates(payload):
            payload["development"]["candidate_metrics"] = []

        def bad_lineage(payload):
            payload["development"]["lineage_at_holdout_start"] = {
                "lineage_id": 7,
                "training_count": "many",
            }

        def empty_digests(payload):
            payload["source_code_sha256"] = {}

        def bad_selected_id(payload):
            payload["selected_variant"]["model_id"] = "not-an-id"

        def unknown_nested_field(payload):
            payload["metric_pass_protocol"]["posthoc"] = True

        mutations = (
            empty_development,
            empty_identity,
            empty_manifest,
            bad_manifest_identity,
            empty_candidates,
            bad_lineage,
            empty_digests,
            bad_selected_id,
            unknown_nested_field,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, mutate in enumerate(mutations):
                with self.subTest(mutation=mutate.__name__):
                    payload = json.loads(json.dumps(original))
                    mutate(payload)
                    payload.pop("seal_id")
                    payload["seal_id"] = semantic_id(
                        "player-holdout-seal-v1", payload
                    )
                    path = root / f"malformed-{index}.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(DomainValidationError):
                        read_player_holdout_seal(path)

    def test_cli_exposes_dry_by_default_holdout_seams(self) -> None:
        parser = build_parser()
        seal_args = parser.parse_args(
            [
                "seal-player-holdout",
                "hikaru",
                "--store",
                "/tmp/evidence.sqlite3",
                "--config",
                "config:id",
                "--development-run-id",
                "run:id",
                "--development-bundle-id",
                "bundle:dev",
                "--output",
                "/tmp/seal.json",
            ]
        )
        evaluate_args = parser.parse_args(
            [
                "evaluate-player-holdout",
                "--store",
                "/tmp/evidence.sqlite3",
                "--seal",
                "/tmp/seal.json",
                "--development-run-id",
                "run:dev",
                "--holdout-run-id",
                "run:holdout",
                "--holdout-bundle-id",
                "bundle:holdout",
                "--output",
                "/tmp/report.json",
            ]
        )
        self.assertFalse(seal_args.write)
        self.assertFalse(evaluate_args.write)


if __name__ == "__main__":
    unittest.main()
