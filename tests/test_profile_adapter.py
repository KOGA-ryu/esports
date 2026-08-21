from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import opening_book_for_moves, tree_snapshot
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.canonical import semantic_id
from probability_lab.descriptive_analysis import DescriptiveAnalysisError
from probability_lab.move_evidence import MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID
from probability_lab.move_vocabulary import MoveVocabularyParameters
from probability_lab.performance_evidence import run_performance_batch
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.domain import parse_utc_text, utc_text
from probability_lab.player_profiles import (
    MEASUREMENT_FORMULA,
    MEASUREMENT_FORMULA_ID,
    MeasurementStatus,
    OpeningEvidence,
    OpeningStatus,
    PlayerProfileConfig,
    PlayerProfileTarget,
    ProfileColor,
    ProfileOutcome,
    compile_player_profile,
)
from probability_lab import profile_adapter as profile_adapter_module
from probability_lab.profile_adapter import (
    PROFILE_AVAILABILITY_POLICY_VERSION,
    PROFILE_COMPETITION_CONTEXT_ID,
    PROFILE_RATED_EXCLUDED_STATUS,
    PROFILE_RATED_INCLUDED_STATUS,
    PROFILE_RATED_PARTITION_CONTRACT_VERSION,
    PROFILE_SOURCE_AUTHORITY_ID,
    ProfileAdapterBounds,
    ProfileAdapterError,
    ProfileAdapterSelection,
    build_profile_metric_vocabulary,
    read_player_profile_observations,
)
from test_descriptive_analysis import _VariedLegalEngine, _create_derived_store
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    RETRIEVED,
    USERNAME,
    _create_source_store,
)


def _bounds(**overrides: int) -> ProfileAdapterBounds:
    values = {
        "max_runs": 4,
        "max_games": 10,
        "max_moves": 100,
        "max_positions": 120,
        "max_opening_rows": 100,
        "max_groups": 100,
    }
    values.update(overrides)
    return ProfileAdapterBounds(**values)


def _fixture(path: Path):
    run_id, move_vocabulary_id, opening_corpus_id = _create_derived_store(path)
    run = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    book = opening_book_for_moves(run.games[0].game.uci_game.moves)
    selection = ProfileAdapterSelection(
        source_run_ids=(run_id,),
        tracked_username=run.username.casefold(),
        expected_engine_config_id=run.engine.config_id,
        move_vocabulary_id=move_vocabulary_id,
        opening_corpus_id=opening_corpus_id,
        expected_rated=True,
    )
    return run, book, selection


def _read(path: Path):
    run, book, selection = _fixture(path)
    batch = read_player_profile_observations(
        path,
        selection=selection,
        opening_book=book,
        bounds=_bounds(),
    )
    return run, book, selection, batch


def _mixed_rated_fixture(path: Path):
    payload = json.loads(MONTH_JSON.read_text())
    payload["games"][1]["rated"] = False
    json_id, _, _ = _create_source_store(
        path,
        json_body=json.dumps(payload, separators=(",", ":")).encode(),
        pgn_body=MONTH_PGN.read_bytes(),
    )
    result = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=json_id,
        engine=_VariedLegalEngine(),
        clock=lambda: RETRIEVED,
        max_games=2,
    )
    assert result.run_id is not None
    run = read_persisted_performance_runs(path, run_ids=(result.run_id,))[0]
    book = opening_book_for_moves(run.games[0].game.uci_game.moves)
    vocabulary = MoveVocabularyParameters()
    pipeline = run_analysis_pipeline(
        path,
        run_ids=(run.run_id,),
        opening_book=book,
        move_vocabulary=vocabulary,
        clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    assert pipeline.error_games == 0
    selection = ProfileAdapterSelection(
        source_run_ids=(run.run_id,),
        tracked_username=run.username.casefold(),
        expected_engine_config_id=run.engine.config_id,
        move_vocabulary_id=vocabulary.vocabulary_id,
        opening_corpus_id=book.corpus_id,
        expected_rated=True,
    )
    return run, book, selection


def _config(batch) -> PlayerProfileConfig:
    return PlayerProfileConfig(
        metric_vocabulary_id=batch.vocabulary.metric_vocabulary_id,
        source_authority_id=PROFILE_SOURCE_AUTHORITY_ID,
        environment=batch.observations[0].environment,
        competition_context_id=PROFILE_COMPETITION_CONTEXT_ID,
        rated=batch.selection.expected_rated,
        normalized_control_policy_id=batch.observations[0].normalized_control_policy_id,
        rating_authority_id="rating-authority:deliberately-absent-v1",
        rating_pool_id="rating-pool:deliberately-absent-v1",
        rating_context_id="rating-context:deliberately-absent-v1",
        opening_vocabulary_id=batch.vocabulary.opening_vocabulary_id,
        opening_corpus_id=batch.vocabulary.opening_corpus_id,
        opening_classifier_id=batch.vocabulary.opening_classifier_id,
        metric_specs=batch.vocabulary.metric_specs,
        global_prior_strength=2.0,
        segment_prior_strength=2.0,
    )


def _target_from_observation(
    observation,
    *,
    event_start_utc,
    event_id: str = "profile-target-event:test-v1",
):
    return PlayerProfileTarget(
        target_id="profile-target:test-v1",
        event_id=event_id,
        source_authority_id=observation.source_authority_id,
        player_id=observation.player_id,
        opponent_id=observation.opponent_id,
        event_start_utc=event_start_utc,
        environment=observation.environment,
        competition_context_id=observation.competition_context_id,
        rated=observation.rated,
        normalized_control_policy_id=observation.normalized_control_policy_id,
        normalized_control_id=observation.normalized_control_id,
        color=observation.color,
        opening=OpeningEvidence(
            status=OpeningStatus.MISSING,
            opening_vocabulary_id=observation.opening.opening_vocabulary_id,
            opening_corpus_id=observation.opening.opening_corpus_id,
            opening_classifier_id=observation.opening.opening_classifier_id,
            reason="pregame-opening-unavailable",
        ),
        player_rating_evidence=None,
        opponent_rating_evidence=None,
    )


class ProfileAdapterTests(unittest.TestCase):
    def test_private_replay_witness_is_lexical_and_exactly_batch_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "analysis.sqlite3"
            _, book, selection = _fixture(path)
            with (
                profile_adapter_module._capture_profile_observation_replay_witnesses()
                as captured
            ):
                batch = read_player_profile_observations(
                    path,
                    selection=selection,
                    opening_book=book,
                    bounds=_bounds(),
                )
                self.assertEqual(1, len(captured))
                witness = captured[0]
                self.assertIs(batch, witness.batch)
                self.assertEqual(selection.source_run_ids, tuple(
                    item.run_id for item in witness.runs
                ))
                self.assertEqual(
                    {
                        (item.source_run_id, item.source_game_id)
                        for item in batch.verified_lineage
                    },
                    set(witness.derived_by_key()),
                )

            read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=_bounds(),
            )
            self.assertEqual(1, len(captured))

    def test_opening_corpus_is_indexed_once_for_the_whole_selected_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(path)
            with patch.object(
                profile_adapter_module,
                "_index_opening_records",
                wraps=profile_adapter_module._index_opening_records,
            ) as index_records:
                batch = read_player_profile_observations(
                    path,
                    selection=selection,
                    opening_book=book,
                    bounds=_bounds(),
                )

        self.assertEqual(2, len(batch.observations))
        self.assertEqual(1, index_records.call_count)

    def test_exact_read_is_chronological_read_only_and_lineage_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            run, book, selection = _fixture(path)
            before = tree_snapshot(root)
            first = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=_bounds(),
            )
            second = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=_bounds(),
            )
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(first, second)
        self.assertEqual(first.batch_id, second.batch_id)
        self.assertEqual(2, len(first.observations))
        self.assertEqual(
            tuple(sorted(item.event_start_utc for item in first.observations)),
            tuple(item.event_start_utc for item in first.observations),
        )
        self.assertEqual(selection.tracked_username, first.observations[0].player_id)
        self.assertEqual(
            {selection.expected_engine_config_id},
            {item.engine_config_id for item in first.lineage},
        )
        self.assertEqual(
            {item.game.source_game_id for game_run in (run,) for item in game_run.games},
            {item.source_game_id for item in first.lineage},
        )
        self.assertTrue(PROFILE_AVAILABILITY_POLICY_VERSION.endswith("-v1"))
        games_by_event = {
            semantic_id(
                "chess-game-event-v1",
                {"source_game_id": game.game.source_game_id},
            ): game.game
            for game in run.games
        }
        for observation in first.observations:
            self.assertIsNone(observation.player_rating_evidence)
            self.assertIsNone(observation.opponent_rating_evidence)
            self.assertEqual(52, len(observation.measurements))
            self.assertGreaterEqual(
                observation.observed_at_utc,
                max(
                    games_by_event[observation.event_id].end_time_utc,
                    games_by_event[observation.event_id].json_source_retrieved_at_utc,
                    games_by_event[observation.event_id].pgn_source_retrieved_at_utc,
                    run.recorded_at_utc,
                ),
            )

    def test_mixed_run_is_fully_verified_then_partitioned_per_game(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            run, book, selection = _mixed_rated_fixture(path)
            before = tree_snapshot(root)
            rated = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=_bounds(),
            )
            repeated = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=_bounds(),
            )
            unrated = read_player_profile_observations(
                path,
                selection=replace(selection, expected_rated=False),
                opening_book=book,
                bounds=_bounds(),
            )
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(rated, repeated)
        self.assertEqual(rated.batch_id, repeated.batch_id)
        self.assertEqual(
            PROFILE_RATED_PARTITION_CONTRACT_VERSION,
            rated.rated_partition.contract_version,
        )
        self.assertEqual(
            (2, 1, 1),
            (
                rated.rated_partition.verified_game_count,
                rated.rated_partition.included_game_count,
                rated.rated_partition.excluded_game_count,
            ),
        )
        rated_games = {
            item.game.source_game_id: item.game.rated for item in run.games
        }
        self.assertEqual(
            {
                game_id for game_id, is_rated in rated_games.items() if is_rated
            },
            set(rated.rated_partition.included_game_ids),
        )
        self.assertEqual(
            {
                game_id for game_id, is_rated in rated_games.items() if not is_rated
            },
            set(rated.rated_partition.excluded_game_ids),
        )
        self.assertEqual(
            {PROFILE_RATED_INCLUDED_STATUS, PROFILE_RATED_EXCLUDED_STATUS},
            {item.decision_status for item in rated.rated_partition.entries},
        )
        self.assertEqual(1, len(rated.observations))
        self.assertTrue(rated.observations[0].rated)
        self.assertEqual(
            set(rated.rated_partition.included_game_ids),
            {item.source_game_id for item in rated.lineage},
        )
        self.assertEqual(
            set(rated.rated_partition.included_game_ids),
            set(unrated.rated_partition.excluded_game_ids),
        )
        self.assertEqual(
            set(rated.rated_partition.excluded_game_ids),
            set(unrated.rated_partition.included_game_ids),
        )
        self.assertEqual(1, len(unrated.observations))
        self.assertFalse(unrated.observations[0].rated)
        self.assertNotEqual(
            rated.rated_partition.partition_id,
            unrated.rated_partition.partition_id,
        )
        self.assertNotEqual(rated.batch_id, unrated.batch_id)
        mapping = rated.rated_partition.to_mapping()
        self.assertEqual(
            rated.rated_partition.partition_id,
            mapping["partition_id"],
        )
        self.assertEqual(
            [item.entry_id for item in rated.rated_partition.entries],
            [item["entry_id"] for item in mapping["entries"]],
        )
        self.assertEqual(
            json.dumps(mapping, sort_keys=True, separators=(",", ":")),
            json.dumps(
                rated.rated_partition.to_mapping(),
                sort_keys=True,
                separators=(",", ":"),
            ),
        )

    def test_excluded_game_still_passes_full_lineage_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _mixed_rated_fixture(path)
            original = profile_adapter_module._require_exact_lineage
            verified_rated_statuses: list[bool] = []

            def verify(**kwargs):
                verified_rated_statuses.append(kwargs["analysis"].game.rated)
                return original(**kwargs)

            with patch.object(
                profile_adapter_module,
                "_require_exact_lineage",
                side_effect=verify,
            ):
                batch = read_player_profile_observations(
                    path,
                    selection=selection,
                    opening_book=book,
                    bounds=_bounds(),
                )

        self.assertEqual([True, False], sorted(verified_rated_statuses, reverse=True))
        self.assertEqual(2, batch.rated_partition.verified_game_count)
        self.assertEqual(1, len(batch.observations))

    def test_all_excluded_selection_retains_complete_verified_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run, book, selection = _fixture(path)
            batch = read_player_profile_observations(
                path,
                selection=replace(selection, expected_rated=False),
                opening_book=book,
                bounds=_bounds(),
            )

        self.assertTrue(all(item.game.rated for item in run.games))
        self.assertEqual(
            (2, 0, 2),
            (
                batch.rated_partition.verified_game_count,
                batch.rated_partition.included_game_count,
                batch.rated_partition.excluded_game_count,
            ),
        )
        self.assertEqual(2, len(batch.verified_lineage))
        self.assertEqual((), batch.lineage)
        self.assertEqual((), batch.observations)
        self.assertEqual(
            {item.game.source_game_id for item in run.games},
            set(batch.rated_partition.excluded_game_ids),
        )

    def test_forged_or_partial_rated_partitions_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _mixed_rated_fixture(path)
            batch = read_player_profile_observations(
                path,
                selection=selection,
                opening_book=book,
                bounds=_bounds(),
            )

        included = next(
            item for item in batch.rated_partition.entries if item.included
        )
        excluded = next(
            item for item in batch.rated_partition.entries if not item.included
        )
        with self.assertRaisesRegex(ProfileAdapterError, "decision disagrees"):
            replace(excluded, decision_status=PROFILE_RATED_INCLUDED_STATUS)
        with self.assertRaisesRegex(ProfileAdapterError, "counts differ"):
            replace(
                batch.rated_partition,
                entries=(included,),
            )

        partial = replace(
            batch.rated_partition,
            verified_game_count=1,
            excluded_game_count=0,
            entries=(included,),
        )
        with self.assertRaisesRegex(ProfileAdapterError, "verified lineage count"):
            replace(batch, rated_partition=partial)

        forged_entry = replace(
            excluded,
            verified_lineage_id="profile-evidence-lineage-v1:" + "0" * 64,
        )
        forged_partition = replace(
            batch.rated_partition,
            entries=tuple(
                sorted(
                    (included, forged_entry),
                    key=lambda item: (item.source_run_id, item.source_game_id),
                )
            ),
        )
        with self.assertRaisesRegex(ProfileAdapterError, "complete verified lineage"):
            replace(batch, rated_partition=forged_partition)

    def test_metric_formulas_denominators_and_closed_nulls_are_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, _, _, batch = _read(path)

        vocabulary = batch.vocabulary
        self.assertEqual(10, len(vocabulary.metric_specs))
        self.assertEqual(
            {
                "advantage_conversion_rate",
                "best_move_agreement_rate",
                "inaccuracy_rate",
                "mean_wdl_loss",
                "missed_forced_mate_rate",
                "missed_winning_advantage_rate",
                "mistake_rate",
                "punishment_rate",
                "recovery_rate",
                "severe_error_rate",
            },
            {item.name for item in vocabulary.metric_specs},
        )
        self.assertTrue(
            all(
                item.formula_id == MEASUREMENT_FORMULA_ID
                and item.formula == MEASUREMENT_FORMULA
                for item in vocabulary.metric_specs
            )
        )
        first = batch.observations[0]
        cells = {(item.metric_name, item.phase): item for item in first.measurements}
        mean = cells[("mean_wdl_loss", "board-opening")]
        self.assertEqual(MeasurementStatus.OBSERVED, mean.status)
        self.assertEqual((700_000.0, 2_000_000.0, 0.35), (
            mean.numerator,
            mean.denominator,
            mean.value,
        ))
        conversion = cells[("advantage_conversion_rate", None)]
        self.assertEqual(MeasurementStatus.OBSERVED, conversion.status)
        self.assertEqual((0.0, 1.0, 0.0, None), (
            conversion.numerator,
            conversion.denominator,
            conversion.value,
            conversion.reason,
        ))
        punishment = cells[("punishment_rate", None)]
        self.assertEqual(MeasurementStatus.NOT_APPLICABLE, punishment.status)
        self.assertEqual("opportunity-not-triggered", punishment.reason)
        self.assertIsNone(punishment.numerator)
        no_moves = cells[("severe_error_rate", "board-middlegame")]
        self.assertEqual(MeasurementStatus.NOT_APPLICABLE, no_moves.status)
        self.assertEqual("bucket-has-no-player-moves", no_moves.reason)
        self.assertIsNone(no_moves.value)

        black = batch.observations[1]
        self.assertIs(ProfileColor.BLACK, black.color)
        self.assertIs(ProfileOutcome.LOSS, black.outcome)
        self.assertEqual("opponent-two", black.opponent_id)
        black_cells = {
            (item.metric_name, item.phase): item for item in black.measurements
        }
        black_wdl = black_cells[("mean_wdl_loss", "board-opening")]
        self.assertEqual(
            (300_000.0, 3_000_000.0, 0.1),
            (black_wdl.numerator, black_wdl.denominator, black_wdl.value),
        )

    def test_strict_pregame_boundary_excludes_own_and_not_yet_available_facts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, _, _, batch = _read(path)

        target_game = batch.observations[1]
        at_game_start = _target_from_observation(
            target_game,
            event_start_utc=target_game.event_start_utc,
            event_id=target_game.event_id,
        )
        pregame = compile_player_profile(batch.observations, at_game_start, _config(batch))
        self.assertEqual((), pregame.eligible_observation_ids)
        self.assertEqual(1, pregame.same_event_count)
        self.assertEqual(
            (target_game.observation_id,),
            pregame.same_event_observation_ids,
        )

        equal_to_availability = _target_from_observation(
            target_game,
            event_start_utc=max(item.observed_at_utc for item in batch.observations),
        )
        equal = compile_player_profile(
            batch.observations,
            equal_to_availability,
            _config(batch),
        )
        self.assertEqual((), equal.eligible_observation_ids)

        after_availability = _target_from_observation(
            target_game,
            event_start_utc=(
                max(item.observed_at_utc for item in batch.observations)
                + timedelta(microseconds=1)
            ),
        )
        after = compile_player_profile(
            batch.observations,
            after_availability,
            _config(batch),
        )
        self.assertEqual(2, len(after.eligible_observation_ids))

    def test_exact_engine_book_rated_and_v2_guards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(path)
            with self.assertRaisesRegex(ProfileAdapterError, "different engine"):
                read_player_profile_observations(
                    path,
                    selection=replace(
                        selection,
                        expected_engine_config_id=(
                            "performance-engine-config-v1:" + "0" * 64
                        ),
                    ),
                    opening_book=book,
                    bounds=_bounds(),
                )

    def test_derived_evidence_must_follow_performance_run_recording(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                trigger = connection.execute(
                    "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?",
                    ("performance_analysis_runs_v1_append_only_update",),
                ).fetchone()
                self.assertIsNotNone(trigger)
                latest_derived = connection.execute(
                    "SELECT max(derived_at_utc) FROM move_game_evidence_sets_v1"
                ).fetchone()[0]
                later = parse_utc_text(str(latest_derived), "latest_derived") + timedelta(
                    days=1
                )
                connection.execute(
                    "DROP TRIGGER performance_analysis_runs_v1_append_only_update"
                )
                connection.execute(
                    "UPDATE performance_analysis_runs_v1 SET recorded_at_utc = ? WHERE run_id = ?",
                    (utc_text(later), selection.source_run_ids[0]),
                )
                connection.execute(str(trigger["sql"]))
                connection.commit()
            with self.assertRaisesRegex(ProfileAdapterError, "predates.*performance run"):
                read_player_profile_observations(
                    path,
                    selection=selection,
                    opening_book=book,
                    bounds=_bounds(),
                )
            # Even when every game would be excluded by the rated filter, the
            # complete selected run must still pass operational-lineage checks.
            with self.assertRaisesRegex(ProfileAdapterError, "predates.*performance run"):
                read_player_profile_observations(
                    path,
                    selection=replace(selection, expected_rated=False),
                    opening_book=book,
                    bounds=_bounds(),
                )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DELETE FROM schema_migrations WHERE migration_id = ?",
                    (MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
                )
                connection.commit()
            with self.assertRaisesRegex(DescriptiveAnalysisError, "v1 and v2"):
                read_player_profile_observations(
                    path,
                    selection=selection,
                    opening_book=book,
                    bounds=_bounds(),
                )

    def test_public_values_reject_forged_vocabulary_bounds_and_batch_shape(self) -> None:
        engine = "performance-engine-config-v1:" + "a" * 64
        move = "move-vocabulary-v1:" + "b" * 64
        corpus = "opening-corpus-v1:" + "c" * 64
        vocabulary = build_profile_metric_vocabulary(
            engine_config_id=engine,
            move_vocabulary_id=move,
            opening_corpus_id=corpus,
        )
        with self.assertRaisesRegex(ProfileAdapterError, "metric definitions"):
            replace(vocabulary, metric_specs=vocabulary.metric_specs[:-1])
        with self.assertRaisesRegex(ProfileAdapterError, "max_games"):
            _bounds(max_games=True)
        with self.assertRaisesRegex(ProfileAdapterError, "canonical sorted"):
            ProfileAdapterSelection(
                source_run_ids=(
                    "performance-analysis-run-v1:" + "b" * 64,
                    "performance-analysis-run-v1:" + "a" * 64,
                ),
                tracked_username="player",
                expected_engine_config_id=engine,
                move_vocabulary_id=move,
                opening_corpus_id=corpus,
                expected_rated=True,
            )
        with self.assertRaisesRegex(ProfileAdapterError, "immutable tuple"):
            ProfileAdapterSelection(
                source_run_ids=["performance-analysis-run-v1:" + "a" * 64],  # type: ignore[arg-type]
                tracked_username="player",
                expected_engine_config_id=engine,
                move_vocabulary_id=move,
                opening_corpus_id=corpus,
                expected_rated=True,
            )
        with self.assertRaisesRegex(ProfileAdapterError, "fixed run bound"):
            ProfileAdapterSelection(
                source_run_ids=tuple(
                    f"performance-analysis-run-v1:{index:064x}" for index in range(65)
                ),
                tracked_username="player",
                expected_engine_config_id=engine,
                move_vocabulary_id=move,
                opening_corpus_id=corpus,
                expected_rated=True,
            )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, _, _, batch = _read(path)
        with self.assertRaisesRegex(ProfileAdapterError, "exact evidence configuration"):
            replace(
                batch.lineage[0],
                metric_vocabulary_id="profile-metric-vocabulary-v1:" + "0" * 64,
            )
        first, second = batch.observations
        repeated_event = replace(
            second,
            event_id=first.event_id,
            source_record_id=first.source_record_id,
        )
        with self.assertRaisesRegex(ProfileAdapterError, "canonical event exactly once"):
            replace(batch, observations=(first, repeated_event))

    def test_duplicate_source_game_revision_is_rejected_at_partition_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, _, _, batch = _read(path)

        lineage = batch.lineage[0]
        revised_lineage = replace(
            lineage,
            source_run_id="performance-analysis-run-v1:" + "f" * 64,
        )
        entry = next(
            item
            for item in batch.rated_partition.entries
            if item.source_game_id == lineage.source_game_id
        )
        revised_entry = replace(
            entry,
            source_run_id=revised_lineage.source_run_id,
            verified_lineage_id=revised_lineage.lineage_id,
        )
        with self.assertRaisesRegex(ProfileAdapterError, "repeats a verified game"):
            replace(
                batch.rated_partition,
                source_run_ids=tuple(
                    sorted((lineage.source_run_id, revised_lineage.source_run_id))
                ),
                verified_game_count=batch.rated_partition.verified_game_count + 1,
                included_game_count=batch.rated_partition.included_game_count + 1,
                entries=tuple(
                    sorted(
                        (*batch.rated_partition.entries, revised_entry),
                        key=lambda item: (item.source_run_id, item.source_game_id),
                    )
                ),
            )

    def test_selection_count_must_fit_caller_bound_before_database_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, selection = _fixture(path)
            extra = "performance-analysis-run-v1:" + "f" * 64
            expanded = replace(
                selection,
                source_run_ids=tuple(sorted((*selection.source_run_ids, extra))),
            )
            with self.assertRaisesRegex(ProfileAdapterError, "selection exceeds"):
                read_player_profile_observations(
                    path,
                    selection=expanded,
                    opening_book=book,
                    bounds=_bounds(max_runs=1),
                )

    def test_every_operational_timestamp_is_bound_into_source_and_batch_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, _, _, batch = _read(path)

        base_lineage = batch.lineage[0]
        event_id = semantic_id(
            "chess-game-event-v1",
            {"source_game_id": base_lineage.source_game_id},
        )
        base_observation = next(
            item for item in batch.observations if item.event_id == event_id
        )
        fields = (
            "game_end_utc",
            "json_source_retrieved_at_utc",
            "pgn_source_retrieved_at_utc",
            "performance_run_recorded_at_utc",
            "move_derived_at_utc",
            "classification_derived_at_utc",
        )
        for field in fields:
            with self.subTest(field=field):
                delta = (
                    timedelta(microseconds=1)
                    if field == "performance_run_recorded_at_utc"
                    else -timedelta(microseconds=1)
                )
                values = {field: getattr(base_lineage, field) + delta}
                values["observed_at_utc"] = max(
                    values.get("game_end_utc", base_lineage.game_end_utc),
                    values.get(
                        "json_source_retrieved_at_utc",
                        base_lineage.json_source_retrieved_at_utc,
                    ),
                    values.get(
                        "pgn_source_retrieved_at_utc",
                        base_lineage.pgn_source_retrieved_at_utc,
                    ),
                    values.get(
                        "performance_run_recorded_at_utc",
                        base_lineage.performance_run_recorded_at_utc,
                    ),
                    values.get("move_derived_at_utc", base_lineage.move_derived_at_utc),
                    values.get(
                        "classification_derived_at_utc",
                        base_lineage.classification_derived_at_utc,
                    ),
                )
                changed_lineage = replace(base_lineage, **values)
                self.assertNotEqual(base_lineage.lineage_id, changed_lineage.lineage_id)
                changed_source_id = changed_lineage.source_record_id(
                    base_observation.player_id
                )
                self.assertNotEqual(base_observation.source_record_id, changed_source_id)
                changed_observation = replace(
                    base_observation,
                    source_record_id=changed_source_id,
                    observed_at_utc=changed_lineage.observed_at_utc,
                )
                changed_lineages = tuple(
                    sorted(
                        (
                            changed_lineage
                            if item.source_game_id == base_lineage.source_game_id
                            else item
                            for item in batch.lineage
                        ),
                        key=lambda item: item.source_game_id,
                    )
                )
                changed_observations = tuple(
                    sorted(
                        (
                            changed_observation
                            if item.event_id == base_observation.event_id
                            else item
                            for item in batch.observations
                        ),
                        key=lambda item: (
                            item.event_start_utc,
                            item.event_id,
                            item.source_record_id,
                        ),
                    )
                )
                changed_partition_entries = tuple(
                    replace(
                        item,
                        verified_lineage_id=changed_lineage.lineage_id,
                    )
                    if item.source_game_id == base_lineage.source_game_id
                    else item
                    for item in batch.rated_partition.entries
                )
                changed_partition = replace(
                    batch.rated_partition,
                    entries=changed_partition_entries,
                )
                changed_verified_lineage = tuple(
                    changed_lineage
                    if item.source_game_id == base_lineage.source_game_id
                    else item
                    for item in batch.verified_lineage
                )
                changed_batch = replace(
                    batch,
                    rated_partition=changed_partition,
                    verified_lineage=changed_verified_lineage,
                    lineage=changed_lineages,
                    observations=changed_observations,
                )
                self.assertNotEqual(batch.batch_id, changed_batch.batch_id)
                self.assertEqual(
                    base_observation.measurements,
                    changed_observation.measurements,
                )


if __name__ == "__main__":
    unittest.main()
