from __future__ import annotations

from datetime import datetime, timezone
from contextlib import closing
import itertools
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import (
    create_legal_performance_run,
    later_clock,
    opening_book_for_moves,
)
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.ledger import LedgerNotFoundError
from probability_lab.move_evidence import MoveEvidenceStore
from probability_lab.move_vocabulary import (
    MoveVocabularyParameters,
    derive_move_game_evidence,
)
from probability_lab.performance_replay import read_persisted_performance_runs


class AnalysisPipelineTests(unittest.TestCase):
    def test_unresolved_run_selection_does_not_install_pipeline_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            missing = "performance-analysis-run-v1:" + "f" * 64
            with self.assertRaises(LedgerNotFoundError):
                run_analysis_pipeline(
                    path,
                    run_ids=(missing,),
                    opening_book=book,
                    move_vocabulary=MoveVocabularyParameters(),
                    clock=later_clock,
                )
            with closing(sqlite3.connect(path)) as connection:
                tables = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
        self.assertNotIn("move_game_evidence_sets_v1", tables)
        self.assertNotIn("game_classification_evidence_sets_v1", tables)

    def test_pipeline_records_both_layers_and_replay_is_explicitly_existing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, engine = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            calls_after_engine_stage = tuple(engine.calls)
            vocabulary = MoveVocabularyParameters()

            first = run_analysis_pipeline(
                path,
                run_ids=(run_id,),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=later_clock,
            )
            clock_calls = 0

            def forbidden_clock():
                nonlocal clock_calls
                clock_calls += 1
                raise AssertionError("existing evidence must not request a new clock")

            second = run_analysis_pipeline(
                path,
                run_ids=(run_id,),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=forbidden_clock,
            )

        self.assertEqual(calls_after_engine_stage, tuple(engine.calls))
        self.assertEqual(1, first.inserted_games)
        self.assertEqual(0, first.error_games)
        self.assertEqual("inserted", first.games[0].move_vocabulary.status)
        self.assertEqual("inserted", first.games[0].chess_classification.status)
        self.assertEqual(1, second.existing_games)
        self.assertEqual("existing", second.games[0].move_vocabulary.status)
        self.assertEqual("existing", second.games[0].chess_classification.status)
        self.assertEqual(first.opening_corpus_id, book.corpus_id)
        self.assertEqual(first.move_vocabulary_id, vocabulary.vocabulary_id)
        self.assertEqual(0, clock_calls)

    def test_run_id_iterable_is_bounded_with_max_plus_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            with self.assertRaisesRegex(ValueError, "1-64"):
                run_analysis_pipeline(
                    path,
                    run_ids=itertools.repeat(run_id),
                    opening_book=book,
                    move_vocabulary=MoveVocabularyParameters(),
                    clock=later_clock,
                )

    def test_game_errors_are_audited_per_layer_without_false_completion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            result = run_analysis_pipeline(
                path,
                run_ids=(run_id,),
                opening_book=book,
                move_vocabulary=MoveVocabularyParameters(),
                clock=lambda: datetime(2025, 1, 1, tzinfo=timezone.utc),
            )

        self.assertEqual(1, result.error_games)
        game = result.games[0]
        self.assertEqual("error", game.status)
        self.assertEqual("error", game.move_vocabulary.status)
        self.assertEqual("error", game.chess_classification.status)
        self.assertIsNotNone(game.move_vocabulary.error_type)
        self.assertIsNotNone(game.chess_classification.error_type)
        self.assertEqual(0, result.inserted_games)

    def test_clock_failure_only_errors_the_missing_layer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            analysis = persisted.games[0]
            book = opening_book_for_moves(analysis.game.uci_game.moves)
            vocabulary = MoveVocabularyParameters()
            move_evidence = derive_move_game_evidence(
                analysis,
                source_run_id=run_id,
                engine_contract=persisted.engine,
                derived_at_utc=later_clock(),
                vocabulary=vocabulary,
            )
            MoveEvidenceStore(path).record(move_evidence)

            def failed_clock():
                raise RuntimeError("clock unavailable")

            result = run_analysis_pipeline(
                path,
                run_ids=(run_id,),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=failed_clock,
            )

        self.assertEqual(1, result.error_games)
        self.assertEqual("existing", result.games[0].move_vocabulary.status)
        self.assertEqual("error", result.games[0].chess_classification.status)
        self.assertIn(
            "clock unavailable",
            result.games[0].chess_classification.error_message or "",
        )

    def test_classification_derivation_failure_does_not_hide_move_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            with patch(
                "probability_lab.analysis_pipeline.derive_game_classification_evidence",
                side_effect=RuntimeError("classification derivation failed"),
            ):
                result = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=MoveVocabularyParameters(),
                    clock=later_clock,
                )

        self.assertEqual(1, result.error_games)
        self.assertEqual("inserted", result.games[0].move_vocabulary.status)
        self.assertEqual("error", result.games[0].chess_classification.status)
        self.assertIn(
            "classification derivation failed",
            result.games[0].chess_classification.error_message or "",
        )


if __name__ == "__main__":
    unittest.main()
