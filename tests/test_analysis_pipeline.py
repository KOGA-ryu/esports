from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from contextlib import closing
import itertools
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from analysis_integration_support import (
    LegalPositionEngine,
    create_legal_performance_run,
    later_clock,
    opening_book_for_moves,
)
from probability_lab import analysis_pipeline as pipeline
from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.classification_evidence import (
    derive_game_classification_evidence,
)
from probability_lab.ledger import LedgerNotFoundError
from probability_lab.move_evidence import MoveEvidenceStore
from probability_lab.move_vocabulary import (
    MoveVocabularyParameters,
    derive_move_game_evidence,
)
from probability_lab.performance_evidence import run_performance_source_batch
from probability_lab.performance_replay import read_persisted_performance_runs
from test_performance_evidence import RETRIEVED, USERNAME
from test_performance_source_contracts import _create_legacy


def _create_v2_legal_performance_run(path: Path, *, max_games: int = 2) -> str:
    _, bundle_id = _create_legacy(path)
    result = run_performance_source_batch(
        path,
        username=USERNAME,
        bundle_id=bundle_id,
        engine=LegalPositionEngine(),
        clock=lambda: RETRIEVED,
        max_games=max_games,
    )
    if result.run_id is None:
        raise AssertionError("v2 analysis pipeline fixture did not persist a run")
    return result.run_id


class AnalysisPipelineTests(unittest.TestCase):
    def test_selector_index_rejects_duplicate_and_oversized_rows(self) -> None:
        first = ("run-a", "game-a")
        second = ("run-b", "game-b")
        evidence_id = "move-game-evidence-v1:" + "a" * 64
        row = {
            "source_run_id": first[0],
            "source_run_id_byte_count": len(first[0]),
            "source_game_id": first[1],
            "source_game_id_byte_count": len(first[1]),
            "evidence_id": evidence_id,
            "evidence_id_byte_count": len(evidence_id),
        }
        with self.assertRaisesRegex(
            pipeline.AnalysisPipelineError, "contradictory"
        ):
            pipeline._selector_index(
                (row, row),  # type: ignore[arg-type]
                expected=frozenset((first, second)),
                layer="move-vocabulary",
                evidence_id_pattern=pipeline._MOVE_EVIDENCE_ID_RE,
            )

        oversized = dict(row)
        oversized["evidence_id"] = "x" * 513
        oversized["evidence_id_byte_count"] = 513
        with self.assertRaisesRegex(
            pipeline.AnalysisPipelineError, "contradictory"
        ):
            pipeline._selector_index(
                (oversized,),  # type: ignore[arg-type]
                expected=frozenset((first,)),
                layer="move-vocabulary",
                evidence_id_pattern=pipeline._MOVE_EVIDENCE_ID_RE,
            )

        malformed = dict(row)
        del malformed["evidence_id_byte_count"]
        with self.assertRaisesRegex(
            pipeline.AnalysisPipelineError, "row is malformed"
        ):
            pipeline._selector_index(
                (malformed,),  # type: ignore[arg-type]
                expected=frozenset((first,)),
                layer="move-vocabulary",
                evidence_id_pattern=pipeline._MOVE_EVIDENCE_ID_RE,
            )

        foreign = dict(row)
        foreign["source_run_id"] = second[0]
        foreign["source_run_id_byte_count"] = len(second[0])
        foreign["source_game_id"] = second[1]
        foreign["source_game_id_byte_count"] = len(second[1])
        with self.assertRaisesRegex(
            pipeline.AnalysisPipelineError, "contradictory"
        ):
            pipeline._selector_index(
                (foreign,),  # type: ignore[arg-type]
                expected=frozenset((first,)),
                layer="move-vocabulary",
                evidence_id_pattern=pipeline._MOVE_EVIDENCE_ID_RE,
            )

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

            persisted_bytes = path.read_bytes()
            with (
                patch(
                    "probability_lab.analysis_pipeline.derive_move_game_evidence",
                    wraps=derive_move_game_evidence,
                ) as move_derivation,
                patch(
                    "probability_lab.analysis_pipeline.derive_game_classification_evidence",
                    wraps=derive_game_classification_evidence,
                ) as classification_derivation,
            ):
                second = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=vocabulary,
                    clock=forbidden_clock,
                )
            replayed_bytes = path.read_bytes()

        self.assertEqual(calls_after_engine_stage, tuple(engine.calls))
        self.assertEqual(1, first.inserted_games)
        self.assertEqual(0, first.error_games)
        self.assertEqual("inserted", first.games[0].move_vocabulary.status)
        self.assertEqual("inserted", first.games[0].chess_classification.status)
        self.assertEqual(1, second.existing_games)
        self.assertEqual("existing", second.games[0].move_vocabulary.status)
        self.assertEqual("existing", second.games[0].chess_classification.status)
        self.assertEqual(
            first.games[0].move_vocabulary.evidence_id,
            second.games[0].move_vocabulary.evidence_id,
        )
        self.assertEqual(
            first.games[0].chess_classification.evidence_id,
            second.games[0].chess_classification.evidence_id,
        )
        self.assertEqual(first.opening_corpus_id, book.corpus_id)
        self.assertEqual(first.move_vocabulary_id, vocabulary.vocabulary_id)
        self.assertEqual(0, clock_calls)
        self.assertEqual(1, move_derivation.call_count)
        self.assertEqual(1, classification_derivation.call_count)
        self.assertEqual(persisted_bytes, replayed_bytes)

    def test_each_missing_layer_is_derived_exactly_once_with_one_clock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            vocabulary = MoveVocabularyParameters()
            clock_calls = 0

            def counted_clock():
                nonlocal clock_calls
                clock_calls += 1
                return later_clock()

            with (
                patch(
                    "probability_lab.analysis_pipeline.derive_move_game_evidence",
                    wraps=derive_move_game_evidence,
                ) as move_derivation,
                patch(
                    "probability_lab.analysis_pipeline.derive_game_classification_evidence",
                    wraps=derive_game_classification_evidence,
                ) as classification_derivation,
            ):
                result = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=vocabulary,
                    clock=counted_clock,
                )

        self.assertEqual(1, result.inserted_games)
        self.assertEqual(0, result.error_games)
        self.assertEqual(1, clock_calls)
        self.assertEqual(1, move_derivation.call_count)
        self.assertEqual(1, classification_derivation.call_count)

    def test_v2_pipeline_replay_count_is_constant_per_multi_game_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id = _create_v2_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            with (
                patch(
                    "probability_lab.move_evidence.read_persisted_performance_runs",
                    wraps=read_persisted_performance_runs,
                ) as move_replay,
                patch(
                    "probability_lab.classification_evidence.read_persisted_performance_runs",
                    wraps=read_persisted_performance_runs,
                ) as classification_replay,
                patch(
                    "probability_lab.analysis_pipeline.read_persisted_performance_runs",
                    wraps=read_persisted_performance_runs,
                ) as pipeline_replay,
            ):
                result = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=MoveVocabularyParameters(),
                    clock=later_clock,
                )

        self.assertEqual(2, result.inserted_games)
        self.assertEqual(0, result.error_games)
        self.assertEqual(2, move_replay.call_count)
        self.assertEqual(2, classification_replay.call_count)
        self.assertEqual(2, pipeline_replay.call_count)

    def test_batch_verifier_failure_is_bounded_to_its_layer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id = _create_v2_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            with patch.object(
                MoveEvidenceStore,
                "_validated_run_batch",
                side_effect=RuntimeError("move run replay failed"),
            ):
                result = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=MoveVocabularyParameters(),
                    clock=later_clock,
                )

        self.assertEqual(2, result.error_games)
        for game in result.games:
            self.assertEqual("error", game.move_vocabulary.status)
            self.assertIn(
                "move run replay failed", game.move_vocabulary.error_message or ""
            )
            self.assertEqual("inserted", game.chess_classification.status)

    def test_final_source_replay_must_equal_the_initial_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            replay_calls = 0

            def crossed_replay(*args, **kwargs):
                nonlocal replay_calls
                replay_calls += 1
                selected = read_persisted_performance_runs(*args, **kwargs)
                if replay_calls == 2:
                    return (
                        replace(
                            selected[0],
                            recorded_at_utc=(
                                selected[0].recorded_at_utc + timedelta(seconds=1)
                            ),
                        ),
                    )
                return selected

            with (
                patch(
                    "probability_lab.analysis_pipeline.read_persisted_performance_runs",
                    side_effect=crossed_replay,
                ),
                self.assertRaisesRegex(
                    pipeline.AnalysisPipelineError,
                    "sources changed during analysis persistence",
                ),
            ):
                run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=MoveVocabularyParameters(),
                    clock=later_clock,
                )

        self.assertEqual(2, replay_calls)

    def test_prefetch_rejects_an_oversized_persisted_root_selector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            book = opening_book_for_moves(
                persisted.games[0].game.uci_game.moves
            )
            vocabulary = MoveVocabularyParameters()
            run_analysis_pipeline(
                path,
                run_ids=(run_id,),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=later_clock,
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER move_game_evidence_sets_v1_append_only_update"
                )
                connection.execute(
                    "UPDATE move_game_evidence_sets_v1 SET evidence_id = ?",
                    ("x" * 513,),
                )
                connection.commit()

            with self.assertRaisesRegex(
                pipeline.AnalysisPipelineError, "selector is contradictory"
            ):
                run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=vocabulary,
                    clock=later_clock,
                )

    def test_existing_selector_cannot_hide_forged_root_or_child_rows(self) -> None:
        attacks = (
            (
                "move_game_evidence_sets_v1_append_only_update",
                "UPDATE move_game_evidence_sets_v1 "
                "SET source_engine_config_id = ?",
                ("forged-engine-config",),
                "move_vocabulary",
                "chess_classification",
            ),
            (
                "move_raw_facts_v1_append_only_update",
                "UPDATE move_raw_facts_v1 SET played_move_uci = ? WHERE ply = 1",
                ("h2h4",),
                "move_vocabulary",
                "chess_classification",
            ),
            (
                "game_classification_evidence_sets_v1_append_only_update",
                "UPDATE game_classification_evidence_sets_v1 "
                "SET source_engine_config_id = ?",
                ("forged-engine-config",),
                "chess_classification",
                "move_vocabulary",
            ),
            (
                "game_position_facts_v1_append_only_update",
                "UPDATE game_position_facts_v1 SET side_to_move = "
                "CASE side_to_move WHEN 'white' THEN 'black' ELSE 'white' END "
                "WHERE position_index = 0",
                (),
                "chess_classification",
                "move_vocabulary",
            ),
        )
        for trigger, statement, parameters, failed_layer, preserved_layer in attacks:
            with self.subTest(trigger=trigger), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "lab.sqlite3"
                run_id, _ = create_legal_performance_run(path)
                persisted = read_persisted_performance_runs(
                    path, run_ids=(run_id,)
                )[0]
                book = opening_book_for_moves(
                    persisted.games[0].game.uci_game.moves
                )
                vocabulary = MoveVocabularyParameters()
                run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=vocabulary,
                    clock=later_clock,
                )
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute(f"DROP TRIGGER {trigger}")
                    connection.execute(statement, parameters)
                    connection.commit()

                replay = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=vocabulary,
                    clock=later_clock,
                )

            self.assertEqual(1, replay.error_games)
            self.assertEqual(
                "error", getattr(replay.games[0], failed_layer).status
            )
            self.assertEqual(
                "existing", getattr(replay.games[0], preserved_layer).status
            )

    def test_existing_move_is_revalidated_while_missing_classification_runs_once(
        self,
    ) -> None:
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

            with (
                patch(
                    "probability_lab.analysis_pipeline.derive_move_game_evidence",
                    wraps=derive_move_game_evidence,
                ) as move_derivation,
                patch(
                    "probability_lab.analysis_pipeline.derive_game_classification_evidence",
                    wraps=derive_game_classification_evidence,
                ) as classification_derivation,
            ):
                result = run_analysis_pipeline(
                    path,
                    run_ids=(run_id,),
                    opening_book=book,
                    move_vocabulary=vocabulary,
                    clock=later_clock,
                )

        self.assertEqual(1, result.inserted_games)
        self.assertEqual("existing", result.games[0].move_vocabulary.status)
        self.assertEqual(
            "inserted", result.games[0].chess_classification.status
        )
        self.assertEqual(1, move_derivation.call_count)
        self.assertEqual(1, classification_derivation.call_count)

    def test_input_order_changes_only_execution_order_not_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.sqlite3"
            run_a, _ = create_legal_performance_run(source, game_offset=0)
            run_b, _ = create_legal_performance_run(source, game_offset=1)
            persisted = read_persisted_performance_runs(
                source, run_ids=(run_a, run_b)
            )
            book = opening_book_for_moves(
                persisted[0].games[0].game.uci_game.moves
            )
            vocabulary = MoveVocabularyParameters()
            run_analysis_pipeline(
                source,
                run_ids=(run_a, run_b),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=later_clock,
            )

            def forbidden_clock():
                raise AssertionError("covered order replay requested a clock")

            forward = run_analysis_pipeline(
                source,
                run_ids=(run_a, run_b),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=forbidden_clock,
            )
            reverse = run_analysis_pipeline(
                source,
                run_ids=(run_b, run_a),
                opening_book=book,
                move_vocabulary=vocabulary,
                clock=forbidden_clock,
            )

            def normalized(result):
                return tuple(
                    sorted(
                        (
                            game.source_run_id,
                            game.source_game_id,
                            game.move_vocabulary.evidence_id,
                            game.chess_classification.evidence_id,
                        )
                        for game in result.games
                    )
                )

            def roots(path):
                with closing(sqlite3.connect(path)) as connection:
                    return tuple(
                        connection.execute(
                            f"SELECT evidence_id, source_run_id, source_game_id, "
                            f"content_hash FROM {table} "
                            "ORDER BY source_run_id, source_game_id, evidence_id"
                        ).fetchall()
                        for table in (
                            "move_game_evidence_sets_v1",
                            "game_classification_evidence_sets_v1",
                        )
                    )

            forward_roots = roots(source)
            reverse_roots = roots(source)

        self.assertEqual((run_a, run_b), forward.requested_run_ids)
        self.assertEqual((run_b, run_a), reverse.requested_run_ids)
        self.assertEqual(normalized(forward), normalized(reverse))
        self.assertEqual(forward_roots, reverse_roots)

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
