from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import os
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
    unknown_opening_book,
)
from probability_lab.classification_evidence import (
    CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    ClassificationEvidenceError,
    ClassificationEvidenceStore,
    _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH,
    _ValidatedClassificationEvidenceRunBatch,
    _INSERT_GUARD_KEYS,
    _row_hash,
    derive_game_classification_evidence,
    read_classification_evidence,
    resolve_classification_evidence_ids,
)
from probability_lab.performance_evidence import run_performance_source_batch
from probability_lab.performance_replay import (
    PerformanceReplayError,
    performance_row_content_hash,
    read_persisted_performance_runs,
)
from test_performance_evidence import RETRIEVED, USERNAME, _raw_path
from test_performance_source_contracts import _create_legacy


def _fixture(path: Path):
    run_id, _ = create_legal_performance_run(path)
    persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    analysis = persisted.games[0]
    book = opening_book_for_moves(analysis.game.uci_game.moves)
    evidence = derive_game_classification_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        book=book,
        derived_at_utc=later_clock(),
    )
    return persisted, analysis, book, evidence


def _run_batch_fixture(path: Path):
    _, bundle_id = _create_legacy(path)
    result = run_performance_source_batch(
        path,
        username=USERNAME,
        bundle_id=bundle_id,
        engine=LegalPositionEngine(),
        clock=lambda: RETRIEVED,
        max_games=2,
    )
    assert result.run_id is not None
    run_id = result.run_id
    persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    if persisted.source_receipt is None:
        raise AssertionError("batch fixture requires a v2 run")
    book = opening_book_for_moves(persisted.games[0].game.uci_game.moves)
    evidence_pairs = tuple(
        (
            derive_game_classification_evidence(
                analysis,
                source_run_id=run_id,
                engine_contract=persisted.engine,
                book=book,
                derived_at_utc=later_clock(),
            ),
            analysis,
        )
        for analysis in persisted.games
    )
    return persisted, book, evidence_pairs


class ClassificationEvidenceTests(unittest.TestCase):
    def test_validated_run_batch_replays_once_for_writes_and_once_at_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, pairs = _run_batch_fixture(path)
            store = ClassificationEvidenceStore(path)
            with patch(
                "probability_lab.classification_evidence.read_persisted_performance_runs",
                wraps=read_persisted_performance_runs,
            ) as replay:
                with store._validated_run_batch(pairs, book=book):
                    first = store.record(
                        pairs[0][0], source_analysis=pairs[0][1], book=book
                    )
                    second = store.record(
                        pairs[1][0], source_analysis=pairs[1][1], book=book
                    )

            self.assertEqual(2, replay.call_count)
            self.assertEqual(1, first["evidence_set"])
            self.assertEqual(1, second["evidence_set"])

    def test_validated_run_batch_requires_exact_identities_and_rejects_forgery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, pairs = _run_batch_fixture(path)
            store = ClassificationEvidenceStore(path)
            evidence, analysis = pairs[0]
            equal_evidence = replace(evidence)
            equal_analysis = replace(analysis)
            equal_book = opening_book_for_moves(analysis.game.uci_game.moves)
            other_store = ClassificationEvidenceStore(path)

            with store._validated_run_batch((pairs[0],), book=book):
                active = _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.get()
                assert active is not None
                forged = _ValidatedClassificationEvidenceRunBatch(
                    store=active.store,
                    run_id=active.run_id,
                    book=active.book,
                    expected_pairs=active.expected_pairs,
                    remaining_source_game_ids=set(active.remaining_source_game_ids),
                    generation_receipt=active.generation_receipt,
                    entry_persisted_run=active.entry_persisted_run,
                )
                bypass = object.__new__(_ValidatedClassificationEvidenceRunBatch)
                for name in (
                    "store",
                    "run_id",
                    "book",
                    "expected_pairs",
                    "remaining_source_game_ids",
                    "generation_receipt",
                    "entry_persisted_run",
                ):
                    object.__setattr__(bypass, name, getattr(active, name))

                attempts = (
                    (store, equal_evidence, analysis, book, "outside"),
                    (store, evidence, equal_analysis, book, "outside"),
                    (store, evidence, analysis, equal_book, "another book"),
                    (other_store, evidence, analysis, book, "another store"),
                )
                for target_store, item_evidence, item_analysis, item_book, error in attempts:
                    with self.subTest(error=error):
                        with self.assertRaisesRegex(ClassificationEvidenceError, error):
                            target_store.record(
                                item_evidence,
                                source_analysis=item_analysis,
                                book=item_book,
                            )

                for forged_batch in (forged, bypass, replace(active)):
                    token = _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.set(forged_batch)
                    try:
                        with self.assertRaisesRegex(
                            ClassificationEvidenceError, "untrusted"
                        ):
                            store.record(
                                evidence, source_analysis=analysis, book=book
                            )
                    finally:
                        _ACTIVE_CLASSIFICATION_EVIDENCE_RUN_BATCH.reset(token)

                counts = store.record(evidence, source_analysis=analysis, book=book)
                with self.assertRaisesRegex(
                    ClassificationEvidenceError, "already consumed"
                ):
                    store.record(evidence, source_analysis=analysis, book=book)

            with self.assertRaisesRegex(ClassificationEvidenceError, "untrusted|expired"):
                active.consume(store, evidence, analysis, book)
        self.assertEqual(1, counts["evidence_set"])

    def test_validated_run_batch_rejects_mixed_duplicate_out_of_batch_and_oversize_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            _, book, pairs = _run_batch_fixture(path)
            store = ClassificationEvidenceStore(path)
            other_run_id, _ = create_legal_performance_run(
                root / "other.sqlite3",
                game_offset=1,
            )
            other = read_persisted_performance_runs(
                root / "other.sqlite3", run_ids=(other_run_id,)
            )[0]
            other_analysis = other.games[0]
            other_evidence = derive_game_classification_evidence(
                other_analysis,
                source_run_id=other.run_id,
                engine_contract=other.engine,
                book=book,
                derived_at_utc=later_clock(),
            )
            with self.assertRaisesRegex(ClassificationEvidenceError, "requires one v2"):
                with store._validated_run_batch(
                    ((other_evidence, other_analysis),), book=book
                ):
                    self.fail("v1 source run was admitted")
            with self.assertRaisesRegex(ClassificationEvidenceError, "mixes source runs"):
                with store._validated_run_batch(
                    (pairs[0], (other_evidence, other_analysis)), book=book
                ):
                    self.fail("mixed source runs were admitted")
            with self.assertRaisesRegex(ClassificationEvidenceError, "repeats a source game"):
                with store._validated_run_batch((pairs[0], pairs[0]), book=book):
                    self.fail("duplicate game was admitted")
            with self.assertRaisesRegex(ClassificationEvidenceError, "batch exceeds"):
                with store._validated_run_batch(
                    tuple(pairs[0] for _ in range(101)), book=book
                ):
                    self.fail("oversize batch was admitted")
            with self.assertRaisesRegex(ClassificationEvidenceError, "batch exceeds"):
                with store._validated_run_batch((), book=book):
                    self.fail("empty batch was admitted")
            with self.assertRaisesRegex(ClassificationEvidenceError, "pair is invalid"):
                with store._validated_run_batch(((pairs[0][0], "not-analysis"),), book=book):
                    self.fail("malformed pair was admitted")
            with self.assertRaisesRegex(ClassificationEvidenceError, "outside"):
                with store._validated_run_batch((pairs[0],), book=book):
                    store.record(pairs[1][0], source_analysis=pairs[1][1], book=book)
            with self.assertRaisesRegex(ClassificationEvidenceError, "before every"):
                with store._validated_run_batch((pairs[0],), book=book):
                    pass

    def test_public_singleton_record_keeps_complete_v2_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, book, pairs = _run_batch_fixture(path)
            store = ClassificationEvidenceStore(path)
            with patch(
                "probability_lab.classification_evidence.read_persisted_performance_runs",
                wraps=read_persisted_performance_runs,
            ) as replay:
                counts = store.record(
                    pairs[0][0], source_analysis=pairs[0][1], book=book
                )
        self.assertEqual(1, replay.call_count)
        self.assertEqual(1, counts["evidence_set"])

    def test_validated_run_batch_rejects_source_mutation_before_use(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            persisted, book, pairs = _run_batch_fixture(path)
            store = ClassificationEvidenceStore(path)
            raw_path = _raw_path(path, persisted.json_acquisition_id)
            with self.assertRaisesRegex(
                ClassificationEvidenceError, "source generation changed"
            ):
                with store._validated_run_batch((pairs[0],), book=book):
                    raw_path.write_bytes(raw_path.read_bytes() + b" ")
                    store.record(
                        pairs[0][0], source_analysis=pairs[0][1], book=book
                    )

    def test_validated_run_batch_rejects_database_rebind_at_exit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            _, book, pairs = _run_batch_fixture(path)
            store = ClassificationEvidenceStore(path)
            replacement = root / "replacement.sqlite3"
            with self.assertRaisesRegex(
                ClassificationEvidenceError, "database path changed|source generation changed"
            ):
                with store._validated_run_batch((pairs[0],), book=book):
                    store.record(
                        pairs[0][0], source_analysis=pairs[0][1], book=book
                    )
                    replacement.write_bytes(path.read_bytes())
                    os.replace(replacement, path)

    def test_bounded_id_resolution_is_exact_and_absence_is_not_a_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            persisted, analysis, book, evidence = _fixture(path)
            ClassificationEvidenceStore(path).record(
                evidence, source_analysis=analysis, book=book
            )
            resolved = resolve_classification_evidence_ids(
                path,
                persisted.run_id,
                (analysis.game.source_game_id, "absent-source-game"),
                book=book,
            )

            self.assertEqual(
                {analysis.game.source_game_id: evidence.evidence_id},
                dict(resolved),
            )
            with self.assertRaisesRegex(ClassificationEvidenceError, "repeat"):
                resolve_classification_evidence_ids(
                    path,
                    persisted.run_id,
                    (analysis.game.source_game_id, analysis.game.source_game_id),
                    book=book,
                )
            with self.assertRaisesRegex(ClassificationEvidenceError, "bound"):
                resolve_classification_evidence_ids(
                    path,
                    persisted.run_id,
                    tuple(f"game-{index}" for index in range(101)),
                    book=book,
                )

    def test_v2_guards_block_replace_for_every_declared_key_and_upgrade_v1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            store.record(evidence, source_analysis=analysis, book=book)
            expected_names = {
                f"{table}_insert_guard_v2_{index}"
                for table, key_sets in _INSERT_GUARD_KEYS.items()
                for index, _ in enumerate(key_sets, start=1)
            }
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA recursive_triggers = OFF")
                actual_names = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'trigger' "
                        "AND name LIKE '%_insert_guard_v2_%'"
                    )
                }
                self.assertTrue(expected_names.issubset(actual_names))
                for table, key_sets in _INSERT_GUARD_KEYS.items():
                    table_triggers = tuple(
                        f"{table}_insert_guard_v2_{index}"
                        for index, _ in enumerate(key_sets, start=1)
                    )
                    for target in table_triggers:
                        with self.subTest(table=table, guard=target):
                            connection.execute("BEGIN")
                            for other in table_triggers:
                                if other != target:
                                    connection.execute(f"DROP TRIGGER {other}")
                            with self.assertRaisesRegex(
                                sqlite3.IntegrityError, "append-only key conflict"
                            ):
                                connection.execute(
                                    f"INSERT OR REPLACE INTO {table} "
                                    f"SELECT * FROM {table} LIMIT 1"
                                )
                            connection.rollback()

                for name in expected_names:
                    connection.execute(f"DROP TRIGGER {name}")
                connection.execute(
                    "DELETE FROM schema_migrations WHERE migration_id = ?",
                    (CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
                )
                connection.commit()

            ClassificationEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                migration_count = int(
                    connection.execute(
                        "SELECT count(*) FROM schema_migrations WHERE migration_id = ?",
                        (CLASSIFICATION_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
                    ).fetchone()[0]
                )
                restored = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'trigger' "
                        "AND name LIKE '%_insert_guard_v2_%'"
                    )
                }
        self.assertEqual(1, migration_count)
        self.assertTrue(expected_names.issubset(restored))

    def test_every_classification_table_rejects_update_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            store.record(evidence, source_analysis=analysis, book=book)
            tables = (
                "opening_corpus_provenance_v1",
                "game_classification_evidence_sets_v1",
                "game_position_facts_v1",
                "opening_path_matches_v1",
                "opening_record_snapshots_v1",
            )
            with closing(sqlite3.connect(path)) as connection:
                for table in tables:
                    with self.subTest(table=table, operation="update"):
                        with self.assertRaises(sqlite3.IntegrityError):
                            connection.execute(
                                f"UPDATE {table} SET content_hash = content_hash"
                            )
                    connection.rollback()
                    with self.subTest(table=table, operation="delete"):
                        with self.assertRaises(sqlite3.IntegrityError):
                            connection.execute(f"DELETE FROM {table}")
                    connection.rollback()

    def test_classified_round_trip_and_semantic_replay_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            first = store.record(evidence, source_analysis=analysis, book=book)
            loaded = read_classification_evidence(
                path, evidence.evidence_id, book=book
            )
            second = store.record(evidence, source_analysis=analysis, book=book)

        self.assertEqual("classified", evidence.opening.status)
        self.assertEqual(evidence, loaded)
        self.assertEqual(1, first["corpus"])
        self.assertEqual(1, first["evidence_set"])
        self.assertEqual(len(evidence.positions), first["positions"])
        self.assertGreater(first["path_matches"], 0)
        self.assertGreater(first["record_snapshots"], 0)
        self.assertEqual({key: 0 for key in first}, second)

    def test_unknown_and_ambiguous_are_preserved_without_invented_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            analysis = persisted.games[0]
            store = ClassificationEvidenceStore(path)

            unknown_book = unknown_opening_book()
            unknown = derive_game_classification_evidence(
                analysis,
                source_run_id=run_id,
                engine_contract=persisted.engine,
                book=unknown_book,
                derived_at_utc=later_clock(),
            )
            unknown_counts = store.record(
                unknown, source_analysis=analysis, book=unknown_book
            )

            ambiguous_book = opening_book_for_moves(
                analysis.game.uci_game.moves,
                corpus_version="ambiguous-v1",
                ambiguous=True,
            )
            ambiguous = derive_game_classification_evidence(
                analysis,
                source_run_id=run_id,
                engine_contract=persisted.engine,
                book=ambiguous_book,
                derived_at_utc=later_clock(),
            )
            ambiguous_counts = store.record(
                ambiguous, source_analysis=analysis, book=ambiguous_book
            )
            loaded_unknown = read_classification_evidence(
                path, unknown.evidence_id, book=unknown_book
            )
            loaded_ambiguous = read_classification_evidence(
                path, ambiguous.evidence_id, book=ambiguous_book
            )

        self.assertEqual("unknown", loaded_unknown.opening.status)
        self.assertIsNone(loaded_unknown.opening.eco)
        self.assertEqual((), loaded_unknown.matched_records)
        self.assertEqual(0, unknown_counts["path_matches"])
        self.assertEqual(0, unknown_counts["record_snapshots"])
        self.assertEqual("ambiguous", loaded_ambiguous.opening.status)
        self.assertIsNone(loaded_ambiguous.opening.eco)
        self.assertEqual(2, len(loaded_ambiguous.opening.matched_record_ids))
        self.assertEqual(2, ambiguous_counts["record_snapshots"])

    def test_recomputed_upstream_hash_cannot_hide_changed_position_content(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "DROP TRIGGER performance_positions_v1_append_only_update"
                )
                connection.execute(
                    "UPDATE performance_positions_v1 SET pv_uci = 'h2h3' "
                    "WHERE run_id = ? AND source_game_id = ? AND position_index = 0",
                    (evidence.source_run_id, evidence.source_game_id),
                )
                row = connection.execute(
                    "SELECT * FROM performance_positions_v1 "
                    "WHERE run_id = ? AND source_game_id = ? AND position_index = 0",
                    (evidence.source_run_id, evidence.source_game_id),
                ).fetchone()
                values = {
                    key: row[key] for key in row.keys() if key != "content_hash"
                }
                connection.execute(
                    "UPDATE performance_positions_v1 SET content_hash = ? "
                    "WHERE run_id = ? AND source_game_id = ? AND position_index = 0",
                    (
                        performance_row_content_hash(values),
                        evidence.source_run_id,
                        evidence.source_game_id,
                    ),
                )
                connection.commit()
            with self.assertRaisesRegex(
                ClassificationEvidenceError, "positions differ upstream"
            ):
                store.record(evidence, source_analysis=analysis, book=book)
            with closing(sqlite3.connect(path)) as connection:
                count = connection.execute(
                    "SELECT count(*) FROM game_classification_evidence_sets_v1"
                ).fetchone()[0]
                corpus_count = connection.execute(
                    "SELECT count(*) FROM opening_corpus_provenance_v1"
                ).fetchone()[0]
        self.assertEqual(0, count)
        self.assertEqual(0, corpus_count)

    def test_record_rejects_a_different_book_before_any_evidence_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, _, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            wrong_book = unknown_opening_book()
            with self.assertRaisesRegex(
                ClassificationEvidenceError, "book differs"
            ):
                store.record(
                    evidence, source_analysis=analysis, book=wrong_book
                )
            with closing(sqlite3.connect(path)) as connection:
                count = connection.execute(
                    "SELECT count(*) FROM game_classification_evidence_sets_v1"
                ).fetchone()[0]
        self.assertEqual(0, count)

    def test_identity_and_record_bind_exact_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            replacements = (
                {"white_username": "forged-white"},
                {"black_username": "forged-black"},
                {
                    "result": (
                        "0-1" if evidence.result != "0-1" else "1-0"
                    )
                },
                {"game_end_utc": evidence.game_end_utc + timedelta(minutes=1)},
                {"source_bundle_id": "forged-bundle"},
                {"json_acquisition_id": "forged-json"},
                {"pgn_acquisition_id": "forged-pgn"},
                {"json_parser_version": "forged-json-parser"},
                {"pgn_parser_version": "forged-pgn-parser"},
                {
                    "json_source_retrieved_at_utc": (
                        evidence.json_source_retrieved_at_utc + timedelta(minutes=1)
                    )
                },
                {
                    "pgn_source_retrieved_at_utc": (
                        evidence.pgn_source_retrieved_at_utc + timedelta(minutes=1)
                    )
                },
            )
            for changed in replacements:
                with self.subTest(changed=tuple(changed)):
                    forged = replace(evidence, **changed)
                    self.assertNotEqual(evidence.evidence_id, forged.evidence_id)
                    with self.assertRaisesRegex(
                        ClassificationEvidenceError,
                        "source analysis metadata|run lineage|retrievals",
                    ):
                        store.record(forged, source_analysis=analysis, book=book)
            with closing(sqlite3.connect(path)) as connection:
                evidence_count = int(
                    connection.execute(
                        "SELECT count(*) FROM game_classification_evidence_sets_v1"
                    ).fetchone()[0]
                )
        self.assertEqual(0, evidence_count)

    def test_existing_snapshot_requires_exact_child_key_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            store = ClassificationEvidenceStore(path)
            store.record(evidence, source_analysis=analysis, book=book)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    "SELECT * FROM opening_path_matches_v1 "
                    "WHERE evidence_id = ? ORDER BY path_ordinal LIMIT 1",
                    (evidence.evidence_id,),
                ).fetchone()
                values = {
                    key: row[key] for key in row.keys() if key != "content_hash"
                }
                values["path_ordinal"] = 700
                values["game_position_index"] = 700
                stored = dict(values)
                stored["content_hash"] = _row_hash(values)
                columns = tuple(stored)
                connection.execute(
                    f"INSERT INTO opening_path_matches_v1 "
                    f"({', '.join(columns)}) VALUES "
                    f"({', '.join('?' for _ in columns)})",
                    tuple(stored[column] for column in columns),
                )
                connection.commit()
            with self.assertRaisesRegex(
                ClassificationEvidenceError, "path key set differs"
            ):
                store.record(evidence, source_analysis=analysis, book=book)

    def test_reader_requires_exact_book_and_current_raw_source_trust(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            ClassificationEvidenceStore(path).record(
                evidence, source_analysis=analysis, book=book
            )
            with self.assertRaisesRegex(ClassificationEvidenceError, "book differs"):
                read_classification_evidence(
                    path, evidence.evidence_id, book=unknown_opening_book()
                )
            raw_path = _raw_path(path, evidence.json_acquisition_id)
            raw = raw_path.read_bytes()
            raw_path.write_bytes(bytes((raw[0] ^ 1,)) + raw[1:])
            with self.assertRaises(PerformanceReplayError):
                read_classification_evidence(
                    path, evidence.evidence_id, book=book
                )

    def test_reader_rejects_oversize_json_before_decoding_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            _, analysis, book, evidence = _fixture(path)
            ClassificationEvidenceStore(path).record(
                evidence, source_analysis=analysis, book=book
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "DROP TRIGGER game_classification_evidence_sets_v1_append_only_update"
                )
                row = connection.execute(
                    "SELECT * FROM game_classification_evidence_sets_v1 "
                    "WHERE evidence_id = ?",
                    (evidence.evidence_id,),
                ).fetchone()
                values = {
                    key: row[key] for key in row.keys() if key != "content_hash"
                }
                values["moves_json"] = "x" * (64 * 1024 + 1)
                connection.execute(
                    "UPDATE game_classification_evidence_sets_v1 "
                    "SET moves_json = ?, content_hash = ? WHERE evidence_id = ?",
                    (
                        values["moves_json"],
                        _row_hash(values),
                        evidence.evidence_id,
                    ),
                )
                connection.commit()
            with self.assertRaisesRegex(ClassificationEvidenceError, "cell-size"):
                read_classification_evidence(
                    path, evidence.evidence_id, book=book
                )
            alias = root / "alias.sqlite3"
            alias.symlink_to(path)
            with self.assertRaisesRegex(ClassificationEvidenceError, "regular file"):
                read_classification_evidence(
                    alias, evidence.evidence_id, book=book
                )

    def test_derived_time_must_follow_the_persisted_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            analysis = persisted.games[0]
            book = opening_book_for_moves(analysis.game.uci_game.moves)
            with self.assertRaises(ClassificationEvidenceError):
                derive_game_classification_evidence(
                    analysis,
                    source_run_id=run_id,
                    engine_contract=persisted.engine,
                    book=book,
                    derived_at_utc=datetime(2025, 1, 1, tzinfo=timezone.utc),
                )


if __name__ == "__main__":
    unittest.main()
