from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
from probability_lab.domain import utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.move_evidence import (
    MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,
    MOVE_EVIDENCE_MIGRATION_ID,
    MoveEvidenceStore,
    _INSERT_GUARD_KEYS,
    _content_hash,
    read_move_game_evidence,
)
from probability_lab.move_vocabulary import (
    MoveVocabularyParameters,
    derive_move_game_evidence,
)
from probability_lab.performance import (
    PERFORMANCE_ADAPTER_VERSION,
    PERFORMANCE_CONTRACT_VERSION,
    performance_game_fingerprint,
)
from probability_lab.performance_replay import performance_row_content_hash
from test_move_vocabulary import DERIVED, engine_contract, performance_analysis


UPSTREAM_SCHEMA = r"""
CREATE TABLE schema_migrations (migration_id TEXT PRIMARY KEY) STRICT;
CREATE TABLE source_observations_v2 (
    acquisition_id TEXT PRIMARY KEY,
    retrieved_at_utc TEXT NOT NULL
) STRICT;
CREATE TABLE performance_engine_configs_v1 (
    config_id TEXT PRIMARY KEY,
    contract_version TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    engine_name TEXT NOT NULL,
    engine_author TEXT NOT NULL,
    engine_binary_sha256 TEXT NOT NULL,
    engine_resolved_path TEXT NOT NULL,
    node_limit INTEGER NOT NULL,
    threads INTEGER NOT NULL,
    hash_mebibytes INTEGER NOT NULL,
    wdl_loss_thresholds_json TEXT NOT NULL,
    winning_expectation_millionths INTEGER NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;
CREATE TABLE performance_analysis_runs_v1 (
    run_id TEXT PRIMARY KEY,
    config_id TEXT NOT NULL REFERENCES performance_engine_configs_v1(config_id),
    bundle_id TEXT NOT NULL,
    username TEXT NOT NULL,
    json_acquisition_id TEXT NOT NULL,
    pgn_acquisition_id TEXT NOT NULL,
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    trust_contract_version TEXT NOT NULL,
    source_adapter_version TEXT NOT NULL,
    requested_game_offset INTEGER NOT NULL,
    requested_max_games INTEGER NOT NULL,
    game_count INTEGER NOT NULL,
    position_count INTEGER NOT NULL,
    transition_count INTEGER NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;
CREATE TABLE performance_games_v1 (
    run_id TEXT NOT NULL REFERENCES performance_analysis_runs_v1(run_id),
    source_game_id TEXT NOT NULL,
    source_game_fingerprint TEXT NOT NULL,
    canonical_game_url TEXT NOT NULL,
    start_time_utc TEXT NOT NULL,
    end_time_utc TEXT NOT NULL,
    ratings_available_at_utc TEXT NOT NULL,
    start_time_source TEXT NOT NULL,
    rated INTEGER NOT NULL,
    rules TEXT NOT NULL,
    time_class TEXT NOT NULL,
    time_control TEXT NOT NULL,
    white_username TEXT NOT NULL,
    white_rating_postgame_observed INTEGER NOT NULL,
    black_username TEXT NOT NULL,
    black_rating_postgame_observed INTEGER NOT NULL,
    result TEXT NOT NULL,
    requested_player_color TEXT NOT NULL,
    moves_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id)
) STRICT;
CREATE TABLE performance_positions_v1 (
    run_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    position_index INTEGER NOT NULL,
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL,
    score_kind TEXT NOT NULL,
    centipawns_white INTEGER,
    mate_for_white INTEGER,
    wdl_white_win INTEGER NOT NULL,
    wdl_draw INTEGER NOT NULL,
    wdl_white_loss INTEGER NOT NULL,
    best_move_uci TEXT,
    depth INTEGER NOT NULL,
    selective_depth INTEGER NOT NULL,
    nodes INTEGER NOT NULL,
    pv_uci TEXT NOT NULL,
    terminal INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id, position_index),
    FOREIGN KEY(run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id)
) STRICT;
CREATE TABLE performance_move_transitions_v1 (
    run_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    ply INTEGER NOT NULL,
    played_move_uci TEXT NOT NULL,
    mover TEXT NOT NULL,
    expected_before_millionths INTEGER NOT NULL,
    expected_after_millionths INTEGER NOT NULL,
    wdl_loss_millionths INTEGER NOT NULL,
    centipawn_loss INTEGER,
    missed_winning_advantage INTEGER NOT NULL,
    missed_forced_mate INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, source_game_id, ply),
    FOREIGN KEY(run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id)
) STRICT;
"""


def insert_performance_row(
    connection: sqlite3.Connection,
    table: str,
    values: dict[str, object],
    *,
    omit: tuple[str, ...] = (),
) -> None:
    stored = dict(values)
    stored["content_hash"] = performance_row_content_hash(values, omit=omit)
    columns = tuple(stored)
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        tuple(stored[column] for column in columns),
    )


def make_evidence(*, derived_at=DERIVED, vocabulary=None):
    analysis = performance_analysis()
    engine = engine_contract()
    source_run_id = semantic_id(
        "performance-analysis-run-v1",
        {
            "bundle_id": analysis.game.bundle_id,
            "config_id": engine.config_id,
            "games": [
                {
                    "fingerprint": performance_game_fingerprint(analysis.game),
                    "source_game_id": analysis.game.source_game_id,
                }
            ],
            "requested_game_offset": 0,
            "requested_max_games": 1,
        },
    )
    return derive_move_game_evidence(
        analysis,
        source_run_id=source_run_id,
        engine_contract=engine,
        derived_at_utc=derived_at,
        vocabulary=vocabulary or MoveVocabularyParameters(),
    )


def create_upstream(path: Path, evidence, *, recorded_at=None) -> None:
    recorded_at = recorded_at or datetime(2025, 1, 1, 2, 30, tzinfo=timezone.utc)
    analysis = performance_analysis()
    source_game = analysis.game
    engine = engine_contract()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(UPSTREAM_SCHEMA)
        engine_values = {
            "config_id": evidence.source_engine_config_id,
            "contract_version": PERFORMANCE_CONTRACT_VERSION,
            "adapter_version": engine.adapter_version,
            "engine_name": engine.engine_name,
            "engine_author": engine.engine_author,
            "engine_binary_sha256": engine.engine_binary_sha256,
            "engine_resolved_path": engine.engine_resolved_path,
            "node_limit": engine.node_limit,
            "threads": engine.threads,
            "hash_mebibytes": engine.hash_mebibytes,
            "wdl_loss_thresholds_json": canonical_json(
                list(engine.wdl_loss_thresholds)
            ),
            "winning_expectation_millionths": engine.winning_expectation_millionths,
        }
        insert_performance_row(
            connection, "performance_engine_configs_v1", engine_values
        )
        connection.executemany(
            "INSERT INTO source_observations_v2(acquisition_id, retrieved_at_utc) "
            "VALUES (?, ?)",
            (
                (
                    evidence.json_acquisition_id,
                    utc_text(evidence.json_source_retrieved_at_utc),
                ),
                (
                    evidence.pgn_acquisition_id,
                    utc_text(evidence.pgn_source_retrieved_at_utc),
                ),
            ),
        )
        run_values = {
            "run_id": evidence.source_run_id,
            "config_id": evidence.source_engine_config_id,
            "bundle_id": evidence.source_bundle_id,
            "username": source_game.username,
            "json_acquisition_id": evidence.json_acquisition_id,
            "pgn_acquisition_id": evidence.pgn_acquisition_id,
            "json_parser_version": evidence.json_parser_version,
            "pgn_parser_version": evidence.pgn_parser_version,
            "trust_contract_version": CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
            "source_adapter_version": PERFORMANCE_ADAPTER_VERSION,
            "requested_game_offset": 0,
            "requested_max_games": 1,
            "game_count": 1,
            "position_count": len(evidence.positions),
            "transition_count": len(evidence.moves),
            "recorded_at_utc": utc_text(recorded_at),
        }
        insert_performance_row(
            connection,
            "performance_analysis_runs_v1",
            run_values,
            omit=("recorded_at_utc",),
        )
        game_values = {
            "run_id": evidence.source_run_id,
            "source_game_id": evidence.source_game_id,
            "source_game_fingerprint": evidence.source_game_fingerprint,
            "canonical_game_url": source_game.canonical_game_url,
            "start_time_utc": utc_text(source_game.start_time_utc),
            "end_time_utc": utc_text(source_game.end_time_utc),
            "ratings_available_at_utc": utc_text(source_game.end_time_utc),
            "start_time_source": source_game.start_time_source,
            "rated": int(source_game.rated),
            "rules": source_game.rules,
            "time_class": source_game.time_class,
            "time_control": source_game.time_control,
            "white_username": source_game.white_username,
            "white_rating_postgame_observed": source_game.white_rating_postgame_observed,
            "black_username": source_game.black_username,
            "black_rating_postgame_observed": source_game.black_rating_postgame_observed,
            "result": source_game.result,
            "requested_player_color": source_game.player_color,
            "moves_json": canonical_json(list(source_game.uci_game.moves)),
        }
        insert_performance_row(connection, "performance_games_v1", game_values)
        for position in evidence.positions:
            insert_performance_row(
                connection,
                "performance_positions_v1",
                {
                    "run_id": evidence.source_run_id,
                    "source_game_id": position.source_game_id,
                    "position_index": position.position_index,
                    "fen": position.fen,
                    "side_to_move": position.side_to_move,
                    "score_kind": position.score_kind,
                    "centipawns_white": position.centipawns_white,
                    "mate_for_white": position.mate_for_white,
                    "wdl_white_win": position.wdl_white[0],
                    "wdl_draw": position.wdl_white[1],
                    "wdl_white_loss": position.wdl_white[2],
                    "best_move_uci": position.best_move_uci,
                    "depth": position.depth,
                    "selective_depth": position.selective_depth,
                    "nodes": position.nodes,
                    "pv_uci": position.pv_uci,
                    "terminal": int(position.terminal),
                },
            )
        for move in evidence.moves:
            insert_performance_row(
                connection,
                "performance_move_transitions_v1",
                {
                    "run_id": evidence.source_run_id,
                    "source_game_id": move.source_game_id,
                    "ply": move.ply,
                    "played_move_uci": move.played_move_uci,
                    "mover": move.mover,
                    "expected_before_millionths": move.expected_before_millionths,
                    "expected_after_millionths": move.expected_after_millionths,
                    "wdl_loss_millionths": move.wdl_loss_millionths,
                    "centipawn_loss": move.centipawn_loss,
                    "missed_winning_advantage": int(move.missed_winning_advantage),
                    "missed_forced_mate": int(move.missed_forced_mate),
                },
            )
        connection.commit()


def move_counts(path: Path) -> tuple[int, ...]:
    tables = (
        "move_vocabulary_configs_v1",
        "move_game_evidence_sets_v1",
        "move_raw_positions_v1",
        "move_raw_facts_v1",
        "move_derived_labels_v1",
        "move_player_game_facts_v1",
    )
    with closing(sqlite3.connect(path)) as connection:
        return tuple(connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in tables)


class MoveEvidenceTests(unittest.TestCase):
    def test_v2_guards_block_replace_for_every_declared_key_and_upgrade_v1(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            store = MoveEvidenceStore(path)
            store.record(evidence)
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
                    (MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
                )
                connection.commit()

            MoveEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                migration_count = int(
                    connection.execute(
                        "SELECT count(*) FROM schema_migrations WHERE migration_id = ?",
                        (MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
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

    def test_record_round_trip_and_identical_replay_are_idempotent(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            store = MoveEvidenceStore(path)
            first = store.record(evidence)
            self.assertEqual(
                first,
                {
                    "vocabulary": 1,
                    "evidence_set": 1,
                    "positions": 8,
                    "moves": 7,
                    "labels": 7,
                    "player_facts": 6,
                },
            )
            self.assertEqual(read_move_game_evidence(path, evidence.evidence_id), evidence)
            self.assertEqual(store.record(evidence), {key: 0 for key in first})
            with closing(sqlite3.connect(path)) as connection:
                migration = connection.execute(
                    "SELECT count(*) FROM schema_migrations WHERE migration_id = ?",
                    (MOVE_EVIDENCE_MIGRATION_ID,),
                ).fetchone()[0]
            self.assertEqual(migration, 1)

    def test_later_replay_keeps_identity_and_first_recorded_time(self) -> None:
        evidence = make_evidence()
        later = make_evidence(
            derived_at=datetime(2025, 1, 1, 5, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(evidence.evidence_id, later.evidence_id)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            store = MoveEvidenceStore(path)
            store.record(evidence)
            self.assertTrue(all(value == 0 for value in store.record(later).values()))
            restored = read_move_game_evidence(path, evidence.evidence_id)
            self.assertEqual(restored.derived_at_utc, evidence.derived_at_utc)

    def test_new_vocabulary_is_additive(self) -> None:
        original = make_evidence()
        changed = make_evidence(
            vocabulary=replace(
                MoveVocabularyParameters(), first_error_loss_millionths=150_000
            )
        )
        self.assertNotEqual(original.evidence_id, changed.evidence_id)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, original)
            store = MoveEvidenceStore(path)
            store.record(original)
            counts = store.record(changed)
            self.assertEqual(counts["vocabulary"], 1)
            self.assertEqual(counts["evidence_set"], 1)
            self.assertEqual(move_counts(path), (2, 2, 16, 14, 14, 12))

    def test_tampered_or_missing_upstream_fails_before_any_fact_row(self) -> None:
        for mutation in (
            "UPDATE performance_move_transitions_v1 "
            "SET expected_after_millionths = expected_after_millionths + 1 WHERE ply = 1",
            "DELETE FROM performance_positions_v1 WHERE position_index = 4",
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                evidence = make_evidence()
                path = Path(directory) / "evidence.sqlite3"
                create_upstream(path, evidence)
                store = MoveEvidenceStore(path)
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute("PRAGMA foreign_keys = OFF")
                    connection.execute(mutation)
                    connection.commit()
                with self.assertRaises(LedgerConflictError):
                    store.record(evidence)
                self.assertEqual(move_counts(path), (0, 0, 0, 0, 0, 0))

    def test_every_performance_row_hash_is_verified_before_insert(self) -> None:
        mutations = (
            "UPDATE performance_engine_configs_v1 SET content_hash = 'corrupt'",
            "UPDATE performance_analysis_runs_v1 SET content_hash = 'corrupt'",
            "UPDATE performance_games_v1 SET content_hash = 'corrupt'",
            "UPDATE performance_positions_v1 SET content_hash = 'corrupt' "
            "WHERE position_index = 3",
            "UPDATE performance_move_transitions_v1 SET content_hash = 'corrupt' "
            "WHERE ply = 3",
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                evidence = make_evidence()
                path = Path(directory) / "evidence.sqlite3"
                create_upstream(path, evidence)
                store = MoveEvidenceStore(path)
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute(mutation)
                    connection.commit()
                with self.assertRaises(LedgerConflictError):
                    store.record(evidence)
                self.assertEqual(move_counts(path), (0, 0, 0, 0, 0, 0))

    def test_rehashed_engine_config_cannot_redefine_config_identity(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            store = MoveEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    "SELECT * FROM performance_engine_configs_v1"
                ).fetchone()
                values = {
                    key: row[key] for key in row.keys() if key != "content_hash"
                }
                values["engine_name"] = "Rehashed impostor"
                content_hash = performance_row_content_hash(values)
                connection.execute(
                    "UPDATE performance_engine_configs_v1 "
                    "SET engine_name = ?, content_hash = ?",
                    (values["engine_name"], content_hash),
                )
                connection.commit()
            with self.assertRaises(LedgerConflictError):
                store.record(evidence)
            self.assertEqual(move_counts(path), (0, 0, 0, 0, 0, 0))

    def test_source_analysis_time_is_a_postgame_gate(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(
                path,
                evidence,
                recorded_at=datetime(2025, 1, 1, 4, 0, tzinfo=timezone.utc),
            )
            store = MoveEvidenceStore(path)
            with self.assertRaises(LedgerConflictError):
                store.record(evidence)
            self.assertEqual(move_counts(path), (0, 0, 0, 0, 0, 0))

    def test_reader_returns_preserved_snapshot_not_current_upstream_claim(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            MoveEvidenceStore(path).record(evidence)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA foreign_keys = OFF")
                connection.execute(
                    "DELETE FROM performance_positions_v1 WHERE position_index = 4"
                )
                connection.commit()
            # The append-only snapshot is still self-verifying. A new record()
            # attempt would fail because current upstream evidence is incomplete.
            self.assertEqual(read_move_game_evidence(path, evidence.evidence_id), evidence)
            with self.assertRaises(LedgerConflictError):
                MoveEvidenceStore(path).record(evidence)

    def test_existing_snapshot_rejects_an_unexpected_extra_child(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            store = MoveEvidenceStore(path)
            store.record(evidence)
            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    "SELECT * FROM move_raw_positions_v1 WHERE evidence_id = ? "
                    "ORDER BY position_index LIMIT 1",
                    (evidence.evidence_id,),
                ).fetchone()
                assert row is not None
                values = {
                    key: row[key] for key in row.keys() if key != "content_hash"
                }
                values["position_index"] = 700
                values["position_fact_id"] = "adversarial-extra-position"
                columns = (*values.keys(), "content_hash")
                connection.execute(
                    f"INSERT INTO move_raw_positions_v1 ({', '.join(columns)}) "
                    f"VALUES ({', '.join('?' for _ in columns)})",
                    (*values.values(), _content_hash(values)),
                )
                connection.commit()
            before = move_counts(path)
            with self.assertRaisesRegex(
                LedgerConflictError, "key set|cardinality"
            ):
                store.record(evidence)
            self.assertEqual(before, move_counts(path))

    def test_reader_rejects_symlink_and_oversized_rehashed_cell(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "evidence.sqlite3"
            create_upstream(path, evidence)
            MoveEvidenceStore(path).record(evidence)
            alias = root / "alias.sqlite3"
            alias.symlink_to(path)
            with self.assertRaisesRegex(LedgerConflictError, "regular file"):
                MoveEvidenceStore(alias)
            with self.assertRaisesRegex(LedgerConflictError, "regular file"):
                read_move_game_evidence(alias, evidence.evidence_id)

            with closing(sqlite3.connect(path)) as connection:
                connection.row_factory = sqlite3.Row
                connection.execute(
                    "DROP TRIGGER move_raw_positions_v1_append_only_update"
                )
                row = connection.execute(
                    "SELECT * FROM move_raw_positions_v1 WHERE evidence_id = ? "
                    "ORDER BY position_index LIMIT 1",
                    (evidence.evidence_id,),
                ).fetchone()
                assert row is not None
                values = {
                    key: row[key] for key in row.keys() if key != "content_hash"
                }
                values["pv_uci"] = "x" * (2 * 1024 * 1024 + 1)
                connection.execute(
                    "UPDATE move_raw_positions_v1 SET pv_uci = ?, content_hash = ? "
                    "WHERE evidence_id = ? AND position_index = ?",
                    (
                        values["pv_uci"],
                        _content_hash(values),
                        evidence.evidence_id,
                        values["position_index"],
                    ),
                )
                connection.commit()
            with self.assertRaisesRegex(LedgerConflictError, "cell-size"):
                read_move_game_evidence(path, evidence.evidence_id)

    def test_tables_reject_update_and_delete(self) -> None:
        evidence = make_evidence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.sqlite3"
            create_upstream(path, evidence)
            MoveEvidenceStore(path).record(evidence)
            for statement in (
                "UPDATE move_raw_facts_v1 SET wdl_loss_millionths = 1",
                "DELETE FROM move_game_evidence_sets_v1",
                "UPDATE move_vocabulary_configs_v1 SET severe_loss_millionths = 200000",
            ):
                with self.subTest(statement=statement), closing(sqlite3.connect(path)) as connection:
                    with self.assertRaises(sqlite3.IntegrityError):
                        connection.execute(statement)

    def test_missing_store_and_missing_evidence_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.sqlite3"
            with self.assertRaises(LedgerNotFoundError):
                MoveEvidenceStore(path)
            evidence = make_evidence()
            create_upstream(path, evidence)
            MoveEvidenceStore(path)
            with self.assertRaises(LedgerNotFoundError):
                read_move_game_evidence(path, "move-game-evidence-v1:" + "0" * 64)


if __name__ == "__main__":
    unittest.main()
