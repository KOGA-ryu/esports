"""Append-only SQLite persistence for deterministic move-vocabulary facts."""

from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Iterator

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_GAMES,
    PERFORMANCE_CONTRACT_VERSION,
    PerformanceEngineContract,
    PerformanceEvidenceError,
    _PerformanceSourceGeneration,
    _performance_source_generation,
)
from probability_lab.performance_replay import (
    PersistedPerformanceRun,
    performance_row_content_hash,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    PerformanceRunContractError,
    performance_run_version,
)
from probability_lab.move_vocabulary import (
    MissingValueReason,
    MoveFactKind,
    MoveFactStatus,
    MoveGameEvidence,
    MoveLabel,
    PlayerGameFact,
    MovePositionFact,
    MoveRawFact,
    MoveSeverity,
    MoveVocabularyError,
    MoveVocabularyParameters,
    derive_move_game_evidence,
)


MOVE_EVIDENCE_MIGRATION_ID = "2026-08-16-move-analysis-evidence-v1"
MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID = (
    "2026-08-16-move-analysis-insert-guards-v2"
)
MAX_MOVE_EVIDENCE_PLIES = 700
MAX_MOVE_EVIDENCE_POSITIONS = MAX_MOVE_EVIDENCE_PLIES + 1
MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES = 64 * 1024
MAX_MOVE_EVIDENCE_PV_CELL_BYTES = 2 * 1024 * 1024
MAX_MOVE_EVIDENCE_RUN_BATCH_GAMES = MAX_PERFORMANCE_BATCH_GAMES

_MOVE_EVIDENCE_ID_RE = re.compile(r"^move-game-evidence-v1:[0-9a-f]{64}$")


_MIGRATION = r"""
CREATE TABLE move_vocabulary_configs_v1 (
    vocabulary_id TEXT PRIMARY KEY,
    contract_version TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    inaccuracy_loss_millionths INTEGER NOT NULL CHECK(
        inaccuracy_loss_millionths BETWEEN 1 AND 1000000
    ),
    mistake_loss_millionths INTEGER NOT NULL CHECK(
        mistake_loss_millionths BETWEEN 1 AND 1000000
    ),
    severe_loss_millionths INTEGER NOT NULL CHECK(
        severe_loss_millionths BETWEEN 1 AND 1000000
    ),
    first_error_loss_millionths INTEGER NOT NULL CHECK(
        first_error_loss_millionths BETWEEN 1 AND 1000000
    ),
    winning_expectation_millionths INTEGER NOT NULL CHECK(
        winning_expectation_millionths BETWEEN 0 AND 1000000
    ),
    losing_expectation_millionths INTEGER NOT NULL CHECK(
        losing_expectation_millionths BETWEEN 0 AND 1000000
    ),
    recovered_expectation_millionths INTEGER NOT NULL CHECK(
        recovered_expectation_millionths BETWEEN 0 AND 1000000
    ),
    punishment_error_loss_millionths INTEGER NOT NULL CHECK(
        punishment_error_loss_millionths BETWEEN 1 AND 1000000
    ),
    content_hash TEXT NOT NULL,
    CHECK(inaccuracy_loss_millionths < mistake_loss_millionths),
    CHECK(mistake_loss_millionths < severe_loss_millionths),
    CHECK(first_error_loss_millionths >= inaccuracy_loss_millionths),
    CHECK(punishment_error_loss_millionths >= inaccuracy_loss_millionths),
    CHECK(winning_expectation_millionths + losing_expectation_millionths = 1000000),
    CHECK(losing_expectation_millionths < recovered_expectation_millionths),
    CHECK(recovered_expectation_millionths < winning_expectation_millionths)
) STRICT;

CREATE TABLE move_game_evidence_sets_v1 (
    evidence_id TEXT PRIMARY KEY,
    vocabulary_id TEXT NOT NULL REFERENCES move_vocabulary_configs_v1(vocabulary_id),
    source_run_id TEXT NOT NULL REFERENCES performance_analysis_runs_v1(run_id),
    source_engine_config_id TEXT NOT NULL REFERENCES performance_engine_configs_v1(config_id),
    source_bundle_id TEXT NOT NULL,
    json_acquisition_id TEXT NOT NULL,
    pgn_acquisition_id TEXT NOT NULL,
    json_parser_version TEXT NOT NULL,
    pgn_parser_version TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    source_game_fingerprint TEXT NOT NULL CHECK(
        length(source_game_fingerprint) = 64
        AND source_game_fingerprint NOT GLOB '*[^0-9a-f]*'
    ),
    white_username TEXT NOT NULL,
    black_username TEXT NOT NULL,
    result TEXT NOT NULL CHECK(result IN ('1-0', '0-1', '1/2-1/2')),
    game_end_utc TEXT NOT NULL,
    json_source_retrieved_at_utc TEXT NOT NULL,
    pgn_source_retrieved_at_utc TEXT NOT NULL,
    derived_at_utc TEXT NOT NULL,
    position_count INTEGER NOT NULL CHECK(position_count BETWEEN 3 AND 701),
    move_count INTEGER NOT NULL CHECK(move_count BETWEEN 2 AND 700),
    content_hash TEXT NOT NULL,
    UNIQUE(source_run_id, source_game_id, vocabulary_id),
    UNIQUE(evidence_id, source_game_id),
    FOREIGN KEY(source_run_id, source_game_id)
        REFERENCES performance_games_v1(run_id, source_game_id),
    CHECK(position_count = move_count + 1),
    CHECK(white_username <> black_username),
    CHECK(derived_at_utc >= game_end_utc),
    CHECK(derived_at_utc >= json_source_retrieved_at_utc),
    CHECK(derived_at_utc >= pgn_source_retrieved_at_utc)
) STRICT;

CREATE TABLE move_raw_positions_v1 (
    evidence_id TEXT NOT NULL REFERENCES move_game_evidence_sets_v1(evidence_id),
    source_game_id TEXT NOT NULL,
    position_index INTEGER NOT NULL CHECK(position_index BETWEEN 0 AND 700),
    position_fact_id TEXT NOT NULL,
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    score_kind TEXT NOT NULL CHECK(
        score_kind IN ('cp', 'mate', 'terminal_mate', 'terminal_draw')
    ),
    centipawns_white INTEGER,
    mate_for_white INTEGER,
    wdl_white_win INTEGER NOT NULL CHECK(wdl_white_win BETWEEN 0 AND 1000),
    wdl_draw INTEGER NOT NULL CHECK(wdl_draw BETWEEN 0 AND 1000),
    wdl_white_loss INTEGER NOT NULL CHECK(wdl_white_loss BETWEEN 0 AND 1000),
    best_move_uci TEXT,
    depth INTEGER NOT NULL CHECK(depth >= 0),
    selective_depth INTEGER NOT NULL CHECK(selective_depth >= 0),
    nodes INTEGER NOT NULL CHECK(nodes >= 0),
    pv_uci TEXT NOT NULL,
    terminal INTEGER NOT NULL CHECK(terminal IN (0, 1)),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, position_index),
    UNIQUE(evidence_id, position_fact_id),
    FOREIGN KEY(evidence_id, source_game_id)
        REFERENCES move_game_evidence_sets_v1(evidence_id, source_game_id),
    CHECK(wdl_white_win + wdl_draw + wdl_white_loss = 1000),
    CHECK(
        (score_kind = 'cp' AND centipawns_white IS NOT NULL AND mate_for_white IS NULL)
        OR (score_kind = 'mate' AND centipawns_white IS NULL AND mate_for_white IS NOT NULL
            AND mate_for_white <> 0)
        OR (score_kind = 'terminal_mate' AND centipawns_white IS NULL
            AND mate_for_white = 0)
        OR (score_kind = 'terminal_draw' AND centipawns_white = 0
            AND mate_for_white IS NULL)
    )
) STRICT;

CREATE TABLE move_raw_facts_v1 (
    evidence_id TEXT NOT NULL REFERENCES move_game_evidence_sets_v1(evidence_id),
    source_game_id TEXT NOT NULL,
    ply INTEGER NOT NULL CHECK(ply BETWEEN 1 AND 700),
    move_fact_id TEXT NOT NULL,
    move_number INTEGER NOT NULL CHECK(move_number >= 1),
    played_move_uci TEXT NOT NULL,
    mover TEXT NOT NULL CHECK(mover IN ('white', 'black')),
    player_username TEXT NOT NULL,
    opponent_username TEXT NOT NULL,
    before_position_index INTEGER NOT NULL CHECK(before_position_index = ply - 1),
    after_position_index INTEGER NOT NULL CHECK(after_position_index = ply),
    before_position_fact_id TEXT NOT NULL,
    after_position_fact_id TEXT NOT NULL,
    expected_before_millionths INTEGER NOT NULL CHECK(
        expected_before_millionths BETWEEN 0 AND 1000000
    ),
    expected_after_millionths INTEGER NOT NULL CHECK(
        expected_after_millionths BETWEEN 0 AND 1000000
    ),
    wdl_loss_millionths INTEGER NOT NULL CHECK(
        wdl_loss_millionths BETWEEN 0 AND 1000000
    ),
    centipawn_loss INTEGER CHECK(centipawn_loss >= 0),
    centipawn_loss_missing_reason TEXT CHECK(
        centipawn_loss_missing_reason IN ('non_centipawn_transition')
    ),
    missed_winning_advantage INTEGER NOT NULL CHECK(missed_winning_advantage IN (0, 1)),
    missed_forced_mate INTEGER NOT NULL CHECK(missed_forced_mate IN (0, 1)),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, ply),
    UNIQUE(evidence_id, move_fact_id),
    FOREIGN KEY(evidence_id, source_game_id)
        REFERENCES move_game_evidence_sets_v1(evidence_id, source_game_id),
    FOREIGN KEY(evidence_id, before_position_index)
        REFERENCES move_raw_positions_v1(evidence_id, position_index),
    FOREIGN KEY(evidence_id, after_position_index)
        REFERENCES move_raw_positions_v1(evidence_id, position_index),
    CHECK(move_number = (ply + 1) / 2),
    CHECK(player_username <> opponent_username),
    CHECK(
        wdl_loss_millionths = CASE
            WHEN expected_before_millionths > expected_after_millionths
            THEN expected_before_millionths - expected_after_millionths
            ELSE 0
        END
    ),
    CHECK(
        (centipawn_loss IS NULL
         AND centipawn_loss_missing_reason = 'non_centipawn_transition')
        OR (centipawn_loss IS NOT NULL AND centipawn_loss_missing_reason IS NULL)
    )
) STRICT;

CREATE TABLE move_derived_labels_v1 (
    evidence_id TEXT NOT NULL,
    source_game_id TEXT NOT NULL,
    ply INTEGER NOT NULL CHECK(ply BETWEEN 1 AND 700),
    label_id TEXT NOT NULL,
    move_fact_id TEXT NOT NULL,
    vocabulary_id TEXT NOT NULL REFERENCES move_vocabulary_configs_v1(vocabulary_id),
    player_color TEXT NOT NULL CHECK(player_color IN ('white', 'black')),
    severity TEXT NOT NULL CHECK(severity IN ('none', 'inaccuracy', 'mistake', 'severe')),
    first_error_eligible INTEGER NOT NULL CHECK(first_error_eligible IN (0, 1)),
    played_engine_best_move INTEGER NOT NULL CHECK(played_engine_best_move IN (0, 1)),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, ply),
    UNIQUE(evidence_id, label_id),
    FOREIGN KEY(evidence_id, source_game_id)
        REFERENCES move_game_evidence_sets_v1(evidence_id, source_game_id),
    FOREIGN KEY(evidence_id, ply) REFERENCES move_raw_facts_v1(evidence_id, ply)
) STRICT;

CREATE TABLE move_player_game_facts_v1 (
    evidence_id TEXT NOT NULL REFERENCES move_game_evidence_sets_v1(evidence_id),
    source_game_id TEXT NOT NULL,
    player_color TEXT NOT NULL CHECK(player_color IN ('white', 'black')),
    player_username TEXT NOT NULL,
    opponent_username TEXT NOT NULL,
    fact_kind TEXT NOT NULL CHECK(
        fact_kind IN ('advantage_conversion', 'recovery', 'punishment')
    ),
    fact_id TEXT NOT NULL,
    vocabulary_id TEXT NOT NULL REFERENCES move_vocabulary_configs_v1(vocabulary_id),
    status TEXT NOT NULL CHECK(status IN ('success', 'failure', 'not_applicable', 'missing')),
    trigger_position_index INTEGER CHECK(trigger_position_index BETWEEN 0 AND 700),
    resolution_position_index INTEGER CHECK(resolution_position_index BETWEEN 0 AND 700),
    trigger_expectation_millionths INTEGER CHECK(
        trigger_expectation_millionths BETWEEN 0 AND 1000000
    ),
    missing_reason TEXT CHECK(missing_reason IN ('source_fact_unavailable')),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(evidence_id, player_color, fact_kind),
    UNIQUE(evidence_id, fact_id),
    FOREIGN KEY(evidence_id, source_game_id)
        REFERENCES move_game_evidence_sets_v1(evidence_id, source_game_id),
    CHECK(player_username <> opponent_username),
    CHECK(
        (status IN ('success', 'failure')
         AND trigger_position_index IS NOT NULL
         AND resolution_position_index IS NOT NULL
         AND trigger_expectation_millionths IS NOT NULL
         AND missing_reason IS NULL)
        OR (status = 'not_applicable'
            AND trigger_position_index IS NULL
            AND resolution_position_index IS NULL
            AND trigger_expectation_millionths IS NULL
            AND missing_reason IS NULL)
        OR (status = 'missing'
            AND trigger_position_index IS NULL
            AND resolution_position_index IS NULL
            AND trigger_expectation_millionths IS NULL
            AND missing_reason = 'source_fact_unavailable')
    )
) STRICT;

CREATE INDEX move_evidence_source_v1
ON move_game_evidence_sets_v1(source_run_id, source_game_id, vocabulary_id);
CREATE INDEX move_facts_player_v1
ON move_player_game_facts_v1(player_username, fact_kind, status, source_game_id);

CREATE TRIGGER move_evidence_source_config_matches_v1
BEFORE INSERT ON move_game_evidence_sets_v1
WHEN NOT EXISTS (
    SELECT 1 FROM performance_analysis_runs_v1 AS r
    JOIN performance_games_v1 AS g
      ON g.run_id = r.run_id AND g.source_game_id = NEW.source_game_id
    WHERE r.run_id = NEW.source_run_id
      AND r.config_id = NEW.source_engine_config_id
      AND g.source_game_fingerprint = NEW.source_game_fingerprint
)
BEGIN SELECT RAISE(ABORT, 'move evidence source lineage does not match performance run'); END;

CREATE TRIGGER move_raw_fact_position_identities_match_v1
BEFORE INSERT ON move_raw_facts_v1
WHEN NOT EXISTS (
    SELECT 1 FROM move_raw_positions_v1 AS before_position
    JOIN move_raw_positions_v1 AS after_position
      ON after_position.evidence_id = before_position.evidence_id
    WHERE before_position.evidence_id = NEW.evidence_id
      AND before_position.position_index = NEW.before_position_index
      AND before_position.position_fact_id = NEW.before_position_fact_id
      AND after_position.position_index = NEW.after_position_index
      AND after_position.position_fact_id = NEW.after_position_fact_id
)
BEGIN SELECT RAISE(ABORT, 'raw move position identities do not match'); END;

CREATE TRIGGER move_label_lineage_matches_v1
BEFORE INSERT ON move_derived_labels_v1
WHEN NOT EXISTS (
    SELECT 1 FROM move_raw_facts_v1 AS m
    JOIN move_game_evidence_sets_v1 AS e ON e.evidence_id = m.evidence_id
    WHERE m.evidence_id = NEW.evidence_id
      AND m.ply = NEW.ply
      AND m.move_fact_id = NEW.move_fact_id
      AND m.source_game_id = NEW.source_game_id
      AND m.mover = NEW.player_color
      AND e.vocabulary_id = NEW.vocabulary_id
)
BEGIN SELECT RAISE(ABORT, 'move label lineage does not match'); END;

CREATE TRIGGER move_player_fact_lineage_matches_v1
BEFORE INSERT ON move_player_game_facts_v1
WHEN NOT EXISTS (
    SELECT 1 FROM move_game_evidence_sets_v1 AS e
    WHERE e.evidence_id = NEW.evidence_id
      AND e.source_game_id = NEW.source_game_id
      AND e.vocabulary_id = NEW.vocabulary_id
      AND (
          (NEW.player_color = 'white'
           AND e.white_username = NEW.player_username
           AND e.black_username = NEW.opponent_username)
          OR
          (NEW.player_color = 'black'
           AND e.black_username = NEW.player_username
           AND e.white_username = NEW.opponent_username)
      )
)
BEGIN SELECT RAISE(ABORT, 'player-game fact lineage does not match'); END;
"""


_APPEND_ONLY_TABLES = (
    "move_vocabulary_configs_v1",
    "move_game_evidence_sets_v1",
    "move_raw_positions_v1",
    "move_raw_facts_v1",
    "move_derived_labels_v1",
    "move_player_game_facts_v1",
)

_INSERT_GUARD_KEYS: dict[str, tuple[tuple[str, ...], ...]] = {
    "move_vocabulary_configs_v1": (("vocabulary_id",),),
    "move_game_evidence_sets_v1": (
        ("evidence_id",),
        ("source_run_id", "source_game_id", "vocabulary_id"),
        ("evidence_id", "source_game_id"),
    ),
    "move_raw_positions_v1": (
        ("evidence_id", "position_index"),
        ("evidence_id", "position_fact_id"),
    ),
    "move_raw_facts_v1": (
        ("evidence_id", "ply"),
        ("evidence_id", "move_fact_id"),
    ),
    "move_derived_labels_v1": (
        ("evidence_id", "ply"),
        ("evidence_id", "label_id"),
    ),
    "move_player_game_facts_v1": (
        ("evidence_id", "player_color", "fact_kind"),
        ("evidence_id", "fact_id"),
    ),
}


def _append_only_sql() -> str:
    statements: list[str] = []
    for table in _APPEND_ONLY_TABLES:
        for operation in ("UPDATE", "DELETE"):
            statements.append(
                f"CREATE TRIGGER {table}_append_only_{operation.lower()} "
                f"BEFORE {operation} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"
            )
    return "\n".join(statements)


def _insert_guard_sql() -> str:
    """Block REPLACE-style deletion before SQLite resolves any key conflict."""

    statements: list[str] = []
    for table, key_sets in _INSERT_GUARD_KEYS.items():
        for index, columns in enumerate(key_sets, start=1):
            predicate = " AND ".join(
                f"existing.{column} = NEW.{column}" for column in columns
            )
            statements.append(
                f"CREATE TRIGGER {table}_insert_guard_v2_{index} "
                f"BEFORE INSERT ON {table} "
                f"WHEN EXISTS (SELECT 1 FROM {table} AS existing WHERE {predicate}) "
                f"BEGIN SELECT RAISE(ABORT, '{table} append-only key conflict'); END;"
            )
    return "\n".join(statements)


def _regular_database_path(path: Path) -> Path:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise LedgerNotFoundError("move evidence database does not exist") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise LedgerConflictError(
            "move evidence database path must be a direct regular file"
        )
    try:
        return path.resolve(strict=True)
    except OSError as exc:
        raise LedgerConflictError(
            "move evidence database path is not canonical"
        ) from exc


def _connect(path: Path, *, read_only: bool) -> sqlite3.Connection:
    resolved = _regular_database_path(path)
    if read_only:
        connection = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True)
        connection.execute("PRAGMA query_only = ON")
    else:
        connection = sqlite3.connect(resolved)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
    connection.row_factory = sqlite3.Row
    return connection


def _require_cell_bounds(
    connection: sqlite3.Connection,
    *,
    table: str,
    columns: tuple[tuple[str, int], ...],
    where: str,
    parameters: tuple[object, ...],
) -> None:
    for column, maximum in columns:
        row = connection.execute(
            f"SELECT max(length(CAST({column} AS BLOB))) "
            f"FROM {table} WHERE {where}",
            parameters,
        ).fetchone()
        if row is not None and row[0] is not None and int(row[0]) > maximum:
            raise LedgerConflictError(
                f"{table}.{column} exceeds its cell-size bound"
            )


def _content_hash(values: dict[str, object]) -> str:
    return semantic_id(
        "move-evidence-row-v1",
        values,
    )


def _insert_idempotent(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    existing = connection.execute(
        f"SELECT content_hash FROM {table} WHERE {where}",
        tuple(values[column] for column in key_columns),
    ).fetchone()
    content_hash = _content_hash(values)
    if existing is not None:
        if str(existing["content_hash"]) != content_hash:
            raise LedgerConflictError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


def _vocabulary_values(parameters: MoveVocabularyParameters) -> dict[str, object]:
    return {
        "vocabulary_id": parameters.vocabulary_id,
        "contract_version": parameters.contract_version,
        "adapter_version": parameters.adapter_version,
        "inaccuracy_loss_millionths": parameters.inaccuracy_loss_millionths,
        "mistake_loss_millionths": parameters.mistake_loss_millionths,
        "severe_loss_millionths": parameters.severe_loss_millionths,
        "first_error_loss_millionths": parameters.first_error_loss_millionths,
        "winning_expectation_millionths": parameters.winning_expectation_millionths,
        "losing_expectation_millionths": parameters.losing_expectation_millionths,
        "recovered_expectation_millionths": parameters.recovered_expectation_millionths,
        "punishment_error_loss_millionths": (
            parameters.punishment_error_loss_millionths
        ),
    }


def _evidence_values(
    evidence: MoveGameEvidence, *, derived_at_text: str
) -> dict[str, object]:
    return {
        "evidence_id": evidence.evidence_id,
        "vocabulary_id": evidence.parameters.vocabulary_id,
        "source_run_id": evidence.source_run_id,
        "source_engine_config_id": evidence.source_engine_config_id,
        "source_bundle_id": evidence.source_bundle_id,
        "json_acquisition_id": evidence.json_acquisition_id,
        "pgn_acquisition_id": evidence.pgn_acquisition_id,
        "json_parser_version": evidence.json_parser_version,
        "pgn_parser_version": evidence.pgn_parser_version,
        "source_game_id": evidence.source_game_id,
        "source_game_fingerprint": evidence.source_game_fingerprint,
        "white_username": evidence.white_username,
        "black_username": evidence.black_username,
        "result": evidence.result,
        "game_end_utc": utc_text(evidence.game_end_utc),
        "json_source_retrieved_at_utc": utc_text(
            evidence.json_source_retrieved_at_utc
        ),
        "pgn_source_retrieved_at_utc": utc_text(
            evidence.pgn_source_retrieved_at_utc
        ),
        "derived_at_utc": derived_at_text,
        "position_count": len(evidence.positions),
        "move_count": len(evidence.moves),
    }


def _position_values(evidence_id: str, value: MovePositionFact) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source_game_id": value.source_game_id,
        "position_index": value.position_index,
        "position_fact_id": value.position_fact_id,
        "fen": value.fen,
        "side_to_move": value.side_to_move,
        "score_kind": value.score_kind,
        "centipawns_white": value.centipawns_white,
        "mate_for_white": value.mate_for_white,
        "wdl_white_win": value.wdl_white[0],
        "wdl_draw": value.wdl_white[1],
        "wdl_white_loss": value.wdl_white[2],
        "best_move_uci": value.best_move_uci,
        "depth": value.depth,
        "selective_depth": value.selective_depth,
        "nodes": value.nodes,
        "pv_uci": value.pv_uci,
        "terminal": int(value.terminal),
    }


def _move_values(evidence_id: str, value: MoveRawFact) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source_game_id": value.source_game_id,
        "ply": value.ply,
        "move_fact_id": value.move_fact_id,
        "move_number": value.move_number,
        "played_move_uci": value.played_move_uci,
        "mover": value.mover,
        "player_username": value.player_username,
        "opponent_username": value.opponent_username,
        "before_position_index": value.ply - 1,
        "after_position_index": value.ply,
        "before_position_fact_id": value.before_position_fact_id,
        "after_position_fact_id": value.after_position_fact_id,
        "expected_before_millionths": value.expected_before_millionths,
        "expected_after_millionths": value.expected_after_millionths,
        "wdl_loss_millionths": value.wdl_loss_millionths,
        "centipawn_loss": value.centipawn_loss,
        "centipawn_loss_missing_reason": (
            value.centipawn_loss_missing_reason.value
            if value.centipawn_loss_missing_reason
            else None
        ),
        "missed_winning_advantage": int(value.missed_winning_advantage),
        "missed_forced_mate": int(value.missed_forced_mate),
    }


def _label_values(evidence_id: str, value: MoveLabel) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source_game_id": value.source_game_id,
        "ply": value.ply,
        "label_id": value.label_id,
        "move_fact_id": value.move_fact_id,
        "vocabulary_id": value.vocabulary_id,
        "player_color": value.player_color,
        "severity": value.severity.value,
        "first_error_eligible": int(value.first_error_eligible),
        "played_engine_best_move": int(value.played_engine_best_move),
    }


def _player_fact_values(evidence_id: str, value: PlayerGameFact) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "source_game_id": value.source_game_id,
        "player_color": value.player_color,
        "player_username": value.player_username,
        "opponent_username": value.opponent_username,
        "fact_kind": value.fact_kind.value,
        "fact_id": value.fact_id,
        "vocabulary_id": value.vocabulary_id,
        "status": value.status.value,
        "trigger_position_index": value.trigger_position_index,
        "resolution_position_index": value.resolution_position_index,
        "trigger_expectation_millionths": value.trigger_expectation_millionths,
        "missing_reason": value.missing_reason.value if value.missing_reason else None,
    }


def _require_exact_row_values(
    row: sqlite3.Row,
    expected: dict[str, object],
    *,
    label: str,
) -> None:
    _check_hash(row)
    actual = {key: row[key] for key in row.keys() if key != "content_hash"}
    if actual != expected:
        raise LedgerConflictError(f"{label} differs from deterministic evidence")


def _require_exact_row_set(
    rows: list[sqlite3.Row],
    expected: list[dict[str, object]],
    *,
    label: str,
) -> None:
    if len(rows) != len(expected):
        raise LedgerConflictError(f"{label} key set or cardinality is inconsistent")
    for row, values in zip(rows, expected, strict=True):
        _require_exact_row_values(row, values, label=label)


_ROOT_BOUNDED_COLUMNS = tuple(
    (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
    for column in (
        "evidence_id",
        "vocabulary_id",
        "source_run_id",
        "source_engine_config_id",
        "source_bundle_id",
        "json_acquisition_id",
        "pgn_acquisition_id",
        "json_parser_version",
        "pgn_parser_version",
        "source_game_id",
        "source_game_fingerprint",
        "white_username",
        "black_username",
        "result",
        "game_end_utc",
        "json_source_retrieved_at_utc",
        "pgn_source_retrieved_at_utc",
        "derived_at_utc",
        "content_hash",
    )
)
_VOCABULARY_BOUNDED_COLUMNS = tuple(
    (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
    for column in (
        "vocabulary_id",
        "contract_version",
        "adapter_version",
        "content_hash",
    )
)
_POSITION_BOUNDED_COLUMNS = tuple(
    (column, maximum)
    for column, maximum in (
        ("evidence_id", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
        ("source_game_id", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
        ("position_fact_id", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
        ("fen", 512),
        ("side_to_move", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
        ("score_kind", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
        ("best_move_uci", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
        ("pv_uci", MAX_MOVE_EVIDENCE_PV_CELL_BYTES),
        ("content_hash", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
    )
)
_MOVE_BOUNDED_COLUMNS = tuple(
    (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
    for column in (
        "evidence_id",
        "source_game_id",
        "move_fact_id",
        "played_move_uci",
        "mover",
        "player_username",
        "opponent_username",
        "before_position_fact_id",
        "after_position_fact_id",
        "centipawn_loss_missing_reason",
        "content_hash",
    )
)
_LABEL_BOUNDED_COLUMNS = tuple(
    (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
    for column in (
        "evidence_id",
        "source_game_id",
        "label_id",
        "move_fact_id",
        "vocabulary_id",
        "player_color",
        "severity",
        "content_hash",
    )
)
_PLAYER_FACT_BOUNDED_COLUMNS = tuple(
    (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
    for column in (
        "evidence_id",
        "source_game_id",
        "player_color",
        "player_username",
        "opponent_username",
        "fact_kind",
        "fact_id",
        "vocabulary_id",
        "status",
        "missing_reason",
        "content_hash",
    )
)


def _preflight_move_snapshot(
    connection: sqlite3.Connection,
    *,
    evidence_id: str,
    vocabulary_id: str | None = None,
) -> None:
    _require_cell_bounds(
        connection,
        table="move_game_evidence_sets_v1",
        columns=_ROOT_BOUNDED_COLUMNS,
        where="evidence_id = ?",
        parameters=(evidence_id,),
    )
    if vocabulary_id is not None:
        _require_cell_bounds(
            connection,
            table="move_vocabulary_configs_v1",
            columns=_VOCABULARY_BOUNDED_COLUMNS,
            where="vocabulary_id = ?",
            parameters=(vocabulary_id,),
        )
    for table, columns in (
        ("move_raw_positions_v1", _POSITION_BOUNDED_COLUMNS),
        ("move_raw_facts_v1", _MOVE_BOUNDED_COLUMNS),
        ("move_derived_labels_v1", _LABEL_BOUNDED_COLUMNS),
        ("move_player_game_facts_v1", _PLAYER_FACT_BOUNDED_COLUMNS),
    ):
        _require_cell_bounds(
            connection,
            table=table,
            columns=columns,
            where="evidence_id = ?",
            parameters=(evidence_id,),
        )


def _load_move_snapshot_rows(
    connection: sqlite3.Connection,
    evidence_id: str,
) -> tuple[
    sqlite3.Row,
    sqlite3.Row,
    list[sqlite3.Row],
    list[sqlite3.Row],
    list[sqlite3.Row],
    list[sqlite3.Row],
]:
    _preflight_move_snapshot(connection, evidence_id=evidence_id)
    row = connection.execute(
        "SELECT * FROM move_game_evidence_sets_v1 WHERE evidence_id = ?",
        (evidence_id,),
    ).fetchone()
    if row is None:
        raise LedgerNotFoundError("move evidence set was not found")
    vocabulary_id = str(row["vocabulary_id"])
    _preflight_move_snapshot(
        connection,
        evidence_id=evidence_id,
        vocabulary_id=vocabulary_id,
    )
    vocabulary_row = connection.execute(
        "SELECT * FROM move_vocabulary_configs_v1 WHERE vocabulary_id = ?",
        (vocabulary_id,),
    ).fetchone()
    if vocabulary_row is None:
        raise LedgerConflictError("move evidence vocabulary is missing")
    position_rows = connection.execute(
        "SELECT * FROM move_raw_positions_v1 WHERE evidence_id = ? "
        "ORDER BY position_index LIMIT ?",
        (evidence_id, MAX_MOVE_EVIDENCE_POSITIONS + 1),
    ).fetchall()
    move_rows = connection.execute(
        "SELECT * FROM move_raw_facts_v1 WHERE evidence_id = ? "
        "ORDER BY ply LIMIT ?",
        (evidence_id, MAX_MOVE_EVIDENCE_PLIES + 1),
    ).fetchall()
    label_rows = connection.execute(
        "SELECT * FROM move_derived_labels_v1 WHERE evidence_id = ? "
        "ORDER BY ply LIMIT ?",
        (evidence_id, MAX_MOVE_EVIDENCE_PLIES + 1),
    ).fetchall()
    fact_rows = connection.execute(
        "SELECT * FROM move_player_game_facts_v1 WHERE evidence_id = ? "
        "ORDER BY CASE player_color WHEN 'white' THEN 0 ELSE 1 END, CASE fact_kind "
        "WHEN 'advantage_conversion' THEN 0 WHEN 'recovery' THEN 1 ELSE 2 END "
        "LIMIT 7",
        (evidence_id,),
    ).fetchall()
    return row, vocabulary_row, position_rows, move_rows, label_rows, fact_rows


def _require_bounds(evidence: MoveGameEvidence) -> None:
    if not 2 <= len(evidence.moves) <= MAX_MOVE_EVIDENCE_PLIES:
        raise MoveVocabularyError("move evidence exceeds the bounded game size")
    if len(evidence.positions) != len(evidence.moves) + 1 or (
        len(evidence.positions) > MAX_MOVE_EVIDENCE_POSITIONS
    ):
        raise MoveVocabularyError("move evidence position count is outside the bound")
    if len(evidence.labels) != len(evidence.moves) or len(evidence.player_facts) != 6:
        raise MoveVocabularyError("move evidence derived row counts are inconsistent")


def _require_input_text_bound(
    value: object,
    *,
    label: str,
    maximum: int = MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES,
) -> None:
    if not isinstance(value, str) or len(value.encode("utf-8")) > maximum:
        raise MoveVocabularyError(f"{label} exceeds its cell-size bound")


def _require_input_cell_bounds(evidence: MoveGameEvidence) -> None:
    for value, label in (
        (evidence.source_run_id, "source_run_id"),
        (evidence.source_engine_config_id, "source_engine_config_id"),
        (evidence.source_bundle_id, "source_bundle_id"),
        (evidence.json_acquisition_id, "json_acquisition_id"),
        (evidence.pgn_acquisition_id, "pgn_acquisition_id"),
        (evidence.json_parser_version, "json_parser_version"),
        (evidence.pgn_parser_version, "pgn_parser_version"),
        (evidence.source_game_id, "source_game_id"),
        (evidence.source_game_fingerprint, "source_game_fingerprint"),
        (evidence.white_username, "white_username"),
        (evidence.black_username, "black_username"),
        (evidence.result, "result"),
        (evidence.parameters.contract_version, "vocabulary contract_version"),
        (evidence.parameters.adapter_version, "vocabulary adapter_version"),
    ):
        _require_input_text_bound(value, label=label)
    for position in evidence.positions:
        for value, label, maximum in (
            (position.source_game_id, "position source_game_id", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
            (position.fen, "position fen", 512),
            (position.side_to_move, "position side_to_move", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
            (position.score_kind, "position score_kind", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
            (position.pv_uci, "position pv_uci", MAX_MOVE_EVIDENCE_PV_CELL_BYTES),
        ):
            _require_input_text_bound(value, label=label, maximum=maximum)
        if position.best_move_uci is not None:
            _require_input_text_bound(
                position.best_move_uci, label="position best_move_uci"
            )
    for move in evidence.moves:
        for value, label in (
            (move.source_game_id, "move source_game_id"),
            (move.played_move_uci, "played_move_uci"),
            (move.player_username, "move player_username"),
            (move.opponent_username, "move opponent_username"),
            (move.before_position_fact_id, "before_position_fact_id"),
            (move.after_position_fact_id, "after_position_fact_id"),
        ):
            _require_input_text_bound(value, label=label)
    for label_value in evidence.labels:
        for value, label in (
            (label_value.move_fact_id, "label move_fact_id"),
            (label_value.source_game_id, "label source_game_id"),
            (label_value.player_color, "label player_color"),
            (label_value.vocabulary_id, "label vocabulary_id"),
        ):
            _require_input_text_bound(value, label=label)
    for fact in evidence.player_facts:
        for value, label in (
            (fact.source_game_id, "fact source_game_id"),
            (fact.player_color, "fact player_color"),
            (fact.player_username, "fact player_username"),
            (fact.opponent_username, "fact opponent_username"),
            (fact.vocabulary_id, "fact vocabulary_id"),
        ):
            _require_input_text_bound(value, label=label)


def _upstream_position_tuple(row: sqlite3.Row) -> tuple[object, ...]:
    return (
        str(row["source_game_id"]),
        int(row["position_index"]),
        str(row["fen"]),
        str(row["side_to_move"]),
        str(row["score_kind"]),
        int(row["centipawns_white"]) if row["centipawns_white"] is not None else None,
        int(row["mate_for_white"]) if row["mate_for_white"] is not None else None,
        (
            int(row["wdl_white_win"]),
            int(row["wdl_draw"]),
            int(row["wdl_white_loss"]),
        ),
        str(row["best_move_uci"]) if row["best_move_uci"] is not None else None,
        int(row["depth"]),
        int(row["selective_depth"]),
        int(row["nodes"]),
        str(row["pv_uci"]),
        bool(row["terminal"]),
    )


def _position_tuple(value: MovePositionFact) -> tuple[object, ...]:
    return (
        value.source_game_id,
        value.position_index,
        value.fen,
        value.side_to_move,
        value.score_kind,
        value.centipawns_white,
        value.mate_for_white,
        value.wdl_white,
        value.best_move_uci,
        value.depth,
        value.selective_depth,
        value.nodes,
        value.pv_uci,
        value.terminal,
    )


def _upstream_move_tuple(row: sqlite3.Row) -> tuple[object, ...]:
    return (
        str(row["source_game_id"]),
        int(row["ply"]),
        str(row["played_move_uci"]),
        str(row["mover"]),
        int(row["expected_before_millionths"]),
        int(row["expected_after_millionths"]),
        int(row["wdl_loss_millionths"]),
        int(row["centipawn_loss"]) if row["centipawn_loss"] is not None else None,
        bool(row["missed_winning_advantage"]),
        bool(row["missed_forced_mate"]),
    )


def _move_tuple(value: MoveRawFact) -> tuple[object, ...]:
    return (
        value.source_game_id,
        value.ply,
        value.played_move_uci,
        value.mover,
        value.expected_before_millionths,
        value.expected_after_millionths,
        value.wdl_loss_millionths,
        value.centipawn_loss,
        value.missed_winning_advantage,
        value.missed_forced_mate,
    )


def _verify_performance_hash(
    row: sqlite3.Row, *, table: str, omit: tuple[str, ...] = ()
) -> None:
    values = {key: row[key] for key in row.keys() if key != "content_hash"}
    if "content_hash" not in row.keys() or str(row["content_hash"]) != (
        performance_row_content_hash(values, omit=omit)
    ):
        raise LedgerConflictError(f"{table} content hash is inconsistent")


def _engine_from_upstream_row(row: sqlite3.Row) -> PerformanceEngineContract:
    _verify_performance_hash(row, table="performance engine config")
    if str(row["contract_version"]) != PERFORMANCE_CONTRACT_VERSION:
        raise LedgerConflictError("performance engine contract version is inconsistent")
    try:
        thresholds_json = str(row["wdl_loss_thresholds_json"])
        parsed = json.loads(thresholds_json)
    except (ValueError, TypeError, RecursionError) as exc:
        raise LedgerConflictError("performance engine thresholds are invalid") from exc
    if (
        not isinstance(parsed, list)
        or not parsed
        or any(isinstance(value, bool) or not isinstance(value, int) for value in parsed)
        or canonical_json(parsed) != thresholds_json
    ):
        raise LedgerConflictError("performance engine thresholds are invalid")
    for field_name in (
        "node_limit",
        "threads",
        "hash_mebibytes",
        "winning_expectation_millionths",
    ):
        if type(row[field_name]) is not int:
            raise LedgerConflictError("performance engine integers are invalid")
    try:
        engine = PerformanceEngineContract(
            engine_name=str(row["engine_name"]),
            engine_author=str(row["engine_author"]),
            engine_binary_sha256=str(row["engine_binary_sha256"]),
            engine_resolved_path=str(row["engine_resolved_path"]),
            node_limit=row["node_limit"],
            threads=row["threads"],
            hash_mebibytes=row["hash_mebibytes"],
            wdl_loss_thresholds=tuple(parsed),
            winning_expectation_millionths=row["winning_expectation_millionths"],
            adapter_version=str(row["adapter_version"]),
        )
    except (DomainValidationError, PerformanceEvidenceError, TypeError, ValueError) as exc:
        raise LedgerConflictError("performance engine config is invalid") from exc
    if engine.config_id != str(row["config_id"]):
        raise LedgerConflictError("performance engine config identity is inconsistent")
    return engine


def _verify_upstream(connection: sqlite3.Connection, evidence: MoveGameEvidence) -> None:
    """Re-read and exactly compare the complete upstream source in this transaction."""

    _require_cell_bounds(
        connection,
        table="performance_engine_configs_v1",
        columns=tuple(
            (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
            for column in (
                "config_id",
                "contract_version",
                "adapter_version",
                "engine_name",
                "engine_author",
                "engine_binary_sha256",
                "engine_resolved_path",
                "wdl_loss_thresholds_json",
                "content_hash",
            )
        ),
        where="config_id = ?",
        parameters=(evidence.source_engine_config_id,),
    )
    engine_row = connection.execute(
        "SELECT * FROM performance_engine_configs_v1 WHERE config_id = ?",
        (evidence.source_engine_config_id,),
    ).fetchone()
    if engine_row is None:
        raise LedgerConflictError("move evidence upstream engine config is missing")
    engine = _engine_from_upstream_row(engine_row)
    if engine.config_id != evidence.source_engine_config_id:
        raise LedgerConflictError("move evidence engine config differs from upstream")

    _require_cell_bounds(
        connection,
        table="performance_analysis_runs_v1",
        columns=tuple(
            (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
            for column in (
                "run_id",
                "config_id",
                "bundle_id",
                "username",
                "json_acquisition_id",
                "pgn_acquisition_id",
                "json_parser_version",
                "pgn_parser_version",
                "trust_contract_version",
                "source_adapter_version",
                "recorded_at_utc",
                "content_hash",
            )
        ),
        where="run_id = ?",
        parameters=(evidence.source_run_id,),
    )
    _require_cell_bounds(
        connection,
        table="performance_games_v1",
        columns=tuple(
            (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
            for column in (
                "run_id",
                "source_game_id",
                "source_game_fingerprint",
                "canonical_game_url",
                "start_time_utc",
                "end_time_utc",
                "ratings_available_at_utc",
                "start_time_source",
                "rules",
                "time_class",
                "time_control",
                "white_username",
                "black_username",
                "result",
                "requested_player_color",
                "moves_json",
                "content_hash",
            )
        ),
        where="run_id = ? AND source_game_id = ?",
        parameters=(evidence.source_run_id, evidence.source_game_id),
    )
    run_row = connection.execute(
        "SELECT * FROM performance_analysis_runs_v1 WHERE run_id = ?",
        (evidence.source_run_id,),
    ).fetchone()
    game_row = connection.execute(
        "SELECT * FROM performance_games_v1 WHERE run_id = ? AND source_game_id = ?",
        (evidence.source_run_id, evidence.source_game_id),
    ).fetchone()
    if run_row is None or game_row is None:
        raise LedgerConflictError("move evidence upstream run or game is missing")
    _verify_performance_hash(
        run_row, table="performance analysis run", omit=("recorded_at_utc",)
    )
    _verify_performance_hash(game_row, table="performance game")
    _require_cell_bounds(
        connection,
        table="source_observations_v2",
        columns=(("retrieved_at_utc", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),),
        where="acquisition_id IN (?, ?)",
        parameters=(
            str(run_row["json_acquisition_id"]),
            str(run_row["pgn_acquisition_id"]),
        ),
    )
    json_source = connection.execute(
        "SELECT retrieved_at_utc FROM source_observations_v2 WHERE acquisition_id = ?",
        (str(run_row["json_acquisition_id"]),),
    ).fetchone()
    pgn_source = connection.execute(
        "SELECT retrieved_at_utc FROM source_observations_v2 WHERE acquisition_id = ?",
        (str(run_row["pgn_acquisition_id"]),),
    ).fetchone()
    if json_source is None or pgn_source is None:
        raise LedgerConflictError("move evidence exact source observation is missing")
    exact = (
        str(run_row["config_id"]),
        str(run_row["bundle_id"]),
        str(run_row["json_acquisition_id"]),
        str(run_row["pgn_acquisition_id"]),
        str(run_row["json_parser_version"]),
        str(run_row["pgn_parser_version"]),
        str(game_row["source_game_fingerprint"]),
        str(game_row["end_time_utc"]),
        str(game_row["white_username"]),
        str(game_row["black_username"]),
        str(game_row["result"]),
        str(json_source["retrieved_at_utc"]),
        str(pgn_source["retrieved_at_utc"]),
    )
    expected = (
        evidence.source_engine_config_id,
        evidence.source_bundle_id,
        evidence.json_acquisition_id,
        evidence.pgn_acquisition_id,
        evidence.json_parser_version,
        evidence.pgn_parser_version,
        evidence.source_game_fingerprint,
        utc_text(evidence.game_end_utc),
        evidence.white_username,
        evidence.black_username,
        evidence.result,
        utc_text(evidence.json_source_retrieved_at_utc),
        utc_text(evidence.pgn_source_retrieved_at_utc),
    )
    if exact != expected:
        raise LedgerConflictError("move evidence provenance differs from upstream rows")
    try:
        recorded_at = parse_utc_text(
            str(run_row["recorded_at_utc"]), "recorded_at_utc"
        )
    except Exception as exc:
        raise LedgerConflictError("upstream performance record time is invalid") from exc
    if evidence.derived_at_utc < recorded_at:
        raise LedgerConflictError("move evidence predates upstream analysis completion")

    _require_cell_bounds(
        connection,
        table="performance_positions_v1",
        columns=tuple(
            (column, maximum)
            for column, maximum in (
                ("source_game_id", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
                ("fen", 512),
                ("side_to_move", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
                ("score_kind", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
                ("best_move_uci", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
                ("pv_uci", MAX_MOVE_EVIDENCE_PV_CELL_BYTES),
                ("content_hash", MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES),
            )
        ),
        where="run_id = ? AND source_game_id = ?",
        parameters=(evidence.source_run_id, evidence.source_game_id),
    )
    position_rows = connection.execute(
        """
        SELECT *
        FROM performance_positions_v1
        WHERE run_id = ? AND source_game_id = ?
        ORDER BY position_index
        LIMIT ?
        """,
        (
            evidence.source_run_id,
            evidence.source_game_id,
            MAX_MOVE_EVIDENCE_POSITIONS + 1,
        ),
    ).fetchall()
    if len(position_rows) != len(evidence.positions):
        raise LedgerConflictError("move positions differ from complete upstream evidence")
    for row_value, value in zip(position_rows, evidence.positions, strict=True):
        _verify_performance_hash(row_value, table="performance position")
        if _upstream_position_tuple(row_value) != _position_tuple(value):
            raise LedgerConflictError(
                "move positions differ from complete upstream evidence"
            )

    _require_cell_bounds(
        connection,
        table="performance_move_transitions_v1",
        columns=tuple(
            (column, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES)
            for column in ("source_game_id", "played_move_uci", "mover", "content_hash")
        ),
        where="run_id = ? AND source_game_id = ?",
        parameters=(evidence.source_run_id, evidence.source_game_id),
    )
    move_rows = connection.execute(
        """
        SELECT *
        FROM performance_move_transitions_v1
        WHERE run_id = ? AND source_game_id = ?
        ORDER BY ply
        LIMIT ?
        """,
        (
            evidence.source_run_id,
            evidence.source_game_id,
            MAX_MOVE_EVIDENCE_PLIES + 1,
        ),
    ).fetchall()
    if len(move_rows) != len(evidence.moves):
        raise LedgerConflictError("move transitions differ from complete upstream evidence")
    for row_value, value in zip(move_rows, evidence.moves, strict=True):
        _verify_performance_hash(row_value, table="performance transition")
        if _upstream_move_tuple(row_value) != _move_tuple(value):
            raise LedgerConflictError(
                "move transitions differ from complete upstream evidence"
            )


def _verify_v2_source_replay(
    database_path: Path,
    evidence: MoveGameEvidence,
) -> None:
    """Replay the complete v2 source receipt before derived evidence is trusted."""

    try:
        version = performance_run_version(evidence.source_run_id)
    except PerformanceRunContractError as exc:
        raise LedgerConflictError("move evidence source_run_id is malformed") from exc
    if version == 1:
        return
    try:
        persisted = read_persisted_performance_runs(
            database_path,
            run_ids=(evidence.source_run_id,),
        )[0]
        if (
            persisted.source_receipt is None
            or persisted.engine.config_id != evidence.source_engine_config_id
        ):
            raise LedgerConflictError(
                "v2 move evidence is not bound to one source-replayed run"
            )
        analysis = next(
            (
                item
                for item in persisted.games
                if item.game.source_game_id == evidence.source_game_id
            ),
            None,
        )
        if analysis is None:
            raise LedgerConflictError(
                "v2 move evidence game is absent from its source-replayed run"
            )
        expected = derive_move_game_evidence(
            analysis,
            source_run_id=persisted.run_id,
            engine_contract=persisted.engine,
            derived_at_utc=evidence.derived_at_utc,
            vocabulary=evidence.parameters,
        )
        if expected != evidence:
            raise LedgerConflictError(
                "v2 move evidence differs from its complete source replay"
            )
    except (LedgerConflictError, LedgerNotFoundError, MoveVocabularyError) as exc:
        raise LedgerConflictError("v2 move evidence source replay failed") from exc


@dataclass(frozen=True, slots=True)
class _MoveEvidenceRunGenerationReceipt:
    """Exact source-file generation retained by one private v2 batch scope.

    The derived-evidence tables are intentionally append-only during the
    scope, so their file size and timestamps cannot remain fixed.  The direct
    database binding (device, inode, owner, mode) and exact immutable raw
    JSON/PGN generations must remain fixed instead.
    """

    run_id: str
    persisted_run: PersistedPerformanceRun
    json_content_hash: str
    pgn_content_hash: str
    source_generation: _PerformanceSourceGeneration

    @property
    def database_binding(self) -> tuple[int, int, int, int]:
        return self.source_generation[0][:4]


def _run_raw_content_hashes(
    database_path: Path,
    persisted: PersistedPerformanceRun,
) -> tuple[str, str]:
    """Read the two exact source hashes already authenticated by the replay."""

    acquisition_ids = (
        persisted.json_acquisition_id,
        persisted.pgn_acquisition_id,
    )
    if len(set(acquisition_ids)) != len(acquisition_ids):
        raise LedgerConflictError("move evidence batch source acquisitions collide")
    try:
        with closing(_connect(database_path, read_only=True)) as connection:
            rows = connection.execute(
                "SELECT acquisition_id, content_hash FROM source_observations_v2 "
                "WHERE acquisition_id IN (?, ?) "
                "AND length(CAST(acquisition_id AS BLOB)) <= ? "
                "AND length(CAST(content_hash AS BLOB)) <= ? "
                "ORDER BY acquisition_id",
                (*acquisition_ids, MAX_MOVE_EVIDENCE_SMALL_CELL_BYTES, 64),
            ).fetchall()
    except sqlite3.Error as exc:
        raise LedgerConflictError(
            "move evidence batch source hashes are unavailable"
        ) from exc
    hashes = {str(row["acquisition_id"]): str(row["content_hash"]) for row in rows}
    if set(hashes) != set(acquisition_ids) or any(
        re.fullmatch(r"[0-9a-f]{64}", value) is None for value in hashes.values()
    ):
        raise LedgerConflictError("move evidence batch source hashes are invalid")
    return hashes[persisted.json_acquisition_id], hashes[persisted.pgn_acquisition_id]


def _capture_move_evidence_run_generation(
    database_path: Path,
    persisted: PersistedPerformanceRun,
) -> _MoveEvidenceRunGenerationReceipt:
    """Capture immutable v2 source generations immediately after full replay."""

    if persisted.source_receipt is None:
        raise LedgerConflictError("move evidence batch source receipt is missing")
    json_content_hash, pgn_content_hash = _run_raw_content_hashes(
        database_path,
        persisted,
    )
    try:
        generation = _performance_source_generation(
            _regular_database_path(database_path),
            json_content_hash=json_content_hash,
            pgn_content_hash=pgn_content_hash,
        )
    except Exception as exc:
        raise LedgerConflictError(
            "move evidence batch source generation is unavailable"
        ) from exc
    return _MoveEvidenceRunGenerationReceipt(
        run_id=persisted.run_id,
        persisted_run=persisted,
        json_content_hash=json_content_hash,
        pgn_content_hash=pgn_content_hash,
        source_generation=generation,
    )


def _require_move_evidence_run_generation_current(
    database_path: Path,
    receipt: _MoveEvidenceRunGenerationReceipt,
) -> None:
    """Reject source/raw mutation or direct-file rebind around a fast write."""

    try:
        current = _performance_source_generation(
            _regular_database_path(database_path),
            json_content_hash=receipt.json_content_hash,
            pgn_content_hash=receipt.pgn_content_hash,
        )
    except Exception as exc:
        raise LedgerConflictError(
            "move evidence batch source generation is unavailable"
        ) from exc
    if current[0][:4] != receipt.database_binding:
        raise LedgerConflictError("move evidence batch database binding changed")
    if current[1:] != receipt.source_generation[1:]:
        raise LedgerConflictError("move evidence batch raw source generation changed")


def _verify_move_evidence_run_batch_exit(
    database_path: Path,
    receipt: _MoveEvidenceRunGenerationReceipt,
) -> None:
    """Complete the scope with one current replay and source-generation check."""

    _require_move_evidence_run_generation_current(database_path, receipt)
    try:
        replayed = read_persisted_performance_runs(
            database_path,
            run_ids=(receipt.run_id,),
        )
    except Exception as exc:
        raise LedgerConflictError(
            "move evidence batch source replay changed before scope exit"
        ) from exc
    if len(replayed) != 1 or replayed[0] != receipt.persisted_run:
        raise LedgerConflictError(
            "move evidence batch source replay changed before scope exit"
        )
    _require_move_evidence_run_generation_current(database_path, receipt)


@dataclass(slots=True)
class _ValidatedMoveEvidenceRunBatch:
    """One-use exact v2 replay proof scoped to one store instance."""

    store: object
    run_id: str
    evidence_by_id: dict[str, MoveGameEvidence]
    generation_receipt: _MoveEvidenceRunGenerationReceipt
    remaining_evidence_ids: set[str] = field(default_factory=set)

    def consume(self, store: object, evidence: MoveGameEvidence) -> None:
        if (
            _ACTIVE_MOVE_EVIDENCE_RUN_BATCH.get() is not self
            or _TRUSTED_MOVE_EVIDENCE_RUN_BATCHES.get(id(self)) is not self
        ):
            raise MoveVocabularyError(
                "move evidence batch is untrusted or expired"
            )
        if self.store is not store:
            raise MoveVocabularyError("move evidence batch belongs to another store")
        _require_move_evidence_run_generation_current(
            store.database_path,
            self.generation_receipt,
        )
        expected = self.evidence_by_id.get(evidence.evidence_id)
        if expected is None or expected is not evidence:
            raise MoveVocabularyError("move evidence is outside the validated batch")
        if evidence.evidence_id not in self.remaining_evidence_ids:
            raise MoveVocabularyError("move evidence batch entry was already consumed")
        self.remaining_evidence_ids.remove(evidence.evidence_id)

    def recheck_after_record(self, store: object) -> None:
        if (
            _ACTIVE_MOVE_EVIDENCE_RUN_BATCH.get() is not self
            or _TRUSTED_MOVE_EVIDENCE_RUN_BATCHES.get(id(self)) is not self
        ):
            raise MoveVocabularyError(
                "move evidence batch is untrusted or expired"
            )
        if self.store is not store:
            raise MoveVocabularyError("move evidence batch belongs to another store")
        _require_move_evidence_run_generation_current(
            store.database_path,
            self.generation_receipt,
        )


_ACTIVE_MOVE_EVIDENCE_RUN_BATCH: ContextVar[_ValidatedMoveEvidenceRunBatch | None] = (
    ContextVar("active_move_evidence_run_batch", default=None)
)
# A lexical ContextVar alone cannot distinguish the object issued by
# ``_validated_run_batch`` from a structurally copied private dataclass.  Keep
# the capability registry deliberately short-lived: it contains only a batch
# owned by a live context manager and is removed on every exit path.
_TRUSTED_MOVE_EVIDENCE_RUN_BATCHES: dict[int, _ValidatedMoveEvidenceRunBatch] = {}


def _validate_move_evidence_run_batch(
    database_path: Path,
    evidences: tuple[MoveGameEvidence, ...],
) -> tuple[
    str,
    dict[str, MoveGameEvidence],
    _MoveEvidenceRunGenerationReceipt,
]:
    """Authenticate one bounded v2 run and each exact proposed evidence value."""

    if (
        type(evidences) is not tuple
        or not 1 <= len(evidences) <= MAX_MOVE_EVIDENCE_RUN_BATCH_GAMES
    ):
        raise MoveVocabularyError("move evidence batch size is outside its bound")
    if not all(isinstance(item, MoveGameEvidence) for item in evidences):
        raise MoveVocabularyError("move evidence batch requires MoveGameEvidence")
    for evidence in evidences:
        _require_bounds(evidence)
        _require_input_cell_bounds(evidence)
    run_ids = {item.source_run_id for item in evidences}
    game_ids = {item.source_game_id for item in evidences}
    evidence_ids = {item.evidence_id for item in evidences}
    if len(run_ids) != 1:
        raise MoveVocabularyError("move evidence batch cannot mix source runs")
    if len(game_ids) != len(evidences) or len(evidence_ids) != len(evidences):
        raise MoveVocabularyError("move evidence batch contains duplicate games")
    run_id = evidences[0].source_run_id
    try:
        if performance_run_version(run_id) != 2:
            raise MoveVocabularyError("move evidence batch requires one v2 source run")
    except PerformanceRunContractError as exc:
        raise MoveVocabularyError("move evidence batch source_run_id is malformed") from exc
    try:
        persisted_rows = read_persisted_performance_runs(
            database_path,
            run_ids=(run_id,),
        )
        if len(persisted_rows) != 1:
            raise LedgerConflictError("move evidence batch source replay is ambiguous")
        persisted = persisted_rows[0]
        if persisted.run_id != run_id or persisted.source_receipt is None:
            raise LedgerConflictError(
                "move evidence batch is not bound to one source-replayed run"
            )
        analyses = {item.game.source_game_id: item for item in persisted.games}
        if len(analyses) != len(persisted.games):
            raise LedgerConflictError("move evidence batch source replay repeats a game")
        expected_by_id: dict[str, MoveGameEvidence] = {}
        for evidence in evidences:
            analysis = analyses.get(evidence.source_game_id)
            if analysis is None or persisted.engine.config_id != evidence.source_engine_config_id:
                raise LedgerConflictError(
                    "move evidence batch game is absent from its source-replayed run"
                )
            expected = derive_move_game_evidence(
                analysis,
                source_run_id=persisted.run_id,
                engine_contract=persisted.engine,
                derived_at_utc=evidence.derived_at_utc,
                vocabulary=evidence.parameters,
            )
            if expected != evidence:
                raise LedgerConflictError(
                    "move evidence batch differs from its complete source replay"
                )
            expected_by_id[evidence.evidence_id] = evidence
        return (
            run_id,
            expected_by_id,
            _capture_move_evidence_run_generation(database_path, persisted),
        )
    except (LedgerConflictError, LedgerNotFoundError, MoveVocabularyError) as exc:
        raise LedgerConflictError("move evidence batch source replay failed") from exc


def _verify_recorded_move_snapshot(
    connection: sqlite3.Connection,
    evidence: MoveGameEvidence,
) -> None:
    """Verify the exact complete row set before the write can commit."""

    rows = _load_move_snapshot_rows(connection, evidence.evidence_id)
    root, vocabulary, positions, moves, labels, facts = rows
    persisted_derived_at = str(root["derived_at_utc"])
    _require_exact_row_values(
        vocabulary,
        _vocabulary_values(evidence.parameters),
        label="move vocabulary",
    )
    _require_exact_row_values(
        root,
        _evidence_values(evidence, derived_at_text=persisted_derived_at),
        label="move evidence root",
    )
    _require_exact_row_set(
        positions,
        [_position_values(evidence.evidence_id, value) for value in evidence.positions],
        label="move position rows",
    )
    _require_exact_row_set(
        moves,
        [_move_values(evidence.evidence_id, value) for value in evidence.moves],
        label="move fact rows",
    )
    _require_exact_row_set(
        labels,
        [_label_values(evidence.evidence_id, value) for value in evidence.labels],
        label="move label rows",
    )
    expected_facts = sorted(
        (
            _player_fact_values(evidence.evidence_id, value)
            for value in evidence.player_facts
        ),
        key=lambda item: (
            0 if item["player_color"] == "white" else 1,
            {
                "advantage_conversion": 0,
                "recovery": 1,
                "punishment": 2,
            }[str(item["fact_kind"])],
        ),
    )
    _require_exact_row_set(
        facts,
        expected_facts,
        label="player-game fact rows",
    )
    reconstructed = _reconstruct_move_game_evidence(
        evidence_id=evidence.evidence_id,
        row=root,
        vocabulary_row=vocabulary,
        position_rows=positions,
        move_rows=moves,
        label_rows=labels,
        fact_rows=facts,
    )
    try:
        expected = replace(
            evidence,
            derived_at_utc=parse_utc_text(
                persisted_derived_at, "persisted derived_at_utc"
            ),
        )
    except Exception as exc:
        raise LedgerConflictError(
            "persisted move evidence timestamp is invalid"
        ) from exc
    if reconstructed != expected:
        raise LedgerConflictError(
            "persisted move evidence differs from deterministic evidence"
        )


class MoveEvidenceStore:
    """Install the additive schema and record exact deterministic evidence."""

    def __init__(self, database_path: Path) -> None:
        if not database_path.is_file():
            raise LedgerNotFoundError("move evidence requires an existing performance store")
        self.database_path = database_path
        with closing(_connect(database_path, read_only=False)) as connection:
            required = {
                "schema_migrations",
                "source_observations_v2",
                "performance_engine_configs_v1",
                "performance_analysis_runs_v1",
                "performance_games_v1",
                "performance_positions_v1",
                "performance_move_transitions_v1",
            }
            present = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if not required.issubset(present):
                raise LedgerConflictError("move evidence requires performance evidence v1")
            applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (MOVE_EVIDENCE_MIGRATION_ID,),
            ).fetchone()
            if applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _MIGRATION
                    + "\n"
                    + _append_only_sql()
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{MOVE_EVIDENCE_MIGRATION_ID}');\nCOMMIT;"
                )
            guards_applied = connection.execute(
                "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                (MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID,),
            ).fetchone()
            if guards_applied is None:
                connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _insert_guard_sql()
                    + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                    + f"('{MOVE_EVIDENCE_INSERT_GUARD_MIGRATION_ID}');\nCOMMIT;"
                )

    @contextmanager
    def _validated_run_batch(
        self,
        evidences: tuple[MoveGameEvidence, ...],
    ) -> Iterator[MoveEvidenceStore]:
        """Authenticate one v2 run once, then consume exact per-game writes.

        The context is intentionally one-use and store-instance-bound.  It
        replaces only the duplicate complete source replay in ``record``;
        every ``record`` call still opens its own transaction and executes the
        existing upstream and persisted-snapshot validators.
        """

        if _ACTIVE_MOVE_EVIDENCE_RUN_BATCH.get() is not None:
            raise MoveVocabularyError("move evidence run batches cannot be nested")
        run_id, evidence_by_id, generation_receipt = _validate_move_evidence_run_batch(
            self.database_path,
            evidences,
        )
        batch = _ValidatedMoveEvidenceRunBatch(
            store=self,
            run_id=run_id,
            evidence_by_id=evidence_by_id,
            generation_receipt=generation_receipt,
            remaining_evidence_ids=set(evidence_by_id),
        )
        _TRUSTED_MOVE_EVIDENCE_RUN_BATCHES[id(batch)] = batch
        token = _ACTIVE_MOVE_EVIDENCE_RUN_BATCH.set(batch)
        try:
            yield self
        except BaseException:
            raise
        else:
            if batch.remaining_evidence_ids:
                raise MoveVocabularyError(
                    "move evidence batch exited before every entry was consumed"
                )
            _verify_move_evidence_run_batch_exit(
                self.database_path,
                batch.generation_receipt,
            )
        finally:
            _ACTIVE_MOVE_EVIDENCE_RUN_BATCH.reset(token)
            _TRUSTED_MOVE_EVIDENCE_RUN_BATCHES.pop(id(batch), None)

    def record(self, evidence: MoveGameEvidence) -> dict[str, int]:
        if not isinstance(evidence, MoveGameEvidence):
            raise MoveVocabularyError("record requires MoveGameEvidence")
        _require_bounds(evidence)
        _require_input_cell_bounds(evidence)
        active_batch = _ACTIVE_MOVE_EVIDENCE_RUN_BATCH.get()
        if active_batch is not None:
            active_batch.consume(self, evidence)
        else:
            _verify_v2_source_replay(self.database_path, evidence)
        parameters = evidence.parameters
        evidence_id = evidence.evidence_id
        counts = {
            "vocabulary": 0,
            "evidence_set": 0,
            "positions": 0,
            "moves": 0,
            "labels": 0,
            "player_facts": 0,
        }
        with closing(_connect(self.database_path, read_only=False)) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _verify_upstream(connection, evidence)
                counts["vocabulary"] = int(
                    _insert_idempotent(
                        connection,
                        table="move_vocabulary_configs_v1",
                        key_columns=("vocabulary_id",),
                        values=_vocabulary_values(parameters),
                    )
                )
                existing_evidence = connection.execute(
                    "SELECT derived_at_utc FROM move_game_evidence_sets_v1 "
                    "WHERE evidence_id = ?",
                    (evidence_id,),
                ).fetchone()
                persisted_derived_at = (
                    str(existing_evidence["derived_at_utc"])
                    if existing_evidence is not None
                    else utc_text(evidence.derived_at_utc)
                )
                counts["evidence_set"] = int(
                    _insert_idempotent(
                        connection,
                        table="move_game_evidence_sets_v1",
                        key_columns=("evidence_id",),
                        values=_evidence_values(
                            evidence,
                            # Preserve the first recorded operational timestamp
                            # on semantic replay.  It is committed by the row
                            # hash but deliberately excluded from evidence_id.
                            derived_at_text=persisted_derived_at,
                        ),
                    )
                )
                for position in evidence.positions:
                    counts["positions"] += int(
                        _insert_idempotent(
                            connection,
                            table="move_raw_positions_v1",
                            key_columns=("evidence_id", "position_index"),
                            values=_position_values(evidence_id, position),
                        )
                    )
                for move in evidence.moves:
                    counts["moves"] += int(
                        _insert_idempotent(
                            connection,
                            table="move_raw_facts_v1",
                            key_columns=("evidence_id", "ply"),
                            values=_move_values(evidence_id, move),
                        )
                    )
                for label in evidence.labels:
                    counts["labels"] += int(
                        _insert_idempotent(
                            connection,
                            table="move_derived_labels_v1",
                            key_columns=("evidence_id", "ply"),
                            values=_label_values(evidence_id, label),
                        )
                    )
                for fact in evidence.player_facts:
                    counts["player_facts"] += int(
                        _insert_idempotent(
                            connection,
                            table="move_player_game_facts_v1",
                            key_columns=("evidence_id", "player_color", "fact_kind"),
                            values=_player_fact_values(evidence_id, fact),
                        )
                    )
                _verify_recorded_move_snapshot(connection, evidence)
        if active_batch is not None:
            active_batch.recheck_after_record(self)
        return counts


def _check_hash(row: sqlite3.Row) -> None:
    values = {key: row[key] for key in row.keys() if key != "content_hash"}
    if str(row["content_hash"]) != _content_hash(values):
        raise LedgerConflictError("move evidence row content hash is inconsistent")


def _reconstruct_move_game_evidence(
    *,
    evidence_id: str,
    row: sqlite3.Row,
    vocabulary_row: sqlite3.Row,
    position_rows: list[sqlite3.Row],
    move_rows: list[sqlite3.Row],
    label_rows: list[sqlite3.Row],
    fact_rows: list[sqlite3.Row],
) -> MoveGameEvidence:
    try:
        _check_hash(row)
        _check_hash(vocabulary_row)
        parameters = MoveVocabularyParameters(
            inaccuracy_loss_millionths=int(
                vocabulary_row["inaccuracy_loss_millionths"]
            ),
            mistake_loss_millionths=int(vocabulary_row["mistake_loss_millionths"]),
            severe_loss_millionths=int(vocabulary_row["severe_loss_millionths"]),
            first_error_loss_millionths=int(
                vocabulary_row["first_error_loss_millionths"]
            ),
            winning_expectation_millionths=int(
                vocabulary_row["winning_expectation_millionths"]
            ),
            losing_expectation_millionths=int(
                vocabulary_row["losing_expectation_millionths"]
            ),
            recovered_expectation_millionths=int(
                vocabulary_row["recovered_expectation_millionths"]
            ),
            punishment_error_loss_millionths=int(
                vocabulary_row["punishment_error_loss_millionths"]
            ),
            contract_version=str(vocabulary_row["contract_version"]),
            adapter_version=str(vocabulary_row["adapter_version"]),
        )
        if parameters.vocabulary_id != str(row["vocabulary_id"]):
            raise LedgerConflictError("stored move vocabulary identity is inconsistent")
        positions: list[MovePositionFact] = []
        for item in position_rows:
            _check_hash(item)
            position = MovePositionFact(
                source_game_id=str(item["source_game_id"]),
                position_index=int(item["position_index"]),
                fen=str(item["fen"]),
                side_to_move=str(item["side_to_move"]),
                score_kind=str(item["score_kind"]),
                centipawns_white=(
                    int(item["centipawns_white"])
                    if item["centipawns_white"] is not None
                    else None
                ),
                mate_for_white=(
                    int(item["mate_for_white"])
                    if item["mate_for_white"] is not None
                    else None
                ),
                wdl_white=(
                    int(item["wdl_white_win"]),
                    int(item["wdl_draw"]),
                    int(item["wdl_white_loss"]),
                ),
                best_move_uci=(
                    str(item["best_move_uci"])
                    if item["best_move_uci"] is not None
                    else None
                ),
                depth=int(item["depth"]),
                selective_depth=int(item["selective_depth"]),
                nodes=int(item["nodes"]),
                pv_uci=str(item["pv_uci"]),
                terminal=bool(item["terminal"]),
            )
            if position.position_fact_id != str(item["position_fact_id"]):
                raise LedgerConflictError("stored move position identity is inconsistent")
            positions.append(position)
        moves: list[MoveRawFact] = []
        for item in move_rows:
            _check_hash(item)
            reason = (
                MissingValueReason(str(item["centipawn_loss_missing_reason"]))
                if item["centipawn_loss_missing_reason"] is not None
                else None
            )
            move = MoveRawFact(
                source_game_id=str(item["source_game_id"]),
                ply=int(item["ply"]),
                move_number=int(item["move_number"]),
                played_move_uci=str(item["played_move_uci"]),
                mover=str(item["mover"]),
                player_username=str(item["player_username"]),
                opponent_username=str(item["opponent_username"]),
                before_position_fact_id=str(item["before_position_fact_id"]),
                after_position_fact_id=str(item["after_position_fact_id"]),
                expected_before_millionths=int(item["expected_before_millionths"]),
                expected_after_millionths=int(item["expected_after_millionths"]),
                wdl_loss_millionths=int(item["wdl_loss_millionths"]),
                centipawn_loss=(
                    int(item["centipawn_loss"])
                    if item["centipawn_loss"] is not None
                    else None
                ),
                centipawn_loss_missing_reason=reason,
                missed_winning_advantage=bool(item["missed_winning_advantage"]),
                missed_forced_mate=bool(item["missed_forced_mate"]),
            )
            if move.move_fact_id != str(item["move_fact_id"]):
                raise LedgerConflictError("stored raw move identity is inconsistent")
            moves.append(move)
        labels: list[MoveLabel] = []
        for item in label_rows:
            _check_hash(item)
            label = MoveLabel(
                move_fact_id=str(item["move_fact_id"]),
                source_game_id=str(item["source_game_id"]),
                ply=int(item["ply"]),
                player_color=str(item["player_color"]),
                severity=MoveSeverity(str(item["severity"])),
                first_error_eligible=bool(item["first_error_eligible"]),
                played_engine_best_move=bool(item["played_engine_best_move"]),
                vocabulary_id=str(item["vocabulary_id"]),
            )
            if label.label_id != str(item["label_id"]):
                raise LedgerConflictError("stored move label identity is inconsistent")
            labels.append(label)
        facts = []
        for item in fact_rows:
            _check_hash(item)
            fact = PlayerGameFact(
                source_game_id=str(item["source_game_id"]),
                player_color=str(item["player_color"]),
                player_username=str(item["player_username"]),
                opponent_username=str(item["opponent_username"]),
                fact_kind=MoveFactKind(str(item["fact_kind"])),
                status=MoveFactStatus(str(item["status"])),
                trigger_position_index=(
                    int(item["trigger_position_index"])
                    if item["trigger_position_index"] is not None
                    else None
                ),
                resolution_position_index=(
                    int(item["resolution_position_index"])
                    if item["resolution_position_index"] is not None
                    else None
                ),
                trigger_expectation_millionths=(
                    int(item["trigger_expectation_millionths"])
                    if item["trigger_expectation_millionths"] is not None
                    else None
                ),
                missing_reason=(
                    MissingValueReason(str(item["missing_reason"]))
                    if item["missing_reason"] is not None
                    else None
                ),
                vocabulary_id=str(item["vocabulary_id"]),
            )
            if fact.fact_id != str(item["fact_id"]):
                raise LedgerConflictError("stored player-game fact identity is inconsistent")
            facts.append(fact)
        evidence = MoveGameEvidence(
            source_run_id=str(row["source_run_id"]),
            source_engine_config_id=str(row["source_engine_config_id"]),
            source_bundle_id=str(row["source_bundle_id"]),
            json_acquisition_id=str(row["json_acquisition_id"]),
            pgn_acquisition_id=str(row["pgn_acquisition_id"]),
            json_parser_version=str(row["json_parser_version"]),
            pgn_parser_version=str(row["pgn_parser_version"]),
            source_game_id=str(row["source_game_id"]),
            source_game_fingerprint=str(row["source_game_fingerprint"]),
            white_username=str(row["white_username"]),
            black_username=str(row["black_username"]),
            result=str(row["result"]),
            game_end_utc=parse_utc_text(str(row["game_end_utc"]), "game_end_utc"),
            json_source_retrieved_at_utc=parse_utc_text(
                str(row["json_source_retrieved_at_utc"]),
                "json_source_retrieved_at_utc",
            ),
            pgn_source_retrieved_at_utc=parse_utc_text(
                str(row["pgn_source_retrieved_at_utc"]),
                "pgn_source_retrieved_at_utc",
            ),
            derived_at_utc=parse_utc_text(
                str(row["derived_at_utc"]), "derived_at_utc"
            ),
            parameters=parameters,
            positions=tuple(positions),
            moves=tuple(moves),
            labels=tuple(labels),
            player_facts=tuple(facts),
        )
        _require_bounds(evidence)
        if evidence.evidence_id != evidence_id:
            raise LedgerConflictError("stored move evidence identity is inconsistent")
        if int(row["position_count"]) != len(positions) or int(row["move_count"]) != len(
            moves
        ):
            raise LedgerConflictError("stored move evidence counts are inconsistent")
        return evidence
    except LedgerConflictError:
        raise
    except Exception as exc:
        raise LedgerConflictError("stored move evidence is invalid") from exc


def read_move_game_evidence(database_path: Path, evidence_id: str) -> MoveGameEvidence:
    """Read and validate one locally preserved, bounded evidence set.

    The complete snapshot is preflighted and reconstructed inside one explicit
    read transaction.  The reader never migrates or mutates the database.
    """

    if not isinstance(evidence_id, str) or not _MOVE_EVIDENCE_ID_RE.fullmatch(
        evidence_id
    ):
        raise LedgerNotFoundError("move evidence identity is malformed")
    with closing(_connect(database_path, read_only=True)) as connection:
        connection.execute("BEGIN")
        try:
            rows = _load_move_snapshot_rows(connection, evidence_id)
            evidence = _reconstruct_move_game_evidence(
                evidence_id=evidence_id,
                row=rows[0],
                vocabulary_row=rows[1],
                position_rows=rows[2],
                move_rows=rows[3],
                label_rows=rows[4],
                fact_rows=rows[5],
            )
        finally:
            connection.rollback()
    _verify_v2_source_replay(database_path, evidence)
    return evidence
