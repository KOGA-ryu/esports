"""Append-only post-game Stockfish runs and derived feature evidence."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from probability_lab.acquisition import AcquisitionStore, SourceAcquisition
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.san import SAN_CONVERTER_VERSION
from probability_lab.stockfish import STOCKFISH_ADAPTER_VERSION, StockfishAnalysis


_MIGRATION_ID = "2026-08-15-stockfish-postgame-v1"


_MIGRATION = """
CREATE TABLE engine_analysis_runs (
    run_id TEXT PRIMARY KEY,
    acquisition_id TEXT NOT NULL REFERENCES source_acquisitions(acquisition_id),
    created_at_utc TEXT NOT NULL,
    adapter_version TEXT NOT NULL,
    san_converter_version TEXT NOT NULL,
    engine_name TEXT NOT NULL,
    engine_author TEXT NOT NULL,
    engine_binary_sha256 TEXT NOT NULL,
    engine_resolved_path TEXT NOT NULL,
    node_limit INTEGER NOT NULL CHECK(node_limit BETWEEN 1000 AND 1000000),
    threads INTEGER NOT NULL CHECK(threads = 1),
    hash_mebibytes INTEGER NOT NULL CHECK(hash_mebibytes BETWEEN 1 AND 1024),
    game_count INTEGER NOT NULL CHECK(game_count >= 1),
    position_count INTEGER NOT NULL CHECK(position_count >= game_count),
    transition_count INTEGER NOT NULL CHECK(transition_count >= 0),
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE engine_analysis_games (
    run_id TEXT NOT NULL REFERENCES engine_analysis_runs(run_id),
    match_id TEXT NOT NULL,
    white_competitor_id TEXT NOT NULL,
    black_competitor_id TEXT NOT NULL,
    moves_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, match_id),
    CHECK(white_competitor_id <> black_competitor_id)
) STRICT;

CREATE TABLE engine_position_evaluations (
    run_id TEXT NOT NULL,
    match_id TEXT NOT NULL,
    position_index INTEGER NOT NULL CHECK(position_index >= 0),
    fen TEXT NOT NULL,
    side_to_move TEXT NOT NULL CHECK(side_to_move IN ('white', 'black')),
    score_kind TEXT NOT NULL CHECK(score_kind IN ('cp', 'mate')),
    centipawns_white INTEGER,
    mate_for_white INTEGER,
    numeric_white INTEGER NOT NULL,
    wdl_white_win INTEGER NOT NULL CHECK(wdl_white_win BETWEEN 0 AND 1000),
    wdl_draw INTEGER NOT NULL CHECK(wdl_draw BETWEEN 0 AND 1000),
    wdl_white_loss INTEGER NOT NULL CHECK(wdl_white_loss BETWEEN 0 AND 1000),
    best_move_uci TEXT NOT NULL,
    depth INTEGER NOT NULL CHECK(depth >= 1),
    selective_depth INTEGER NOT NULL CHECK(selective_depth >= 0),
    nodes INTEGER NOT NULL CHECK(nodes >= 1),
    pv_uci TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, match_id, position_index),
    FOREIGN KEY(run_id, match_id) REFERENCES engine_analysis_games(run_id, match_id),
    CHECK(wdl_white_win + wdl_draw + wdl_white_loss = 1000),
    CHECK(
        (score_kind = 'cp' AND centipawns_white IS NOT NULL AND mate_for_white IS NULL)
        OR
        (score_kind = 'mate' AND centipawns_white IS NULL AND mate_for_white IS NOT NULL)
    )
) STRICT;

CREATE TABLE engine_move_features (
    run_id TEXT NOT NULL,
    match_id TEXT NOT NULL,
    ply INTEGER NOT NULL CHECK(ply >= 1),
    played_move_uci TEXT NOT NULL,
    mover TEXT NOT NULL CHECK(mover IN ('white', 'black')),
    centipawn_loss INTEGER CHECK(centipawn_loss >= 0),
    absolute_eval_swing INTEGER CHECK(absolute_eval_swing >= 0),
    mate_transition INTEGER NOT NULL CHECK(mate_transition IN (0, 1)),
    category TEXT NOT NULL CHECK(
        category IN ('normal', 'inaccuracy', 'mistake', 'blunder', 'mate_transition')
    ),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, match_id, ply),
    FOREIGN KEY(run_id, match_id) REFERENCES engine_analysis_games(run_id, match_id),
    CHECK(
        (mate_transition = 1 AND centipawn_loss IS NULL
         AND absolute_eval_swing IS NULL AND category = 'mate_transition')
        OR
        (mate_transition = 0 AND centipawn_loss IS NOT NULL
         AND absolute_eval_swing IS NOT NULL AND category <> 'mate_transition')
    )
) STRICT;

CREATE TABLE engine_game_features (
    run_id TEXT NOT NULL,
    match_id TEXT NOT NULL,
    analysed_positions INTEGER NOT NULL CHECK(analysed_positions >= 1),
    analysed_transitions INTEGER NOT NULL CHECK(analysed_transitions >= 0),
    analysed_centipawn_transitions INTEGER NOT NULL CHECK(analysed_centipawn_transitions >= 0),
    mate_transitions INTEGER NOT NULL CHECK(mate_transitions >= 0),
    mean_absolute_eval_swing REAL NOT NULL CHECK(mean_absolute_eval_swing >= 0.0),
    white_mean_centipawn_loss REAL NOT NULL CHECK(white_mean_centipawn_loss >= 0.0),
    black_mean_centipawn_loss REAL NOT NULL CHECK(black_mean_centipawn_loss >= 0.0),
    white_max_centipawn_loss INTEGER NOT NULL CHECK(white_max_centipawn_loss >= 0),
    black_max_centipawn_loss INTEGER NOT NULL CHECK(black_max_centipawn_loss >= 0),
    white_blunders INTEGER NOT NULL CHECK(white_blunders >= 0),
    black_blunders INTEGER NOT NULL CHECK(black_blunders >= 0),
    white_mistakes INTEGER NOT NULL CHECK(white_mistakes >= 0),
    black_mistakes INTEGER NOT NULL CHECK(black_mistakes >= 0),
    white_inaccuracies INTEGER NOT NULL CHECK(white_inaccuracies >= 0),
    black_inaccuracies INTEGER NOT NULL CHECK(black_inaccuracies >= 0),
    white_mate_transitions INTEGER NOT NULL CHECK(white_mate_transitions >= 0),
    black_mate_transitions INTEGER NOT NULL CHECK(black_mate_transitions >= 0),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(run_id, match_id),
    FOREIGN KEY(run_id, match_id) REFERENCES engine_analysis_games(run_id, match_id)
) STRICT;

CREATE INDEX engine_runs_acquisition_order
ON engine_analysis_runs(acquisition_id, created_at_utc, run_id);
CREATE INDEX engine_move_loss_order
ON engine_move_features(run_id, centipawn_loss DESC, match_id, ply);

CREATE TRIGGER engine_run_requires_validated_acquisition
BEFORE INSERT ON engine_analysis_runs
WHEN NOT EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'validated'
) OR EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
)
BEGIN SELECT RAISE(ABORT, 'engine run requires validated acquisition'); END;

CREATE TRIGGER engine_analysis_runs_append_only_update
BEFORE UPDATE ON engine_analysis_runs
BEGIN SELECT RAISE(ABORT, 'engine analysis runs are append-only'); END;
CREATE TRIGGER engine_analysis_runs_append_only_delete
BEFORE DELETE ON engine_analysis_runs
BEGIN SELECT RAISE(ABORT, 'engine analysis runs are append-only'); END;
CREATE TRIGGER engine_analysis_games_append_only_update
BEFORE UPDATE ON engine_analysis_games
BEGIN SELECT RAISE(ABORT, 'engine analysis games are append-only'); END;
CREATE TRIGGER engine_analysis_games_append_only_delete
BEFORE DELETE ON engine_analysis_games
BEGIN SELECT RAISE(ABORT, 'engine analysis games are append-only'); END;
CREATE TRIGGER engine_position_evaluations_append_only_update
BEFORE UPDATE ON engine_position_evaluations
BEGIN SELECT RAISE(ABORT, 'engine position evaluations are append-only'); END;
CREATE TRIGGER engine_position_evaluations_append_only_delete
BEFORE DELETE ON engine_position_evaluations
BEGIN SELECT RAISE(ABORT, 'engine position evaluations are append-only'); END;
CREATE TRIGGER engine_move_features_append_only_update
BEFORE UPDATE ON engine_move_features
BEGIN SELECT RAISE(ABORT, 'engine move features are append-only'); END;
CREATE TRIGGER engine_move_features_append_only_delete
BEFORE DELETE ON engine_move_features
BEGIN SELECT RAISE(ABORT, 'engine move features are append-only'); END;
CREATE TRIGGER engine_game_features_append_only_update
BEFORE UPDATE ON engine_game_features
BEGIN SELECT RAISE(ABORT, 'engine game features are append-only'); END;
CREATE TRIGGER engine_game_features_append_only_delete
BEFORE DELETE ON engine_game_features
BEGIN SELECT RAISE(ABORT, 'engine game features are append-only'); END;
"""


@dataclass(frozen=True, slots=True)
class EngineRecordResult:
    run_id: str
    inserted_run: bool
    inserted_games: int
    inserted_positions: int
    inserted_move_features: int
    inserted_game_features: int


def _row_hash(values: dict[str, object]) -> str:
    return semantic_id("row-v1", values)


def _insert_idempotent(
    connection: sqlite3.Connection,
    *,
    table: str,
    key_columns: tuple[str, ...],
    values: dict[str, object],
) -> bool:
    where = " AND ".join(f"{column} = ?" for column in key_columns)
    key_values = tuple(values[column] for column in key_columns)
    existing = connection.execute(
        f"SELECT content_hash FROM {table} WHERE {where}", key_values
    ).fetchone()
    content_hash = _row_hash(values)
    if existing is not None:
        if existing["content_hash"] != content_hash:
            raise LedgerConflictError(f"conflicting redefinition of {table}")
        return False
    columns = (*values.keys(), "content_hash")
    connection.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
        f"({', '.join('?' for _ in columns)})",
        (*values.values(), content_hash),
    )
    return True


class EngineEvidenceStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        AcquisitionStore(database_path)
        with closing(self._connect()) as connection:
            with connection:
                applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_MIGRATION_ID,),
                ).fetchone()
                if applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_MIGRATION_ID}');\nCOMMIT;"
                    )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def record(
        self, acquisition: SourceAcquisition, analysis: StockfishAnalysis
    ) -> EngineRecordResult:
        run_id = analysis.run_id_for(acquisition.acquisition_id)
        game_ids = {game.match_id for game in analysis.games}
        if {position.match_id for position in analysis.positions} - game_ids:
            raise DomainValidationError("engine positions reference an unknown game")
        if {feature.match_id for feature in analysis.move_features} - game_ids:
            raise DomainValidationError("engine move features reference an unknown game")
        if {feature.match_id for feature in analysis.game_features} != game_ids:
            raise DomainValidationError("engine game summaries do not match analysed games")
        run_values: dict[str, object] = {
            "run_id": run_id,
            "acquisition_id": acquisition.acquisition_id,
            "created_at_utc": utc_text(acquisition.retrieved_at_utc),
            "adapter_version": STOCKFISH_ADAPTER_VERSION,
            "san_converter_version": SAN_CONVERTER_VERSION,
            "engine_name": analysis.engine.name,
            "engine_author": analysis.engine.author,
            "engine_binary_sha256": analysis.engine.binary_sha256,
            "engine_resolved_path": analysis.engine.resolved_path,
            "node_limit": analysis.config.node_limit,
            "threads": 1,
            "hash_mebibytes": analysis.config.hash_mebibytes,
            "game_count": len(analysis.games),
            "position_count": len(analysis.positions),
            "transition_count": len(analysis.move_features),
        }
        counts = {
            "run": 0,
            "games": 0,
            "positions": 0,
            "move_features": 0,
            "game_features": 0,
        }
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                counts["run"] += _insert_idempotent(
                    connection,
                    table="engine_analysis_runs",
                    key_columns=("run_id",),
                    values=run_values,
                )
                for game in analysis.games:
                    counts["games"] += _insert_idempotent(
                        connection,
                        table="engine_analysis_games",
                        key_columns=("run_id", "match_id"),
                        values={
                            "run_id": run_id,
                            "match_id": game.match_id,
                            "white_competitor_id": game.white_competitor_id,
                            "black_competitor_id": game.black_competitor_id,
                            "moves_json": canonical_json(list(game.moves)),
                        },
                    )
                for position in analysis.positions:
                    counts["positions"] += _insert_idempotent(
                        connection,
                        table="engine_position_evaluations",
                        key_columns=("run_id", "match_id", "position_index"),
                        values={
                            "run_id": run_id,
                            "match_id": position.match_id,
                            "position_index": position.position_index,
                            "fen": position.fen,
                            "side_to_move": position.side_to_move,
                            "score_kind": position.score_kind,
                            "centipawns_white": position.centipawns_white,
                            "mate_for_white": position.mate_for_white,
                            "numeric_white": position.numeric_white,
                            "wdl_white_win": position.wdl_white[0],
                            "wdl_draw": position.wdl_white[1],
                            "wdl_white_loss": position.wdl_white[2],
                            "best_move_uci": position.best_move_uci,
                            "depth": position.depth,
                            "selective_depth": position.selective_depth,
                            "nodes": position.nodes,
                            "pv_uci": position.pv_uci,
                        },
                    )
                for feature in analysis.move_features:
                    counts["move_features"] += _insert_idempotent(
                        connection,
                        table="engine_move_features",
                        key_columns=("run_id", "match_id", "ply"),
                        values={
                            "run_id": run_id,
                            "match_id": feature.match_id,
                            "ply": feature.ply,
                            "played_move_uci": feature.played_move_uci,
                            "mover": feature.mover,
                            "centipawn_loss": feature.centipawn_loss,
                            "absolute_eval_swing": feature.absolute_eval_swing,
                            "mate_transition": int(feature.mate_transition),
                            "category": feature.category,
                        },
                    )
                for feature in analysis.game_features:
                    counts["game_features"] += _insert_idempotent(
                        connection,
                        table="engine_game_features",
                        key_columns=("run_id", "match_id"),
                        values={
                            "run_id": run_id,
                            "match_id": feature.match_id,
                            "analysed_positions": feature.analysed_positions,
                            "analysed_transitions": feature.analysed_transitions,
                            "analysed_centipawn_transitions": (
                                feature.analysed_centipawn_transitions
                            ),
                            "mate_transitions": feature.mate_transitions,
                            "mean_absolute_eval_swing": feature.mean_absolute_eval_swing,
                            "white_mean_centipawn_loss": feature.white_mean_centipawn_loss,
                            "black_mean_centipawn_loss": feature.black_mean_centipawn_loss,
                            "white_max_centipawn_loss": feature.white_max_centipawn_loss,
                            "black_max_centipawn_loss": feature.black_max_centipawn_loss,
                            "white_blunders": feature.white_blunders,
                            "black_blunders": feature.black_blunders,
                            "white_mistakes": feature.white_mistakes,
                            "black_mistakes": feature.black_mistakes,
                            "white_inaccuracies": feature.white_inaccuracies,
                            "black_inaccuracies": feature.black_inaccuracies,
                            "white_mate_transitions": feature.white_mate_transitions,
                            "black_mate_transitions": feature.black_mate_transitions,
                        },
                    )
        return EngineRecordResult(
            run_id=run_id,
            inserted_run=bool(counts["run"]),
            inserted_games=counts["games"],
            inserted_positions=counts["positions"],
            inserted_move_features=counts["move_features"],
            inserted_game_features=counts["game_features"],
        )


def read_engine_report(
    database_path: Path, *, run_id: str | None = None
) -> dict[str, object]:
    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    with closing(sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        try:
            if run_id is None:
                run = connection.execute(
                    "SELECT * FROM engine_analysis_runs "
                    "ORDER BY created_at_utc DESC, run_id DESC LIMIT 1"
                ).fetchone()
            else:
                run = connection.execute(
                    "SELECT * FROM engine_analysis_runs WHERE run_id = ?", (run_id,)
                ).fetchone()
        except sqlite3.OperationalError as exc:
            raise LedgerNotFoundError("ledger has no Stockfish migration") from exc
        if run is None:
            raise LedgerNotFoundError("Stockfish analysis run does not exist")
        summaries = connection.execute(
            "SELECT * FROM engine_game_features WHERE run_id = ? ORDER BY match_id",
            (run["run_id"],),
        ).fetchall()
        critical = connection.execute(
            """
            SELECT match_id, ply, played_move_uci, mover, centipawn_loss,
                   absolute_eval_swing, mate_transition, category
            FROM engine_move_features
            WHERE run_id = ?
            ORDER BY mate_transition DESC, centipawn_loss DESC, match_id, ply
            LIMIT 20
            """,
            (run["run_id"],),
        ).fetchall()
    return {
        "run_id": run["run_id"],
        "acquisition_id": run["acquisition_id"],
        "created_at_utc": run["created_at_utc"],
        "adapter_version": run["adapter_version"],
        "san_converter_version": run["san_converter_version"],
        "engine": {
            "name": run["engine_name"],
            "author": run["engine_author"],
            "binary_sha256": run["engine_binary_sha256"],
            "resolved_path": run["engine_resolved_path"],
        },
        "limits": {
            "node_limit": run["node_limit"],
            "threads": run["threads"],
            "hash_mebibytes": run["hash_mebibytes"],
        },
        "game_count": run["game_count"],
        "position_count": run["position_count"],
        "transition_count": run["transition_count"],
        "games": [
            {
                key: summary[key]
                for key in summary.keys()
                if key not in {"run_id", "content_hash"}
            }
            for summary in summaries
        ],
        "critical_transitions": [dict(row) for row in critical],
        "scope_note": (
            "Post-game engine evidence only; these features are unavailable before "
            "the analysed moves occur and cannot enter a pre-match forecast."
        ),
    }
