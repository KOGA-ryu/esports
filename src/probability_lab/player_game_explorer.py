"""Read-only player-game explorer data over the authenticated target corpus.

The builder reuses the prepared move-time corpus, adds neutral game metadata
and pinned opening classifications, and can materialize a separate local
SQLite read model for ParlAWL.  Source databases are never opened for writing.
Outcomes and postgame ratings are retrospective display facts only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Iterable

from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    OPENING_CLASSIFIER_VERSION,
    OpeningBook,
    OpeningClassificationError,
    classify_opening_game,
    load_bundled_lichess_openings,
)
from probability_lab.player_move_time_statistics import (
    ELAPSED_STATUSES,
    PlayerMoveTimeStatisticsError,
    _PreparedPlayerMoveTimeCorpus,
    _prepare_player_move_time_corpus_from_file,
)


EXPLORER_SCHEMA_VERSION = "chess-player-game-explorer-sqlite-v1"
MAX_EXPLORER_DATABASE_BYTES = 512 * 1024 * 1024
_GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")
_UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


class PlayerGameExplorerError(DomainValidationError):
    """The player-game explorer corpus or local read model is inconsistent."""


def _plain_text(value: str, label: str, maximum: int = 1_024) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > maximum
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise PlayerGameExplorerError(f"{label} is invalid")
    return value


@dataclass(frozen=True, slots=True)
class PlayerGameExplorerGame:
    source_game_id: str
    canonical_game_url: str
    event_start_utc: datetime
    event_end_utc: datetime
    rated: bool
    rules: str
    time_class: str
    time_control: str
    white_player_id: str
    black_player_id: str
    white_rating_postgame_observed: int
    black_rating_postgame_observed: int
    result: str
    ply_count: int
    opening_status: str
    opening_eco: str | None
    opening_name: str | None
    opening_last_book_ply: int | None
    opening_classification_id: str

    def __post_init__(self) -> None:
        if type(self.source_game_id) is not str or _GAME_ID_RE.fullmatch(
            self.source_game_id
        ) is None:
            raise PlayerGameExplorerError("source game ID is invalid")
        for value, label in (
            (self.canonical_game_url, "canonical game URL"),
            (self.rules, "rules"),
            (self.time_class, "time class"),
            (self.time_control, "time control"),
            (self.white_player_id, "white player"),
            (self.black_player_id, "black player"),
            (self.opening_classification_id, "opening classification ID"),
        ):
            _plain_text(value, label)
        if (
            self.event_start_utc.tzinfo is None
            or self.event_end_utc.tzinfo is None
            or self.event_start_utc >= self.event_end_utc
            or type(self.rated) is not bool
            or self.white_player_id == self.black_player_id
            or type(self.white_rating_postgame_observed) is not int
            or type(self.black_rating_postgame_observed) is not int
            or not 100 <= self.white_rating_postgame_observed <= 5_000
            or not 100 <= self.black_rating_postgame_observed <= 5_000
            or self.result not in {"1-0", "0-1", "1/2-1/2"}
            or type(self.ply_count) is not int
            or not 2 <= self.ply_count <= 700
            or self.opening_status not in {"classified", "ambiguous", "unknown"}
        ):
            raise PlayerGameExplorerError("game facts are malformed")
        if self.opening_status == "classified":
            if (
                type(self.opening_eco) is not str
                or re.fullmatch(r"[A-E][0-9]{2}", self.opening_eco) is None
                or self.opening_name is None
                or type(self.opening_last_book_ply) is not int
                or not 0 <= self.opening_last_book_ply <= self.ply_count
            ):
                raise PlayerGameExplorerError("classified opening facts are malformed")
            _plain_text(self.opening_name, "opening name")
        elif self.opening_eco is not None or self.opening_name is not None:
            raise PlayerGameExplorerError("unlabelled opening cannot carry a label")
        elif self.opening_last_book_ply is not None and (
            type(self.opening_last_book_ply) is not int
            or not 0 <= self.opening_last_book_ply <= self.ply_count
        ):
            raise PlayerGameExplorerError("opening path depth is malformed")


@dataclass(frozen=True, slots=True)
class PlayerGameExplorerMove:
    source_game_id: str
    player_id: str
    opponent_id: str
    player_color: str
    ply: int
    move_number: int
    played_move_san: str
    played_move_uci: str
    position_phase: str
    forcedness_status: str
    legal_move_count: int
    decision_start_clock_ms: int | None
    clock_remaining_after_move_ms: int | None
    elapsed_move_ms: int | None
    elapsed_status: str

    def __post_init__(self) -> None:
        if type(self.source_game_id) is not str or _GAME_ID_RE.fullmatch(
            self.source_game_id
        ) is None:
            raise PlayerGameExplorerError("move source game ID is invalid")
        for value, label in (
            (self.player_id, "move player"),
            (self.opponent_id, "move opponent"),
            (self.played_move_san, "move SAN"),
        ):
            _plain_text(value, label)
        if (
            self.player_id == self.opponent_id
            or self.player_color not in {"white", "black"}
            or type(self.ply) is not int
            or self.ply < 1
            or self.move_number != (self.ply + 1) // 2
            or type(self.played_move_uci) is not str
            or _UCI_RE.fullmatch(self.played_move_uci) is None
            or self.position_phase not in {"opening", "middlegame", "endgame"}
            or self.forcedness_status
            not in {"forced-single-legal-move", "nonforced"}
            or type(self.legal_move_count) is not int
            or not 1 <= self.legal_move_count <= 218
            or self.forcedness_status
            != (
                "forced-single-legal-move"
                if self.legal_move_count == 1
                else "nonforced"
            )
            or self.elapsed_status not in ELAPSED_STATUSES
        ):
            raise PlayerGameExplorerError("move facts are malformed")
        for value in (
            self.decision_start_clock_ms,
            self.clock_remaining_after_move_ms,
            self.elapsed_move_ms,
        ):
            if value is not None and (type(value) is not int or value < 0):
                raise PlayerGameExplorerError("move clock value is malformed")
        observed = self.elapsed_move_ms is not None
        if observed != (
            self.elapsed_status
            in {
                "observed_emt",
                "derived_clock_difference",
                "derived_clock_difference_rounded_zero",
            }
        ):
            raise PlayerGameExplorerError("move elapsed status is inconsistent")


@dataclass(frozen=True, slots=True)
class PlayerGameExplorerDataset:
    source_plan_v2_id: str
    opening_corpus_id: str
    opening_classifier_version: str
    source_bundle_count: int
    target_lineage_occurrence_count: int
    parsed_target_lineage_occurrence_count: int
    games: tuple[PlayerGameExplorerGame, ...]
    moves: tuple[PlayerGameExplorerMove, ...]
    schema_version: str = EXPLORER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.source_plan_v2_id) is not str
            or not self.source_plan_v2_id.startswith(
                "chess-cohort-source-chunk-plan-v2:"
            )
            or self.opening_corpus_id != BUNDLED_LICHESS_OPENING_CORPUS_ID
            or self.opening_classifier_version != OPENING_CLASSIFIER_VERSION
            or self.schema_version != EXPLORER_SCHEMA_VERSION
            or type(self.source_bundle_count) is not int
            or not 1 <= self.source_bundle_count <= 384
            or type(self.target_lineage_occurrence_count) is not int
            or self.target_lineage_occurrence_count < len(self.games)
            or self.parsed_target_lineage_occurrence_count
            != self.target_lineage_occurrence_count
            or not self.games
            or not self.moves
            or len(self.games) > 5_000
            or len(self.moves) > 1_000_000
        ):
            raise PlayerGameExplorerError("explorer dataset authority is malformed")
        if any(type(item) is not PlayerGameExplorerGame for item in self.games) or any(
            type(item) is not PlayerGameExplorerMove for item in self.moves
        ):
            raise PlayerGameExplorerError("explorer dataset row type is invalid")
        ordered_games = tuple(
            sorted(self.games, key=lambda item: (item.event_start_utc, item.source_game_id))
        )
        if ordered_games != self.games or len(
            {item.source_game_id for item in self.games}
        ) != len(self.games):
            raise PlayerGameExplorerError("explorer games are unordered or duplicated")
        game_map = {item.source_game_id: item for item in self.games}
        ordered_moves = tuple(
            sorted(
                self.moves,
                key=lambda item: (
                    game_map[item.source_game_id].event_start_utc
                    if item.source_game_id in game_map
                    else datetime.max.replace(tzinfo=self.games[0].event_start_utc.tzinfo),
                    item.source_game_id,
                    item.ply,
                ),
            )
        )
        if ordered_moves != self.moves or len(
            {(item.source_game_id, item.ply) for item in self.moves}
        ) != len(self.moves):
            raise PlayerGameExplorerError("explorer moves are unordered or duplicated")
        moves_by_game: dict[str, list[PlayerGameExplorerMove]] = {}
        for move in self.moves:
            game = game_map.get(move.source_game_id)
            if game is None:
                raise PlayerGameExplorerError("explorer move references a foreign game")
            expected_color = "white" if move.ply % 2 else "black"
            expected_player = (
                game.white_player_id if expected_color == "white" else game.black_player_id
            )
            expected_opponent = (
                game.black_player_id if expected_color == "white" else game.white_player_id
            )
            if (
                move.player_color != expected_color
                or move.player_id != expected_player
                or move.opponent_id != expected_opponent
            ):
                raise PlayerGameExplorerError("explorer move perspective is inconsistent")
            moves_by_game.setdefault(move.source_game_id, []).append(move)
        if set(moves_by_game) != set(game_map):
            raise PlayerGameExplorerError("explorer game/move coverage differs")
        for source_game_id, rows in moves_by_game.items():
            game = game_map[source_game_id]
            if len(rows) != game.ply_count or tuple(item.ply for item in rows) != tuple(
                range(1, game.ply_count + 1)
            ):
                raise PlayerGameExplorerError("explorer game plies do not conserve")


@dataclass(frozen=True, slots=True)
class PlayerGameExplorerWriteResult:
    output_path: Path
    byte_count: int
    sha256: str


def _dataset_from_prepared(
    prepared: _PreparedPlayerMoveTimeCorpus,
    *,
    opening_book: OpeningBook,
) -> PlayerGameExplorerDataset:
    if type(prepared) is not _PreparedPlayerMoveTimeCorpus:
        raise PlayerGameExplorerError("prepared timing corpus has invalid type")
    if type(opening_book) is not OpeningBook:
        raise PlayerGameExplorerError("opening book has invalid type")
    games: list[PlayerGameExplorerGame] = []
    for source_game in prepared.source_games:
        opening = classify_opening_game(source_game.uci_game, book=opening_book)
        games.append(
            PlayerGameExplorerGame(
                source_game_id=source_game.source_game_id,
                canonical_game_url=source_game.canonical_game_url,
                event_start_utc=source_game.start_time_utc,
                event_end_utc=source_game.end_time_utc,
                rated=source_game.rated,
                rules=source_game.rules,
                time_class=source_game.time_class,
                time_control=source_game.time_control,
                white_player_id=source_game.white_username.casefold(),
                black_player_id=source_game.black_username.casefold(),
                white_rating_postgame_observed=(
                    source_game.white_rating_postgame_observed
                ),
                black_rating_postgame_observed=(
                    source_game.black_rating_postgame_observed
                ),
                result=source_game.result,
                ply_count=len(source_game.uci_game.moves),
                opening_status=opening.status,
                opening_eco=opening.eco,
                opening_name=opening.name,
                opening_last_book_ply=opening.selected_game_position_index,
                opening_classification_id=opening.classification_id,
            )
        )
    moves = tuple(
        PlayerGameExplorerMove(
            source_game_id=item.source_game_id,
            player_id=item.player_id,
            opponent_id=item.opponent_id,
            player_color=item.player_color,
            ply=item.ply,
            move_number=item.move_number,
            played_move_san=item.played_move_san,
            played_move_uci=item.played_move_uci,
            position_phase=item.position_phase,
            forcedness_status=item.forcedness_status,
            legal_move_count=item.legal_move_count,
            decision_start_clock_ms=item.decision_start_clock_ms,
            clock_remaining_after_move_ms=item.clock_remaining_after_move_ms,
            elapsed_move_ms=item.elapsed_move_ms,
            elapsed_status=item.elapsed_status,
        )
        for item in prepared.decisions
    )
    return PlayerGameExplorerDataset(
        source_plan_v2_id=prepared.source_plan_v2_id,
        opening_corpus_id=opening_book.corpus_id,
        opening_classifier_version=OPENING_CLASSIFIER_VERSION,
        source_bundle_count=prepared.source_bundle_count,
        target_lineage_occurrence_count=prepared.target_lineage_occurrence_count,
        parsed_target_lineage_occurrence_count=(
            prepared.parsed_target_lineage_occurrence_count
        ),
        games=tuple(games),
        moves=moves,
    )


def build_player_game_explorer_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
) -> PlayerGameExplorerDataset:
    """Build the complete player-game explorer dataset with no engine or writes."""

    try:
        prepared = _prepare_player_move_time_corpus_from_file(
            manifest_path,
            source_plan=source_plan,
        )
        return _dataset_from_prepared(
            prepared,
            opening_book=load_bundled_lichess_openings(),
        )
    except PlayerGameExplorerError:
        raise
    except (
        OSError,
        OpeningClassificationError,
        PlayerMoveTimeStatisticsError,
        TypeError,
        ValueError,
    ) as exc:
        raise PlayerGameExplorerError("player-game explorer build failed") from exc


def _outcome(result: str, color: str) -> str:
    if result == "1/2-1/2":
        return "draw"
    return "win" if (result == "1-0") == (color == "white") else "loss"


def _metadata_rows(value: PlayerGameExplorerDataset) -> tuple[tuple[str, str], ...]:
    players = {
        player
        for game in value.games
        for player in (game.white_player_id, game.black_player_id)
    }
    pairs = {
        tuple(sorted((game.white_player_id, game.black_player_id)))
        for game in value.games
    }
    return tuple(sorted({
        "clock_semantics": "server-accounted-not-cognitive-time",
        "decision_count": str(len(value.moves)),
        "distinct_player_count": str(len(players)),
        "engine_evidence_present": "false",
        "game_count": str(len(value.games)),
        "game_outcomes_are_retrospective": "true",
        "mapping_authenticates_source_replay": "false",
        "opening_classifier_version": value.opening_classifier_version,
        "opening_corpus_id": value.opening_corpus_id,
        "parsed_target_lineage_occurrence_count": str(
            value.parsed_target_lineage_occurrence_count
        ),
        "player_game_count": str(2 * len(value.games)),
        "schema_version": value.schema_version,
        "source_bundle_count": str(value.source_bundle_count),
        "source_plan_v2_id": value.source_plan_v2_id,
        "target_lineage_occurrence_count": str(
            value.target_lineage_occurrence_count
        ),
        "unordered_pair_count": str(len(pairs)),
    }.items()))


_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE games (
    source_game_id TEXT PRIMARY KEY,
    canonical_game_url TEXT NOT NULL UNIQUE,
    event_start_utc TEXT NOT NULL,
    event_end_utc TEXT NOT NULL,
    utc_day TEXT NOT NULL,
    duration_ms INTEGER NOT NULL CHECK (duration_ms > 0),
    rated INTEGER NOT NULL CHECK (rated IN (0, 1)),
    rules TEXT NOT NULL,
    time_class TEXT NOT NULL,
    time_control TEXT NOT NULL,
    white_player_id TEXT NOT NULL,
    black_player_id TEXT NOT NULL,
    white_rating_postgame_observed INTEGER NOT NULL,
    black_rating_postgame_observed INTEGER NOT NULL,
    result TEXT NOT NULL CHECK (result IN ('1-0', '0-1', '1/2-1/2')),
    ply_count INTEGER NOT NULL CHECK (ply_count BETWEEN 2 AND 700),
    opening_status TEXT NOT NULL CHECK (opening_status IN ('classified', 'ambiguous', 'unknown')),
    opening_eco TEXT,
    opening_name TEXT,
    opening_last_book_ply INTEGER,
    opening_classification_id TEXT NOT NULL,
    CHECK (white_player_id <> black_player_id)
) WITHOUT ROWID;
CREATE TABLE player_games (
    source_game_id TEXT NOT NULL REFERENCES games(source_game_id),
    player_id TEXT NOT NULL,
    opponent_id TEXT NOT NULL,
    player_color TEXT NOT NULL CHECK (player_color IN ('white', 'black')),
    outcome TEXT NOT NULL CHECK (outcome IN ('win', 'draw', 'loss')),
    player_rating_postgame_observed INTEGER NOT NULL,
    opponent_rating_postgame_observed INTEGER NOT NULL,
    PRIMARY KEY (source_game_id, player_id),
    CHECK (player_id <> opponent_id)
) WITHOUT ROWID;
CREATE TABLE moves (
    source_game_id TEXT NOT NULL REFERENCES games(source_game_id),
    ply INTEGER NOT NULL,
    player_id TEXT NOT NULL,
    opponent_id TEXT NOT NULL,
    player_color TEXT NOT NULL CHECK (player_color IN ('white', 'black')),
    move_number INTEGER NOT NULL,
    played_move_san TEXT NOT NULL,
    played_move_uci TEXT NOT NULL,
    position_phase TEXT NOT NULL CHECK (position_phase IN ('opening', 'middlegame', 'endgame')),
    forcedness_status TEXT NOT NULL CHECK (forcedness_status IN ('forced-single-legal-move', 'nonforced')),
    legal_move_count INTEGER NOT NULL CHECK (legal_move_count BETWEEN 1 AND 218),
    decision_start_clock_ms INTEGER,
    clock_remaining_after_move_ms INTEGER,
    elapsed_move_ms INTEGER,
    elapsed_status TEXT NOT NULL,
    PRIMARY KEY (source_game_id, ply),
    CHECK (player_id <> opponent_id)
) WITHOUT ROWID;
CREATE INDEX player_games_player_time ON player_games(player_id, source_game_id);
CREATE INDEX player_games_opponent ON player_games(player_id, opponent_id);
CREATE INDEX player_games_outcome ON player_games(player_id, outcome);
CREATE INDEX games_start ON games(event_start_utc, source_game_id);
CREATE INDEX games_opening ON games(opening_eco, opening_name, source_game_id);
CREATE INDEX moves_player_game ON moves(player_id, source_game_id, ply);
CREATE INDEX moves_player_phase ON moves(player_id, position_phase);
"""


def _insert_rows(connection: sqlite3.Connection, value: PlayerGameExplorerDataset) -> None:
    connection.executemany(
        "INSERT INTO metadata(key, value) VALUES (?, ?)",
        _metadata_rows(value),
    )
    connection.executemany(
        """INSERT INTO games VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )""",
        (
            (
                game.source_game_id,
                game.canonical_game_url,
                utc_text(game.event_start_utc),
                utc_text(game.event_end_utc),
                game.event_start_utc.date().isoformat(),
                int((game.event_end_utc - game.event_start_utc).total_seconds() * 1_000),
                int(game.rated),
                game.rules,
                game.time_class,
                game.time_control,
                game.white_player_id,
                game.black_player_id,
                game.white_rating_postgame_observed,
                game.black_rating_postgame_observed,
                game.result,
                game.ply_count,
                game.opening_status,
                game.opening_eco,
                game.opening_name,
                game.opening_last_book_ply,
                game.opening_classification_id,
            )
            for game in value.games
        ),
    )
    player_games: list[tuple[object, ...]] = []
    for game in value.games:
        player_games.extend((
            (
                game.source_game_id,
                game.white_player_id,
                game.black_player_id,
                "white",
                _outcome(game.result, "white"),
                game.white_rating_postgame_observed,
                game.black_rating_postgame_observed,
            ),
            (
                game.source_game_id,
                game.black_player_id,
                game.white_player_id,
                "black",
                _outcome(game.result, "black"),
                game.black_rating_postgame_observed,
                game.white_rating_postgame_observed,
            ),
        ))
    connection.executemany(
        "INSERT INTO player_games VALUES (?, ?, ?, ?, ?, ?, ?)",
        player_games,
    )
    connection.executemany(
        "INSERT INTO moves VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            (
                move.source_game_id,
                move.ply,
                move.player_id,
                move.opponent_id,
                move.player_color,
                move.move_number,
                move.played_move_san,
                move.played_move_uci,
                move.position_phase,
                move.forcedness_status,
                move.legal_move_count,
                move.decision_start_clock_ms,
                move.clock_remaining_after_move_ms,
                move.elapsed_move_ms,
                move.elapsed_status,
            )
            for move in value.moves
        ),
    )


def _database_scalar(connection: sqlite3.Connection, sql: str) -> object:
    row = connection.execute(sql).fetchone()
    if row is None or len(row) != 1:
        raise PlayerGameExplorerError("explorer database check returned no scalar")
    return row[0]


def write_player_game_explorer_database(
    value: PlayerGameExplorerDataset,
    output_path: Path,
) -> PlayerGameExplorerWriteResult:
    """Create one mode-0600 SQLite read model without overwriting a path."""

    if type(value) is not PlayerGameExplorerDataset:
        raise PlayerGameExplorerError("explorer dataset has invalid type")
    value.__post_init__()
    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise PlayerGameExplorerError("explorer output path must be absolute")
    parent = output_path.parent.resolve(strict=True)
    if parent != output_path.parent or output_path.exists() or output_path.is_symlink():
        raise PlayerGameExplorerError("explorer output path is not a new direct path")

    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".staging",
        dir=parent,
    )
    temporary_path = Path(temporary_text)
    os.close(descriptor)
    connection: sqlite3.Connection | None = None
    try:
        os.chmod(temporary_path, 0o600)
        connection = sqlite3.connect(
            f"file:{temporary_path}?mode=rw",
            uri=True,
            isolation_level=None,
        )
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(_SCHEMA)
        connection.execute("BEGIN IMMEDIATE")
        _insert_rows(connection, value)
        connection.execute("COMMIT")
        if list(connection.execute("PRAGMA foreign_key_check")):
            raise PlayerGameExplorerError("explorer database foreign keys differ")
        if _database_scalar(connection, "PRAGMA integrity_check(1)") != "ok":
            raise PlayerGameExplorerError("explorer database integrity check failed")
    except Exception:
        if connection is not None:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise
    finally:
        if connection is not None:
            connection.close()

    try:
        size = temporary_path.stat().st_size
        if not 1 <= size <= MAX_EXPLORER_DATABASE_BYTES:
            raise PlayerGameExplorerError("explorer database exceeds its size bound")
        digest = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        os.link(temporary_path, output_path)
        os.chmod(output_path, 0o600)
        return PlayerGameExplorerWriteResult(
            output_path=output_path,
            byte_count=size,
            sha256=digest,
        )
    except FileExistsError as exc:
        raise PlayerGameExplorerError("explorer output path already exists") from exc
    finally:
        temporary_path.unlink(missing_ok=True)


__all__ = [
    "EXPLORER_SCHEMA_VERSION",
    "PlayerGameExplorerDataset",
    "PlayerGameExplorerError",
    "PlayerGameExplorerGame",
    "PlayerGameExplorerMove",
    "PlayerGameExplorerWriteResult",
    "build_player_game_explorer_from_file",
    "write_player_game_explorer_database",
]
