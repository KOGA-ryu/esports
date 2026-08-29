from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .models import GameAnalysis


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS game_analyses (
    game_id TEXT PRIMARY KEY,
    payload_sha256 TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    inserted_at_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS game_sources (
    game_id TEXT NOT NULL REFERENCES game_analyses(game_id) ON DELETE CASCADE,
    source_file_sha256 TEXT NOT NULL,
    source_file_byte_count INTEGER NOT NULL,
    source_game_ordinal INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    first_seen_at_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (game_id, source_file_sha256, source_game_ordinal, source_path)
);
CREATE TABLE IF NOT EXISTS intake_files (
    source_path TEXT PRIMARY KEY,
    source_file_sha256 TEXT,
    source_file_byte_count INTEGER,
    status TEXT NOT NULL,
    game_count INTEGER NOT NULL,
    conflict_count INTEGER NOT NULL,
    failed_count INTEGER NOT NULL,
    engine_requested INTEGER NOT NULL,
    errors_json TEXT NOT NULL,
    last_seen_at_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS intake_attempts (
    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    source_file_sha256 TEXT,
    source_file_byte_count INTEGER,
    status TEXT NOT NULL,
    game_count INTEGER NOT NULL,
    conflict_count INTEGER NOT NULL,
    failed_count INTEGER NOT NULL,
    engine_requested INTEGER NOT NULL,
    errors_json TEXT NOT NULL,
    observed_at_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True, slots=True)
class SourceRecord:
    source_file_sha256: str
    source_file_byte_count: int
    source_game_ordinal: int
    source_path: Path

    def __post_init__(self) -> None:
        if (
            len(self.source_file_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.source_file_sha256
            )
        ):
            raise ValueError("source file SHA-256 is invalid")
        if self.source_file_byte_count <= 0:
            raise ValueError("source file byte count must be positive")
        if self.source_game_ordinal <= 0:
            raise ValueError("source game ordinal must be positive")
        if not isinstance(self.source_path, Path) or not self.source_path.is_absolute():
            raise ValueError("source path must be explicit and absolute")


@dataclass(frozen=True, slots=True)
class IntakeFileRecord:
    source_path: Path
    source_file_sha256: str | None
    source_file_byte_count: int | None
    status: str
    game_count: int
    conflict_count: int
    failed_count: int
    engine_requested: bool
    errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.source_path, Path) or not self.source_path.is_absolute():
            raise ValueError("intake source path must be explicit and absolute")
        if (self.source_file_sha256 is None) != (self.source_file_byte_count is None):
            raise ValueError("intake file hash and byte count must appear together")
        if self.source_file_sha256 is not None and (
            len(self.source_file_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.source_file_sha256
            )
        ):
            raise ValueError("intake file SHA-256 is invalid")
        if self.source_file_byte_count is not None and self.source_file_byte_count < 0:
            raise ValueError("intake file byte count cannot be negative")
        if self.status not in {"accepted", "partial", "invalid", "unavailable"}:
            raise ValueError("intake file status is unsupported")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (self.game_count, self.conflict_count, self.failed_count)
        ):
            raise ValueError("intake file counts must be nonnegative integers")
        if not isinstance(self.engine_requested, bool):
            raise ValueError("intake engine flag must be boolean")
        if any(not isinstance(error, str) or not error for error in self.errors):
            raise ValueError("intake errors must be nonempty strings")


def _intake_record_from_row(row: tuple[object, ...]) -> IntakeFileRecord:
    errors = json.loads(str(row[8]))
    if not isinstance(errors, list):
        raise ValueError("stored intake errors are not a JSON list")
    return IntakeFileRecord(
        source_path=Path(str(row[0])),
        source_file_sha256=None if row[1] is None else str(row[1]),
        source_file_byte_count=None if row[2] is None else int(str(row[2])),
        status=str(row[3]),
        game_count=int(str(row[4])),
        conflict_count=int(str(row[5])),
        failed_count=int(str(row[6])),
        engine_requested=bool(row[7]),
        errors=tuple(str(error) for error in errors),
    )


class AnalysisStore:
    def __init__(self, path: Path) -> None:
        if not isinstance(path, Path):
            raise TypeError("database path must be a Path")
        self.path = path.expanduser().absolute()

    @contextmanager
    def _connect(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path)
        else:
            if not self.path.is_file():
                raise ValueError("analysis database does not exist")
            connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 5000")
            if write:
                connection.executescript(SCHEMA_SQL)
                connection.execute(
                    "INSERT INTO intake_attempts "
                    "(source_path, source_file_sha256, source_file_byte_count, status, "
                    "game_count, conflict_count, failed_count, engine_requested, "
                    "errors_json, observed_at_utc) "
                    "SELECT source_path, source_file_sha256, source_file_byte_count, "
                    "status, game_count, conflict_count, failed_count, engine_requested, "
                    "errors_json, last_seen_at_utc FROM intake_files "
                    "WHERE NOT EXISTS (SELECT 1 FROM intake_attempts)"
                )
            yield connection
            if write:
                connection.commit()
        except BaseException:
            if write:
                connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _insert_source(
        connection: sqlite3.Connection,
        game_id: str,
        source: SourceRecord,
    ) -> None:
        source.__post_init__()
        connection.execute(
            "INSERT OR IGNORE INTO game_sources "
            "(game_id, source_file_sha256, source_file_byte_count, "
            "source_game_ordinal, source_path) VALUES (?, ?, ?, ?, ?)",
            (
                game_id,
                source.source_file_sha256,
                source.source_file_byte_count,
                source.source_game_ordinal,
                str(source.source_path),
            ),
        )

    def save(
        self,
        analysis: GameAnalysis,
        *,
        replace: bool = False,
        source: SourceRecord | None = None,
    ) -> str:
        payload = canonical_json(analysis.to_mapping())
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self._connect(write=True) as connection:
            existing = connection.execute(
                "SELECT payload_sha256, payload_json FROM game_analyses WHERE game_id = ?",
                (analysis.game_id,),
            ).fetchone()
            status: str
            if existing is not None:
                if existing == (digest, payload):
                    status = "reused"
                elif not replace:
                    raise ValueError(
                        "game already has a different analysis; pass replace=True deliberately"
                    )
                else:
                    connection.execute(
                        "UPDATE game_analyses SET payload_sha256 = ?, payload_json = ?, "
                        "inserted_at_utc = CURRENT_TIMESTAMP WHERE game_id = ?",
                        (digest, payload, analysis.game_id),
                    )
                    status = "replaced"
            else:
                connection.execute(
                    "INSERT INTO game_analyses (game_id, payload_sha256, payload_json) "
                    "VALUES (?, ?, ?)",
                    (analysis.game_id, digest, payload),
                )
                status = "created"
            if source is not None:
                self._insert_source(connection, analysis.game_id, source)
            return status

    def record_source(self, game_id: str, source: SourceRecord) -> str:
        with self._connect(write=True) as connection:
            exists = connection.execute(
                "SELECT 1 FROM game_analyses WHERE game_id = ?", (game_id,)
            ).fetchone()
            if exists is None:
                raise ValueError("cannot bind a source to an unknown game")
            before = connection.total_changes
            self._insert_source(connection, game_id, source)
            return "created" if connection.total_changes > before else "reused"

    def record_intake_file(self, record: IntakeFileRecord) -> None:
        record.__post_init__()
        with self._connect(write=True) as connection:
            values = (
                str(record.source_path),
                record.source_file_sha256,
                record.source_file_byte_count,
                record.status,
                record.game_count,
                record.conflict_count,
                record.failed_count,
                int(record.engine_requested),
                canonical_json(list(record.errors)),
            )
            connection.execute(
                "INSERT INTO intake_attempts "
                "(source_path, source_file_sha256, source_file_byte_count, status, "
                "game_count, conflict_count, failed_count, engine_requested, errors_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                values,
            )
            connection.execute(
                "INSERT INTO intake_files "
                "(source_path, source_file_sha256, source_file_byte_count, status, "
                "game_count, conflict_count, failed_count, engine_requested, errors_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(source_path) DO UPDATE SET "
                "source_file_sha256 = excluded.source_file_sha256, "
                "source_file_byte_count = excluded.source_file_byte_count, "
                "status = excluded.status, game_count = excluded.game_count, "
                "conflict_count = excluded.conflict_count, "
                "failed_count = excluded.failed_count, "
                "engine_requested = excluded.engine_requested, "
                "errors_json = excluded.errors_json, "
                "last_seen_at_utc = CURRENT_TIMESTAMP",
                values,
            )

    def load(self, game_id: str) -> GameAnalysis | None:
        with self._connect(write=False) as connection:
            row = connection.execute(
                "SELECT payload_json FROM game_analyses WHERE game_id = ?",
                (game_id,),
            ).fetchone()
        if row is None:
            return None
        value = json.loads(row[0])
        if not isinstance(value, dict):
            raise ValueError("stored analysis is not a JSON object")
        return GameAnalysis.from_mapping(value)

    def contains(self, game_id: str) -> bool:
        if not self.path.is_file():
            return False
        with self._connect(write=False) as connection:
            row = connection.execute(
                "SELECT 1 FROM game_analyses WHERE game_id = ?", (game_id,)
            ).fetchone()
        return row is not None

    def analyses(self) -> Iterator[GameAnalysis]:
        with self._connect(write=False) as connection:
            rows = connection.execute(
                "SELECT payload_sha256, payload_json FROM game_analyses ORDER BY game_id"
            ).fetchall()
        for expected_digest, payload in rows:
            actual_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if actual_digest != expected_digest:
                raise ValueError("stored analysis payload hash does not match")
            value = json.loads(payload)
            if not isinstance(value, dict):
                raise ValueError("stored analysis is not a JSON object")
            yield GameAnalysis.from_mapping(value)

    def count(self) -> int:
        with self._connect(write=False) as connection:
            row = connection.execute("SELECT COUNT(*) FROM game_analyses").fetchone()
        return int(row[0])

    def source_count(self) -> int:
        if not self.path.is_file():
            return 0
        with self._connect(write=False) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'game_sources'"
            ).fetchone()
            if exists is None:
                return 0
            row = connection.execute("SELECT COUNT(*) FROM game_sources").fetchone()
        return int(row[0])

    def source_counts_by_game(self) -> dict[str, int]:
        with self._connect(write=False) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'game_sources'"
            ).fetchone()
            if exists is None:
                return {}
            rows = connection.execute(
                "SELECT game_id, COUNT(*) FROM game_sources GROUP BY game_id"
            ).fetchall()
        return {str(game_id): int(count) for game_id, count in rows}

    def source_paths_by_game(self) -> dict[str, tuple[Path, ...]]:
        with self._connect(write=False) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'game_sources'"
            ).fetchone()
            if exists is None:
                return {}
            rows = connection.execute(
                "SELECT game_id, source_path FROM game_sources "
                "ORDER BY game_id, source_path"
            ).fetchall()
        grouped: dict[str, list[Path]] = {}
        for game_id, source_path in rows:
            grouped.setdefault(str(game_id), []).append(Path(str(source_path)))
        return {
            game_id: tuple(dict.fromkeys(paths))
            for game_id, paths in grouped.items()
        }

    def intake_files(self) -> tuple[IntakeFileRecord, ...]:
        with self._connect(write=False) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'intake_files'"
            ).fetchone()
            if exists is None:
                return ()
            rows = connection.execute(
                "SELECT source_path, source_file_sha256, source_file_byte_count, "
                "status, game_count, conflict_count, failed_count, engine_requested, "
                "errors_json FROM intake_files ORDER BY source_path"
            ).fetchall()
        return tuple(_intake_record_from_row(row) for row in rows)

    def intake_attempt_count(self) -> int:
        with self._connect(write=False) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'intake_attempts'"
            ).fetchone()
            if exists is None:
                return 0
            row = connection.execute("SELECT COUNT(*) FROM intake_attempts").fetchone()
        return int(row[0])

    def intake_history(self) -> tuple[IntakeFileRecord, ...]:
        with self._connect(write=False) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'intake_attempts'"
            ).fetchone()
            if exists is None:
                return ()
            rows = connection.execute(
                "SELECT source_path, source_file_sha256, source_file_byte_count, "
                "status, game_count, conflict_count, failed_count, engine_requested, "
                "errors_json FROM intake_attempts ORDER BY attempt_id"
            ).fetchall()
        return tuple(_intake_record_from_row(row) for row in rows)
