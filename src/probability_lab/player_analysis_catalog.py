"""Derived read-only SQLite catalog for ParlAWL chess exploration.

The catalog combines the existing player-game explorer rows with exact
BoardStructure descriptive player-game measurements.  It is a local query
index, not a source receipt, publication artifact, pregame feature set, or
model input.  One move-time preparation retains the already-fresh
BoardStructure replay carrier, so construction performs no duplicate complete
source replay.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile

from probability_lab import board_structure_player_statistics as statistics
from probability_lab import player_game_explorer as explorer
from probability_lab import player_move_time_statistics as move_time
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
)
from probability_lab.canonical import semantic_id
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.opening_classification import load_bundled_lichess_openings


PLAYER_ANALYSIS_CATALOG_SCHEMA_VERSION = "chess-player-analysis-catalog-sqlite-v1"
MAX_PLAYER_ANALYSIS_CATALOG_BYTES = 1024 * 1024 * 1024


class PlayerAnalysisCatalogError(DomainValidationError):
    """The derived analysis catalog is inconsistent or unsafe to create."""


@dataclass(frozen=True, slots=True)
class PlayerAnalysisCatalogDataset:
    explorer_dataset: explorer.PlayerGameExplorerDataset
    board_structure_summary: statistics.BoardStructurePlayerStatisticsSummary
    board_structure_vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]
    schema_version: str = PLAYER_ANALYSIS_CATALOG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.explorer_dataset) is not explorer.PlayerGameExplorerDataset
            or type(self.board_structure_summary)
            is not statistics.BoardStructurePlayerStatisticsSummary
            or type(self.board_structure_vectors) is not tuple
            or self.schema_version != PLAYER_ANALYSIS_CATALOG_SCHEMA_VERSION
        ):
            raise PlayerAnalysisCatalogError("catalog dataset types are invalid")
        self.explorer_dataset.__post_init__()
        if any(
            type(item) is not BoardStructureDescriptivePlayerGameVectorV1
            for item in self.board_structure_vectors
        ):
            raise PlayerAnalysisCatalogError("catalog BoardStructure row type is invalid")
        source_plan_id = self.explorer_dataset.source_plan_v2_id
        if self.board_structure_summary.source_plan_v2_id != source_plan_id:
            raise PlayerAnalysisCatalogError("catalog source-plan identities differ")

        game_map = {
            item.source_game_id: item for item in self.explorer_dataset.games
        }
        vector_keys: set[tuple[str, str]] = set()
        for vector in self.board_structure_vectors:
            game = game_map.get(vector.source_game_id)
            key = (vector.source_game_id, vector.player_id)
            expected_color = (
                "white" if game is not None and vector.player_id == game.white_player_id
                else "black"
            )
            expected_opponent = (
                game.black_player_id
                if game is not None and expected_color == "white"
                else game.white_player_id if game is not None else ""
            )
            if (
                game is None
                or key in vector_keys
                or vector.player_color != expected_color
                or vector.opponent_id != expected_opponent
                or vector.event_start_utc != game.event_start_utc
            ):
                raise PlayerAnalysisCatalogError(
                    "catalog BoardStructure rows differ from explorer games"
                )
            vector_keys.add(key)
        expected_keys = {
            (game.source_game_id, player_id)
            for game in self.explorer_dataset.games
            for player_id in (game.white_player_id, game.black_player_id)
        }
        if vector_keys != expected_keys:
            raise PlayerAnalysisCatalogError(
                "catalog lacks exact reciprocal BoardStructure rows"
            )

        outcomes = tuple(
            statistics._GameOutcome(
                source_game_id=game.source_game_id,
                event_start_utc=game.event_start_utc,
                utc_day=game.event_start_utc.date().isoformat(),
                white_player_id=game.white_player_id,
                black_player_id=game.black_player_id,
                unordered_pair_id=semantic_id(
                    "chess-unordered-player-pair-v1",
                    {"players": sorted((game.white_player_id, game.black_player_id))},
                ),
                result=game.result,
            )
            for game in self.explorer_dataset.games
        )
        rebuilt = statistics._summarize_player_statistics(
            outcomes,
            self.board_structure_vectors,
            source_plan_v2_id=source_plan_id,
        )
        if rebuilt.to_mapping() != self.board_structure_summary.to_mapping():
            raise PlayerAnalysisCatalogError(
                "catalog summary differs from its exact row-level measurements"
            )


@dataclass(frozen=True, slots=True)
class PlayerAnalysisCatalogWriteResult:
    output_path: Path
    byte_count: int
    sha256: str


def build_player_analysis_catalog_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
) -> PlayerAnalysisCatalogDataset:
    """Build the complete derived catalog dataset through one source replay."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise PlayerAnalysisCatalogError("source_plan must be exact V2 plan")
    try:
        prepared = move_time._prepare_player_move_time_corpus_from_file(
            manifest_path,
            source_plan=source_plan,
        )
        explorer_dataset = explorer._dataset_from_prepared(
            prepared,
            opening_book=load_bundled_lichess_openings(),
        )
        summary, vectors = (
            statistics._build_board_structure_player_statistics_from_prepared(
                prepared.board_replay
            )
        )
        return PlayerAnalysisCatalogDataset(
            explorer_dataset=explorer_dataset,
            board_structure_summary=summary,
            board_structure_vectors=vectors,
        )
    except PlayerAnalysisCatalogError:
        raise
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise PlayerAnalysisCatalogError("player analysis catalog build failed") from exc


_CATALOG_SCHEMA = """
CREATE TABLE board_structure_metric_definitions (
    metric_code TEXT PRIMARY KEY,
    ordinal INTEGER NOT NULL UNIQUE CHECK (ordinal BETWEEN 0 AND 38),
    definition_id TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    phase TEXT NOT NULL,
    value_semantics TEXT NOT NULL,
    opportunity_unit TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE board_structure_player_games (
    structural_player_game_id TEXT PRIMARY KEY,
    vector_id TEXT NOT NULL UNIQUE,
    source_game_id TEXT NOT NULL,
    player_id TEXT NOT NULL,
    opponent_id TEXT NOT NULL,
    player_color TEXT NOT NULL CHECK (player_color IN ('white', 'black')),
    player_manifest_tracked INTEGER NOT NULL CHECK (player_manifest_tracked IN (0, 1)),
    opponent_manifest_tracked INTEGER NOT NULL CHECK (opponent_manifest_tracked IN (0, 1)),
    unordered_pair_id TEXT NOT NULL,
    utc_day TEXT NOT NULL,
    normalized_control_id TEXT NOT NULL,
    event_start_utc TEXT NOT NULL,
    retrospective_available_after_utc TEXT NOT NULL,
    source_available_at_utc TEXT NOT NULL,
    history_eligibility_status TEXT NOT NULL,
    history_eligibility_reason_code TEXT NOT NULL,
    metric_registry_id TEXT NOT NULL,
    UNIQUE (source_game_id, player_id),
    FOREIGN KEY (source_game_id, player_id)
        REFERENCES player_games(source_game_id, player_id)
) WITHOUT ROWID;
CREATE TABLE board_structure_measurements (
    structural_player_game_id TEXT NOT NULL
        REFERENCES board_structure_player_games(structural_player_game_id),
    metric_code TEXT NOT NULL
        REFERENCES board_structure_metric_definitions(metric_code),
    measurement_id TEXT NOT NULL,
    definition_id TEXT NOT NULL,
    upstream_receipt_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('observed', 'not_applicable')),
    reason_code TEXT,
    numerator INTEGER,
    denominator INTEGER NOT NULL CHECK (denominator >= 0),
    value_ppm INTEGER,
    PRIMARY KEY (structural_player_game_id, metric_code),
    CHECK (
        (status = 'observed' AND reason_code IS NULL AND numerator IS NOT NULL
            AND denominator > 0 AND value_ppm IS NOT NULL)
        OR
        (status = 'not_applicable' AND reason_code IS NOT NULL
            AND numerator IS NULL AND denominator = 0 AND value_ppm IS NULL)
    )
) WITHOUT ROWID;
CREATE INDEX board_structure_player_time
    ON board_structure_player_games(player_id, event_start_utc, source_game_id);
CREATE INDEX board_structure_opponent
    ON board_structure_player_games(player_id, opponent_id, source_game_id);
CREATE INDEX board_structure_measurement_lookup
    ON board_structure_measurements(metric_code, structural_player_game_id);
"""


def _catalog_metadata_rows(
    value: PlayerAnalysisCatalogDataset,
) -> tuple[tuple[str, str], ...]:
    game_count = len(value.explorer_dataset.games)
    player_game_count = len(value.board_structure_vectors)
    return tuple(sorted({
        "board_structure_game_count": str(game_count),
        "board_structure_measurement_count": str(39 * player_game_count),
        "board_structure_player_game_count": str(player_game_count),
        "board_structure_postgame_descriptive_only": "true",
        "catalog_authenticates_source_replay": "false",
        "catalog_schema_version": value.schema_version,
        "descriptive_metric_registry_id": (
            value.board_structure_summary.descriptive_metric_registry_id
        ),
        "same_game_vectors_are_pregame_features": "false",
    }.items()))


def _insert_catalog_rows(
    connection: sqlite3.Connection,
    value: PlayerAnalysisCatalogDataset,
) -> None:
    connection.executemany(
        "INSERT INTO metadata(key, value) VALUES (?, ?)",
        _catalog_metadata_rows(value),
    )
    definitions = DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
    connection.executemany(
        "INSERT INTO board_structure_metric_definitions VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            (
                definition.metric_code,
                ordinal,
                definition.definition_id,
                definition.category,
                definition.phase,
                definition.value_semantics,
                definition.opportunity_unit,
            )
            for ordinal, definition in enumerate(definitions)
        ),
    )
    connection.executemany(
        "INSERT INTO board_structure_player_games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            (
                vector.structural_player_game_id,
                vector.vector_id,
                vector.source_game_id,
                vector.player_id,
                vector.opponent_id,
                vector.player_color,
                int(vector.player_manifest_tracked),
                int(vector.opponent_manifest_tracked),
                vector.unordered_pair_id,
                vector.utc_day,
                vector.normalized_control_id,
                utc_text(vector.event_start_utc),
                utc_text(vector.retrospective_available_after_utc),
                utc_text(vector.source_available_at_utc),
                vector.history_eligibility_status,
                vector.history_eligibility_reason_code,
                vector.metric_registry_id,
            )
            for vector in value.board_structure_vectors
        ),
    )
    connection.executemany(
        "INSERT INTO board_structure_measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            (
                vector.structural_player_game_id,
                measurement.metric_code,
                measurement.measurement_id,
                measurement.definition_id,
                measurement.upstream_receipt_id,
                measurement.status,
                measurement.reason_code,
                measurement.numerator,
                measurement.denominator,
                measurement.value_ppm,
            )
            for vector in value.board_structure_vectors
            for measurement in vector.measurements
        ),
    )


def _scalar(connection: sqlite3.Connection, sql: str) -> object:
    row = connection.execute(sql).fetchone()
    if row is None or len(row) != 1:
        raise PlayerAnalysisCatalogError("catalog check returned no scalar")
    return row[0]


def write_player_analysis_catalog_database(
    value: PlayerAnalysisCatalogDataset,
    output_path: Path,
) -> PlayerAnalysisCatalogWriteResult:
    """Create one mode-0600 catalog directly without overwriting a path."""

    if type(value) is not PlayerAnalysisCatalogDataset:
        raise PlayerAnalysisCatalogError("catalog dataset has invalid type")
    value.__post_init__()
    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise PlayerAnalysisCatalogError("catalog output path must be absolute")
    parent = output_path.parent.resolve(strict=True)
    if parent != output_path.parent or output_path.exists() or output_path.is_symlink():
        raise PlayerAnalysisCatalogError("catalog output path is not a new direct path")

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
        connection.executescript(explorer._SCHEMA)
        connection.executescript(_CATALOG_SCHEMA)
        connection.execute("BEGIN IMMEDIATE")
        explorer._insert_rows(connection, value.explorer_dataset)
        _insert_catalog_rows(connection, value)
        connection.execute("COMMIT")
        if list(connection.execute("PRAGMA foreign_key_check")):
            raise PlayerAnalysisCatalogError("catalog foreign keys differ")
        if _scalar(connection, "PRAGMA integrity_check(1)") != "ok":
            raise PlayerAnalysisCatalogError("catalog integrity check failed")
    except Exception:
        if connection is not None:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        if connection is not None:
            connection.close()

    try:
        byte_count = temporary_path.stat().st_size
        if not 1 <= byte_count <= MAX_PLAYER_ANALYSIS_CATALOG_BYTES:
            raise PlayerAnalysisCatalogError("catalog exceeds its size bound")
        digest = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        os.link(temporary_path, output_path)
        os.chmod(output_path, 0o600)
        return PlayerAnalysisCatalogWriteResult(
            output_path=output_path,
            byte_count=byte_count,
            sha256=digest,
        )
    except FileExistsError as exc:
        raise PlayerAnalysisCatalogError("catalog output path already exists") from exc
    finally:
        temporary_path.unlink(missing_ok=True)


__all__ = [
    "PLAYER_ANALYSIS_CATALOG_SCHEMA_VERSION",
    "PlayerAnalysisCatalogDataset",
    "PlayerAnalysisCatalogError",
    "PlayerAnalysisCatalogWriteResult",
    "build_player_analysis_catalog_from_file",
    "write_player_analysis_catalog_database",
]
