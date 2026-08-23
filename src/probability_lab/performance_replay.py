"""Strict read-only reconstruction of persisted performance evidence.

This module is the boundary between the append-only SQLite representation and
the in-memory objects consumed by later deterministic analysis layers.  It
never invokes an engine and never creates or migrates a database.
"""

from __future__ import annotations

from contextlib import closing, ExitStack
from dataclasses import dataclass
from datetime import datetime
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Mapping, Sequence

from probability_lab.acquisition import normalize_content_type
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    CHESSCOM_CLASSIFIER_VERSION,
    CHESSCOM_JSON_CONTENT_TYPES,
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_PGN_CONTENT_TYPES,
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
    MAX_PGN_GAME_BYTES,
    MAX_RESPONSE_BYTES,
    ChessComRequest,
    _normalized_mainline_hash,
    _pgn_variant_semantics,
    parse_chesscom_month_json,
    parse_chesscom_month_pgn,
)
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
)
from probability_lab.domain import parse_utc_text, require_nonempty, require_utc, utc_text
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_GAMES,
    MAX_PERFORMANCE_GAME_OFFSET,
    PERFORMANCE_ADAPTER_VERSION,
    PERFORMANCE_CONTRACT_VERSION,
    PerformanceBatchAnalysis,
    PerformanceEngineContract,
    PerformanceGameAnalysis,
    PerformanceMoveTransition,
    PerformancePosition,
    PerformanceSourceSelector,
    PlayerGamePerformance,
    ValidatedPerformanceGame,
    ValidatedPerformanceSourceBundle,
    _PerformanceSourceGeneration,
    _performance_source_generation,
    _read_validated_performance_source_bundle_with_inventory_receipt,
    derive_performance_game,
    performance_game_fingerprint,
    _pgn_headers,
    _start_time,
    _trusted_bundle,
)
from probability_lab.performance_persistence_contracts import (
    PERFORMANCE_PERSISTENCE_CONTRACT_VERSION,
    PerformanceSourcePersistenceReceipt,
    build_performance_source_persistence_receipt,
    performance_source_run_id,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_ID_RE,
    PERFORMANCE_RUN_V1_NAMESPACE,
    performance_run_version,
)
from probability_lab.stockfish import UciGame
from probability_lab.tactical_pgn import TacticalPgnError, parse_tactical_pgn


MAX_REPLAY_RUN_IDS = 64
MAX_REPLAY_GAMES = MAX_REPLAY_RUN_IDS * MAX_PERFORMANCE_BATCH_GAMES
MAX_REPLAY_POSITIONS = 500_000
MAX_REPLAY_TRANSITIONS = 500_000
MAX_REPLAY_SUMMARIES = MAX_REPLAY_GAMES * 2
MAX_REPLAY_SMALL_CELL_BYTES = 64 * 1024
MAX_REPLAY_PV_CELL_BYTES = 2 * 1024 * 1024
MAX_REPLAY_SOURCE_WINDOW_BYTES = 64 * 1024 * 1024

_RUN_ID_RE = PERFORMANCE_RUN_ID_RE
_REQUIRED_TABLES = frozenset(
    {
        "source_observations_v2",
        "source_observation_assessments_v2",
        "chesscom_parsed_observations_v2",
        "chesscom_month_json_games_v2",
        "chesscom_month_pgn_games_v2",
        "chesscom_month_bundles_v3",
        "chesscom_month_bundle_games_v3",
        "chesscom_month_bundle_assessments_v3",
        "performance_engine_configs_v1",
        "performance_analysis_runs_v1",
        "performance_games_v1",
        "performance_positions_v1",
        "performance_move_transitions_v1",
        "performance_player_game_aggregates_v1",
        "performance_completed_games_v1",
    }
)
_V2_REQUIRED_TABLES = frozenset(
    {
        "performance_source_bundle_receipts_v2",
        "performance_source_exclusions_v2",
        "performance_analysis_run_contracts_v2",
    }
)


class PerformanceReplayError(LedgerConflictError):
    """Persisted performance rows cannot be reconstructed exactly."""


@dataclass(frozen=True, slots=True)
class PerformanceReplayBounds:
    """Caller-selected limits, each bounded again by a hard safety ceiling."""

    max_games: int = MAX_REPLAY_GAMES
    max_positions: int = MAX_REPLAY_POSITIONS
    max_transitions: int = MAX_REPLAY_TRANSITIONS

    def __post_init__(self) -> None:
        for value, name, hard_limit in (
            (self.max_games, "max_games", MAX_REPLAY_GAMES),
            (self.max_positions, "max_positions", MAX_REPLAY_POSITIONS),
            (self.max_transitions, "max_transitions", MAX_REPLAY_TRANSITIONS),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 1 <= value <= hard_limit
            ):
                raise PerformanceReplayError(
                    f"{name} must be an integer from 1 to {hard_limit}"
                )


@dataclass(frozen=True, slots=True)
class PersistedPerformanceRun:
    """One exact persisted run reconstructed without Stockfish work."""

    run_id: str
    bundle_id: str
    username: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_parser_version: str
    pgn_parser_version: str
    requested_game_offset: int
    requested_max_games: int
    recorded_at_utc: datetime
    engine: PerformanceEngineContract
    games: tuple[PerformanceGameAnalysis, ...]
    source_receipt: PerformanceSourcePersistenceReceipt | None = None

    def __post_init__(self) -> None:
        if not _RUN_ID_RE.fullmatch(self.run_id):
            raise PerformanceReplayError("run_id is not a performance run identity")
        for value, name in (
            (self.bundle_id, "bundle_id"),
            (self.username, "username"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
            (self.json_parser_version, "json_parser_version"),
            (self.pgn_parser_version, "pgn_parser_version"),
        ):
            require_nonempty(value, name)
        if (
            isinstance(self.requested_game_offset, bool)
            or not isinstance(self.requested_game_offset, int)
            or not 0 <= self.requested_game_offset <= MAX_PERFORMANCE_GAME_OFFSET
        ):
            raise PerformanceReplayError("persisted game offset is outside its bound")
        if (
            isinstance(self.requested_max_games, bool)
            or not isinstance(self.requested_max_games, int)
            or not 1 <= self.requested_max_games <= MAX_PERFORMANCE_BATCH_GAMES
        ):
            raise PerformanceReplayError("persisted max-games value is outside its bound")
        if not isinstance(self.engine, PerformanceEngineContract):
            raise PerformanceReplayError("engine must be a PerformanceEngineContract")
        require_utc(self.recorded_at_utc, "recorded_at_utc")
        if not 1 <= len(self.games) <= self.requested_max_games:
            raise PerformanceReplayError("persisted run has an invalid game count")
        if len({item.game.source_game_id for item in self.games}) != len(self.games):
            raise PerformanceReplayError("persisted run repeats a source game")
        if tuple(
            sorted(
                self.games,
                key=lambda item: (
                    item.game.start_time_utc,
                    item.game.end_time_utc,
                    item.game.source_game_id,
                ),
            )
        ) != self.games:
            raise PerformanceReplayError("persisted run game order is not canonical")
        expected_source = (
            self.bundle_id,
            self.username,
            self.json_acquisition_id,
            self.pgn_acquisition_id,
            self.json_parser_version,
            self.pgn_parser_version,
        )
        for item in self.games:
            game = item.game
            if (
                game.bundle_id,
                game.username,
                game.json_acquisition_id,
                game.pgn_acquisition_id,
                game.json_parser_version,
                game.pgn_parser_version,
            ) != expected_source:
                raise PerformanceReplayError("persisted run crosses source lineages")
        latest_source = max(
            max(item.game.end_time_utc for item in self.games),
            max(item.game.json_source_retrieved_at_utc for item in self.games),
            max(item.game.pgn_source_retrieved_at_utc for item in self.games),
        )
        if self.recorded_at_utc < latest_source:
            raise PerformanceReplayError("persisted run predates its complete source")
        if self.source_receipt is None:
            if performance_run_version(self.run_id) != 1:
                raise PerformanceReplayError(
                    "v2 run is missing its source persistence receipt"
                )
            expected_run_id = semantic_id(
                PERFORMANCE_RUN_V1_NAMESPACE,
                {
                    "bundle_id": self.bundle_id,
                    "config_id": self.engine.config_id,
                    "games": [
                        {
                            "fingerprint": performance_game_fingerprint(item.game),
                            "source_game_id": item.game.source_game_id,
                        }
                        for item in self.games
                    ],
                    "requested_game_offset": self.requested_game_offset,
                    "requested_max_games": self.requested_max_games,
                },
            )
        else:
            if not isinstance(
                self.source_receipt, PerformanceSourcePersistenceReceipt
            ):
                raise PerformanceReplayError(
                    "persisted source receipt is not typed"
                )
            self.source_receipt.__post_init__()
            source = self.source_receipt.source_bundle
            if (
                self.bundle_id != source.bundle_id
                or self.username != source.username
                or self.json_acquisition_id != source.json_acquisition_id
                or self.pgn_acquisition_id != source.pgn_acquisition_id
                or self.json_parser_version
                != source.contract.json_parser_version
                or self.pgn_parser_version != source.contract.pgn_parser_version
            ):
                raise PerformanceReplayError(
                    "persisted run differs from its v2 source receipt"
                )
            try:
                expected_run_id = performance_source_run_id(
                    receipt=self.source_receipt,
                    config_id=self.engine.config_id,
                    games=tuple(item.game for item in self.games),
                    requested_game_offset=self.requested_game_offset,
                    requested_max_games=self.requested_max_games,
                )
            except Exception as exc:
                raise PerformanceReplayError(
                    "persisted v2 run identity inputs are invalid"
                ) from exc
        if expected_run_id != self.run_id:
            raise PerformanceReplayError("run_id disagrees with reconstructed content")

    @property
    def batch(self) -> PerformanceBatchAnalysis:
        return PerformanceBatchAnalysis(
            engine=self.engine,
            requested_game_offset=self.requested_game_offset,
            requested_max_games=self.requested_max_games,
            games=self.games,
        )


def performance_row_content_hash(
    values: Mapping[str, object], *, omit: Sequence[str] = ()
) -> str:
    """Return the exact hash contract used by performance evidence v1 rows."""

    omitted = frozenset(omit)
    return semantic_id(
        "performance-row-v1",
        {key: value for key, value in values.items() if key not in omitted},
    )


def _verify_row_hash(
    row: sqlite3.Row, *, table: str, omit: Sequence[str] = ()
) -> None:
    values = {key: row[key] for key in row.keys() if key != "content_hash"}
    if str(row["content_hash"]) != performance_row_content_hash(values, omit=omit):
        raise PerformanceReplayError(f"{table} row content hash is inconsistent")


def _canonical_integer_tuple(value: object, field_name: str) -> tuple[int, ...]:
    value = _bounded_text(value, field_name, MAX_REPLAY_SMALL_CELL_BYTES)
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        raise PerformanceReplayError(f"{field_name} is not valid JSON") from None
    if (
        not isinstance(parsed, list)
        or not parsed
        or any(isinstance(item, bool) or not isinstance(item, int) for item in parsed)
        or canonical_json(parsed) != value
    ):
        raise PerformanceReplayError(f"{field_name} is not a canonical integer list")
    return tuple(parsed)


def _canonical_moves(value: object) -> tuple[str, ...]:
    value = _bounded_text(value, "moves_json", MAX_REPLAY_SMALL_CELL_BYTES)
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        raise PerformanceReplayError("moves_json is not valid JSON") from None
    if (
        not isinstance(parsed, list)
        or any(not isinstance(item, str) for item in parsed)
        or canonical_json(parsed) != value
    ):
        raise PerformanceReplayError("moves_json is not a canonical string list")
    return tuple(parsed)


def _strict_bool(value: object, field_name: str) -> bool:
    if type(value) is not int or value not in (0, 1):
        raise PerformanceReplayError(f"{field_name} is not a stored boolean")
    return bool(value)


def _require_regular_database_path(database_path: Path) -> Path:
    try:
        metadata = os.lstat(database_path)
    except OSError as exc:
        raise LedgerNotFoundError(
            f"performance database does not exist: {database_path}"
        ) from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise PerformanceReplayError(
            "performance database path must be a direct regular file"
        )
    try:
        return database_path.resolve(strict=True)
    except OSError as exc:
        raise PerformanceReplayError("performance database path is not canonical") from exc


def _bounded_text(value: object, field_name: str, maximum_bytes: int) -> str:
    if not isinstance(value, str):
        raise PerformanceReplayError(f"{field_name} is not text")
    if len(value.encode("utf-8")) > maximum_bytes:
        raise PerformanceReplayError(f"{field_name} exceeds its cell-size bound")
    return value


def _require_max_blob_length(
    connection: sqlite3.Connection,
    *,
    table: str,
    column: str,
    where: str,
    parameters: Sequence[object],
    maximum: int,
) -> None:
    row = connection.execute(
        f"SELECT max(length(CAST({column} AS BLOB))) FROM {table} WHERE {where}",
        tuple(parameters),
    ).fetchone()
    if row is not None and row[0] is not None and int(row[0]) > maximum:
        raise PerformanceReplayError(
            f"{table}.{column} exceeds its cell-size bound"
        )


def _bounded_rows(
    connection: sqlite3.Connection,
    sql: str,
    parameters: Sequence[object],
    *,
    maximum: int,
    label: str,
) -> list[sqlite3.Row]:
    rows = connection.execute(sql, (*parameters, maximum + 1)).fetchall()
    if len(rows) > maximum:
        raise PerformanceReplayError(f"selected {label} exceed the bounded row limit")
    return rows


def _engine_from_row(row: sqlite3.Row) -> PerformanceEngineContract:
    _verify_row_hash(row, table="performance engine config")
    if str(row["contract_version"]) != PERFORMANCE_CONTRACT_VERSION:
        raise PerformanceReplayError("performance contract version is unsupported")
    thresholds = _canonical_integer_tuple(
        row["wdl_loss_thresholds_json"], "wdl_loss_thresholds_json"
    )
    try:
        engine = PerformanceEngineContract(
            engine_name=str(row["engine_name"]),
            engine_author=str(row["engine_author"]),
            engine_binary_sha256=str(row["engine_binary_sha256"]),
            engine_resolved_path=str(row["engine_resolved_path"]),
            node_limit=int(row["node_limit"]),
            threads=int(row["threads"]),
            hash_mebibytes=int(row["hash_mebibytes"]),
            wdl_loss_thresholds=thresholds,
            winning_expectation_millionths=int(
                row["winning_expectation_millionths"]
            ),
            adapter_version=str(row["adapter_version"]),
        )
    except (TypeError, ValueError) as exc:
        raise PerformanceReplayError("performance engine config is invalid") from exc
    if engine.config_id != str(row["config_id"]):
        raise PerformanceReplayError("engine config_id disagrees with config content")
    return engine


def _game_from_row(
    row: sqlite3.Row,
    *,
    run: sqlite3.Row,
    retrievals: Mapping[str, datetime],
) -> ValidatedPerformanceGame:
    _verify_row_hash(row, table="performance game")
    moves = _canonical_moves(row["moves_json"])
    source_game_id = str(row["source_game_id"])
    white_username = str(row["white_username"])
    black_username = str(row["black_username"])
    end_time = parse_utc_text(str(row["end_time_utc"]), "end_time_utc")
    if str(row["ratings_available_at_utc"]) != str(row["end_time_utc"]):
        raise PerformanceReplayError("ratings availability differs from game end")
    try:
        game = ValidatedPerformanceGame(
            source_game_id=source_game_id,
            bundle_id=str(run["bundle_id"]),
            json_acquisition_id=str(run["json_acquisition_id"]),
            pgn_acquisition_id=str(run["pgn_acquisition_id"]),
            json_parser_version=str(run["json_parser_version"]),
            pgn_parser_version=str(run["pgn_parser_version"]),
            username=str(run["username"]),
            canonical_game_url=str(row["canonical_game_url"]),
            start_time_utc=parse_utc_text(
                str(row["start_time_utc"]), "start_time_utc"
            ),
            end_time_utc=end_time,
            json_source_retrieved_at_utc=retrievals[
                str(run["json_acquisition_id"])
            ],
            pgn_source_retrieved_at_utc=retrievals[
                str(run["pgn_acquisition_id"])
            ],
            start_time_source=str(row["start_time_source"]),
            rated=_strict_bool(row["rated"], "rated"),
            rules=str(row["rules"]),
            time_class=str(row["time_class"]),
            time_control=str(row["time_control"]),
            white_username=white_username,
            white_rating_postgame_observed=int(
                row["white_rating_postgame_observed"]
            ),
            black_username=black_username,
            black_rating_postgame_observed=int(
                row["black_rating_postgame_observed"]
            ),
            result=str(row["result"]),
            player_color=str(row["requested_player_color"]),
            uci_game=UciGame(
                match_id=source_game_id,
                white_competitor_id=white_username.casefold(),
                black_competitor_id=black_username.casefold(),
                moves=moves,
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PerformanceReplayError("performance game row is invalid") from exc
    if performance_game_fingerprint(game) != str(row["source_game_fingerprint"]):
        raise PerformanceReplayError("source game fingerprint disagrees with game row")
    return game


def _position_from_row(row: sqlite3.Row) -> PerformancePosition:
    _verify_row_hash(row, table="performance position")
    try:
        return PerformancePosition(
            source_game_id=str(row["source_game_id"]),
            position_index=int(row["position_index"]),
            fen=str(row["fen"]),
            side_to_move=str(row["side_to_move"]),
            score_kind=str(row["score_kind"]),
            centipawns_white=(
                int(row["centipawns_white"])
                if row["centipawns_white"] is not None
                else None
            ),
            mate_for_white=(
                int(row["mate_for_white"])
                if row["mate_for_white"] is not None
                else None
            ),
            wdl_white=(
                int(row["wdl_white_win"]),
                int(row["wdl_draw"]),
                int(row["wdl_white_loss"]),
            ),
            best_move_uci=(
                str(row["best_move_uci"])
                if row["best_move_uci"] is not None
                else None
            ),
            depth=int(row["depth"]),
            selective_depth=int(row["selective_depth"]),
            nodes=int(row["nodes"]),
            pv_uci=str(row["pv_uci"]),
            terminal=_strict_bool(row["terminal"], "terminal"),
        )
    except (TypeError, ValueError) as exc:
        raise PerformanceReplayError("performance position row is invalid") from exc


def _transition_from_row(row: sqlite3.Row) -> PerformanceMoveTransition:
    _verify_row_hash(row, table="performance transition")
    try:
        return PerformanceMoveTransition(
            source_game_id=str(row["source_game_id"]),
            ply=int(row["ply"]),
            played_move_uci=str(row["played_move_uci"]),
            mover=str(row["mover"]),
            expected_before_millionths=int(row["expected_before_millionths"]),
            expected_after_millionths=int(row["expected_after_millionths"]),
            wdl_loss_millionths=int(row["wdl_loss_millionths"]),
            centipawn_loss=(
                int(row["centipawn_loss"])
                if row["centipawn_loss"] is not None
                else None
            ),
            missed_winning_advantage=_strict_bool(
                row["missed_winning_advantage"], "missed_winning_advantage"
            ),
            missed_forced_mate=_strict_bool(
                row["missed_forced_mate"], "missed_forced_mate"
            ),
        )
    except (TypeError, ValueError) as exc:
        raise PerformanceReplayError("performance transition row is invalid") from exc


def _summary_from_row(row: sqlite3.Row) -> PlayerGamePerformance:
    _verify_row_hash(row, table="performance player summary")
    thresholds = _canonical_integer_tuple(
        row["wdl_loss_threshold_counts_json"], "wdl_loss_threshold_counts_json"
    )
    try:
        return PlayerGamePerformance(
            source_game_id=str(row["source_game_id"]),
            player_color=str(row["player_color"]),
            player_username=str(row["player_username"]),
            opponent_username=str(row["opponent_username"]),
            move_count=int(row["move_count"]),
            mean_wdl_loss_millionths=float(row["mean_wdl_loss_millionths"]),
            max_wdl_loss_millionths=int(row["max_wdl_loss_millionths"]),
            p90_wdl_loss_millionths=int(row["p90_wdl_loss_millionths"]),
            mean_centipawn_loss=(
                float(row["mean_centipawn_loss"])
                if row["mean_centipawn_loss"] is not None
                else None
            ),
            max_centipawn_loss=(
                int(row["max_centipawn_loss"])
                if row["max_centipawn_loss"] is not None
                else None
            ),
            wdl_loss_threshold_counts=thresholds,
            missed_winning_advantages=int(row["missed_winning_advantages"]),
            missed_forced_mates=int(row["missed_forced_mates"]),
        )
    except (TypeError, ValueError) as exc:
        raise PerformanceReplayError("performance player summary row is invalid") from exc


def _group(rows: Sequence[sqlite3.Row]) -> dict[tuple[str, str], list[sqlite3.Row]]:
    output: dict[tuple[str, str], list[sqlite3.Row]] = {}
    for row in rows:
        output.setdefault(
            (str(row["run_id"]), str(row["source_game_id"])), []
        ).append(row)
    return output


def _load_verified_raw_observation(
    database_path: Path,
    observation: sqlite3.Row,
) -> bytes:
    """Load exact raw bytes without following any filesystem link."""

    error = "strict raw source integrity verification failed"
    content_hash = observation["content_hash"]
    recorded_path = observation["raw_content_path"]
    if (
        not isinstance(content_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", content_hash) is None
        or not isinstance(recorded_path, str)
    ):
        raise PerformanceReplayError(error)
    expected = (
        Path("raw")
        / "sha256"
        / content_hash[:2]
        / f"{content_hash}.bin"
    )
    if recorded_path != expected.as_posix():
        raise PerformanceReplayError(error)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise PerformanceReplayError(error)
    common = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    directory_flags = common | os.O_DIRECTORY
    file_flags = common | getattr(os, "O_NONBLOCK", 0)
    try:
        evidence_root = database_path.parent / f"{database_path.name}.evidence"
        with ExitStack() as descriptors:
            current = os.open(evidence_root, directory_flags)
            descriptors.callback(os.close, current)
            for component in expected.parts[:-1]:
                current = os.open(component, directory_flags, dir_fd=current)
                descriptors.callback(os.close, current)
            raw = os.open(expected.name, file_flags, dir_fd=current)
            descriptors.callback(os.close, raw)
            metadata = os.fstat(raw)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or not 1 <= metadata.st_size <= MAX_RESPONSE_BYTES
            ):
                raise PerformanceReplayError(error)
            recorded_length = observation["content_length"]
            if recorded_length is not None and (
                type(recorded_length) is not int
                or recorded_length != metadata.st_size
            ):
                raise PerformanceReplayError(error)
            chunks: list[bytes] = []
            digest = hashlib.sha256()
            remaining = metadata.st_size
            while remaining:
                chunk = os.read(raw, min(64 * 1024, remaining))
                if not chunk:
                    raise PerformanceReplayError(error)
                chunks.append(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            if os.read(raw, 1) or digest.hexdigest() != content_hash:
                raise PerformanceReplayError(error)
            return b"".join(chunks)
    except PerformanceReplayError:
        raise
    except (OSError, TypeError, ValueError):
        raise PerformanceReplayError(error) from None


def _verify_exact_observation(
    connection: sqlite3.Connection,
    database_path: Path,
    *,
    acquisition_id: str,
    request: ChessComRequest,
    accepted_content_types: frozenset[str],
    parser_version: str,
) -> tuple[sqlite3.Row, bytes, datetime]:
    for column in (
        "acquisition_id",
        "request_id",
        "source_kind",
        "canonical_url",
        "retrieved_at_utc",
        "content_type",
        "normalized_content_type",
        "retry_after",
        "final_url",
        "content_hash",
        "raw_content_path",
    ):
        _require_max_blob_length(
            connection,
            table="source_observations_v2",
            column=column,
            where="acquisition_id = ?",
            parameters=(acquisition_id,),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    row = connection.execute(
        "SELECT * FROM source_observations_v2 WHERE acquisition_id = ?",
        (acquisition_id,),
    ).fetchone()
    if row is None:
        raise PerformanceReplayError("strict source observation is missing")
    normalized = normalize_content_type(str(row["content_type"]))
    identity = {
        "content_hash": str(row["content_hash"]),
        "final_url": str(row["final_url"]),
        "normalized_content_type": normalized,
        "request_id": request.request_id,
        "source_kind": request.source_kind,
        "status_code": row["status_code"],
    }
    if (
        row["request_id"] != request.request_id
        or row["source_kind"] != request.source_kind
        or row["canonical_url"] != request.canonical_url
        or row["final_url"] != request.canonical_url
        or type(row["status_code"]) is not int
        or row["status_code"] != 200
        or row["normalized_content_type"] != normalized
        or normalized not in accepted_content_types
        or semantic_id("source-observation-v2", identity) != acquisition_id
    ):
        raise PerformanceReplayError(
            "strict source observation identity or metadata is inconsistent"
        )
    try:
        retrieved_at = parse_utc_text(
            str(row["retrieved_at_utc"]), "source retrieved_at_utc"
        )
    except Exception as exc:
        raise PerformanceReplayError(
            "strict source observation retrieval time is invalid"
        ) from exc
    raw = _load_verified_raw_observation(database_path, row)

    for column in (
        "disposition",
        "reason_code",
        "classifier_version",
        "detail",
        "assessed_at_utc",
    ):
        _require_max_blob_length(
            connection,
            table="source_observation_assessments_v2",
            column=column,
            where="acquisition_id = ?",
            parameters=(acquisition_id,),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    assessments = connection.execute(
        "SELECT disposition, reason_code, classifier_version, detail, assessed_at_utc "
        "FROM source_observation_assessments_v2 WHERE acquisition_id = ? "
        "ORDER BY disposition, reason_code, classifier_version LIMIT 4",
        (acquisition_id,),
    ).fetchall()
    expected_candidate = (
        "candidate",
        "official_chesscom_pubapi_candidate",
        CHESSCOM_CLASSIFIER_VERSION,
        "official Chess.com PubAPI response preserved before parsing",
        utc_text(retrieved_at),
    )
    if len(assessments) != 2:
        raise PerformanceReplayError("strict source assessments are incomplete")
    actual_assessments = {
        (
            str(item["disposition"]),
            str(item["reason_code"]),
            str(item["classifier_version"]),
            str(item["detail"]),
            str(item["assessed_at_utc"]),
        )
        for item in assessments
    }
    if expected_candidate not in actual_assessments:
        raise PerformanceReplayError("strict source candidate assessment is inconsistent")
    validated = [item for item in actual_assessments if item[0] == "validated"]
    if (
        len(validated) != 1
        or validated[0][1] != "strict_chesscom_response_validated"
        or validated[0][2] != parser_version
        or validated[0][4] != utc_text(retrieved_at)
    ):
        raise PerformanceReplayError("strict source validation assessment is inconsistent")
    # Return the validation row's detail for exact item-count verification.
    return row, raw, retrieved_at


def _verify_parsed_summary(
    connection: sqlite3.Connection,
    *,
    acquisition_id: str,
    parser_version: str,
    response_kind: str,
    username: str,
    year: int,
    month: int,
    item_count: int,
    parsed_at_utc: datetime,
) -> None:
    for column in (
        "acquisition_id",
        "parser_version",
        "response_kind",
        "username",
        "parsed_at_utc",
    ):
        _require_max_blob_length(
            connection,
            table="chesscom_parsed_observations_v2",
            column=column,
            where="acquisition_id = ? AND parser_version = ?",
            parameters=(acquisition_id, parser_version),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    rows = connection.execute(
        "SELECT * FROM chesscom_parsed_observations_v2 "
        "WHERE acquisition_id = ? AND parser_version = ? LIMIT 2",
        (acquisition_id, parser_version),
    ).fetchall()
    expected = {
        "acquisition_id": acquisition_id,
        "parser_version": parser_version,
        "response_kind": response_kind,
        "username": username,
        "year": year,
        "month": month,
        "item_count": item_count,
        "parsed_at_utc": utc_text(parsed_at_utc),
    }
    if len(rows) != 1 or {key: rows[0][key] for key in rows[0].keys()} != expected:
        raise PerformanceReplayError("strict parsed observation is inconsistent")


def _verify_normalized_rows(
    connection: sqlite3.Connection,
    *,
    table: str,
    acquisition_id: str,
    parser_version: str,
    expected_rows: Sequence[dict[str, object]],
    cell_bounds: Sequence[tuple[str, int]],
) -> None:
    for column, maximum in cell_bounds:
        _require_max_blob_length(
            connection,
            table=table,
            column=column,
            where="acquisition_id = ? AND parser_version = ?",
            parameters=(acquisition_id, parser_version),
            maximum=maximum,
        )
    count = connection.execute(
        f"SELECT count(*) FROM {table} "
        "WHERE acquisition_id = ? AND parser_version = ?",
        (acquisition_id, parser_version),
    ).fetchone()[0]
    if type(count) is not int or count != len(expected_rows):
        raise PerformanceReplayError(f"{table} exact key set is inconsistent")
    cursor = connection.execute(
        f"SELECT * FROM {table} WHERE acquisition_id = ? AND parser_version = ? "
        "ORDER BY source_game_id",
        (acquisition_id, parser_version),
    )
    for expected in sorted(expected_rows, key=lambda item: str(item["source_game_id"])):
        row = cursor.fetchone()
        if row is None or {key: row[key] for key in row.keys()} != expected:
            raise PerformanceReplayError(
                f"{table} differs from exact raw-source normalization"
            )
    if cursor.fetchone() is not None:
        raise PerformanceReplayError(f"{table} contains an unexpected normalized row")


def _verify_bundle_assessments(
    connection: sqlite3.Connection,
    *,
    bundle_id: str,
    item_count: int,
    created_at_utc: str,
) -> None:
    for column in (
        "disposition",
        "reason_code",
        "assessor_version",
        "detail",
        "assessed_at_utc",
    ):
        _require_max_blob_length(
            connection,
            table="chesscom_month_bundle_assessments_v3",
            column=column,
            where="bundle_id = ?",
            parameters=(bundle_id,),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    rows = connection.execute(
        "SELECT disposition, reason_code, assessor_version, detail, assessed_at_utc "
        "FROM chesscom_month_bundle_assessments_v3 WHERE bundle_id = ? "
        "ORDER BY disposition, reason_code, assessor_version LIMIT 4",
        (bundle_id,),
    ).fetchall()
    expected = {
        (
            "candidate",
            "strict_pair_contract_available",
            CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
            "paired members await standard normalized-mainline agreement",
            created_at_utc,
        ),
        (
            "validated",
            "standard_json_pgn_normalized_mainlines_agree",
            CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
            f"evaluated {item_count} JSON and {item_count} PGN games under the "
            "standard normalized-mainline contract",
            created_at_utc,
        ),
    }
    actual = {
        tuple(str(row[column]) for column in row.keys())
        for row in rows
    }
    if len(rows) != 2 or actual != expected:
        raise PerformanceReplayError("strict bundle assessments are inconsistent")


def _verify_bundle_game_rows(
    connection: sqlite3.Connection,
    *,
    bundle_id: str,
    expected_rows: Sequence[dict[str, object]],
) -> None:
    for column in (
        "bundle_id",
        "source_game_id",
        "json_mainline_hash",
        "pgn_mainline_hash",
        "json_rules",
        "json_variant_semantics",
        "pgn_variant_semantics",
    ):
        _require_max_blob_length(
            connection,
            table="chesscom_month_bundle_games_v3",
            column=column,
            where="bundle_id = ?",
            parameters=(bundle_id,),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    count = connection.execute(
        "SELECT count(*) FROM chesscom_month_bundle_games_v3 WHERE bundle_id = ?",
        (bundle_id,),
    ).fetchone()[0]
    if type(count) is not int or count != len(expected_rows):
        raise PerformanceReplayError("strict bundle game key set is inconsistent")
    cursor = connection.execute(
        "SELECT * FROM chesscom_month_bundle_games_v3 WHERE bundle_id = ? "
        "ORDER BY source_game_id",
        (bundle_id,),
    )
    for expected in expected_rows:
        row = cursor.fetchone()
        if row is None or {key: row[key] for key in row.keys()} != expected:
            raise PerformanceReplayError(
                "strict bundle game row differs from exact raw-source contract"
            )
    if cursor.fetchone() is not None:
        raise PerformanceReplayError("strict bundle contains an unexpected game row")


def _verify_raw_normalized_bundle(
    connection: sqlite3.Connection,
    database_path: Path,
    *,
    run: sqlite3.Row,
    bundle: sqlite3.Row,
) -> None:
    """Reparse exact raw members and compare every normalized trust row."""

    if (
        run["bundle_id"] != bundle["bundle_id"]
        or run["username"] != bundle["username"]
        or run["json_acquisition_id"] != bundle["json_acquisition_id"]
        or run["pgn_acquisition_id"] != bundle["pgn_acquisition_id"]
        or run["json_parser_version"] != bundle["json_parser_version"]
        or run["pgn_parser_version"] != bundle["pgn_parser_version"]
        or run["trust_contract_version"] != bundle["trust_contract_version"]
    ):
        raise PerformanceReplayError(
            "performance run and strict source bundle metadata differ"
        )
    if (
        bundle["json_parser_version"] != CHESSCOM_MONTH_JSON_PARSER_VERSION
        or bundle["pgn_parser_version"] != CHESSCOM_MONTH_PGN_PARSER_VERSION
        or run["json_parser_version"] != CHESSCOM_MONTH_JSON_PARSER_VERSION
        or run["pgn_parser_version"] != CHESSCOM_MONTH_PGN_PARSER_VERSION
    ):
        raise PerformanceReplayError("strict bundle parser contract is unsupported")
    username = str(bundle["username"])
    year = bundle["year"]
    month = bundle["month"]
    if type(year) is not int or type(month) is not int:
        raise PerformanceReplayError("strict bundle month identity is invalid")
    json_request = ChessComRequest.month_json(username, year, month)
    pgn_request = ChessComRequest.month_pgn(username, year, month)
    json_observation, json_raw, json_retrieved = _verify_exact_observation(
        connection,
        database_path,
        acquisition_id=str(bundle["json_acquisition_id"]),
        request=json_request,
        accepted_content_types=CHESSCOM_JSON_CONTENT_TYPES,
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
    )
    pgn_observation, pgn_raw, pgn_retrieved = _verify_exact_observation(
        connection,
        database_path,
        acquisition_id=str(bundle["pgn_acquisition_id"]),
        request=pgn_request,
        accepted_content_types=CHESSCOM_PGN_CONTENT_TYPES,
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
    )
    try:
        json_parsed = parse_chesscom_month_json(
            json_raw, request_contract=json_request
        )
        pgn_parsed = parse_chesscom_month_pgn(
            pgn_raw, request_contract=pgn_request
        )
    except Exception as exc:
        raise PerformanceReplayError(
            "strict raw Chess.com members do not parse under pinned parsers"
        ) from exc
    if len(json_parsed.games) != len(pgn_parsed.games):
        raise PerformanceReplayError("strict raw bundle member cardinalities differ")
    item_count = len(json_parsed.games)
    if bundle["item_count"] != item_count:
        raise PerformanceReplayError("strict bundle item count is inconsistent")

    for observation, count in (
        (json_observation, len(json_parsed.games)),
        (pgn_observation, len(pgn_parsed.games)),
    ):
        rows = connection.execute(
            "SELECT disposition, detail FROM source_observation_assessments_v2 "
            "WHERE acquisition_id = ? AND disposition = 'validated' LIMIT 2",
            (str(observation["acquisition_id"]),),
        ).fetchall()
        if len(rows) != 1 or str(rows[0]["detail"]) != (
            f"validated {count} Chess.com archive items"
        ):
            raise PerformanceReplayError(
                "strict source validation item count is inconsistent"
            )
    _verify_parsed_summary(
        connection,
        acquisition_id=str(bundle["json_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        response_kind="month_json",
        username=json_parsed.username,
        year=json_parsed.year,
        month=json_parsed.month,
        item_count=len(json_parsed.games),
        parsed_at_utc=json_retrieved,
    )
    _verify_parsed_summary(
        connection,
        acquisition_id=str(bundle["pgn_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        response_kind="month_pgn",
        username=pgn_parsed.username,
        year=pgn_parsed.year,
        month=pgn_parsed.month,
        item_count=len(pgn_parsed.games),
        parsed_at_utc=pgn_retrieved,
    )
    json_rows = [
        {
            "acquisition_id": str(bundle["json_acquisition_id"]),
            "parser_version": CHESSCOM_MONTH_JSON_PARSER_VERSION,
            "source_game_id": game.source_game_id,
            "username": json_parsed.username,
            "year": json_parsed.year,
            "month": json_parsed.month,
            "canonical_game_url": game.canonical_game_url,
            "source_uuid": game.source_uuid,
            "end_time_utc": utc_text(game.end_time_utc),
            "rated": int(game.rated),
            "rules": game.rules,
            "time_class": game.time_class,
            "time_control": game.time_control,
            "white_username": game.white.username,
            "white_rating": game.white.rating,
            "white_result": game.white.result,
            "black_username": game.black.username,
            "black_rating": game.black.rating,
            "black_result": game.black.result,
            "pgn_result": game.pgn_headers["Result"],
            "pgn_text": game.pgn_text,
            "moves_text": game.moves_text,
            "normalized_hash": semantic_id(
                "chesscom-json-game-row-v1",
                {
                    "source_game_id": game.source_game_id,
                    "pgn_text": game.pgn_text,
                    "end_time_utc": utc_text(game.end_time_utc),
                },
            ),
        }
        for game in json_parsed.games
    ]
    pgn_rows = [
        {
            "acquisition_id": str(bundle["pgn_acquisition_id"]),
            "parser_version": CHESSCOM_MONTH_PGN_PARSER_VERSION,
            "source_game_id": game.source_game_id,
            "username": pgn_parsed.username,
            "year": pgn_parsed.year,
            "month": pgn_parsed.month,
            "canonical_game_url": game.canonical_game_url,
            "white_username": game.pgn_headers["White"],
            "black_username": game.pgn_headers["Black"],
            "pgn_result": game.pgn_headers["Result"],
            "pgn_text": game.pgn_text,
            "moves_text": game.moves_text,
            "normalized_hash": semantic_id(
                "chesscom-pgn-game-row-v1",
                {
                    "source_game_id": game.source_game_id,
                    "pgn_text": game.pgn_text,
                },
            ),
        }
        for game in pgn_parsed.games
    ]
    small_json_columns = tuple(
        (column, MAX_REPLAY_SMALL_CELL_BYTES)
        for column in (
            "acquisition_id",
            "parser_version",
            "source_game_id",
            "username",
            "canonical_game_url",
            "source_uuid",
            "end_time_utc",
            "rules",
            "time_class",
            "time_control",
            "white_username",
            "white_result",
            "black_username",
            "black_result",
            "pgn_result",
            "normalized_hash",
        )
    )
    _verify_normalized_rows(
        connection,
        table="chesscom_month_json_games_v2",
        acquisition_id=str(bundle["json_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
        expected_rows=json_rows,
        cell_bounds=(
            *small_json_columns,
            ("pgn_text", MAX_PGN_GAME_BYTES),
            ("moves_text", MAX_PGN_GAME_BYTES),
        ),
    )
    _verify_normalized_rows(
        connection,
        table="chesscom_month_pgn_games_v2",
        acquisition_id=str(bundle["pgn_acquisition_id"]),
        parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
        expected_rows=pgn_rows,
        cell_bounds=(
            *tuple(
                (column, MAX_REPLAY_SMALL_CELL_BYTES)
                for column in (
                    "acquisition_id",
                    "parser_version",
                    "source_game_id",
                    "username",
                    "canonical_game_url",
                    "white_username",
                    "black_username",
                    "pgn_result",
                    "normalized_hash",
                )
            ),
            ("pgn_text", MAX_PGN_GAME_BYTES),
            ("moves_text", MAX_PGN_GAME_BYTES),
        ),
    )

    strict_identity = {
        "json_acquisition_id": str(bundle["json_acquisition_id"]),
        "json_parser_version": CHESSCOM_MONTH_JSON_PARSER_VERSION,
        "month": month,
        "pgn_acquisition_id": str(bundle["pgn_acquisition_id"]),
        "pgn_parser_version": CHESSCOM_MONTH_PGN_PARSER_VERSION,
        "username": json_parsed.username,
        "year": year,
        "trust_contract_version": CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
    }
    bundle_id = semantic_id("chesscom-month-bundle-v2", strict_identity)
    created_at_text = str(bundle["created_at_utc"])
    try:
        created_at = parse_utc_text(created_at_text, "bundle created_at_utc")
    except Exception as exc:
        raise PerformanceReplayError("strict bundle creation time is invalid") from exc
    if (
        bundle_id != bundle["bundle_id"]
        or bundle["username"] != json_parsed.username
        or bundle["year"] != year
        or bundle["month"] != month
        or bundle["trust_contract_version"]
        != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
        or created_at < max(json_retrieved, pgn_retrieved)
    ):
        raise PerformanceReplayError("strict bundle identity is inconsistent")
    json_contracts = {
        game.source_game_id: {
            "base": (
                game.canonical_game_url,
                game.pgn_headers["White"].casefold(),
                game.pgn_headers["Black"].casefold(),
                game.pgn_headers["Result"],
            ),
            "mainline": _normalized_mainline_hash(game.moves_text),
            "rules": game.rules,
            "variant": _pgn_variant_semantics(game.pgn_headers),
        }
        for game in json_parsed.games
    }
    pgn_contracts = {
        game.source_game_id: {
            "base": (
                game.canonical_game_url,
                game.pgn_headers["White"].casefold(),
                game.pgn_headers["Black"].casefold(),
                game.pgn_headers["Result"],
            ),
            "mainline": _normalized_mainline_hash(game.moves_text),
            "variant": _pgn_variant_semantics(game.pgn_headers),
        }
        for game in pgn_parsed.games
    }
    if json_contracts.keys() != pgn_contracts.keys():
        raise PerformanceReplayError("strict bundle game identity sets differ")
    expected_bundle_games: list[dict[str, object]] = []
    for source_game_id in sorted(json_contracts):
        json_contract = json_contracts[source_game_id]
        pgn_contract = pgn_contracts[source_game_id]
        if (
            json_contract["base"] != pgn_contract["base"]
            or json_contract["mainline"] != pgn_contract["mainline"]
            or json_contract["rules"] != "chess"
            or json_contract["variant"] == "nonstandard"
            or pgn_contract["variant"] == "nonstandard"
        ):
            raise PerformanceReplayError("strict raw bundle contracts are divergent")
        expected_bundle_games.append(
            {
                "bundle_id": bundle_id,
                "source_game_id": source_game_id,
                "json_mainline_hash": json_contract["mainline"],
                "pgn_mainline_hash": pgn_contract["mainline"],
                "json_rules": json_contract["rules"],
                "json_variant_semantics": json_contract["variant"],
                "pgn_variant_semantics": pgn_contract["variant"],
            }
        )
    _verify_bundle_game_rows(
        connection,
        bundle_id=bundle_id,
        expected_rows=expected_bundle_games,
    )
    _verify_bundle_assessments(
        connection,
        bundle_id=bundle_id,
        item_count=item_count,
        created_at_utc=created_at_text,
    )


def _strict_source_window(
    connection: sqlite3.Connection,
    *,
    run: sqlite3.Row,
    bundle: sqlite3.Row,
) -> tuple[ValidatedPerformanceGame, ...]:
    """Rebuild the bounded chronological source window inside this transaction."""

    total = connection.execute(
        """
        SELECT count(*)
        FROM chesscom_month_json_games_v2 AS g
        JOIN chesscom_month_bundle_games_v3 AS c
          ON c.bundle_id = ? AND c.source_game_id = g.source_game_id
        JOIN chesscom_month_pgn_games_v2 AS p
          ON p.acquisition_id = ?
         AND p.parser_version = ?
         AND p.source_game_id = g.source_game_id
        WHERE g.acquisition_id = ? AND g.parser_version = ?
        """,
        (
            bundle["bundle_id"],
            bundle["pgn_acquisition_id"],
            bundle["pgn_parser_version"],
            bundle["json_acquisition_id"],
            bundle["json_parser_version"],
        ),
    ).fetchone()[0]
    if int(total) != int(bundle["item_count"]):
        raise PerformanceReplayError("strict bundle game count is inconsistent")

    requested_offset = int(run["requested_game_offset"])
    requested_max = int(run["requested_max_games"])
    query_offset = max(0, requested_offset - 1)
    prefix = requested_offset - query_offset
    query_limit = requested_max + prefix + 1
    length_rows = connection.execute(
        """
        SELECT length(CAST(g.pgn_text AS BLOB)) AS json_pgn_bytes,
               length(CAST(p.pgn_text AS BLOB)) AS pgn_bytes,
               length(CAST(g.source_game_id AS BLOB)) AS source_game_id_bytes,
               length(CAST(g.canonical_game_url AS BLOB)) AS game_url_bytes,
               length(CAST(p.canonical_game_url AS BLOB)) AS paired_game_url_bytes,
               length(CAST(g.white_username AS BLOB)) AS white_username_bytes,
               length(CAST(g.black_username AS BLOB)) AS black_username_bytes,
               length(CAST(p.white_username AS BLOB)) AS paired_white_bytes,
               length(CAST(p.black_username AS BLOB)) AS paired_black_bytes,
               length(CAST(g.rules AS BLOB)) AS rules_bytes,
               length(CAST(g.time_class AS BLOB)) AS time_class_bytes,
               length(CAST(g.time_control AS BLOB)) AS time_control_bytes,
               length(CAST(g.end_time_utc AS BLOB)) AS end_time_bytes,
               length(CAST(g.pgn_result AS BLOB)) AS result_bytes,
               length(CAST(p.pgn_result AS BLOB)) AS paired_result_bytes,
               length(CAST(c.json_mainline_hash AS BLOB)) AS json_hash_bytes,
               length(CAST(c.pgn_mainline_hash AS BLOB)) AS pgn_hash_bytes,
               length(CAST(c.json_rules AS BLOB)) AS contract_rules_bytes,
               length(CAST(c.json_variant_semantics AS BLOB)) AS json_variant_bytes,
               length(CAST(c.pgn_variant_semantics AS BLOB)) AS pgn_variant_bytes
        FROM chesscom_month_json_games_v2 AS g
        JOIN chesscom_month_bundle_games_v3 AS c
          ON c.bundle_id = ? AND c.source_game_id = g.source_game_id
        JOIN chesscom_month_pgn_games_v2 AS p
          ON p.acquisition_id = ?
         AND p.parser_version = ?
         AND p.source_game_id = g.source_game_id
        WHERE g.acquisition_id = ? AND g.parser_version = ?
        ORDER BY g.end_time_utc, g.source_game_id
        LIMIT ? OFFSET ?
        """,
        (
            bundle["bundle_id"],
            bundle["pgn_acquisition_id"],
            bundle["pgn_parser_version"],
            bundle["json_acquisition_id"],
            bundle["json_parser_version"],
            query_limit,
            query_offset,
        ),
    ).fetchall()
    total_window_bytes = 0
    for item in length_rows:
        for column in ("json_pgn_bytes", "pgn_bytes"):
            size = int(item[column]) if item[column] is not None else -1
            if not 1 <= size <= MAX_PGN_GAME_BYTES:
                raise PerformanceReplayError("strict source PGN cell is outside its bound")
            total_window_bytes += size
        for column in (
            "source_game_id_bytes",
            "game_url_bytes",
            "paired_game_url_bytes",
            "white_username_bytes",
            "black_username_bytes",
            "paired_white_bytes",
            "paired_black_bytes",
            "rules_bytes",
            "time_class_bytes",
            "time_control_bytes",
            "end_time_bytes",
            "result_bytes",
            "paired_result_bytes",
            "json_hash_bytes",
            "pgn_hash_bytes",
            "contract_rules_bytes",
            "json_variant_bytes",
            "pgn_variant_bytes",
        ):
            size = int(item[column]) if item[column] is not None else -1
            if not 1 <= size <= MAX_REPLAY_SMALL_CELL_BYTES:
                raise PerformanceReplayError(
                    "strict source metadata cell is outside its bound"
                )
            total_window_bytes += size
    if total_window_bytes > MAX_REPLAY_SOURCE_WINDOW_BYTES:
        raise PerformanceReplayError("strict source window exceeds its byte bound")

    rows = connection.execute(
        """
        SELECT g.source_game_id, g.canonical_game_url, g.end_time_utc,
               g.rated, g.rules, g.time_class, g.time_control,
               g.white_username, g.white_rating, g.black_username,
               g.black_rating, g.pgn_result, g.pgn_text,
               p.pgn_text AS paired_pgn_text,
               p.white_username AS paired_white_username,
               p.black_username AS paired_black_username,
               p.pgn_result AS paired_pgn_result,
               p.canonical_game_url AS paired_game_url,
               c.json_mainline_hash, c.pgn_mainline_hash,
               c.json_rules, c.json_variant_semantics,
               c.pgn_variant_semantics
        FROM chesscom_month_json_games_v2 AS g
        JOIN chesscom_month_bundle_games_v3 AS c
          ON c.bundle_id = ? AND c.source_game_id = g.source_game_id
        JOIN chesscom_month_pgn_games_v2 AS p
          ON p.acquisition_id = ?
         AND p.parser_version = ?
         AND p.source_game_id = g.source_game_id
        WHERE g.acquisition_id = ? AND g.parser_version = ?
        ORDER BY g.end_time_utc, g.source_game_id
        LIMIT ? OFFSET ?
        """,
        (
            bundle["bundle_id"],
            bundle["pgn_acquisition_id"],
            bundle["pgn_parser_version"],
            bundle["json_acquisition_id"],
            bundle["json_parser_version"],
            query_limit,
            query_offset,
        ),
    ).fetchall()
    if len(rows) != len(length_rows):
        raise PerformanceReplayError("strict source window changed during its snapshot")

    games: list[ValidatedPerformanceGame] = []
    username = str(run["username"])
    for row in rows:
        if (
            row["json_mainline_hash"] != row["pgn_mainline_hash"]
            or row["json_rules"] != "chess"
            or row["json_variant_semantics"] == "nonstandard"
            or row["pgn_variant_semantics"] == "nonstandard"
        ):
            raise PerformanceReplayError("strict source game is divergent or nonstandard")
        if (
            row["canonical_game_url"] != row["paired_game_url"]
            or str(row["white_username"]).casefold()
            != str(row["paired_white_username"]).casefold()
            or str(row["black_username"]).casefold()
            != str(row["paired_black_username"]).casefold()
            or row["pgn_result"] != row["paired_pgn_result"]
        ):
            raise PerformanceReplayError("strict paired source metadata diverges")
        source_game_id = str(row["source_game_id"])
        json_pgn = _bounded_text(
            row["pgn_text"], "json game PGN", MAX_PGN_GAME_BYTES
        )
        pgn_pgn = _bounded_text(
            row["paired_pgn_text"], "paired game PGN", MAX_PGN_GAME_BYTES
        )
        try:
            json_parsed = parse_tactical_pgn(
                json_pgn.encode("utf-8"),
                source_id=source_game_id,
                resolved_path=(
                    f"chesscom-json:{bundle['json_acquisition_id']}:{source_game_id}"
                ),
                max_games=1,
            )
            pgn_parsed = parse_tactical_pgn(
                pgn_pgn.encode("utf-8"),
                source_id=source_game_id,
                resolved_path=(
                    f"chesscom-pgn:{bundle['pgn_acquisition_id']}:{source_game_id}"
                ),
                max_games=1,
            )
        except TacticalPgnError as exc:
            raise PerformanceReplayError("strict source mainline cannot replay") from exc
        moves = json_parsed.games[0].moves
        if moves != pgn_parsed.games[0].moves:
            raise PerformanceReplayError("strict source mainlines replay differently")
        json_headers = _pgn_headers(json_pgn)
        pgn_headers = _pgn_headers(pgn_pgn)
        start, start_source = _start_time(json_headers)
        paired_start, _ = _start_time(pgn_headers)
        if start != paired_start:
            raise PerformanceReplayError("strict source start timestamps differ")
        white = str(row["white_username"])
        black = str(row["black_username"])
        canonical_username = username.casefold()
        if canonical_username == white.casefold() and canonical_username != black.casefold():
            player_color = "white"
        elif canonical_username == black.casefold() and canonical_username != white.casefold():
            player_color = "black"
        else:
            raise PerformanceReplayError("strict source player identity is ambiguous")
        try:
            games.append(
                ValidatedPerformanceGame(
                    source_game_id=source_game_id,
                    bundle_id=str(bundle["bundle_id"]),
                    json_acquisition_id=str(bundle["json_acquisition_id"]),
                    pgn_acquisition_id=str(bundle["pgn_acquisition_id"]),
                    json_parser_version=str(bundle["json_parser_version"]),
                    pgn_parser_version=str(bundle["pgn_parser_version"]),
                    username=username.casefold(),
                    canonical_game_url=str(row["canonical_game_url"]),
                    start_time_utc=start,
                    end_time_utc=parse_utc_text(
                        str(row["end_time_utc"]), "source end_time_utc"
                    ),
                    json_source_retrieved_at_utc=parse_utc_text(
                        str(bundle["json_retrieved_at_utc"]),
                        "json_source_retrieved_at_utc",
                    ),
                    pgn_source_retrieved_at_utc=parse_utc_text(
                        str(bundle["pgn_retrieved_at_utc"]),
                        "pgn_source_retrieved_at_utc",
                    ),
                    start_time_source=start_source,
                    rated=_strict_bool(row["rated"], "source rated"),
                    rules=str(row["rules"]),
                    time_class=str(row["time_class"]),
                    time_control=str(row["time_control"]),
                    white_username=white,
                    white_rating_postgame_observed=int(row["white_rating"]),
                    black_username=black,
                    black_rating_postgame_observed=int(row["black_rating"]),
                    result=str(row["pgn_result"]),
                    player_color=player_color,
                    uci_game=UciGame(
                        match_id=source_game_id,
                        white_competitor_id=white.casefold(),
                        black_competitor_id=black.casefold(),
                        moves=moves,
                    ),
                )
            )
        except (TypeError, ValueError) as exc:
            raise PerformanceReplayError(
                "strict source slice game is invalid"
            ) from exc

    ordered = tuple(
        sorted(
            games,
            key=lambda item: (
                item.start_time_utc,
                item.end_time_utc,
                item.source_game_id,
            ),
        )
    )
    if tuple(item.source_game_id for item in ordered) != tuple(
        str(row["source_game_id"]) for row in rows
    ):
        raise PerformanceReplayError("strict source SQL and event chronology differ")
    for previous, current in zip(ordered, ordered[1:]):
        if previous.end_time_utc >= current.start_time_utc:
            raise PerformanceReplayError("strict source games overlap chronologically")
    return ordered[prefix : prefix + requested_max]


def _verify_strict_source_slice(
    connection: sqlite3.Connection,
    database_path: Path,
    run_row: sqlite3.Row,
    reconstructed: PersistedPerformanceRun,
) -> None:
    for column in (
        "bundle_id",
        "username",
        "json_acquisition_id",
        "pgn_acquisition_id",
        "json_parser_version",
        "pgn_parser_version",
        "trust_contract_version",
        "created_at_utc",
    ):
        _require_max_blob_length(
            connection,
            table="chesscom_month_bundles_v3",
            column=column,
            where="bundle_id = ?",
            parameters=(reconstructed.bundle_id,),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    for column in (
        "source_kind",
        "normalized_content_type",
        "content_hash",
        "raw_content_path",
        "retrieved_at_utc",
    ):
        _require_max_blob_length(
            connection,
            table="source_observations_v2",
            column=column,
            where="acquisition_id IN (?, ?)",
            parameters=(
                reconstructed.json_acquisition_id,
                reconstructed.pgn_acquisition_id,
            ),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    try:
        bundle = _trusted_bundle(
            connection,
            reconstructed.username,
            reconstructed.json_acquisition_id,
            PerformanceSourceSelector(
                bundle_id=reconstructed.bundle_id,
                pgn_acquisition_id=reconstructed.pgn_acquisition_id,
            ),
        )
        _verify_raw_normalized_bundle(
            connection,
            database_path,
            run=run_row,
            bundle=bundle,
        )
    except Exception as exc:
        raise PerformanceReplayError(
            "strict v3 source trust or source slice verification failed"
        ) from exc
    source_window = _strict_source_window(connection, run=run_row, bundle=bundle)
    if not source_window:
        raise PerformanceReplayError("performance run resolves an empty source window")
    source_by_id = {item.source_game_id: item for item in source_window}
    reconstructed_games = tuple(item.game for item in reconstructed.games)
    if any(source_by_id.get(item.source_game_id) != item for item in reconstructed_games):
        raise PerformanceReplayError("performance game differs from its strict source slice")

    source_ids = tuple(item.source_game_id for item in source_window)
    placeholders = ", ".join("?" for _ in source_ids)
    for column in ("config_id", "bundle_id", "source_game_id", "run_id", "content_hash"):
        _require_max_blob_length(
            connection,
            table="performance_completed_games_v1",
            column=column,
            where=(
                f"config_id = ? AND bundle_id = ? "
                f"AND source_game_id IN ({placeholders})"
            ),
            parameters=(
                reconstructed.engine.config_id,
                reconstructed.bundle_id,
                *source_ids,
            ),
            maximum=MAX_REPLAY_SMALL_CELL_BYTES,
        )
    completion_rows = connection.execute(
        f"SELECT * FROM performance_completed_games_v1 "
        f"WHERE config_id = ? AND bundle_id = ? "
        f"AND source_game_id IN ({placeholders}) "
        f"ORDER BY source_game_id LIMIT ?",
        (
            reconstructed.engine.config_id,
            reconstructed.bundle_id,
            *source_ids,
            len(source_ids) + 1,
        ),
    ).fetchall()
    if len(completion_rows) != len(source_ids):
        raise PerformanceReplayError("source slice completion set is incomplete")
    for item in completion_rows:
        _verify_row_hash(item, table="performance source-slice completion")
    completion_by_id = {
        str(item["source_game_id"]): str(item["run_id"])
        for item in completion_rows
    }
    if set(completion_by_id) != set(source_ids):
        raise PerformanceReplayError("source slice completion identities differ")
    current_ids = tuple(
        item.source_game_id
        for item in source_window
        if completion_by_id[item.source_game_id] == reconstructed.run_id
    )
    if current_ids != tuple(item.source_game_id for item in reconstructed_games):
        raise PerformanceReplayError("run games are not the exact pending source slice")


@dataclass(frozen=True, slots=True)
class _CachedV2SourceReplay:
    """One exact source replay reusable only inside one public reader call."""

    source: ValidatedPerformanceSourceBundle
    json_content_hash: str
    pgn_content_hash: str
    generation: _PerformanceSourceGeneration


def _v2_source_cache_key(run: sqlite3.Row) -> tuple[str, ...]:
    return tuple(
        str(run[field])
        for field in (
            "username",
            "bundle_id",
            "json_acquisition_id",
            "pgn_acquisition_id",
            "json_parser_version",
            "pgn_parser_version",
            "trust_contract_version",
        )
    )


def _read_v2_source_for_cache(
    database_path: Path,
    run: sqlite3.Row,
) -> _CachedV2SourceReplay:
    """Perform one complete source replay, then bind all retained files."""

    try:
        source, inventory_receipt = (
            _read_validated_performance_source_bundle_with_inventory_receipt(
                database_path,
                username=str(run["username"]),
                acquisition_id=None,
                source_selector=PerformanceSourceSelector(
                    bundle_id=str(run["bundle_id"])
                ),
            )
        )
        generation = _performance_source_generation(
            database_path,
            json_content_hash=inventory_receipt.json_content_hash,
            pgn_content_hash=inventory_receipt.pgn_content_hash,
        )
    except Exception as exc:
        raise PerformanceReplayError(
            "v2 performance source bundle failed complete replay"
        ) from exc
    if (
        source.username,
        source.bundle_id,
        source.json_acquisition_id,
        source.pgn_acquisition_id,
        source.contract.json_parser_version,
        source.contract.pgn_parser_version,
        source.contract.trust_contract_version,
        inventory_receipt.username,
        inventory_receipt.bundle_id,
        inventory_receipt.json_acquisition_id,
        inventory_receipt.pgn_acquisition_id,
    ) != (
        str(run["username"]),
        str(run["bundle_id"]),
        str(run["json_acquisition_id"]),
        str(run["pgn_acquisition_id"]),
        str(run["json_parser_version"]),
        str(run["pgn_parser_version"]),
        str(run["trust_contract_version"]),
        str(run["username"]),
        str(run["bundle_id"]),
        str(run["json_acquisition_id"]),
        str(run["pgn_acquisition_id"]),
    ):
        raise PerformanceReplayError(
            "v2 run source lineage differs from complete source replay"
        )
    return _CachedV2SourceReplay(
        source=source,
        json_content_hash=inventory_receipt.json_content_hash,
        pgn_content_hash=inventory_receipt.pgn_content_hash,
        generation=generation,
    )


def _require_cached_v2_source_current(
    database_path: Path,
    cached: _CachedV2SourceReplay,
) -> None:
    try:
        current = _performance_source_generation(
            database_path,
            json_content_hash=cached.json_content_hash,
            pgn_content_hash=cached.pgn_content_hash,
        )
    except Exception as exc:
        raise PerformanceReplayError(
            "v2 cached source generation is unavailable"
        ) from exc
    if current != cached.generation:
        raise PerformanceReplayError(
            "v2 cached source generation changed during replay"
        )


def _verify_v2_source_slice(
    connection: sqlite3.Connection,
    database_path: Path,
    *,
    run: sqlite3.Row,
    engine: PerformanceEngineContract,
    analyses: tuple[PerformanceGameAnalysis, ...],
    source: ValidatedPerformanceSourceBundle,
) -> PerformanceSourcePersistenceReceipt:
    """Verify one v2 run against a same-call complete source replay."""

    try:
        source.__post_init__()
        receipt = build_performance_source_persistence_receipt(source)
    except Exception as exc:
        raise PerformanceReplayError(
            "v2 performance source bundle failed complete replay"
        ) from exc
    if (
        str(run["trust_contract_version"])
        != source.contract.trust_contract_version
        or str(run["json_parser_version"])
        != source.contract.json_parser_version
        or str(run["pgn_parser_version"])
        != source.contract.pgn_parser_version
    ):
        raise PerformanceReplayError(
            "v2 run source contract differs from complete source replay"
        )
    if (
        source.contract.source_replay_strategy
        == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1
    ):
        try:
            strict_bundle = _trusted_bundle(
                connection,
                source.username,
                source.json_acquisition_id,
                PerformanceSourceSelector(
                    bundle_id=source.bundle_id,
                    pgn_acquisition_id=source.pgn_acquisition_id,
                ),
            )
            _verify_raw_normalized_bundle(
                connection,
                database_path,
                run=run,
                bundle=strict_bundle,
            )
        except Exception as exc:
            raise PerformanceReplayError(
                "v2 legacy source failed strict raw-normalized replay"
            ) from exc

    receipt_rows = connection.execute(
        "SELECT * FROM performance_source_bundle_receipts_v2 "
        "WHERE bundle_id = ? LIMIT 2",
        (source.bundle_id,),
    ).fetchall()
    if len(receipt_rows) != 1:
        raise PerformanceReplayError("v2 source bundle receipt is missing or ambiguous")
    receipt_row = receipt_rows[0]
    _verify_row_hash(receipt_row, table="performance v2 source receipt")
    expected_receipt = {
        "receipt_id": receipt.receipt_id,
        "bundle_id": source.bundle_id,
        "persistence_policy_id": receipt.policy.policy_id,
        "registry_id": receipt.policy.registry_id,
        "contract_id": source.contract.contract_id,
        "json_parser_version": source.contract.json_parser_version,
        "pgn_parser_version": source.contract.pgn_parser_version,
        "trust_contract_version": source.contract.trust_contract_version,
        "assessor_version": source.contract.assessor_version,
        "source_replay_strategy": source.contract.source_replay_strategy,
        "source_scope": source.contract.source_scope,
        "full_month_completeness_claimed": int(
            source.contract.full_month_completeness_claimed
        ),
        "admitted_standard_game_count": source.admitted_standard_game_count,
        "adapted_game_count": len(source.games),
        "excluded_game_count": len(source.exclusions),
        "json_raw_game_count": source.json_raw_game_count,
        "pgn_raw_game_count": source.pgn_raw_game_count,
        "json_quarantined_game_count": source.json_quarantined_game_count,
        "pgn_quarantined_game_count": source.pgn_quarantined_game_count,
        "quarantined_source_game_count": source.quarantined_source_game_count,
        "chronology_overlap_pair_count": source.chronology_overlap_pair_count,
        "source_adapter_version": PERFORMANCE_ADAPTER_VERSION,
    }
    if any(receipt_row[key] != value for key, value in expected_receipt.items()):
        raise PerformanceReplayError(
            "persisted v2 source receipt differs from source replay"
        )

    exclusion_rows = connection.execute(
        "SELECT * FROM performance_source_exclusions_v2 "
        "WHERE receipt_id = ? ORDER BY start_time_utc, end_time_utc, source_game_id "
        "LIMIT ?",
        (receipt.receipt_id, len(source.exclusions) + 1),
    ).fetchall()
    if len(exclusion_rows) != len(source.exclusions):
        raise PerformanceReplayError("v2 source exclusion ledger is incomplete")
    for row, exclusion in zip(exclusion_rows, source.exclusions):
        _verify_row_hash(row, table="performance v2 source exclusion")
        expected = {
            "receipt_id": receipt.receipt_id,
            "source_game_id": exclusion.source_game_id,
            "canonical_game_url": exclusion.canonical_game_url,
            "start_time_utc": utc_text(exclusion.start_time_utc),
            "end_time_utc": utc_text(exclusion.end_time_utc),
            "reason_code": exclusion.reason_code,
        }
        if any(row[key] != value for key, value in expected.items()):
            raise PerformanceReplayError(
                "persisted v2 source exclusion differs from source replay"
            )

    contract_rows = connection.execute(
        "SELECT * FROM performance_analysis_run_contracts_v2 "
        "WHERE run_id = ? LIMIT 2",
        (str(run["run_id"]),),
    ).fetchall()
    if len(contract_rows) != 1:
        raise PerformanceReplayError("v2 performance run contract is missing")
    contract_row = contract_rows[0]
    _verify_row_hash(contract_row, table="performance v2 run contract")
    expected_contract = {
        "run_id": str(run["run_id"]),
        "source_bundle_receipt_id": receipt.receipt_id,
        "persistence_contract_version": PERFORMANCE_PERSISTENCE_CONTRACT_VERSION,
        "persistence_policy_id": receipt.policy.policy_id,
        "source_registry_id": receipt.policy.registry_id,
        "source_contract_id": source.contract.contract_id,
    }
    if any(contract_row[key] != value for key, value in expected_contract.items()):
        raise PerformanceReplayError(
            "persisted v2 run contract differs from source replay"
        )

    requested_offset = int(run["requested_game_offset"])
    requested_max = int(run["requested_max_games"])
    source_window = source.games[requested_offset : requested_offset + requested_max]
    if not source_window:
        raise PerformanceReplayError("v2 run resolves an empty source window")
    reconstructed_games = tuple(item.game for item in analyses)
    source_by_id = {item.source_game_id: item for item in source_window}
    if any(source_by_id.get(item.source_game_id) != item for item in reconstructed_games):
        raise PerformanceReplayError("v2 performance game differs from source replay")

    source_ids = tuple(item.source_game_id for item in source_window)
    placeholders = ", ".join("?" for _ in source_ids)
    completion_rows = connection.execute(
        f"SELECT * FROM performance_completed_games_v1 "
        f"WHERE config_id = ? AND bundle_id = ? "
        f"AND source_game_id IN ({placeholders}) "
        f"ORDER BY source_game_id LIMIT ?",
        (
            engine.config_id,
            source.bundle_id,
            *source_ids,
            len(source_ids) + 1,
        ),
    ).fetchall()
    if len(completion_rows) != len(source_ids):
        raise PerformanceReplayError("v2 source window completion set is incomplete")
    completion_by_id: dict[str, str] = {}
    for item in completion_rows:
        _verify_row_hash(item, table="performance v2 source-window completion")
        source_game_id = str(item["source_game_id"])
        if source_game_id in completion_by_id:
            raise PerformanceReplayError("v2 completion set repeats a source game")
        completion_by_id[source_game_id] = str(item["run_id"])
    if set(completion_by_id) != set(source_ids):
        raise PerformanceReplayError("v2 source window completion identities differ")
    current_ids = tuple(
        item.source_game_id
        for item in source_window
        if completion_by_id[item.source_game_id] == str(run["run_id"])
    )
    if current_ids != tuple(item.source_game_id for item in reconstructed_games):
        raise PerformanceReplayError("v2 run games are not its exact pending source set")
    return receipt


def read_persisted_performance_runs(
    database_path: Path,
    *,
    run_ids: Sequence[str],
    bounds: PerformanceReplayBounds = PerformanceReplayBounds(),
) -> tuple[PersistedPerformanceRun, ...]:
    """Reconstruct exact selected runs in one bounded read transaction.

    Output follows the caller's run-ID order.  Within a run, games retain the
    canonical order used by the original run identity.
    """

    if isinstance(run_ids, (str, bytes)):
        raise PerformanceReplayError("run_ids must be a sequence of exact IDs")
    try:
        requested = tuple(islice(iter(run_ids), MAX_REPLAY_RUN_IDS + 1))
    except TypeError as exc:
        raise PerformanceReplayError("run_ids must be an iterable of exact IDs") from exc
    if not 1 <= len(requested) <= MAX_REPLAY_RUN_IDS:
        raise PerformanceReplayError(
            f"run_ids must contain 1-{MAX_REPLAY_RUN_IDS} exact IDs"
        )
    if len(set(requested)) != len(requested):
        raise PerformanceReplayError("run_ids must be unique")
    if any(not isinstance(value, str) or not _RUN_ID_RE.fullmatch(value) for value in requested):
        raise PerformanceReplayError("run_ids contain a malformed identity")
    if not isinstance(bounds, PerformanceReplayBounds):
        raise PerformanceReplayError("bounds must be PerformanceReplayBounds")
    resolved_database_path = _require_regular_database_path(database_path)

    placeholders = ", ".join("?" for _ in requested)
    uri = resolved_database_path.as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            if not _REQUIRED_TABLES.issubset(tables):
                raise LedgerNotFoundError(
                    "database has no complete performance evidence v1 schema"
                )
            v2_requested = tuple(
                run_id
                for run_id in requested
                if performance_run_version(run_id) == 2
            )
            if v2_requested and not _V2_REQUIRED_TABLES.issubset(tables):
                raise LedgerNotFoundError(
                    "database has no complete performance source persistence v2 schema"
                )

            for column in (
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
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_analysis_runs_v1",
                    column=column,
                    where=f"run_id IN ({placeholders})",
                    parameters=requested,
                    maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                )
            run_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_analysis_runs_v1 "
                f"WHERE run_id IN ({placeholders}) ORDER BY run_id LIMIT ?",
                requested,
                maximum=len(requested),
                label="runs",
            )
            run_by_id = {str(row["run_id"]): row for row in run_rows}
            if set(run_by_id) != set(requested) or len(run_by_id) != len(run_rows):
                raise LedgerNotFoundError("not every requested performance run was found")
            for row in run_rows:
                _verify_row_hash(
                    row,
                    table="performance run",
                    omit=("recorded_at_utc",),
                )
                if (
                    performance_run_version(str(row["run_id"])) == 1
                    and str(row["trust_contract_version"])
                    != CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
                ):
                    raise PerformanceReplayError(
                        "legacy run trust contract version is unsupported"
                    )
                if str(row["source_adapter_version"]) != PERFORMANCE_ADAPTER_VERSION:
                    raise PerformanceReplayError("run source adapter version is unsupported")

            if v2_requested:
                v2_placeholders = ", ".join("?" for _ in v2_requested)
                for column in (
                    "source_bundle_receipt_id",
                    "persistence_contract_version",
                    "persistence_policy_id",
                    "source_registry_id",
                    "source_contract_id",
                    "content_hash",
                ):
                    _require_max_blob_length(
                        connection,
                        table="performance_analysis_run_contracts_v2",
                        column=column,
                        where=f"run_id IN ({v2_placeholders})",
                        parameters=v2_requested,
                        maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                    )
                v2_contract_rows = _bounded_rows(
                    connection,
                    f"SELECT * FROM performance_analysis_run_contracts_v2 "
                    f"WHERE run_id IN ({v2_placeholders}) ORDER BY run_id LIMIT ?",
                    v2_requested,
                    maximum=len(v2_requested),
                    label="v2 run contracts",
                )
                if (
                    {str(row["run_id"]) for row in v2_contract_rows}
                    != set(v2_requested)
                    or len(v2_contract_rows) != len(v2_requested)
                ):
                    raise PerformanceReplayError(
                        "not every v2 run has one persistence contract"
                    )
                for row in v2_contract_rows:
                    _verify_row_hash(row, table="performance v2 run contract")
                receipt_ids = tuple(
                    sorted(
                        {
                            str(row["source_bundle_receipt_id"])
                            for row in v2_contract_rows
                        }
                    )
                )
                receipt_placeholders = ", ".join("?" for _ in receipt_ids)
                for column in (
                    "receipt_id",
                    "bundle_id",
                    "persistence_policy_id",
                    "registry_id",
                    "contract_id",
                    "json_parser_version",
                    "pgn_parser_version",
                    "trust_contract_version",
                    "assessor_version",
                    "source_replay_strategy",
                    "source_scope",
                    "source_adapter_version",
                    "content_hash",
                ):
                    _require_max_blob_length(
                        connection,
                        table="performance_source_bundle_receipts_v2",
                        column=column,
                        where=f"receipt_id IN ({receipt_placeholders})",
                        parameters=receipt_ids,
                        maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                    )
                v2_receipt_rows = _bounded_rows(
                    connection,
                    f"SELECT * FROM performance_source_bundle_receipts_v2 "
                    f"WHERE receipt_id IN ({receipt_placeholders}) "
                    f"ORDER BY receipt_id LIMIT ?",
                    receipt_ids,
                    maximum=len(receipt_ids),
                    label="v2 source receipts",
                )
                if {
                    str(row["receipt_id"]) for row in v2_receipt_rows
                } != set(receipt_ids):
                    raise PerformanceReplayError("a v2 source receipt is missing")
                for row in v2_receipt_rows:
                    _verify_row_hash(row, table="performance v2 source receipt")
                for column in (
                    "source_game_id",
                    "canonical_game_url",
                    "start_time_utc",
                    "end_time_utc",
                    "reason_code",
                    "content_hash",
                ):
                    _require_max_blob_length(
                        connection,
                        table="performance_source_exclusions_v2",
                        column=column,
                        where=f"receipt_id IN ({receipt_placeholders})",
                        parameters=receipt_ids,
                        maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                    )
                exclusion_rows = _bounded_rows(
                    connection,
                    f"SELECT * FROM performance_source_exclusions_v2 "
                    f"WHERE receipt_id IN ({receipt_placeholders}) "
                    f"ORDER BY receipt_id, source_game_id LIMIT ?",
                    receipt_ids,
                    maximum=MAX_REPLAY_GAMES,
                    label="v2 source exclusions",
                )
                for row in exclusion_rows:
                    _verify_row_hash(row, table="performance v2 source exclusion")

            config_ids = tuple(sorted({str(row["config_id"]) for row in run_rows}))
            config_placeholders = ", ".join("?" for _ in config_ids)
            for column in (
                "contract_version",
                "adapter_version",
                "engine_name",
                "engine_author",
                "engine_binary_sha256",
                "engine_resolved_path",
                "wdl_loss_thresholds_json",
                "content_hash",
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_engine_configs_v1",
                    column=column,
                    where=f"config_id IN ({config_placeholders})",
                    parameters=config_ids,
                    maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                )
            config_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_engine_configs_v1 "
                f"WHERE config_id IN ({config_placeholders}) ORDER BY config_id LIMIT ?",
                config_ids,
                maximum=len(config_ids),
                label="engine configs",
            )
            engines = {
                str(row["config_id"]): _engine_from_row(row) for row in config_rows
            }
            if set(engines) != set(config_ids):
                raise PerformanceReplayError("a selected run engine config is missing")

            acquisition_ids = tuple(
                sorted(
                    {
                        str(row[column])
                        for row in run_rows
                        for column in ("json_acquisition_id", "pgn_acquisition_id")
                    }
                )
            )
            acquisition_placeholders = ", ".join("?" for _ in acquisition_ids)
            _require_max_blob_length(
                connection,
                table="source_observations_v2",
                column="retrieved_at_utc",
                where=f"acquisition_id IN ({acquisition_placeholders})",
                parameters=acquisition_ids,
                maximum=MAX_REPLAY_SMALL_CELL_BYTES,
            )
            observation_rows = _bounded_rows(
                connection,
                f"SELECT acquisition_id, retrieved_at_utc FROM source_observations_v2 "
                f"WHERE acquisition_id IN ({acquisition_placeholders}) "
                f"ORDER BY acquisition_id LIMIT ?",
                acquisition_ids,
                maximum=len(acquisition_ids),
                label="source observations",
            )
            retrievals = {
                str(row["acquisition_id"]): parse_utc_text(
                    str(row["retrieved_at_utc"]), "retrieved_at_utc"
                )
                for row in observation_rows
            }
            if set(retrievals) != set(acquisition_ids):
                raise PerformanceReplayError("a selected run source observation is missing")

            for column, maximum in (
                ("moves_json", MAX_REPLAY_SMALL_CELL_BYTES),
                ("canonical_game_url", MAX_REPLAY_SMALL_CELL_BYTES),
                ("white_username", MAX_REPLAY_SMALL_CELL_BYTES),
                ("black_username", MAX_REPLAY_SMALL_CELL_BYTES),
                ("source_game_fingerprint", MAX_REPLAY_SMALL_CELL_BYTES),
                ("start_time_utc", MAX_REPLAY_SMALL_CELL_BYTES),
                ("end_time_utc", MAX_REPLAY_SMALL_CELL_BYTES),
                ("ratings_available_at_utc", MAX_REPLAY_SMALL_CELL_BYTES),
                ("start_time_source", MAX_REPLAY_SMALL_CELL_BYTES),
                ("rules", MAX_REPLAY_SMALL_CELL_BYTES),
                ("time_class", MAX_REPLAY_SMALL_CELL_BYTES),
                ("time_control", MAX_REPLAY_SMALL_CELL_BYTES),
                ("result", MAX_REPLAY_SMALL_CELL_BYTES),
                ("requested_player_color", MAX_REPLAY_SMALL_CELL_BYTES),
                ("content_hash", MAX_REPLAY_SMALL_CELL_BYTES),
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_games_v1",
                    column=column,
                    where=f"run_id IN ({placeholders})",
                    parameters=requested,
                    maximum=maximum,
                )
            for column, maximum in (
                ("fen", 512),
                ("pv_uci", MAX_REPLAY_PV_CELL_BYTES),
                ("side_to_move", MAX_REPLAY_SMALL_CELL_BYTES),
                ("score_kind", MAX_REPLAY_SMALL_CELL_BYTES),
                ("best_move_uci", MAX_REPLAY_SMALL_CELL_BYTES),
                ("content_hash", MAX_REPLAY_SMALL_CELL_BYTES),
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_positions_v1",
                    column=column,
                    where=f"run_id IN ({placeholders})",
                    parameters=requested,
                    maximum=maximum,
                )
            for column in (
                "player_color",
                "player_username",
                "opponent_username",
                "wdl_loss_threshold_counts_json",
                "content_hash",
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_player_game_aggregates_v1",
                    column=column,
                    where=f"run_id IN ({placeholders})",
                    parameters=requested,
                    maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                )
            for column in (
                "played_move_uci",
                "mover",
                "content_hash",
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_move_transitions_v1",
                    column=column,
                    where=f"run_id IN ({placeholders})",
                    parameters=requested,
                    maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                )
            for column in (
                "config_id",
                "bundle_id",
                "source_game_id",
                "content_hash",
            ):
                _require_max_blob_length(
                    connection,
                    table="performance_completed_games_v1",
                    column=column,
                    where=f"run_id IN ({placeholders})",
                    parameters=requested,
                    maximum=MAX_REPLAY_SMALL_CELL_BYTES,
                )

            game_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_games_v1 "
                f"WHERE run_id IN ({placeholders}) "
                f"ORDER BY run_id, start_time_utc, end_time_utc, source_game_id LIMIT ?",
                requested,
                maximum=bounds.max_games,
                label="games",
            )
            position_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_positions_v1 "
                f"WHERE run_id IN ({placeholders}) "
                f"ORDER BY run_id, source_game_id, position_index LIMIT ?",
                requested,
                maximum=bounds.max_positions,
                label="positions",
            )
            transition_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_move_transitions_v1 "
                f"WHERE run_id IN ({placeholders}) "
                f"ORDER BY run_id, source_game_id, ply LIMIT ?",
                requested,
                maximum=bounds.max_transitions,
                label="transitions",
            )
            summary_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_player_game_aggregates_v1 "
                f"WHERE run_id IN ({placeholders}) "
                f"ORDER BY run_id, source_game_id, "
                f"CASE player_color WHEN 'white' THEN 0 ELSE 1 END LIMIT ?",
                requested,
                maximum=min(bounds.max_games * 2, MAX_REPLAY_SUMMARIES),
                label="player summaries",
            )
            completion_rows = _bounded_rows(
                connection,
                f"SELECT * FROM performance_completed_games_v1 "
                f"WHERE run_id IN ({placeholders}) "
                f"ORDER BY run_id, source_game_id LIMIT ?",
                requested,
                maximum=bounds.max_games,
                label="completion rows",
            )

            games_by_run: dict[str, list[sqlite3.Row]] = {}
            for row in game_rows:
                games_by_run.setdefault(str(row["run_id"]), []).append(row)
            positions_by_game = _group(position_rows)
            transitions_by_game = _group(transition_rows)
            summaries_by_game = _group(summary_rows)
            completions_by_game = _group(completion_rows)

            output_by_run: dict[str, PersistedPerformanceRun] = {}
            v2_source_cache: dict[
                tuple[str, ...],
                _CachedV2SourceReplay,
            ] = {}
            for run_id, run in run_by_id.items():
                engine = engines[str(run["config_id"])]
                analyses: list[PerformanceGameAnalysis] = []
                run_game_rows = games_by_run.get(run_id, [])
                if len(run_game_rows) != int(run["game_count"]):
                    raise PerformanceReplayError("run game_count disagrees with game rows")
                for game_row in run_game_rows:
                    game = _game_from_row(game_row, run=run, retrievals=retrievals)
                    key = (run_id, game.source_game_id)
                    raw_positions = positions_by_game.pop(key, [])
                    raw_transitions = transitions_by_game.pop(key, [])
                    raw_summaries = summaries_by_game.pop(key, [])
                    raw_completions = completions_by_game.pop(key, [])
                    positions = tuple(_position_from_row(row) for row in raw_positions)
                    transitions = tuple(
                        _transition_from_row(row) for row in raw_transitions
                    )
                    summaries = tuple(_summary_from_row(row) for row in raw_summaries)
                    if len(raw_completions) != 1:
                        raise PerformanceReplayError(
                            "performance game does not have one completion row"
                        )
                    completion = raw_completions[0]
                    _verify_row_hash(completion, table="performance completion")
                    if (
                        str(completion["config_id"]) != engine.config_id
                        or str(completion["bundle_id"]) != str(run["bundle_id"])
                        or str(completion["run_id"]) != run_id
                        or str(completion["source_game_id"]) != game.source_game_id
                    ):
                        raise PerformanceReplayError(
                            "performance completion lineage is inconsistent"
                        )
                    try:
                        analysis = PerformanceGameAnalysis(
                            game=game,
                            positions=positions,
                            transitions=transitions,
                            player_summaries=summaries,
                        )
                        deterministic = derive_performance_game(
                            game,
                            positions,
                            thresholds=engine.wdl_loss_thresholds,
                            winning_expectation_millionths=(
                                engine.winning_expectation_millionths
                            ),
                        )
                    except (TypeError, ValueError) as exc:
                        raise PerformanceReplayError(
                            "performance game analysis is internally invalid"
                        ) from exc
                    if deterministic != analysis:
                        raise PerformanceReplayError(
                            "stored transitions or summaries are not deterministic"
                        )
                    if len(summaries) != 2 or any(
                        len(item.wdl_loss_threshold_counts)
                        != len(engine.wdl_loss_thresholds)
                        for item in summaries
                    ):
                        raise PerformanceReplayError(
                            "summary threshold vectors disagree with the engine config"
                        )
                    analyses.append(analysis)

                if sum(len(item.positions) for item in analyses) != int(
                    run["position_count"]
                ):
                    raise PerformanceReplayError(
                        "run position_count disagrees with position rows"
                    )
                if sum(len(item.transitions) for item in analyses) != int(
                    run["transition_count"]
                ):
                    raise PerformanceReplayError(
                        "run transition_count disagrees with transition rows"
                    )
                source_receipt = None
                if performance_run_version(run_id) == 2:
                    source_key = _v2_source_cache_key(run)
                    cached_source = v2_source_cache.get(source_key)
                    if cached_source is None:
                        cached_source = _read_v2_source_for_cache(
                            resolved_database_path,
                            run,
                        )
                        v2_source_cache[source_key] = cached_source
                    else:
                        _require_cached_v2_source_current(
                            resolved_database_path,
                            cached_source,
                        )
                    source_receipt = _verify_v2_source_slice(
                        connection,
                        resolved_database_path,
                        run=run,
                        engine=engine,
                        analyses=tuple(analyses),
                        source=cached_source.source,
                    )
                try:
                    reconstructed = PersistedPerformanceRun(
                        run_id=run_id,
                        bundle_id=str(run["bundle_id"]),
                        username=str(run["username"]),
                        json_acquisition_id=str(run["json_acquisition_id"]),
                        pgn_acquisition_id=str(run["pgn_acquisition_id"]),
                        json_parser_version=str(run["json_parser_version"]),
                        pgn_parser_version=str(run["pgn_parser_version"]),
                        requested_game_offset=int(run["requested_game_offset"]),
                        requested_max_games=int(run["requested_max_games"]),
                        recorded_at_utc=parse_utc_text(
                            str(run["recorded_at_utc"]), "recorded_at_utc"
                        ),
                        engine=engine,
                        games=tuple(analyses),
                        source_receipt=source_receipt,
                    )
                except (TypeError, ValueError) as exc:
                    if isinstance(exc, PerformanceReplayError):
                        raise
                    raise PerformanceReplayError(
                        "performance run metadata is invalid"
                    ) from exc
                if source_receipt is None:
                    _verify_strict_source_slice(
                        connection, resolved_database_path, run, reconstructed
                    )
                output_by_run[run_id] = reconstructed

            if (
                positions_by_game
                or transitions_by_game
                or summaries_by_game
                or completions_by_game
            ):
                raise PerformanceReplayError(
                    "selected child rows reference an unselected performance game"
                )
            for cached_source in v2_source_cache.values():
                _require_cached_v2_source_current(
                    resolved_database_path,
                    cached_source,
                )
            connection.rollback()
    except (LedgerNotFoundError, PerformanceReplayError):
        raise
    except sqlite3.Error as exc:
        raise PerformanceReplayError("performance evidence is not readable") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise PerformanceReplayError("performance evidence contains invalid values") from exc
    return tuple(output_by_run[run_id] for run_id in requested)


def performance_analysis_digest(analysis: PerformanceGameAnalysis) -> str:
    """Bind every persisted game/position/transition/summary value."""

    if not isinstance(analysis, PerformanceGameAnalysis):
        raise PerformanceReplayError("analysis must be PerformanceGameAnalysis")
    game = analysis.game
    return semantic_id(
        "performance-game-snapshot-v1",
        {
            "game": {
                "black_rating_postgame_observed": game.black_rating_postgame_observed,
                "black_username": game.black_username,
                "bundle_id": game.bundle_id,
                "canonical_game_url": game.canonical_game_url,
                "end_time_utc": game.end_time_utc.isoformat(),
                "fingerprint": performance_game_fingerprint(game),
                "json_acquisition_id": game.json_acquisition_id,
                "json_parser_version": game.json_parser_version,
                "json_source_retrieved_at_utc": (
                    game.json_source_retrieved_at_utc.isoformat()
                ),
                "moves": list(game.uci_game.moves),
                "pgn_acquisition_id": game.pgn_acquisition_id,
                "pgn_parser_version": game.pgn_parser_version,
                "pgn_source_retrieved_at_utc": (
                    game.pgn_source_retrieved_at_utc.isoformat()
                ),
                "player_color": game.player_color,
                "rated": game.rated,
                "result": game.result,
                "rules": game.rules,
                "source_game_id": game.source_game_id,
                "start_time_source": game.start_time_source,
                "start_time_utc": game.start_time_utc.isoformat(),
                "time_class": game.time_class,
                "time_control": game.time_control,
                "username": game.username,
                "white_rating_postgame_observed": game.white_rating_postgame_observed,
                "white_username": game.white_username,
            },
            "positions": [
                {
                    "best_move_uci": item.best_move_uci,
                    "centipawns_white": item.centipawns_white,
                    "depth": item.depth,
                    "fen": item.fen,
                    "mate_for_white": item.mate_for_white,
                    "nodes": item.nodes,
                    "position_index": item.position_index,
                    "pv_uci": item.pv_uci,
                    "score_kind": item.score_kind,
                    "selective_depth": item.selective_depth,
                    "side_to_move": item.side_to_move,
                    "source_game_id": item.source_game_id,
                    "terminal": item.terminal,
                    "wdl_white": list(item.wdl_white),
                }
                for item in analysis.positions
            ],
            "summaries": [
                {
                    "max_centipawn_loss": item.max_centipawn_loss,
                    "max_wdl_loss_millionths": item.max_wdl_loss_millionths,
                    "mean_centipawn_loss": item.mean_centipawn_loss,
                    "mean_wdl_loss_millionths": item.mean_wdl_loss_millionths,
                    "missed_forced_mates": item.missed_forced_mates,
                    "missed_winning_advantages": item.missed_winning_advantages,
                    "move_count": item.move_count,
                    "opponent_username": item.opponent_username,
                    "p90_wdl_loss_millionths": item.p90_wdl_loss_millionths,
                    "player_color": item.player_color,
                    "player_username": item.player_username,
                    "source_game_id": item.source_game_id,
                    "wdl_loss_threshold_counts": list(
                        item.wdl_loss_threshold_counts
                    ),
                }
                for item in analysis.player_summaries
            ],
            "transitions": [
                {
                    "centipawn_loss": item.centipawn_loss,
                    "expected_after_millionths": item.expected_after_millionths,
                    "expected_before_millionths": item.expected_before_millionths,
                    "missed_forced_mate": item.missed_forced_mate,
                    "missed_winning_advantage": item.missed_winning_advantage,
                    "mover": item.mover,
                    "played_move_uci": item.played_move_uci,
                    "ply": item.ply,
                    "source_game_id": item.source_game_id,
                    "wdl_loss_millionths": item.wdl_loss_millionths,
                }
                for item in analysis.transitions
            ],
        },
    )


__all__ = [
    "MAX_REPLAY_GAMES",
    "MAX_REPLAY_POSITIONS",
    "MAX_REPLAY_RUN_IDS",
    "MAX_REPLAY_TRANSITIONS",
    "PerformanceReplayBounds",
    "PerformanceReplayError",
    "PersistedPerformanceRun",
    "performance_analysis_digest",
    "performance_row_content_hash",
    "read_persisted_performance_runs",
]
