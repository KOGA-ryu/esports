"""Read-only join of persisted engine evidence into the local game explorer.

This module does not run an engine.  It reconstructs already-persisted
performance runs through the trusted replay reader, selects only games already
present in a player-game-explorer-v1 database, and writes a separate v2 display
cache.  Target games without persisted analysis remain explicitly uncovered.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Iterable

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.move_vocabulary import classify_severity
from probability_lab.performance import (
    PerformanceEngineContract,
    PerformanceGameAnalysis,
)
from probability_lab.performance_replay import (
    PerformanceReplayError,
    PerformanceReplayBounds,
    performance_analysis_digest,
    read_persisted_performance_runs,
)


ENGINE_EXPLORER_SCHEMA_VERSION = "chess-player-game-engine-explorer-sqlite-v2"
SOURCE_EXPLORER_SCHEMA_VERSION = "chess-player-game-explorer-sqlite-v1"
MAX_ENGINE_EXPLORER_DATABASE_BYTES = 512 * 1024 * 1024
MAX_ENGINE_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_ENGINE_RUNS = 384
MAX_ENGINE_RUNS_PER_STORE = 64
MAX_ENGINE_GAMES = 5_000
MAX_ENGINE_TRANSITIONS = 1_000_000
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^performance-analysis-run-v[12]:[0-9a-f]{64}$")


class PlayerGameEngineExplorerError(DomainValidationError):
    """The persisted-engine display join is malformed or contradictory."""


def _plain_text(value: str, label: str, maximum: int = 4_096) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > maximum
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise PlayerGameEngineExplorerError(f"{label} is invalid")
    return value


def _optional_score(value: int | None, label: str) -> int | None:
    if value is not None and (type(value) is not int or abs(value) > 1_000_000):
        raise PlayerGameEngineExplorerError(f"{label} is invalid")
    return value


@dataclass(frozen=True, slots=True)
class PlayerGameEngineLineage:
    source_game_id: str
    source_run_id: str
    cohort_player_id: str
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    analysis_recorded_at_utc: datetime
    performance_snapshot_id: str

    def __post_init__(self) -> None:
        if type(self.source_game_id) is not str or _GAME_ID_RE.fullmatch(self.source_game_id) is None:
            raise PlayerGameEngineExplorerError("engine lineage game ID is invalid")
        if type(self.source_run_id) is not str or _RUN_ID_RE.fullmatch(self.source_run_id) is None:
            raise PlayerGameEngineExplorerError("engine lineage run ID is invalid")
        for value, label in (
            (self.cohort_player_id, "engine lineage player"),
            (self.source_bundle_id, "engine lineage bundle"),
            (self.json_acquisition_id, "engine lineage JSON acquisition"),
            (self.pgn_acquisition_id, "engine lineage PGN acquisition"),
            (self.performance_snapshot_id, "engine lineage snapshot"),
        ):
            _plain_text(value, label)
        if self.analysis_recorded_at_utc.tzinfo is None:
            raise PlayerGameEngineExplorerError("engine lineage clock is not UTC-aware")


@dataclass(frozen=True, slots=True)
class PlayerGameEngineMove:
    source_game_id: str
    ply: int
    played_move_uci: str
    mover: str
    expected_before_millionths: int
    expected_after_millionths: int
    wdl_loss_millionths: int
    centipawn_loss: int | None
    missed_winning_advantage: bool
    missed_forced_mate: bool
    severity: str
    before_score_kind: str
    before_centipawns_white: int | None
    before_mate_for_white: int | None
    before_wdl_white: tuple[int, int, int]
    before_best_move_uci: str | None
    before_depth: int
    before_selective_depth: int
    before_nodes: int
    before_pv_uci: str
    after_score_kind: str
    after_centipawns_white: int | None
    after_mate_for_white: int | None
    after_wdl_white: tuple[int, int, int]

    def __post_init__(self) -> None:
        if type(self.source_game_id) is not str or _GAME_ID_RE.fullmatch(self.source_game_id) is None:
            raise PlayerGameEngineExplorerError("engine move game ID is invalid")
        if type(self.ply) is not int or not 1 <= self.ply <= 700:
            raise PlayerGameEngineExplorerError("engine move ply is invalid")
        _plain_text(self.played_move_uci, "engine played move", 5)
        if self.mover not in {"white", "black"}:
            raise PlayerGameEngineExplorerError("engine move mover is invalid")
        for value, label in (
            (self.expected_before_millionths, "expected before"),
            (self.expected_after_millionths, "expected after"),
            (self.wdl_loss_millionths, "WDL loss"),
        ):
            if type(value) is not int or not 0 <= value <= 1_000_000:
                raise PlayerGameEngineExplorerError(f"{label} is invalid")
        if self.wdl_loss_millionths != max(
            0, self.expected_before_millionths - self.expected_after_millionths
        ):
            raise PlayerGameEngineExplorerError("engine WDL loss is inconsistent")
        if self.centipawn_loss is not None and (
            type(self.centipawn_loss) is not int or self.centipawn_loss < 0
        ):
            raise PlayerGameEngineExplorerError("centipawn loss is invalid")
        if type(self.missed_winning_advantage) is not bool or type(self.missed_forced_mate) is not bool:
            raise PlayerGameEngineExplorerError("engine missed-opportunity flags are invalid")
        if self.severity not in {"none", "inaccuracy", "mistake", "severe"}:
            raise PlayerGameEngineExplorerError("engine severity is invalid")
        if self.before_score_kind not in {"cp", "mate"}:
            raise PlayerGameEngineExplorerError("pre-move score kind is invalid")
        if self.after_score_kind not in {"cp", "mate", "terminal_mate", "terminal_draw"}:
            raise PlayerGameEngineExplorerError("post-move score kind is invalid")
        _optional_score(self.before_centipawns_white, "pre-move centipawns")
        _optional_score(self.before_mate_for_white, "pre-move mate")
        _optional_score(self.after_centipawns_white, "post-move centipawns")
        _optional_score(self.after_mate_for_white, "post-move mate")
        for values, label in (
            (self.before_wdl_white, "pre-move WDL"),
            (self.after_wdl_white, "post-move WDL"),
        ):
            if (
                type(values) is not tuple
                or len(values) != 3
                or any(type(item) is not int or item < 0 for item in values)
                or sum(values) != 1_000
            ):
                raise PlayerGameEngineExplorerError(f"{label} is invalid")
        if self.before_best_move_uci is not None:
            _plain_text(self.before_best_move_uci, "engine best move", 5)
        for value, label in (
            (self.before_depth, "engine depth"),
            (self.before_selective_depth, "engine selective depth"),
            (self.before_nodes, "engine nodes"),
        ):
            if type(value) is not int or value < 1:
                raise PlayerGameEngineExplorerError(f"{label} is invalid")
        if type(self.before_pv_uci) is not str or len(self.before_pv_uci.encode("utf-8")) > 16_384:
            raise PlayerGameEngineExplorerError("engine PV is invalid")


@dataclass(frozen=True, slots=True)
class PlayerGameEngineGame:
    source_game_id: str
    evidence_id: str
    representative_run_id: str
    analysis_recorded_at_utc: datetime
    lineages: tuple[PlayerGameEngineLineage, ...]
    moves: tuple[PlayerGameEngineMove, ...]

    def __post_init__(self) -> None:
        if type(self.source_game_id) is not str or _GAME_ID_RE.fullmatch(self.source_game_id) is None:
            raise PlayerGameEngineExplorerError("engine game ID is invalid")
        _plain_text(self.evidence_id, "engine game evidence ID")
        if type(self.representative_run_id) is not str or _RUN_ID_RE.fullmatch(self.representative_run_id) is None:
            raise PlayerGameEngineExplorerError("representative run ID is invalid")
        if self.analysis_recorded_at_utc.tzinfo is None:
            raise PlayerGameEngineExplorerError("engine game clock is not UTC-aware")
        if not self.lineages or not self.moves:
            raise PlayerGameEngineExplorerError("engine game must retain lineages and moves")
        if any(type(item) is not PlayerGameEngineLineage for item in self.lineages) or any(
            type(item) is not PlayerGameEngineMove for item in self.moves
        ):
            raise PlayerGameEngineExplorerError("engine game nested type is invalid")
        if tuple(sorted(self.lineages, key=lambda item: (item.analysis_recorded_at_utc, item.source_run_id))) != self.lineages:
            raise PlayerGameEngineExplorerError("engine lineages are not canonical")
        if len({item.source_run_id for item in self.lineages}) != len(self.lineages):
            raise PlayerGameEngineExplorerError("engine lineages repeat a run")
        if any(item.source_game_id != self.source_game_id for item in self.lineages):
            raise PlayerGameEngineExplorerError("engine lineage belongs to another game")
        if self.representative_run_id != self.lineages[0].source_run_id or self.analysis_recorded_at_utc != self.lineages[0].analysis_recorded_at_utc:
            raise PlayerGameEngineExplorerError("engine representative is not deterministic")
        if any(item.source_game_id != self.source_game_id or item.ply != index + 1 for index, item in enumerate(self.moves)):
            raise PlayerGameEngineExplorerError("engine moves are not contiguous")


@dataclass(frozen=True, slots=True)
class PlayerGameEngineDataset:
    engine_manifest_id: str
    engine: PerformanceEngineContract
    target_game_count: int
    target_move_count: int
    analyzed_games: tuple[PlayerGameEngineGame, ...]
    evidence_fallback_store_count: int = 0
    schema_version: str = ENGINE_EXPLORER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _plain_text(self.engine_manifest_id, "engine manifest ID")
        if type(self.engine) is not PerformanceEngineContract:
            raise PlayerGameEngineExplorerError("engine contract has invalid type")
        if (
            self.schema_version != ENGINE_EXPLORER_SCHEMA_VERSION
            or type(self.target_game_count) is not int
            or not 1 <= self.target_game_count <= MAX_ENGINE_GAMES
            or type(self.target_move_count) is not int
            or not self.target_game_count <= self.target_move_count <= MAX_ENGINE_TRANSITIONS
            or not self.analyzed_games
            or type(self.evidence_fallback_store_count) is not int
            or not 0 <= self.evidence_fallback_store_count <= 384
            or len(self.analyzed_games) > self.target_game_count
            or any(type(item) is not PlayerGameEngineGame for item in self.analyzed_games)
            or tuple(sorted(self.analyzed_games, key=lambda item: item.source_game_id)) != self.analyzed_games
            or len({item.source_game_id for item in self.analyzed_games}) != len(self.analyzed_games)
        ):
            raise PlayerGameEngineExplorerError("engine explorer dataset is malformed")
        if sum(len(item.moves) for item in self.analyzed_games) > self.target_move_count:
            raise PlayerGameEngineExplorerError("engine moves exceed target moves")


@dataclass(frozen=True, slots=True)
class PlayerGameEngineExplorerWriteResult:
    output_path: Path
    byte_count: int
    sha256: str
    analyzed_game_count: int
    missing_game_count: int
    engine_move_count: int
    lineage_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.output_path, Path)
            or not self.output_path.is_absolute()
            or type(self.byte_count) is not int
            or self.byte_count < 1
            or type(self.sha256) is not str
            or _SHA256_RE.fullmatch(self.sha256) is None
            or any(type(value) is not int or value < 0 for value in (
                self.analyzed_game_count,
                self.missing_game_count,
                self.engine_move_count,
                self.lineage_count,
            ))
        ):
            raise PlayerGameEngineExplorerError("engine explorer write result is malformed")


def _direct_regular_path(value: Path, label: str) -> Path:
    if not isinstance(value, Path) or not value.is_absolute() or value.is_symlink():
        raise PlayerGameEngineExplorerError(f"{label} must be a direct absolute path")
    resolved = value.resolve(strict=True)
    if resolved != value or not value.is_file():
        raise PlayerGameEngineExplorerError(f"{label} must be a direct regular file")
    return resolved


def _direct_directory(value: Path, label: str) -> Path:
    if not isinstance(value, Path) or not value.is_absolute() or value.is_symlink():
        raise PlayerGameEngineExplorerError(f"{label} must be a direct absolute directory")
    resolved = value.resolve(strict=True)
    if resolved != value or not value.is_dir():
        raise PlayerGameEngineExplorerError(f"{label} must be a direct absolute directory")
    return resolved


def _resolve_engine_store_path(
    manifest_store_path: str,
    engine_store_directory: Path | None,
) -> Path:
    """Resolve one private store locator without changing manifest semantics."""

    if type(manifest_store_path) is not str:
        raise PlayerGameEngineExplorerError("engine manifest store path is malformed")
    declared = Path(manifest_store_path)
    if not declared.is_absolute() or not declared.name:
        raise PlayerGameEngineExplorerError("engine manifest store path is malformed")
    if engine_store_directory is None:
        return _direct_regular_path(declared, "engine store")
    directory = _direct_directory(
        engine_store_directory,
        "engine store directory",
    )
    return _direct_regular_path(directory / declared.name, "relocated engine store")


def _scalar(connection: sqlite3.Connection, sql: str) -> object:
    row = connection.execute(sql).fetchone()
    if row is None or len(row) != 1:
        raise PlayerGameEngineExplorerError("database scalar is unavailable")
    return row[0]


def _load_explorer_targets(path: Path) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    resolved = _direct_regular_path(path, "source explorer")
    uri = resolved.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if tables != {"games", "metadata", "moves", "player_games"}:
            raise PlayerGameEngineExplorerError("source explorer schema is unsupported")
        metadata_rows = list(connection.execute("SELECT key, value FROM metadata ORDER BY key"))
        metadata = {str(key): str(value) for key, value in metadata_rows}
        if len(metadata) != len(metadata_rows) or metadata.get("schema_version") != SOURCE_EXPLORER_SCHEMA_VERSION or metadata.get("engine_evidence_present") != "false":
            raise PlayerGameEngineExplorerError("source explorer metadata is unsupported")
        try:
            expected_games = int(metadata["game_count"])
            expected_moves = int(metadata["decision_count"])
        except (KeyError, ValueError) as exc:
            raise PlayerGameEngineExplorerError("source explorer counts are malformed") from exc
        if not 1 <= expected_games <= MAX_ENGINE_GAMES or not expected_games <= expected_moves <= MAX_ENGINE_TRANSITIONS:
            raise PlayerGameEngineExplorerError("source explorer counts exceed bounds")
        rows = list(
            connection.execute(
                "SELECT source_game_id, ply, played_move_uci FROM moves ORDER BY source_game_id, ply"
            )
        )
        if len(rows) != expected_moves or int(_scalar(connection, "SELECT COUNT(*) FROM games")) != expected_games:
            raise PlayerGameEngineExplorerError("source explorer counts do not conserve")
        moves_by_game: dict[str, list[str]] = {}
        for source_game_id, ply, played_move_uci in rows:
            game_id = str(source_game_id)
            values = moves_by_game.setdefault(game_id, [])
            if int(ply) != len(values) + 1:
                raise PlayerGameEngineExplorerError("source explorer moves are not contiguous")
            values.append(str(played_move_uci))
        if len(moves_by_game) != expected_games or any(_GAME_ID_RE.fullmatch(value) is None for value in moves_by_game):
            raise PlayerGameEngineExplorerError("source explorer target set is malformed")
        return {key: tuple(value) for key, value in moves_by_game.items()}, metadata


def _load_manifest(path: Path) -> dict[str, object]:
    resolved = _direct_regular_path(path, "engine manifest")
    size = resolved.stat().st_size
    if not 1 <= size <= MAX_ENGINE_MANIFEST_BYTES:
        raise PlayerGameEngineExplorerError("engine manifest exceeds its size bound")
    try:
        value = json.loads(resolved.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PlayerGameEngineExplorerError("engine manifest is not valid JSON") from exc
    if type(value) is not dict or value.get("schema_version") != "chess-cohort-analysis-manifest-v1":
        raise PlayerGameEngineExplorerError("engine manifest schema is unsupported")
    if type(value.get("manifest_id")) is not str or type(value.get("engine")) is not dict or type(value.get("players")) is not list:
        raise PlayerGameEngineExplorerError("engine manifest authority is malformed")
    _plain_text(str(value["manifest_id"]), "engine manifest ID")
    if not 1 <= len(value["players"]) <= 384:
        raise PlayerGameEngineExplorerError("engine manifest player count is out of bounds")
    return value


def _run_ids(database_path: Path) -> tuple[str, ...]:
    resolved = _direct_regular_path(database_path, "engine store")
    uri = resolved.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "performance_analysis_runs_v1" not in tables:
            return ()
        rows = tuple(
            str(row[0])
            for row in connection.execute(
                "SELECT run_id FROM performance_analysis_runs_v1 ORDER BY run_id LIMIT ?",
                (MAX_ENGINE_RUNS_PER_STORE + 1,),
            )
        )
    if len(rows) > MAX_ENGINE_RUNS_PER_STORE or len(set(rows)) != len(rows) or any(_RUN_ID_RE.fullmatch(value) is None for value in rows):
        raise PlayerGameEngineExplorerError("engine store run catalog is malformed")
    return rows


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _byte_identical_fallback_store(
    primary: Path,
    fallback_directory: Path | None,
    run_ids: tuple[str, ...],
) -> Path:
    if fallback_directory is None:
        raise PlayerGameEngineExplorerError(
            "persisted run replay requires its missing raw evidence"
        )
    if (
        not isinstance(fallback_directory, Path)
        or not fallback_directory.is_absolute()
        or fallback_directory.is_symlink()
        or fallback_directory.resolve(strict=True) != fallback_directory
        or not fallback_directory.is_dir()
    ):
        raise PlayerGameEngineExplorerError(
            "engine evidence fallback directory must be direct and absolute"
        )
    candidate = fallback_directory / primary.name
    resolved_candidate = _direct_regular_path(candidate, "engine evidence fallback store")
    primary_stat = primary.stat()
    candidate_stat = resolved_candidate.stat()
    if (
        primary_stat.st_size != candidate_stat.st_size
        or _file_sha256(primary) != _file_sha256(resolved_candidate)
        or _run_ids(resolved_candidate) != run_ids
    ):
        raise PlayerGameEngineExplorerError(
            "engine evidence fallback store is not byte-identical"
        )
    return resolved_candidate


def _engine_manifest_contract(value: dict[str, object]) -> tuple[str, dict[str, object]]:
    engine = value["engine"]
    assert type(engine) is dict
    required = {
        "adapter_version", "config_id", "contract_version", "engine_author",
        "engine_binary_sha256", "engine_name", "engine_resolved_path",
        "hash_mebibytes", "node_limit", "threads", "timeout_seconds",
        "wdl_loss_thresholds", "winning_expectation_millionths",
    }
    if set(engine) != required or type(engine.get("config_id")) is not str:
        raise PlayerGameEngineExplorerError("engine manifest contract is malformed")
    return str(engine["config_id"]), engine


def _neutral_payload(analysis: PerformanceGameAnalysis) -> dict[str, object]:
    game = analysis.game
    return {
        "game": {
            "black_rating_postgame_observed": game.black_rating_postgame_observed,
            "black_username": game.black_username.casefold(),
            "canonical_game_url": game.canonical_game_url,
            "end_time_utc": utc_text(game.end_time_utc),
            "moves": list(game.uci_game.moves),
            "rated": game.rated,
            "result": game.result,
            "rules": game.rules,
            "source_game_id": game.source_game_id,
            "start_time_utc": utc_text(game.start_time_utc),
            "time_class": game.time_class,
            "time_control": game.time_control,
            "white_rating_postgame_observed": game.white_rating_postgame_observed,
            "white_username": game.white_username.casefold(),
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
                "terminal": item.terminal,
                "wdl_white": list(item.wdl_white),
            }
            for item in analysis.positions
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
                "wdl_loss_millionths": item.wdl_loss_millionths,
            }
            for item in analysis.transitions
        ],
    }


def _engine_moves(analysis: PerformanceGameAnalysis) -> tuple[PlayerGameEngineMove, ...]:
    output: list[PlayerGameEngineMove] = []
    for index, transition in enumerate(analysis.transitions):
        before = analysis.positions[index]
        after = analysis.positions[index + 1]
        output.append(PlayerGameEngineMove(
            source_game_id=analysis.game.source_game_id,
            ply=transition.ply,
            played_move_uci=transition.played_move_uci,
            mover=transition.mover,
            expected_before_millionths=transition.expected_before_millionths,
            expected_after_millionths=transition.expected_after_millionths,
            wdl_loss_millionths=transition.wdl_loss_millionths,
            centipawn_loss=transition.centipawn_loss,
            missed_winning_advantage=transition.missed_winning_advantage,
            missed_forced_mate=transition.missed_forced_mate,
            severity=classify_severity(transition.wdl_loss_millionths).value,
            before_score_kind=before.score_kind,
            before_centipawns_white=before.centipawns_white,
            before_mate_for_white=before.mate_for_white,
            before_wdl_white=before.wdl_white,
            before_best_move_uci=before.best_move_uci,
            before_depth=before.depth,
            before_selective_depth=before.selective_depth,
            before_nodes=before.nodes,
            before_pv_uci=before.pv_uci,
            after_score_kind=after.score_kind,
            after_centipawns_white=after.centipawns_white,
            after_mate_for_white=after.mate_for_white,
            after_wdl_white=after.wdl_white,
        ))
    return tuple(output)


def build_player_game_engine_dataset(
    explorer_path: Path,
    engine_manifest_path: Path,
    *,
    evidence_fallback_directory: Path | None = None,
    engine_store_directory: Path | None = None,
) -> PlayerGameEngineDataset:
    """Freshly reconstruct persisted runs and join only exact explorer targets.

    ``engine_store_directory`` is a private cross-host locator override.  It
    resolves each declared store by its exact basename while the manifest ID,
    engine contract, run lineage, and replayed evidence remain unchanged.
    """

    targets, metadata = _load_explorer_targets(explorer_path)
    manifest = _load_manifest(engine_manifest_path)
    manifest_config_id, manifest_engine = _engine_manifest_contract(manifest)
    candidates: dict[str, tuple[str, PerformanceGameAnalysis]] = {}
    lineages: dict[str, list[PlayerGameEngineLineage]] = {}
    engine_contract: PerformanceEngineContract | None = None
    total_runs = 0
    fallback_store_count = 0
    players = manifest["players"]
    assert type(players) is list
    resolved_store_paths: set[Path] = set()
    for player in players:
        if type(player) is not dict or type(player.get("username")) is not str or type(player.get("store_path")) is not str:
            raise PlayerGameEngineExplorerError("engine manifest player entry is malformed")
        username = _plain_text(str(player["username"]), "cohort player").casefold()
        store_path = _resolve_engine_store_path(
            player["store_path"],
            engine_store_directory,
        )
        if store_path in resolved_store_paths:
            raise PlayerGameEngineExplorerError(
                "engine manifest players resolve to the same store"
            )
        resolved_store_paths.add(store_path)
        run_ids = _run_ids(store_path)
        total_runs += len(run_ids)
        if total_runs > MAX_ENGINE_RUNS:
            raise PlayerGameEngineExplorerError("engine run count exceeds its bound")
        if not run_ids:
            continue
        replay_bounds = PerformanceReplayBounds(
            max_games=3_200,
            max_positions=500_000,
            max_transitions=500_000,
        )
        try:
            runs = read_persisted_performance_runs(
                store_path,
                run_ids=run_ids,
                bounds=replay_bounds,
            )
        except PerformanceReplayError:
            fallback_store = _byte_identical_fallback_store(
                store_path,
                evidence_fallback_directory,
                run_ids,
            )
            runs = read_persisted_performance_runs(
                fallback_store,
                run_ids=run_ids,
                bounds=replay_bounds,
            )
            fallback_store_count += 1
        for run in runs:
            if run.username.casefold() != username or run.engine.config_id != manifest_config_id:
                raise PlayerGameEngineExplorerError("persisted run disagrees with engine manifest")
            if engine_contract is None:
                engine_contract = run.engine
            elif run.engine != engine_contract:
                raise PlayerGameEngineExplorerError("persisted runs use multiple engine contracts")
            for analysis in run.games:
                game_id = analysis.game.source_game_id
                if game_id not in targets:
                    continue
                if tuple(analysis.game.uci_game.moves) != targets[game_id]:
                    raise PlayerGameEngineExplorerError("engine and explorer move lists disagree")
                evidence_id = semantic_id("player-game-engine-view-v1", _neutral_payload(analysis))
                existing = candidates.get(game_id)
                if existing is not None and existing[0] != evidence_id:
                    raise PlayerGameEngineExplorerError("duplicate engine lineages disagree")
                candidates.setdefault(game_id, (evidence_id, analysis))
                lineages.setdefault(game_id, []).append(PlayerGameEngineLineage(
                    source_game_id=game_id,
                    source_run_id=run.run_id,
                    cohort_player_id=username,
                    source_bundle_id=run.bundle_id,
                    json_acquisition_id=run.json_acquisition_id,
                    pgn_acquisition_id=run.pgn_acquisition_id,
                    analysis_recorded_at_utc=run.recorded_at_utc,
                    performance_snapshot_id=performance_analysis_digest(analysis),
                ))
    if engine_contract is None or not candidates:
        raise PlayerGameEngineExplorerError("engine manifest contains no analyzed explorer targets")
    if engine_contract.config_id != manifest_config_id:
        raise PlayerGameEngineExplorerError("engine configuration identity disagrees")
    for key, expected in (
        ("engine_name", engine_contract.engine_name),
        ("engine_author", engine_contract.engine_author),
        ("engine_binary_sha256", engine_contract.engine_binary_sha256),
        ("adapter_version", engine_contract.adapter_version),
        ("node_limit", engine_contract.node_limit),
        ("hash_mebibytes", engine_contract.hash_mebibytes),
        ("threads", engine_contract.threads),
        ("winning_expectation_millionths", engine_contract.winning_expectation_millionths),
    ):
        if manifest_engine.get(key) != expected:
            raise PlayerGameEngineExplorerError("engine contract details disagree with manifest")
    if tuple(manifest_engine.get("wdl_loss_thresholds", ())) != engine_contract.wdl_loss_thresholds:
        raise PlayerGameEngineExplorerError("engine WDL thresholds disagree with manifest")

    analyzed: list[PlayerGameEngineGame] = []
    for game_id in sorted(candidates):
        evidence_id, analysis = candidates[game_id]
        retained = tuple(sorted(lineages[game_id], key=lambda item: (item.analysis_recorded_at_utc, item.source_run_id)))
        analyzed.append(PlayerGameEngineGame(
            source_game_id=game_id,
            evidence_id=evidence_id,
            representative_run_id=retained[0].source_run_id,
            analysis_recorded_at_utc=retained[0].analysis_recorded_at_utc,
            lineages=retained,
            moves=_engine_moves(analysis),
        ))
    return PlayerGameEngineDataset(
        engine_manifest_id=str(manifest["manifest_id"]),
        engine=engine_contract,
        target_game_count=int(metadata["game_count"]),
        target_move_count=int(metadata["decision_count"]),
        analyzed_games=tuple(analyzed),
        evidence_fallback_store_count=fallback_store_count,
    )


_ENGINE_SCHEMA = """
CREATE TABLE engine_games (
    source_game_id TEXT PRIMARY KEY REFERENCES games(source_game_id),
    evidence_id TEXT NOT NULL UNIQUE,
    representative_run_id TEXT NOT NULL,
    analysis_recorded_at_utc TEXT NOT NULL,
    lineage_count INTEGER NOT NULL CHECK (lineage_count >= 1)
) WITHOUT ROWID;
CREATE TABLE engine_game_lineages (
    source_game_id TEXT NOT NULL REFERENCES engine_games(source_game_id),
    source_run_id TEXT NOT NULL,
    cohort_player_id TEXT NOT NULL,
    source_bundle_id TEXT NOT NULL,
    json_acquisition_id TEXT NOT NULL,
    pgn_acquisition_id TEXT NOT NULL,
    analysis_recorded_at_utc TEXT NOT NULL,
    performance_snapshot_id TEXT NOT NULL,
    PRIMARY KEY (source_game_id, source_run_id)
) WITHOUT ROWID;
CREATE TABLE engine_moves (
    source_game_id TEXT NOT NULL REFERENCES engine_games(source_game_id),
    ply INTEGER NOT NULL,
    played_move_uci TEXT NOT NULL,
    mover TEXT NOT NULL CHECK (mover IN ('white', 'black')),
    expected_before_millionths INTEGER NOT NULL CHECK (expected_before_millionths BETWEEN 0 AND 1000000),
    expected_after_millionths INTEGER NOT NULL CHECK (expected_after_millionths BETWEEN 0 AND 1000000),
    wdl_loss_millionths INTEGER NOT NULL CHECK (wdl_loss_millionths BETWEEN 0 AND 1000000),
    centipawn_loss INTEGER,
    missed_winning_advantage INTEGER NOT NULL CHECK (missed_winning_advantage IN (0, 1)),
    missed_forced_mate INTEGER NOT NULL CHECK (missed_forced_mate IN (0, 1)),
    severity TEXT NOT NULL CHECK (severity IN ('none', 'inaccuracy', 'mistake', 'severe')),
    before_score_kind TEXT NOT NULL CHECK (before_score_kind IN ('cp', 'mate')),
    before_centipawns_white INTEGER,
    before_mate_for_white INTEGER,
    before_wdl_white_win INTEGER NOT NULL,
    before_wdl_white_draw INTEGER NOT NULL,
    before_wdl_white_loss INTEGER NOT NULL,
    before_best_move_uci TEXT,
    before_depth INTEGER NOT NULL CHECK (before_depth >= 1),
    before_selective_depth INTEGER NOT NULL CHECK (before_selective_depth >= 1),
    before_nodes INTEGER NOT NULL CHECK (before_nodes >= 1),
    before_pv_uci TEXT NOT NULL,
    after_score_kind TEXT NOT NULL CHECK (after_score_kind IN ('cp', 'mate', 'terminal_mate', 'terminal_draw')),
    after_centipawns_white INTEGER,
    after_mate_for_white INTEGER,
    after_wdl_white_win INTEGER NOT NULL,
    after_wdl_white_draw INTEGER NOT NULL,
    after_wdl_white_loss INTEGER NOT NULL,
    PRIMARY KEY (source_game_id, ply),
    CHECK (centipawn_loss IS NULL OR centipawn_loss >= 0),
    CHECK (before_wdl_white_win + before_wdl_white_draw + before_wdl_white_loss = 1000),
    CHECK (after_wdl_white_win + after_wdl_white_draw + after_wdl_white_loss = 1000)
) WITHOUT ROWID;
CREATE INDEX engine_moves_severity ON engine_moves(severity, source_game_id, ply);
"""


def _v2_metadata(source: dict[str, str], value: PlayerGameEngineDataset) -> tuple[tuple[str, str], ...]:
    analyzed = len(value.analyzed_games)
    engine_moves = sum(len(game.moves) for game in value.analyzed_games)
    lineages = sum(len(game.lineages) for game in value.analyzed_games)
    output = dict(source)
    output.update({
        "schema_version": value.schema_version,
        "engine_evidence_present": "complete" if analyzed == value.target_game_count else "partial",
        "engine_claim_boundary": "persisted-fixed-node-display-not-objective-truth",
        "engine_manifest_id": value.engine_manifest_id,
        "engine_config_id": value.engine.config_id,
        "engine_name": value.engine.engine_name,
        "engine_author": value.engine.engine_author,
        "engine_binary_sha256": value.engine.engine_binary_sha256,
        "engine_byte_identical_evidence_fallback_store_count": str(
            value.evidence_fallback_store_count
        ),
        "engine_adapter_version": value.engine.adapter_version,
        "engine_node_limit": str(value.engine.node_limit),
        "engine_hash_mebibytes": str(value.engine.hash_mebibytes),
        "engine_threads": str(value.engine.threads),
        "engine_wdl_loss_thresholds": ",".join(str(item) for item in value.engine.wdl_loss_thresholds),
        "engine_winning_expectation_millionths": str(value.engine.winning_expectation_millionths),
        "engine_analyzed_game_count": str(analyzed),
        "engine_unanalyzed_game_count": str(value.target_game_count - analyzed),
        "engine_target_coverage_ppm": str(analyzed * 1_000_000 // value.target_game_count),
        "engine_transition_count": str(engine_moves),
        "engine_lineage_count": str(lineages),
        "viewer_runs_engine_process": "false",
    })
    return tuple(sorted(output.items()))


def write_player_game_engine_explorer_database(
    source_explorer_path: Path,
    value: PlayerGameEngineDataset,
    output_path: Path,
) -> PlayerGameEngineExplorerWriteResult:
    """Create a separate mode-0600 v2 cache without overwriting either input."""

    if type(value) is not PlayerGameEngineDataset:
        raise PlayerGameEngineExplorerError("engine dataset has invalid type")
    value.__post_init__()
    source_resolved = _direct_regular_path(source_explorer_path, "source explorer")
    targets, source_metadata = _load_explorer_targets(source_resolved)
    if set(game.source_game_id for game in value.analyzed_games) - set(targets):
        raise PlayerGameEngineExplorerError("engine dataset contains a non-target game")
    for game in value.analyzed_games:
        if tuple(move.played_move_uci for move in game.moves) != targets[game.source_game_id]:
            raise PlayerGameEngineExplorerError("engine dataset moves disagree with explorer")
    if value.target_game_count != len(targets) or value.target_move_count != sum(len(item) for item in targets.values()):
        raise PlayerGameEngineExplorerError("engine dataset target counts disagree")
    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise PlayerGameEngineExplorerError("engine explorer output must be absolute")
    parent = output_path.parent.resolve(strict=True)
    if parent != output_path.parent or output_path.exists() or output_path.is_symlink():
        raise PlayerGameEngineExplorerError("engine explorer output must be a new direct path")

    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".staging", dir=parent
    )
    temporary_path = Path(temporary_text)
    os.close(descriptor)
    source_connection: sqlite3.Connection | None = None
    output_connection: sqlite3.Connection | None = None
    try:
        os.chmod(temporary_path, 0o600)
        source_connection = sqlite3.connect(
            source_resolved.as_uri() + "?mode=ro&immutable=1", uri=True
        )
        source_connection.execute("PRAGMA query_only = ON")
        output_connection = sqlite3.connect(
            f"file:{temporary_path}?mode=rw", uri=True, isolation_level=None
        )
        output_connection.execute("PRAGMA journal_mode = OFF")
        output_connection.execute("PRAGMA synchronous = OFF")
        source_connection.backup(output_connection)
        output_connection.execute("PRAGMA foreign_keys = ON")
        output_connection.executescript(_ENGINE_SCHEMA)
        output_connection.execute("BEGIN IMMEDIATE")
        output_connection.execute("DELETE FROM metadata")
        output_connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            _v2_metadata(source_metadata, value),
        )
        for game in value.analyzed_games:
            output_connection.execute(
                "INSERT INTO engine_games VALUES (?, ?, ?, ?, ?)",
                (
                    game.source_game_id,
                    game.evidence_id,
                    game.representative_run_id,
                    utc_text(game.analysis_recorded_at_utc),
                    len(game.lineages),
                ),
            )
            output_connection.executemany(
                "INSERT INTO engine_game_lineages VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        item.source_game_id,
                        item.source_run_id,
                        item.cohort_player_id,
                        item.source_bundle_id,
                        item.json_acquisition_id,
                        item.pgn_acquisition_id,
                        utc_text(item.analysis_recorded_at_utc),
                        item.performance_snapshot_id,
                    )
                    for item in game.lineages
                ),
            )
            output_connection.executemany(
                "INSERT INTO engine_moves VALUES ("
                + ",".join("?" for _ in range(28))
                + ")",
                (
                    (
                        item.source_game_id,
                        item.ply,
                        item.played_move_uci,
                        item.mover,
                        item.expected_before_millionths,
                        item.expected_after_millionths,
                        item.wdl_loss_millionths,
                        item.centipawn_loss,
                        int(item.missed_winning_advantage),
                        int(item.missed_forced_mate),
                        item.severity,
                        item.before_score_kind,
                        item.before_centipawns_white,
                        item.before_mate_for_white,
                        *item.before_wdl_white,
                        item.before_best_move_uci,
                        item.before_depth,
                        item.before_selective_depth,
                        item.before_nodes,
                        item.before_pv_uci,
                        item.after_score_kind,
                        item.after_centipawns_white,
                        item.after_mate_for_white,
                        *item.after_wdl_white,
                    )
                    for item in game.moves
                ),
            )
        output_connection.execute("COMMIT")
        if list(output_connection.execute("PRAGMA foreign_key_check")):
            raise PlayerGameEngineExplorerError("engine explorer foreign keys differ")
        if _scalar(output_connection, "PRAGMA integrity_check(1)") != "ok":
            raise PlayerGameEngineExplorerError("engine explorer integrity check failed")
        expected_moves = sum(len(game.moves) for game in value.analyzed_games)
        expected_lineages = sum(len(game.lineages) for game in value.analyzed_games)
        if (
            int(_scalar(output_connection, "SELECT COUNT(*) FROM engine_games")) != len(value.analyzed_games)
            or int(_scalar(output_connection, "SELECT COUNT(*) FROM engine_moves")) != expected_moves
            or int(_scalar(output_connection, "SELECT COUNT(*) FROM engine_game_lineages")) != expected_lineages
        ):
            raise PlayerGameEngineExplorerError("engine explorer rows do not conserve")
    except Exception:
        if output_connection is not None:
            try:
                output_connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise
    finally:
        if output_connection is not None:
            output_connection.close()
        if source_connection is not None:
            source_connection.close()

    try:
        size = temporary_path.stat().st_size
        if not 1 <= size <= MAX_ENGINE_EXPLORER_DATABASE_BYTES:
            raise PlayerGameEngineExplorerError("engine explorer exceeds its size bound")
        digest = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        os.link(temporary_path, output_path)
        os.chmod(output_path, 0o600)
        return PlayerGameEngineExplorerWriteResult(
            output_path=output_path,
            byte_count=size,
            sha256=digest,
            analyzed_game_count=len(value.analyzed_games),
            missing_game_count=value.target_game_count - len(value.analyzed_games),
            engine_move_count=sum(len(item.moves) for item in value.analyzed_games),
            lineage_count=sum(len(item.lineages) for item in value.analyzed_games),
        )
    except FileExistsError as exc:
        raise PlayerGameEngineExplorerError("engine explorer output already exists") from exc
    finally:
        temporary_path.unlink(missing_ok=True)


__all__ = [
    "ENGINE_EXPLORER_SCHEMA_VERSION",
    "PlayerGameEngineDataset",
    "PlayerGameEngineExplorerError",
    "PlayerGameEngineExplorerWriteResult",
    "PlayerGameEngineGame",
    "PlayerGameEngineLineage",
    "PlayerGameEngineMove",
    "build_player_game_engine_dataset",
    "write_player_game_engine_explorer_database",
]
