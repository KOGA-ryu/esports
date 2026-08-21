"""Manifest-driven automation for exact multi-player chess analysis.

The cohort boundary deliberately separates source resolution from execution.
Only a fully resolved, content-addressed manifest can reach Stockfish or any
derived-evidence writer.  Planning and status inspection are read-only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, closing
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
from typing import Final, Protocol

from probability_lab.analysis_pipeline import run_analysis_pipeline
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import ChessComRequest
from probability_lab.chesscom_inventory import (
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    resolve_chesscom_bundle_contract,
)
from probability_lab.descriptive_analysis import (
    DescriptiveAnalysisBounds,
    MAX_DESCRIPTIVE_GAMES,
    MAX_DESCRIPTIVE_GROUPS,
    MAX_DESCRIPTIVE_MOVES,
    MAX_DESCRIPTIVE_OPENING_ROWS,
    MAX_DESCRIPTIVE_POSITIONS,
    build_descriptive_report,
)
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text
from probability_lab.ledger import LedgerNotFoundError
from probability_lab.move_vocabulary import DEFAULT_MOVE_VOCABULARY
from probability_lab.opening_classification import (
    OpeningBook,
    load_bundled_lichess_openings,
)
from probability_lab.performance import (
    DEFAULT_WDL_LOSS_THRESHOLDS,
    DEFAULT_WINNING_EXPECTATION,
    MAX_PERFORMANCE_BATCH_GAMES,
    MAX_PERFORMANCE_BATCH_POSITIONS,
    CompleteStockfishPerformanceEngine,
    PerformanceEngineContract,
    PerformanceSourceSelector,
    ValidatedPerformanceGame,
    read_validated_performance_source_bundle,
)
from probability_lab.performance_evidence import (
    PerformanceDatasetSelection,
    PerformanceRecordResult,
    PerformanceSourceRecordResult,
    plan_performance_batch,
    read_performance_dataset_provenance,
    run_performance_batch,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_V1_NAMESPACE,
    performance_run_version,
)
from probability_lab.performance_replay import (
    MAX_REPLAY_GAMES,
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_TRANSITIONS,
    PerformanceReplayBounds,
)
from probability_lab.profile_adapter import (
    MAX_PROFILE_ADAPTER_MOVES,
    MAX_PROFILE_ADAPTER_POSITIONS,
    ProfileAdapterBounds,
    ProfileAdapterSelection,
)
from probability_lab.profile_evidence import (
    MAX_PROFILE_EVIDENCE_MAPPING_BYTES,
    PlayerProfileEvidenceArtifact,
    build_player_profile_evidence,
    render_player_profile_evidence_bytes,
)
from probability_lab.stockfish import StockfishConfig


COHORT_MANIFEST_VERSION: Final = "chess-cohort-analysis-manifest-v1"
COHORT_REPORT_VERSION: Final = "chess-cohort-analysis-report-v1"
MAX_COHORT_MANIFEST_BYTES: Final = 1024 * 1024
MAX_COHORT_PLAYERS: Final = 16
MAX_COHORT_MONTHS_PER_PLAYER: Final = 24
MAX_COHORT_TOTAL_GAMES: Final = 20_000
MAX_COHORT_TOTAL_POSITIONS: Final = 1_000_000
MAX_COHORT_RUNS_PER_PLAYER: Final = 64
MAX_COHORT_OUTPUT_BYTES: Final = 32 * 1024 * 1024
MAX_COHORT_PROFILE_OUTPUT_BYTES: Final = (
    MAX_PROFILE_EVIDENCE_MAPPING_BYTES + MAX_COHORT_MANIFEST_BYTES
)
MAX_COHORT_ENGINE_THRESHOLD_BYTES: Final = 64 * 1024

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_BUNDLE_RE = re.compile(r"^chesscom-month-bundle-v2:[0-9a-f]{64}$")
_SOURCE_RE = re.compile(r"^source-observation-v2:[0-9a-f]{64}$")
_VOCABULARY_RE = re.compile(r"^move-vocabulary-v1:[0-9a-f]{64}$")
_CORPUS_RE = re.compile(r"^opening-corpus-v1:[0-9a-f]{64}$")
_RESOLVED_SOURCE_RE = re.compile(
    r"^chess-cohort-resolved-sources-v1:[0-9a-f]{64}$"
)


class CohortError(DomainValidationError):
    """A cohort manifest or execution cannot be trusted."""


def _reject_constant(value: str) -> object:
    raise CohortError(f"non-finite JSON value is forbidden: {value}")


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, member in pairs:
        if key in value:
            raise CohortError(f"duplicate JSON key is forbidden: {key}")
        value[key] = member
    return value


def _exact_keys(
    value: object, expected: frozenset[str], field_name: str
) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise CohortError(f"{field_name} must contain exactly {sorted(expected)}")
    return value


def _text(value: object, field_name: str, *, maximum: int = 4096) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise CohortError(f"{field_name} must be nonempty canonical text")
    if len(value.encode("utf-8")) > maximum:
        raise CohortError(f"{field_name} exceeds its byte bound")
    return value


def _integer(
    value: object, field_name: str, *, minimum: int, maximum: int
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise CohortError(
            f"{field_name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _finite_number(
    value: object, field_name: str, *, minimum: float, maximum: float
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not minimum <= float(value) <= maximum
    ):
        raise CohortError(f"{field_name} is outside its finite bound")
    return float(value)


def _identity(
    value: object, pattern: re.Pattern[str], field_name: str
) -> str:
    result = _text(value, field_name, maximum=256)
    if pattern.fullmatch(result) is None:
        raise CohortError(f"{field_name} is malformed")
    return result


def _absolute_path(value: object, field_name: str) -> Path:
    text = _text(value, field_name, maximum=16 * 1024)
    path = Path(text)
    if not path.is_absolute() or Path(os.path.normpath(text)) != path:
        raise CohortError(f"{field_name} must be a normalized absolute path")
    return path


def _month_text(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


@dataclass(frozen=True, slots=True)
class CohortSource:
    year: int
    month: int
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_hash: str
    pgn_content_hash: str
    json_retrieved_at_utc: str
    pgn_retrieved_at_utc: str
    game_count: int

    def __post_init__(self) -> None:
        _integer(self.year, "source.year", minimum=2007, maximum=9999)
        _integer(self.month, "source.month", minimum=1, maximum=12)
        _identity(self.bundle_id, _BUNDLE_RE, "source.bundle_id")
        _identity(
            self.json_acquisition_id, _SOURCE_RE, "source.json_acquisition_id"
        )
        _identity(
            self.pgn_acquisition_id, _SOURCE_RE, "source.pgn_acquisition_id"
        )
        if self.json_acquisition_id == self.pgn_acquisition_id:
            raise CohortError("source acquisition identities must differ")
        _identity(self.json_content_hash, _HASH_RE, "source.json_content_hash")
        _identity(self.pgn_content_hash, _HASH_RE, "source.pgn_content_hash")
        for value, field_name in (
            (self.json_retrieved_at_utc, "source.json_retrieved_at_utc"),
            (self.pgn_retrieved_at_utc, "source.pgn_retrieved_at_utc"),
        ):
            text = _text(value, field_name)
            try:
                parsed = parse_utc_text(text, field_name)
            except DomainValidationError as exc:
                raise CohortError(f"{field_name} is invalid") from exc
            if utc_text(parsed) != text:
                raise CohortError(f"{field_name} must be canonical UTC")
        _integer(self.game_count, "source.game_count", minimum=1, maximum=10_000)

    @property
    def month_key(self) -> str:
        return _month_text(self.year, self.month)

    def identity_payload(self) -> dict[str, object]:
        return {
            "bundle_id": self.bundle_id,
            "game_count": self.game_count,
            "json_acquisition_id": self.json_acquisition_id,
            "json_content_hash": self.json_content_hash,
            "json_retrieved_at_utc": self.json_retrieved_at_utc,
            "month": self.month,
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_content_hash": self.pgn_content_hash,
            "pgn_retrieved_at_utc": self.pgn_retrieved_at_utc,
            "year": self.year,
        }


@dataclass(frozen=True, slots=True)
class CohortPlayer:
    username: str
    store_path: Path
    sources: tuple[CohortSource, ...]

    def __post_init__(self) -> None:
        try:
            canonical = ChessComRequest.archives(self.username).canonical_username
        except (DomainValidationError, TypeError) as exc:
            raise CohortError("player username is invalid") from exc
        if self.username != canonical:
            raise CohortError("player username must be canonical")
        if not isinstance(self.store_path, Path) or not self.store_path.is_absolute():
            raise CohortError("player store_path must be absolute")
        if not isinstance(self.sources, tuple) or not 1 <= len(
            self.sources
        ) <= MAX_COHORT_MONTHS_PER_PLAYER:
            raise CohortError("player sources exceed the month bound")
        if any(not isinstance(item, CohortSource) for item in self.sources):
            raise CohortError("player sources must be CohortSource records")
        expected = tuple(sorted(self.sources, key=lambda item: (item.year, item.month)))
        if self.sources != expected:
            raise CohortError("player sources must be chronologically sorted")
        months = tuple(item.month_key for item in self.sources)
        if len(set(months)) != len(months):
            raise CohortError("player sources repeat a logical month")
        if len({item.bundle_id for item in self.sources}) != len(self.sources):
            raise CohortError("player sources repeat a bundle")

    def identity_payload(self) -> dict[str, object]:
        return {
            "sources": [item.identity_payload() for item in self.sources],
            "store_path": str(self.store_path),
            "username": self.username,
        }


@dataclass(frozen=True, slots=True)
class CohortEngine:
    contract: PerformanceEngineContract
    timeout_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.contract, PerformanceEngineContract):
            raise CohortError("engine contract is invalid")
        threshold_bytes = canonical_json(
            list(self.contract.wdl_loss_thresholds)
        ).encode("utf-8")
        if len(threshold_bytes) > MAX_COHORT_ENGINE_THRESHOLD_BYTES:
            raise CohortError(
                "engine WDL thresholds exceed the 64 KiB storage-cell bound"
            )
        _finite_number(
            self.timeout_seconds,
            "engine.timeout_seconds",
            minimum=2.0,
            maximum=120.0,
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            **self.contract.identity_payload(),
            "config_id": self.contract.config_id,
            "timeout_seconds": self.timeout_seconds,
        }


@dataclass(frozen=True, slots=True)
class CohortAnalysis:
    batch_games: int
    max_total_games: int
    max_total_positions: int
    max_runs_per_player: int
    move_vocabulary_id: str
    opening_corpus_id: str
    minimum_group_games: int = 5
    minimum_group_moves: int = 20

    def __post_init__(self) -> None:
        _integer(
            self.batch_games,
            "analysis.batch_games",
            minimum=1,
            maximum=MAX_PERFORMANCE_BATCH_GAMES,
        )
        _integer(
            self.max_total_games,
            "analysis.max_total_games",
            minimum=1,
            maximum=MAX_COHORT_TOTAL_GAMES,
        )
        _integer(
            self.max_total_positions,
            "analysis.max_total_positions",
            minimum=2,
            maximum=MAX_COHORT_TOTAL_POSITIONS,
        )
        _integer(
            self.max_runs_per_player,
            "analysis.max_runs_per_player",
            minimum=1,
            maximum=MAX_COHORT_RUNS_PER_PLAYER,
        )
        _identity(
            self.move_vocabulary_id,
            _VOCABULARY_RE,
            "analysis.move_vocabulary_id",
        )
        _identity(
            self.opening_corpus_id,
            _CORPUS_RE,
            "analysis.opening_corpus_id",
        )
        _integer(
            self.minimum_group_games,
            "analysis.minimum_group_games",
            minimum=1,
            maximum=MAX_DESCRIPTIVE_GAMES,
        )
        _integer(
            self.minimum_group_moves,
            "analysis.minimum_group_moves",
            minimum=1,
            maximum=500_000,
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "batch_games": self.batch_games,
            "max_runs_per_player": self.max_runs_per_player,
            "max_total_games": self.max_total_games,
            "max_total_positions": self.max_total_positions,
            "minimum_group_games": self.minimum_group_games,
            "minimum_group_moves": self.minimum_group_moves,
            "move_vocabulary_id": self.move_vocabulary_id,
            "opening_corpus_id": self.opening_corpus_id,
        }


@dataclass(frozen=True, slots=True)
class CohortManifest:
    cohort_key: str
    resolved_source_id: str
    output_directory: Path
    engine: CohortEngine
    analysis: CohortAnalysis
    players: tuple[CohortPlayer, ...]
    schema_version: str = COHORT_MANIFEST_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != COHORT_MANIFEST_VERSION:
            raise CohortError("cohort manifest version is unsupported")
        _text(self.cohort_key, "cohort_key", maximum=128)
        if not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", self.cohort_key):
            raise CohortError("cohort_key must be a canonical lowercase token")
        _identity(
            self.resolved_source_id,
            _RESOLVED_SOURCE_RE,
            "resolved_source_id",
        )
        if (
            not isinstance(self.output_directory, Path)
            or not self.output_directory.is_absolute()
        ):
            raise CohortError("output_directory must be absolute")
        if not isinstance(self.engine, CohortEngine) or not isinstance(
            self.analysis, CohortAnalysis
        ):
            raise CohortError("cohort manifest configuration is invalid")
        if not isinstance(self.players, tuple) or not 1 <= len(
            self.players
        ) <= MAX_COHORT_PLAYERS:
            raise CohortError("cohort player count is outside the bound")
        if any(not isinstance(item, CohortPlayer) for item in self.players):
            raise CohortError("cohort players are invalid")
        if self.players != tuple(sorted(self.players, key=lambda item: item.username)):
            raise CohortError("cohort players must be sorted by username")
        if len({item.username for item in self.players}) != len(self.players):
            raise CohortError("cohort usernames must be unique")
        if len({item.store_path for item in self.players}) != len(self.players):
            raise CohortError("cohort player stores must be unique")
        declared_games = sum(
            source.game_count for player in self.players for source in player.sources
        )
        if declared_games > self.analysis.max_total_games:
            raise CohortError("manifest game total exceeds analysis.max_total_games")

    @property
    def manifest_id(self) -> str:
        return semantic_id("chess-cohort-manifest-v1", self.identity_payload())

    def identity_payload(self) -> dict[str, object]:
        return {
            "analysis": self.analysis.identity_payload(),
            "cohort_key": self.cohort_key,
            "engine": self.engine.identity_payload(),
            "output_directory": str(self.output_directory),
            "players": [item.identity_payload() for item in self.players],
            "resolved_source_id": self.resolved_source_id,
            "schema_version": self.schema_version,
        }

    def to_mapping(self) -> dict[str, object]:
        return {"manifest_id": self.manifest_id, **self.identity_payload()}


def _parse_source(value: object) -> CohortSource:
    row = _exact_keys(
        value,
        frozenset(
            {
                "bundle_id",
                "game_count",
                "json_acquisition_id",
                "json_content_hash",
                "json_retrieved_at_utc",
                "month",
                "pgn_acquisition_id",
                "pgn_content_hash",
                "pgn_retrieved_at_utc",
                "year",
            }
        ),
        "source",
    )
    return CohortSource(
        year=_integer(row["year"], "source.year", minimum=2007, maximum=9999),
        month=_integer(row["month"], "source.month", minimum=1, maximum=12),
        bundle_id=_identity(row["bundle_id"], _BUNDLE_RE, "source.bundle_id"),
        json_acquisition_id=_identity(
            row["json_acquisition_id"], _SOURCE_RE, "source.json_acquisition_id"
        ),
        pgn_acquisition_id=_identity(
            row["pgn_acquisition_id"], _SOURCE_RE, "source.pgn_acquisition_id"
        ),
        json_content_hash=_identity(
            row["json_content_hash"], _HASH_RE, "source.json_content_hash"
        ),
        pgn_content_hash=_identity(
            row["pgn_content_hash"], _HASH_RE, "source.pgn_content_hash"
        ),
        json_retrieved_at_utc=_text(
            row["json_retrieved_at_utc"], "source.json_retrieved_at_utc"
        ),
        pgn_retrieved_at_utc=_text(
            row["pgn_retrieved_at_utc"], "source.pgn_retrieved_at_utc"
        ),
        game_count=_integer(
            row["game_count"], "source.game_count", minimum=1, maximum=10_000
        ),
    )


def parse_cohort_engine(value: object) -> CohortEngine:
    engine_row = _exact_keys(
        value,
        frozenset(
            {
                "adapter_version",
                "config_id",
                "contract_version",
                "engine_author",
                "engine_binary_sha256",
                "engine_name",
                "engine_resolved_path",
                "hash_mebibytes",
                "node_limit",
                "threads",
                "timeout_seconds",
                "wdl_loss_thresholds",
                "winning_expectation_millionths",
            }
        ),
        "engine",
    )
    thresholds_value = engine_row["wdl_loss_thresholds"]
    if not isinstance(thresholds_value, list):
        raise CohortError("engine.wdl_loss_thresholds must be an array")
    thresholds = tuple(
        _integer(item, "engine.wdl_loss_threshold", minimum=1, maximum=1_000_000)
        for item in thresholds_value
    )
    contract = PerformanceEngineContract(
        engine_name=_text(engine_row["engine_name"], "engine.engine_name"),
        engine_author=_text(engine_row["engine_author"], "engine.engine_author"),
        engine_binary_sha256=_identity(
            engine_row["engine_binary_sha256"], _HASH_RE, "engine.engine_binary_sha256"
        ),
        engine_resolved_path=str(
            _absolute_path(
                engine_row["engine_resolved_path"], "engine.engine_resolved_path"
            )
        ),
        node_limit=_integer(
            engine_row["node_limit"],
            "engine.node_limit",
            minimum=1_000,
            maximum=1_000_000,
        ),
        threads=_integer(
            engine_row["threads"], "engine.threads", minimum=1, maximum=1
        ),
        hash_mebibytes=_integer(
            engine_row["hash_mebibytes"],
            "engine.hash_mebibytes",
            minimum=1,
            maximum=1024,
        ),
        wdl_loss_thresholds=thresholds,
        winning_expectation_millionths=_integer(
            engine_row["winning_expectation_millionths"],
            "engine.winning_expectation_millionths",
            minimum=500_000,
            maximum=1_000_000,
        ),
        adapter_version=_text(
            engine_row["adapter_version"], "engine.adapter_version"
        ),
    )
    if engine_row["contract_version"] != contract.identity_payload()["contract_version"]:
        raise CohortError("engine contract_version is inconsistent")
    if engine_row["config_id"] != contract.config_id:
        raise CohortError("engine config_id is inconsistent")
    return CohortEngine(
        contract=contract,
        timeout_seconds=_finite_number(
            engine_row["timeout_seconds"],
            "engine.timeout_seconds",
            minimum=2.0,
            maximum=120.0,
        ),
    )


def parse_cohort_analysis(value: object) -> CohortAnalysis:
    analysis_row = _exact_keys(
        value,
        frozenset(
            {
                "batch_games",
                "max_runs_per_player",
                "max_total_games",
                "max_total_positions",
                "minimum_group_games",
                "minimum_group_moves",
                "move_vocabulary_id",
                "opening_corpus_id",
            }
        ),
        "analysis",
    )
    return CohortAnalysis(
        batch_games=_integer(
            analysis_row["batch_games"],
            "analysis.batch_games",
            minimum=1,
            maximum=MAX_PERFORMANCE_BATCH_GAMES,
        ),
        max_total_games=_integer(
            analysis_row["max_total_games"],
            "analysis.max_total_games",
            minimum=1,
            maximum=MAX_COHORT_TOTAL_GAMES,
        ),
        max_total_positions=_integer(
            analysis_row["max_total_positions"],
            "analysis.max_total_positions",
            minimum=2,
            maximum=MAX_COHORT_TOTAL_POSITIONS,
        ),
        max_runs_per_player=_integer(
            analysis_row["max_runs_per_player"],
            "analysis.max_runs_per_player",
            minimum=1,
            maximum=MAX_COHORT_RUNS_PER_PLAYER,
        ),
        move_vocabulary_id=_identity(
            analysis_row["move_vocabulary_id"],
            _VOCABULARY_RE,
            "analysis.move_vocabulary_id",
        ),
        opening_corpus_id=_identity(
            analysis_row["opening_corpus_id"],
            _CORPUS_RE,
            "analysis.opening_corpus_id",
        ),
        minimum_group_games=_integer(
            analysis_row["minimum_group_games"],
            "analysis.minimum_group_games",
            minimum=1,
            maximum=MAX_DESCRIPTIVE_GAMES,
        ),
        minimum_group_moves=_integer(
            analysis_row["minimum_group_moves"],
            "analysis.minimum_group_moves",
            minimum=1,
            maximum=500_000,
        ),
    )


def parse_cohort_manifest(value: object) -> CohortManifest:
    root = _exact_keys(
        value,
        frozenset(
            {
                "analysis",
                "cohort_key",
                "engine",
                "manifest_id",
                "output_directory",
                "players",
                "resolved_source_id",
                "schema_version",
            }
        ),
        "cohort manifest",
    )
    engine_row = _exact_keys(
        root["engine"],
        frozenset(
            {
                "adapter_version",
                "config_id",
                "contract_version",
                "engine_author",
                "engine_binary_sha256",
                "engine_name",
                "engine_resolved_path",
                "hash_mebibytes",
                "node_limit",
                "threads",
                "timeout_seconds",
                "wdl_loss_thresholds",
                "winning_expectation_millionths",
            }
        ),
        "engine",
    )
    thresholds_value = engine_row["wdl_loss_thresholds"]
    if not isinstance(thresholds_value, list):
        raise CohortError("engine.wdl_loss_thresholds must be an array")
    thresholds = tuple(
        _integer(item, "engine.wdl_loss_threshold", minimum=1, maximum=1_000_000)
        for item in thresholds_value
    )
    contract = PerformanceEngineContract(
        engine_name=_text(engine_row["engine_name"], "engine.engine_name"),
        engine_author=_text(engine_row["engine_author"], "engine.engine_author"),
        engine_binary_sha256=_identity(
            engine_row["engine_binary_sha256"],
            _HASH_RE,
            "engine.engine_binary_sha256",
        ),
        engine_resolved_path=str(
            _absolute_path(engine_row["engine_resolved_path"], "engine.engine_resolved_path")
        ),
        node_limit=_integer(
            engine_row["node_limit"],
            "engine.node_limit",
            minimum=1_000,
            maximum=1_000_000,
        ),
        threads=_integer(engine_row["threads"], "engine.threads", minimum=1, maximum=1),
        hash_mebibytes=_integer(
            engine_row["hash_mebibytes"],
            "engine.hash_mebibytes",
            minimum=1,
            maximum=1024,
        ),
        wdl_loss_thresholds=thresholds,
        winning_expectation_millionths=_integer(
            engine_row["winning_expectation_millionths"],
            "engine.winning_expectation_millionths",
            minimum=500_000,
            maximum=1_000_000,
        ),
        adapter_version=_text(
            engine_row["adapter_version"], "engine.adapter_version"
        ),
    )
    if engine_row["contract_version"] != contract.identity_payload()["contract_version"]:
        raise CohortError("engine contract_version is inconsistent")
    if engine_row["config_id"] != contract.config_id:
        raise CohortError("engine config_id is inconsistent")
    analysis_row = _exact_keys(
        root["analysis"],
        frozenset(
            {
                "batch_games",
                "max_runs_per_player",
                "max_total_games",
                "max_total_positions",
                "minimum_group_games",
                "minimum_group_moves",
                "move_vocabulary_id",
                "opening_corpus_id",
            }
        ),
        "analysis",
    )
    analysis = CohortAnalysis(
        batch_games=_integer(
            analysis_row["batch_games"],
            "analysis.batch_games",
            minimum=1,
            maximum=MAX_PERFORMANCE_BATCH_GAMES,
        ),
        max_total_games=_integer(
            analysis_row["max_total_games"],
            "analysis.max_total_games",
            minimum=1,
            maximum=MAX_COHORT_TOTAL_GAMES,
        ),
        max_total_positions=_integer(
            analysis_row["max_total_positions"],
            "analysis.max_total_positions",
            minimum=2,
            maximum=MAX_COHORT_TOTAL_POSITIONS,
        ),
        max_runs_per_player=_integer(
            analysis_row["max_runs_per_player"],
            "analysis.max_runs_per_player",
            minimum=1,
            maximum=MAX_COHORT_RUNS_PER_PLAYER,
        ),
        move_vocabulary_id=_identity(
            analysis_row["move_vocabulary_id"],
            _VOCABULARY_RE,
            "analysis.move_vocabulary_id",
        ),
        opening_corpus_id=_identity(
            analysis_row["opening_corpus_id"],
            _CORPUS_RE,
            "analysis.opening_corpus_id",
        ),
        minimum_group_games=_integer(
            analysis_row["minimum_group_games"],
            "analysis.minimum_group_games",
            minimum=1,
            maximum=MAX_DESCRIPTIVE_GAMES,
        ),
        minimum_group_moves=_integer(
            analysis_row["minimum_group_moves"],
            "analysis.minimum_group_moves",
            minimum=1,
            maximum=500_000,
        ),
    )
    players_value = root["players"]
    if not isinstance(players_value, list):
        raise CohortError("players must be an array")
    players: list[CohortPlayer] = []
    for index, value_row in enumerate(players_value):
        player_row = _exact_keys(
            value_row,
            frozenset({"sources", "store_path", "username"}),
            f"players[{index}]",
        )
        username = _text(player_row["username"], f"players[{index}].username")
        try:
            username = ChessComRequest.archives(username).canonical_username
        except DomainValidationError as exc:
            raise CohortError(f"players[{index}].username is invalid") from exc
        sources_value = player_row["sources"]
        if not isinstance(sources_value, list):
            raise CohortError(f"players[{index}].sources must be an array")
        players.append(
            CohortPlayer(
                username=username,
                store_path=_absolute_path(
                    player_row["store_path"], f"players[{index}].store_path"
                ),
                sources=tuple(_parse_source(item) for item in sources_value),
            )
        )
    manifest = CohortManifest(
        cohort_key=_text(root["cohort_key"], "cohort_key", maximum=128),
        resolved_source_id=_identity(
            root["resolved_source_id"],
            _RESOLVED_SOURCE_RE,
            "resolved_source_id",
        ),
        output_directory=_absolute_path(root["output_directory"], "output_directory"),
        engine=CohortEngine(
            contract=contract,
            timeout_seconds=_finite_number(
                engine_row["timeout_seconds"],
                "engine.timeout_seconds",
                minimum=2.0,
                maximum=120.0,
            ),
        ),
        analysis=analysis,
        players=tuple(players),
        schema_version=_text(root["schema_version"], "schema_version"),
    )
    if root["manifest_id"] != manifest.manifest_id:
        raise CohortError("cohort manifest_id is inconsistent")
    return manifest


def build_cohort_manifest_from_resolved_sources(
    resolved_sources: object,
    *,
    cohort_key: str,
    output_directory: Path,
    engine: CohortEngine,
    analysis: CohortAnalysis,
) -> CohortManifest:
    """Bind a verified frozen-source mapping to one exact analysis contract."""

    root = _exact_keys(
        resolved_sources,
        frozenset({"contract_version", "intent_id", "players", "resolved_source_id"}),
        "resolved sources",
    )
    if root["contract_version"] != "chess-cohort-resolved-sources-v1":
        raise CohortError("resolved source contract_version is unsupported")
    players_value = root["players"]
    identity = {
        "contract_version": root["contract_version"],
        "intent_id": root["intent_id"],
        "players": players_value,
    }
    expected_resolved_id = semantic_id(
        "chess-cohort-resolved-sources-v1", identity
    )
    if root["resolved_source_id"] != expected_resolved_id:
        raise CohortError("resolved_source_id is inconsistent")
    if not isinstance(players_value, list):
        raise CohortError("resolved source players must be an array")
    players: list[CohortPlayer] = []
    for index, player_value in enumerate(players_value):
        if type(player_value) is not dict:
            raise CohortError(f"resolved players[{index}] must be an object")
        player_keys = frozenset(player_value)
        allowed_player_keys = {
            frozenset({"months", "selection", "store_locator", "username"}),
            frozenset(
                {
                    "months",
                    "selection",
                    "source_selection",
                    "store_locator",
                    "username",
                }
            ),
        }
        if player_keys not in allowed_player_keys:
            raise CohortError(
                f"resolved players[{index}] has an unsupported field set"
            )
        player_row = _exact_keys(
            player_value,
            player_keys,
            f"resolved players[{index}]",
        )
        month_values = player_row["months"]
        if not isinstance(month_values, list):
            raise CohortError(f"resolved players[{index}].months must be an array")
        username = _text(
            player_row["username"], f"resolved players[{index}].username"
        )
        try:
            username = ChessComRequest.archives(username).canonical_username
        except DomainValidationError as exc:
            raise CohortError(f"resolved players[{index}].username is invalid") from exc
        players.append(
            CohortPlayer(
                username=username,
                store_path=_absolute_path(
                    player_row["store_locator"],
                    f"resolved players[{index}].store_locator",
                ),
                sources=tuple(_parse_source(item) for item in month_values),
            )
        )
    return CohortManifest(
        cohort_key=cohort_key,
        resolved_source_id=expected_resolved_id,
        output_directory=output_directory,
        engine=engine,
        analysis=analysis,
        players=tuple(sorted(players, key=lambda item: item.username)),
    )


def _open_direct_manifest_parent(path: Path) -> int:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CohortError("cohort manifest path must be absolute")
    if path != path.resolve(strict=False) or not path.name:
        raise CohortError("cohort manifest path must be canonical and direct")
    try:
        expected_parent = os.lstat(path.parent)
    except OSError as exc:
        raise CohortError("cohort manifest parent is unavailable") from exc
    if stat.S_ISLNK(expected_parent.st_mode) or not stat.S_ISDIR(
        expected_parent.st_mode
    ):
        raise CohortError("cohort manifest parent must be a direct directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        descriptor = os.open(path.anchor, flags)
        for component in path.parent.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except BaseException:
                os.close(descriptor)
                raise
            os.close(descriptor)
            descriptor = child
        actual_parent = os.fstat(descriptor)
        if (
            actual_parent.st_dev != expected_parent.st_dev
            or actual_parent.st_ino != expected_parent.st_ino
        ):
            os.close(descriptor)
            raise CohortError(
                "cohort manifest parent was rebound while being opened"
            )
        return descriptor
    except CohortError:
        raise
    except OSError as exc:
        raise CohortError(
            "cohort manifest parent cannot be opened directly"
        ) from exc


def _manifest_path_binding_matches(
    path: Path,
    parent_descriptor: int,
    file_metadata: os.stat_result,
) -> bool:
    rebound_parent = _open_direct_manifest_parent(path)
    try:
        original_parent = os.fstat(parent_descriptor)
        current_parent = os.fstat(rebound_parent)
        if (
            original_parent.st_dev != current_parent.st_dev
            or original_parent.st_ino != current_parent.st_ino
        ):
            return False
        try:
            rebound = os.stat(
                path.name,
                dir_fd=rebound_parent,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return (
            stat.S_ISREG(rebound.st_mode)
            and rebound.st_dev == file_metadata.st_dev
            and rebound.st_ino == file_metadata.st_ino
            and rebound.st_mode == file_metadata.st_mode
            and rebound.st_size == file_metadata.st_size
            and rebound.st_mtime_ns == file_metadata.st_mtime_ns
        )
    finally:
        os.close(rebound_parent)


def load_cohort_manifest(path: Path) -> CohortManifest:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CohortError("cohort manifest path must be absolute")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    parent_descriptor = _open_direct_manifest_parent(path)
    try:
        descriptor = os.open(path.name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        os.close(parent_descriptor)
        raise CohortError(f"cohort manifest is unavailable: {path}") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CohortError("cohort manifest must be a direct regular file")
        if stat.S_IMODE(metadata.st_mode) != 0o600:
            raise CohortError("cohort manifest must have mode 0600")
        if not 1 <= metadata.st_size <= MAX_COHORT_MANIFEST_BYTES:
            raise CohortError("cohort manifest size is outside the bound")
        chunks: list[bytes] = []
        remaining = MAX_COHORT_MANIFEST_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        final_metadata = os.fstat(descriptor)
        if (
            len(raw) != metadata.st_size
            or final_metadata.st_dev != metadata.st_dev
            or final_metadata.st_ino != metadata.st_ino
            or final_metadata.st_mode != metadata.st_mode
            or final_metadata.st_size != metadata.st_size
            or final_metadata.st_mtime_ns != metadata.st_mtime_ns
        ):
            raise CohortError("cohort manifest changed while being read")
        if not _manifest_path_binding_matches(
            path,
            parent_descriptor,
            final_metadata,
        ):
            raise CohortError(
                "cohort manifest parent or pathname was rebound while being read"
            )
    finally:
        os.close(descriptor)
        os.close(parent_descriptor)
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_float=lambda item: _finite_number(
                float(item), "JSON number", minimum=-1e308, maximum=1e308
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CohortError("cohort manifest is not strict UTF-8 JSON") from exc
    manifest = parse_cohort_manifest(value)
    expected = (canonical_json(manifest.to_mapping()) + "\n").encode("utf-8")
    if raw != expected:
        raise CohortError("cohort manifest must use canonical JSON plus one LF")
    return manifest


def render_cohort_manifest(manifest: CohortManifest) -> bytes:
    if not isinstance(manifest, CohortManifest):
        raise CohortError("manifest must be CohortManifest")
    raw = (canonical_json(manifest.to_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_COHORT_MANIFEST_BYTES:
        raise CohortError("rendered cohort manifest exceeds its byte bound")
    return raw


def _require_direct_parents(path: Path) -> None:
    current = path.parent
    while True:
        try:
            metadata = os.lstat(current)
        except OSError as exc:
            raise CohortError(f"output parent is unavailable: {current}") from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise CohortError("output path has a symlink or non-directory parent")
        if current.parent == current:
            break
        current = current.parent


def _write_exclusive(path: Path, raw: bytes, *, maximum: int) -> str:
    if not path.is_absolute() or len(raw) > maximum:
        raise CohortError("output path or byte size is invalid")
    _require_direct_parents(path)
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.fchmod(descriptor, 0o600)
        try:
            view = memoryview(raw)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise CohortError("output write made no progress")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise CohortError(f"output already exists: {path}") from exc
        except OSError as exc:
            raise CohortError(f"cannot publish output: {path}") from exc
        directory_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        directory_flags |= getattr(os, "O_DIRECTORY", 0)
        directory = os.open(path.parent, directory_flags)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError as exc:
        raise CohortError(f"cannot create output: {path}") from exc
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
    return semantic_id("cohort-output-bytes-v1", {"bytes": raw.hex()})


def write_cohort_manifest(path: Path, manifest: CohortManifest) -> int:
    raw = render_cohort_manifest(manifest)
    _write_exclusive(path, raw, maximum=MAX_COHORT_MANIFEST_BYTES)
    return len(raw)


@dataclass(frozen=True, slots=True)
class CohortBatchWindow:
    username: str
    source: CohortSource
    game_offset: int
    max_games: int
    game_ids: tuple[str, ...]
    requested_positions: int

    def __post_init__(self) -> None:
        _integer(self.game_offset, "window.game_offset", minimum=0, maximum=1_000_000)
        _integer(
            self.max_games,
            "window.max_games",
            minimum=1,
            maximum=MAX_PERFORMANCE_BATCH_GAMES,
        )
        _integer(
            self.requested_positions,
            "window.requested_positions",
            minimum=2,
            maximum=MAX_PERFORMANCE_BATCH_POSITIONS,
        )
        if not isinstance(self.game_ids, tuple) or len(self.game_ids) != self.max_games:
            raise CohortError("window game identities are inconsistent")
        if len(set(self.game_ids)) != len(self.game_ids):
            raise CohortError("window repeats a game identity")

    @property
    def window_id(self) -> str:
        return semantic_id(
            "chess-cohort-performance-window-v1",
            {
                "game_ids": list(self.game_ids),
                "game_offset": self.game_offset,
                "json_acquisition_id": self.source.json_acquisition_id,
                "max_games": self.max_games,
                "requested_positions": self.requested_positions,
                "username": self.username,
            },
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "bundle_id": self.source.bundle_id,
            "game_ids": list(self.game_ids),
            "game_offset": self.game_offset,
            "json_acquisition_id": self.source.json_acquisition_id,
            "max_games": self.max_games,
            "month": self.source.month_key,
            "pgn_acquisition_id": self.source.pgn_acquisition_id,
            "requested_positions": self.requested_positions,
            "username": self.username,
            "window_id": self.window_id,
        }


@dataclass(frozen=True, slots=True)
class CohortPlayerPlan:
    username: str
    store_path: Path
    windows: tuple[CohortBatchWindow, ...]
    game_count: int
    position_count: int

    @property
    def plan_id(self) -> str:
        return semantic_id(
            "chess-cohort-player-plan-v1",
            {
                "game_count": self.game_count,
                "position_count": self.position_count,
                "store_path": str(self.store_path),
                "username": self.username,
                "window_ids": [item.window_id for item in self.windows],
            },
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "game_count": self.game_count,
            "plan_id": self.plan_id,
            "position_count": self.position_count,
            "store_path": str(self.store_path),
            "username": self.username,
            "windows": [item.to_mapping() for item in self.windows],
        }


@dataclass(frozen=True, slots=True)
class CohortPlan:
    manifest_id: str
    players: tuple[CohortPlayerPlan, ...]
    total_games: int
    total_positions: int

    @property
    def plan_id(self) -> str:
        return semantic_id(
            "chess-cohort-plan-v1",
            {
                "manifest_id": self.manifest_id,
                "player_plan_ids": [item.plan_id for item in self.players],
                "total_games": self.total_games,
                "total_positions": self.total_positions,
            },
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "manifest_id": self.manifest_id,
            "plan_id": self.plan_id,
            "players": [item.to_mapping() for item in self.players],
            "total_games": self.total_games,
            "total_positions": self.total_positions,
        }


def _require_source_inventory(
    player: CohortPlayer, source: CohortSource
) -> TrustedChessComMonthBundle:
    inventory = read_trusted_chesscom_bundle_inventory(
        player.store_path,
        username=player.username,
        year=source.year,
        month=source.month,
        max_bundles=64,
    )
    if inventory.truncated:
        raise CohortError("trusted source inventory is truncated")
    exact = tuple(
        item
        for item in inventory.bundles
        if (
            item.bundle_id,
            item.json_acquisition_id,
            item.pgn_acquisition_id,
        )
        == (
            source.bundle_id,
            source.json_acquisition_id,
            source.pgn_acquisition_id,
        )
    )
    if len(exact) != 1:
        raise CohortError(
            f"resolved source lineage is unavailable for {player.username} "
            f"{source.month_key}"
        )
    row = exact[0]
    expected = (
        row.json_content_hash,
        row.pgn_content_hash,
        utc_text(row.json_retrieved_at_utc),
        utc_text(row.pgn_retrieved_at_utc),
        row.game_count,
    )
    actual = (
        source.json_content_hash,
        source.pgn_content_hash,
        source.json_retrieved_at_utc,
        source.pgn_retrieved_at_utc,
        source.game_count,
    )
    if actual != expected:
        raise CohortError("resolved source metadata differs from trusted inventory")
    return row


def _manifest_uses_source_replayed_persistence(manifest: CohortManifest) -> bool:
    """Return whether any exact source requires the additive v2 route."""

    for player in manifest.players:
        for source in player.sources:
            row = _require_source_inventory(player, source)
            if not isinstance(row, TrustedChessComMonthBundle):
                # Preserve legacy test seams that replace the trusted inventory
                # reader while exercising only deterministic window packing.
                continue
            try:
                contract = resolve_chesscom_bundle_contract(
                    json_parser_version=row.json_parser_version,
                    pgn_parser_version=row.pgn_parser_version,
                    trust_contract_version=row.trust_contract_version,
                    assessor_version=row.assessor_version,
                )
            except DomainValidationError as exc:
                raise CohortError(
                    "resolved cohort source contract is unsupported"
                ) from exc
            if (
                contract.source_replay_strategy
                == CHESSCOM_STANDARD_SUBSET_REPLAY_V1
            ):
                return True
            try:
                replayed = read_validated_performance_source_bundle(
                    player.store_path,
                    username=player.username,
                    bundle_id=source.bundle_id,
                )
            except DomainValidationError as exc:
                raise CohortError(
                    "resolved cohort source cannot be replayed for routing"
                ) from exc
            if replayed.exclusions or replayed.chronology_overlap_pair_count:
                return True
    return False


def _read_source_games(
    player: CohortPlayer, source: CohortSource
) -> tuple[ValidatedPerformanceGame, ...]:
    replayed = read_validated_performance_source_bundle(
        player.store_path,
        username=player.username,
        bundle_id=source.bundle_id,
    )
    if not replayed.contract.performance_persistence_supported:
        raise CohortError(
            "trusted source is read-only preflight and cannot use legacy persistence"
        )
    if replayed.exclusions:
        raise CohortError(
            "trusted source contains games unsupported by the legacy batch adapter"
        )
    if replayed.chronology_overlap_pair_count:
        raise CohortError(
            "trusted source requires source-replayed chronology persistence"
        )
    if (
        replayed.username != player.username
        or replayed.bundle_id != source.bundle_id
        or replayed.json_acquisition_id != source.json_acquisition_id
        or replayed.pgn_acquisition_id != source.pgn_acquisition_id
        or len(replayed.games) != source.game_count
    ):
        raise CohortError("trusted source lineage or game count is inconsistent")
    return replayed.games


def _pack_source_windows(
    player: CohortPlayer,
    source: CohortSource,
    games: Sequence[ValidatedPerformanceGame],
    *,
    batch_games: int,
) -> tuple[CohortBatchWindow, ...]:
    output: list[CohortBatchWindow] = []
    start = 0
    while start < len(games):
        count = 0
        positions = 0
        while start + count < len(games) and count < batch_games:
            candidate_positions = len(games[start + count].uci_game.moves) + 1
            if candidate_positions > MAX_PERFORMANCE_BATCH_POSITIONS:
                raise CohortError("one game exceeds the performance-position bound")
            if count and positions + candidate_positions > MAX_PERFORMANCE_BATCH_POSITIONS:
                break
            positions += candidate_positions
            count += 1
        if count == 0:
            raise CohortError("performance window packing made no progress")
        selected = games[start : start + count]
        output.append(
            CohortBatchWindow(
                username=player.username,
                source=source,
                game_offset=start,
                max_games=count,
                game_ids=tuple(item.source_game_id for item in selected),
                requested_positions=positions,
            )
        )
        start += count
    return tuple(output)


def build_cohort_plan(manifest: CohortManifest) -> CohortPlan:
    if not isinstance(manifest, CohortManifest):
        raise CohortError("manifest must be CohortManifest")
    if _manifest_uses_source_replayed_persistence(manifest):
        from probability_lab.cohort_performance_routing import (
            _cohort_plan_view_from_validated,
            build_cohort_performance_plan,
        )

        routed = build_cohort_performance_plan(manifest)
        return _cohort_plan_view_from_validated(routed)
    player_plans: list[CohortPlayerPlan] = []
    total_games = 0
    total_positions = 0
    for player in manifest.players:
        player_game_ids: set[str] = set()
        windows: list[CohortBatchWindow] = []
        player_games = 0
        player_positions = 0
        for source in player.sources:
            _require_source_inventory(player, source)
            games = _read_source_games(player, source)
            for game in games:
                if game.source_game_id in player_game_ids:
                    raise CohortError("one player selection repeats a logical source game")
                player_game_ids.add(game.source_game_id)
            source_windows = _pack_source_windows(
                player,
                source,
                games,
                batch_games=manifest.analysis.batch_games,
            )
            windows.extend(source_windows)
            player_games += len(games)
            player_positions += sum(len(item.uci_game.moves) + 1 for item in games)
        player_plan = CohortPlayerPlan(
            username=player.username,
            store_path=player.store_path,
            windows=tuple(windows),
            game_count=player_games,
            position_count=player_positions,
        )
        if len(player_plan.windows) > manifest.analysis.max_runs_per_player:
            raise CohortError("planned windows exceed max_runs_per_player")
        if player_games > min(MAX_REPLAY_GAMES, MAX_DESCRIPTIVE_GAMES):
            raise CohortError("one player exceeds downstream game bounds")
        player_moves = player_positions - player_games
        if player_positions > min(MAX_REPLAY_POSITIONS, MAX_DESCRIPTIVE_POSITIONS):
            raise CohortError("one player exceeds downstream position bounds")
        if player_moves > min(MAX_REPLAY_TRANSITIONS, MAX_DESCRIPTIVE_MOVES):
            raise CohortError("one player exceeds downstream move bounds")
        if player_positions > MAX_DESCRIPTIVE_OPENING_ROWS:
            raise CohortError("one player exceeds the opening-row bound")
        player_plans.append(player_plan)
        total_games += player_games
        total_positions += player_positions
    if total_games > manifest.analysis.max_total_games:
        raise CohortError("planned games exceed the manifest bound")
    if total_positions > manifest.analysis.max_total_positions:
        raise CohortError("planned positions exceed the manifest bound")
    return CohortPlan(
        manifest_id=manifest.manifest_id,
        players=tuple(player_plans),
        total_games=total_games,
        total_positions=total_positions,
    )


def _source_replayed_plan_context(
    manifest: CohortManifest,
) -> tuple[object, CohortPlan, dict[tuple[object, ...], object], dict[str, int]]:
    """Build one lexical routed snapshot and its derived-API compatibility view."""

    from probability_lab.cohort_performance_routing import (
        _cohort_plan_view_from_validated,
        build_cohort_performance_plan,
    )

    performance_plan = build_cohort_performance_plan(manifest)
    plan = _cohort_plan_view_from_validated(performance_plan)
    routed_windows: dict[tuple[object, ...], object] = {}
    expected_run_versions: dict[str, int] = {}
    for source_plan in performance_plan.sources:
        expected_run_versions[source_plan.bundle_id] = (
            1
            if source_plan.route.run_namespace == PERFORMANCE_RUN_V1_NAMESPACE
            else 2
        )
        for window in source_plan.windows:
            key = (
                window.username,
                window.bundle_id,
                window.game_offset,
                window.max_games,
                window.selected_game_ids,
            )
            if key in routed_windows:
                raise CohortError("routed cohort plan repeats a window lineage")
            routed_windows[key] = window
    return performance_plan, plan, routed_windows, expected_run_versions


@dataclass(frozen=True, slots=True)
class CohortWindowStatus:
    window_id: str
    state: str
    selected_games: int
    completed_games: int
    pending_games: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "completed_games": self.completed_games,
            "pending_games": self.pending_games,
            "selected_games": self.selected_games,
            "state": self.state,
            "window_id": self.window_id,
        }


@dataclass(frozen=True, slots=True)
class CohortProfileCounts:
    verified_games: int
    included_games: int
    excluded_games: int
    retrospective_selected_ratings: int
    retrospective_missing_ratings: int
    operational_selected_ratings: int
    operational_missing_ratings: int
    indexed_rating_work: int

    def __post_init__(self) -> None:
        values = (
            self.verified_games,
            self.included_games,
            self.excluded_games,
            self.retrospective_selected_ratings,
            self.retrospective_missing_ratings,
            self.operational_selected_ratings,
            self.operational_missing_ratings,
            self.indexed_rating_work,
        )
        if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in values):
            raise CohortError("profile counts must be nonnegative integers")
        if self.verified_games != self.included_games + self.excluded_games:
            raise CohortError("profile rated partition counts are inconsistent")
        target_count = self.included_games * 2
        if (
            self.retrospective_selected_ratings
            + self.retrospective_missing_ratings
            != target_count
            or self.operational_selected_ratings
            + self.operational_missing_ratings
            != target_count
        ):
            raise CohortError("profile rating resolution counts are inconsistent")

    @classmethod
    def from_artifact(
        cls, artifact: PlayerProfileEvidenceArtifact
    ) -> CohortProfileCounts:
        return cls(
            verified_games=artifact.verified_game_count,
            included_games=artifact.included_game_count,
            excluded_games=artifact.excluded_game_count,
            retrospective_selected_ratings=artifact.retrospective_selected_count,
            retrospective_missing_ratings=artifact.retrospective_missing_count,
            operational_selected_ratings=artifact.operational_selected_count,
            operational_missing_ratings=artifact.operational_missing_count,
            indexed_rating_work=artifact.indexed_rating_work,
        )

    def to_mapping(self) -> dict[str, int]:
        return {
            "excluded_games": self.excluded_games,
            "included_games": self.included_games,
            "indexed_rating_work": self.indexed_rating_work,
            "operational_missing_ratings": self.operational_missing_ratings,
            "operational_selected_ratings": self.operational_selected_ratings,
            "retrospective_missing_ratings": self.retrospective_missing_ratings,
            "retrospective_selected_ratings": self.retrospective_selected_ratings,
            "verified_games": self.verified_games,
        }


@dataclass(frozen=True, slots=True)
class CohortPlayerStatus:
    username: str
    state: str
    performance_state: str
    derived_state: str
    report_state: str
    windows: tuple[CohortWindowStatus, ...]
    run_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    report_id: str | None = None
    report_path: Path | None = None
    profile_state: str = "blocked"
    profile_reason: str = "derived_evidence_required_for_profile"
    profile_artifact_id: str | None = None
    profile_artifact_path: Path | None = None
    profile_counts: CohortProfileCounts | None = None

    def to_mapping(self) -> dict[str, object]:
        return {
            "derived_state": self.derived_state,
            "performance_state": self.performance_state,
            "reason_codes": list(self.reason_codes),
            "report_id": self.report_id,
            "report_path": str(self.report_path) if self.report_path else None,
            "report_state": self.report_state,
            "profile": {
                "artifact_id": self.profile_artifact_id,
                "artifact_path": (
                    str(self.profile_artifact_path)
                    if self.profile_artifact_path
                    else None
                ),
                "counts": (
                    self.profile_counts.to_mapping()
                    if self.profile_counts is not None
                    else None
                ),
                "reason_code": self.profile_reason,
                "state": self.profile_state,
            },
            "run_ids": list(self.run_ids),
            "state": self.state,
            "username": self.username,
            "windows": [item.to_mapping() for item in self.windows],
        }


@dataclass(frozen=True, slots=True)
class CohortStatus:
    manifest_id: str
    plan_id: str
    players: tuple[CohortPlayerStatus, ...]
    report_state: str = "blocked"
    report_reason: str = "player_reports_required"
    report_id: str | None = None
    report_path: Path | None = None
    profile_state: str = "blocked"
    profile_reason: str = "player_derived_evidence_required_for_profiles"
    profile_counts: CohortProfileCounts | None = None
    comparison_state: str = "unsupported"
    comparison_reason: str = "target_event_identity_and_fitted_calibration_required_v1"

    def to_mapping(self) -> dict[str, object]:
        return {
            "comparison": {
                "reason_code": self.comparison_reason,
                "state": self.comparison_state,
            },
            "manifest_id": self.manifest_id,
            "plan_id": self.plan_id,
            "players": [item.to_mapping() for item in self.players],
            "report": {
                "reason_code": self.report_reason,
                "report_id": self.report_id,
                "report_path": (
                    str(self.report_path) if self.report_path else None
                ),
                "state": self.report_state,
            },
            "profile": {
                "artifacts": [
                    {
                        "artifact_id": item.profile_artifact_id,
                        "artifact_path": (
                            str(item.profile_artifact_path)
                            if item.profile_artifact_path
                            else None
                        ),
                        "state": item.profile_state,
                        "username": item.username,
                    }
                    for item in self.players
                ],
                "counts": (
                    self.profile_counts.to_mapping()
                    if self.profile_counts is not None
                    else None
                ),
                "reason_code": self.profile_reason,
                "state": self.profile_state,
            },
        }


def _provenance_run_ids(
    manifest: CohortManifest,
    player: CohortPlayer,
    *,
    expected_run_versions: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    provenance = []
    for source in player.sources:
        try:
            rows = read_performance_dataset_provenance(
                player.store_path,
                config_id=manifest.engine.contract.config_id,
                selection=PerformanceDatasetSelection(
                    bundle_ids=(source.bundle_id,),
                    max_rows=10_000,
                ),
            )
        except LedgerNotFoundError:
            continue
        if any(
            row.username != player.username
            or row.bundle_id != source.bundle_id
            or row.json_acquisition_id != source.json_acquisition_id
            or row.pgn_acquisition_id != source.pgn_acquisition_id
            for row in rows
        ):
            raise CohortError("authoritative performance lineage changed")
        if expected_run_versions is not None:
            expected_version = expected_run_versions.get(source.bundle_id)
            if expected_version not in {1, 2}:
                raise CohortError(
                    "cohort performance route has no run-version decision"
                )
            rows = tuple(
                row
                for row in rows
                if performance_run_version(row.run_id) == expected_version
            )
        provenance.extend(rows)
    run_ids = tuple(sorted(item.run_id for item in provenance))
    if len(set(run_ids)) != len(run_ids):
        raise CohortError("authoritative performance provenance repeats a run")
    if len(run_ids) > manifest.analysis.max_runs_per_player:
        raise CohortError("authoritative run IDs exceed max_runs_per_player")
    return run_ids


def _report_bounds(
    manifest: CohortManifest, player_plan: CohortPlayerPlan
) -> DescriptiveAnalysisBounds:
    return DescriptiveAnalysisBounds(
        max_runs=manifest.analysis.max_runs_per_player,
        max_games=max(
            player_plan.game_count, manifest.analysis.minimum_group_games
        ),
        max_moves=MAX_DESCRIPTIVE_MOVES,
        max_positions=MAX_DESCRIPTIVE_POSITIONS,
        max_opening_rows=MAX_DESCRIPTIVE_OPENING_ROWS,
        max_groups=50_000,
        minimum_group_games=manifest.analysis.minimum_group_games,
        minimum_group_moves=manifest.analysis.minimum_group_moves,
    )


def _profile_bounds(
    manifest: CohortManifest, player_plan: CohortPlayerPlan
) -> ProfileAdapterBounds:
    return ProfileAdapterBounds(
        max_runs=manifest.analysis.max_runs_per_player,
        max_games=max(1, player_plan.game_count),
        max_moves=MAX_PROFILE_ADAPTER_MOVES,
        max_positions=MAX_PROFILE_ADAPTER_POSITIONS,
        max_opening_rows=MAX_DESCRIPTIVE_OPENING_ROWS,
        max_groups=MAX_DESCRIPTIVE_GROUPS,
    )


def _derived_row_counts(
    manifest: CohortManifest,
    player: CohortPlayer,
    run_ids: tuple[str, ...],
) -> tuple[int, int]:
    if not run_ids:
        return 0, 0
    placeholders = ", ".join("?" for _ in run_ids)
    uri = player.store_path.resolve(strict=True).as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.execute("PRAGMA query_only = ON")
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('move_game_evidence_sets_v1', "
                    "'game_classification_evidence_sets_v1')"
                ).fetchall()
            }
            move_count = 0
            classification_count = 0
            if "move_game_evidence_sets_v1" in tables:
                move_count = int(
                    connection.execute(
                        f"SELECT COUNT(*) FROM move_game_evidence_sets_v1 "
                        f"WHERE source_run_id IN ({placeholders}) "
                        "AND vocabulary_id = ?",
                        (*run_ids, manifest.analysis.move_vocabulary_id),
                    ).fetchone()[0]
                )
            if "game_classification_evidence_sets_v1" in tables:
                classification_count = int(
                    connection.execute(
                        f"SELECT COUNT(*) FROM game_classification_evidence_sets_v1 "
                        f"WHERE source_run_id IN ({placeholders}) "
                        "AND opening_corpus_id = ?",
                        (*run_ids, manifest.analysis.opening_corpus_id),
                    ).fetchone()[0]
                )
    except sqlite3.Error as exc:
        raise CohortError("derived evidence status is unreadable") from exc
    return move_count, classification_count


def _player_report_artifact(
    manifest: CohortManifest,
    player: CohortPlayer,
    player_plan: CohortPlayerPlan,
    run_ids: tuple[str, ...],
) -> tuple[str, Path, dict[str, object]]:
    try:
        report = build_descriptive_report(
            player.store_path,
            source_run_ids=run_ids,
            tracked_username=player.username,
            vocabulary_id=manifest.analysis.move_vocabulary_id,
            opening_corpus_id=manifest.analysis.opening_corpus_id,
            bounds=_report_bounds(manifest, player_plan),
        )
    except Exception as exc:
        raise CohortError(
            f"derived evidence failed exact report verification for {player.username}"
        ) from exc
    report_path = (
        manifest.output_directory
        / f"{player.username}-{manifest.manifest_id.split(':', 1)[1]}-report.json"
    )
    mapping = {
        **report.identity_payload(),
        "cohort_manifest_id": manifest.manifest_id,
        "report_id": report.report_id,
    }
    return report.report_id, report_path, mapping


def _player_profile_artifact(
    manifest: CohortManifest,
    player: CohortPlayer,
    player_plan: CohortPlayerPlan,
    run_ids: tuple[str, ...],
    opening_book: OpeningBook,
) -> tuple[str, Path, bytes, CohortProfileCounts]:
    selection = ProfileAdapterSelection(
        source_run_ids=run_ids,
        tracked_username=player.username,
        expected_engine_config_id=manifest.engine.contract.config_id,
        move_vocabulary_id=manifest.analysis.move_vocabulary_id,
        opening_corpus_id=manifest.analysis.opening_corpus_id,
        expected_rated=True,
    )
    try:
        artifact = build_player_profile_evidence(
            player.store_path,
            selection=selection,
            opening_book=opening_book,
            profile_bounds=_profile_bounds(manifest, player_plan),
        )
    except Exception as exc:
        raise CohortError(
            f"profile evidence failed exact verification for {player.username}"
        ) from exc
    profile_path = (
        manifest.output_directory
        / (
            f"{player.username}-{manifest.manifest_id.split(':', 1)[1]}"
            "-profile-evidence.json"
        )
    )
    render_player_profile_evidence_bytes(artifact)
    mapping = {
        **artifact.to_mapping(),
        "cohort_manifest_id": manifest.manifest_id,
    }
    rendered = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(rendered) > MAX_COHORT_PROFILE_OUTPUT_BYTES:
        raise CohortError("cohort profile artifact exceeds its byte bound")
    return (
        artifact.artifact_id,
        profile_path,
        rendered,
        CohortProfileCounts.from_artifact(artifact),
    )


def build_cohort_player_profile_evidence(
    manifest: CohortManifest,
    username: str,
    *,
    opening_book: OpeningBook | None = None,
) -> PlayerProfileEvidenceArtifact:
    """Rebuild one exact player profile from a frozen, fully derived cohort.

    This is the read-only bridge for downstream target preparation. Callers do
    not supply run IDs or trust a previously serialized profile: authoritative
    runs are recovered from the manifest-bound performance provenance, complete
    performance and derived coverage are checked, and the existing strict
    profile builder replays the selected evidence.
    """

    if not isinstance(manifest, CohortManifest):
        raise CohortError("manifest must be CohortManifest")
    try:
        clean_username = ChessComRequest.archives(username).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise CohortError("profile username is invalid") from exc
    if username != clean_username:
        raise CohortError("profile username must be canonical")
    player_by_username = {item.username: item for item in manifest.players}
    player = player_by_username.get(clean_username)
    if player is None:
        raise CohortError("profile username is not present in the cohort manifest")

    uses_source_replayed = _manifest_uses_source_replayed_persistence(manifest)
    routed_windows: dict[tuple[object, ...], object] = {}
    expected_run_versions: dict[str, int] | None = None
    if uses_source_replayed:
        _, plan, routed_windows, expected_run_versions = (
            _source_replayed_plan_context(manifest)
        )
    else:
        plan = build_cohort_plan(manifest)
    player_plan = next(
        item for item in plan.players if item.username == clean_username
    )
    for window in player_plan.windows:
        if uses_source_replayed:
            key = (
                player.username,
                window.source.bundle_id,
                window.game_offset,
                window.max_games,
                window.game_ids,
            )
            routed_window = routed_windows.get(key)
            if routed_window is None:
                raise CohortError("routed profile window differs from cohort planning")
            pending_game_ids = getattr(routed_window, "pending_game_ids", None)
            if not isinstance(pending_game_ids, tuple):
                raise CohortError("routed profile pending evidence is malformed")
            if pending_game_ids:
                raise CohortError(
                    "complete performance coverage is required for a profile"
                )
        else:
            batch = plan_performance_batch(
                player.store_path,
                username=player.username,
                acquisition_id=window.source.json_acquisition_id,
                engine_contract=manifest.engine.contract,
                source_selector=PerformanceSourceSelector(
                    bundle_id=window.source.bundle_id,
                    pgn_acquisition_id=window.source.pgn_acquisition_id,
                ),
                game_offset=window.game_offset,
                max_games=window.max_games,
            )
            if (
                tuple(item.source_game_id for item in batch.selected_games)
                != window.game_ids
            ):
                raise CohortError("performance plan changed after cohort planning")
            if batch.pending_games:
                raise CohortError(
                    "complete performance coverage is required for a profile"
                )

    run_ids = _provenance_run_ids(
        manifest,
        player,
        expected_run_versions=expected_run_versions,
    )
    if not run_ids:
        raise CohortError("complete performance coverage has no authoritative run IDs")
    move_count, classification_count = _derived_row_counts(
        manifest, player, run_ids
    )
    if (move_count, classification_count) != (
        player_plan.game_count,
        player_plan.game_count,
    ):
        raise CohortError("complete derived evidence is required for a profile")

    book = opening_book or load_bundled_lichess_openings()
    if book.corpus_id != manifest.analysis.opening_corpus_id:
        raise CohortError("opening corpus differs from frozen manifest")
    if DEFAULT_MOVE_VOCABULARY.vocabulary_id != manifest.analysis.move_vocabulary_id:
        raise CohortError("move vocabulary differs from frozen manifest")
    selection = ProfileAdapterSelection(
        source_run_ids=run_ids,
        tracked_username=player.username,
        expected_engine_config_id=manifest.engine.contract.config_id,
        move_vocabulary_id=manifest.analysis.move_vocabulary_id,
        opening_corpus_id=manifest.analysis.opening_corpus_id,
        expected_rated=True,
    )
    try:
        return build_player_profile_evidence(
            player.store_path,
            selection=selection,
            opening_book=book,
            profile_bounds=_profile_bounds(manifest, player_plan),
        )
    except Exception as exc:
        raise CohortError(
            f"profile evidence failed exact verification for {player.username}"
        ) from exc


def _aggregate_profile_counts(
    statuses: Sequence[CohortPlayerStatus],
) -> CohortProfileCounts | None:
    if not statuses or any(item.profile_counts is None for item in statuses):
        return None
    counts = tuple(item.profile_counts for item in statuses)
    assert all(item is not None for item in counts)
    return CohortProfileCounts(
        verified_games=sum(item.verified_games for item in counts if item is not None),
        included_games=sum(item.included_games for item in counts if item is not None),
        excluded_games=sum(item.excluded_games for item in counts if item is not None),
        retrospective_selected_ratings=sum(
            item.retrospective_selected_ratings
            for item in counts
            if item is not None
        ),
        retrospective_missing_ratings=sum(
            item.retrospective_missing_ratings
            for item in counts
            if item is not None
        ),
        operational_selected_ratings=sum(
            item.operational_selected_ratings
            for item in counts
            if item is not None
        ),
        operational_missing_ratings=sum(
            item.operational_missing_ratings
            for item in counts
            if item is not None
        ),
        indexed_rating_work=sum(
            item.indexed_rating_work for item in counts if item is not None
        ),
    )


def _artifact_bytes(
    mapping: Mapping[str, object],
    *,
    maximum: int = MAX_COHORT_OUTPUT_BYTES,
) -> bytes:
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > maximum:
        raise CohortError("cohort JSON artifact exceeds its byte bound")
    return raw


def _existing_artifact_is_exact(
    path: Path,
    mapping: Mapping[str, object],
    *,
    maximum: int = MAX_COHORT_OUTPUT_BYTES,
) -> bool:
    raw = _artifact_bytes(mapping, maximum=maximum)
    return _existing_artifact_bytes_are_exact(path, raw, maximum=maximum)


def _existing_artifact_bytes_are_exact(
    path: Path,
    raw: bytes,
    *,
    maximum: int,
) -> bool:
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= maximum:
        raise CohortError("cohort JSON artifact exceeds its byte bound")
    current = path.parent
    missing_parent = False
    while True:
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            missing_parent = True
        except OSError as exc:
            raise CohortError(f"output parent is unavailable: {current}") from exc
        else:
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                raise CohortError("output path has a symlink or non-directory parent")
        if current.parent == current:
            break
        current = current.parent
    if missing_parent:
        return False
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise CohortError(f"existing output cannot be opened directly: {path}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise CohortError("existing output must be a direct regular file")
        if stat.S_IMODE(before.st_mode) != 0o600:
            raise CohortError("existing output must have exact mode 0600")
        if not 1 <= before.st_size <= maximum:
            raise CohortError("existing output size is outside its bound")
        if before.st_size != len(raw):
            raise CohortError(f"existing output conflicts: {path}")
        chunks: list[bytes] = []
        remaining = before.st_size + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        body = b"".join(chunks)
        after = os.fstat(descriptor)
        stable_before = (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
        )
        stable_after = (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
        )
        if stable_after != stable_before:
            raise CohortError("existing output changed while being verified")
        if body != raw:
            raise CohortError(f"existing output conflicts: {path}")
        try:
            rebound_descriptor = os.open(path, flags)
        except OSError as exc:
            raise CohortError(
                "existing output pathname changed while being verified"
            ) from exc
        try:
            rebound = os.fstat(rebound_descriptor)
            try:
                pathname = os.lstat(path)
            except OSError as exc:
                raise CohortError(
                    "existing output pathname changed while being verified"
                ) from exc
            rebound_identity = (
                rebound.st_dev,
                rebound.st_ino,
                rebound.st_mode,
                rebound.st_size,
                rebound.st_mtime_ns,
            )
            pathname_identity = (
                pathname.st_dev,
                pathname.st_ino,
                pathname.st_mode,
                pathname.st_size,
                pathname.st_mtime_ns,
            )
            if (
                not stat.S_ISREG(pathname.st_mode)
                or stat.S_ISLNK(pathname.st_mode)
                or rebound_identity != stable_after
                or pathname_identity != stable_after
            ):
                raise CohortError(
                    "existing output pathname changed while being verified"
                )
        finally:
            os.close(rebound_descriptor)
        return True
    finally:
        os.close(descriptor)


def _cohort_report_artifact(
    manifest: CohortManifest,
    plan: CohortPlan,
    player_statuses: Sequence[CohortPlayerStatus],
) -> tuple[str, Path, dict[str, object]]:
    plans = {item.username: item for item in plan.players}
    report_rows: list[dict[str, object]] = []
    for status_row in player_statuses:
        if status_row.report_id is None or status_row.report_path is None:
            raise CohortError("cohort report requires every exact player report")
        report_rows.append(
            {
                "game_count": plans[status_row.username].game_count,
                "report_id": status_row.report_id,
                "report_path": str(status_row.report_path),
                "run_ids": list(status_row.run_ids),
                "username": status_row.username,
            }
        )
    payload: dict[str, object] = {
        "claim_boundary": (
            "retrospective descriptive evidence; no tournament matchup "
            "probability or operational historical-availability claim"
        ),
        "cohort_key": manifest.cohort_key,
        "engine_config_id": manifest.engine.contract.config_id,
        "manifest_id": manifest.manifest_id,
        "players": report_rows,
        "profile": {
            "reason_code": "complete_rated_game_partition_not_implemented_v1",
            "state": "unsupported",
        },
        "comparison": {
            "reason_code": "pregame_ratings_and_fitted_calibration_required_v1",
            "state": "unsupported",
        },
        "report_version": COHORT_REPORT_VERSION,
    }
    report_id = semantic_id("chess-cohort-report-v1", payload)
    path = (
        manifest.output_directory
        / f"{manifest.cohort_key}-{manifest.manifest_id.split(':', 1)[1]}-cohort.json"
    )
    return report_id, path, {"report_id": report_id, **payload}


def inspect_cohort_status(
    manifest: CohortManifest,
    plan: CohortPlan | None = None,
    *,
    opening_book: OpeningBook | None = None,
) -> CohortStatus:
    uses_source_replayed = _manifest_uses_source_replayed_persistence(manifest)
    routed_windows: dict[tuple[object, ...], object] = {}
    expected_run_versions: dict[str, int] | None = None
    if uses_source_replayed:
        _, routed_plan, routed_windows, expected_run_versions = (
            _source_replayed_plan_context(manifest)
        )
        if plan is not None and plan != routed_plan:
            raise CohortError(
                "cohort plan differs from the source-replayed performance plan"
            )
        plan = routed_plan
    else:
        plan = plan or build_cohort_plan(manifest)
    if plan.manifest_id != manifest.manifest_id:
        raise CohortError("cohort plan does not belong to the manifest")
    statuses: list[CohortPlayerStatus] = []
    player_by_username = {item.username: item for item in manifest.players}
    profile_book = opening_book
    for player_plan in plan.players:
        player = player_by_username[player_plan.username]
        windows: list[CohortWindowStatus] = []
        for window in player_plan.windows:
            if uses_source_replayed:
                key = (
                    player.username,
                    window.source.bundle_id,
                    window.game_offset,
                    window.max_games,
                    window.game_ids,
                )
                routed_window = routed_windows.get(key)
                if routed_window is None:
                    raise CohortError(
                        "routed status window differs from cohort planning"
                    )
                pending_game_ids = getattr(
                    routed_window, "pending_game_ids", None
                )
                selected_game_ids = getattr(
                    routed_window, "selected_game_ids", None
                )
                if (
                    not isinstance(pending_game_ids, tuple)
                    or selected_game_ids != window.game_ids
                ):
                    raise CohortError("routed status window evidence is malformed")
                selected_count = len(selected_game_ids)
                pending = len(pending_game_ids)
            else:
                batch = plan_performance_batch(
                    player.store_path,
                    username=player.username,
                    acquisition_id=window.source.json_acquisition_id,
                    engine_contract=manifest.engine.contract,
                    source_selector=PerformanceSourceSelector(
                        bundle_id=window.source.bundle_id,
                        pgn_acquisition_id=window.source.pgn_acquisition_id,
                    ),
                    game_offset=window.game_offset,
                    max_games=window.max_games,
                )
                if (
                    tuple(item.source_game_id for item in batch.selected_games)
                    != window.game_ids
                ):
                    raise CohortError("performance plan changed after cohort planning")
                selected_count = len(batch.selected_games)
                pending = len(batch.pending_games)
            windows.append(
                CohortWindowStatus(
                    window_id=window.window_id,
                    state="complete" if pending == 0 else "ready",
                    selected_games=selected_count,
                    completed_games=selected_count - pending,
                    pending_games=pending,
                )
            )
        all_complete = all(item.state == "complete" for item in windows)
        run_ids = _provenance_run_ids(
            manifest,
            player,
            expected_run_versions=expected_run_versions,
        )
        derived_state = "blocked"
        report_state = "blocked"
        report_id: str | None = None
        report_path: Path | None = None
        profile_state = "blocked"
        profile_reason = "derived_evidence_required_for_profile"
        profile_artifact_id: str | None = None
        profile_artifact_path: Path | None = None
        profile_counts: CohortProfileCounts | None = None
        if not all_complete:
            state = "performance_ready"
            reason_codes = ("performance_resume_required",)
        else:
            if not run_ids:
                raise CohortError(
                    "complete performance coverage has no authoritative run IDs"
                )
            move_count, classification_count = _derived_row_counts(
                manifest, player, run_ids
            )
            expected_games = player_plan.game_count
            if (
                move_count > expected_games
                or classification_count > expected_games
            ):
                raise CohortError("derived evidence cardinality exceeds cohort games")
            if (move_count, classification_count) != (
                expected_games,
                expected_games,
            ):
                state = "performance_complete"
                derived_state = "ready"
                reason_codes = (
                    "performance_complete",
                    "derived_evidence_replay_required",
                )
            else:
                derived_state = "complete"
                report_id, report_path, report_mapping = _player_report_artifact(
                    manifest, player, player_plan, run_ids
                )
                try:
                    if profile_book is None:
                        profile_book = load_bundled_lichess_openings()
                    if profile_book.corpus_id != manifest.analysis.opening_corpus_id:
                        raise CohortError("opening corpus differs from frozen manifest")
                    (
                        profile_artifact_id,
                        profile_artifact_path,
                        profile_rendered,
                        profile_counts,
                    ) = _player_profile_artifact(
                        manifest,
                        player,
                        player_plan,
                        run_ids,
                        profile_book,
                    )
                except Exception:
                    profile_state = "error"
                    profile_reason = "profile_evidence_verification_failed"
                else:
                    if _existing_artifact_bytes_are_exact(
                        profile_artifact_path,
                        profile_rendered,
                        maximum=MAX_COHORT_PROFILE_OUTPUT_BYTES,
                    ):
                        profile_state = "complete"
                        profile_reason = "profile_evidence_complete"
                    else:
                        profile_state = "ready"
                        profile_reason = "profile_evidence_output_required"
                report_complete = _existing_artifact_is_exact(
                    report_path, report_mapping
                )
                if report_complete:
                    state = "analysis_complete"
                    report_state = "complete"
                    reason_codes = (
                        "performance_complete",
                        "derived_evidence_complete",
                        "report_complete",
                    )
                else:
                    state = "derived_complete"
                    report_state = "ready"
                    reason_codes = (
                        "performance_complete",
                        "derived_evidence_complete",
                        "report_output_required",
                    )
        statuses.append(
            CohortPlayerStatus(
                username=player.username,
                state=state,
                performance_state="complete" if all_complete else "ready",
                derived_state=derived_state,
                report_state=report_state,
                windows=tuple(windows),
                run_ids=run_ids,
                reason_codes=reason_codes,
                report_id=report_id,
                report_path=report_path,
                profile_state=profile_state,
                profile_reason=profile_reason,
                profile_artifact_id=profile_artifact_id,
                profile_artifact_path=profile_artifact_path,
                profile_counts=profile_counts,
            )
        )
    report_state = "blocked"
    report_reason = "player_reports_required"
    report_id: str | None = None
    report_path: Path | None = None
    if statuses and all(item.report_state == "complete" for item in statuses):
        report_id, report_path, report_mapping = _cohort_report_artifact(
            manifest, plan, statuses
        )
        if _existing_artifact_is_exact(report_path, report_mapping):
            report_state = "complete"
            report_reason = "cohort_report_complete"
        else:
            report_state = "ready"
            report_reason = "cohort_report_output_required"
    profile_counts = _aggregate_profile_counts(statuses)
    if any(item.profile_state == "error" for item in statuses):
        profile_state = "error"
        profile_reason = "player_profile_evidence_verification_failed"
    elif statuses and all(item.profile_state == "complete" for item in statuses):
        profile_state = "complete"
        profile_reason = "player_profile_evidence_complete"
    elif statuses and all(
        item.profile_state in {"ready", "complete"} for item in statuses
    ):
        profile_state = "ready"
        profile_reason = "player_profile_evidence_outputs_required"
    else:
        profile_state = "blocked"
        profile_reason = "player_derived_evidence_required_for_profiles"
    return CohortStatus(
        manifest_id=manifest.manifest_id,
        plan_id=plan.plan_id,
        players=tuple(statuses),
        report_state=report_state,
        report_reason=report_reason,
        report_id=report_id,
        report_path=report_path,
        profile_state=profile_state,
        profile_reason=profile_reason,
        profile_counts=profile_counts,
    )


def _require_projected_run_capacity(
    manifest: CohortManifest, status_value: CohortStatus
) -> None:
    for player in status_value.players:
        projected_new_runs = sum(item.pending_games > 0 for item in player.windows)
        projected_total = len(player.run_ids) + projected_new_runs
        if projected_total > manifest.analysis.max_runs_per_player:
            raise CohortError(
                f"projected authoritative run count for {player.username} "
                "exceeds max_runs_per_player"
            )


@dataclass(frozen=True, slots=True)
class CohortExecutionPermissions:
    allow_engine_writes: bool = False
    allow_derived_writes: bool = False
    allow_output_writes: bool = False
    allow_profile_writes: bool = False

    def __post_init__(self) -> None:
        if any(
            type(item) is not bool
            for item in (
                self.allow_engine_writes,
                self.allow_derived_writes,
                self.allow_output_writes,
                self.allow_profile_writes,
            )
        ):
            raise CohortError("cohort permissions must be booleans")


class PerformanceEngineContextFactory(Protocol):
    def __call__(
        self, config: StockfishConfig
    ) -> AbstractContextManager[CompleteStockfishPerformanceEngine]: ...


@dataclass(frozen=True, slots=True)
class CohortPlayerExecution:
    username: str
    performance_results: tuple[
        PerformanceRecordResult | PerformanceSourceRecordResult, ...
    ]
    run_ids: tuple[str, ...]
    derived_inserted_games: int
    derived_existing_games: int
    report_id: str | None
    report_path: Path | None
    profile_state: str
    profile_reason: str
    profile_artifact_id: str | None
    profile_artifact_path: Path | None
    profile_counts: CohortProfileCounts | None

    def to_mapping(self) -> dict[str, object]:
        performance_batches: list[dict[str, object]] = []
        for item in self.performance_results:
            row: dict[str, object] = {
                "already_completed_count": item.already_completed_count,
                "analysed_game_count": item.analysed_game_count,
                "config_id": item.config_id,
                "run_id": item.run_id,
                "selected_game_count": item.selected_game_count,
            }
            if isinstance(item, PerformanceSourceRecordResult):
                row.update(
                    {
                        "chronology_overlap_pair_count": (
                            item.chronology_overlap_pair_count
                        ),
                        "excluded_game_count": item.excluded_game_count,
                        "source_bundle_receipt_id": (
                            item.source_bundle_receipt_id
                        ),
                    }
                )
            performance_batches.append(row)
        return {
            "derived_existing_games": self.derived_existing_games,
            "derived_inserted_games": self.derived_inserted_games,
            "performance_batches": performance_batches,
            "report_id": self.report_id,
            "report_path": str(self.report_path) if self.report_path else None,
            "profile": {
                "artifact_id": self.profile_artifact_id,
                "artifact_path": (
                    str(self.profile_artifact_path)
                    if self.profile_artifact_path
                    else None
                ),
                "counts": (
                    self.profile_counts.to_mapping()
                    if self.profile_counts is not None
                    else None
                ),
                "reason_code": self.profile_reason,
                "state": self.profile_state,
            },
            "run_ids": list(self.run_ids),
            "username": self.username,
        }


@dataclass(frozen=True, slots=True)
class CohortExecutionResult:
    manifest_id: str
    plan_id: str
    mode: str
    players: tuple[CohortPlayerExecution, ...]
    final_report_id: str | None
    final_report_path: Path | None
    status: CohortStatus
    performance_routing_plan: object | None = None

    def __post_init__(self) -> None:
        if self.performance_routing_plan is None:
            return
        from probability_lab.cohort_performance_routing import (
            CohortPerformancePlan,
            _cohort_plan_view_from_validated,
            validate_cohort_performance_plan,
        )

        if not isinstance(self.performance_routing_plan, CohortPerformancePlan):
            raise CohortError("cohort execution routing plan is not typed")
        validate_cohort_performance_plan(self.performance_routing_plan)
        view = _cohort_plan_view_from_validated(self.performance_routing_plan)
        replayed_status = inspect_cohort_status(
            self.performance_routing_plan.manifest,
            view,
        )
        if (
            self.performance_routing_plan.manifest.manifest_id != self.manifest_id
            or view.plan_id != self.plan_id
            or self.status.manifest_id != self.manifest_id
            or self.status.plan_id != self.plan_id
            or self.status != replayed_status
        ):
            raise CohortError(
                "cohort execution routing plan differs from its public result"
            )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        mapping: dict[str, object] = {
            "final_report_id": self.final_report_id,
            "final_report_path": (
                str(self.final_report_path) if self.final_report_path else None
            ),
            "manifest_id": self.manifest_id,
            "mode": self.mode,
            "plan_id": self.plan_id,
            "players": [item.to_mapping() for item in self.players],
            "status": self.status.to_mapping(),
        }
        if self.performance_routing_plan is not None:
            mapping["performance_routing"] = {
                "current_source_and_status_replay_validated": True,
                "execution_history_claimed": False,
                "plan_id": self.performance_routing_plan._unchecked_plan_id,
                "policy_id": self.performance_routing_plan.policy.policy_id,
            }
        return mapping


def _verify_frozen_manifest(path: Path, manifest: CohortManifest) -> None:
    loaded = load_cohort_manifest(path)
    if loaded != manifest or loaded.manifest_id != manifest.manifest_id:
        raise CohortError("frozen cohort manifest differs from execution input")


def _default_engine_factory(
    config: StockfishConfig,
    *,
    wdl_loss_thresholds: tuple[int, ...] = DEFAULT_WDL_LOSS_THRESHOLDS,
    winning_expectation_millionths: int = DEFAULT_WINNING_EXPECTATION,
) -> AbstractContextManager[CompleteStockfishPerformanceEngine]:
    return CompleteStockfishPerformanceEngine(
        config,
        wdl_loss_thresholds=wdl_loss_thresholds,
        winning_expectation_millionths=winning_expectation_millionths,
    )


def _write_json_artifact(
    path: Path,
    mapping: Mapping[str, object],
    *,
    maximum: int = MAX_COHORT_OUTPUT_BYTES,
) -> int:
    raw = _artifact_bytes(mapping, maximum=maximum)
    if _existing_artifact_is_exact(path, mapping, maximum=maximum):
        return 0
    _write_exclusive(path, raw, maximum=maximum)
    return len(raw)


def _write_profile_artifact(path: Path, rendered: bytes) -> int:
    if _existing_artifact_bytes_are_exact(
        path,
        rendered,
        maximum=MAX_COHORT_PROFILE_OUTPUT_BYTES,
    ):
        return 0
    _write_exclusive(
        path,
        rendered,
        maximum=MAX_COHORT_PROFILE_OUTPUT_BYTES,
    )
    return len(rendered)


def execute_cohort(
    manifest: CohortManifest,
    *,
    frozen_manifest_path: Path,
    permissions: CohortExecutionPermissions = CohortExecutionPermissions(),
    engine_factory: PerformanceEngineContextFactory = _default_engine_factory,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    opening_book: OpeningBook | None = None,
) -> CohortExecutionResult:
    """Resume the exact cohort; dry-run is the default and performs no writes."""

    _verify_frozen_manifest(frozen_manifest_path, manifest)
    uses_source_replayed = _manifest_uses_source_replayed_persistence(manifest)
    performance_plan: object | None = None
    if uses_source_replayed:
        performance_plan, plan, _, _ = _source_replayed_plan_context(manifest)
    else:
        plan = build_cohort_plan(manifest)
    initial_status = inspect_cohort_status(
        manifest, plan, opening_book=opening_book
    )
    _require_projected_run_capacity(manifest, initial_status)
    has_write_permission = any(
        (
            permissions.allow_engine_writes,
            permissions.allow_derived_writes,
            permissions.allow_output_writes,
            permissions.allow_profile_writes,
        )
    )
    if not has_write_permission:
        return CohortExecutionResult(
            manifest_id=manifest.manifest_id,
            plan_id=plan.plan_id,
            mode="dry-run-read-only",
            players=tuple(
                CohortPlayerExecution(
                    username=item.username,
                    performance_results=(),
                    run_ids=item.run_ids,
                    derived_inserted_games=0,
                    derived_existing_games=0,
                    report_id=item.report_id,
                    report_path=item.report_path,
                    profile_state=item.profile_state,
                    profile_reason=item.profile_reason,
                    profile_artifact_id=item.profile_artifact_id,
                    profile_artifact_path=item.profile_artifact_path,
                    profile_counts=item.profile_counts,
                )
                for item in initial_status.players
            ),
            final_report_id=initial_status.report_id,
            final_report_path=initial_status.report_path,
            status=initial_status,
            performance_routing_plan=performance_plan,
        )

    book = opening_book or load_bundled_lichess_openings()
    if book.corpus_id != manifest.analysis.opening_corpus_id:
        raise CohortError("opening corpus differs from frozen manifest")
    if DEFAULT_MOVE_VOCABULARY.vocabulary_id != manifest.analysis.move_vocabulary_id:
        raise CohortError("move vocabulary differs from frozen manifest")
    if permissions.allow_output_writes or permissions.allow_profile_writes:
        _require_direct_parents(
            manifest.output_directory / ".cohort-output-preflight"
        )

    player_by_username = {item.username: item for item in manifest.players}
    performance_results: dict[
        str, list[PerformanceRecordResult | PerformanceSourceRecordResult]
    ] = {
        item.username: [] for item in manifest.players
    }
    has_pending_performance = any(
        window.pending_games
        for player_status in initial_status.players
        for window in player_status.windows
    )
    if permissions.allow_engine_writes and has_pending_performance:
        if uses_source_replayed:
            from probability_lab.cohort_performance_routing import (
                LEGACY_PERFORMANCE_PERSISTENCE_V1,
                CohortPerformanceExecutionPermissions,
                execute_cohort_performance,
            )

            def routed_engine_factory(
                config: StockfishConfig,
            ) -> AbstractContextManager[CompleteStockfishPerformanceEngine]:
                if engine_factory is _default_engine_factory:
                    return _default_engine_factory(
                        config,
                        wdl_loss_thresholds=(
                            manifest.engine.contract.wdl_loss_thresholds
                        ),
                        winning_expectation_millionths=(
                            manifest.engine.contract.winning_expectation_millionths
                        ),
                    )
                return engine_factory(config)

            routed_execution = execute_cohort_performance(
                manifest,
                frozen_manifest_path=frozen_manifest_path,
                permissions=CohortPerformanceExecutionPermissions(
                    allow_engine_writes=True
                ),
                engine_factory=routed_engine_factory,
                clock=clock,
            )
            performance_plan = routed_execution.plan
            for outcome in routed_execution.executions:
                if outcome.persistence_route == LEGACY_PERFORMANCE_PERSISTENCE_V1:
                    result: PerformanceRecordResult | PerformanceSourceRecordResult = (
                        PerformanceRecordResult(
                            run_id=outcome.run_id,
                            config_id=outcome.config_id,
                            selected_game_count=outcome.selected_game_count,
                            analysed_game_count=outcome.analysed_game_count,
                            already_completed_count=(
                                outcome.already_completed_count
                            ),
                            inserted_run=outcome.inserted_run,
                            inserted_positions=outcome.inserted_positions,
                            inserted_transitions=outcome.inserted_transitions,
                            inserted_player_summaries=(
                                outcome.inserted_player_summaries
                            ),
                        )
                    )
                else:
                    if outcome.source_bundle_receipt_id is None:
                        raise CohortError(
                            "v2 cohort execution omitted its source receipt"
                        )
                    result = PerformanceSourceRecordResult(
                        run_id=outcome.run_id,
                        config_id=outcome.config_id,
                        source_bundle_receipt_id=(
                            outcome.source_bundle_receipt_id
                        ),
                        selected_game_count=outcome.selected_game_count,
                        analysed_game_count=outcome.analysed_game_count,
                        already_completed_count=outcome.already_completed_count,
                        excluded_game_count=outcome.excluded_game_count,
                        chronology_overlap_pair_count=(
                            outcome.chronology_overlap_pair_count
                        ),
                        inserted_run=outcome.inserted_run,
                        inserted_positions=outcome.inserted_positions,
                        inserted_transitions=outcome.inserted_transitions,
                        inserted_player_summaries=(
                            outcome.inserted_player_summaries
                        ),
                    )
                performance_results[outcome.username].append(result)
        else:
            config = StockfishConfig(
                engine_path=Path(manifest.engine.contract.engine_resolved_path),
                node_limit=manifest.engine.contract.node_limit,
                hash_mebibytes=manifest.engine.contract.hash_mebibytes,
                timeout_seconds=manifest.engine.timeout_seconds,
            )
            engine_context = (
                _default_engine_factory(
                    config,
                    wdl_loss_thresholds=(
                        manifest.engine.contract.wdl_loss_thresholds
                    ),
                    winning_expectation_millionths=(
                        manifest.engine.contract.winning_expectation_millionths
                    ),
                )
                if engine_factory is _default_engine_factory
                else engine_factory(config)
            )
            with engine_context as engine:
                if engine.contract != manifest.engine.contract:
                    raise CohortError(
                        "runtime engine contract differs from frozen manifest"
                    )
                for player_plan in plan.players:
                    player = player_by_username[player_plan.username]
                    for window in player_plan.windows:
                        result = run_performance_batch(
                            player.store_path,
                            username=player.username,
                            acquisition_id=window.source.json_acquisition_id,
                            source_selector=PerformanceSourceSelector(
                                bundle_id=window.source.bundle_id,
                                pgn_acquisition_id=(
                                    window.source.pgn_acquisition_id
                                ),
                            ),
                            engine=engine,
                            clock=clock,
                            game_offset=window.game_offset,
                            max_games=window.max_games,
                        )
                        performance_results[player.username].append(result)

    after_performance = inspect_cohort_status(
        manifest, plan, opening_book=book
    )
    _require_projected_run_capacity(manifest, after_performance)
    if any(item.performance_state != "complete" for item in after_performance.players):
        if (
            permissions.allow_derived_writes
            or permissions.allow_output_writes
            or permissions.allow_profile_writes
        ):
            raise CohortError(
                "derived/output/profile writes require complete performance coverage"
            )
        return CohortExecutionResult(
            manifest_id=manifest.manifest_id,
            plan_id=plan.plan_id,
            mode="performance-progress",
            players=tuple(
                CohortPlayerExecution(
                    username=item.username,
                    performance_results=tuple(performance_results[item.username]),
                    run_ids=item.run_ids,
                    derived_inserted_games=0,
                    derived_existing_games=0,
                    report_id=None,
                    report_path=None,
                    profile_state=item.profile_state,
                    profile_reason=item.profile_reason,
                    profile_artifact_id=item.profile_artifact_id,
                    profile_artifact_path=item.profile_artifact_path,
                    profile_counts=item.profile_counts,
                )
                for item in after_performance.players
            ),
            final_report_id=None,
            final_report_path=None,
            status=after_performance,
            performance_routing_plan=performance_plan,
        )

    executions: list[CohortPlayerExecution] = []
    for player_status in after_performance.players:
        player = player_by_username[player_status.username]
        run_ids = player_status.run_ids
        if not run_ids:
            raise CohortError("complete performance coverage has no authoritative run IDs")
        inserted_games = 0
        existing_games = 0
        if permissions.allow_derived_writes:
            derived = run_analysis_pipeline(
                player.store_path,
                run_ids=run_ids,
                opening_book=book,
                move_vocabulary=DEFAULT_MOVE_VOCABULARY,
                clock=clock,
                replay_bounds=PerformanceReplayBounds(
                    max_games=max(1, next(
                        item.game_count
                        for item in plan.players
                        if item.username == player.username
                    )),
                    max_positions=max(2, next(
                        item.position_count
                        for item in plan.players
                        if item.username == player.username
                    )),
                    max_transitions=max(1, next(
                        item.position_count - item.game_count
                        for item in plan.players
                        if item.username == player.username
                    )),
                ),
            )
            if derived.error_games:
                raise CohortError(
                    f"derived evidence failed for {derived.error_games} games"
                )
            inserted_games = derived.inserted_games
            existing_games = derived.existing_games
        derived_available = (
            player_status.derived_state == "complete"
            or permissions.allow_derived_writes
        )
        report_id: str | None = None
        report_path: Path | None = None
        profile_artifact_id: str | None = None
        profile_artifact_path: Path | None = None
        if permissions.allow_output_writes and derived_available:
            player_plan = next(
                item for item in plan.players if item.username == player.username
            )
            report_id, report_path, report_mapping = _player_report_artifact(
                manifest,
                player,
                player_plan,
                run_ids,
            )
            _write_json_artifact(report_path, report_mapping)
        if permissions.allow_profile_writes and derived_available:
            player_plan = next(
                item for item in plan.players if item.username == player.username
            )
            (
                profile_artifact_id,
                profile_artifact_path,
                profile_rendered,
                _profile_counts,
            ) = _player_profile_artifact(
                manifest,
                player,
                player_plan,
                run_ids,
                book,
            )
            _write_profile_artifact(
                profile_artifact_path,
                profile_rendered,
            )
        executions.append(
            CohortPlayerExecution(
                username=player.username,
                performance_results=tuple(performance_results[player.username]),
                run_ids=run_ids,
                derived_inserted_games=inserted_games,
                derived_existing_games=existing_games,
                report_id=report_id,
                report_path=report_path,
                profile_state=player_status.profile_state,
                profile_reason=player_status.profile_reason,
                profile_artifact_id=profile_artifact_id,
                profile_artifact_path=profile_artifact_path,
                profile_counts=player_status.profile_counts,
            )
        )

    final_report_id: str | None = None
    final_report_path: Path | None = None
    if permissions.allow_output_writes:
        player_report_status = inspect_cohort_status(
            manifest, plan, opening_book=book
        )
        if all(
            item.report_state == "complete"
            for item in player_report_status.players
        ):
            (
                final_report_id,
                final_report_path,
                final_report_mapping,
            ) = _cohort_report_artifact(
                manifest,
                plan,
                player_report_status.players,
            )
            _write_json_artifact(final_report_path, final_report_mapping)
    final_status = inspect_cohort_status(
        manifest, plan, opening_book=book
    )
    if final_status.report_state == "complete":
        final_report_id = final_status.report_id
        final_report_path = final_status.report_path
    final_player_status = {item.username: item for item in final_status.players}
    executions = [
        CohortPlayerExecution(
            username=item.username,
            performance_results=item.performance_results,
            run_ids=item.run_ids,
            derived_inserted_games=item.derived_inserted_games,
            derived_existing_games=item.derived_existing_games,
            report_id=final_player_status[item.username].report_id,
            report_path=final_player_status[item.username].report_path,
            profile_state=final_player_status[item.username].profile_state,
            profile_reason=final_player_status[item.username].profile_reason,
            profile_artifact_id=(
                final_player_status[item.username].profile_artifact_id
            ),
            profile_artifact_path=(
                final_player_status[item.username].profile_artifact_path
            ),
            profile_counts=final_player_status[item.username].profile_counts,
        )
        for item in executions
    ]
    return CohortExecutionResult(
        manifest_id=manifest.manifest_id,
        plan_id=plan.plan_id,
        mode="explicit-resumable-cohort-execution",
        players=tuple(executions),
        final_report_id=final_report_id,
        final_report_path=final_report_path,
        status=final_status,
        performance_routing_plan=performance_plan,
    )


__all__ = [
    "COHORT_MANIFEST_VERSION",
    "COHORT_REPORT_VERSION",
    "MAX_COHORT_PROFILE_OUTPUT_BYTES",
    "CohortAnalysis",
    "CohortBatchWindow",
    "CohortEngine",
    "CohortError",
    "CohortExecutionPermissions",
    "CohortExecutionResult",
    "CohortManifest",
    "CohortPlan",
    "CohortPlayer",
    "CohortPlayerPlan",
    "CohortSource",
    "CohortStatus",
    "build_cohort_player_profile_evidence",
    "build_cohort_plan",
    "build_cohort_manifest_from_resolved_sources",
    "execute_cohort",
    "inspect_cohort_status",
    "load_cohort_manifest",
    "parse_cohort_manifest",
    "parse_cohort_engine",
    "parse_cohort_analysis",
    "render_cohort_manifest",
    "write_cohort_manifest",
]
