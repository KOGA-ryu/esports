"""Leakage-safe Chess.com game adaptation and Stockfish performance features.

The objects in this module are deliberately independent from forecasting. They
describe retrospective post-game evidence whose operational availability also
depends on exact source retrieval and analysis time.
"""

from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Protocol, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import (
    MAX_MONTH_GAMES,
    ChessComResponseError,
)
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
    CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    ChessComBundleContract,
    ChessComBundleContractError,
    resolve_chesscom_bundle_contract,
)
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_nonempty,
    require_utc,
)
from probability_lab.stockfish import (
    PositionEvaluation,
    StockfishConfig,
    StockfishProtocolError,
    StockfishRunner,
    UciGame,
    _BESTMOVE_RE,
    _parse_info,
)
from probability_lab.tactical_pgn import TacticalPgnError, parse_tactical_pgn


PERFORMANCE_CONTRACT_VERSION = "chess-performance-evidence-v1"
PERFORMANCE_ADAPTER_VERSION = "chesscom-v3-performance-adapter-v1"
PERFORMANCE_STOCKFISH_ADAPTER_VERSION = "stockfish-complete-position-v1"
DEFAULT_WDL_LOSS_THRESHOLDS = (25_000, 50_000, 100_000)
DEFAULT_WINNING_EXPECTATION = 750_000
MAX_PERFORMANCE_BATCH_GAMES = 100
MAX_PERFORMANCE_GAME_OFFSET = 10_000
MAX_PERFORMANCE_BATCH_POSITIONS = 5_000
MAX_CHESSCOM_RAW_OBSERVATION_BYTES = 64 * 1024 * 1024
_MAX_PERFORMANCE_SOURCE_STORE_BYTES = 8 * 1024 * 1024 * 1024
_SQLITE_SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")
_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"\\])*)"\]\s*$')
_UCI_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)


class PerformanceEvidenceError(DomainValidationError):
    """A source, engine result, or derived feature violated the contract."""


class PerformanceTrustError(PerformanceEvidenceError):
    """The requested source is not one unambiguous strict v3 pair."""


@dataclass(frozen=True, slots=True)
class PerformanceSourceSelector:
    """Optional exact pair selector for re-observed/corrected source lineages."""

    bundle_id: str | None = None
    pgn_acquisition_id: str | None = None

    def __post_init__(self) -> None:
        if self.bundle_id is None and self.pgn_acquisition_id is None:
            raise PerformanceEvidenceError(
                "source selector requires bundle_id or pgn_acquisition_id"
            )
        for value, name in (
            (self.bundle_id, "bundle_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
        ):
            if value is not None:
                require_nonempty(value, name)


@dataclass(frozen=True, slots=True)
class ValidatedPerformanceGame:
    """One exact strict-v3 Chess.com row plus its normalized UCI mainline."""

    source_game_id: str
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_parser_version: str
    pgn_parser_version: str
    username: str
    canonical_game_url: str
    start_time_utc: datetime
    end_time_utc: datetime
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    start_time_source: str
    rated: bool
    rules: str
    time_class: str
    time_control: str
    white_username: str
    white_rating_postgame_observed: int
    black_username: str
    black_rating_postgame_observed: int
    result: str
    player_color: str
    uci_game: UciGame

    def __post_init__(self) -> None:
        for field in (
            "source_game_id",
            "bundle_id",
            "json_acquisition_id",
            "pgn_acquisition_id",
            "json_parser_version",
            "pgn_parser_version",
            "username",
            "canonical_game_url",
            "start_time_source",
            "rules",
            "time_class",
            "time_control",
            "white_username",
            "black_username",
            "result",
            "player_color",
        ):
            require_nonempty(str(getattr(self, field)), field)
        require_utc(self.start_time_utc, "start_time_utc")
        require_utc(self.end_time_utc, "end_time_utc")
        require_utc(self.json_source_retrieved_at_utc, "json_source_retrieved_at_utc")
        require_utc(self.pgn_source_retrieved_at_utc, "pgn_source_retrieved_at_utc")
        if self.start_time_utc >= self.end_time_utc:
            raise PerformanceEvidenceError("game start must precede game end")
        if (
            self.json_source_retrieved_at_utc < self.end_time_utc
            or self.pgn_source_retrieved_at_utc < self.end_time_utc
        ):
            raise PerformanceEvidenceError("source observation predates game completion")
        if self.rules != "chess":
            raise PerformanceTrustError("performance evidence requires standard chess")
        if self.result not in {"1-0", "0-1", "1/2-1/2"}:
            raise PerformanceEvidenceError("game result is unresolved")
        if self.player_color not in {"white", "black"}:
            raise PerformanceEvidenceError("player_color must be white or black")
        if not isinstance(self.rated, bool):
            raise PerformanceEvidenceError("rated must be boolean")
        for rating, name in (
            (self.white_rating_postgame_observed, "white rating"),
            (self.black_rating_postgame_observed, "black rating"),
        ):
            if (
                isinstance(rating, bool)
                or not isinstance(rating, int)
                or not 1 <= rating <= 9_999
            ):
                raise PerformanceEvidenceError(f"{name} is outside the source bound")
        if self.white_username.casefold() == self.black_username.casefold():
            raise PerformanceEvidenceError("a player cannot play itself")
        expected_player = (
            self.white_username if self.player_color == "white" else self.black_username
        )
        if self.username.casefold() != expected_player.casefold():
            raise PerformanceEvidenceError("player_color does not identify username")
        if self.uci_game.match_id != self.source_game_id:
            raise PerformanceEvidenceError("UCI game does not retain source_game_id")
        if (
            self.uci_game.white_competitor_id != self.white_username.casefold()
            or self.uci_game.black_competitor_id != self.black_username.casefold()
        ):
            raise PerformanceEvidenceError("UCI game does not retain player identities")


@dataclass(frozen=True, slots=True)
class PerformanceSourceExclusion:
    """One standard source game outside the current start-position adapter."""

    source_game_id: str
    canonical_game_url: str
    start_time_utc: datetime
    end_time_utc: datetime
    reason_code: str

    def __post_init__(self) -> None:
        require_nonempty(self.source_game_id, "source_game_id")
        require_nonempty(self.canonical_game_url, "canonical_game_url")
        require_utc(self.start_time_utc, "start_time_utc")
        require_utc(self.end_time_utc, "end_time_utc")
        if self.start_time_utc >= self.end_time_utc:
            raise PerformanceTrustError("excluded game chronology is invalid")
        if self.reason_code != "unsupported_nonstandard_start_position":
            raise PerformanceTrustError("performance source exclusion is unsupported")


@dataclass(frozen=True, slots=True)
class ValidatedPerformanceSourceBundle:
    """One fully replayed source bundle before any engine work is authorized."""

    contract: ChessComBundleContract
    bundle_id: str
    username: str
    year: int
    month: int
    json_acquisition_id: str
    pgn_acquisition_id: str
    admitted_standard_game_count: int
    json_raw_game_count: int
    pgn_raw_game_count: int
    json_quarantined_game_count: int
    pgn_quarantined_game_count: int
    quarantined_source_game_count: int
    chronology_overlap_pair_count: int
    exclusions: tuple[PerformanceSourceExclusion, ...]
    games: tuple[ValidatedPerformanceGame, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.contract, ChessComBundleContract):
            raise PerformanceTrustError("source bundle contract is not typed")
        self.contract.__post_init__()
        try:
            registered_contract = resolve_chesscom_bundle_contract(
                json_parser_version=self.contract.json_parser_version,
                pgn_parser_version=self.contract.pgn_parser_version,
                trust_contract_version=self.contract.trust_contract_version,
                assessor_version=self.contract.assessor_version,
            )
        except ChessComBundleContractError as exc:
            raise PerformanceTrustError(
                "source bundle contract is not registered"
            ) from exc
        if self.contract != registered_contract:
            raise PerformanceTrustError(
                "source bundle contract policy differs from the registry"
            )
        for value, field_name in (
            (self.bundle_id, "bundle_id"),
            (self.username, "username"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
        ):
            require_nonempty(value, field_name)
        if (
            isinstance(self.year, bool)
            or not isinstance(self.year, int)
            or not 2007 <= self.year <= 9999
            or isinstance(self.month, bool)
            or not isinstance(self.month, int)
            or not 1 <= self.month <= 12
        ):
            raise PerformanceTrustError("source bundle month is invalid")
        counts = (
            self.admitted_standard_game_count,
            self.json_raw_game_count,
            self.pgn_raw_game_count,
            self.json_quarantined_game_count,
            self.pgn_quarantined_game_count,
            self.quarantined_source_game_count,
            self.chronology_overlap_pair_count,
        )
        if any(type(value) is not int or value < 0 for value in counts):
            raise PerformanceTrustError("source bundle coverage counts are invalid")
        if not 1 <= self.admitted_standard_game_count <= MAX_MONTH_GAMES:
            raise PerformanceTrustError("source bundle admitted game count is invalid")
        if (
            self.json_raw_game_count
            != self.admitted_standard_game_count
            + self.json_quarantined_game_count
            or self.pgn_raw_game_count
            != self.admitted_standard_game_count
            + self.pgn_quarantined_game_count
        ):
            raise PerformanceTrustError("source bundle coverage is not conserved")
        if not isinstance(self.games, tuple) or not isinstance(self.exclusions, tuple):
            raise PerformanceTrustError("source bundle evidence must use tuples")
        if len(self.games) + len(self.exclusions) != self.admitted_standard_game_count:
            raise PerformanceTrustError("source bundle adaptation is not conserved")
        if self.contract.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
            if (
                self.json_quarantined_game_count != 0
                or self.pgn_quarantined_game_count != 0
                or self.quarantined_source_game_count != 0
            ):
                raise PerformanceTrustError(
                    "legacy source bundle cannot contain quarantined games"
                )
        elif self.contract.source_replay_strategy == CHESSCOM_STANDARD_SUBSET_REPLAY_V1:
            if self.quarantined_source_game_count < 1:
                raise PerformanceTrustError(
                    "subset source bundle requires typed quarantine evidence"
                )
        else:
            raise PerformanceTrustError("source bundle replay strategy is unsupported")
        for game in self.games:
            if isinstance(game, ValidatedPerformanceGame):
                game.__post_init__()
        for exclusion in self.exclusions:
            if isinstance(exclusion, PerformanceSourceExclusion):
                exclusion.__post_init__()
        if any(
            not isinstance(game, ValidatedPerformanceGame)
            or game.bundle_id != self.bundle_id
            or game.username != self.username
            or game.json_acquisition_id != self.json_acquisition_id
            or game.pgn_acquisition_id != self.pgn_acquisition_id
            or game.json_parser_version != self.contract.json_parser_version
            or game.pgn_parser_version != self.contract.pgn_parser_version
            for game in self.games
        ):
            raise PerformanceTrustError("source bundle game lineage is inconsistent")
        if any(
            (item.end_time_utc.year, item.end_time_utc.month)
            != (self.year, self.month)
            for item in (*self.games, *self.exclusions)
        ):
            raise PerformanceTrustError("source bundle game is outside its month")
        if any(
            not isinstance(exclusion, PerformanceSourceExclusion)
            for exclusion in self.exclusions
        ):
            raise PerformanceTrustError("source bundle exclusion is not typed")
        expected = tuple(
            sorted(
                self.games,
                key=lambda game: (
                    game.start_time_utc,
                    game.end_time_utc,
                    game.source_game_id,
                ),
            )
        )
        if self.games != expected or len(
            {game.source_game_id for game in self.games}
        ) != len(self.games):
            raise PerformanceTrustError("source bundle game order or identity is invalid")
        expected_exclusions = tuple(
            sorted(
                self.exclusions,
                key=lambda item: (
                    item.start_time_utc,
                    item.end_time_utc,
                    item.source_game_id,
                ),
            )
        )
        excluded_ids = {item.source_game_id for item in self.exclusions}
        if (
            self.exclusions != expected_exclusions
            or len(excluded_ids) != len(self.exclusions)
            or excluded_ids & {game.source_game_id for game in self.games}
        ):
            raise PerformanceTrustError(
                "source bundle exclusion order or identity is invalid"
            )
        if self.chronology_overlap_pair_count != _chronology_overlap_pair_count(
            self.games
        ):
            raise PerformanceTrustError(
                "source bundle chronology overlap audit is inconsistent"
            )


@dataclass(frozen=True, slots=True)
class _ValidatedPerformanceInventoryReceipt:
    """Private exact inventory lineage returned by the same full replay."""

    bundle_id: str
    username: str
    year: int
    month: int
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_hash: str
    pgn_content_hash: str
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    game_count: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.bundle_id, "inventory receipt bundle_id"),
            (self.username, "inventory receipt username"),
            (self.json_acquisition_id, "inventory receipt json acquisition"),
            (self.pgn_acquisition_id, "inventory receipt pgn acquisition"),
        ):
            require_nonempty(value, name)
        if (
            type(self.year) is not int
            or not 2007 <= self.year <= 9999
            or type(self.month) is not int
            or not 1 <= self.month <= 12
            or type(self.game_count) is not int
            or not 1 <= self.game_count <= MAX_MONTH_GAMES
        ):
            raise PerformanceTrustError(
                "performance inventory receipt bounds are invalid"
            )
        for value in (self.json_content_hash, self.pgn_content_hash):
            if (
                not isinstance(value, str)
                or re.fullmatch(r"[0-9a-f]{64}", value) is None
            ):
                raise PerformanceTrustError(
                    "performance inventory receipt content hash is invalid"
                )
        require_utc(
            self.json_retrieved_at_utc,
            "inventory receipt JSON retrieval",
        )
        require_utc(
            self.pgn_retrieved_at_utc,
            "inventory receipt PGN retrieval",
        )


def _chronology_overlap_pair_count(
    games: Sequence[ValidatedPerformanceGame],
) -> int:
    """Count exact overlapping/equal-boundary pairs in chronological order."""

    count = 0
    for index, game in enumerate(games):
        for later in games[index + 1 :]:
            if later.start_time_utc > game.end_time_utc:
                break
            count += 1
    return count


@dataclass(frozen=True, slots=True)
class PerformancePosition:
    source_game_id: str
    position_index: int
    fen: str
    side_to_move: str
    score_kind: str
    centipawns_white: int | None
    mate_for_white: int | None
    wdl_white: tuple[int, int, int]
    best_move_uci: str | None
    depth: int
    selective_depth: int
    nodes: int
    pv_uci: str
    terminal: bool = False

    def __post_init__(self) -> None:
        require_nonempty(self.source_game_id, "source_game_id")
        require_nonempty(self.fen, "fen")
        if self.position_index < 0:
            raise PerformanceEvidenceError("position_index cannot be negative")
        if self.side_to_move not in {"white", "black"}:
            raise PerformanceEvidenceError("position side_to_move is invalid")
        if self.score_kind not in {"cp", "mate", "terminal_mate", "terminal_draw"}:
            raise PerformanceEvidenceError("position score_kind is invalid")
        if len(self.wdl_white) != 3 or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in self.wdl_white
        ) or sum(self.wdl_white) != 1000:
            raise PerformanceEvidenceError("position WDL must be three per-mille values")
        if self.best_move_uci is not None and not _UCI_MOVE_RE.fullmatch(
            self.best_move_uci
        ):
            raise PerformanceEvidenceError("position best move is not UCI")
        if self.depth < 0 or self.selective_depth < 0 or self.nodes < 0:
            raise PerformanceEvidenceError("position engine counters cannot be negative")
        if self.terminal != (self.score_kind in {"terminal_mate", "terminal_draw"}):
            raise PerformanceEvidenceError("terminal position classification is inconsistent")
        if self.score_kind == "cp" and not (
            self.centipawns_white is not None and self.mate_for_white is None
        ):
            raise PerformanceEvidenceError("centipawn position has inconsistent scores")
        if self.score_kind == "mate" and not (
            self.centipawns_white is None
            and self.mate_for_white is not None
            and self.mate_for_white != 0
        ):
            raise PerformanceEvidenceError("mate position has inconsistent scores")
        if self.score_kind == "terminal_mate" and not (
            self.centipawns_white is None and self.mate_for_white == 0
        ):
            raise PerformanceEvidenceError("terminal mate has inconsistent scores")
        if self.score_kind == "terminal_draw" and not (
            self.centipawns_white == 0 and self.mate_for_white is None
        ):
            raise PerformanceEvidenceError("terminal draw has inconsistent scores")
        if self.terminal:
            if self.depth != 0 or self.selective_depth != 0 or self.nodes != 0:
                raise PerformanceEvidenceError("terminal counters must be zero")
        elif self.depth < 1 or self.nodes < 1:
            raise PerformanceEvidenceError("ordinary positions require bounded engine work")


@dataclass(frozen=True, slots=True)
class PerformanceMoveTransition:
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

    def __post_init__(self) -> None:
        require_nonempty(self.source_game_id, "source_game_id")
        if self.ply < 1 or not _UCI_MOVE_RE.fullmatch(self.played_move_uci):
            raise PerformanceEvidenceError("move transition identity is invalid")
        if self.mover not in {"white", "black"}:
            raise PerformanceEvidenceError("move transition mover is invalid")
        for value, name in (
            (self.expected_before_millionths, "expected_before_millionths"),
            (self.expected_after_millionths, "expected_after_millionths"),
            (self.wdl_loss_millionths, "wdl_loss_millionths"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= 1_000_000
            ):
                raise PerformanceEvidenceError(f"{name} is outside [0, 1000000]")
        if self.wdl_loss_millionths != max(
            0, self.expected_before_millionths - self.expected_after_millionths
        ):
            raise PerformanceEvidenceError("WDL loss is not the mover-perspective drop")
        if self.centipawn_loss is not None and (
            isinstance(self.centipawn_loss, bool)
            or not isinstance(self.centipawn_loss, int)
            or self.centipawn_loss < 0
        ):
            raise PerformanceEvidenceError("centipawn_loss must be non-negative or null")
        if not isinstance(self.missed_winning_advantage, bool) or not isinstance(
            self.missed_forced_mate, bool
        ):
            raise PerformanceEvidenceError("missed-opportunity flags must be boolean")


@dataclass(frozen=True, slots=True)
class PlayerGamePerformance:
    source_game_id: str
    player_color: str
    player_username: str
    opponent_username: str
    move_count: int
    mean_wdl_loss_millionths: float
    max_wdl_loss_millionths: int
    p90_wdl_loss_millionths: int
    mean_centipawn_loss: float | None
    max_centipawn_loss: int | None
    wdl_loss_threshold_counts: tuple[int, ...]
    missed_winning_advantages: int
    missed_forced_mates: int

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_game_id, "source_game_id"),
            (self.player_username, "player_username"),
            (self.opponent_username, "opponent_username"),
        ):
            require_nonempty(value, name)
        if self.player_color not in {"white", "black"} or self.move_count < 1:
            raise PerformanceEvidenceError("player-game aggregate identity is invalid")
        if (
            not math.isfinite(self.mean_wdl_loss_millionths)
            or self.mean_wdl_loss_millionths < 0
            or not 0 <= self.max_wdl_loss_millionths <= 1_000_000
            or not 0 <= self.p90_wdl_loss_millionths <= 1_000_000
            or self.p90_wdl_loss_millionths > self.max_wdl_loss_millionths
            or self.mean_wdl_loss_millionths > self.max_wdl_loss_millionths
        ):
            raise PerformanceEvidenceError("player-game WDL aggregate is invalid")
        if (self.mean_centipawn_loss is None) != (self.max_centipawn_loss is None):
            raise PerformanceEvidenceError("centipawn aggregates must both be null or present")
        if self.mean_centipawn_loss is not None and (
            not math.isfinite(self.mean_centipawn_loss)
            or self.mean_centipawn_loss < 0
            or self.max_centipawn_loss is None
            or self.max_centipawn_loss < 0
        ):
            raise PerformanceEvidenceError("player-game centipawn aggregate is invalid")
        if any(
            value < 0 or value > self.move_count
            for value in self.wdl_loss_threshold_counts
        ):
            raise PerformanceEvidenceError("WDL threshold count exceeds move count")
        if (
            self.missed_winning_advantages < 0
            or self.missed_forced_mates < 0
            or self.missed_winning_advantages > self.move_count
            or self.missed_forced_mates > self.move_count
        ):
            raise PerformanceEvidenceError("missed-opportunity count exceeds move count")


@dataclass(frozen=True, slots=True)
class PerformanceEngineContract:
    engine_name: str
    engine_author: str
    engine_binary_sha256: str
    engine_resolved_path: str
    node_limit: int
    hash_mebibytes: int
    wdl_loss_thresholds: tuple[int, ...] = DEFAULT_WDL_LOSS_THRESHOLDS
    winning_expectation_millionths: int = DEFAULT_WINNING_EXPECTATION
    threads: int = 1
    adapter_version: str = PERFORMANCE_STOCKFISH_ADAPTER_VERSION

    def __post_init__(self) -> None:
        for value, name in (
            (self.engine_name, "engine_name"),
            (self.engine_author, "engine_author"),
            (self.engine_binary_sha256, "engine_binary_sha256"),
            (self.engine_resolved_path, "engine_resolved_path"),
            (self.adapter_version, "adapter_version"),
        ):
            require_nonempty(value, name)
        if not re.fullmatch(r"[0-9a-f]{64}", self.engine_binary_sha256):
            raise PerformanceEvidenceError("engine binary hash must be lowercase SHA-256")
        if not Path(self.engine_resolved_path).is_absolute():
            raise PerformanceEvidenceError("engine_resolved_path must be absolute")
        if (
            isinstance(self.threads, bool)
            or not isinstance(self.threads, int)
            or self.threads != 1
        ):
            raise PerformanceEvidenceError("performance analysis requires one thread")
        if (
            isinstance(self.node_limit, bool)
            or not isinstance(self.node_limit, int)
            or not 1_000 <= self.node_limit <= 1_000_000
        ):
            raise PerformanceEvidenceError("node_limit is outside the fixed-node bound")
        if (
            isinstance(self.hash_mebibytes, bool)
            or not isinstance(self.hash_mebibytes, int)
            or not 1 <= self.hash_mebibytes <= 1024
        ):
            raise PerformanceEvidenceError("hash_mebibytes is outside the safe bound")
        thresholds = self.wdl_loss_thresholds
        if (
            not thresholds
            or tuple(sorted(set(thresholds))) != thresholds
            or any(
                isinstance(value, bool) or not 1 <= value <= 1_000_000
                for value in thresholds
            )
        ):
            raise PerformanceEvidenceError("WDL thresholds must be unique increasing values")
        if not 500_000 <= self.winning_expectation_millionths <= 1_000_000:
            raise PerformanceEvidenceError("winning expectation threshold is invalid")

    @property
    def config_id(self) -> str:
        return semantic_id("performance-engine-config-v1", self.identity_payload())

    def identity_payload(self) -> dict[str, object]:
        return {
            "adapter_version": self.adapter_version,
            "contract_version": PERFORMANCE_CONTRACT_VERSION,
            "engine_author": self.engine_author,
            "engine_binary_sha256": self.engine_binary_sha256,
            "engine_name": self.engine_name,
            "engine_resolved_path": self.engine_resolved_path,
            "hash_mebibytes": self.hash_mebibytes,
            "node_limit": self.node_limit,
            "threads": self.threads,
            "wdl_loss_thresholds": list(self.wdl_loss_thresholds),
            "winning_expectation_millionths": self.winning_expectation_millionths,
        }


@dataclass(frozen=True, slots=True)
class PerformanceGameAnalysis:
    game: ValidatedPerformanceGame
    positions: tuple[PerformancePosition, ...]
    transitions: tuple[PerformanceMoveTransition, ...]
    player_summaries: tuple[PlayerGamePerformance, ...]

    def __post_init__(self) -> None:
        moves = self.game.uci_game.moves
        if len(self.positions) != len(moves) + 1:
            raise PerformanceEvidenceError("game analysis does not cover every position")
        if len(self.transitions) != len(moves):
            raise PerformanceEvidenceError("game analysis does not cover every move")
        if any(
            position.source_game_id != self.game.source_game_id
            or position.position_index != index
            for index, position in enumerate(self.positions)
        ):
            raise PerformanceEvidenceError("game analysis positions are misaligned")
        if any(
            transition.source_game_id != self.game.source_game_id
            or transition.ply != index + 1
            or transition.played_move_uci != moves[index]
            or transition.mover != ("white" if index % 2 == 0 else "black")
            for index, transition in enumerate(self.transitions)
        ):
            raise PerformanceEvidenceError("game analysis transitions are misaligned")
        if tuple(summary.player_color for summary in self.player_summaries) != (
            "white",
            "black",
        ) or any(
            summary.source_game_id != self.game.source_game_id
            for summary in self.player_summaries
        ):
            raise PerformanceEvidenceError("game analysis requires white/black summaries")


@dataclass(frozen=True, slots=True)
class PerformanceBatchAnalysis:
    engine: PerformanceEngineContract
    requested_game_offset: int
    requested_max_games: int
    games: tuple[PerformanceGameAnalysis, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.requested_game_offset, bool)
            or not isinstance(self.requested_game_offset, int)
            or not 0 <= self.requested_game_offset <= MAX_PERFORMANCE_GAME_OFFSET
        ):
            raise PerformanceEvidenceError("analysis game_offset is outside the bound")
        if (
            isinstance(self.requested_max_games, bool)
            or not isinstance(self.requested_max_games, int)
            or not 1 <= self.requested_max_games <= MAX_PERFORMANCE_BATCH_GAMES
        ):
            raise PerformanceEvidenceError("analysis max_games is outside the bound")
        if len(self.games) > self.requested_max_games:
            raise PerformanceEvidenceError("analysis exceeds its requested game bound")
        if len({item.game.source_game_id for item in self.games}) != len(self.games):
            raise PerformanceEvidenceError("analysis contains duplicate games")
        if any(
            any(
                len(summary.wdl_loss_threshold_counts)
                != len(self.engine.wdl_loss_thresholds)
                for summary in item.player_summaries
            )
            for item in self.games
        ):
            raise PerformanceEvidenceError("analysis threshold vectors do not match config")


class PerformancePositionEngine(Protocol):
    @property
    def contract(self) -> PerformanceEngineContract: ...

    def analyse_complete_game(
        self, game: UciGame
    ) -> tuple[PerformancePosition, ...]: ...


def _unescape_tag(value: str) -> str:
    output: list[str] = []
    index = 0
    while index < len(value):
        if value[index] != "\\":
            output.append(value[index])
            index += 1
            continue
        if index + 1 >= len(value) or value[index + 1] not in {'"', "\\"}:
            raise PerformanceEvidenceError("PGN contains an unsupported tag escape")
        output.append(value[index + 1])
        index += 2
    return "".join(output)


def _pgn_headers(pgn_text: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_line in pgn_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if headers:
                continue
            continue
        match = _TAG_RE.fullmatch(stripped)
        if match is None:
            if stripped.startswith("["):
                raise PerformanceEvidenceError("PGN contains a malformed header")
            break
        name = match.group(1)
        if name in headers:
            raise PerformanceEvidenceError(f"PGN contains duplicate {name} header")
        headers[name] = _unescape_tag(match.group(2))
    return headers


def _start_time(headers: dict[str, str]) -> tuple[datetime, str]:
    date_text = headers.get("UTCDate", "").strip()
    if not date_text:
        raise PerformanceEvidenceError("PGN requires UTCDate for performance chronology")
    clock_values = [
        (name, headers[name].strip())
        for name in ("UTCTime", "StartTime")
        if headers.get(name, "").strip()
    ]
    if not clock_values:
        raise PerformanceEvidenceError("PGN requires UTCTime or StartTime")
    if len({value for _, value in clock_values}) != 1:
        raise PerformanceEvidenceError("PGN UTCTime and StartTime disagree")
    try:
        parsed = datetime.strptime(
            f"{date_text} {clock_values[0][1]}", "%Y.%m.%d %H:%M:%S"
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        raise PerformanceEvidenceError("PGN UTC start timestamp is malformed") from None
    return parsed, f"UTCDate+{'+'.join(name for name, _ in clock_values)}"


def _trusted_bundle_with_contract(
    connection: sqlite3.Connection,
    username: str,
    acquisition_id: str | None,
    source_selector: PerformanceSourceSelector | None,
) -> tuple[sqlite3.Row, ChessComBundleContract]:
    selector_clauses: list[str] = []
    selector_parameters: list[str] = []
    if acquisition_id is not None:
        selector_clauses.append("b.json_acquisition_id = ?")
        selector_parameters.append(acquisition_id)
    if source_selector is not None:
        if source_selector.bundle_id is not None:
            selector_clauses.append("b.bundle_id = ?")
            selector_parameters.append(source_selector.bundle_id)
        if source_selector.pgn_acquisition_id is not None:
            selector_clauses.append("b.pgn_acquisition_id = ?")
            selector_parameters.append(source_selector.pgn_acquisition_id)
    selector_sql = "".join(f" AND {clause}" for clause in selector_clauses)
    rows = connection.execute(
        f"""
        SELECT b.*, p.item_count,
               j.content_hash AS json_content_hash,
               j.raw_content_path AS json_raw_content_path,
               j.retrieved_at_utc AS json_retrieved_at_utc,
               q.content_hash AS pgn_content_hash,
               q.raw_content_path AS pgn_raw_content_path,
               q.retrieved_at_utc AS pgn_retrieved_at_utc
        FROM chesscom_month_bundles_v3 AS b
        JOIN chesscom_parsed_observations_v2 AS p
          ON p.acquisition_id = b.json_acquisition_id
         AND p.parser_version = b.json_parser_version
         AND p.response_kind = 'month_json'
        JOIN source_observations_v2 AS j
          ON j.acquisition_id = b.json_acquisition_id
         AND j.source_kind = 'chesscom_player_month_json'
         AND j.status_code = 200
         AND j.normalized_content_type IN ('application/json', 'application/ld+json')
        JOIN source_observations_v2 AS q
          ON q.acquisition_id = b.pgn_acquisition_id
         AND q.source_kind = 'chesscom_player_month_pgn'
         AND q.status_code = 200
         AND q.normalized_content_type IN (
             'application/x-chess-pgn', 'application/vnd.chess-pgn'
         )
        WHERE b.username = ? COLLATE NOCASE
          {selector_sql}
          AND NOT EXISTS (
            SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
            WHERE a.bundle_id = b.bundle_id AND a.disposition = 'divergent'
          )
          AND EXISTS (
            SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.json_acquisition_id
              AND a.disposition = 'validated'
          )
          AND NOT EXISTS (
            SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.json_acquisition_id
              AND a.disposition = 'blocked'
          )
          AND EXISTS (
            SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.pgn_acquisition_id
              AND a.disposition = 'validated'
          )
          AND NOT EXISTS (
            SELECT 1 FROM source_observation_assessments_v2 AS a
            WHERE a.acquisition_id = b.pgn_acquisition_id
              AND a.disposition = 'blocked'
          )
        ORDER BY b.bundle_id
        LIMIT 2
        """,
        (
            username,
            *selector_parameters,
        ),
    ).fetchall()
    if len(rows) != 1:
        qualifier = (
            "exact source selector did not resolve one validated v3 bundle"
            if source_selector is not None
            else "acquisition requires an exact bundle/pair source selector"
        )
        raise PerformanceTrustError(
            f"Chess.com {qualifier}"
        )
    row = rows[0]
    try:
        contract = resolve_chesscom_bundle_contract(
            json_parser_version=str(row["json_parser_version"]),
            pgn_parser_version=str(row["pgn_parser_version"]),
            trust_contract_version=str(row["trust_contract_version"]),
        )
    except ChessComBundleContractError as exc:
        raise PerformanceTrustError("Chess.com bundle contract is unsupported") from exc
    assessments = connection.execute(
        "SELECT disposition, assessor_version FROM "
        "chesscom_month_bundle_assessments_v3 WHERE bundle_id = ? ",
        (str(row["bundle_id"]),),
    ).fetchall()
    if not any(
        str(item["disposition"]) == "validated"
        and str(item["assessor_version"]) == contract.assessor_version
        for item in assessments
    ):
        raise PerformanceTrustError(
            "Chess.com bundle lacks its exact validated contract assessment"
        )
    return row, contract


def _trusted_bundle(
    connection: sqlite3.Connection,
    username: str,
    acquisition_id: str,
    source_selector: PerformanceSourceSelector | None,
) -> sqlite3.Row:
    """Compatibility seam retained for exact legacy persisted-source replay."""

    row, _ = _trusted_bundle_with_contract(
        connection, username, acquisition_id, source_selector
    )
    return row


def _verify_raw_observation(
    database_path: Path,
    *,
    content_hash: object,
    recorded_path: object,
) -> None:
    """Re-open one content-addressed observation without following symlinks."""

    error = "Chess.com raw observation failed integrity verification"
    if (
        not isinstance(content_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", content_hash) is None
        or not isinstance(recorded_path, str)
    ):
        raise PerformanceTrustError(error)
    expected = (
        Path("raw")
        / "sha256"
        / content_hash[:2]
        / f"{content_hash}.bin"
    )
    if recorded_path != expected.as_posix():
        raise PerformanceTrustError(error)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise PerformanceTrustError(error)
    common = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    directory_flags = common | os.O_DIRECTORY
    file_flags = common | getattr(os, "O_NONBLOCK", 0)
    try:
        resolved_database = database_path.resolve(strict=True)
        evidence_root = resolved_database.parent / f"{resolved_database.name}.evidence"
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
                or not 1 <= metadata.st_size <= MAX_CHESSCOM_RAW_OBSERVATION_BYTES
            ):
                raise PerformanceTrustError(error)
            digest = hashlib.sha256()
            remaining = metadata.st_size
            while remaining:
                chunk = os.read(raw, min(64 * 1024, remaining))
                if not chunk:
                    raise PerformanceTrustError(error)
                digest.update(chunk)
                remaining -= len(chunk)
            if os.read(raw, 1) or digest.hexdigest() != content_hash:
                raise PerformanceTrustError(error)
    except PerformanceTrustError:
        raise
    except (OSError, TypeError, ValueError):
        raise PerformanceTrustError(error) from None


_DirectFileGeneration = tuple[int, int, int, int, int, int, int]
_PerformanceSourceGeneration = tuple[
    _DirectFileGeneration,
    _DirectFileGeneration,
    _DirectFileGeneration,
]


def _direct_source_file_generation(
    path: Path,
    *,
    maximum_bytes: int,
    check_sqlite_sidecars: bool,
) -> _DirectFileGeneration:
    """Bind one direct immutable source member without reading its payload."""

    error = "performance source file generation is invalid"
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_DIRECTORY")
    ):
        raise PerformanceTrustError(error)
    parent_fd: int | None = None
    descriptor: int | None = None
    try:
        if path.resolve(strict=True) != path:
            raise PerformanceTrustError(error)
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | os.O_NOFOLLOW
            | os.O_DIRECTORY
        )
        parent_fd = os.open(path.parent, directory_flags)
        parent_metadata = os.fstat(parent_fd)
        parent_by_path = os.lstat(path.parent)
        if (
            not stat.S_ISDIR(parent_metadata.st_mode)
            or (parent_metadata.st_dev, parent_metadata.st_ino)
            != (parent_by_path.st_dev, parent_by_path.st_ino)
        ):
            raise PerformanceTrustError(error)
        if check_sqlite_sidecars:
            for suffix in _SQLITE_SIDECAR_SUFFIXES:
                try:
                    os.stat(
                        path.name + suffix,
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                raise PerformanceTrustError(error)
        descriptor = os.open(
            path.name,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        metadata = os.fstat(descriptor)
        by_parent = os.stat(
            path.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        by_path = os.lstat(path)
        generation = lambda item: (
            item.st_dev,
            item.st_ino,
            item.st_uid,
            stat.S_IMODE(item.st_mode),
            item.st_size,
            item.st_mtime_ns,
            item.st_ctime_ns,
        )
        expected = generation(metadata)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or bool(stat.S_IMODE(metadata.st_mode) & 0o022)
            or not 1 <= metadata.st_size <= maximum_bytes
            or generation(by_parent) != expected
            or generation(by_path) != expected
        ):
            raise PerformanceTrustError(error)
        if check_sqlite_sidecars:
            for suffix in _SQLITE_SIDECAR_SUFFIXES:
                try:
                    os.stat(
                        path.name + suffix,
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                raise PerformanceTrustError(error)
        return expected
    except PerformanceTrustError:
        raise
    except (OSError, TypeError, ValueError):
        raise PerformanceTrustError(error) from None
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if parent_fd is not None:
            os.close(parent_fd)


def _performance_source_database_generation(
    database_path: Path,
) -> _DirectFileGeneration:
    return _direct_source_file_generation(
        database_path,
        maximum_bytes=_MAX_PERFORMANCE_SOURCE_STORE_BYTES,
        check_sqlite_sidecars=True,
    )


def _performance_source_generation(
    database_path: Path,
    *,
    json_content_hash: str,
    pgn_content_hash: str,
) -> _PerformanceSourceGeneration:
    """Bind the SQLite store and both exact retained raw observations."""

    for value in (json_content_hash, pgn_content_hash):
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise PerformanceTrustError(
                "performance source generation content hash is invalid"
            )
    resolved_database = database_path.resolve(strict=True)
    evidence_root = resolved_database.parent / f"{resolved_database.name}.evidence"

    def raw_path(content_hash: str) -> Path:
        return (
            evidence_root
            / "raw"
            / "sha256"
            / content_hash[:2]
            / f"{content_hash}.bin"
        )

    database_generation = _performance_source_database_generation(
        resolved_database
    )
    json_generation = _direct_source_file_generation(
        raw_path(json_content_hash),
        maximum_bytes=MAX_CHESSCOM_RAW_OBSERVATION_BYTES,
        check_sqlite_sidecars=False,
    )
    pgn_generation = _direct_source_file_generation(
        raw_path(pgn_content_hash),
        maximum_bytes=MAX_CHESSCOM_RAW_OBSERVATION_BYTES,
        check_sqlite_sidecars=False,
    )
    if _performance_source_database_generation(
        resolved_database
    ) != database_generation:
        raise PerformanceTrustError(
            "performance source store changed while binding raw observations"
        )
    return database_generation, json_generation, pgn_generation


def _verify_inventory_source_bundle(
    database_path: Path,
    *,
    bundle: sqlite3.Row,
    contract: ChessComBundleContract,
) -> tuple[
    tuple[int, int, int, int, int],
    _ValidatedPerformanceInventoryReceipt,
]:
    """Require the full retained-byte inventory replay for one exact bundle."""

    # Lazy import avoids the inventory -> performance_replay -> performance
    # module cycle while retaining the inventory's complete raw-source replay.
    from probability_lab.chesscom_inventory import (
        MAX_CHESSCOM_INVENTORY_BUNDLES,
        ChessComInventoryError,
        read_trusted_chesscom_bundle_inventory,
    )

    year = bundle["year"]
    month = bundle["month"]
    if type(year) is not int or type(month) is not int:
        raise PerformanceTrustError("subset bundle month identity is invalid")
    try:
        inventory = read_trusted_chesscom_bundle_inventory(
            database_path,
            username=str(bundle["username"]),
            year=year,
            month=month,
            max_bundles=MAX_CHESSCOM_INVENTORY_BUNDLES,
        )
    except ChessComInventoryError as exc:
        raise PerformanceTrustError(
            "bundle failed complete retained-source replay"
        ) from exc
    if inventory.truncated:
        raise PerformanceTrustError(
            "bundle month exceeds the exact replay selection bound"
        )
    matches = tuple(
        item for item in inventory.bundles if item.bundle_id == bundle["bundle_id"]
    )
    if len(matches) != 1:
        raise PerformanceTrustError(
            "bundle was not reproduced by retained-source replay"
        )
    trusted = matches[0]
    expected = (
        str(bundle["username"]),
        year,
        month,
        str(bundle["json_acquisition_id"]),
        str(bundle["pgn_acquisition_id"]),
        str(bundle["json_content_hash"]),
        str(bundle["pgn_content_hash"]),
        str(bundle["json_parser_version"]),
        str(bundle["pgn_parser_version"]),
        str(bundle["trust_contract_version"]),
        contract.assessor_version,
        int(bundle["item_count"]),
    )
    actual = (
        trusted.username,
        trusted.year,
        trusted.month,
        trusted.json_acquisition_id,
        trusted.pgn_acquisition_id,
        trusted.json_content_hash,
        trusted.pgn_content_hash,
        trusted.json_parser_version,
        trusted.pgn_parser_version,
        trusted.trust_contract_version,
        trusted.assessor_version,
        trusted.game_count,
    )
    if actual != expected:
        raise PerformanceTrustError(
            "bundle metadata differs from retained-source replay"
        )
    receipt = _ValidatedPerformanceInventoryReceipt(
        bundle_id=trusted.bundle_id,
        username=trusted.username,
        year=trusted.year,
        month=trusted.month,
        json_acquisition_id=trusted.json_acquisition_id,
        pgn_acquisition_id=trusted.pgn_acquisition_id,
        json_content_hash=trusted.json_content_hash,
        pgn_content_hash=trusted.pgn_content_hash,
        json_retrieved_at_utc=trusted.json_retrieved_at_utc,
        pgn_retrieved_at_utc=trusted.pgn_retrieved_at_utc,
        game_count=trusted.game_count,
    )
    coverage = (
        trusted.json_raw_game_count,
        trusted.pgn_raw_game_count,
        trusted.json_quarantined_game_count,
        trusted.pgn_quarantined_game_count,
        trusted.quarantined_source_game_count,
    )
    if contract.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
        if coverage != (None, None, None, None, None):
            raise PerformanceTrustError(
                "legacy bundle made an unsupported subset-coverage claim"
            )
        item_count = int(bundle["item_count"])
        normalized = (item_count, item_count, 0, 0, 0)
    else:
        if any(type(value) is not int for value in coverage):
            raise PerformanceTrustError("bundle coverage receipt is incomplete")
        normalized = (
            int(coverage[0]),
            int(coverage[1]),
            int(coverage[2]),
            int(coverage[3]),
            int(coverage[4]),
        )
    return normalized, receipt


def _read_validated_performance_source_bundle_with_inventory_receipt(
    database_path: Path,
    *,
    username: str,
    acquisition_id: str | None,
    source_selector: PerformanceSourceSelector | None,
) -> tuple[
    ValidatedPerformanceSourceBundle,
    _ValidatedPerformanceInventoryReceipt,
]:
    """Replay one exact source bundle and its private inventory receipt."""

    username = require_nonempty(username, "username")
    if acquisition_id is not None:
        acquisition_id = require_nonempty(acquisition_id, "acquisition_id")
    elif source_selector is None or source_selector.bundle_id is None:
        raise PerformanceEvidenceError(
            "bundle-only source replay requires an exact bundle_id selector"
        )
    if not database_path.is_file():
        raise ChessComResponseError(f"ledger does not exist: {database_path}")
    uri = database_path.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            bundle, contract = _trusted_bundle_with_contract(
                connection, username, acquisition_id, source_selector
            )
            rows = connection.execute(
                """
                SELECT g.*, p.pgn_text AS paired_pgn_text,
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
                """,
                (
                    bundle["bundle_id"],
                    bundle["pgn_acquisition_id"],
                    bundle["pgn_parser_version"],
                    bundle["json_acquisition_id"],
                    bundle["json_parser_version"],
                ),
            ).fetchall()
    except sqlite3.Error:
        raise PerformanceTrustError(
            "ledger has no readable exact Chess.com performance source"
        ) from None
    if contract.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
        _verify_raw_observation(
            database_path,
            content_hash=bundle["json_content_hash"],
            recorded_path=bundle["json_raw_content_path"],
        )
        _verify_raw_observation(
            database_path,
            content_hash=bundle["pgn_content_hash"],
            recorded_path=bundle["pgn_raw_content_path"],
        )
        coverage, inventory_receipt = _verify_inventory_source_bundle(
            database_path,
            bundle=bundle,
            contract=contract,
        )
    elif contract.source_replay_strategy == CHESSCOM_STANDARD_SUBSET_REPLAY_V1:
        coverage, inventory_receipt = _verify_inventory_source_bundle(
            database_path, bundle=bundle, contract=contract
        )
    else:
        raise PerformanceTrustError("bundle replay strategy is unsupported")
    if len(rows) != int(bundle["item_count"]):
        raise PerformanceTrustError(
            "source bundle does not cover every admitted game exactly"
        )
    identities = [str(row["source_game_id"]) for row in rows]
    if len(set(identities)) != len(identities):
        raise PerformanceTrustError("source bundle returned duplicate game identities")

    games: list[ValidatedPerformanceGame] = []
    exclusions: list[PerformanceSourceExclusion] = []
    for row in rows:
        if (
            row["json_mainline_hash"] != row["pgn_mainline_hash"]
            or row["json_rules"] != "chess"
            or row["json_variant_semantics"] == "nonstandard"
            or row["pgn_variant_semantics"] == "nonstandard"
        ):
            raise PerformanceTrustError("source game row is nonstandard or divergent")
        if (
            row["canonical_game_url"] != row["paired_game_url"]
            or row["white_username"].casefold()
            != row["paired_white_username"].casefold()
            or row["black_username"].casefold()
            != row["paired_black_username"].casefold()
            or row["pgn_result"] != row["paired_pgn_result"]
        ):
            raise PerformanceTrustError("paired game metadata is divergent")
        source_game_id = str(row["source_game_id"])
        json_headers = _pgn_headers(str(row["pgn_text"]))
        pgn_headers = _pgn_headers(str(row["paired_pgn_text"]))
        start, start_source = _start_time(json_headers)
        paired_start, _ = _start_time(pgn_headers)
        if paired_start != start:
            raise PerformanceTrustError("paired PGN start timestamps disagree")
        end = parse_utc_text(str(row["end_time_utc"]), "end_time_utc")
        json_start_contract = (
            json_headers.get("SetUp"),
            json_headers.get("FEN"),
        )
        pgn_start_contract = (
            pgn_headers.get("SetUp"),
            pgn_headers.get("FEN"),
        )
        if json_start_contract != pgn_start_contract:
            raise PerformanceTrustError("paired PGN start-position contracts disagree")
        if json_headers.get("SetUp") == "1" or "FEN" in json_headers:
            exclusions.append(
                PerformanceSourceExclusion(
                    source_game_id=source_game_id,
                    canonical_game_url=str(row["canonical_game_url"]),
                    start_time_utc=start,
                    end_time_utc=end,
                    reason_code="unsupported_nonstandard_start_position",
                )
            )
            continue
        try:
            json_parsed = parse_tactical_pgn(
                str(row["pgn_text"]).encode("utf-8"),
                source_id=source_game_id,
                resolved_path=(
                    f"chesscom-json:{bundle['json_acquisition_id']}:"
                    f"{source_game_id}"
                ),
                max_games=1,
            )
            pgn_parsed = parse_tactical_pgn(
                str(row["paired_pgn_text"]).encode("utf-8"),
                source_id=source_game_id,
                resolved_path=(
                    f"chesscom-pgn:{bundle['pgn_acquisition_id']}:{source_game_id}"
                ),
                max_games=1,
            )
        except TacticalPgnError as exc:
            raise PerformanceTrustError(
                f"source game mainline could not replay: {exc}"
            ) from exc
        json_moves = json_parsed.games[0].moves
        if json_moves != pgn_parsed.games[0].moves:
            raise PerformanceTrustError("paired PGN mainlines replay differently")
        white = str(row["white_username"])
        black = str(row["black_username"])
        canonical_username = username.casefold()
        if (
            canonical_username == white.casefold()
            and canonical_username != black.casefold()
        ):
            player_color = "white"
        elif (
            canonical_username == black.casefold()
            and canonical_username != white.casefold()
        ):
            player_color = "black"
        else:
            raise PerformanceTrustError("requested player identity is ambiguous in game")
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
                end_time_utc=end,
                json_source_retrieved_at_utc=parse_utc_text(
                    str(bundle["json_retrieved_at_utc"]),
                    "json_source_retrieved_at_utc",
                ),
                pgn_source_retrieved_at_utc=parse_utc_text(
                    str(bundle["pgn_retrieved_at_utc"]),
                    "pgn_source_retrieved_at_utc",
                ),
                start_time_source=start_source,
                rated=bool(row["rated"]),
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
                    moves=json_moves,
                ),
            )
        )
    games.sort(
        key=lambda game: (
            game.start_time_utc,
            game.end_time_utc,
            game.source_game_id,
        )
    )
    exclusions.sort(
        key=lambda item: (
            item.start_time_utc,
            item.end_time_utc,
            item.source_game_id,
        )
    )
    source = ValidatedPerformanceSourceBundle(
        contract=contract,
        bundle_id=str(bundle["bundle_id"]),
        username=username.casefold(),
        year=int(bundle["year"]),
        month=int(bundle["month"]),
        json_acquisition_id=str(bundle["json_acquisition_id"]),
        pgn_acquisition_id=str(bundle["pgn_acquisition_id"]),
        admitted_standard_game_count=len(rows),
        json_raw_game_count=coverage[0],
        pgn_raw_game_count=coverage[1],
        json_quarantined_game_count=coverage[2],
        pgn_quarantined_game_count=coverage[3],
        quarantined_source_game_count=coverage[4],
        chronology_overlap_pair_count=_chronology_overlap_pair_count(games),
        exclusions=tuple(exclusions),
        games=tuple(games),
    )
    return source, inventory_receipt


def _read_validated_performance_source_bundle(
    database_path: Path,
    *,
    username: str,
    acquisition_id: str | None,
    source_selector: PerformanceSourceSelector | None,
) -> ValidatedPerformanceSourceBundle:
    """Read and replay one exact source bundle without engine or store writes."""

    source, _inventory_receipt = (
        _read_validated_performance_source_bundle_with_inventory_receipt(
            database_path,
            username=username,
            acquisition_id=acquisition_id,
            source_selector=source_selector,
        )
    )
    return source


def read_validated_performance_source_bundle(
    database_path: Path,
    *,
    username: str,
    bundle_id: str,
) -> ValidatedPerformanceSourceBundle:
    """Replay every admitted standard game in one exact selected bundle."""

    return _read_validated_performance_source_bundle(
        database_path,
        username=username,
        acquisition_id=None,
        source_selector=PerformanceSourceSelector(bundle_id=bundle_id),
    )


def read_validated_performance_games(
    database_path: Path,
    *,
    username: str,
    acquisition_id: str,
    source_selector: PerformanceSourceSelector | None = None,
    game_offset: int = 0,
    max_games: int = MAX_PERFORMANCE_BATCH_GAMES,
) -> tuple[ValidatedPerformanceGame, ...]:
    """Read one bounded engine batch from an exact source-replayed bundle."""

    acquisition_id = require_nonempty(acquisition_id, "acquisition_id")
    if (
        isinstance(game_offset, bool)
        or not isinstance(game_offset, int)
        or not 0 <= game_offset <= MAX_PERFORMANCE_GAME_OFFSET
    ):
        raise PerformanceEvidenceError("game_offset is outside the bounded range")
    if (
        isinstance(max_games, bool)
        or not isinstance(max_games, int)
        or not 1 <= max_games <= MAX_PERFORMANCE_BATCH_GAMES
    ):
        raise PerformanceEvidenceError("max_games is outside the bounded range")
    source = _read_validated_performance_source_bundle(
        database_path,
        username=username,
        acquisition_id=acquisition_id,
        source_selector=source_selector,
    )
    if not source.contract.performance_persistence_supported:
        raise PerformanceTrustError(
            "source contract is read-only preflight; performance persistence "
            "is not supported"
        )
    if source.exclusions:
        raise PerformanceTrustError(
            "source bundle contains games unsupported by the engine-batch adapter"
        )
    if source.chronology_overlap_pair_count:
        raise PerformanceEvidenceError(
            "player games overlap or have ambiguous chronological order"
        )
    return source.games[game_offset : game_offset + max_games]


def _from_stockfish(position: PositionEvaluation) -> PerformancePosition:
    return PerformancePosition(
        source_game_id=position.match_id,
        position_index=position.position_index,
        fen=position.fen,
        side_to_move=position.side_to_move,
        score_kind=position.score_kind,
        centipawns_white=position.centipawns_white,
        mate_for_white=position.mate_for_white,
        wdl_white=position.wdl_white,
        best_move_uci=position.best_move_uci,
        depth=position.depth,
        selective_depth=position.selective_depth,
        nodes=position.nodes,
        pv_uci=position.pv_uci,
    )


class CompleteStockfishPerformanceEngine:
    """Fixed-node Stockfish adapter that also records the post-final-move board."""

    def __init__(
        self,
        config: StockfishConfig,
        *,
        wdl_loss_thresholds: tuple[int, ...] = DEFAULT_WDL_LOSS_THRESHOLDS,
        winning_expectation_millionths: int = DEFAULT_WINNING_EXPECTATION,
    ) -> None:
        self._config = config
        self._thresholds = wdl_loss_thresholds
        self._winning = winning_expectation_millionths
        self._runner: StockfishRunner | None = None
        self._contract: PerformanceEngineContract | None = None

    def __enter__(self) -> "CompleteStockfishPerformanceEngine":
        if self._runner is not None or self._contract is not None:
            raise StockfishProtocolError("performance engine cannot be entered twice")
        runner = StockfishRunner(self._config)
        try:
            runner.__enter__()
            identity = runner.identity
            contract = PerformanceEngineContract(
                engine_name=identity.name,
                engine_author=identity.author,
                engine_binary_sha256=identity.binary_sha256,
                engine_resolved_path=identity.resolved_path,
                node_limit=self._config.node_limit,
                hash_mebibytes=self._config.hash_mebibytes,
                wdl_loss_thresholds=self._thresholds,
                winning_expectation_millionths=self._winning,
            )
        except BaseException:
            runner.close()
            raise
        self._runner = runner
        self._contract = contract
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        runner = self._runner
        self._runner = None
        self._contract = None
        if runner is not None:
            runner.__exit__(exc_type, exc, traceback)

    @property
    def contract(self) -> PerformanceEngineContract:
        if self._contract is None:
            raise StockfishProtocolError("performance engine is not running")
        return self._contract

    def _terminal_or_ordinary(self, game: UciGame) -> PerformancePosition:
        runner = self._runner
        if runner is None:
            raise StockfishProtocolError("performance engine is not running")
        position_index = len(game.moves)
        runner._send("setoption name Clear Hash")
        runner._send("isready")
        runner._read_until(lambda line: line == "readyok")
        fen = runner._position_fen(game.moves)
        runner._send(f"go nodes {self._config.node_limit}")
        lines = runner._read_until(lambda line: line.startswith("bestmove "))
        best_line = lines[-1]
        match = _BESTMOVE_RE.match(best_line)
        if match is None:
            raise StockfishProtocolError("Stockfish omitted terminal bestmove")
        bestmove = match.group(1)
        scored = [
            line
            for line in lines
            if line.startswith("info ")
            and " score " in line
            and " lowerbound" not in line
            and " upperbound" not in line
        ]
        if bestmove != "(none)":
            if not scored:
                raise StockfishProtocolError("Stockfish returned no terminal-board score")
            return _from_stockfish(
                _parse_info(
                    scored[-1],
                    match_id=game.match_id,
                    position_index=position_index,
                    fen=fen,
                    best_move=bestmove,
                )
            )
        if len(scored) != 1:
            raise StockfishProtocolError("terminal board returned ambiguous score output")
        tokens = scored[0].split()
        try:
            score_index = tokens.index("score")
            score_kind = tokens[score_index + 1]
            score_value = int(tokens[score_index + 2])
        except (ValueError, IndexError):
            raise StockfishProtocolError("terminal board returned malformed score") from None
        side = "white" if position_index % 2 == 0 else "black"
        if score_kind == "mate" and score_value == 0:
            wdl = (0, 0, 1000) if side == "white" else (1000, 0, 0)
            terminal_kind = "terminal_mate"
            mate_for_white = 0
            centipawns_white = None
        elif score_kind == "cp" and score_value == 0:
            wdl = (0, 1000, 0)
            terminal_kind = "terminal_draw"
            mate_for_white = None
            centipawns_white = 0
        else:
            raise StockfishProtocolError("terminal board score is not mate-zero or draw-zero")
        return PerformancePosition(
            source_game_id=game.match_id,
            position_index=position_index,
            fen=fen,
            side_to_move=side,
            score_kind=terminal_kind,
            centipawns_white=centipawns_white,
            mate_for_white=mate_for_white,
            wdl_white=wdl,
            best_move_uci=None,
            depth=0,
            selective_depth=0,
            nodes=0,
            pv_uci="",
            terminal=True,
        )

    def analyse_complete_game(self, game: UciGame) -> tuple[PerformancePosition, ...]:
        runner = self._runner
        if runner is None:
            raise StockfishProtocolError("performance engine is not running")
        runner._send("ucinewgame")
        positions = tuple(
            _from_stockfish(runner._analyse_position(game, index))
            for index in range(len(game.moves))
        ) + (self._terminal_or_ordinary(game),)
        return positions


def _expected_millionths(wdl_white: tuple[int, int, int], mover: str) -> int:
    white_win, draw, white_loss = wdl_white
    wins = white_win if mover == "white" else white_loss
    return (2 * wins + draw) * 500


def _nearest_rank_p90(values: Sequence[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def derive_performance_game(
    game: ValidatedPerformanceGame,
    positions: Sequence[PerformancePosition],
    *,
    thresholds: tuple[int, ...] = DEFAULT_WDL_LOSS_THRESHOLDS,
    winning_expectation_millionths: int = DEFAULT_WINNING_EXPECTATION,
) -> PerformanceGameAnalysis:
    """Derive exact mover-perspective losses for all played moves."""

    if (
        not thresholds
        or tuple(sorted(set(thresholds))) != thresholds
        or any(not 1 <= threshold <= 1_000_000 for threshold in thresholds)
    ):
        raise PerformanceEvidenceError("WDL thresholds are not strictly increasing")
    if not 500_000 <= winning_expectation_millionths <= 1_000_000:
        raise PerformanceEvidenceError("winning expectation threshold is invalid")
    if len(positions) != len(game.uci_game.moves) + 1:
        raise PerformanceEvidenceError("one evaluation is required before and after every move")
    if any(
        position.source_game_id != game.source_game_id
        or position.position_index != index
        or position.side_to_move != ("white" if index % 2 == 0 else "black")
        for index, position in enumerate(positions)
    ):
        raise PerformanceEvidenceError("position evaluations do not align with the game")
    transitions: list[PerformanceMoveTransition] = []
    for index, move in enumerate(game.uci_game.moves):
        before, after = positions[index], positions[index + 1]
        mover = "white" if index % 2 == 0 else "black"
        expected_before = _expected_millionths(before.wdl_white, mover)
        expected_after = _expected_millionths(after.wdl_white, mover)
        wdl_loss = max(0, expected_before - expected_after)
        if before.centipawns_white is not None and after.centipawns_white is not None:
            multiplier = 1 if mover == "white" else -1
            cp_loss = max(
                0,
                before.centipawns_white * multiplier
                - after.centipawns_white * multiplier,
            )
        else:
            cp_loss = None
        before_mate = (
            before.mate_for_white * (1 if mover == "white" else -1)
            if before.mate_for_white is not None
            else None
        )
        after_mate = (
            after.mate_for_white * (1 if mover == "white" else -1)
            if after.mate_for_white is not None
            else None
        )
        transitions.append(
            PerformanceMoveTransition(
                source_game_id=game.source_game_id,
                ply=index + 1,
                played_move_uci=move,
                mover=mover,
                expected_before_millionths=expected_before,
                expected_after_millionths=expected_after,
                wdl_loss_millionths=wdl_loss,
                centipawn_loss=cp_loss,
                missed_winning_advantage=(
                    expected_before >= winning_expectation_millionths
                    and expected_after < winning_expectation_millionths
                ),
                missed_forced_mate=(
                    before_mate is not None
                    and before_mate > 0
                    and not (
                        after.score_kind == "terminal_mate"
                        and expected_after == 1_000_000
                    )
                    and (after_mate is None or after_mate <= 0)
                ),
            )
        )

    summaries: list[PlayerGamePerformance] = []
    for color, player, opponent in (
        ("white", game.white_username, game.black_username),
        ("black", game.black_username, game.white_username),
    ):
        selected = [item for item in transitions if item.mover == color]
        losses = [item.wdl_loss_millionths for item in selected]
        cp_losses = [item.centipawn_loss for item in selected if item.centipawn_loss is not None]
        summaries.append(
            PlayerGamePerformance(
                source_game_id=game.source_game_id,
                player_color=color,
                player_username=player,
                opponent_username=opponent,
                move_count=len(selected),
                mean_wdl_loss_millionths=sum(losses) / len(losses) if losses else 0.0,
                max_wdl_loss_millionths=max(losses, default=0),
                p90_wdl_loss_millionths=_nearest_rank_p90(losses),
                mean_centipawn_loss=(
                    sum(cp_losses) / len(cp_losses) if cp_losses else None
                ),
                max_centipawn_loss=max(cp_losses) if cp_losses else None,
                wdl_loss_threshold_counts=tuple(
                    sum(loss >= threshold for loss in losses) for threshold in thresholds
                ),
                missed_winning_advantages=sum(
                    item.missed_winning_advantage for item in selected
                ),
                missed_forced_mates=sum(item.missed_forced_mate for item in selected),
            )
        )
    return PerformanceGameAnalysis(
        game=game,
        positions=tuple(positions),
        transitions=tuple(transitions),
        player_summaries=tuple(summaries),
    )


def analyse_performance_games(
    games: Sequence[ValidatedPerformanceGame],
    engine: PerformancePositionEngine,
    *,
    requested_game_offset: int,
    requested_max_games: int,
) -> PerformanceBatchAnalysis:
    requested_positions = sum(len(game.uci_game.moves) + 1 for game in games)
    if requested_positions > MAX_PERFORMANCE_BATCH_POSITIONS:
        raise PerformanceEvidenceError(
            "performance batch exceeds the aggregate position-work cap"
        )
    analyses = tuple(
        derive_performance_game(
            game,
            engine.analyse_complete_game(game.uci_game),
            thresholds=engine.contract.wdl_loss_thresholds,
            winning_expectation_millionths=(
                engine.contract.winning_expectation_millionths
            ),
        )
        for game in games
    )
    return PerformanceBatchAnalysis(
        engine=engine.contract,
        requested_game_offset=requested_game_offset,
        requested_max_games=requested_max_games,
        games=analyses,
    )


def performance_game_fingerprint(game: ValidatedPerformanceGame) -> str:
    return hashlib.sha256(
        canonical_json(
            {
                "black_rating_postgame_observed": (
                    game.black_rating_postgame_observed
                ),
                "black_username": game.black_username,
                "bundle_id": game.bundle_id,
                "canonical_game_url": game.canonical_game_url,
                "end_time_utc": game.end_time_utc.isoformat(),
                "json_acquisition_id": game.json_acquisition_id,
                "json_parser_version": game.json_parser_version,
                "moves": list(game.uci_game.moves),
                "pgn_acquisition_id": game.pgn_acquisition_id,
                "pgn_parser_version": game.pgn_parser_version,
                "rated": game.rated,
                "result": game.result,
                "rules": game.rules,
                "source_game_id": game.source_game_id,
                "start_time_utc": game.start_time_utc.isoformat(),
                "time_class": game.time_class,
                "time_control": game.time_control,
                "username": game.username,
                "white_rating_postgame_observed": (
                    game.white_rating_postgame_observed
                ),
                "white_username": game.white_username,
            }
        ).encode("utf-8")
    ).hexdigest()


__all__ = [
    "CompleteStockfishPerformanceEngine",
    "DEFAULT_WDL_LOSS_THRESHOLDS",
    "DEFAULT_WINNING_EXPECTATION",
    "MAX_PERFORMANCE_BATCH_GAMES",
    "MAX_PERFORMANCE_BATCH_POSITIONS",
    "PERFORMANCE_ADAPTER_VERSION",
    "PERFORMANCE_CONTRACT_VERSION",
    "PerformanceBatchAnalysis",
    "PerformanceEngineContract",
    "PerformanceEvidenceError",
    "PerformanceGameAnalysis",
    "PerformanceMoveTransition",
    "PerformancePosition",
    "PerformancePositionEngine",
    "PerformanceSourceSelector",
    "PerformanceSourceExclusion",
    "PerformanceTrustError",
    "PlayerGamePerformance",
    "ValidatedPerformanceGame",
    "ValidatedPerformanceSourceBundle",
    "analyse_performance_games",
    "derive_performance_game",
    "performance_game_fingerprint",
    "read_validated_performance_games",
    "read_validated_performance_source_bundle",
]
