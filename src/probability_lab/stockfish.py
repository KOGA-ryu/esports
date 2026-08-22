"""Direct, bounded UCI analysis for post-game Stockfish evidence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import time
from typing import Iterable, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, MatchObservation, require_nonempty
from probability_lab.san import SAN_CONVERTER_VERSION, san_game_to_uci


STOCKFISH_ADAPTER_VERSION = "stockfish-uci-postgame-v1"
STOCKFISH_DEEP_ADAPTER_VERSION = "stockfish-uci-deep-lines-v2"
SUPPORTED_STOCKFISH_DEEP_ADAPTER_VERSIONS = frozenset(
    {
        "stockfish-uci-deep-lines-v1",
        STOCKFISH_DEEP_ADAPTER_VERSION,
    }
)
MATE_NUMERIC_CP = 100_000
MAX_ENGINE_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_ANALYSIS_POSITIONS = 5_000
MAX_DEEP_VARIATION_PLIES = 256
_UCI_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_BESTMOVE_RE = re.compile(r"^bestmove\s+(\S+)")


class StockfishError(RuntimeError):
    """Safe base error for the local engine boundary."""


class StockfishConfigurationError(StockfishError):
    """The configured executable or fixed-node contract is invalid."""


class StockfishProtocolError(StockfishError):
    """The subprocess violated the bounded Stockfish UCI contract."""


@dataclass(frozen=True, slots=True)
class StockfishConfig:
    engine_path: Path
    node_limit: int = 10_000
    hash_mebibytes: int = 16
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        path = Path(self.engine_path)
        if not path.is_absolute():
            raise StockfishConfigurationError("Stockfish engine path must be absolute")
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            raise StockfishConfigurationError("Stockfish engine path does not exist") from None
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise StockfishConfigurationError("Stockfish engine path is not executable")
        if (
            isinstance(self.node_limit, bool)
            or not isinstance(self.node_limit, int)
            or not 1_000 <= self.node_limit <= 1_000_000
        ):
            raise StockfishConfigurationError("node_limit must be between 1000 and 1000000")
        if (
            isinstance(self.hash_mebibytes, bool)
            or not isinstance(self.hash_mebibytes, int)
            or not 1 <= self.hash_mebibytes <= 1024
        ):
            raise StockfishConfigurationError("hash_mebibytes must be between 1 and 1024")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 2.0 <= self.timeout_seconds <= 120.0
        ):
            raise StockfishConfigurationError("timeout_seconds must be between 2 and 120")
        object.__setattr__(self, "engine_path", resolved)


@dataclass(frozen=True, slots=True)
class UciGame:
    match_id: str
    white_competitor_id: str
    black_competitor_id: str
    moves: tuple[str, ...]

    def __post_init__(self) -> None:
        for value, name in (
            (self.match_id, "match_id"),
            (self.white_competitor_id, "white_competitor_id"),
            (self.black_competitor_id, "black_competitor_id"),
        ):
            require_nonempty(value, name)
        if self.white_competitor_id == self.black_competitor_id:
            raise DomainValidationError("engine game competitors must differ")
        if not 2 <= len(self.moves) <= 700:
            raise DomainValidationError("engine game must contain between 2 and 700 plies")
        for move in self.moves:
            if not _UCI_MOVE_RE.fullmatch(move):
                raise DomainValidationError("engine game contains an invalid UCI move token")


@dataclass(frozen=True, slots=True)
class EngineIdentity:
    name: str
    author: str
    binary_sha256: str
    resolved_path: str


@dataclass(frozen=True, slots=True)
class PositionEvaluation:
    match_id: str
    position_index: int
    fen: str
    side_to_move: str
    score_kind: str
    centipawns_white: int | None
    mate_for_white: int | None
    numeric_white: int
    wdl_white: tuple[int, int, int]
    best_move_uci: str
    depth: int
    selective_depth: int
    nodes: int
    pv_uci: str


@dataclass(frozen=True, slots=True)
class MoveEngineFeature:
    match_id: str
    ply: int
    played_move_uci: str
    mover: str
    centipawn_loss: int | None
    absolute_eval_swing: int | None
    mate_transition: bool
    category: str


@dataclass(frozen=True, slots=True)
class GameEngineFeatures:
    match_id: str
    analysed_positions: int
    analysed_transitions: int
    analysed_centipawn_transitions: int
    mate_transitions: int
    mean_absolute_eval_swing: float
    white_mean_centipawn_loss: float
    black_mean_centipawn_loss: float
    white_max_centipawn_loss: int
    black_max_centipawn_loss: int
    white_blunders: int
    black_blunders: int
    white_mistakes: int
    black_mistakes: int
    white_inaccuracies: int
    black_inaccuracies: int
    white_mate_transitions: int
    black_mate_transitions: int


@dataclass(frozen=True, slots=True)
class StockfishAnalysis:
    engine: EngineIdentity
    config: StockfishConfig
    games: tuple[UciGame, ...]
    positions: tuple[PositionEvaluation, ...]
    move_features: tuple[MoveEngineFeature, ...]
    game_features: tuple[GameEngineFeatures, ...]

    def run_id_for(self, acquisition_id: str) -> str:
        return semantic_id(
            "stockfish-analysis-run-v1",
            {
                "acquisition_id": require_nonempty(acquisition_id, "acquisition_id"),
                "adapter_version": STOCKFISH_ADAPTER_VERSION,
                "binary_sha256": self.engine.binary_sha256,
                "engine_author": self.engine.author,
                "engine_name": self.engine.name,
                "engine_resolved_path": self.engine.resolved_path,
                "game_ids": [game.match_id for game in self.games],
                "hash_mebibytes": self.config.hash_mebibytes,
                "node_limit": self.config.node_limit,
                "san_converter_version": SAN_CONVERTER_VERSION,
                "threads": 1,
            },
        )


def games_from_observations(
    observations: Iterable[MatchObservation],
) -> tuple[UciGame, ...]:
    games: list[UciGame] = []
    for observation in observations:
        try:
            moves = san_game_to_uci(observation.metadata["moves_san"].split())
        except KeyError as exc:
            raise DomainValidationError(
                "Stockfish analysis requires Lichess acquisition with moves=true"
            ) from exc
        games.append(
            UciGame(
                match_id=observation.match_id,
                white_competitor_id=observation.side_a.competitor_id,
                black_competitor_id=observation.side_b.competitor_id,
                moves=moves,
            )
        )
    if not games:
        raise DomainValidationError("Stockfish analysis requires at least one game")
    return tuple(games)


def binary_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as binary:
        for chunk in iter(lambda: binary.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _score_numeric(score_kind: str, value: int) -> int:
    if score_kind == "cp":
        if abs(value) > MATE_NUMERIC_CP:
            raise StockfishProtocolError("Stockfish centipawn score exceeded safe range")
        return value
    if score_kind != "mate" or value == 0:
        raise StockfishProtocolError("Stockfish returned an invalid mate score")
    distance_penalty = min(abs(value), 999) * 10
    return (1 if value > 0 else -1) * (MATE_NUMERIC_CP - distance_penalty)


def _token_integer(tokens: Sequence[str], key: str, *, required: bool = True) -> int:
    try:
        index = tokens.index(key)
        return int(tokens[index + 1])
    except (ValueError, IndexError):
        if required:
            raise StockfishProtocolError(f"Stockfish info omitted {key}") from None
        return 0


def _parse_info(
    line: str,
    *,
    match_id: str,
    position_index: int,
    fen: str,
    best_move: str,
) -> PositionEvaluation:
    tokens = line.split()
    try:
        score_index = tokens.index("score")
        score_kind = tokens[score_index + 1]
        score_value = int(tokens[score_index + 2])
    except (ValueError, IndexError):
        raise StockfishProtocolError("Stockfish info omitted a parseable score") from None
    if score_kind not in {"cp", "mate"}:
        raise StockfishProtocolError("Stockfish returned an unsupported score kind")
    if "lowerbound" in tokens or "upperbound" in tokens:
        raise StockfishProtocolError("Stockfish final score was only a bound")
    raw_numeric = _score_numeric(score_kind, score_value)
    side_to_move = "white" if position_index % 2 == 0 else "black"
    white_multiplier = 1 if side_to_move == "white" else -1
    centipawns_white = score_value * white_multiplier if score_kind == "cp" else None
    mate_for_white = score_value * white_multiplier if score_kind == "mate" else None
    try:
        wdl_index = tokens.index("wdl")
        raw_wdl = tuple(int(tokens[wdl_index + offset]) for offset in (1, 2, 3))
    except (ValueError, IndexError):
        raise StockfishProtocolError("Stockfish info omitted WDL output") from None
    if any(value < 0 for value in raw_wdl) or sum(raw_wdl) != 1000:
        raise StockfishProtocolError("Stockfish returned invalid WDL values")
    wdl_white = raw_wdl if side_to_move == "white" else tuple(reversed(raw_wdl))
    try:
        pv_index = tokens.index("pv")
        pv_uci = " ".join(tokens[pv_index + 1 :])
    except ValueError:
        pv_uci = ""
    if not _UCI_MOVE_RE.fullmatch(best_move):
        raise StockfishProtocolError("Stockfish returned no legal-looking best move")
    return PositionEvaluation(
        match_id=match_id,
        position_index=position_index,
        fen=fen,
        side_to_move=side_to_move,
        score_kind=score_kind,
        centipawns_white=centipawns_white,
        mate_for_white=mate_for_white,
        numeric_white=raw_numeric * white_multiplier,
        wdl_white=(wdl_white[0], wdl_white[1], wdl_white[2]),
        best_move_uci=best_move,
        depth=_token_integer(tokens, "depth"),
        selective_depth=_token_integer(tokens, "seldepth", required=False),
        nodes=_token_integer(tokens, "nodes"),
        pv_uci=pv_uci,
    )


def _fen_ply(fen: str) -> int:
    fields = fen.split()
    if len(fields) != 6 or fields[1] not in {"w", "b"}:
        raise StockfishProtocolError("Stockfish diagnostic returned invalid FEN")
    try:
        fullmove = int(fields[5])
    except ValueError:
        raise StockfishProtocolError("Stockfish diagnostic returned invalid fullmove") from None
    if fullmove < 1:
        raise StockfishProtocolError("Stockfish diagnostic returned invalid fullmove")
    return (fullmove - 1) * 2 + (0 if fields[1] == "w" else 1)


def _validate_fen_position_input(position_index: object, fen: object) -> str:
    if (
        isinstance(position_index, bool)
        or not isinstance(position_index, int)
        or not 0 <= position_index <= 700
    ):
        raise StockfishProtocolError("position index is outside the FEN bound")
    if (
        not isinstance(fen, str)
        or not fen
        or len(fen.encode("ascii", errors="ignore")) != len(fen)
        or len(fen) > 256
        or any(character in fen for character in "\r\n\x00")
        or _fen_ply(fen) != position_index
    ):
        raise StockfishProtocolError("engine FEN is malformed or ply-misaligned")
    return fen


def _multipv_rank(line: str) -> int:
    tokens = line.split()
    rank = _token_integer(tokens, "multipv")
    if not 1 <= rank <= 10:
        raise StockfishProtocolError("Stockfish returned an invalid MultiPV rank")
    return rank


def _latest_complete_exact_multipv_lines(
    lines: Sequence[str], *, multi_pv: int
) -> tuple[str, ...]:
    """Select the latest coherent, complete exact MultiPV snapshot.

    A fixed-node search may stop partway through a new iterative-deepening
    pass.  In that case Stockfish can emit newer ranks 1 and 2 after the last
    rank-3 line, so the final ``multi_pv`` exact lines are not necessarily a
    complete group.  Keep the last snapshot whose lines share one depth and
    node count and contain every requested rank, rather than mixing rankings
    from different iterative-deepening passes.
    """

    expected_ranks = tuple(range(1, multi_pv + 1))
    current_key: tuple[int, int] | None = None
    current_by_rank: dict[int, str] = {}
    latest_complete: tuple[str, ...] | None = None
    for line in lines:
        rank = _multipv_rank(line)
        if rank > multi_pv:
            raise StockfishProtocolError(
                "Stockfish returned a MultiPV rank outside the request"
            )
        tokens = line.split()
        key = (
            _token_integer(tokens, "depth"),
            _token_integer(tokens, "nodes"),
        )
        if current_key is not None and key != current_key:
            if tuple(sorted(current_by_rank)) == expected_ranks:
                latest_complete = tuple(
                    current_by_rank[item] for item in expected_ranks
                )
            current_by_rank = {}
        current_key = key
        if rank in current_by_rank:
            raise StockfishProtocolError(
                "Stockfish repeated a MultiPV rank within one coherent snapshot"
            )
        current_by_rank[rank] = line
    if tuple(sorted(current_by_rank)) == expected_ranks:
        latest_complete = tuple(current_by_rank[item] for item in expected_ranks)
    if latest_complete is None:
        raise StockfishProtocolError(
            "Stockfish returned no coherent complete exact MultiPV snapshot"
        )
    return latest_complete


def _pv_root_move(line: str) -> str:
    tokens = line.split()
    try:
        move = tokens[tokens.index("pv") + 1]
    except (ValueError, IndexError):
        raise StockfishProtocolError("Stockfish deep line omitted its PV") from None
    if not _UCI_MOVE_RE.fullmatch(move):
        raise StockfishProtocolError("Stockfish deep line has no legal-looking root move")
    return move


def _validate_deep_variation(fen: str, pv_uci: Sequence[str]) -> None:
    if (
        not isinstance(pv_uci, (tuple, list))
        or not 1 <= len(pv_uci) <= MAX_DEEP_VARIATION_PLIES
        or any(
            not isinstance(move, str) or not _UCI_MOVE_RE.fullmatch(move)
            for move in pv_uci
        )
    ):
        raise StockfishProtocolError("Stockfish deep PV is malformed or oversized")
    # Local import avoids the stockfish -> classification -> stockfish import
    # cycle while retaining one standard-chess legality implementation.
    from probability_lab.chess_classification import (
        ChessClassificationError,
        replay_uci_variation_from_fen,
    )

    try:
        replay_uci_variation_from_fen(fen, pv_uci)
    except ChessClassificationError as exc:
        raise StockfishProtocolError(
            "Stockfish deep PV is illegal from its exact root FEN"
        ) from exc


class StockfishRunner:
    """Single-process, single-threaded fixed-node Stockfish runner."""

    def __init__(self, config: StockfishConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._selector: selectors.BaseSelector | None = None
        self._buffer = bytearray()
        self._output_bytes = 0
        self._identity: EngineIdentity | None = None
        self._options: frozenset[str] = frozenset()

    def __enter__(self) -> "StockfishRunner":
        self._start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @property
    def identity(self) -> EngineIdentity:
        if self._identity is None:
            raise StockfishProtocolError("Stockfish handshake has not completed")
        return self._identity

    def _send(self, command: str) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise StockfishProtocolError("Stockfish process is not running")
        try:
            process.stdin.write((command + "\n").encode("ascii"))
            process.stdin.flush()
        except (BrokenPipeError, OSError):
            raise StockfishProtocolError("Stockfish process stopped accepting commands") from None

    def _next_line(self, deadline: float) -> str:
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                raw = bytes(self._buffer[:newline])
                del self._buffer[: newline + 1]
                return raw.rstrip(b"\r").decode("utf-8", errors="replace")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StockfishProtocolError("Stockfish response timed out")
            assert self._selector is not None and self._process is not None
            events = self._selector.select(remaining)
            if not events:
                raise StockfishProtocolError("Stockfish response timed out")
            assert self._process.stdout is not None
            chunk = os.read(self._process.stdout.fileno(), 4096)
            if not chunk:
                raise StockfishProtocolError("Stockfish closed its output unexpectedly")
            self._output_bytes += len(chunk)
            if self._output_bytes > MAX_ENGINE_OUTPUT_BYTES:
                raise StockfishProtocolError("Stockfish output exceeded the safe byte limit")
            self._buffer.extend(chunk)

    def _read_until(self, predicate) -> list[str]:
        # Bound each command/response exchange. A process-wide counter makes a
        # safe, explicitly bounded multi-position batch fail merely because
        # many individually small replies accumulate over time.
        self._output_bytes = len(self._buffer)
        deadline = time.monotonic() + self.config.timeout_seconds
        lines: list[str] = []
        while True:
            line = self._next_line(deadline)
            lines.append(line)
            if predicate(line):
                return lines

    def _start(self) -> None:
        if self._process is not None:
            raise StockfishProtocolError("Stockfish runner cannot be started twice")
        try:
            self._process = subprocess.Popen(
                [str(self.config.engine_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                shell=False,
            )
        except OSError:
            raise StockfishProtocolError("Stockfish process could not be started") from None
        assert self._process.stdout is not None
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._process.stdout, selectors.EVENT_READ)
        try:
            self._send("uci")
            lines = self._read_until(lambda line: line == "uciok")
            name = next((line[8:] for line in lines if line.startswith("id name ")), "")
            author = next((line[10:] for line in lines if line.startswith("id author ")), "")
            options = {
                line.removeprefix("option name ").split(" type ", 1)[0]
                for line in lines
                if line.startswith("option name ") and " type " in line
            }
            if "Stockfish" not in name or not author:
                raise StockfishProtocolError("configured UCI engine did not identify as Stockfish")
            required = {"Threads", "Hash", "Clear Hash", "UCI_ShowWDL"}
            if not required.issubset(options):
                raise StockfishProtocolError("Stockfish omitted required deterministic options")
            self._options = frozenset(options)
            self._send("setoption name Threads value 1")
            self._send(f"setoption name Hash value {self.config.hash_mebibytes}")
            self._send("setoption name UCI_ShowWDL value true")
            self._send("isready")
            self._read_until(lambda line: line == "readyok")
            self._identity = EngineIdentity(
                name=name,
                author=author,
                binary_sha256=binary_sha256(self.config.engine_path),
                resolved_path=str(self.config.engine_path),
            )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        process = self._process
        selector = self._selector
        self._process = None
        self._selector = None
        self._options = frozenset()
        if selector is not None:
            selector.close()
        if process is None:
            return
        if process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.write(b"quit\n")
                    process.stdin.flush()
                process.wait(timeout=2)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()

    def _position_fen(self, moves: Sequence[str]) -> str:
        command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self._send(command)
        self._send("d")
        self._send("isready")
        lines = self._read_until(lambda line: line == "readyok")
        fen = next((line[5:].strip() for line in lines if line.startswith("Fen: ")), "")
        if not fen or _fen_ply(fen) != len(moves):
            raise StockfishProtocolError(
                "Stockfish rejected or truncated the supplied UCI move sequence"
            )
        return fen

    def _prepare_exact_fen(self, fen: str) -> None:
        self._send("ucinewgame")
        self._send("setoption name Clear Hash")
        self._send("isready")
        self._read_until(lambda line: line == "readyok")
        self._send(f"position fen {fen}")
        self._send("d")
        self._send("isready")
        diagnostic = self._read_until(lambda line: line == "readyok")
        echoed = next(
            (line[5:].strip() for line in diagnostic if line.startswith("Fen: ")),
            "",
        )
        if echoed != fen:
            raise StockfishProtocolError(
                "Stockfish did not echo the exact source-replayed FEN"
            )

    def _analyse_position(
        self, game: UciGame, position_index: int
    ) -> PositionEvaluation:
        prefix = game.moves[:position_index]
        if "MultiPV" in self._options:
            self._send("setoption name MultiPV value 1")
        self._send("setoption name Clear Hash")
        self._send("isready")
        self._read_until(lambda line: line == "readyok")
        fen = self._position_fen(prefix)
        self._send(f"go nodes {self.config.node_limit}")
        lines = self._read_until(lambda line: line.startswith("bestmove "))
        best_line = lines[-1]
        match = _BESTMOVE_RE.match(best_line)
        if match is None:
            raise StockfishProtocolError("Stockfish omitted bestmove")
        scored = [line for line in lines if line.startswith("info ") and " score " in line]
        exact = [
            line
            for line in scored
            if " lowerbound" not in line and " upperbound" not in line
        ]
        if not exact:
            raise StockfishProtocolError("Stockfish returned no exact scored analysis line")
        return _parse_info(
            exact[-1],
            match_id=game.match_id,
            position_index=position_index,
            fen=fen,
            best_move=match.group(1),
        )

    def analyse_fen_position(
        self,
        *,
        match_id: str,
        position_index: int,
        fen: str,
    ) -> PositionEvaluation:
        """Analyse one replay-authenticated standard-position FEN.

        This avoids retransmitting a complete move prefix for every shared
        engine-event node.  Callers remain responsible for source replay; the
        runner requires Stockfish to echo the exact FEN before analysis and
        clears all engine game/hash state for every request.
        """

        require_nonempty(match_id, "match_id")
        _validate_fen_position_input(position_index, fen)
        if "MultiPV" in self._options:
            self._send("setoption name MultiPV value 1")
        self._prepare_exact_fen(fen)

        self._send(f"go nodes {self.config.node_limit}")
        lines = self._read_until(lambda line: line.startswith("bestmove "))
        match = _BESTMOVE_RE.match(lines[-1])
        if match is None:
            raise StockfishProtocolError("Stockfish omitted bestmove")
        exact = [
            line
            for line in lines
            if line.startswith("info ")
            and " score " in line
            and " lowerbound" not in line
            and " upperbound" not in line
        ]
        if not exact:
            raise StockfishProtocolError(
                "Stockfish returned no exact scored analysis line"
            )
        return _parse_info(
            exact[-1],
            match_id=match_id,
            position_index=position_index,
            fen=fen,
            best_move=match.group(1),
        )

    def analyse_fen_lines(
        self,
        *,
        match_id: str,
        position_index: int,
        fen: str,
        multi_pv: int,
        search_moves: tuple[str, ...] = (),
    ) -> tuple[PositionEvaluation, ...]:
        """Analyse one exact FEN into a complete ranked root-line set.

        This is the bounded deep-request primitive.  Every call resets game
        and hash state, sets MultiPV explicitly, verifies Stockfish's exact FEN
        echo, and optionally constrains the root with UCI ``searchmoves``.
        The latest coherent exact line group must contain ranks
        ``1..multi_pv`` exactly once.  If a fixed-node stop interrupts a newer
        depth, that partial group is not mixed into the returned ranking;
        Stockfish's final ``bestmove`` must still agree with its latest scored
        rank-one update.  That update may be explicitly bounded when the
        fixed-node stop interrupts a newer depth; bounded lines are never
        promoted into the retained exact ranking.
        """

        require_nonempty(match_id, "match_id")
        _validate_fen_position_input(position_index, fen)
        if type(multi_pv) is not int or not 1 <= multi_pv <= 10:
            raise StockfishProtocolError("MultiPV must be an integer from 1 to 10")
        if type(search_moves) is not tuple:
            raise StockfishProtocolError("search moves must be a tuple")
        if any(
            not isinstance(move, str) or not _UCI_MOVE_RE.fullmatch(move)
            for move in search_moves
        ):
            raise StockfishProtocolError("search moves contain a malformed UCI move")
        if len(set(search_moves)) != len(search_moves) or len(search_moves) > 10:
            raise StockfishProtocolError("search moves are duplicated or exceed the bound")
        if search_moves and (multi_pv != 1 or len(search_moves) != 1):
            raise StockfishProtocolError(
                "a constrained deep request requires one move and MultiPV one"
            )
        if "MultiPV" not in self._options:
            raise StockfishProtocolError("Stockfish omitted the required MultiPV option")

        self._send(f"setoption name MultiPV value {multi_pv}")
        self._prepare_exact_fen(fen)
        command = f"go nodes {self.config.node_limit}"
        if search_moves:
            command += " searchmoves " + " ".join(search_moves)
        self._send(command)
        lines = self._read_until(lambda line: line.startswith("bestmove "))
        match = _BESTMOVE_RE.match(lines[-1])
        if match is None or not _UCI_MOVE_RE.fullmatch(match.group(1)):
            raise StockfishProtocolError("Stockfish omitted a legal-looking bestmove")
        scored = [
            line
            for line in lines
            if line.startswith("info ")
            and " score " in line
        ]
        exact = [
            line
            for line in scored
            if " lowerbound" not in line
            and " upperbound" not in line
        ]
        final_group = _latest_complete_exact_multipv_lines(
            exact, multi_pv=multi_pv
        )
        latest_rank_one = next(
            line for line in reversed(scored) if _multipv_rank(line) == 1
        )
        if match.group(1) != _pv_root_move(latest_rank_one):
            raise StockfishProtocolError(
                "Stockfish bestmove disagrees with its latest MultiPV rank-one line"
            )
        roots = tuple(_pv_root_move(line) for line in final_group)
        if len(set(roots)) != len(roots):
            raise StockfishProtocolError(
                "Stockfish complete MultiPV ranks repeat a root move"
            )
        if search_moves and roots != search_moves:
            raise StockfishProtocolError(
                "Stockfish violated the requested root-move constraint"
            )
        positions = tuple(
            _parse_info(
                line,
                match_id=match_id,
                position_index=position_index,
                fen=fen,
                best_move=root,
            )
            for line, root in zip(final_group, roots, strict=True)
        )
        for position in positions:
            _validate_deep_variation(position.fen, tuple(position.pv_uci.split()))
        return positions

    def analyse(self, games: Iterable[UciGame]) -> StockfishAnalysis:
        ordered = tuple(games)
        if not ordered:
            raise DomainValidationError("Stockfish analysis requires at least one game")
        if len({game.match_id for game in ordered}) != len(ordered):
            raise DomainValidationError("Stockfish analysis game IDs must be unique")
        if sum(len(game.moves) for game in ordered) > MAX_ANALYSIS_POSITIONS:
            raise DomainValidationError(
                f"Stockfish analysis exceeds the {MAX_ANALYSIS_POSITIONS}-position limit"
            )
        positions: list[PositionEvaluation] = []
        features: list[MoveEngineFeature] = []
        summaries: list[GameEngineFeatures] = []
        for game in ordered:
            self._send("ucinewgame")
            game_positions = tuple(
                self._analyse_position(game, index) for index in range(len(game.moves))
            )
            game_move_features, game_summary = derive_game_features(game, game_positions)
            positions.extend(game_positions)
            features.extend(game_move_features)
            summaries.append(game_summary)
        return StockfishAnalysis(
            engine=self.identity,
            config=self.config,
            games=ordered,
            positions=tuple(positions),
            move_features=tuple(features),
            game_features=tuple(summaries),
        )

    def analyse_positions(
        self,
        games: Iterable[UciGame],
        position_indices: dict[str, Iterable[int]],
    ) -> tuple[PositionEvaluation, ...]:
        """Analyse an explicit, bounded set of pre-move positions.

        This is the source-neutral deep-validation boundary used by tactical
        extraction.  Callers must identify every game explicitly and cannot
        request a terminal position after the final recorded move.
        """

        ordered = tuple(games)
        if not ordered:
            raise DomainValidationError("Stockfish analysis requires at least one game")
        game_ids = {game.match_id for game in ordered}
        if len(game_ids) != len(ordered):
            raise DomainValidationError("Stockfish analysis game IDs must be unique")
        unknown = set(position_indices) - game_ids
        if unknown:
            raise DomainValidationError("selected positions reference an unknown game")

        normalized: dict[str, tuple[int, ...]] = {}
        for game in ordered:
            raw_indices = tuple(position_indices.get(game.match_id, ()))
            if any(isinstance(index, bool) or not isinstance(index, int) for index in raw_indices):
                raise DomainValidationError("selected position indices must be integers")
            indices = tuple(sorted(set(raw_indices)))
            if any(index < 0 or index >= len(game.moves) for index in indices):
                raise DomainValidationError(
                    "selected position index is outside the recorded game"
                )
            if indices:
                normalized[game.match_id] = indices
        selected_count = sum(len(indices) for indices in normalized.values())
        if selected_count == 0:
            raise DomainValidationError("at least one position must be selected")
        if selected_count > MAX_ANALYSIS_POSITIONS:
            raise DomainValidationError(
                f"Stockfish analysis exceeds the {MAX_ANALYSIS_POSITIONS}-position limit"
            )

        positions: list[PositionEvaluation] = []
        for game in ordered:
            indices = normalized.get(game.match_id)
            if not indices:
                continue
            self._send("ucinewgame")
            positions.extend(self._analyse_position(game, index) for index in indices)
        return tuple(positions)


def _category(loss: int) -> str:
    if loss >= 200:
        return "blunder"
    if loss >= 100:
        return "mistake"
    if loss >= 50:
        return "inaccuracy"
    return "normal"


def derive_game_features(
    game: UciGame, positions: Sequence[PositionEvaluation]
) -> tuple[tuple[MoveEngineFeature, ...], GameEngineFeatures]:
    if len(positions) != len(game.moves):
        raise DomainValidationError("one pre-move evaluation is required for each ply")
    if any(
        position.match_id != game.match_id or position.position_index != index
        for index, position in enumerate(positions)
    ):
        raise DomainValidationError("position evaluations do not align with the game")
    features: list[MoveEngineFeature] = []
    for index, (before, after) in enumerate(zip(positions, positions[1:])):
        mover = "white" if index % 2 == 0 else "black"
        mate_transition = before.score_kind == "mate" or after.score_kind == "mate"
        if mate_transition:
            loss = None
            swing = None
            category = "mate_transition"
        else:
            assert before.centipawns_white is not None and after.centipawns_white is not None
            multiplier = 1 if mover == "white" else -1
            before_mover = before.centipawns_white * multiplier
            after_mover = after.centipawns_white * multiplier
            loss = max(0, before_mover - after_mover)
            swing = abs(after.centipawns_white - before.centipawns_white)
            category = _category(loss)
        features.append(
            MoveEngineFeature(
                match_id=game.match_id,
                ply=index + 1,
                played_move_uci=game.moves[index],
                mover=mover,
                centipawn_loss=loss,
                absolute_eval_swing=swing,
                mate_transition=mate_transition,
                category=category,
            )
        )

    def side_values(side: str) -> list[MoveEngineFeature]:
        return [feature for feature in features if feature.mover == side]

    def mean_loss(values: Sequence[MoveEngineFeature]) -> float:
        losses = [value.centipawn_loss for value in values if value.centipawn_loss is not None]
        return sum(losses) / len(losses) if losses else 0.0

    white = side_values("white")
    black = side_values("black")
    centipawn_features = [feature for feature in features if not feature.mate_transition]
    summary = GameEngineFeatures(
        match_id=game.match_id,
        analysed_positions=len(positions),
        analysed_transitions=len(features),
        analysed_centipawn_transitions=len(centipawn_features),
        mate_transitions=len(features) - len(centipawn_features),
        mean_absolute_eval_swing=(
            sum(
                feature.absolute_eval_swing
                for feature in centipawn_features
                if feature.absolute_eval_swing is not None
            )
            / len(centipawn_features)
            if centipawn_features
            else 0.0
        ),
        white_mean_centipawn_loss=mean_loss(white),
        black_mean_centipawn_loss=mean_loss(black),
        white_max_centipawn_loss=max(
            (value.centipawn_loss for value in white if value.centipawn_loss is not None),
            default=0,
        ),
        black_max_centipawn_loss=max(
            (value.centipawn_loss for value in black if value.centipawn_loss is not None),
            default=0,
        ),
        white_blunders=sum(value.category == "blunder" for value in white),
        black_blunders=sum(value.category == "blunder" for value in black),
        white_mistakes=sum(value.category == "mistake" for value in white),
        black_mistakes=sum(value.category == "mistake" for value in black),
        white_inaccuracies=sum(value.category == "inaccuracy" for value in white),
        black_inaccuracies=sum(value.category == "inaccuracy" for value in black),
        white_mate_transitions=sum(value.mate_transition for value in white),
        black_mate_transitions=sum(value.mate_transition for value in black),
    )
    return tuple(features), summary
