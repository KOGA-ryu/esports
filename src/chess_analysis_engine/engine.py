from __future__ import annotations

import hashlib
import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator

import chess
import chess.engine

from .models import (
    SCREEN_TIMELINE_VERSION,
    EngineLine,
    EngineMoment,
    GameAnalysis,
    MoveEvaluation,
)
from .pgn import ParsedGame, iter_positions


MATE_SCORE_CP = 100_000
MECHANICAL_REASONS = {
    "capture",
    "check",
    "checkmate",
    "en-passant",
    "fork",
    "pin-created",
}


@dataclass(frozen=True, slots=True)
class EnginePolicy:
    screen_nodes: int = 8_000
    deep_nodes: int = 80_000
    multipv: int = 3
    minimum_loss_cp: int = 50
    maximum_deep_moments: int = 12

    def __post_init__(self) -> None:
        if not 500 <= self.screen_nodes <= 1_000_000:
            raise ValueError("screen_nodes is outside its safe range")
        if not self.screen_nodes <= self.deep_nodes <= 10_000_000:
            raise ValueError("deep_nodes must be at least screen_nodes")
        if not 1 <= self.multipv <= 5:
            raise ValueError("multipv must be from one through five")
        if not 0 <= self.minimum_loss_cp <= 5_000:
            raise ValueError("minimum_loss_cp is outside its safe range")
        if not 1 <= self.maximum_deep_moments <= 64:
            raise ValueError("maximum_deep_moments is outside its safe range")

    def to_mapping(self) -> dict[str, int]:
        return {
            "deep_nodes": self.deep_nodes,
            "maximum_deep_moments": self.maximum_deep_moments,
            "minimum_loss_cp": self.minimum_loss_cp,
            "multipv": self.multipv,
            "screen_nodes": self.screen_nodes,
        }


@dataclass(frozen=True, slots=True)
class _Evaluation:
    numeric_cp: int
    score_cp: int | None
    mate_in: int | None
    depth: int
    selective_depth: int
    nodes: int
    pv: tuple[chess.Move, ...]


@dataclass(frozen=True, slots=True)
class _EngineBinarySnapshot:
    device: int
    inode: int
    mode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    sha256: str


def _binary_snapshot(descriptor: int) -> _EngineBinarySnapshot:
    before = os.fstat(descriptor)
    if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
        raise ValueError("Stockfish path is not a nonempty regular file")
    os.lseek(descriptor, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
    after = os.fstat(descriptor)
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if before_identity != after_identity:
        raise ValueError("Stockfish binary changed while it was being fingerprinted")
    return _EngineBinarySnapshot(
        device=after.st_dev,
        inode=after.st_ino,
        mode=after.st_mode,
        size=after.st_size,
        mtime_ns=after.st_mtime_ns,
        ctime_ns=after.st_ctime_ns,
        sha256=digest.hexdigest(),
    )


def _assert_binary_path_matches(
    binary: Path,
    expected: _EngineBinarySnapshot,
) -> None:
    try:
        current = os.stat(binary, follow_symlinks=False)
    except OSError as exc:
        raise ValueError("Stockfish binary disappeared during analysis") from exc
    if (
        not stat.S_ISREG(current.st_mode)
        or current.st_dev != expected.device
        or current.st_ino != expected.inode
        or current.st_mode != expected.mode
        or current.st_size != expected.size
        or current.st_mtime_ns != expected.mtime_ns
        or current.st_ctime_ns != expected.ctime_ns
    ):
        raise ValueError("Stockfish binary path changed during analysis")


def _assert_binary_unchanged(
    binary: Path,
    descriptor: int,
    expected: _EngineBinarySnapshot,
) -> None:
    _assert_binary_path_matches(binary, expected)
    if _binary_snapshot(descriptor) != expected:
        raise ValueError("Stockfish binary content changed during analysis")
    _assert_binary_path_matches(binary, expected)


@contextmanager
def _validated_stockfish_path(
    binary: Path,
) -> Iterator[tuple[chess.engine.SimpleEngine, _EngineBinarySnapshot]]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(binary, flags)
    except OSError as exc:
        raise ValueError("Stockfish binary could not be opened for validation") from exc
    try:
        expected = _binary_snapshot(descriptor)
        _assert_binary_path_matches(binary, expected)
        with chess.engine.SimpleEngine.popen_uci(str(binary)) as engine:
            _assert_binary_path_matches(binary, expected)
            yield engine, expected
        _assert_binary_unchanged(binary, descriptor, expected)
    finally:
        os.close(descriptor)


def _evaluation(info: dict[str, Any], pov: chess.Color) -> _Evaluation:
    score_value = info.get("score")
    if not isinstance(score_value, chess.engine.PovScore):
        raise ValueError("Stockfish response lacks a score")
    score = score_value.pov(pov)
    mate_in = score.mate()
    ordinary_cp = score.score()
    numeric = score.score(mate_score=MATE_SCORE_CP)
    if numeric is None:
        raise ValueError("Stockfish score cannot be normalized")
    pv = tuple(item for item in info.get("pv", ()) if isinstance(item, chess.Move))
    return _Evaluation(
        numeric_cp=int(numeric),
        score_cp=None if ordinary_cp is None else int(ordinary_cp),
        mate_in=None if mate_in is None else int(mate_in),
        depth=int(info.get("depth", 0)),
        selective_depth=int(info.get("seldepth", 0)),
        nodes=int(info.get("nodes", 0)),
        pv=pv,
    )


def _raw_position(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    *,
    nodes: int,
) -> dict[str, Any] | None:
    if board.is_game_over(claim_draw=False):
        return None
    result = engine.analyse(board, chess.engine.Limit(nodes=nodes))
    if not isinstance(result, dict):
        raise ValueError("Stockfish returned an unexpected screen result")
    return result


def _from_raw_position(
    raw: dict[str, Any] | None,
    board: chess.Board,
    pov: chess.Color,
) -> _Evaluation:
    if raw is not None:
        return _evaluation(raw, pov)
    outcome = board.outcome(claim_draw=False)
    if outcome is None or outcome.winner is None:
        return _Evaluation(0, 0, None, 0, 0, 0, ())
    numeric = MATE_SCORE_CP if outcome.winner == pov else -MATE_SCORE_CP
    return _Evaluation(numeric, None, 0, 0, 0, 0, ())


def _one(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    *,
    nodes: int,
    pov: chess.Color,
) -> _Evaluation:
    return _from_raw_position(
        _raw_position(engine, board, nodes=nodes),
        board,
        pov,
    )


def _lines(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    *,
    nodes: int,
    multipv: int,
    pov: chess.Color,
) -> tuple[_Evaluation, ...]:
    count = min(multipv, board.legal_moves.count())
    if count <= 0:
        return ()
    result = engine.analyse(
        board,
        chess.engine.Limit(nodes=nodes),
        multipv=count,
    )
    rows = [result] if isinstance(result, dict) else list(result)
    return tuple(_evaluation(item, pov) for item in rows)


def _classification(loss_cp: int, best: _Evaluation, played: _Evaluation) -> str:
    if played.numeric_cp >= MATE_SCORE_CP:
        return "best-or-near-best"
    if played.numeric_cp <= -MATE_SCORE_CP:
        return "mate-allowed"
    if best.mate_in is not None and best.mate_in > 0 and (
        played.mate_in is None or played.mate_in <= 0
    ):
        return "missed-mate"
    if played.mate_in is not None and played.mate_in < 0:
        return "mate-allowed"
    if loss_cp <= 20:
        return "best-or-near-best"
    if loss_cp < 50:
        return "good"
    if loss_cp < 100:
        return "inaccuracy"
    if loss_cp < 200:
        return "mistake"
    return "blunder"


def _root_move(value: _Evaluation) -> str | None:
    return value.pv[0].uci() if value.pv else None


def _engine_line(rank: int, value: _Evaluation) -> EngineLine:
    return EngineLine(
        rank=rank,
        root_move_uci=_root_move(value) or "",
        score_cp=value.score_cp,
        mate_in=value.mate_in,
        depth=value.depth,
        selective_depth=value.selective_depth,
        nodes=value.nodes,
        pv_uci=tuple(move.uci() for move in value.pv),
    )


def _candidate_reasons(tags: Iterable[str], loss_cp: int, threshold: int) -> tuple[str, ...]:
    reasons = {tag for tag in tags if tag in MECHANICAL_REASONS or tag.startswith("promotion-")}
    if "long-think" in tags:
        reasons.add("long-think")
    if loss_cp >= threshold:
        reasons.add("evaluation-loss")
    return tuple(sorted(reasons))


def _ordinary_loss_cp(best: _Evaluation, played: _Evaluation) -> int | None:
    if best.score_cp is None or played.score_cp is None:
        return None
    return max(0, best.score_cp - played.score_cp)


def analyze_with_stockfish(
    parsed: ParsedGame,
    mechanical: GameAnalysis,
    *,
    stockfish_path: Path,
    policy: EnginePolicy = EnginePolicy(),
) -> GameAnalysis:
    if not isinstance(stockfish_path, Path):
        raise ValueError("stockfish_path must be a Path")
    binary = stockfish_path.expanduser().resolve(strict=True)
    if not binary.is_file():
        raise ValueError("Stockfish path is not a regular file")
    policy.__post_init__()
    positions = tuple(iter_positions(parsed))
    if len(positions) != len(mechanical.moves) + 1:
        raise ValueError("position and move counts differ")

    with _validated_stockfish_path(binary) as (engine, binary_snapshot):
        available = engine.options
        configuration: dict[str, Any] = {}
        if "Threads" in available:
            configuration["Threads"] = 1
        if "Hash" in available:
            configuration["Hash"] = 64
        if configuration:
            engine.configure(configuration)

        # One shallow engine call per unique mainline position. The score object is
        # then projected to either player's point of view, avoiding the old 2N
        # before/after pattern.
        shallow_positions = tuple(
            _raw_position(engine, position, nodes=policy.screen_nodes)
            for position in positions
        )
        shallow: list[tuple[_Evaluation, _Evaluation, int, tuple[str, ...]]] = []
        for index, move_row in enumerate(mechanical.moves):
            mover = positions[index].turn
            best = _from_raw_position(
                shallow_positions[index],
                positions[index],
                mover,
            )
            played = _from_raw_position(
                shallow_positions[index + 1],
                positions[index + 1],
                mover,
            )
            loss = max(0, best.numeric_cp - played.numeric_cp)
            reasons = _candidate_reasons(move_row.tags, loss, policy.minimum_loss_cp)
            shallow.append((best, played, loss, reasons))

        candidate_indexes = [index for index, item in enumerate(shallow) if item[3]]
        candidate_indexes.sort(
            key=lambda index: (
                shallow[index][2],
                "checkmate" in mechanical.moves[index].tags,
                len(shallow[index][3]),
                index,
            ),
            reverse=True,
        )
        selected = set(candidate_indexes[: policy.maximum_deep_moments])
        moments: list[EngineMoment] = []
        for index in sorted(selected):
            mover = positions[index].turn
            best_lines = _lines(
                engine,
                positions[index],
                nodes=policy.deep_nodes,
                multipv=policy.multipv,
                pov=mover,
            )
            if not best_lines:
                continue
            played = _one(
                engine,
                positions[index + 1],
                nodes=policy.deep_nodes,
                pov=mover,
            )
            best = best_lines[0]
            loss = max(0, best.numeric_cp - played.numeric_cp)
            moments.append(
                EngineMoment(
                    ply=index + 1,
                    selection_reasons=shallow[index][3],
                    classification=_classification(loss, best, played),
                    played_move_uci=mechanical.moves[index].uci,
                    best_move_uci=_root_move(best),
                    loss_cp=_ordinary_loss_cp(best, played),
                    best_score_cp=best.score_cp,
                    best_mate_in=best.mate_in,
                    played_score_cp=played.score_cp,
                    played_mate_in=played.mate_in,
                    lines=tuple(
                        _engine_line(rank, line)
                        for rank, line in enumerate(best_lines, start=1)
                    ),
                )
            )

        retained_plys = {moment.ply for moment in moments}
        move_evaluations = tuple(
            MoveEvaluation(
                ply=index + 1,
                color=mechanical.moves[index].color,
                played_move_uci=mechanical.moves[index].uci,
                best_move_uci=_root_move(best),
                score_before_cp=best.score_cp,
                mate_before=best.mate_in,
                score_after_cp=played.score_cp,
                mate_after=played.mate_in,
                loss_cp=_ordinary_loss_cp(best, played),
                classification=_classification(loss, best, played),
                depth_before=best.depth,
                selective_depth_before=best.selective_depth,
                nodes_before=best.nodes,
                depth_after=played.depth,
                selective_depth_after=played.selective_depth,
                nodes_after=played.nodes,
                selection_reasons=reasons,
                deep_analysis_retained=index + 1 in retained_plys,
            )
            for index, (best, played, loss, reasons) in enumerate(shallow)
        )

        engine_metadata = {
            "author": str(engine.id.get("author", "")),
            "binary_binding": "path-and-content-validated-before-and-after-process",
            "binary_sha256": binary_snapshot.sha256,
            "executed_bytes_descriptor_authenticated": False,
            "name": str(engine.id.get("name", "Stockfish")),
            "policy": policy.to_mapping(),
            "screen_timeline": SCREEN_TIMELINE_VERSION,
            "selection": "shallow-all-positions-then-bounded-deep-moments",
        }
    return replace(
        mechanical,
        move_evaluations=move_evaluations,
        engine_moments=tuple(moments),
        engine=engine_metadata,
    )
