from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path

from probability_lab.chess_classification import replay_uci_positions
from probability_lab.opening_classification import load_lichess_opening_tsv
from probability_lab.performance import PerformancePosition
from probability_lab.performance_evidence import run_performance_batch
from test_performance_evidence import RETRIEVED, USERNAME, _contract, _create_source_store


class LegalPositionEngine:
    """Deterministic test engine whose FENs are exact independent replays."""

    def __init__(self, *, node_limit: int = 1_000) -> None:
        self._contract = _contract(node_limit=node_limit)
        self.calls: list[str] = []

    @property
    def contract(self):
        return self._contract

    def analyse_complete_game(self, game):
        self.calls.append(game.match_id)
        replayed = replay_uci_positions(game.moves, match_id=game.match_id)
        return tuple(
            PerformancePosition(
                source_game_id=game.match_id,
                position_index=item.position_index,
                fen=item.fen,
                side_to_move=item.side_to_move,
                score_kind="cp",
                centipawns_white=0,
                mate_for_white=None,
                wdl_white=(500, 0, 500),
                best_move_uci="a2a3",
                depth=8,
                selective_depth=10,
                nodes=self.contract.node_limit,
                pv_uci="a2a3",
            )
            for item in replayed
        )


def create_legal_performance_run(
    path: Path,
    *,
    game_offset: int = 0,
    max_games: int = 1,
    node_limit: int = 1_000,
):
    json_id, _, _ = _create_source_store(path)
    engine = LegalPositionEngine(node_limit=node_limit)
    result = run_performance_batch(
        path,
        username=USERNAME,
        acquisition_id=json_id,
        engine=engine,
        clock=lambda: RETRIEVED,
        game_offset=game_offset,
        max_games=max_games,
    )
    assert result.run_id is not None
    return result.run_id, engine


def opening_book_for_moves(
    moves: tuple[str, ...],
    *,
    corpus_version: str = "fixture-v1",
    ambiguous: bool = False,
):
    prefix = moves[:2]
    epd = replay_uci_positions(prefix, match_id="book-fixture")[-1].position_key
    rows = [
        ("A00", "Fixture Opening", "1. f3 e5", " ".join(prefix), epd),
    ]
    if ambiguous:
        rows.append(
            ("A01", "Conflicting Fixture", "1. f3 e5 {alt}", " ".join(prefix), epd)
        )
    text = "eco\tname\tpgn\tuci\tepd\n" + "".join(
        "\t".join(row) + "\n" for row in rows
    )
    raw = text.encode("utf-8")
    return load_lichess_opening_tsv(
        raw,
        corpus_version=corpus_version,
        expected_sha256=hashlib.sha256(raw).hexdigest(),
    )


def unknown_opening_book():
    moves = ("d2d4", "d7d5")
    epd = replay_uci_positions(moves, match_id="unknown-book")[-1].position_key
    text = (
        "eco\tname\tpgn\tuci\tepd\n"
        f"D00\tQueen Pawn Fixture\t1. d4 d5\t{' '.join(moves)}\t{epd}\n"
    )
    raw = text.encode("utf-8")
    return load_lichess_opening_tsv(
        raw,
        corpus_version="unknown-fixture-v1",
        expected_sha256=hashlib.sha256(raw).hexdigest(),
    )


def later_clock() -> datetime:
    return datetime(2025, 2, 2, tzinfo=timezone.utc)


def tree_snapshot(root: Path) -> tuple[tuple[str, int, int, str], ...]:
    return tuple(
        (
            str(candidate.relative_to(root)),
            candidate.stat().st_size,
            candidate.stat().st_mtime_ns,
            hashlib.sha256(candidate.read_bytes()).hexdigest(),
        )
        for candidate in sorted(root.rglob("*"))
        if candidate.is_file()
    )
