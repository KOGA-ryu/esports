from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    OPENING_CLASSIFIER_VERSION,
)
from probability_lab.player_game_explorer import (
    EXPLORER_SCHEMA_VERSION,
    PlayerGameExplorerDataset,
    PlayerGameExplorerError,
    PlayerGameExplorerGame,
    PlayerGameExplorerMove,
    write_player_game_explorer_database,
)


UTC = timezone.utc


def _game(
    number: int,
    *,
    white: str,
    black: str,
    result: str,
    classified: bool,
) -> PlayerGameExplorerGame:
    start = datetime(2026, 8, number, 12, 0, tzinfo=UTC)
    return PlayerGameExplorerGame(
        source_game_id=f"chesscom-game-v1:{number:064x}",
        canonical_game_url=f"https://www.chess.com/game/live/{number}",
        event_start_utc=start,
        event_end_utc=start + timedelta(minutes=4),
        rated=True,
        rules="chess",
        time_class="blitz",
        time_control="180",
        white_player_id=white,
        black_player_id=black,
        white_rating_postgame_observed=2100 + number,
        black_rating_postgame_observed=2000 + number,
        result=result,
        ply_count=4,
        opening_status="classified" if classified else "unknown",
        opening_eco="C20" if classified else None,
        opening_name="King's Pawn Game" if classified else None,
        opening_last_book_ply=2 if classified else None,
        opening_classification_id=f"opening-classification-v1:{number:064x}",
    )


def _moves(game: PlayerGameExplorerGame) -> tuple[PlayerGameExplorerMove, ...]:
    uci = ("e2e4", "e7e5", "g1f3", "b8c6")
    san = ("e4", "e5", "Nf3", "Nc6")
    output = []
    for ply in range(1, 5):
        white = ply % 2 == 1
        output.append(PlayerGameExplorerMove(
            source_game_id=game.source_game_id,
            player_id=game.white_player_id if white else game.black_player_id,
            opponent_id=game.black_player_id if white else game.white_player_id,
            player_color="white" if white else "black",
            ply=ply,
            move_number=(ply + 1) // 2,
            played_move_san=san[ply - 1],
            played_move_uci=uci[ply - 1],
            position_phase="opening",
            forcedness_status="nonforced",
            legal_move_count=20,
            decision_start_clock_ms=180_000 - (ply - 1) * 1_000,
            clock_remaining_after_move_ms=179_000 - (ply - 1) * 1_000,
            elapsed_move_ms=1_000,
            elapsed_status="derived_clock_difference",
        ))
    return tuple(output)


def _dataset() -> PlayerGameExplorerDataset:
    games = (
        _game(1, white="alpha", black="beta", result="1-0", classified=True),
        _game(2, white="beta", black="alpha", result="1/2-1/2", classified=False),
    )
    return PlayerGameExplorerDataset(
        source_plan_v2_id=f"chess-cohort-source-chunk-plan-v2:{'a' * 64}",
        opening_corpus_id=BUNDLED_LICHESS_OPENING_CORPUS_ID,
        opening_classifier_version=OPENING_CLASSIFIER_VERSION,
        source_bundle_count=1,
        target_lineage_occurrence_count=2,
        parsed_target_lineage_occurrence_count=2,
        games=games,
        moves=tuple(move for game in games for move in _moves(game)),
    )


class PlayerGameExplorerTests(unittest.TestCase):
    def test_dataset_conserves_games_and_reciprocal_moves(self) -> None:
        value = _dataset()
        self.assertEqual(value.schema_version, EXPLORER_SCHEMA_VERSION)
        self.assertEqual(len(value.games), 2)
        self.assertEqual(len(value.moves), 8)

    def test_dataset_refuses_missing_or_foreign_move(self) -> None:
        value = _dataset()
        with self.assertRaises(PlayerGameExplorerError):
            replace(value, moves=value.moves[:-1])
        with self.assertRaises(PlayerGameExplorerError):
            replace(
                value,
                moves=(
                    replace(value.moves[0], source_game_id=f"chesscom-game-v1:{'f' * 64}"),
                    *value.moves[1:],
                ),
            )

    def test_database_preserves_perspective_outcomes_and_openings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "explorer.sqlite3"
            write_player_game_explorer_database(_dataset(), output)
            connection = sqlite3.connect(f"file:{output}?mode=ro", uri=True)
            try:
                alpha = connection.execute(
                    "SELECT outcome, player_color FROM player_games "
                    "WHERE player_id = 'alpha' ORDER BY source_game_id"
                ).fetchall()
                self.assertEqual(alpha, [("win", "white"), ("draw", "black")])
                openings = connection.execute(
                    "SELECT opening_status, opening_eco, opening_name FROM games "
                    "ORDER BY source_game_id"
                ).fetchall()
                self.assertEqual(
                    openings,
                    [
                        ("classified", "C20", "King's Pawn Game"),
                        ("unknown", None, None),
                    ],
                )
            finally:
                connection.close()

    def test_database_metadata_and_counts_conserve(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "explorer.sqlite3"
            write_player_game_explorer_database(_dataset(), output)
            connection = sqlite3.connect(f"file:{output}?mode=ro", uri=True)
            try:
                metadata = dict(connection.execute("SELECT key, value FROM metadata"))
                self.assertEqual(metadata["schema_version"], EXPLORER_SCHEMA_VERSION)
                self.assertEqual(metadata["game_count"], "2")
                self.assertEqual(metadata["player_game_count"], "4")
                self.assertEqual(metadata["decision_count"], "8")
                self.assertEqual(metadata["engine_evidence_present"], "false")
                self.assertEqual(
                    connection.execute("PRAGMA integrity_check").fetchone(), ("ok",)
                )
            finally:
                connection.close()

    def test_database_is_mode_0600_and_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "explorer.sqlite3"
            result = write_player_game_explorer_database(_dataset(), output)
            self.assertEqual(result.output_path, output)
            self.assertEqual(result.byte_count, output.stat().st_size)
            self.assertEqual(oct(output.stat().st_mode & 0o777), "0o600")
            self.assertEqual(len(result.sha256), 64)
            before = output.read_bytes()
            with self.assertRaises(PlayerGameExplorerError):
                write_player_game_explorer_database(_dataset(), output)
            self.assertEqual(output.read_bytes(), before)
            self.assertFalse(Path(f"{output}-wal").exists())
            self.assertFalse(Path(f"{output}-journal").exists())


if __name__ == "__main__":
    unittest.main()
