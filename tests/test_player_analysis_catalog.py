from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab import board_structure_player_statistics as statistics
from probability_lab.player_analysis_catalog import (
    PLAYER_ANALYSIS_CATALOG_SCHEMA_VERSION,
    PlayerAnalysisCatalogDataset,
    write_player_analysis_catalog_database,
)
from test_board_structure_player_statistics import _game, _vector
from test_player_game_explorer import _dataset as explorer_dataset


def _catalog_dataset() -> PlayerAnalysisCatalogDataset:
    explorer = explorer_dataset()
    outcomes = tuple(
        _game(
            game.source_game_id,
            game.white_player_id,
            game.black_player_id,
            game.result,
            game.event_start_utc,
        )
        for game in explorer.games
    )
    vectors = tuple(
        vector
        for index, game in enumerate(explorer.games)
        for vector in (
            _vector(
                game.source_game_id,
                game.black_player_id,
                game.white_player_id,
                "black",
                game.event_start_utc,
                castling="queenside" if index == 0 else "kingside",
            ),
            _vector(
                game.source_game_id,
                game.white_player_id,
                game.black_player_id,
                "white",
                game.event_start_utc,
                castling="kingside" if index == 0 else "queenside",
            ),
        )
    )
    summary = statistics._summarize_player_statistics(
        outcomes,
        vectors,
        source_plan_v2_id=explorer.source_plan_v2_id,
    )
    return PlayerAnalysisCatalogDataset(
        explorer_dataset=explorer,
        board_structure_summary=summary,
        board_structure_vectors=vectors,
    )


class PlayerAnalysisCatalogTests(unittest.TestCase):
    def test_catalog_conserves_rows_and_supports_exact_queries(self) -> None:
        dataset = _catalog_dataset()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "analysis.sqlite3"
            result = write_player_analysis_catalog_database(dataset, output)
            self.assertEqual(oct(output.stat().st_mode & 0o777), "0o600")
            self.assertEqual(result.byte_count, output.stat().st_size)
            connection = sqlite3.connect(f"file:{output}?mode=ro", uri=True)
            try:
                metadata = dict(connection.execute("SELECT key, value FROM metadata"))
                self.assertEqual(
                    metadata["catalog_schema_version"],
                    PLAYER_ANALYSIS_CATALOG_SCHEMA_VERSION,
                )
                self.assertEqual(
                    (
                        connection.execute("SELECT COUNT(*) FROM games").fetchone()[0],
                        connection.execute("SELECT COUNT(*) FROM moves").fetchone()[0],
                        connection.execute(
                            "SELECT COUNT(*) FROM board_structure_player_games"
                        ).fetchone()[0],
                        connection.execute(
                            "SELECT COUNT(*) FROM board_structure_measurements"
                        ).fetchone()[0],
                    ),
                    (2, 8, 4, 156),
                )
                alpha_castling = connection.execute(
                    "SELECT COUNT(*), SUM(m.numerator), SUM(m.denominator) "
                    "FROM board_structure_measurements m "
                    "JOIN board_structure_player_games pg "
                    "ON pg.structural_player_game_id = m.structural_player_game_id "
                    "WHERE pg.player_id = 'alpha' "
                    "AND m.metric_code = 'focal_castling.any'"
                ).fetchone()
                self.assertEqual(alpha_castling, (2, 2, 2))
                self.assertEqual(
                    connection.execute(
                        "SELECT COUNT(*) FROM board_structure_measurements m "
                        "JOIN board_structure_player_games pg "
                        "ON pg.structural_player_game_id = m.structural_player_game_id "
                        "WHERE pg.player_id = 'alpha' "
                        "AND m.metric_code = 'binary.own_isolated_pawn_present.endgame.share' "
                        "AND m.status = 'not_applicable'"
                    ).fetchone(),
                    (2,),
                )
                self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            finally:
                connection.close()
            self.assertFalse(Path(f"{output}-wal").exists())
            self.assertFalse(Path(f"{output}-journal").exists())


if __name__ == "__main__":
    unittest.main()
