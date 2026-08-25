from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    OPENING_CLASSIFIER_VERSION,
)
from probability_lab.performance import PerformanceEngineContract
from probability_lab.player_game_engine_explorer import (
    ENGINE_EXPLORER_SCHEMA_VERSION,
    PlayerGameEngineDataset,
    PlayerGameEngineExplorerError,
    PlayerGameEngineGame,
    PlayerGameEngineLineage,
    PlayerGameEngineMove,
    _resolve_engine_store_path,
    write_player_game_engine_explorer_database,
)
from probability_lab.player_game_explorer import (
    PlayerGameExplorerDataset,
    PlayerGameExplorerGame,
    PlayerGameExplorerMove,
    write_player_game_explorer_database,
)


UTC = timezone.utc
GAME_A = "chesscom-game-v1:" + "1" * 64
GAME_B = "chesscom-game-v1:" + "2" * 64
RUN_A = "performance-analysis-run-v2:" + "a" * 64


def _source_dataset() -> PlayerGameExplorerDataset:
    start = datetime(2026, 8, 1, 12, tzinfo=UTC)
    games = (
        PlayerGameExplorerGame(
            source_game_id=GAME_A,
            canonical_game_url="https://example.test/game/a",
            event_start_utc=start,
            event_end_utc=start + timedelta(minutes=3),
            rated=True,
            rules="chess",
            time_class="blitz",
            time_control="180",
            white_player_id="alpha",
            black_player_id="beta",
            white_rating_postgame_observed=2100,
            black_rating_postgame_observed=2050,
            result="1-0",
            ply_count=2,
            opening_status="unknown",
            opening_eco=None,
            opening_name=None,
            opening_last_book_ply=None,
            opening_classification_id="opening-classification-v1:" + "3" * 64,
        ),
        PlayerGameExplorerGame(
            source_game_id=GAME_B,
            canonical_game_url="https://example.test/game/b",
            event_start_utc=start + timedelta(days=1),
            event_end_utc=start + timedelta(days=1, minutes=3),
            rated=True,
            rules="chess",
            time_class="blitz",
            time_control="180",
            white_player_id="beta",
            black_player_id="alpha",
            white_rating_postgame_observed=2060,
            black_rating_postgame_observed=2110,
            result="1/2-1/2",
            ply_count=2,
            opening_status="unknown",
            opening_eco=None,
            opening_name=None,
            opening_last_book_ply=None,
            opening_classification_id="opening-classification-v1:" + "4" * 64,
        ),
    )
    moves: list[PlayerGameExplorerMove] = []
    for game, ucis, sans in (
        (games[0], ("e2e4", "e7e5"), ("e4", "e5")),
        (games[1], ("d2d4", "d7d5"), ("d4", "d5")),
    ):
        for index, (uci, san) in enumerate(zip(ucis, sans), start=1):
            white = index % 2 == 1
            moves.append(PlayerGameExplorerMove(
                source_game_id=game.source_game_id,
                player_id=game.white_player_id if white else game.black_player_id,
                opponent_id=game.black_player_id if white else game.white_player_id,
                player_color="white" if white else "black",
                ply=index,
                move_number=(index + 1) // 2,
                played_move_san=san,
                played_move_uci=uci,
                position_phase="opening",
                forcedness_status="nonforced",
                legal_move_count=20,
                decision_start_clock_ms=180_000,
                clock_remaining_after_move_ms=179_000,
                elapsed_move_ms=1_000,
                elapsed_status="derived_clock_difference",
            ))
    return PlayerGameExplorerDataset(
        source_plan_v2_id="chess-cohort-source-chunk-plan-v2:" + "5" * 64,
        opening_corpus_id=BUNDLED_LICHESS_OPENING_CORPUS_ID,
        opening_classifier_version=OPENING_CLASSIFIER_VERSION,
        source_bundle_count=1,
        target_lineage_occurrence_count=2,
        parsed_target_lineage_occurrence_count=2,
        games=games,
        moves=tuple(moves),
    )


def _engine() -> PerformanceEngineContract:
    return PerformanceEngineContract(
        engine_name="Stockfish Test",
        engine_author="test",
        engine_binary_sha256="6" * 64,
        engine_resolved_path="/tmp/stockfish-test",
        node_limit=1_000,
        hash_mebibytes=16,
    )


def _engine_move(ply: int, uci: str) -> PlayerGameEngineMove:
    return PlayerGameEngineMove(
        source_game_id=GAME_A,
        ply=ply,
        played_move_uci=uci,
        mover="white" if ply % 2 else "black",
        expected_before_millionths=700_000,
        expected_after_millionths=650_000,
        wdl_loss_millionths=50_000,
        centipawn_loss=20,
        missed_winning_advantage=False,
        missed_forced_mate=False,
        severity="mistake",
        before_score_kind="cp",
        before_centipawns_white=30,
        before_mate_for_white=None,
        before_wdl_white=(500, 400, 100),
        before_best_move_uci=uci,
        before_depth=8,
        before_selective_depth=10,
        before_nodes=1_000,
        before_pv_uci=uci,
        after_score_kind="cp",
        after_centipawns_white=10,
        after_mate_for_white=None,
        after_wdl_white=(450, 450, 100),
    )


def _engine_dataset() -> PlayerGameEngineDataset:
    recorded = datetime(2026, 8, 2, 12, tzinfo=UTC)
    lineage = PlayerGameEngineLineage(
        source_game_id=GAME_A,
        source_run_id=RUN_A,
        cohort_player_id="alpha",
        source_bundle_id="chesscom-month-bundle-v2:" + "7" * 64,
        json_acquisition_id="source-observation-v2:" + "8" * 64,
        pgn_acquisition_id="source-observation-v2:" + "9" * 64,
        analysis_recorded_at_utc=recorded,
        performance_snapshot_id="performance-game-snapshot-v1:" + "a" * 64,
    )
    game = PlayerGameEngineGame(
        source_game_id=GAME_A,
        evidence_id="player-game-engine-view-v1:" + "b" * 64,
        representative_run_id=RUN_A,
        analysis_recorded_at_utc=recorded,
        lineages=(lineage,),
        moves=(_engine_move(1, "e2e4"), _engine_move(2, "e7e5")),
    )
    return PlayerGameEngineDataset(
        engine_manifest_id="chess-cohort-manifest-v1:" + "c" * 64,
        engine=_engine(),
        target_game_count=2,
        target_move_count=4,
        analyzed_games=(game,),
    )


class PlayerGameEngineExplorerTests(unittest.TestCase):
    def test_resolves_cross_host_stores_by_exact_manifest_basename(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            relocated = root / "alpha.sqlite3"
            relocated.write_bytes(b"private replay store")
            self.assertEqual(
                _resolve_engine_store_path(
                    "/foreign/private/cohort/alpha.sqlite3",
                    root,
                ),
                relocated,
            )
            with self.assertRaises(PlayerGameEngineExplorerError):
                _resolve_engine_store_path(
                    "relative/alpha.sqlite3",
                    root,
                )

    def test_writes_partial_engine_join_without_mutating_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "source.sqlite3"
            output = root / "engine.sqlite3"
            write_player_game_explorer_database(_source_dataset(), source)
            before = (hashlib.sha256(source.read_bytes()).hexdigest(), source.stat())
            result = write_player_game_engine_explorer_database(source, _engine_dataset(), output)
            after = (hashlib.sha256(source.read_bytes()).hexdigest(), source.stat())
            self.assertEqual(before[0], after[0])
            self.assertEqual(before[1].st_size, after[1].st_size)
            self.assertEqual(before[1].st_ino, after[1].st_ino)
            self.assertEqual(result.analyzed_game_count, 1)
            self.assertEqual(result.missing_game_count, 1)
            self.assertEqual(result.engine_move_count, 2)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            with closing(sqlite3.connect(output.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
                metadata = dict(connection.execute("SELECT key, value FROM metadata"))
                self.assertEqual(metadata["schema_version"], ENGINE_EXPLORER_SCHEMA_VERSION)
                self.assertEqual(metadata["engine_evidence_present"], "partial")
                self.assertEqual(metadata["engine_analyzed_game_count"], "1")
                self.assertEqual(metadata["engine_unanalyzed_game_count"], "1")
                self.assertEqual(metadata["viewer_runs_engine_process"], "false")
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM games").fetchone()[0], 2)
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM engine_moves").fetchone()[0], 2)
                row = connection.execute(
                    "SELECT severity, before_best_move_uci, before_pv_uci FROM engine_moves WHERE ply=1"
                ).fetchone()
                self.assertEqual(row, ("mistake", "e2e4", "e2e4"))

    def test_rejects_engine_moves_that_do_not_match_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "source.sqlite3"
            output = root / "engine.sqlite3"
            write_player_game_explorer_database(_source_dataset(), source)
            game = _engine_dataset().analyzed_games[0]
            bad = replace(game.moves[0], played_move_uci="g1f3")
            forged = replace(_engine_dataset(), analyzed_games=(replace(game, moves=(bad, game.moves[1])),))
            with self.assertRaises(PlayerGameEngineExplorerError):
                write_player_game_engine_explorer_database(source, forged, output)
            self.assertFalse(output.exists())

    def test_rejects_nondeterministic_or_duplicate_lineage_representation(self) -> None:
        game = _engine_dataset().analyzed_games[0]
        later = replace(
            game.lineages[0],
            source_run_id="performance-analysis-run-v2:" + "d" * 64,
            analysis_recorded_at_utc=game.analysis_recorded_at_utc + timedelta(seconds=1),
        )
        with self.assertRaises(PlayerGameEngineExplorerError):
            replace(
                game,
                representative_run_id=later.source_run_id,
                analysis_recorded_at_utc=later.analysis_recorded_at_utc,
                lineages=(game.lineages[0], later),
            )

    def test_refuses_existing_output_instead_of_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "source.sqlite3"
            output = root / "engine.sqlite3"
            write_player_game_explorer_database(_source_dataset(), source)
            output.write_bytes(b"keep")
            with self.assertRaises(PlayerGameEngineExplorerError):
                write_player_game_engine_explorer_database(source, _engine_dataset(), output)
            self.assertEqual(output.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
