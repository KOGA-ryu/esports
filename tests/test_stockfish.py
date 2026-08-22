from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from probability_lab.acquisition import AcquisitionStore
from probability_lab.cli import main
from probability_lab.engine_evidence import EngineEvidenceStore, read_engine_report
from probability_lab.lichess import (
    LICHESS_CLASSIFIER_VERSION,
    LICHESS_NDJSON_CONTENT_TYPE,
    LICHESS_PARSER_VERSION,
    LichessExportRequest,
    LichessHttpResponse,
    LichessParseError,
    parse_lichess_ndjson,
)
from probability_lab.san import SanReplayError, san_game_to_uci
from probability_lab.stockfish import (
    EngineIdentity,
    PositionEvaluation,
    StockfishAnalysis,
    StockfishConfig,
    StockfishProtocolError,
    StockfishRunner,
    UciGame,
    derive_game_features,
    games_from_observations,
)


FIXTURE = Path(__file__).parent / "fixtures" / "lichess_engine_games.ndjson"
RETRIEVED = datetime(2026, 8, 15, 23, tzinfo=timezone.utc)


def _request() -> LichessExportRequest:
    return LichessExportRequest(
        "engineuser", max_games=2, perf_types=("blitz",), include_moves=True
    )


def _response() -> LichessHttpResponse:
    request = _request()
    body = FIXTURE.read_bytes()
    return LichessHttpResponse(
        request=request,
        status_code=200,
        content_type=LICHESS_NDJSON_CONTENT_TYPE,
        content_length=len(body),
        retry_after=None,
        final_url=request.canonical_url,
        body=body,
    )


def _validated_acquisition(root: Path):
    store = AcquisitionStore(root / "lab.sqlite3")
    acquisition = store.preserve_lichess_response(
        _response(), retrieved_at_utc=RETRIEVED
    )
    store.assess(
        acquisition,
        disposition="candidate",
        reason_code="official_lichess_ndjson_candidate",
        classifier_version=LICHESS_CLASSIFIER_VERSION,
        detail="synthetic move candidate",
        assessed_at_utc=RETRIEVED,
    )
    store.assess(
        acquisition,
        disposition="validated",
        reason_code="strict_games_moves_and_chronology_validated",
        classifier_version=LICHESS_PARSER_VERSION,
        detail="synthetic moves validated",
        assessed_at_utc=RETRIEVED,
    )
    parsed = parse_lichess_ndjson(FIXTURE.read_bytes(), request_contract=_request())
    return store, acquisition, games_from_observations(parsed.observations)


def _position(match_id: str, index: int, numeric_white: int) -> PositionEvaluation:
    side = "white" if index % 2 == 0 else "black"
    return PositionEvaluation(
        match_id=match_id,
        position_index=index,
        fen=f"8/8/8/8/8/8/8/8 {'w' if side == 'white' else 'b'} - - 0 {index // 2 + 1}",
        side_to_move=side,
        score_kind="cp",
        centipawns_white=numeric_white,
        mate_for_white=None,
        numeric_white=numeric_white,
        wdl_white=(300, 500, 200),
        best_move_uci="e2e4",
        depth=8,
        selective_depth=10,
        nodes=10_000,
        pv_uci="e2e4 e7e5",
    )


def _analysis(games: tuple[UciGame, ...], engine_path: Path) -> StockfishAnalysis:
    all_positions = []
    all_moves = []
    summaries = []
    score_patterns = (
        (20, -100, -90, -400),
        (10, 5, 0, -60, -40, -260, -250),
    )
    for game, values in zip(games, score_patterns):
        positions = tuple(
            _position(game.match_id, index, value) for index, value in enumerate(values)
        )
        move_features, summary = derive_game_features(game, positions)
        all_positions.extend(positions)
        all_moves.extend(move_features)
        summaries.append(summary)
    return StockfishAnalysis(
        engine=EngineIdentity(
            name="Stockfish Test",
            author="Stockfish developers",
            binary_sha256="a" * 64,
            resolved_path=str(engine_path),
        ),
        config=StockfishConfig(engine_path, node_limit=10_000),
        games=games,
        positions=tuple(all_positions),
        move_features=tuple(all_moves),
        game_features=tuple(summaries),
    )


class StockfishTests(unittest.TestCase):
    def test_san_replay_covers_castling_en_passant_promotion_and_disambiguation(self) -> None:
        castle = san_game_to_uci(("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "O-O"))
        self.assertEqual("e1g1", castle[-1])

        en_passant = san_game_to_uci(("e4", "a6", "e5", "d5", "exd6"))
        self.assertEqual("e5d6", en_passant[-1])

        promotion = san_game_to_uci(
            ("a4", "h5", "a5", "h4", "a6", "h3", "axb7", "hxg2", "bxa8=Q")
        )
        self.assertEqual("b7a8q", promotion[-1])

        disambiguated = san_game_to_uci(("Nf3", "Nf6", "d3", "d6", "Nbd2"))
        self.assertEqual("b1d2", disambiguated[-1])

        with self.assertRaises(SanReplayError):
            san_game_to_uci(("f3", "e5", "g4", "Qh4"))

    def test_move_export_request_and_parser_are_explicit_and_strict(self) -> None:
        request = _request()
        self.assertIn("moves=true", request.canonical_url)
        parsed = parse_lichess_ndjson(FIXTURE.read_bytes(), request_contract=request)
        games = games_from_observations(parsed.observations)
        self.assertEqual(2, len(games))
        self.assertEqual(("f2f3", "e7e5", "g2g4", "d8h4"), games[0].moves)

        first = json.loads(FIXTURE.read_text().splitlines()[0])
        first["moves"] = "f2f3 not-a-move"
        with self.assertRaises(LichessParseError):
            parse_lichess_ndjson(json.dumps(first).encode(), request_contract=request)

    def test_feature_derivation_uses_mover_perspective_and_thresholds(self) -> None:
        game = UciGame("game", "white", "black", ("a2a3", "a7a6", "b2b3", "b7b6"))
        positions = tuple(
            _position("game", index, value)
            for index, value in enumerate((100, 30, 180, -40))
        )
        features, summary = derive_game_features(game, positions)
        self.assertEqual([70, 150, 220], [feature.centipawn_loss for feature in features])
        self.assertEqual(
            ["inaccuracy", "mistake", "blunder"],
            [feature.category for feature in features],
        )
        self.assertEqual(1, summary.white_blunders)
        self.assertEqual(1, summary.black_mistakes)

        mate_game = UciGame("mate-game", "white", "black", ("f2f3", "e7e5"))
        mate_after = replace(
            _position("mate-game", 1, -99_990),
            score_kind="mate",
            centipawns_white=None,
            mate_for_white=-1,
        )
        mate_features, mate_summary = derive_game_features(
            mate_game, (_position("mate-game", 0, 20), mate_after)
        )
        self.assertTrue(mate_features[0].mate_transition)
        self.assertIsNone(mate_features[0].centipawn_loss)
        self.assertEqual("mate_transition", mate_features[0].category)
        self.assertEqual(1, mate_summary.mate_transitions)
        self.assertEqual(0.0, mate_summary.white_mean_centipawn_loss)

    def test_fixed_node_runner_handshake_fen_gate_and_score_normalization(self) -> None:
        script = textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import sys
            move_count = 0
            for raw in sys.stdin:
                command = raw.strip()
                if command == "uci":
                    print("id name Stockfish Fake", flush=True)
                    print("id author Test", flush=True)
                    print("option name Threads type spin default 1 min 1 max 1", flush=True)
                    print("option name Hash type spin default 16 min 1 max 32", flush=True)
                    print("option name Clear Hash type button", flush=True)
                    print("option name UCI_ShowWDL type check default false", flush=True)
                    print("uciok", flush=True)
                elif command.startswith("position startpos"):
                    tokens = command.split()
                    move_count = max(0, len(tokens) - 3) if "moves" in tokens else 0
                    if "a1a1" in tokens:
                        move_count -= 1
                elif command == "d":
                    side = "w" if move_count % 2 == 0 else "b"
                    fullmove = move_count // 2 + 1
                    print(f"Fen: 8/8/8/8/8/8/8/8 {side} - - 0 {fullmove}", flush=True)
                elif command == "isready":
                    print("readyok", flush=True)
                elif command.startswith("go nodes "):
                    print("info depth 8 seldepth 10 score cp 30 wdl 100 800 100 nodes 1000 pv e2e4", flush=True)
                    print("info depth 9 seldepth 11 score cp 40 lowerbound wdl 120 780 100 nodes 1010 pv e2e4", flush=True)
                    print("bestmove e2e4", flush=True)
                elif command == "quit":
                    break
            """
        )
        with tempfile.TemporaryDirectory() as temporary:
            engine = Path(temporary) / "fake-stockfish"
            engine.write_text(script, encoding="utf-8")
            engine.chmod(0o700)
            config = StockfishConfig(engine, node_limit=1_000, timeout_seconds=5)
            game = UciGame("fake-game", "white", "black", ("e2e4", "e7e5"))
            with StockfishRunner(config) as runner:
                analysis = runner.analyse((game,))
            self.assertEqual([30, -30], [item.numeric_white for item in analysis.positions])
            self.assertEqual((100, 800, 100), analysis.positions[1].wdl_white)

            with patch("probability_lab.stockfish.MAX_ENGINE_OUTPUT_BYTES", 512):
                with StockfishRunner(config) as runner:
                    bounded = runner.analyse((game,))
            self.assertEqual(2, len(bounded.positions))

            invalid = UciGame("bad-game", "white", "black", ("a1a1", "e7e5"))
            with StockfishRunner(config) as runner, self.assertRaises(StockfishProtocolError):
                runner.analyse((invalid,))

    def test_ranked_fen_lines_require_exact_multipv_and_searchmoves(self) -> None:
        script = textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import sys
            fen = ""
            multipv = 1
            for raw in sys.stdin:
                command = raw.strip()
                if command == "uci":
                    print("id name Stockfish Deep Fake", flush=True)
                    print("id author Tests", flush=True)
                    print("option name Threads type spin default 1 min 1 max 1", flush=True)
                    print("option name Hash type spin default 16 min 1 max 32", flush=True)
                    print("option name Clear Hash type button", flush=True)
                    print("option name UCI_ShowWDL type check default false", flush=True)
                    print("option name MultiPV type spin default 1 min 1 max 10", flush=True)
                    print("uciok", flush=True)
                elif command.startswith("setoption name MultiPV value "):
                    multipv = int(command.rsplit(" ", 1)[1])
                elif command.startswith("position fen "):
                    fen = command.removeprefix("position fen ")
                elif command == "d":
                    print(f"Fen: {fen}", flush=True)
                elif command == "isready":
                    print("readyok", flush=True)
                elif command.startswith("go nodes "):
                    search = command.split(" searchmoves ", 1)
                    roots = ["e2e4", "d2d4", "c2c4"][:multipv]
                    if len(search) == 2:
                        roots = [search[1].split()[0]]
                    for rank, root in enumerate(roots, 1):
                        print(f"info depth 8 seldepth 9 multipv {rank} score cp {10 * rank} wdl 500 0 500 nodes 800 pv {root} a7a6", flush=True)
                    for rank, root in enumerate(roots, 1):
                        print(f"info depth 10 seldepth 12 multipv {rank} score cp {20 * rank} wdl 500 0 500 nodes 1000 pv {root} a7a6", flush=True)
                    print(f"bestmove {roots[0]}", flush=True)
                elif command == "quit":
                    break
            """
        )
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        with tempfile.TemporaryDirectory() as temporary:
            engine = Path(temporary) / "fake-deep-stockfish"
            engine.write_text(script, encoding="utf-8")
            engine.chmod(0o700)
            config = StockfishConfig(engine, node_limit=1_000, timeout_seconds=5)
            with StockfishRunner(config) as runner:
                alternatives = runner.analyse_fen_lines(
                    match_id="deep-alternatives",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )
                played = runner.analyse_fen_lines(
                    match_id="deep-played",
                    position_index=0,
                    fen=fen,
                    multi_pv=1,
                    search_moves=("d2d4",),
                )
            self.assertEqual(
                ["e2e4", "d2d4", "c2c4"],
                [line.best_move_uci for line in alternatives],
            )
            self.assertEqual([20, 40, 60], [line.numeric_white for line in alternatives])
            self.assertEqual("d2d4", played[0].best_move_uci)

            partial_final_script = script.replace(
                '        for rank, root in enumerate(roots, 1):\n'
                '            print(f"info depth 10 seldepth 12 multipv '
                '{rank} score cp {20 * rank} wdl 500 0 500 nodes 1000 pv '
                '{root} a7a6", flush=True)\n',
                '        for rank, root in enumerate(roots, 1):\n'
                '            if rank < 3:\n'
                '                print(f"info depth 10 seldepth 12 multipv '
                '{rank} score cp {20 * rank} wdl 500 0 500 nodes 1000 pv '
                '{root} a7a6", flush=True)\n',
            )
            self.assertNotEqual(script, partial_final_script)
            partial_final = Path(temporary) / "fake-partial-final-multipv"
            partial_final.write_text(partial_final_script, encoding="utf-8")
            partial_final.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(partial_final, node_limit=1_000, timeout_seconds=5)
            ) as runner:
                partial_lines = runner.analyse_fen_lines(
                    match_id="deep-partial-final",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )
            self.assertEqual(
                ["e2e4", "d2d4", "c2c4"],
                [line.best_move_uci for line in partial_lines],
            )
            self.assertEqual([10, 20, 30], [line.numeric_white for line in partial_lines])
            self.assertEqual([800, 800, 800], [line.nodes for line in partial_lines])

            bounded_final_script = script.replace(
                '        for rank, root in enumerate(roots, 1):\n'
                '            print(f"info depth 10 seldepth 12 multipv '
                '{rank} score cp {20 * rank} wdl 500 0 500 nodes 1000 pv '
                '{root} a7a6", flush=True)\n',
                '        print("info depth 10 seldepth 12 multipv 1 score cp '
                '99 lowerbound wdl 700 200 100 nodes 1000 pv d2d4 a7a6", '
                'flush=True)\n',
            ).replace(
                '        print(f"bestmove {roots[0]}", flush=True)\n',
                '        print("bestmove d2d4", flush=True)\n',
            )
            self.assertNotEqual(script, bounded_final_script)
            bounded_final = Path(temporary) / "fake-bounded-final-rank-one"
            bounded_final.write_text(bounded_final_script, encoding="utf-8")
            bounded_final.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(bounded_final, node_limit=1_000, timeout_seconds=5)
            ) as runner:
                bounded_lines = runner.analyse_fen_lines(
                    match_id="deep-bounded-final",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )
            self.assertEqual(
                ["e2e4", "d2d4", "c2c4"],
                [line.best_move_uci for line in bounded_lines],
            )
            self.assertEqual([10, 20, 30], [line.numeric_white for line in bounded_lines])
            self.assertEqual([800, 800, 800], [line.nodes for line in bounded_lines])

            bounded_mismatch_script = bounded_final_script.replace(
                'print("bestmove d2d4", flush=True)',
                'print("bestmove c2c4", flush=True)',
            )
            self.assertNotEqual(bounded_final_script, bounded_mismatch_script)
            bounded_mismatch = Path(temporary) / "fake-bounded-bestmove-mismatch"
            bounded_mismatch.write_text(bounded_mismatch_script, encoding="utf-8")
            bounded_mismatch.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(
                    bounded_mismatch, node_limit=1_000, timeout_seconds=5
                )
            ) as runner, self.assertRaisesRegex(StockfishProtocolError, "bestmove"):
                runner.analyse_fen_lines(
                    match_id="deep-bounded-mismatch",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )

            duplicate_complete_script = script.replace(
                '        print(f"bestmove {roots[0]}", flush=True)\n',
                '        print(f"info depth 10 seldepth 12 multipv 1 score cp '
                '20 wdl 500 0 500 nodes 1000 pv {roots[0]} a7a6", '
                'flush=True)\n'
                '        print(f"bestmove {roots[0]}", flush=True)\n',
            )
            self.assertNotEqual(script, duplicate_complete_script)
            duplicate_complete = Path(temporary) / "fake-duplicate-complete-rank"
            duplicate_complete.write_text(
                duplicate_complete_script, encoding="utf-8"
            )
            duplicate_complete.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(
                    duplicate_complete, node_limit=1_000, timeout_seconds=5
                )
            ) as runner, self.assertRaisesRegex(
                StockfishProtocolError, "repeated a MultiPV rank"
            ):
                runner.analyse_fen_lines(
                    match_id="deep-duplicate-complete-rank",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )

            incomplete_script = partial_final_script.replace(
                '        for rank, root in enumerate(roots, 1):\n'
                '            print(f"info depth 8 seldepth 9 multipv {rank} '
                'score cp {10 * rank} wdl 500 0 500 nodes 800 pv {root} '
                'a7a6", flush=True)\n',
                '        for rank, root in enumerate(roots, 1):\n'
                '            if rank < 3:\n'
                '                print(f"info depth 8 seldepth 9 multipv {rank} '
                'score cp {10 * rank} wdl 500 0 500 nodes 800 pv {root} '
                'a7a6", flush=True)\n',
            )
            self.assertNotEqual(partial_final_script, incomplete_script)
            incomplete = Path(temporary) / "fake-incomplete-multipv"
            incomplete.write_text(incomplete_script, encoding="utf-8")
            incomplete.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(incomplete, node_limit=1_000, timeout_seconds=5)
            ) as runner, self.assertRaisesRegex(
                StockfishProtocolError, "no coherent complete"
            ):
                runner.analyse_fen_lines(
                    match_id="deep-incomplete",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )

            duplicate_script = script.replace(
                'multipv {rank} score cp {20 * rank}',
                'multipv {1 if rank == 3 else rank} score cp {20 * rank}',
            )
            duplicate = Path(temporary) / "fake-duplicate-multipv"
            duplicate.write_text(duplicate_script, encoding="utf-8")
            duplicate.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(duplicate, node_limit=1_000, timeout_seconds=5)
            ) as runner, self.assertRaisesRegex(
                StockfishProtocolError, "repeated a MultiPV rank"
            ):
                runner.analyse_fen_lines(
                    match_id="deep-duplicate",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )

            violating_script = script.replace(
                'roots = [search[1].split()[0]]',
                'roots = ["e2e4"]',
            )
            violating = Path(temporary) / "fake-searchmoves-violation"
            violating.write_text(violating_script, encoding="utf-8")
            violating.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(violating, node_limit=1_000, timeout_seconds=5)
            ) as runner, self.assertRaisesRegex(
                StockfishProtocolError, "constraint"
            ):
                runner.analyse_fen_lines(
                    match_id="deep-violation",
                    position_index=0,
                    fen=fen,
                    multi_pv=1,
                    search_moves=("d2d4",),
                )

            illegal_pv_script = script.replace("{root} a7a6", "{root} a2a3")
            illegal_pv = Path(temporary) / "fake-illegal-deep-pv"
            illegal_pv.write_text(illegal_pv_script, encoding="utf-8")
            illegal_pv.chmod(0o700)
            with StockfishRunner(
                StockfishConfig(illegal_pv, node_limit=1_000, timeout_seconds=5)
            ) as runner, self.assertRaisesRegex(
                StockfishProtocolError, "illegal from its exact root FEN"
            ):
                runner.analyse_fen_lines(
                    match_id="deep-illegal-pv",
                    position_index=0,
                    fen=fen,
                    multi_pv=3,
                )

    def test_append_only_store_report_and_idempotent_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, acquisition, games = _validated_acquisition(root)
            analysis = _analysis(games, Path("/bin/sh"))
            store = EngineEvidenceStore(root / "lab.sqlite3")
            first = store.record(acquisition, analysis)
            second = store.record(acquisition, analysis)
            report = read_engine_report(root / "lab.sqlite3", run_id=first.run_id)
            with closing(sqlite3.connect(root / "lab.sqlite3")) as connection:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE engine_analysis_runs SET node_limit = node_limit"
                    )
        self.assertTrue(first.inserted_run)
        self.assertFalse(second.inserted_run)
        self.assertEqual(11, first.inserted_positions)
        self.assertEqual(0, second.inserted_positions)
        self.assertEqual(2, report["game_count"])
        self.assertEqual(11, report["position_count"])
        self.assertEqual("ok", integrity)
        self.assertEqual([], foreign_keys)
        self.assertIn("Post-game", report["scope_note"])

    def test_unvalidated_acquisition_cannot_receive_engine_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            acquisition_store = AcquisitionStore(root / "lab.sqlite3")
            acquisition = acquisition_store.preserve_lichess_response(
                _response(), retrieved_at_utc=RETRIEVED
            )
            parsed = parse_lichess_ndjson(FIXTURE.read_bytes(), request_contract=_request())
            games = games_from_observations(parsed.observations)
            analysis = _analysis(games, Path("/bin/sh"))
            with self.assertRaisesRegex(sqlite3.IntegrityError, "validated"):
                EngineEvidenceStore(root / "lab.sqlite3").record(acquisition, analysis)

    def test_dry_run_and_report_are_non_mutating(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "missing" / "lab.sqlite3"
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(
                    [
                        "stockfish-lichess-user",
                        "engineuser",
                        "--store",
                        str(store),
                        "--engine",
                        "/bin/sh",
                    ]
                )
            self.assertEqual(0, result)
            self.assertFalse(store.exists())
            self.assertFalse(store.parent.exists())
            payload = json.loads(output.getvalue())
            self.assertFalse(payload["network_access"])
            self.assertFalse(payload["engine_process"])
            self.assertIn("moves=true", payload["url"])

            error = io.StringIO()
            with redirect_stderr(error):
                result = main(["stockfish-report", "--store", str(store)])
            self.assertEqual(2, result)
            self.assertIn("ledger does not exist", error.getvalue())
            self.assertFalse(store.exists())

            error = io.StringIO()
            with redirect_stderr(error):
                result = main(
                    [
                        "stockfish-replay-acquisition",
                        "engineuser",
                        "--store",
                        str(store),
                        "--acquisition",
                        "source-acquisition-v1:missing",
                        "--engine",
                        "/bin/sh",
                        "--run-engine",
                    ]
                )
            self.assertEqual(2, result)
            self.assertIn("ledger does not exist", error.getvalue())
            self.assertFalse(store.exists())


if __name__ == "__main__":
    unittest.main()
