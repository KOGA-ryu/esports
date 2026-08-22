from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import textwrap
import unittest

from probability_lab.cli import main
from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.ledger import LedgerConflictError
from probability_lab.tactical import TacticalExtractionConfig, extract_tactical_candidates
from probability_lab.tactical_evidence import TacticalEvidenceStore, read_tactical_report
from probability_lab.stockfish import (
    StockfishConfig,
    StockfishConfigurationError,
    StockfishProtocolError,
    StockfishRunner,
    UciGame,
)
from probability_lab.tactical_pgn import (
    MAX_TACTICAL_PGN_BYTES,
    MAX_TACTICAL_PGN_GAMES,
    TacticalPgnError,
    load_tactical_pgn,
    parse_tactical_pgn,
)


FIXTURE = Path(__file__).parent / "fixtures" / "tactical_games.pgn"


def _fake_stockfish(root: Path) -> Path:
    engine = root / "fake-stockfish"
    script = textwrap.dedent(
        """\
        #!/usr/bin/env python3
        import pathlib
        import sys

        move_count = 0
        moves = []
        log_path = pathlib.Path(sys.argv[0] + ".log")
        scan_white = {0: 300, 1: -100, 2: 250, 3: 250, 4: 250, 5: 250}
        deep_white = {0: 280, 1: -50, 2: 0}
        played = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]

        for raw in sys.stdin:
            command = raw.strip()
            if command == "uci":
                print("id name Stockfish Tactical Fake", flush=True)
                print("id author Test", flush=True)
                print("option name Threads type spin default 1 min 1 max 1", flush=True)
                print("option name Hash type spin default 16 min 1 max 32", flush=True)
                print("option name Clear Hash type button", flush=True)
                print("option name UCI_ShowWDL type check default false", flush=True)
                print("uciok", flush=True)
            elif command.startswith("position startpos"):
                parts = command.split()
                moves = parts[3:] if "moves" in parts else []
                move_count = len(moves)
            elif command == "d":
                side = "w" if move_count % 2 == 0 else "b"
                fullmove = move_count // 2 + 1
                print(f"Fen: 8/8/8/8/8/8/8/8 {side} - - 0 {fullmove}", flush=True)
            elif command == "isready":
                print("readyok", flush=True)
            elif command.startswith("go nodes "):
                nodes = int(command.split()[-1])
                white_score = (scan_white if nodes == 1000 else deep_white).get(move_count, 0)
                raw_score = white_score if move_count % 2 == 0 else -white_score
                if move_count == 0:
                    best = "d2d4"
                elif move_count == 1:
                    best = "c7c5"
                else:
                    best = played[move_count] if move_count < len(played) else "a2a3"
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"{nodes}:{move_count}\\n")
                print(
                    f"info depth 8 seldepth 10 score cp {raw_score} "
                    f"wdl 300 500 200 nodes {nodes} pv {best} a7a6",
                    flush=True,
                )
                print(f"bestmove {best}", flush=True)
            elif command == "quit":
                break
        """
    )
    engine.write_text(script, encoding="utf-8")
    engine.chmod(0o700)
    return engine


class TacticalExtractionTests(unittest.TestCase):
    def test_two_stage_configuration_is_bounded_and_ordered(self) -> None:
        for field, invalid in (
            ("scan_node_limit", True),
            ("scan_node_limit", 1_000.0),
            ("validation_node_limit", 5_000.0),
            ("scan_minimum_loss_cp", False),
            ("scan_minimum_loss_cp", 150.0),
            ("validation_minimum_loss_cp", 200.0),
            ("max_candidates", True),
            ("max_candidates", 10.0),
            ("hash_mebibytes", True),
            ("hash_mebibytes", 16.0),
        ):
            with self.subTest(field=field, invalid=invalid):
                with self.assertRaisesRegex(DomainValidationError, field):
                    TacticalExtractionConfig(**{field: invalid})
        with self.assertRaisesRegex(DomainValidationError, "greater than"):
            TacticalExtractionConfig(
                scan_node_limit=5_000, validation_node_limit=5_000
            )

        for argument, invalid in (
            ("max_games", True),
            ("max_games", 1.0),
            ("game_offset", False),
            ("game_offset", 0.0),
        ):
            values = {"max_games": 1, "game_offset": 0, argument: invalid}
            with self.subTest(argument=argument, invalid=invalid):
                with self.assertRaisesRegex(TacticalPgnError, argument):
                    parse_tactical_pgn(
                        FIXTURE.read_bytes(),
                        source_id="bad-integer",
                        resolved_path="/fixture/bad-integer.pgn",
                        **values,
                    )

        for argument, invalid in (
            ("node_limit", True),
            ("node_limit", 1_000.0),
            ("hash_mebibytes", False),
            ("hash_mebibytes", 16.0),
        ):
            with self.subTest(stockfish_argument=argument, invalid=invalid):
                with self.assertRaisesRegex(StockfishConfigurationError, argument):
                    StockfishConfig(Path("/bin/sh"), **{argument: invalid})

    def test_strict_pgn_import_uses_mainline_and_stable_identities(self) -> None:
        first = load_tactical_pgn(FIXTURE, source_id="synthetic-tactics", max_games=10)
        second = load_tactical_pgn(FIXTURE, source_id="synthetic-tactics", max_games=10)
        self.assertEqual(first.source_content_sha256, second.source_content_sha256)
        self.assertEqual(first.games, second.games)
        self.assertEqual(1, first.response_game_count)
        self.assertEqual(
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"),
            first.games[0].moves,
        )
        expected_match_id = semantic_id(
            "tactical-pgn-game-v2",
            {
                "black_competitor_id": first.games[0].black_competitor_id,
                "game_number": 1,
                "moves": list(first.games[0].moves),
                "white_competitor_id": first.games[0].white_competitor_id,
            },
        )
        self.assertEqual(expected_match_id, first.games[0].match_id)
        self.assertTrue(first.games[0].match_id.startswith("tactical-pgn-game-v2:"))
        self.assertEqual(1, len(first.link_claims))
        self.assertEqual(first.games[0].match_id, first.link_claims[0].tactical_match_id)
        self.assertEqual(
            "https://www.chess.com/game/live/123456",
            first.link_claims[0].claimed_url,
        )
        self.assertEqual("untrusted_pgn_header", first.link_claims[0].trust_state)

        changed_outcome = parse_tactical_pgn(
            FIXTURE.read_bytes().replace(b"1-0", b"0-1"),
            source_id="synthetic-tactics",
            resolved_path="/fixture/outcome-permuted.pgn",
            max_games=10,
        )
        self.assertNotEqual(
            first.source_content_sha256,
            changed_outcome.source_content_sha256,
        )
        self.assertEqual(first.games, changed_outcome.games)

        two_games = FIXTURE.read_bytes() + b"\n" + FIXTURE.read_bytes().replace(
            b"123456", b"654321"
        )
        second_slice = parse_tactical_pgn(
            two_games,
            source_id="two-games",
            resolved_path="/fixture/two-games.pgn",
            max_games=1,
            game_offset=1,
        )
        self.assertEqual(2, second_slice.response_game_count)
        self.assertEqual(1, second_slice.game_offset)
        self.assertTrue(
            second_slice.games[0].match_id.startswith("tactical-pgn-game-v2:")
        )
        self.assertEqual(
            "https://www.chess.com/game/live/654321",
            second_slice.link_claims[0].claimed_url,
        )
        with self.assertRaisesRegex(TacticalPgnError, "beyond"):
            parse_tactical_pgn(
                FIXTURE.read_bytes(),
                source_id="bad-offset",
                resolved_path="/fixture/one-game.pgn",
                max_games=1,
                game_offset=1,
            )

        unfinished = FIXTURE.read_bytes().replace(b'1-0"]', b'*"]').replace(
            b"a6 1-0", b"a6 *"
        )
        with self.assertRaisesRegex(TacticalPgnError, "unfinished"):
            parse_tactical_pgn(
                unfinished,
                source_id="unfinished",
                resolved_path="/fixture/unfinished.pgn",
                max_games=1,
            )
        with self.assertRaisesRegex(TacticalPgnError, "unterminated variation"):
            parse_tactical_pgn(
                FIXTURE.read_bytes().replace(b"(1... c5 2. Nf3)", b"(1... c5"),
                source_id="bad-variation",
                resolved_path="/fixture/bad.pgn",
                max_games=1,
            )

        for suffix in (b" e4", b" 1-0"):
            with self.subTest(after_terminal=suffix):
                with self.assertRaisesRegex(TacticalPgnError, "after the terminal"):
                    parse_tactical_pgn(
                        FIXTURE.read_bytes().replace(b"a6 1-0", b"a6 1-0" + suffix),
                        source_id="post-result-token",
                        resolved_path="/fixture/post-result-token.pgn",
                        max_games=1,
                    )

    def test_link_claim_sanitization_never_grants_official_identity(self) -> None:
        original = b"https://www.chess.com/game/live/123456"
        bare_host = parse_tactical_pgn(
            FIXTURE.read_bytes().replace(
                original, b"https://chess.com/game/live/123456"
            ),
            source_id="bare-host-untrusted-link",
            resolved_path="/fixture/bare-host-untrusted-link.pgn",
            max_games=1,
        )
        self.assertEqual(1, len(bare_host.link_claims))
        self.assertEqual(
            "https://www.chess.com/game/live/123456",
            bare_host.link_claims[0].claimed_url,
        )
        self.assertEqual("untrusted_pgn_header", bare_host.link_claims[0].trust_state)
        invalid_links = (
            b"http://www.chess.com/game/live/123456",
            b"https://www.chess.com:443/game/live/123456",
            b"https://user@www.chess.com/game/live/123456",
            b"https://www.chess.com/game/live/123456?claim=1",
            b"https://www.chess.com/game/live/123456#claim",
            b"https://www.chess.com.evil.example/game/live/123456",
        )
        for link in invalid_links:
            with self.subTest(link=link):
                batch = parse_tactical_pgn(
                    FIXTURE.read_bytes().replace(original, link),
                    source_id="untrusted-link",
                    resolved_path="/fixture/untrusted-link.pgn",
                    max_games=1,
                )
                self.assertEqual((), batch.link_claims)
                self.assertTrue(
                    batch.games[0].match_id.startswith("tactical-pgn-game-v2:")
                )

    def test_file_and_record_caps_fail_before_unbounded_processing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            oversized = Path(temporary) / "oversized.pgn"
            with oversized.open("wb") as output:
                output.seek(MAX_TACTICAL_PGN_BYTES)
                output.write(b"x")
            with self.assertRaisesRegex(TacticalPgnError, "byte limit"):
                load_tactical_pgn(oversized, max_games=1)

        minimal = (
            '[Event "Cap"]\n[White "White"]\n[Black "Black"]\n'
            '[Result "1-0"]\n\n1. e4 e5 1-0\n\n'
        )
        too_many = (minimal * (MAX_TACTICAL_PGN_GAMES + 1)).encode("utf-8")
        with self.assertRaisesRegex(TacticalPgnError, "more than 10000 games"):
            parse_tactical_pgn(
                too_many,
                source_id="too-many-games",
                resolved_path="/fixture/too-many-games.pgn",
                max_games=1,
            )

    def test_two_stage_runner_deeply_checks_only_shortlisted_positions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = _fake_stockfish(root)
            batch = load_tactical_pgn(FIXTURE, source_id="synthetic-tactics", max_games=1)
            config = TacticalExtractionConfig(
                scan_node_limit=1_000,
                validation_node_limit=5_000,
                scan_minimum_loss_cp=150,
                validation_minimum_loss_cp=200,
                max_candidates=10,
                timeout_seconds=5,
            )
            extraction = extract_tactical_candidates(
                batch.games, engine_path=engine, config=config
            )
            log = Path(str(engine) + ".log").read_text(encoding="utf-8").splitlines()
            source_hash = batch.source_content_sha256

        self.assertEqual(2, extraction.shallow_shortlist_count)
        self.assertEqual(
            ["validated", "rejected"],
            [item.status for item in extraction.candidates],
        )
        self.assertEqual(
            ["deep_centipawn_loss_threshold_met", "deep_loss_below_threshold"],
            [item.reason_code for item in extraction.candidates],
        )
        self.assertTrue(
            all(item.cheap.run_id == extraction.cheap_run_id for item in extraction.candidates)
        )
        self.assertTrue(
            all(item.deep.run_id == extraction.deep_run_id for item in extraction.candidates)
        )
        self.assertEqual(1, len(extraction.validated_candidates))
        self.assertEqual(
            ["1000:0", "1000:1", "1000:2", "1000:3", "1000:4", "1000:5"],
            [line for line in log if line.startswith("1000:")],
        )
        self.assertEqual(
            ["5000:0", "5000:1", "5000:2"],
            [line for line in log if line.startswith("5000:")],
        )
        self.assertEqual("d2d4 a7a6", extraction.candidates[0].deep.pv_uci)
        changed_policy = replace(
            extraction,
            config=replace(config, validation_minimum_loss_cp=201),
        )
        self.assertNotEqual(
            extraction.run_id_for(
                source_id="synthetic-tactics", source_content_sha256=source_hash
            ),
            changed_policy.run_id_for(
                source_id="synthetic-tactics", source_content_sha256=source_hash
            ),
        )

    def test_append_only_exact_source_store_is_idempotent_and_conflict_safe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = _fake_stockfish(root)
            batch = load_tactical_pgn(FIXTURE, source_id="synthetic-tactics", max_games=1)
            extraction = extract_tactical_candidates(
                batch.games,
                engine_path=engine,
                config=TacticalExtractionConfig(
                    scan_node_limit=1_000,
                    validation_node_limit=5_000,
                    max_candidates=10,
                    timeout_seconds=5,
                ),
            )
            store_path = root / "lab.sqlite3"
            store = TacticalEvidenceStore(store_path)
            first = store.record(batch, extraction)
            second = store.record(batch, extraction)
            report = read_tactical_report(store_path, run_id=first.run_id)
            raw = (
                root
                / "lab.sqlite3.tactical-evidence"
                / report["source"]["raw_content_path"]
            )
            changed_candidate = replace(
                extraction.candidates[0], reason_code="conflicting-redefinition"
            )
            changed = replace(
                extraction,
                candidates=(changed_candidate, *extraction.candidates[1:]),
            )
            with self.assertRaises(LedgerConflictError):
                store.record(batch, changed)
            raw_bytes = raw.read_bytes()
            with closing(sqlite3.connect(store_path)) as connection:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
                candidate_count = connection.execute(
                    "SELECT COUNT(*) FROM tactical_candidates"
                ).fetchone()[0]
                link_claim = connection.execute(
                    "SELECT tactical_match_id, claimed_url, trust_state "
                    "FROM tactical_pgn_link_claims"
                ).fetchone()
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE tactical_extraction_runs SET max_candidates = max_candidates"
                    )
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE tactical_pgn_link_claims SET claimed_url = claimed_url"
                    )

        self.assertTrue(first.inserted_source)
        self.assertTrue(first.inserted_source_preservation)
        self.assertEqual(1, first.inserted_link_claims)
        self.assertTrue(first.inserted_run)
        self.assertEqual(2, first.inserted_candidates)
        self.assertFalse(second.inserted_source)
        self.assertFalse(second.inserted_source_preservation)
        self.assertEqual(0, second.inserted_link_claims)
        self.assertFalse(second.inserted_run)
        self.assertEqual(0, second.inserted_candidates)
        self.assertEqual(FIXTURE.read_bytes(), raw_bytes)
        self.assertEqual(1, report["validated_candidate_count"])
        self.assertIn("not objective chess truth", report["scope_note"])
        self.assertIn("untrusted", report["scope_note"])
        self.assertEqual("untrusted_pgn_header", link_claim[2])
        self.assertEqual(batch.games[0].match_id, link_claim[0])
        self.assertEqual(batch.link_claims[0].claimed_url, link_claim[1])
        self.assertEqual("ok", integrity)
        self.assertEqual([], foreign_keys)
        self.assertEqual(2, candidate_count)

    def test_cli_dry_run_and_read_only_report_are_non_mutating(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = _fake_stockfish(root)
            store = root / "missing" / "lab.sqlite3"
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(
                    [
                        "extract-tactical-pgn",
                        str(FIXTURE),
                        "--source-id",
                        "synthetic-tactics",
                        "--store",
                        str(store),
                        "--engine",
                        str(engine),
                        "--scan-node-limit",
                        "1000",
                        "--validation-node-limit",
                        "5000",
                    ]
                )
            payload = json.loads(output.getvalue())
            self.assertEqual(0, result)
            self.assertFalse(payload["network_access"])
            self.assertFalse(payload["engine_process"])
            self.assertFalse(store.exists())
            self.assertFalse(store.parent.exists())
            self.assertFalse(Path(str(engine) + ".log").exists())

            error = io.StringIO()
            with redirect_stderr(error):
                result = main(["tactical-report", "--store", str(store)])
            self.assertEqual(2, result)
            self.assertIn("ledger does not exist", error.getvalue())
            self.assertFalse(store.exists())

    def test_selected_position_timeout_closes_the_engine_process(self) -> None:
        script = textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import os
            import pathlib
            import sys

            pathlib.Path(sys.argv[0] + ".pid").write_text(str(os.getpid()))
            move_count = 0
            for raw in sys.stdin:
                command = raw.strip()
                if command == "uci":
                    print("id name Stockfish Timeout Fake", flush=True)
                    print("id author Test", flush=True)
                    print("option name Threads type spin default 1 min 1 max 1", flush=True)
                    print("option name Hash type spin default 16 min 1 max 32", flush=True)
                    print("option name Clear Hash type button", flush=True)
                    print("option name UCI_ShowWDL type check default false", flush=True)
                    print("uciok", flush=True)
                elif command.startswith("position startpos"):
                    parts = command.split()
                    move_count = max(0, len(parts) - 3) if "moves" in parts else 0
                elif command == "d":
                    side = "w" if move_count % 2 == 0 else "b"
                    fullmove = move_count // 2 + 1
                    print(f"Fen: 8/8/8/8/8/8/8/8 {side} - - 0 {fullmove}", flush=True)
                elif command == "isready":
                    print("readyok", flush=True)
                elif command.startswith("go nodes "):
                    pass
                elif command == "quit":
                    break
            """
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = root / "timeout-stockfish"
            engine.write_text(script, encoding="utf-8")
            engine.chmod(0o700)
            game = UciGame("timeout-game", "white", "black", ("e2e4", "e7e5"))
            with self.assertRaisesRegex(StockfishProtocolError, "timed out"):
                with StockfishRunner(
                    StockfishConfig(engine, node_limit=1_000, timeout_seconds=2)
                ) as runner:
                    runner.analyse_positions((game,), {game.match_id: (0,)})
            process_id = int(Path(str(engine) + ".pid").read_text(encoding="utf-8"))
            with self.assertRaises(ProcessLookupError):
                os.kill(process_id, 0)


if __name__ == "__main__":
    unittest.main()
