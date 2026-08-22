from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest

from probability_lab.canonical import semantic_id
from probability_lab.chess_classification import (
    CHESS_POSITION_ID_VERSION,
    CHESS_REPLAY_STATE_ID_VERSION,
    MAX_CLASSIFICATION_PLIES,
    ChessClassificationError,
    _legal_uci_move_count,
    classify_performance_game,
    classify_uci_game,
    legal_uci_moves,
    replay_uci_positions,
    replay_uci_variation_from_fen,
)
from probability_lab.stockfish import UciGame


class ChessClassificationTests(unittest.TestCase):
    def test_arbitrary_fen_variations_are_legally_replayed_and_bounded(self) -> None:
        start = replay_uci_positions((), match_id="variation-start")[0].fen
        replayed = replay_uci_variation_from_fen(start, ("e2e4", "e7e5"))
        self.assertEqual(start, replayed[0])
        self.assertEqual(3, len(replayed))

        castle = replay_uci_positions(
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"),
            match_id="variation-castle",
        )[-1].fen
        self.assertEqual(
            2, len(replay_uci_variation_from_fen(castle, ("e1g1",)))
        )
        en_passant = replay_uci_positions(
            ("e2e4", "a7a6", "e4e5", "d7d5"),
            match_id="variation-ep",
        )[-1].fen
        self.assertEqual(
            2, len(replay_uci_variation_from_fen(en_passant, ("e5d6",)))
        )
        promotion = "7k/P7/8/8/8/8/8/7K w - - 0 1"
        for suffix in "qrbn":
            self.assertEqual(
                2,
                len(
                    replay_uci_variation_from_fen(
                        promotion, ("a7a8" + suffix,)
                    )
                ),
            )

        for fen, moves in (
            (start, ("e2e5",)),
            (start, ("e2e4", "e7e5", "e4e6")),
            ("4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1", ("e2d2",)),
            ("r3k2r/8/8/8/2b5/8/8/R3K2R w KQkq - 0 1", ("e1g1",)),
            ("8/8/8/8/8/8/4k3/4K3 w - - 0 1", ("e1d1",)),
        ):
            with self.subTest(fen=fen, moves=moves), self.assertRaises(
                ChessClassificationError
            ):
                replay_uci_variation_from_fen(fen, moves)

        consumed = 0

        def too_many_moves():
            nonlocal consumed
            for _ in range(100_000):
                consumed += 1
                yield "g1f3"

        with self.assertRaisesRegex(ChessClassificationError, "exceeds"):
            replay_uci_variation_from_fen(start, too_many_moves())
        self.assertEqual(MAX_CLASSIFICATION_PLIES + 1, consumed)

    def test_legal_move_enumerator_replays_exact_standard_state(self) -> None:
        start = replay_uci_positions((), match_id="legal-start")[-1]
        self.assertEqual(20, len(legal_uci_moves(start)))
        self.assertIn("e2e4", legal_uci_moves(start))

        mate = replay_uci_positions(
            ("f2f3", "e7e5", "g2g4", "d8h4"), match_id="legal-mate"
        )[-1]
        self.assertTrue(mate.white.king_in_check)
        self.assertEqual((), legal_uci_moves(mate))

        castle = replay_uci_positions(
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"),
            match_id="legal-castle",
        )[-1]
        self.assertIn("e1g1", legal_uci_moves(castle))

        en_passant = replay_uci_positions(
            ("e2e4", "a7a6", "e4e5", "d7d5"), match_id="legal-ep"
        )[-1]
        self.assertIn("e5d6", legal_uci_moves(en_passant))

        promotion = replay_uci_positions(
            (
                "a2a4",
                "h7h5",
                "a4a5",
                "h5h4",
                "a5a6",
                "h4h3",
                "a6b7",
                "h3g2",
            ),
            match_id="legal-promotion",
        )[-1]
        for suffix in "qrbn":
            self.assertIn("b7a8" + suffix, legal_uci_moves(promotion))

        for position in (start, mate, castle, en_passant, promotion):
            self.assertEqual(
                len(legal_uci_moves(position)),
                _legal_uci_move_count(position, revalidate=True),
            )

        forged = object.__new__(type(start))
        with self.assertRaisesRegex(ChessClassificationError, "structurally invalid"):
            legal_uci_moves(forged)

    def test_stockfish_fen_semantics_and_effective_en_passant(self) -> None:
        after_e4 = replay_uci_positions(("e2e4",), match_id="e4")[-1]
        self.assertEqual(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            after_e4.fen,
        )
        self.assertEqual("-", after_e4.en_passant_square)

        capturable = replay_uci_positions(
            ("e2e4", "a7a6", "e4e5", "d7d5"), match_id="ep"
        )[-1]
        self.assertEqual("d6", capturable.en_passant_square)
        self.assertEqual("d6", capturable.position_key.split()[3])
        captured = replay_uci_positions(
            ("e2e4", "a7a6", "e4e5", "d7d5", "e5d6"), match_id="ep-capture"
        )[-1]
        self.assertEqual(7, captured.black.pawns)
        self.assertEqual("-", captured.en_passant_square)

    def test_position_id_converges_for_transpositions(self) -> None:
        knight_first = replay_uci_positions(
            ("g1f3", "g8f6", "g2g3", "g7g6"), match_id="a"
        )[-1]
        pawn_first = replay_uci_positions(
            ("g2g3", "g7g6", "g1f3", "g8f6"), match_id="b"
        )[-1]
        self.assertEqual(knight_first.position_key, pawn_first.position_key)
        self.assertEqual(knight_first.position_id, pawn_first.position_id)
        self.assertNotEqual(knight_first.fen, pawn_first.fen)
        self.assertNotEqual(knight_first.replay_state_id, pawn_first.replay_state_id)

    def test_castling_rights_prevent_false_transposition(self) -> None:
        start = replay_uci_positions((), match_id="start")[-1]
        restored_board = replay_uci_positions(
            (
                "g1f3",
                "g8f6",
                "h1g1",
                "h8g8",
                "g1h1",
                "g8h8",
                "f3g1",
                "f6g8",
            ),
            match_id="rights-lost",
        )[-1]
        self.assertEqual(start.position_key.split()[0], restored_board.position_key.split()[0])
        self.assertEqual("KQkq", start.castling_rights)
        self.assertEqual("Qq", restored_board.castling_rights)
        self.assertNotEqual(start.position_id, restored_board.position_id)

    def test_castling_promotion_capture_and_board_facts(self) -> None:
        castle = replay_uci_positions(
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1"),
            match_id="castle",
        )[-1]
        self.assertEqual("g1", castle.white.king_square)
        self.assertEqual("castled_kingside", castle.white.castling_status)
        self.assertEqual("kq", castle.castling_rights)

        promotion = replay_uci_positions(
            (
                "a2a4",
                "h7h5",
                "a4a5",
                "h5h4",
                "a5a6",
                "h4h3",
                "a6b7",
                "h3g2",
                "b7a8q",
            ),
            match_id="promotion",
        )[-1]
        self.assertEqual(2, promotion.white.queens)
        self.assertEqual(1, promotion.black.rooks)
        self.assertEqual(7, promotion.black.pawns)

        capture = replay_uci_positions(
            ("e2e4", "d7d5", "e4d5"), match_id="capture"
        )[-1]
        self.assertEqual(7, capture.black.pawns)
        self.assertEqual(39, capture.white.material_points)
        self.assertEqual("opening", capture.phase)

    def test_invalid_uci_and_self_check_fail_closed(self) -> None:
        for moves in (
            ("e2e9",),
            ("e2e5",),
            ("e7e5",),
            ("e2e4q",),
            ("f2f3", "e7e5", "g2g4", "d8h4", "a2a3"),
        ):
            with self.subTest(moves=moves), self.assertRaises(ChessClassificationError):
                replay_uci_positions(moves, match_id="bad")

    def test_phase_rule_reaches_a_materially_reduced_endgame(self) -> None:
        synthetic_exchange = tuple(
            "f2f3 f7f6 a2a4 d7d5 h2h3 c8h3 e2e3 h3g2 h1h7 h8h7 "
            "f1g2 g7g6 g2f1 h7h6 b2b3 d8c8 b1c3 h6h7 c3d5 h7h4 "
            "d5e7 f8e7 f1a6 h4a4 a1a4 b8a6 a4a6 b7a6 c2c4 e7f8 "
            "d2d4 f8c5 d4c5 f6f5 d1d5 c8e6 d5e5 e6e5 c1b2 e5h8 "
            "b2h8".split()
        )
        final = replay_uci_positions(synthetic_exchange, match_id="endgame")[-1]
        self.assertEqual("endgame", final.phase)
        self.assertEqual("non_pawn_material_v1", final.phase_rule)
        self.assertEqual(
            14,
            final.white.non_pawn_material_points
            + final.black.non_pawn_material_points,
        )

    def test_expected_fens_and_performance_adapter_enforce_alignment(self) -> None:
        game = UciGame("game", "white", "black", ("e2e4", "e7e5"))
        expected = tuple(item.fen for item in classify_uci_game(game))
        self.assertEqual(expected, tuple(item.fen for item in classify_uci_game(game, expected_fens=expected)))
        with self.assertRaisesRegex(ChessClassificationError, "disagrees"):
            classify_uci_game(game, expected_fens=(expected[0], expected[1], expected[1]))

        positions = tuple(
            SimpleNamespace(
                position_index=index,
                source_game_id="game",
                fen=fen,
            )
            for index, fen in enumerate(expected)
        )
        analysis = SimpleNamespace(game=SimpleNamespace(uci_game=game), positions=positions)
        self.assertEqual(expected, tuple(item.fen for item in classify_performance_game(analysis)))

    def test_position_dataclass_rejects_identity_tampering(self) -> None:
        position = replay_uci_positions(("e2e4",), match_id="tamper")[-1]
        with self.assertRaises(ChessClassificationError):
            replace(position, position_id="standard-position-epd-v1:" + "0" * 64)
        with self.assertRaises(ChessClassificationError):
            replace(position, side_to_move="white")

    def test_iterable_bounds_apply_before_full_materialization(self) -> None:
        consumed_moves = 0

        def moves():
            nonlocal consumed_moves
            for _ in range(100_000):
                consumed_moves += 1
                yield "g1f3"

        with self.assertRaisesRegex(ChessClassificationError, "exceeds"):
            replay_uci_positions(moves(), match_id="bounded-moves")
        self.assertEqual(MAX_CLASSIFICATION_PLIES + 1, consumed_moves)

        consumed_fens = 0

        def fens():
            nonlocal consumed_fens
            for _ in range(100_000):
                consumed_fens += 1
                yield "8/8/8/8/8/8/8/8 w - - 0 1"

        with self.assertRaisesRegex(ChessClassificationError, "include one FEN"):
            replay_uci_positions((), match_id="bounded-fens", expected_fens=fens())
        self.assertEqual(2, consumed_fens)

    def test_public_position_rejects_wrong_en_passant_rank(self) -> None:
        position = replay_uci_positions(("e2e4",), match_id="wrong-ep")[-1]
        fields = position.fen.split()
        fields[3] = "d6"
        fen = " ".join(fields)
        epd = " ".join(fields[:4])
        with self.assertRaisesRegex(ChessClassificationError, "rank disagrees"):
            replace(
                position,
                en_passant_square="d6",
                fen=fen,
                position_key=epd,
                position_id=semantic_id(CHESS_POSITION_ID_VERSION, {"epd": epd}),
                replay_state_id=semantic_id(
                    CHESS_REPLAY_STATE_ID_VERSION,
                    {"fen": fen, "white_castled": None, "black_castled": None},
                ),
            )


if __name__ == "__main__":
    unittest.main()
