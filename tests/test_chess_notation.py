from __future__ import annotations

from dataclasses import replace
import unittest

from probability_lab.chess_classification import replay_uci_positions
from probability_lab.chess_notation import (
    ChessNotationError,
    replay_uci_notation,
)


class ChessNotationTests(unittest.TestCase):
    def test_mainline_san_and_checkmate_round_trip(self) -> None:
        moves = ("f2f3", "e7e5", "g2g4", "d8h4")
        values = replay_uci_notation(moves, match_id="fools-mate")
        self.assertEqual(("f3", "e5", "g4", "Qh4#"), tuple(item.san for item in values))
        self.assertTrue(values[-1].check)
        self.assertTrue(values[-1].checkmate)
        self.assertEqual("queen", values[-1].piece)

    def test_castling_en_passant_and_promotion(self) -> None:
        castle = replay_uci_notation(
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1e2", "g8f6", "e1g1"),
            match_id="castle",
        )[-1]
        self.assertEqual("O-O", castle.san)
        self.assertEqual("kingside", castle.castling)

        en_passant = replay_uci_notation(
            ("e2e4", "a7a6", "e4e5", "d7d5", "e5d6"),
            match_id="en-passant",
        )[-1]
        self.assertEqual("exd6", en_passant.san)
        self.assertTrue(en_passant.en_passant)
        self.assertEqual("pawn", en_passant.captured_piece)

        promotion = replay_uci_notation(
            (
                "a2a4", "h7h5", "a4a5", "h5h4", "a5a6",
                "h4h3", "a6b7", "h3g2", "b7a8q", "g2h1q",
            ),
            match_id="promotion",
        )
        self.assertEqual("bxa8=Q", promotion[-2].san)
        self.assertEqual("queen", promotion[-2].promotion_piece)
        self.assertEqual("gxh1=Q", promotion[-1].san)

    def test_geometric_fork_retains_exact_targets(self) -> None:
        values = replay_uci_notation(
            (
                "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6",
                "f3g5", "d7d5", "e4d5", "f6d5", "g5f7",
            ),
            match_id="fork",
        )
        motif = values[-1].motifs[0]
        self.assertEqual("geometric_fork", motif.kind)
        self.assertEqual(
            (("queen", "d8"), ("rook", "h8")),
            tuple((item.piece, item.square) for item in motif.targets),
        )
        self.assertEqual("mechanical_geometry", motif.authority)

    def test_absolute_pin_requires_exact_interposer_and_king_ray(self) -> None:
        values = replay_uci_notation(
            ("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "d7d6", "f1b5"),
            match_id="pin",
        )
        motif = values[-1].motifs[0]
        self.assertEqual("absolute_pin", motif.kind)
        self.assertEqual("bishop", motif.attacker_piece)
        self.assertEqual(
            {("knight", "c6"), ("king", "e8")},
            {(item.piece, item.square) for item in motif.targets},
        )

    def test_expected_fen_mismatch_and_illegal_move_fail_closed(self) -> None:
        moves = ("e2e4", "e7e5")
        fens = tuple(item.fen for item in replay_uci_positions(moves, match_id="aligned"))
        with self.assertRaisesRegex(ChessNotationError, "disagrees"):
            replay_uci_notation(
                moves,
                match_id="aligned",
                expected_fens=(*fens[:-1], fens[0]),
            )
        with self.assertRaisesRegex(ChessNotationError, "illegal pawn push"):
            replay_uci_notation(("e2e5", "e7e5"), match_id="illegal")

    def test_iterable_and_public_integer_bounds_precede_identity(self) -> None:
        consumed = 0

        def moves():
            nonlocal consumed
            for _ in range(10_000):
                consumed += 1
                yield "a2a3"

        with self.assertRaisesRegex(ChessNotationError, "between 2 and 700"):
            replay_uci_notation(moves(), match_id="bounded")
        self.assertEqual(701, consumed)

        value = replay_uci_notation(("e2e4", "e7e5"), match_id="typed")[0]
        with self.assertRaisesRegex(ChessNotationError, "ply must be an integer"):
            replace(value, ply=True)

    def test_objects_and_payloads_are_deterministic(self) -> None:
        moves = ("e2e4", "e7e5", "g1f3", "b8c6")
        first = replay_uci_notation(moves, match_id="repeat")
        second = replay_uci_notation(iter(moves), match_id="repeat")
        self.assertEqual(first, second)
        self.assertEqual(
            tuple(item.notation_id for item in first),
            tuple(item.notation_id for item in second),
        )
        self.assertEqual(first[0].identity_payload(), second[0].identity_payload())


if __name__ == "__main__":
    unittest.main()
