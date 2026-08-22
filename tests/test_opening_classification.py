from __future__ import annotations

from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch

from probability_lab.chess_classification import replay_uci_positions
from probability_lab.opening_classification import (
    BUNDLED_LICHESS_OPENING_CORPUS_ID,
    BUNDLED_LICHESS_OPENING_SHA256,
    BUNDLED_LICHESS_OPENING_VERSION,
    MAX_OPENING_LINE_BYTES,
    OpeningClassificationError,
    classify_opening_game,
    classify_opening_positions,
    load_bundled_lichess_openings,
    load_lichess_opening_tsv,
)
from probability_lab.stockfish import UciGame


def _row(eco: str, name: str, moves: tuple[str, ...], pgn: str = "1. e4") -> str:
    epd = replay_uci_positions(moves, match_id="fixture")[-1].position_key
    return "\t".join((eco, name, pgn, " ".join(moves), epd))


def _book(*rows: str):
    content = ("eco\tname\tpgn\tuci\tepd\n" + "\n".join(rows) + "\n").encode()
    return load_lichess_opening_tsv(
        content,
        corpus_version="fixture-commit",
        expected_sha256=hashlib.sha256(content).hexdigest(),
    )


class OpeningClassificationTests(unittest.TestCase):
    def test_bundled_official_snapshot_loads_under_exact_pins(self) -> None:
        book = load_bundled_lichess_openings()
        self.assertEqual(BUNDLED_LICHESS_OPENING_CORPUS_ID, book.corpus_id)
        self.assertEqual(BUNDLED_LICHESS_OPENING_SHA256, book.content_sha256)
        self.assertEqual(BUNDLED_LICHESS_OPENING_VERSION, book.corpus_version)
        self.assertEqual(3_810, len(book.records))
        self.assertEqual(0, book.duplicate_row_count)

    def test_deepest_exact_position_is_selected_backwards(self) -> None:
        book = _book(
            _row("B00", "King's Pawn", ("e2e4",)),
            _row("C20", "Open Game", ("e2e4", "e7e5"), "1. e4 e5"),
        )
        game = UciGame("game", "white", "black", ("e2e4", "e7e5", "g1f3"))
        result = classify_opening_game(game, book=book)
        self.assertEqual("classified", result.status)
        self.assertEqual("C20", result.eco)
        self.assertEqual("Open Game", result.name)
        self.assertEqual(2, result.selected_game_position_index)
        self.assertEqual([1, 2], [item.game_position_index for item in result.path_matches])

    def test_transposed_move_order_hits_same_exact_record(self) -> None:
        canonical = ("g1f3", "g8f6", "g2g3", "g7g6")
        transposed = ("g2g3", "g7g6", "g1f3", "g8f6")
        book = _book(_row("A05", "Reti-like fixture", canonical, "1. Nf3 Nf6"))
        result = classify_opening_game(
            UciGame("transposed", "white", "black", transposed), book=book
        )
        self.assertEqual("classified", result.status)
        self.assertEqual("A05", result.eco)
        self.assertEqual(4, result.selected_game_position_index)

    def test_unknown_is_not_guessed(self) -> None:
        book = _book(_row("B00", "King's Pawn", ("e2e4",)))
        result = classify_opening_game(
            UciGame("unknown", "white", "black", ("d2d4", "d7d5")), book=book
        )
        self.assertEqual("unknown", result.status)
        self.assertIsNone(result.eco)
        self.assertIsNone(result.name)
        self.assertEqual((), result.path_matches)

    def test_duplicate_exact_row_is_idempotent(self) -> None:
        row = _row("B00", "King's Pawn", ("e2e4",))
        book = _book(row, row)
        self.assertEqual(1, len(book.records))
        self.assertEqual(1, book.duplicate_row_count)
        result = classify_opening_game(
            UciGame("game", "white", "black", ("e2e4", "a7a6")), book=book
        )
        self.assertEqual("classified", result.status)

    def test_loader_replays_each_unique_row_exactly_once(self) -> None:
        rows = (
            _row("B00", "King's Pawn", ("e2e4",)),
            _row("C20", "Open Game", ("e2e4", "e7e5"), "1. e4 e5"),
        )
        content = (
            "eco\tname\tpgn\tuci\tepd\n" + "\n".join((*rows, rows[0])) + "\n"
        ).encode()
        with patch(
            "probability_lab.opening_classification.replay_uci_positions",
            wraps=replay_uci_positions,
        ) as replay:
            book = load_lichess_opening_tsv(
                content,
                corpus_version="fixture-commit",
                expected_sha256=hashlib.sha256(content).hexdigest(),
            )

        self.assertEqual(2, len(book.records))
        self.assertEqual(1, book.duplicate_row_count)
        self.assertEqual(2, replay.call_count)

    def test_conflicting_labels_at_same_epd_remain_ambiguous(self) -> None:
        moves = ("e2e4",)
        book = _book(
            _row("B00", "First label", moves),
            _row("C20", "Second label", moves),
        )
        result = classify_opening_game(
            UciGame("ambiguous", "white", "black", ("e2e4", "a7a6")), book=book
        )
        self.assertEqual("ambiguous", result.status)
        self.assertIsNone(result.eco)
        self.assertIsNone(result.name)
        self.assertEqual(2, len(result.matched_record_ids))

    def test_loader_requires_pin_exact_schema_and_legal_epd_agreement(self) -> None:
        row = _row("B00", "King's Pawn", ("e2e4",))
        content = ("eco\tname\tpgn\tuci\tepd\n" + row + "\n").encode()
        with self.assertRaisesRegex(OpeningClassificationError, "hash"):
            load_lichess_opening_tsv(
                content, corpus_version="pin", expected_sha256="0" * 64
            )

        wrong_header = content.replace(b"eco\tname", b"name\teco", 1)
        with self.assertRaisesRegex(OpeningClassificationError, "header"):
            load_lichess_opening_tsv(
                wrong_header,
                corpus_version="pin",
                expected_sha256=hashlib.sha256(wrong_header).hexdigest(),
            )

        wrong_epd = content.replace(row.split("\t")[-1].encode(), b"8/8/8/8/8/8/8/8 b - -")
        with self.assertRaisesRegex(OpeningClassificationError, "disagree"):
            load_lichess_opening_tsv(
                wrong_epd,
                corpus_version="pin",
                expected_sha256=hashlib.sha256(wrong_epd).hexdigest(),
            )

        illegal = content.replace(b"e2e4", b"e2e5")
        with self.assertRaisesRegex(OpeningClassificationError, "legal mainline"):
            load_lichess_opening_tsv(
                illegal,
                corpus_version="pin",
                expected_sha256=hashlib.sha256(illegal).hexdigest(),
            )

    def test_line_bound_applies_before_parsing(self) -> None:
        content = b"a" * (MAX_OPENING_LINE_BYTES + 1) + b"\nrow\n"
        with self.assertRaisesRegex(OpeningClassificationError, "overlong"):
            load_lichess_opening_tsv(
                content,
                corpus_version="pin",
                expected_sha256=hashlib.sha256(content).hexdigest(),
            )

    def test_public_objects_reject_identity_and_label_tampering(self) -> None:
        book = _book(_row("B00", "King's Pawn", ("e2e4",)))
        record = book.records[0]
        with self.assertRaises(OpeningClassificationError):
            replace(record, record_id="opening-record-v1:" + "0" * 64)
        with self.assertRaises(OpeningClassificationError):
            replace(record, first_source_row=record.first_source_row + 1)
        with self.assertRaises(OpeningClassificationError):
            replace(book, corpus_id="opening-corpus-v1:" + "0" * 64)

        result = classify_opening_game(
            UciGame("game", "white", "black", ("e2e4", "a7a6")), book=book
        )
        with self.assertRaises(OpeningClassificationError):
            replace(result, name="Forged name")
        with self.assertRaises(OpeningClassificationError):
            replace(result, classification_id="opening-classification-v1:" + "0" * 64)

    def test_position_iterable_is_bounded_before_materialization(self) -> None:
        book = _book(_row("B00", "King's Pawn", ("e2e4",)))
        initial = replay_uci_positions((), match_id="bounded")[0]
        consumed = 0

        def positions():
            nonlocal consumed
            for _ in range(100_000):
                consumed += 1
                yield initial

        with self.assertRaisesRegex(OpeningClassificationError, "exceed"):
            classify_opening_positions(positions(), book=book)
        self.assertEqual(702, consumed)


if __name__ == "__main__":
    unittest.main()
