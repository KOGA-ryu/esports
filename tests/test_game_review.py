from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.game_review import (
    GAME_REVIEW_DISPLAY_VERSION,
    GameReviewError,
    build_game_review_from_report_mapping,
    load_game_review_from_report_file,
)
from probability_lab.selective_game_presentation import (
    SELECTIVE_GAME_PRESENTATION_VERSION,
)
from probability_lab.selective_game_report import (
    SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
)


OCCURRENCE_ID = "chess-engine-deep-episode-occurrence-v1:" + "1" * 64
ASSESSMENT_ID = "chess-engine-deep-decision-assessment-v1:" + "2" * 64
BEST_OBSERVATION_ID = "chess-engine-deep-line-observation-v1:" + "3" * 64


def _move(
    ply: int,
    *,
    san: str,
    uci: str,
    mover: str,
    player: str,
    phase: str,
    before_fen: str,
    after_fen: str,
    elapsed_ms: int | None,
    selected: bool = False,
) -> dict[str, object]:
    return {
        "after_fen": after_fen,
        "before_fen": before_fen,
        "clock": {
            "clock_consistency": "not_applicable",
            "clock_remaining_ms": 180_000 - (elapsed_ms or 0),
            "clock_resolution_ms": 100,
            "decision_start_clock_ms": 180_000,
            "elapsed_move_ms": elapsed_ms,
            "elapsed_status": (
                "derived_clock_difference"
                if elapsed_ms is not None
                else "missing_clock_annotation"
            ),
            "increment_ms": 0,
            "pressure_thresholds_met_ms": [],
            "stage_addition_ms": 0,
            "time_control_stage": 1,
        },
        "deep_selection_status": (
            "selected_for_deep_assessment"
            if selected
            else "not_selected_for_deep_assessment"
        ),
        "mechanical": {
            "capture": False,
            "captured_piece": None,
            "castling": None,
            "check": False,
            "checkmate": False,
            "en_passant": False,
            "motifs": [],
            "piece": "pawn" if ply < 3 else "knight",
            "promotion_piece": None,
        },
        "move_number": (ply + 1) // 2,
        "mover": mover,
        "phase": phase,
        "player_username": player,
        "ply": ply,
        "san": san,
        "selected_assessment_ids": [ASSESSMENT_ID] if selected else [],
        "selected_occurrence_ids": [OCCURRENCE_ID] if selected else [],
        "uci": uci,
    }


def _seal(content: dict[str, object]) -> dict[str, object]:
    content["report_id"] = semantic_id(
        SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
        {key: value for key, value in content.items() if key != "report_id"},
    )
    return content


def _report() -> dict[str, object]:
    moves = [
        _move(
            1,
            san="e4",
            uci="e2e4",
            mover="white",
            player="Alice",
            phase="opening",
            before_fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            after_fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            elapsed_ms=1_000,
        ),
        _move(
            2,
            san="e5",
            uci="e7e5",
            mover="black",
            player="Bob",
            phase="opening",
            before_fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            after_fen="rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            elapsed_ms=None,
        ),
        _move(
            3,
            san="Nf3",
            uci="g1f3",
            mover="white",
            player="Alice",
            phase="opening",
            before_fen="rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            after_fen="rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            elapsed_ms=5_000,
        ),
        _move(
            4,
            san="Nc6",
            uci="b8c6",
            mover="black",
            player="Bob",
            phase="middlegame",
            before_fen="rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            after_fen="r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            elapsed_ms=9_000,
            selected=True,
        ),
    ]
    source_move = deepcopy(moves[3])
    content: dict[str, object] = {
        "audit": {
            "selected_occurrence_count": 1,
            "unselected_mainline_move_count": 3,
        },
        "claim_boundary": {},
        "contract_version": SELECTIVE_GAME_ANALYSIS_REPORT_VERSION,
        "engine_interpretation": {},
        "presentation_context": {
            "claim_boundary": {},
            "context_id": "chess-selective-game-presentation-v1:" + "4" * 64,
            "contract_version": SELECTIVE_GAME_PRESENTATION_VERSION,
            "game": {
                "black": {
                    "postgame_rating_observed": 2_300,
                    "username": "Bob",
                },
                "canonical_game_url": "https://www.chess.com/game/live/123",
                "end_time_utc": "2026-08-24T00:05:00Z",
                "rated": True,
                "result": "0-1",
                "rules": "chess",
                "source_game_id": "chesscom-game-v1:" + "5" * 64,
                "start_time_utc": "2026-08-24T00:00:00Z",
                "time_class": "blitz",
                "time_control": "180",
                "white": {
                    "postgame_rating_observed": 2_250,
                    "username": "Alice",
                },
            },
            "moves": moves,
            "opening": {
                "classification_id": "opening:" + "6" * 64,
                "corpus_id": "opening-corpus:" + "7" * 64,
                "deepest_exact_match_position_index": 2,
                "eco": "C20",
                "first_ply_after_deepest_exact_match": 3,
                "name": "King's Pawn Game",
                "path": [],
                "status": "matched",
            },
            "outcome_audit": {
                "causal_explanation_available": False,
                "result": "0-1",
                "selection_preceded_outcome_attachment": True,
                "termination_observation": {
                    "authority": "source_header_claim",
                    "claim_text": "time forfeit",
                    "status": "source_header_claim",
                },
            },
            "selection": {},
            "sources": {},
        },
        "selected_moments": [
            {
                "assessment": {
                    "assessment_id": ASSESSMENT_ID,
                    "best_centipawns_mover": 120,
                    "best_move_uci": "g8f6",
                    "best_observation_id": BEST_OBSERVATION_ID,
                    "centipawn_loss": 180,
                    "played_centipawns_mover": -60,
                    "played_move_uci": "b8c6",
                    "ply": 4,
                    "severity": "severe",
                    "status": "confirmed_severe_error",
                    "wdl_loss_millionths": 250_000,
                },
                "engine_lines": {
                    "alternatives": [
                        {
                            "engine_observation": {
                                "observation_id": BEST_OBSERVATION_ID,
                                "pv_uci": ["g8f6", "f3e5", "d7d6"],
                            },
                            "presentation_label": "engine_alternative_line_not_played",
                            "role": "root_multipv_alternative",
                        }
                    ],
                    "played_move": {
                        "engine_observation": {
                            "observation_id": "played:" + "8" * 64,
                            "pv_uci": ["b8c6", "f1b5"],
                        },
                        "presentation_label": "played_move_constrained_engine_line",
                        "role": "played_move_constrained",
                    },
                },
                "occurrence": {
                    "assessment_id": ASSESSMENT_ID,
                    "occurrence_id": OCCURRENCE_ID,
                    "played_move_uci": "b8c6",
                    "ply": 4,
                },
                "presentation_order": 1,
                "source_move": source_move,
            }
        ],
        "selection_receipt_id": "selection:" + "9" * 64,
    }
    return _seal(content)


class GameReviewTests(unittest.TestCase):
    def test_projects_compact_review_and_readable_engine_moment(self) -> None:
        review = build_game_review_from_report_mapping(_report())
        mapping = review.to_mapping()

        self.assertEqual(mapping["display_schema"], GAME_REVIEW_DISPLAY_VERSION)
        self.assertEqual(mapping["game"]["move_count"], 4)
        self.assertEqual(mapping["opening"]["first_move_after_book_san"], "Nf3")
        self.assertEqual(mapping["critical_moments"][0]["best_move_san"], "Nf6")
        self.assertEqual(mapping["critical_moments"][0]["title"], "Critical error")
        self.assertIn("1.80 pawns", mapping["critical_moments"][0]["summary"])
        self.assertEqual(mapping["moves"][3]["selected_moment_indexes"], [1])

    def test_timing_preserves_missingness_and_longest_move_per_player(self) -> None:
        timing = build_game_review_from_report_mapping(_report()).timing.to_mapping()

        self.assertEqual(timing["decision_count"], 4)
        self.assertEqual(timing["elapsed_observed_count"], 3)
        self.assertEqual(timing["elapsed_missing_count"], 1)
        self.assertEqual(timing["observed_elapsed_sum_ms"], 15_000)
        longest = {
            item["player_color"]: item for item in timing["longest_observed_by_player"]
        }
        self.assertEqual(longest["white"]["san"], "Nf3")
        self.assertEqual(longest["black"]["san"], "Nc6")
        black_opening = next(
            item
            for item in timing["by_player_and_phase"]
            if item["player_color"] == "black" and item["phase"] == "opening"
        )
        self.assertEqual(black_opening["elapsed_observed_count"], 0)
        self.assertIsNone(black_opening["mean_observed_elapsed_ms"])

    def test_outcome_is_a_separate_retrospective_summary(self) -> None:
        report = _report()
        original = build_game_review_from_report_mapping(report).to_mapping()
        changed = deepcopy(report)
        changed["presentation_context"]["game"]["result"] = "1-0"
        changed["presentation_context"]["outcome_audit"]["result"] = "1-0"
        _seal(changed)
        permuted = build_game_review_from_report_mapping(changed).to_mapping()

        self.assertEqual(original["critical_moments"], permuted["critical_moments"])
        self.assertEqual(original["moves"], permuted["moves"])
        self.assertEqual(original["timing"], permuted["timing"])
        self.assertEqual(original["outcome"]["winner_username"], "Bob")
        self.assertEqual(permuted["outcome"]["winner_username"], "Alice")

    def test_statuses_have_neutral_deterministic_coach_labels(self) -> None:
        expectations = {
            "confirmed_missed_opportunity": "Missed opportunity",
            "ambiguous_engine_instability": "Unclear at this depth",
            "below_confirmation_threshold": "Small engine difference",
        }
        for status, title in expectations.items():
            with self.subTest(status=status):
                report = _report()
                report["selected_moments"][0]["assessment"]["status"] = status
                _seal(report)
                moment = build_game_review_from_report_mapping(report).critical_moments[0]
                self.assertEqual(moment.title, title)

    def test_projection_is_deterministic_under_mapping_key_order(self) -> None:
        report = _report()
        reordered = {key: report[key] for key in reversed(tuple(report))}

        self.assertEqual(
            build_game_review_from_report_mapping(report).to_mapping(),
            build_game_review_from_report_mapping(reordered).to_mapping(),
        )

    def test_mismatched_report_or_move_lineage_refuses(self) -> None:
        attacks = []
        bad_id = _report()
        bad_id["report_id"] = "chess-selective-game-analysis-report-v2:" + "0" * 64
        attacks.append(bad_id)
        bad_ply = _report()
        bad_ply["presentation_context"]["moves"][2]["ply"] = 4
        _seal(bad_ply)
        attacks.append(bad_ply)
        bad_moment = _report()
        bad_moment["selected_moments"][0]["source_move"]["uci"] = "a7a6"
        _seal(bad_moment)
        attacks.append(bad_moment)
        missing_attachment = _report()
        missing_attachment["presentation_context"]["moves"][3][
            "selected_occurrence_ids"
        ] = []
        _seal(missing_attachment)
        attacks.append(missing_attachment)

        for attack in attacks:
            with self.subTest(attack=attacks.index(attack)):
                with self.assertRaises(GameReviewError):
                    build_game_review_from_report_mapping(attack)

    def test_file_loader_is_read_only_and_rejects_duplicate_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            raw = (canonical_json(_report()) + "\n").encode("utf-8")
            path.write_bytes(raw)
            before = path.stat()
            review = load_game_review_from_report_file(path)
            after = path.stat()
            self.assertEqual(review.to_mapping()["game"]["move_count"], 4)
            self.assertEqual(
                (before.st_size, before.st_ino, before.st_mtime_ns, before.st_mode),
                (after.st_size, after.st_ino, after.st_mtime_ns, after.st_mode),
            )

            path.write_text('{"report_id":"a","report_id":"b"}', encoding="utf-8")
            with self.assertRaises(GameReviewError):
                load_game_review_from_report_file(path)


if __name__ == "__main__":
    unittest.main()
