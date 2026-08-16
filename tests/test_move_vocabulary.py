from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import unittest

from probability_lab.move_vocabulary import (
    MissingValueReason,
    MoveFactKind,
    MoveFactStatus,
    MoveRawFact,
    MoveSeverity,
    MoveVocabularyError,
    MoveVocabularyParameters,
    classify_severity,
    derive_move_game_evidence,
)
from probability_lab.performance import (
    PerformanceEngineContract,
    PerformancePosition,
    ValidatedPerformanceGame,
    derive_performance_game,
)
from probability_lab.stockfish import UciGame


START = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
END = datetime(2025, 1, 1, 1, 0, tzinfo=timezone.utc)
RETRIEVED = datetime(2025, 1, 1, 2, 0, tzinfo=timezone.utc)
DERIVED = datetime(2025, 1, 1, 3, 0, tzinfo=timezone.utc)
MOVES = ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4")
# Exact expected-score path for White in millionths.
WHITE_EXPECTATIONS = (500_000, 800_000, 850_000, 600_000, 300_000, 200_000, 800_000, 900_000)


def engine_contract(*, winning: int = 750_000) -> PerformanceEngineContract:
    return PerformanceEngineContract(
        engine_name="Stockfish Fixture",
        engine_author="Fixture authors",
        engine_binary_sha256="a" * 64,
        engine_resolved_path="/fixtures/stockfish",
        node_limit=1_000,
        hash_mebibytes=1,
        wdl_loss_thresholds=(25_000, 50_000, 100_000),
        winning_expectation_millionths=winning,
    )


def performance_analysis(*, mate_position: int | None = None):
    game = ValidatedPerformanceGame(
        source_game_id="game-1",
        bundle_id="bundle-1",
        json_acquisition_id="json-1",
        pgn_acquisition_id="pgn-1",
        json_parser_version="json-parser-v1",
        pgn_parser_version="pgn-parser-v1",
        username="Alpha",
        canonical_game_url="https://example.invalid/game-1",
        start_time_utc=START,
        end_time_utc=END,
        json_source_retrieved_at_utc=RETRIEVED,
        pgn_source_retrieved_at_utc=RETRIEVED,
        start_time_source="fixture",
        rated=True,
        rules="chess",
        time_class="blitz",
        time_control="180+2",
        white_username="Alpha",
        white_rating_postgame_observed=2800,
        black_username="Beta",
        black_rating_postgame_observed=2750,
        result="1-0",
        player_color="white",
        uci_game=UciGame(
            match_id="game-1",
            white_competitor_id="alpha",
            black_competitor_id="beta",
            moves=MOVES,
        ),
    )
    positions = []
    for index, expectation in enumerate(WHITE_EXPECTATIONS):
        wdl_white = (expectation // 1_000, 0, 1_000 - expectation // 1_000)
        is_mate = index == mate_position
        positions.append(
            PerformancePosition(
                source_game_id="game-1",
                position_index=index,
                fen=f"fixture-position-{index} {'w' if index % 2 == 0 else 'b'}",
                side_to_move="white" if index % 2 == 0 else "black",
                score_kind="mate" if is_mate else "cp",
                centipawns_white=None if is_mate else (expectation - 500_000) // 1_000,
                mate_for_white=3 if is_mate else None,
                wdl_white=wdl_white,
                best_move_uci=(MOVES[index] if index < len(MOVES) else "a2a3"),
                depth=12,
                selective_depth=15,
                nodes=1_000,
                pv_uci=(MOVES[index] if index < len(MOVES) else "a2a3"),
            )
        )
    return derive_performance_game(
        game,
        positions,
        thresholds=engine_contract().wdl_loss_thresholds,
        winning_expectation_millionths=engine_contract().winning_expectation_millionths,
    )


class MoveVocabularyTests(unittest.TestCase):
    def test_severity_boundaries_are_exact(self) -> None:
        parameters = MoveVocabularyParameters()
        expected = (
            (0, MoveSeverity.NONE),
            (24_999, MoveSeverity.NONE),
            (25_000, MoveSeverity.INACCURACY),
            (49_999, MoveSeverity.INACCURACY),
            (50_000, MoveSeverity.MISTAKE),
            (99_999, MoveSeverity.MISTAKE),
            (100_000, MoveSeverity.SEVERE),
            (1_000_000, MoveSeverity.SEVERE),
        )
        self.assertEqual(
            tuple((value, classify_severity(value, parameters)) for value, _ in expected),
            expected,
        )

    def test_parameter_identity_is_versioned_and_validated(self) -> None:
        default = MoveVocabularyParameters()
        changed = replace(default, first_error_loss_millionths=150_000)
        self.assertNotEqual(default.vocabulary_id, changed.vocabulary_id)
        self.assertEqual(default, MoveVocabularyParameters())
        for kwargs in (
            {"inaccuracy_loss_millionths": 50_000},
            {"winning_expectation_millionths": 800_000},
            {"recovered_expectation_millionths": 250_000},
            {"first_error_loss_millionths": True},
            {"contract_version": "future"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(MoveVocabularyError):
                replace(default, **kwargs)

    def test_derivation_records_exact_move_and_player_facts(self) -> None:
        evidence = derive_move_game_evidence(
            performance_analysis(),
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        )
        self.assertEqual(len(evidence.positions), 8)
        self.assertEqual(len(evidence.moves), 7)
        self.assertEqual(len(evidence.labels), 7)
        self.assertEqual(len(evidence.player_facts), 6)
        self.assertEqual(
            tuple(move.wdl_loss_millionths for move in evidence.moves),
            (0, 50_000, 250_000, 0, 100_000, 600_000, 0),
        )
        self.assertEqual(
            tuple(label.severity for label in evidence.labels),
            (
                MoveSeverity.NONE,
                MoveSeverity.MISTAKE,
                MoveSeverity.SEVERE,
                MoveSeverity.NONE,
                MoveSeverity.SEVERE,
                MoveSeverity.SEVERE,
                MoveSeverity.NONE,
            ),
        )
        self.assertEqual(
            tuple(label.ply for label in evidence.labels if label.first_error_eligible),
            (3, 6),
        )
        self.assertTrue(all(label.played_engine_best_move for label in evidence.labels))

        facts = {
            (fact.player_color, fact.fact_kind): fact for fact in evidence.player_facts
        }
        white_conversion = facts[("white", MoveFactKind.ADVANTAGE_CONVERSION)]
        self.assertEqual(
            (white_conversion.status, white_conversion.trigger_position_index),
            (MoveFactStatus.SUCCESS, 1),
        )
        black_conversion = facts[("black", MoveFactKind.ADVANTAGE_CONVERSION)]
        self.assertEqual(
            (black_conversion.status, black_conversion.trigger_position_index),
            (MoveFactStatus.FAILURE, 5),
        )
        white_recovery = facts[("white", MoveFactKind.RECOVERY)]
        self.assertEqual(
            (
                white_recovery.status,
                white_recovery.trigger_position_index,
                white_recovery.resolution_position_index,
            ),
            (MoveFactStatus.SUCCESS, 5, 6),
        )
        black_recovery = facts[("black", MoveFactKind.RECOVERY)]
        self.assertEqual(
            (
                black_recovery.status,
                black_recovery.trigger_position_index,
                black_recovery.resolution_position_index,
            ),
            (MoveFactStatus.SUCCESS, 1, 4),
        )
        white_punishment = facts[("white", MoveFactKind.PUNISHMENT)]
        black_punishment = facts[("black", MoveFactKind.PUNISHMENT)]
        self.assertEqual(
            (white_punishment.status, white_punishment.trigger_position_index),
            (MoveFactStatus.SUCCESS, 6),
        )
        self.assertEqual(
            (black_punishment.status, black_punishment.trigger_position_index),
            (MoveFactStatus.FAILURE, 5),
        )

    def test_non_centipawn_transition_has_explicit_missing_reason(self) -> None:
        evidence = derive_move_game_evidence(
            performance_analysis(mate_position=2),
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        )
        self.assertIsNone(evidence.moves[1].centipawn_loss)
        self.assertIsNone(evidence.moves[2].centipawn_loss)
        self.assertEqual(
            evidence.moves[1].centipawn_loss_missing_reason,
            MissingValueReason.NON_CENTIPAWN_TRANSITION,
        )
        self.assertEqual(
            evidence.moves[2].centipawn_loss_missing_reason,
            MissingValueReason.NON_CENTIPAWN_TRANSITION,
        )
        with self.assertRaises(MoveVocabularyError):
            replace(
                evidence.moves[0],
                centipawn_loss=None,
                centipawn_loss_missing_reason=None,
            )

    def test_terminal_draw_zero_retains_upstream_centipawn_loss(self) -> None:
        original = performance_analysis()
        draw_game = replace(original.game, result="1/2-1/2")
        terminal = replace(
            original.positions[-1],
            score_kind="terminal_draw",
            centipawns_white=0,
            mate_for_white=None,
            wdl_white=(0, 1000, 0),
            best_move_uci=None,
            depth=0,
            selective_depth=0,
            nodes=0,
            pv_uci="",
            terminal=True,
        )
        analysis = derive_performance_game(
            draw_game,
            (*original.positions[:-1], terminal),
            thresholds=engine_contract().wdl_loss_thresholds,
            winning_expectation_millionths=(
                engine_contract().winning_expectation_millionths
            ),
        )
        self.assertIsNotNone(analysis.transitions[-1].centipawn_loss)
        evidence = derive_move_game_evidence(
            analysis,
            source_run_id="run-terminal-draw",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        )
        self.assertEqual(
            analysis.transitions[-1].centipawn_loss,
            evidence.moves[-1].centipawn_loss,
        )
        self.assertIsNone(evidence.moves[-1].centipawn_loss_missing_reason)

    def test_semantic_identity_excludes_derivation_clock(self) -> None:
        analysis = performance_analysis()
        first = derive_move_game_evidence(
            analysis,
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        )
        later = derive_move_game_evidence(
            analysis,
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=datetime(2025, 1, 1, 4, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(first.evidence_id, later.evidence_id)
        self.assertNotEqual(first.derived_at_utc, later.derived_at_utc)

    def test_derivation_fails_closed_on_availability_and_contract_mismatch(self) -> None:
        analysis = performance_analysis()
        with self.assertRaises(MoveVocabularyError):
            derive_move_game_evidence(
                analysis,
                source_run_id="run-1",
                engine_contract=engine_contract(),
                derived_at_utc=datetime(2025, 1, 1, 1, 30, tzinfo=timezone.utc),
            )
        with self.assertRaises(MoveVocabularyError):
            derive_move_game_evidence(
                analysis,
                source_run_id="run-1",
                engine_contract=engine_contract(winning=900_000),
                derived_at_utc=DERIVED,
            )

    def test_raw_facts_reject_wrong_perspective_and_fake_nulls(self) -> None:
        evidence = derive_move_game_evidence(
            performance_analysis(),
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        )
        raw = evidence.moves[2]
        with self.assertRaises(MoveVocabularyError):
            replace(raw, wdl_loss_millionths=0)
        tampered_moves = list(evidence.moves)
        tampered_moves[2] = replace(raw, mover="black")
        with self.assertRaises(MoveVocabularyError):
            replace(evidence, moves=tuple(tampered_moves))
        with self.assertRaises(MoveVocabularyError):
            MoveRawFact(
                source_game_id="g",
                ply=1,
                move_number=1,
                played_move_uci="e2e4",
                mover="white",
                player_username="a",
                opponent_username="b",
                before_position_fact_id="p0",
                after_position_fact_id="p1",
                expected_before_millionths=500_000,
                expected_after_millionths=500_000,
                wdl_loss_millionths=0,
                centipawn_loss=None,
                centipawn_loss_missing_reason=MissingValueReason.SOURCE_FACT_UNAVAILABLE,
                missed_winning_advantage=False,
                missed_forced_mate=False,
            )

    def test_all_integer_fields_reject_bools_and_integral_floats(self) -> None:
        evidence = derive_move_game_evidence(
            performance_analysis(),
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        )
        position = evidence.positions[0]
        position_mutations = (
            {"position_index": True},
            {"position_index": 0.0},
            {"centipawns_white": True},
            {"centipawns_white": 0.0},
            {"wdl_white": (True, 0, 999)},
            {"wdl_white": (500.0, 0, 500)},
            {"depth": True},
            {"depth": 12.0},
            {"selective_depth": True},
            {"selective_depth": 15.0},
            {"nodes": True},
            {"nodes": 1_000.0},
            {"terminal": 0},
        )
        for mutation in position_mutations:
            with self.subTest(position=mutation), self.assertRaises(MoveVocabularyError):
                replace(position, **mutation)

        mate_position = derive_move_game_evidence(
            performance_analysis(mate_position=2),
            source_run_id="run-1",
            engine_contract=engine_contract(),
            derived_at_utc=DERIVED,
        ).positions[2]
        for value in (True, 3.0):
            with self.subTest(mate_for_white=value), self.assertRaises(
                MoveVocabularyError
            ):
                replace(mate_position, mate_for_white=value)

        move = evidence.moves[0]
        move_mutations = (
            {"ply": True},
            {"ply": 1.0},
            {"move_number": True},
            {"move_number": 1.0},
            {"expected_before_millionths": True},
            {"expected_before_millionths": 500_000.0},
            {"expected_after_millionths": True},
            {"expected_after_millionths": 800_000.0},
            {"wdl_loss_millionths": False},
            {"wdl_loss_millionths": 0.0},
            {"centipawn_loss": True},
            {"centipawn_loss": 0.0},
        )
        for mutation in move_mutations:
            with self.subTest(move=mutation), self.assertRaises(MoveVocabularyError):
                replace(move, **mutation)

        label = evidence.labels[0]
        for mutation in (
            {"ply": True},
            {"ply": 1.0},
            {"first_error_eligible": 0},
            {"played_engine_best_move": 1},
        ):
            with self.subTest(label=mutation), self.assertRaises(MoveVocabularyError):
                replace(label, **mutation)

        fact = evidence.player_facts[0]
        for mutation in (
            {"trigger_position_index": True},
            {"trigger_position_index": 1.0},
            {"resolution_position_index": True},
            {"resolution_position_index": 7.0},
            {"trigger_expectation_millionths": True},
            {"trigger_expectation_millionths": 800_000.0},
        ):
            with self.subTest(fact=mutation), self.assertRaises(MoveVocabularyError):
                replace(fact, **mutation)


if __name__ == "__main__":
    unittest.main()
