from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import stat
import tempfile
import unittest

from analysis_integration_support import (
    create_legal_performance_run,
    opening_book_for_moves,
)
from probability_lab.annotated_replay import (
    AnnotatedReplayError,
    AnnotatedReplayPolicy,
    NarrationLine,
    _alternative_fact,
    _literal_fact,
    _percentage_points,
    build_annotated_game_replay,
    render_annotated_game_replay_json,
    write_annotated_game_replay,
)
from probability_lab.classification_evidence import (
    derive_game_classification_evidence,
)
from probability_lab.move_vocabulary import derive_move_game_evidence
from probability_lab.performance import derive_performance_game
from probability_lab.performance_replay import read_persisted_performance_runs


def _inputs(path: Path, *, first_pv_uci: object = "e2e4 e7e5"):
    run_id, _ = create_legal_performance_run(path)
    persisted = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
    original = persisted.games[0]
    moves = original.game.uci_game.moves
    best_lines = (
        ("e2e4", first_pv_uci, (700, 200, 100), 50),
        ("e7e5", "e7e5 g2g4", (500, 200, 300), 0),
        ("g2g4", "g2g4 d8h4", (600, 200, 200), 20),
        ("d8h4", "d8h4 g1h3", (200, 100, 700), -200),
        ("a2a3", "a2a3", (0, 0, 1000), -10_000),
    )
    positions = tuple(
        replace(
            item,
            score_kind="cp",
            centipawns_white=best_lines[index][3],
            mate_for_white=None,
            wdl_white=best_lines[index][2],
            best_move_uci=best_lines[index][0],
            pv_uci=best_lines[index][1],
            terminal=False,
        )
        for index, item in enumerate(original.positions)
    )
    analysis = derive_performance_game(
        original.game,
        positions,
        thresholds=persisted.engine.wdl_loss_thresholds,
        winning_expectation_millionths=(
            persisted.engine.winning_expectation_millionths
        ),
    )
    move = derive_move_game_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        derived_at_utc=persisted.recorded_at_utc,
    )
    book = opening_book_for_moves(moves)
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        book=book,
        derived_at_utc=persisted.recorded_at_utc,
    )
    return persisted, move, classified


class AnnotatedReplayTests(unittest.TestCase):
    def test_nested_and_parent_identities_bind_every_rendered_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        replay = build_annotated_game_replay(
            move,
            classified,
            engine_contract=persisted.engine,
            policy=AnnotatedReplayPolicy(
                minimum_variation_severity=move.labels[0].severity,
                displayed_variation_plies=2,
                maximum_variations=4,
            ),
        )
        annotated = replay.moves[0]
        alternative = annotated.engine_preferred_alternative
        assert alternative is not None
        step = alternative.displayed_steps[-1]
        self.assertNotEqual(
            step.step_id,
            replace(step, after_fen=step.after_fen + " ").step_id,
        )
        self.assertNotEqual(
            alternative.variation_id,
            replace(
                alternative,
                root_centipawns_white=alternative.root_centipawns_white + 1,
            ).variation_id,
        )
        self.assertNotEqual(
            annotated.annotation_id,
            replace(annotated, centipawn_loss=1).annotation_id,
        )
        self.assertNotEqual(
            replay.replay_id,
            replace(replay, white_username="another-player").replay_id,
        )

    def test_variation_lineage_continuity_and_restoration_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        replay = build_annotated_game_replay(
            move,
            classified,
            engine_contract=persisted.engine,
            policy=AnnotatedReplayPolicy(
                minimum_variation_severity=move.labels[0].severity,
                displayed_variation_plies=2,
                maximum_variations=4,
            ),
        )
        annotated = replay.moves[0]
        alternative = annotated.engine_preferred_alternative
        assert alternative is not None
        disconnected = replace(
            alternative.displayed_steps[1],
            before_fen=alternative.displayed_steps[1].before_fen + " ",
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "continuous line"):
            replace(
                alternative,
                displayed_steps=(alternative.displayed_steps[0], disconnected),
            )
        wrong_restore = replace(
            alternative,
            restore_after_fen=alternative.restore_after_fen + " ",
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "exact mainline move"):
            replace(annotated, engine_preferred_alternative=wrong_restore)
        foreign = replace(
            alternative,
            source_run_id="performance-analysis-run-v1:" + "e" * 64,
        )
        foreign_fact = _alternative_fact(annotated.notation, foreign)
        foreign_facts = tuple(
            sorted(
                (
                    foreign_fact if fact.kind == "engine_preferred_alternative" else fact
                    for fact in annotated.facts
                ),
                key=lambda fact: fact.fact_id,
            )
        )
        foreign_narration = tuple(
            replace(
                line,
                text=foreign_fact.summary,
                supporting_fact_ids=(foreign_fact.fact_id,),
            )
            if line.template_id == "engine-reported-alternative-v1"
            else line
            for line in annotated.narration
        )
        foreign_move = replace(
            annotated,
            engine_preferred_alternative=foreign,
            facts=foreign_facts,
            narration=foreign_narration,
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "crosses source"):
            replace(replay, moves=(foreign_move, *replay.moves[1:]))

    def test_public_replay_rederives_mainline_variations_and_opening_positions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        replay = build_annotated_game_replay(
            move,
            classified,
            engine_contract=persisted.engine,
            policy=AnnotatedReplayPolicy(
                minimum_variation_severity=move.labels[0].severity,
                displayed_variation_plies=2,
                maximum_variations=4,
            ),
        )

        final = replay.moves[-1]
        forged_notation = replace(
            final.notation,
            after_fen=final.notation.before_fen,
            after_position_id="standard-position-epd-v1:" + "f" * 64,
            after_replay_state_id="standard-replay-state-v1:" + "e" * 64,
        )
        forged_literal = _literal_fact(forged_notation)
        forged_facts = tuple(
            sorted(
                (
                    forged_literal if fact.kind == "literal_move" else fact
                    for fact in final.facts
                ),
                key=lambda fact: fact.fact_id,
            )
        )
        forged_narration = tuple(
            replace(
                line,
                text=forged_literal.summary,
                supporting_fact_ids=(forged_literal.fact_id,),
            )
            if line.template_id == "literal-move-v1"
            else line
            for line in final.narration
        )
        forged_final = replace(
            final,
            notation=forged_notation,
            facts=forged_facts,
            narration=forged_narration,
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "exact legal replay"):
            replace(replay, moves=(*replay.moves[:-1], forged_final))

        first = replay.moves[0]
        alternative = first.engine_preferred_alternative
        assert alternative is not None
        illegal_step = replace(
            alternative.displayed_steps[1],
            uci="a1a8",
            san="Ra8",
        )
        illegal_alternative = replace(
            alternative,
            displayed_steps=(alternative.displayed_steps[0], illegal_step),
        )
        illegal_fact = _alternative_fact(first.notation, illegal_alternative)
        illegal_facts = tuple(
            sorted(
                (
                    illegal_fact if fact.kind == "engine_preferred_alternative" else fact
                    for fact in first.facts
                ),
                key=lambda fact: fact.fact_id,
            )
        )
        illegal_narration = tuple(
            replace(
                line,
                text=illegal_fact.summary,
                supporting_fact_ids=(illegal_fact.fact_id,),
            )
            if line.template_id == "engine-reported-alternative-v1"
            else line
            for line in first.narration
        )
        illegal_move = replace(
            first,
            engine_preferred_alternative=illegal_alternative,
            facts=illegal_facts,
            narration=illegal_narration,
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "not a legal replay"):
            replace(replay, moves=(illegal_move, *replay.moves[1:]))

        opening_move = next(
            item
            for item in replay.moves
            if any(fact.kind == "exact_opening_position" for fact in item.facts)
        )
        opening_fact = next(
            fact
            for fact in opening_move.facts
            if fact.kind == "exact_opening_position"
        )
        forged_details = tuple(
            sorted(
                (
                    key,
                    "standard-position-epd-v1:" + "d" * 64
                    if key == "position_id"
                    else value,
                )
                for key, value in opening_fact.details
            )
        )
        forged_opening = replace(
            opening_fact,
            details=forged_details,
            supporting_ids=("opening-record-v1:" + "c" * 64,),
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "exact-position"):
            replace(
                opening_move,
                facts=tuple(
                    sorted(
                        (
                            forged_opening if fact is opening_fact else fact
                            for fact in opening_move.facts
                        ),
                        key=lambda fact: fact.fact_id,
                    )
                ),
            )

    def test_narration_is_whitelisted_exact_and_numbers_are_not_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        replay = build_annotated_game_replay(
            move, classified, engine_contract=persisted.engine
        )
        first = replay.moves[0]
        with self.assertRaisesRegex(AnnotatedReplayError, "unsupported"):
            replace(first.narration[0], template_id="brilliant-move-v1")
        forged = NarrationLine(
            template_id="literal-move-v1",
            text="This was a brilliant sacrifice.",
            supporting_fact_ids=first.narration[0].supporting_fact_ids,
        )
        with self.assertRaisesRegex(AnnotatedReplayError, "text or template"):
            replace(first, narration=(forged, *first.narration[1:]))
        self.assertEqual("0.0001%", _percentage_points(1))
        self.assertEqual("0.9999%", _percentage_points(9_999))
        self.assertEqual("12.3456%", _percentage_points(123_456))

    def test_non_text_pv_and_invalid_variation_scores_fail_typed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(
                Path(directory) / "lab.sqlite3", first_pv_uci=1
            )
        replay = build_annotated_game_replay(
            move,
            classified,
            engine_contract=persisted.engine,
            policy=AnnotatedReplayPolicy(
                minimum_variation_severity=move.labels[0].severity,
                displayed_variation_plies=2,
                maximum_variations=4,
            ),
        )
        self.assertEqual(
            "reported_pv_is_not_text",
            replay.moves[0].alternative_unavailable_reason,
        )

        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "second.sqlite3")
        valid = build_annotated_game_replay(
            move,
            classified,
            engine_contract=persisted.engine,
            policy=AnnotatedReplayPolicy(
                minimum_variation_severity=move.labels[0].severity,
                displayed_variation_plies=2,
                maximum_variations=4,
            ),
        ).moves[0].engine_preferred_alternative
        assert valid is not None
        with self.assertRaisesRegex(AnnotatedReplayError, "root WDL"):
            replace(valid, root_wdl_white=(-1, 0, 1001))
        with self.assertRaisesRegex(AnnotatedReplayError, "root centipawns"):
            replace(valid, root_centipawns_white="50")

    def test_facts_first_replay_and_temporary_engine_line_restore_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        replay = build_annotated_game_replay(
            move,
            classified,
            engine_contract=persisted.engine,
            policy=AnnotatedReplayPolicy(
                minimum_variation_severity=move.labels[0].severity,
                displayed_variation_plies=2,
                maximum_variations=4,
            ),
        )
        first = replay.moves[0]
        self.assertEqual("f3", first.notation.san)
        self.assertEqual("severe", first.severity.value)
        self.assertEqual("available", first.alternative_status)
        alternative = first.engine_preferred_alternative
        assert alternative is not None
        self.assertEqual(("e4", "e5"), tuple(item.san for item in alternative.displayed_steps))
        self.assertEqual("engine line, not played", alternative.presentation_label)
        self.assertEqual(first.notation.before_fen, alternative.checkpoint_fen)
        self.assertEqual(first.notation.after_fen, alternative.restore_after_fen)
        self.assertEqual(
            first.notation.after_replay_state_id,
            alternative.restore_after_replay_state_id,
        )
        self.assertEqual(move.moves[0].played_move_uci, alternative.restore_played_uci)
        self.assertEqual(move.moves[0].played_move_uci, replay.moves[0].notation.uci)
        self.assertIn(
            "engine_reported",
            {fact.authority for fact in first.facts},
        )
        self.assertIn(
            "mechanical_board",
            {fact.authority for fact in first.facts},
        )
        self.assertFalse(any("brilliant" in line.text.casefold() for line in first.narration))

    def test_same_input_is_byte_identical_and_content_addressed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        first = build_annotated_game_replay(
            move, classified, engine_contract=persisted.engine
        )
        second = build_annotated_game_replay(
            move, classified, engine_contract=persisted.engine
        )
        self.assertEqual(first.replay_id, second.replay_id)
        self.assertEqual(
            render_annotated_game_replay_json(first),
            render_annotated_game_replay_json(second),
        )

    def test_invalid_reported_pv_is_typed_unavailable_not_rendered(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(
                Path(directory) / "lab.sqlite3",
                first_pv_uci="e2e4 e7e3",
            )
        replay = build_annotated_game_replay(
            move, classified, engine_contract=persisted.engine
        )
        self.assertEqual("unavailable", replay.moves[0].alternative_status)
        self.assertEqual(
            "reported_pv_failed_legal_replay",
            replay.moves[0].alternative_unavailable_reason,
        )
        self.assertIsNone(replay.moves[0].engine_preferred_alternative)

    def test_cross_lineage_inputs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            persisted, move, classified = _inputs(Path(directory) / "lab.sqlite3")
        forged = replace(move, source_run_id="performance-analysis-run-v1:" + "f" * 64)
        with self.assertRaisesRegex(AnnotatedReplayError, "cross different lineages"):
            build_annotated_game_replay(
                forged, classified, engine_contract=persisted.engine
            )

    def test_atomic_writer_refuses_overwrite_and_output_cap_is_prewrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            persisted, move, classified = _inputs(root / "lab.sqlite3")
            replay = build_annotated_game_replay(
                move, classified, engine_contract=persisted.engine
            )
            with self.assertRaisesRegex(AnnotatedReplayError, "output cap"):
                render_annotated_game_replay_json(replay, maximum_bytes=1)
            output = root / "replay.json"
            byte_count, digest = write_annotated_game_replay(output.resolve(), replay)
            self.assertEqual(byte_count, output.stat().st_size)
            self.assertEqual(64, len(digest))
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            with self.assertRaisesRegex(AnnotatedReplayError, "already exists"):
                write_annotated_game_replay(output.resolve(), replay)


if __name__ == "__main__":
    unittest.main()
