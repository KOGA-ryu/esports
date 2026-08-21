from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import fields, replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.cli import main
from probability_lab.clock_evidence import (
    MAX_CLOCK_OUTPUT_BYTES,
    ClockEvidenceBatch,
    ClockEvidenceError,
    ClockEvidencePolicy,
    GameClockEvidence,
    ParsedTimeControl,
    build_clock_evidence_batch,
    load_clock_evidence_batch,
    parse_pgn_time_control,
    render_clock_evidence_batch,
    validate_clock_evidence_bytes,
)


def _pgn(
    movetext: str,
    *,
    time_control: str = "300+2",
    result: str = "1/2-1/2",
) -> bytes:
    return (
        '[Event "Clock Fixture"]\n'
        '[Site "Fixture"]\n'
        '[Date "2026.08.21"]\n'
        '[Round "1"]\n'
        '[White "Exact White"]\n'
        '[Black "Exact Black"]\n'
        f'[Result "{result}"]\n'
        f'[TimeControl "{time_control}"]\n\n'
        f"{movetext}\n"
    ).encode("utf-8")


SIMPLE = _pgn(
    "1. e4 {[%clk 0:05:01.9]} e5 {[%clk 0:05:00.5]} "
    "2. Nf3 {[%clk 0:05:00.0]} Nc6 {[%clk 0:04:59.0]} "
    "3. Bb5 {[%clk 0:04:58.0] [%emt 0:00:04]} "
    "a6 {[%clk 0:04:58.5]} 1/2-1/2"
)


class ClockTimeControlTests(unittest.TestCase):
    def test_online_and_fide_multistage_controls_are_typed(self) -> None:
        online = parse_pgn_time_control("180+2")
        self.assertEqual("staged", online.kind)
        self.assertEqual((180_000, 2_000), (
            online.stages[0].base_ms,
            online.stages[0].increment_ms,
        ))
        fide = parse_pgn_time_control("40/5400:1800+30")
        self.assertEqual(2, len(fide.stages))
        self.assertEqual(40, fide.stages[0].moves_per_side)
        self.assertEqual("moves_per_period", fide.stages[0].mode)
        self.assertEqual("increment", fide.stages[1].mode)
        self.assertEqual(30_000, fide.stages[1].increment_ms)
        self.assertEqual("unknown", parse_pgn_time_control("?").kind)
        self.assertEqual("untimed", parse_pgn_time_control("-").kind)
        self.assertEqual("hourglass", parse_pgn_time_control("*60").kind)
        forged = replace(fide, raw="180")
        with self.assertRaisesRegex(ClockEvidenceError, "retained raw grammar"):
            _ = forged.time_control_id

    def test_malformed_or_ambiguous_controls_fail_closed(self) -> None:
        for value in (
            "",
            " 180",
            "180 ",
            "40/5400:1800:900",
            "40/0:1800",
            "40//5400",
            "*0",
            "1.5+2",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ClockEvidenceError):
                    parse_pgn_time_control(value)


class ClockEvidenceTests(unittest.TestCase):
    def test_exact_annotations_elapsed_derivation_phase_and_summaries(self) -> None:
        batch = build_clock_evidence_batch(SIMPLE, source_id="portable-fixture")
        self.assertEqual(1, batch.response_game_count)
        game = batch.games[0]
        self.assertEqual(6, len(game.moves))
        first = game.moves[0]
        self.assertEqual("e2e4", first.uci)
        self.assertEqual("e4", first.san)
        self.assertEqual("opening", first.phase)
        self.assertEqual("early_high_material_v1", first.phase_rule)
        self.assertEqual(301_900, first.clock_remaining_ms)
        self.assertEqual(100, first.clock_resolution_ms)
        self.assertEqual(100, first.elapsed_move_ms)
        self.assertEqual("derived_clock_difference", first.elapsed_status)
        self.assertEqual("time_control_initial", first.previous_clock_source)

        explicit = game.moves[4]
        self.assertEqual(4_000, explicit.explicit_elapsed_ms)
        self.assertEqual(4_000, explicit.elapsed_move_ms)
        self.assertEqual("observed_emt", explicit.elapsed_status)
        self.assertEqual("consistent_within_resolution", explicit.clock_consistency)
        white, black = game.player_summaries
        self.assertEqual(("white", "black"), (white.player_color, black.player_color))
        self.assertEqual(3, white.move_count)
        self.assertEqual(3, white.clock_observed_move_count)
        self.assertEqual(3, white.pressure_evaluable_move_count)
        self.assertEqual(3, white.elapsed_observed_move_count)
        self.assertEqual(1, white.explicit_emt_move_count)
        self.assertEqual((5, 4_000), white.longest_observed_moves[0])
        self.assertTrue(white.complete_clock_coverage)
        self.assertTrue(white.complete_elapsed_coverage)

    def test_private_termination_claim_is_replayed_but_not_published_as_clock_fact(self) -> None:
        source = SIMPLE.replace(
            b'[TimeControl "300+2"]',
            b'[TimeControl "300+2"]\n[Termination "drawn by agreement"]',
        )
        batch = build_clock_evidence_batch(source)
        self.assertEqual(
            "drawn by agreement",
            batch._source_game_header_claims[0].termination,
        )
        rendered = render_clock_evidence_batch(batch)
        self.assertNotIn(b"Termination", rendered)
        forged_claim = replace(
            batch._source_game_header_claims[0],
            termination="forged termination",
        )
        with self.assertRaisesRegex(ClockEvidenceError, "header claims"):
            replace(
                batch,
                _source_game_header_claims=(forged_claim,),
            ).to_mapping()

    def test_multistage_boundary_addition_is_not_counted_as_thinking_time(self) -> None:
        source = _pgn(
            "1. e4 {[%clk 0:00:09]} e5 {[%clk 0:00:09]} "
            "2. Nf3 {[%clk 0:00:13]} Nc6 {[%clk 0:00:13]} "
            "3. Bb5 {[%clk 0:00:12.5]} a6 {[%clk 0:00:12.5]} 1/2-1/2",
            time_control="2/10:5+1",
        )
        game = build_clock_evidence_batch(source).games[0]
        boundary = game.moves[2]
        self.assertEqual(1, boundary.time_control_stage)
        self.assertEqual(5_000, boundary.stage_addition_ms)
        self.assertEqual(1_000, boundary.elapsed_move_ms)
        next_stage = game.moves[4]
        self.assertEqual(2, next_stage.time_control_stage)
        self.assertEqual(1_000, next_stage.increment_ms)
        self.assertEqual(1_500, next_stage.elapsed_move_ms)
        white_pressure = dict(game.player_summaries[0].pressure_counts)
        self.assertEqual(3, game.player_summaries[0].pressure_evaluable_move_count)
        self.assertEqual(2, white_pressure[10_000])
        self.assertEqual(3, white_pressure[30_000])

        incomplete = _pgn(
            "1. e4 {[%clk 0:00:09]} e5 {[%clk 0:00:09]} "
            "2. Nf3 {[%clk 0:00:08]} Nc6 {[%clk 0:00:08]} "
            "3. Bb5 {[%clk 0:00:07]} a6 {[%clk 0:00:07]} 1/2-1/2",
            time_control="2/10",
        )
        beyond = build_clock_evidence_batch(incomplete).games[0].moves[4]
        self.assertEqual("missing_time_control_stage", beyond.elapsed_status)
        self.assertIsNone(beyond.time_control_stage)
        self.assertIsNone(beyond.elapsed_move_ms)

    def test_missing_clock_explicit_emt_unknown_and_clock_corrections_are_typed(self) -> None:
        missing = _pgn(
            "1. e4 {[%clk 0:00:09]} e5 {[%clk 0:00:09]} "
            "2. Nf3 Nc6 {[%clk 0:00:09] [%emt 0:00:02]} "
            "3. Bb5 {[%clk 0:00:08]} a6 {[%clk 0:00:10.5]} 1/2-1/2",
            time_control="10",
        )
        game = build_clock_evidence_batch(missing).games[0]
        self.assertEqual("missing_clock_annotation", game.moves[2].elapsed_status)
        self.assertEqual("observed_emt", game.moves[3].elapsed_status)
        self.assertEqual(2_000, game.moves[3].elapsed_move_ms)
        self.assertEqual("missing_prior_clock", game.moves[4].elapsed_status)
        self.assertEqual("clock_increase_unreconciled", game.moves[5].elapsed_status)
        self.assertFalse(game.player_summaries[0].complete_clock_coverage)
        self.assertFalse(game.player_summaries[0].complete_elapsed_coverage)

        unknown = _pgn(
            "1. e4 {[%clk 0:00:09]} e5 {[%clk 0:00:09]} 1/2-1/2",
            time_control="?",
        )
        evidence = build_clock_evidence_batch(unknown).games[0].moves[0]
        self.assertEqual("missing_time_control", evidence.elapsed_status)
        self.assertIsNone(evidence.elapsed_move_ms)

        absent = unknown.replace(b'[TimeControl "?"]\n', b"")
        absent_game = build_clock_evidence_batch(absent).games[0]
        self.assertEqual("missing", absent_game.time_control.kind)
        self.assertIsNone(absent_game.time_control.raw)
        self.assertEqual(
            "missing_time_control", absent_game.moves[0].elapsed_status
        )
        for malformed_tag in (b'[TimeControl ""]', b'[TimeControl " 10"]'):
            malformed = unknown.replace(b'[TimeControl "?"]', malformed_tag)
            with self.subTest(malformed_tag=malformed_tag):
                with self.assertRaises(ClockEvidenceError):
                    build_clock_evidence_batch(malformed)

    def test_variation_clocks_are_ignored_and_directive_ambiguity_is_rejected(self) -> None:
        source = _pgn(
            "1. e4 {[%clk 0:05:00]} "
            "(1. d4 {[%clk 0:00:01]} d5) "
            "e5 {[%clk 0:05:00]} 1/2-1/2"
        )
        game = build_clock_evidence_batch(source).games[0]
        self.assertEqual(300_000, game.moves[0].clock_remaining_ms)
        self.assertEqual(300_000, game.moves[1].clock_remaining_ms)

        duplicate = source.replace(
            b"[%clk 0:05:00]}",
            b"[%clk 0:05:00] [%clk 0:05:00]}",
            1,
        )
        with self.assertRaisesRegex(ClockEvidenceError, "duplicate %clk"):
            build_clock_evidence_batch(duplicate)
        unattached = source.replace(b"1. e4", b"1. {[%clk 0:05:00]} e4")
        with self.assertRaisesRegex(ClockEvidenceError, "not attached"):
            build_clock_evidence_batch(unattached)
        malformed = source.replace(b"[%clk 0:05:00]", b"[%clk 0:05:00", 1)
        with self.assertRaisesRegex(ClockEvidenceError, "malformed %clk"):
            build_clock_evidence_batch(malformed)
        spaced = source.replace(b"[%clk 0:05:00]", b"[%clk 0:05:00 ]", 1)
        with self.assertRaisesRegex(ClockEvidenceError, "canonical text"):
            build_clock_evidence_batch(spaced)

    def test_canonical_render_requires_complete_retained_source_replay(self) -> None:
        batch = build_clock_evidence_batch(SIMPLE, source_id="canonical-fixture")
        rendered = render_clock_evidence_batch(batch)
        self.assertNotIn(b'"result"', rendered)
        validated = validate_clock_evidence_bytes(
            rendered, source_raw_content=SIMPLE
        )
        self.assertEqual(batch.batch_id, validated.batch_id)
        self.assertEqual(rendered, render_clock_evidence_batch(validated))

        forged_game = replace(batch.games[0], white_name="Forged White")
        forged_batch = replace(batch, games=(forged_game,))
        with self.assertRaisesRegex(ClockEvidenceError, "retained-source replay"):
            forged_batch.to_mapping()

        forged = object.__new__(ClockEvidenceBatch)
        for item in fields(batch):
            object.__setattr__(forged, item.name, getattr(batch, item.name))
        object.__setattr__(forged, "source_content_sha256", "0" * 64)
        with self.assertRaises(ClockEvidenceError):
            forged.to_mapping()

        blank = object.__new__(ClockEvidenceBatch)
        with self.assertRaisesRegex(ClockEvidenceError, "structurally invalid"):
            blank.to_mapping()

        blank_game = object.__new__(GameClockEvidence)
        with self.assertRaisesRegex(ClockEvidenceError, "structurally invalid"):
            replace(batch, games=(blank_game,))
        blank_policy = object.__new__(ClockEvidencePolicy)
        with self.assertRaisesRegex(ClockEvidenceError, "structurally invalid"):
            _ = blank_policy.policy_id
        blank_control = object.__new__(ParsedTimeControl)
        with self.assertRaisesRegex(ClockEvidenceError, "structurally invalid"):
            _ = blank_control.time_control_id

    def test_byte_validator_rejects_wrong_source_duplicates_depth_and_huge_integer(self) -> None:
        batch = build_clock_evidence_batch(SIMPLE)
        rendered = render_clock_evidence_batch(batch)
        other = SIMPLE.replace(b"Exact White", b"Other White")
        with self.assertRaises(ClockEvidenceError):
            validate_clock_evidence_bytes(rendered, source_raw_content=other)

        duplicate = rendered.replace(b'{"batch_id":', b'{"batch_id":"x","batch_id":', 1)
        with self.assertRaisesRegex(ClockEvidenceError, "duplicates key"):
            validate_clock_evidence_bytes(duplicate, source_raw_content=SIMPLE)
        deep = ("[" * 33 + "0" + "]" * 33).encode("utf-8")
        with self.assertRaisesRegex(ClockEvidenceError, "nesting"):
            validate_clock_evidence_bytes(deep, source_raw_content=SIMPLE)
        huge = rendered.replace(
            b'"selected_game_count":1',
            b'"selected_game_count":' + b"9" * 5_000,
            1,
        )
        with self.assertRaises(ClockEvidenceError):
            validate_clock_evidence_bytes(huge, source_raw_content=SIMPLE)

    def test_relocation_privacy_direct_file_and_preflight_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.pgn"
            nested = root / "nested"
            nested.mkdir()
            second = nested / "renamed.pgn"
            first.write_bytes(SIMPLE)
            second.write_bytes(SIMPLE)
            one = load_clock_evidence_batch(first)
            two = load_clock_evidence_batch(second)
            self.assertEqual(one.batch_id, two.batch_id)
            rendered = render_clock_evidence_batch(one)
            self.assertNotIn(str(first).encode(), rendered)
            self.assertNotIn(str(second).encode(), rendered)

            link = root / "clock-link.pgn"
            link.symlink_to(first)
            with self.assertRaisesRegex(ClockEvidenceError, "direct readable file"):
                load_clock_evidence_batch(link)
            with self.assertRaisesRegex(ClockEvidenceError, "absolute path"):
                load_clock_evidence_batch(first, source_id=str(first))
            with self.assertRaisesRegex(ClockEvidenceError, "missing"):
                load_clock_evidence_batch(first, source_id="")

        with patch("probability_lab.clock_evidence.parse_tactical_pgn") as replay:
            with self.assertRaisesRegex(ClockEvidenceError, "max_games"):
                build_clock_evidence_batch(SIMPLE, max_games=0)
        replay.assert_not_called()

        policy = ClockEvidencePolicy(longest_move_count=2)
        short = build_clock_evidence_batch(SIMPLE, policy=policy)
        self.assertLessEqual(
            len(short.games[0].player_summaries[0].longest_observed_moves), 2
        )
        with self.assertRaisesRegex(ClockEvidenceError, "output byte bound"):
            render_clock_evidence_batch(short, maximum_bytes=1)
        self.assertGreater(MAX_CLOCK_OUTPUT_BYTES, 1)


class ClockEvidenceCliTests(unittest.TestCase):
    def test_cli_is_read_only_and_reports_the_claim_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "clock.pgn"
            source.write_bytes(SIMPLE)
            before = sorted(path.relative_to(root) for path in root.rglob("*"))
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "analyze-chess-clock-pgn",
                        str(source),
                        "--source-id",
                        "clock-cli-fixture",
                    ]
                )
            self.assertEqual(0, code, stderr.getvalue())
            self.assertEqual("", stderr.getvalue())
            after = sorted(path.relative_to(root) for path in root.rglob("*"))
            self.assertEqual(before, after)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(
                "read-only-source-neutral-clock-evidence", payload["mode"]
            )
            self.assertEqual(0, payload["output_file_writes"])
            self.assertEqual(0, payload["claim_boundary"]["engine_processes_started"])
            self.assertEqual(0, payload["claim_boundary"]["source_network_requests"])
            self.assertFalse(
                payload["claim_boundary"]["official_source_origin_authenticated"]
            )
            self.assertFalse(payload["claim_boundary"]["outcomes_used"])
            self.assertEqual(
                "decision_start_clock",
                payload["claim_boundary"]["pressure_basis"],
            )


if __name__ == "__main__":
    unittest.main()
