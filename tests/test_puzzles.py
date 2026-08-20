from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.puzzle_probability as puzzle_probability_module
from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.puzzle_probability import (
    EmpiricalPuzzleSolveModel,
    MissingAttemptOutcomesError,
    walk_forward_puzzle_calibration,
)
from probability_lab.puzzles import (
    AttemptOutcome,
    EngineEvidence,
    EvidenceReference,
    MAX_JSONL_LINE_BYTES,
    MAX_JSONL_TOTAL_BYTES,
    PuzzleAttempt,
    PuzzleCandidate,
    PuzzleStatus,
    SourceGameProvenance,
    dump_attempt_jsonl,
    dump_puzzle_jsonl,
    load_attempt_jsonl,
    load_puzzle_jsonl,
    read_puzzle_jsonl,
    write_puzzle_jsonl,
)


UTC = timezone.utc
T0 = datetime(2026, 8, 15, 20, tzinfo=UTC)
FIXTURE = Path(__file__).parent / "fixtures" / "puzzle_candidates_v1.jsonl"


def _source(index: int = 1) -> SourceGameProvenance:
    return SourceGameProvenance(
        provider="local-fixture",
        game_id=f"game-{index}",
        source_ply=index,
        acquisition_id="fixture-acquisition-v1",
        acquisition_sha256=f"{index:064x}",
        acquired_at_utc=T0,
        game_played_at_utc=T0 - timedelta(days=1),
        source_url=f"https://example.test/games/{index}",
        metadata={"white": "Example White", "black": "Example Black"},
    )


def _engine(index: int = 1) -> EngineEvidence:
    return EngineEvidence(
        run_id=f"engine-run-{index}",
        engine_name="Stockfish Fixture",
        engine_binary_sha256="a" * 64,
        adapter_version="fixture-adapter-v1",
        source_position_index=index,
        analysis_parameters={"nodes": "10000", "threads": "1"},
    )


def _record(
    index: int = 1,
    *,
    status: PuzzleStatus = PuzzleStatus.ENGINE_VALIDATED,
    themes: tuple[str, ...] = ("fork",),
    solution_plies: int = 3,
) -> PuzzleCandidate:
    moves = ("e2e4", "e7e5", "g1f3", "b8c6")[:solution_plies]
    validation = (
        EvidenceReference(
            "engine_replay",
            f"validation-{index}",
            {"contract": "fixed-node"},
        ),
    )
    return PuzzleCandidate(
        status=status,
        source_game=_source(index),
        fen=f"8/8/8/3k4/8/4K3/8/8 w - - 0 {index}",
        side_to_move="white",
        solution_uci=moves,
        themes=themes,
        theme_evidence={
            theme: (
                EvidenceReference("extractor_rule", f"theme-{theme}-{index}"),
            )
            for theme in themes
        },
        engine_evidence=_engine(index),
        validation_evidence=(
            validation if status is PuzzleStatus.ENGINE_VALIDATED else ()
        ),
        difficulty_features={
            "solution_plies": float(solution_plies),
            "eval_gain_cp": float(100 + index),
        },
    )


def _attempt(
    record: PuzzleCandidate,
    index: int,
    *,
    solved: bool,
    solver_id: str = "local-solver",
    started_minutes: int | None = None,
    observed_minutes: int | None = None,
) -> PuzzleAttempt:
    started = T0 + timedelta(
        minutes=index * 10 if started_minutes is None else started_minutes
    )
    observed = T0 + timedelta(
        minutes=index * 10 + 2 if observed_minutes is None else observed_minutes
    )
    return PuzzleAttempt(
        puzzle_id=record.puzzle_id,
        puzzle_record_id=record.record_id,
        solver_id=solver_id,
        session_id=f"session-{index}",
        started_at_utc=started,
        observed_at_utc=observed,
        outcome=AttemptOutcome.SOLVED if solved else AttemptOutcome.FAILED,
        duration_milliseconds=30_000,
        wrong_move_count=0 if solved else 1,
        hints_used=0,
        solution_revealed=False,
        metadata={"interface": "fixture"},
    )


class PuzzleInterchangeTests(unittest.TestCase):
    def test_candidate_and_validation_share_dedupe_identity_but_not_record_identity(self) -> None:
        candidate = _record(status=PuzzleStatus.CANDIDATE)
        validated = _record(status=PuzzleStatus.ENGINE_VALIDATED)
        self.assertEqual(candidate.puzzle_id, validated.puzzle_id)
        self.assertNotEqual(candidate.record_id, validated.record_id)

        stream = io.StringIO()
        self.assertEqual(2, dump_puzzle_jsonl((validated, candidate, candidate), stream))
        loaded = load_puzzle_jsonl(io.StringIO(stream.getvalue()))
        self.assertEqual(2, len(loaded))
        self.assertEqual(
            {PuzzleStatus.CANDIDATE, PuzzleStatus.ENGINE_VALIDATED},
            {item.status for item in loaded},
        )

    def test_tampering_schema_and_domain_mismatches_fail_closed(self) -> None:
        record = _record()
        tampered = record.to_mapping()
        tampered["difficulty_features"] = {
            "eval_gain_cp": 999.0,
            "solution_plies": 3.0,
        }
        with self.assertRaisesRegex(DomainValidationError, "record_id"):
            PuzzleCandidate.from_mapping(tampered)

        wrong_schema = record.to_mapping()
        wrong_schema["schema"] = "future/v2"
        with self.assertRaisesRegex(DomainValidationError, "unsupported puzzle schema"):
            PuzzleCandidate.from_mapping(wrong_schema)

        with self.assertRaisesRegex(DomainValidationError, "active color"):
            replace(record, side_to_move="black")
        with self.assertRaisesRegex(DomainValidationError, "human label"):
            replace(
                record,
                difficulty_features={"solution_plies": 3.0, "difficulty": 9.0},
            )
        with self.assertRaisesRegex(DomainValidationError, "JSON number"):
            replace(
                record,
                difficulty_features={"solution_plies": "3", "eval_gain_cp": 101},
            )
        with self.assertRaisesRegex(DomainValidationError, "JSON number"):
            replace(
                record,
                difficulty_features={"solution_plies": 3, "eval_gain_cp": True},
            )
        with self.assertRaisesRegex(DomainValidationError, "validation_evidence"):
            replace(record, validation_evidence=())
        normalized = replace(
            record,
            fen="  8/8/8/3k4/8/4K3/8/8   w - - 00 01 ",
        )
        self.assertEqual(record.puzzle_id, normalized.puzzle_id)

        different_fullmove = replace(
            record, fen="8/8/8/3k4/8/4K3/8/8 w - - 0 99"
        )
        self.assertEqual(record.puzzle_id, different_fullmove.puzzle_id)
        self.assertNotEqual(record.record_id, different_fullmove.record_id)
        different_halfmove = replace(
            record, fen="8/8/8/3k4/8/4K3/8/8 w - - 1 99"
        )
        self.assertNotEqual(record.puzzle_id, different_halfmove.puzzle_id)

    def test_source_urls_are_strictly_query_free(self) -> None:
        record = _record()
        rejected = (
            "https://example.test/game?Authorization=secret",
            "https://example.test/game?access_token=secret",
            "https://example.test/game?X-Amz-Signature=secret",
            "https://example.test/game?api-key=secret",
            "https://example.test/game?sig=secret",
            "https://example.test/game?utm_source=innocuous",
            "https://example.test/game?",
            "https://example.test/game#details",
            "https://example.test/game#",
            "https://user@example.test/game",
        )
        for source_url in rejected:
            with self.subTest(source_url=source_url):
                with self.assertRaisesRegex(DomainValidationError, "query-free"):
                    replace(
                        record,
                        source_game=replace(record.source_game, source_url=source_url),
                    )

        encoded_delimiter = replace(
            record.source_game,
            source_url="https://example.test/game%3Farchived",
        )
        self.assertEqual(
            "https://example.test/game%3Farchived", encoded_delimiter.source_url
        )

    def test_attempt_jsonl_requires_a_real_observed_outcome(self) -> None:
        record = _record()
        solved = _attempt(record, 1, solved=True)
        stream = io.StringIO()
        self.assertEqual(1, dump_attempt_jsonl((solved, solved), stream))
        self.assertEqual((solved,), load_attempt_jsonl(io.StringIO(stream.getvalue())))

        revealed = solved.to_mapping()
        revealed["solution_revealed"] = True
        revealed["attempt_id"] = solved.attempt_id
        with self.assertRaisesRegex(DomainValidationError, "revealed solution"):
            PuzzleAttempt.from_mapping(revealed)

        no_outcome = json.loads(stream.getvalue())
        del no_outcome["outcome"]
        with self.assertRaisesRegex(DomainValidationError, "missing fields"):
            load_attempt_jsonl(io.StringIO(json.dumps(no_outcome) + "\n"))

    def test_duplicate_json_keys_are_rejected_recursively(self) -> None:
        record = _record()
        puzzle_json = json.dumps(record.to_mapping(), separators=(",", ":"))
        duplicate_status = puzzle_json.replace(
            '"status":"engine_validated"',
            '"status":"candidate","status":"engine_validated"',
            1,
        )
        with self.assertRaisesRegex(DomainValidationError, "duplicate JSON key 'status'"):
            load_puzzle_jsonl(io.StringIO(duplicate_status + "\n"))

        attempt = _attempt(record, 1, solved=True)
        attempt_json = json.dumps(attempt.to_mapping(), separators=(",", ":"))
        duplicate_outcome = attempt_json.replace(
            '"outcome":"solved"',
            '"outcome":"failed","outcome":"solved"',
            1,
        )
        with self.assertRaisesRegex(DomainValidationError, "duplicate JSON key 'outcome'"):
            load_attempt_jsonl(io.StringIO(duplicate_outcome + "\n"))

        nested_duplicate = attempt_json.replace(
            '"metadata":{"interface":"fixture"}',
            '"metadata":{"interface":"fixture","interface":"duplicate"}',
            1,
        )
        with self.assertRaisesRegex(
            DomainValidationError, "duplicate JSON key 'interface'"
        ):
            load_attempt_jsonl(io.StringIO(nested_duplicate + "\n"))

    def test_conflicting_versions_of_one_logical_attempt_are_rejected(self) -> None:
        record = _record()
        solved = _attempt(record, 1, solved=True)
        failed = replace(
            solved,
            outcome=AttemptOutcome.FAILED,
            wrong_move_count=1,
        )
        self.assertEqual(solved.logical_attempt_id, failed.logical_attempt_id)
        self.assertNotEqual(solved.attempt_id, failed.attempt_id)
        with self.assertRaisesRegex(DomainValidationError, "logical puzzle attempt"):
            dump_attempt_jsonl((solved, failed), io.StringIO())
        payload = "\n".join(
            json.dumps(item.to_mapping(), separators=(",", ":"))
            for item in (solved, failed)
        )
        with self.assertRaisesRegex(DomainValidationError, "logical puzzle attempt"):
            load_attempt_jsonl(io.StringIO(payload + "\n"))

    def test_jsonl_line_bound_is_enforced_for_text_and_path_inputs(self) -> None:
        oversized = "x" * (MAX_JSONL_LINE_BYTES + 1)
        with self.assertRaisesRegex(DomainValidationError, "too large"):
            load_puzzle_jsonl(io.StringIO(oversized))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "oversized.jsonl"
            path.write_bytes(oversized.encode("ascii"))
            with self.assertRaisesRegex(DomainValidationError, "too large"):
                read_puzzle_jsonl(path)

    def test_jsonl_aggregate_bound_is_enforced_for_text_and_path_inputs(self) -> None:
        stream = io.StringIO()
        dump_puzzle_jsonl((_record(),), stream)
        record_line = stream.getvalue()
        exact_payload = record_line * 2
        exact_bytes = len(exact_payload.encode("utf-8"))
        self.assertLess(exact_bytes, MAX_JSONL_TOTAL_BYTES)

        with patch("probability_lab.puzzles.MAX_JSONL_TOTAL_BYTES", exact_bytes):
            self.assertEqual(
                1, len(load_puzzle_jsonl(io.StringIO(exact_payload)))
            )
            with self.assertRaisesRegex(DomainValidationError, "aggregate byte limit"):
                load_puzzle_jsonl(io.StringIO(exact_payload + " "))

            with tempfile.TemporaryDirectory() as temporary:
                exact_path = Path(temporary) / "exact.jsonl"
                exact_path.write_bytes(exact_payload.encode("utf-8"))
                self.assertEqual(1, len(read_puzzle_jsonl(exact_path)))
                exact_path.write_bytes((exact_payload + " ").encode("utf-8"))
                with self.assertRaisesRegex(
                    DomainValidationError, "aggregate byte limit"
                ):
                    read_puzzle_jsonl(exact_path)

    def test_deep_array_and_object_json_fail_as_safe_domain_errors(self) -> None:
        # CPython 3.13's decoder is iterative at ordinary depths; this remains
        # below the 1 MiB line contract while exceeding its protected C stack.
        depth = 170_000
        payloads = {
            "array": (
                '{"record_type":"puzzle_candidate","payload":'
                + "[" * depth
                + "0"
                + "]" * depth
                + "}"
            ),
            "object": (
                '{"record_type":"puzzle_candidate","payload":'
                + '{"x":' * depth
                + "0"
                + "}" * depth
                + "}"
            ),
        }
        for shape, payload in payloads.items():
            with self.subTest(shape=shape):
                self.assertLess(len(payload.encode("utf-8")), MAX_JSONL_LINE_BYTES)
                with self.assertRaisesRegex(
                    DomainValidationError, "safe JSON nesting depth"
                ):
                    load_puzzle_jsonl(io.StringIO(payload + "\n"))

    def test_integer_conversion_value_error_remains_a_strict_json_error(self) -> None:
        digit_limit = sys.get_int_max_str_digits()
        if digit_limit == 0:
            self.skipTest("Python integer string conversion limit is disabled")
        payload = (
            '{"record_type":"puzzle_candidate","payload":'
            + "9" * (digit_limit + 1)
            + "}"
        )
        with self.assertRaisesRegex(DomainValidationError, "not strict JSON"):
            load_puzzle_jsonl(io.StringIO(payload + "\n"))

    def test_example_fixture_has_candidate_and_validated_versions(self) -> None:
        records = read_puzzle_jsonl(FIXTURE)
        self.assertEqual(2, len(records))
        self.assertEqual(1, len({record.puzzle_id for record in records}))
        self.assertEqual(
            {PuzzleStatus.CANDIDATE, PuzzleStatus.ENGINE_VALIDATED},
            {record.status for record in records},
        )
        with tempfile.TemporaryDirectory() as temporary:
            exported = Path(temporary) / "puzzles.jsonl"
            self.assertEqual(2, write_puzzle_jsonl(exported, reversed(records)))
            self.assertEqual(records, read_puzzle_jsonl(exported))


class PuzzleProbabilityTests(unittest.TestCase):
    def test_model_refuses_to_train_without_this_solvers_observed_attempts(self) -> None:
        record = _record()
        with self.assertRaises(MissingAttemptOutcomesError):
            EmpiricalPuzzleSolveModel.fit(
                (record,), (), solver_id="local-solver"
            )
        other = _attempt(record, 1, solved=True, solver_id="someone-else")
        with self.assertRaises(MissingAttemptOutcomesError):
            EmpiricalPuzzleSolveModel.fit(
                (record,), (other,), solver_id="local-solver"
            )

    def test_model_uses_recorded_neighbor_outcomes_once_and_is_deterministic(self) -> None:
        first = _record(1, themes=("fork",), solution_plies=3)
        second = _record(2, themes=("fork",), solution_plies=3)
        third = _record(3, themes=("mate",), solution_plies=2)
        target = _record(4, themes=("fork",), solution_plies=4)
        attempts = (
            _attempt(first, 1, solved=True),
            _attempt(second, 2, solved=False),
            _attempt(third, 3, solved=True),
        )
        records = (first, second, third, target)
        model = EmpiricalPuzzleSolveModel.fit(
            records, attempts, solver_id="local-solver", prior_strength=2.0
        )
        estimate = model.predict(target)
        # Global Beta(1,1) mean is 3/5. Two fork attempts are 1/2 and shrink
        # toward that global estimate with strength two: (1 + 2*0.6) / 4.
        self.assertAlmostEqual(0.55, estimate.solve_probability)
        self.assertEqual(3, estimate.training_attempt_count)
        self.assertEqual(2, estimate.matching_attempt_count)
        self.assertEqual(("theme:fork",), estimate.shared_feature_tokens)
        self.assertEqual(
            model.model_id,
            EmpiricalPuzzleSolveModel.fit(
                reversed(records),
                reversed(attempts),
                solver_id="local-solver",
                prior_strength=2.0,
            ).model_id,
        )

    def test_candidate_attempts_cannot_train_the_model(self) -> None:
        candidate = _record(status=PuzzleStatus.CANDIDATE)
        attempt = _attempt(candidate, 1, solved=True)
        with self.assertRaisesRegex(DomainValidationError, "engine_validated"):
            EmpiricalPuzzleSolveModel.fit(
                (candidate,), (attempt,), solver_id="local-solver"
            )

    def test_conflicting_logical_attempt_outcomes_cannot_both_train(self) -> None:
        record = _record()
        solved = _attempt(record, 1, solved=True)
        failed = replace(
            solved,
            outcome=AttemptOutcome.FAILED,
            wrong_move_count=1,
        )
        with self.assertRaisesRegex(DomainValidationError, "logical puzzle attempt"):
            EmpiricalPuzzleSolveModel.fit(
                (record,), (solved, failed), solver_id="local-solver"
            )

    def test_walk_forward_calibration_excludes_unobserved_overlapping_attempts(self) -> None:
        records = tuple(_record(index) for index in range(1, 5))
        attempts = (
            _attempt(
                records[0],
                1,
                solved=True,
                started_minutes=0,
                observed_minutes=10,
            ),
            _attempt(
                records[1],
                2,
                solved=False,
                started_minutes=5,
                observed_minutes=6,
            ),
            _attempt(
                records[2],
                3,
                solved=True,
                started_minutes=7,
                observed_minutes=8,
            ),
            _attempt(
                records[3],
                4,
                solved=True,
                started_minutes=9,
                observed_minutes=11,
            ),
        )
        report = walk_forward_puzzle_calibration(
            records,
            attempts,
            solver_id="local-solver",
            prior_strength=2.0,
            bin_count=5,
        )
        self.assertEqual(4, report.input_attempt_count)
        self.assertEqual(2, report.skipped_without_prior_outcomes)
        self.assertEqual(2, report.evaluated_attempt_count)
        self.assertEqual(
            [1, 2],
            [item.training_attempt_count for item in report.evaluations],
        )
        self.assertEqual(5, len(report.calibration_bins))
        self.assertIsNotNone(report.mean_brier_score)
        self.assertIsNotNone(report.mean_log_loss)
        with self.assertRaisesRegex(DomainValidationError, "prior_strength"):
            walk_forward_puzzle_calibration(
                records,
                attempts,
                solver_id="local-solver",
                prior_strength=float("nan"),
            )

    def test_incremental_walk_forward_matches_naive_model_outputs_exactly(self) -> None:
        records = (
            _record(1, themes=("fork", "pin"), solution_plies=3),
            _record(2, themes=("fork",), solution_plies=2),
            _record(3, themes=("mate",), solution_plies=3),
            _record(4, themes=(), solution_plies=4),
            _record(5, themes=("pin",), solution_plies=2),
        )
        attempts = (
            _attempt(
                records[0], 1, solved=True, started_minutes=0, observed_minutes=10
            ),
            _attempt(
                records[1], 2, solved=False, started_minutes=5, observed_minutes=6
            ),
            _attempt(
                records[2], 3, solved=True, started_minutes=7, observed_minutes=8
            ),
            _attempt(
                records[3], 4, solved=False, started_minutes=9, observed_minutes=11
            ),
            _attempt(
                records[4], 5, solved=True, started_minutes=12, observed_minutes=13
            ),
        )
        prior_strength = 2.5
        report = walk_forward_puzzle_calibration(
            reversed(records),
            reversed(attempts),
            solver_id="local-solver",
            prior_strength=prior_strength,
        )

        by_record_id = {record.record_id: record for record in records}
        ordered = sorted(
            attempts,
            key=lambda attempt: (
                attempt.started_at_utc,
                attempt.observed_at_utc,
                attempt.attempt_id,
            ),
        )
        expected = []
        for target in ordered:
            eligible = tuple(
                attempt
                for attempt in ordered
                if attempt.observed_at_utc < target.started_at_utc
            )
            if not eligible:
                continue
            model = EmpiricalPuzzleSolveModel.fit(
                records,
                eligible,
                solver_id="local-solver",
                prior_strength=prior_strength,
            )
            estimate = model.predict(by_record_id[target.puzzle_record_id])
            expected.append(
                (
                    semantic_id(
                        "puzzle-calibration-v1",
                        {
                            "attempt_id": target.attempt_id,
                            "model_id": model.model_id,
                            "probability": format(
                                estimate.solve_probability, ".17g"
                            ),
                        },
                    ),
                    target.attempt_id,
                    estimate.solve_probability,
                    estimate.training_attempt_count,
                    estimate.matching_attempt_count,
                )
            )

        self.assertEqual(
            expected,
            [
                (
                    item.evaluation_id,
                    item.attempt_id,
                    item.solve_probability,
                    item.training_attempt_count,
                    item.matching_attempt_count,
                )
                for item in report.evaluations
            ],
        )

    def test_walk_forward_does_not_refit_or_rescan_training_features(self) -> None:
        record = _record()
        attempt_count = 256
        attempts = tuple(
            _attempt(record, index, solved=index % 2 == 0)
            for index in range(1, attempt_count + 1)
        )
        original_feature_tokens = puzzle_probability_module._feature_tokens
        with patch.object(
            EmpiricalPuzzleSolveModel,
            "fit",
            side_effect=AssertionError("walk-forward must not refit each prefix"),
        ), patch.object(
            puzzle_probability_module,
            "_feature_tokens",
            wraps=original_feature_tokens,
        ) as feature_tokens:
            report = walk_forward_puzzle_calibration(
                (record,), attempts, solver_id="local-solver"
            )

        self.assertEqual(attempt_count - 1, report.evaluated_attempt_count)
        self.assertLessEqual(feature_tokens.call_count, attempt_count * 2)


if __name__ == "__main__":
    unittest.main()
