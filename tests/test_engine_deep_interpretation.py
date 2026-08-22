from __future__ import annotations

from dataclasses import replace
import json
import unittest

from probability_lab.canonical import semantic_id
from probability_lab.engine_deep_execution import (
    ENGINE_DEEP_LINE_OBSERVATION_VERSION,
    EngineDeepEvidenceSet,
    EngineDeepLineObservation,
    build_engine_deep_evidence_set,
)
from probability_lab.engine_deep_interpretation import (
    EngineDecisionStatus,
    EngineDeepInterpretation,
    EngineDeepInterpretationCoverage,
    EngineDeepInterpretationError,
    build_engine_deep_interpretation,
    render_engine_deep_interpretation_bytes,
    validate_engine_deep_interpretation,
    validate_engine_deep_interpretation_bytes,
)
from probability_lab.move_vocabulary import MoveSeverity
from probability_lab.stockfish import MATE_NUMERIC_CP
from tests.test_engine_deep_execution import _deep_result, _episode_plan


def _base_evidence():
    plan = _episode_plan()
    result = _deep_result(plan)
    return build_engine_deep_evidence_set((result,))


def _line(line: EngineDeepLineObservation, **updates: object) -> EngineDeepLineObservation:
    content = line._content_mapping()
    content.update(updates)
    if "root_move_uci" in updates:
        pv = tuple(content["pv_uci"])
        content["pv_uci"] = (content["root_move_uci"], *pv[1:])
    return EngineDeepLineObservation(
        observation_id=semantic_id(ENGINE_DEEP_LINE_OBSERVATION_VERSION, content),
        plan_id=content["plan_id"], request_id=content["request_id"],
        request_kind=content["request_kind"], transition_id=content["transition_id"],
        root_node_id=content["root_node_id"], engine_contract_id=content["engine_contract_id"],
        line_rank=content["line_rank"], fen=content["fen"], side_to_move=content["side_to_move"],
        score_kind=content["score_kind"], centipawns_white=content["centipawns_white"],
        mate_for_white=content["mate_for_white"], numeric_white=content["numeric_white"],
        wdl_white=tuple(content["wdl_white"]), root_move_uci=content["root_move_uci"],
        depth=content["depth"], selective_depth=content["selective_depth"], nodes=content["nodes"],
        pv_uci=tuple(content["pv_uci"]),
    )


def _with_lines(evidence, replacements: dict[tuple[str, int], dict[str, object]]):
    lines = tuple(
        _line(line, **replacements[(line.request_id, line.line_rank)])
        if (line.request_id, line.line_rank) in replacements else line
        for line in evidence.observations
    )
    return EngineDeepEvidenceSet(evidence.episode_plan, evidence.engine_contract, lines)


class EngineDeepInterpretationTests(unittest.TestCase):
    def test_complete_pair_confirms_severe_and_preserves_shared_occurrences(self):
        evidence = _base_evidence()
        alt, played = evidence.episode_plan.deep_requests
        changed = _with_lines(evidence, {
            (alt.request_id, 1): {"wdl_white": (100, 0, 900)},
            (played.request_id, 1): {"wdl_white": (900, 0, 100)},
        })
        value = build_engine_deep_interpretation(changed)
        assessment = value.assessments[0]
        self.assertEqual(EngineDecisionStatus.CONFIRMED_SEVERE_ERROR, assessment.status)
        self.assertEqual(MoveSeverity.SEVERE, assessment.severity)
        self.assertEqual(800_000, assessment.wdl_loss_millionths)
        self.assertEqual(800_000, assessment.signed_expectation_delta_millionths)
        self.assertEqual(1, value.coverage.confirmed_severe_transition_count)
        self.assertEqual(2, value.coverage.occurrence_count)
        self.assertEqual(2, len({item.game_id for item in value.occurrences}))
        self.assertTrue(all(item.ply == assessment.ply for item in value.occurrences))
        self.assertTrue(all(item.phase == assessment.phase for item in value.occurrences))

    def test_missing_played_request_is_explicit_incomplete(self):
        evidence = _base_evidence()
        alternative = evidence.episode_plan.deep_requests[0]
        partial = EngineDeepEvidenceSet(
            evidence.episode_plan, evidence.engine_contract,
            tuple(line for line in evidence.observations if line.request_id == alternative.request_id),
        )
        value = build_engine_deep_interpretation(partial)
        self.assertEqual(EngineDecisionStatus.INCOMPLETE_DEEP_EVIDENCE, value.assessments[0].status)
        self.assertEqual(1, value.coverage.incomplete_transition_count)

        played = evidence.episode_plan.deep_requests[1]
        inverse_partial = EngineDeepEvidenceSet(
            evidence.episode_plan,
            evidence.engine_contract,
            tuple(
                line
                for line in evidence.observations
                if line.request_id == played.request_id
            ),
        )
        inverse = build_engine_deep_interpretation(inverse_partial).assessments[0]
        self.assertEqual(
            EngineDecisionStatus.INCOMPLETE_DEEP_EVIDENCE, inverse.status
        )
        self.assertEqual((), inverse.alternative_observation_ids)
        self.assertIsNotNone(inverse.played_observation_id)

    def test_constrained_unrestricted_disagreement_is_ambiguous(self):
        evidence = _base_evidence()
        alt, played = evidence.episode_plan.deep_requests
        changed = _with_lines(evidence, {
            (alt.request_id, 3): {"root_move_uci": played.played_move_uci, "wdl_white": (700, 0, 300)},
            (played.request_id, 1): {"wdl_white": (300, 0, 700)},
        })
        value = build_engine_deep_interpretation(changed)
        self.assertEqual(
            "exact_duplicate_mismatch", value.assessments[0].pair_stability
        )
        self.assertEqual(
            EngineDecisionStatus.AMBIGUOUS_ENGINE_INSTABILITY,
            value.assessments[0].status,
        )

    def test_played_better_than_unrestricted_best_is_ambiguous(self):
        evidence = _base_evidence()
        alt, played = evidence.episode_plan.deep_requests
        changed = _with_lines(evidence, {
            (alt.request_id, 1): {"wdl_white": (900, 0, 100)},
            (played.request_id, 1): {"wdl_white": (100, 0, 900)},
        })
        value = build_engine_deep_interpretation(changed)
        self.assertEqual(EngineDecisionStatus.AMBIGUOUS_ENGINE_INSTABILITY, value.assessments[0].status)
        self.assertIsNone(value.assessments[0].wdl_loss_millionths)
        self.assertEqual(-800_000, value.assessments[0].signed_expectation_delta_millionths)
        self.assertEqual(100_000, value.assessments[0].best_expectation_millionths)

    def test_mate_is_categorical_not_a_centipawn_loss(self):
        evidence = _base_evidence()
        alt, played = evidence.episode_plan.deep_requests
        changed = _with_lines(evidence, {
            (alt.request_id, 1): {
                "score_kind": "mate", "centipawns_white": None,
                "mate_for_white": -2, "numeric_white": -(MATE_NUMERIC_CP - 20),
            },
        })
        assessment = build_engine_deep_interpretation(changed).assessments[0]
        self.assertEqual(
            "best_forces_mate_played_not_forced_mate",
            assessment.mate_comparison,
        )
        self.assertEqual(
            EngineDecisionStatus.CATEGORICAL_MATE_COMPARISON,
            assessment.status,
        )
        self.assertEqual(MoveSeverity.SEVERE, assessment.severity)
        self.assertIsNone(assessment.wdl_loss_millionths)
        self.assertEqual("non_centipawn", assessment.centipawn_comparison_status)

        allows_mate = _with_lines(evidence, {
            (played.request_id, 1): {
                "score_kind": "mate", "centipawns_white": None,
                "mate_for_white": 2, "numeric_white": MATE_NUMERIC_CP - 20,
            },
        })
        assessment = build_engine_deep_interpretation(allows_mate).assessments[0]
        self.assertEqual(
            "played_allows_forced_mate_against_mover",
            assessment.mate_comparison,
        )
        self.assertEqual(MoveSeverity.SEVERE, assessment.severity)

        retained_slower = _with_lines(evidence, {
            (alt.request_id, 1): {
                "score_kind": "mate", "centipawns_white": None,
                "mate_for_white": -2, "numeric_white": -(MATE_NUMERIC_CP - 20),
            },
            (played.request_id, 1): {
                "score_kind": "mate", "centipawns_white": None,
                "mate_for_white": -5, "numeric_white": -(MATE_NUMERIC_CP - 50),
            },
        })
        assessment = build_engine_deep_interpretation(retained_slower).assessments[0]
        self.assertEqual("retained_forced_mate_slower", assessment.mate_comparison)
        self.assertEqual(
            EngineDecisionStatus.CATEGORICAL_MATE_COMPARISON,
            assessment.status,
        )
        self.assertIsNone(assessment.severity)

    def test_representable_severity_boundaries_and_rank_one_match(self):
        evidence = _base_evidence()
        alt, played = evidence.episode_plan.deep_requests
        cases = (
            (0, EngineDecisionStatus.BELOW_CONFIRMATION_THRESHOLD, MoveSeverity.NONE),
            (24_500, EngineDecisionStatus.BELOW_CONFIRMATION_THRESHOLD, MoveSeverity.NONE),
            (25_000, EngineDecisionStatus.CONFIRMED_MISSED_OPPORTUNITY, MoveSeverity.INACCURACY),
            (49_500, EngineDecisionStatus.CONFIRMED_MISSED_OPPORTUNITY, MoveSeverity.INACCURACY),
            (50_000, EngineDecisionStatus.CONFIRMED_MISSED_OPPORTUNITY, MoveSeverity.MISTAKE),
            (99_500, EngineDecisionStatus.CONFIRMED_MISSED_OPPORTUNITY, MoveSeverity.MISTAKE),
            (100_000, EngineDecisionStatus.CONFIRMED_SEVERE_ERROR, MoveSeverity.SEVERE),
        )
        for loss, expected_status, expected_severity in cases:
            played_expectation = 500_000 - loss
            black_wins = played_expectation // 1_000
            draws = int(played_expectation % 1_000 == 500)
            changed = _with_lines(
                evidence,
                {
                    (alt.request_id, 1): {"wdl_white": (500, 0, 500)},
                    (played.request_id, 1): {
                        "wdl_white": (
                            1000 - black_wins - draws,
                            draws,
                            black_wins,
                        )
                    },
                },
            )
            assessment = build_engine_deep_interpretation(changed).assessments[0]
            with self.subTest(loss=loss):
                self.assertEqual(expected_status, assessment.status)
                self.assertEqual(expected_severity, assessment.severity)
                self.assertEqual(loss, assessment.wdl_loss_millionths)

        matched = _with_lines(
            evidence,
            {
                (alt.request_id, 1): {
                    "root_move_uci": played.played_move_uci,
                },
            },
        )
        assessment = build_engine_deep_interpretation(matched).assessments[0]
        self.assertEqual(
            EngineDecisionStatus.PLAYED_MOVE_MATCHES_BEST,
            assessment.status,
        )
        self.assertEqual("exact_duplicate_match", assessment.pair_stability)

    def test_public_payload_exposes_policy_lines_and_honest_claim_boundary(self):
        value = build_engine_deep_interpretation(_base_evidence())
        mapping = value.to_mapping()
        vocabulary = mapping["policy"]["vocabulary"]
        self.assertEqual(25_000, vocabulary["inaccuracy_loss_millionths"])
        self.assertEqual(100_000, vocabulary["severe_loss_millionths"])
        self.assertEqual(
            "exact-score-mate-wdl-v1",
            mapping["policy"]["duplicate_line_stability_rule"],
        )
        self.assertEqual(
            len(value._evidence_set.observations), len(mapping["line_catalog"])
        )
        best_id = value.assessments[0].alternative_observation_ids[0]
        self.assertEqual(best_id, value.resolve_line(best_id).observation_id)
        self.assertTrue(mapping["line_catalog"][0]["pv_uci"])
        claims = mapping["claim_boundary"]
        self.assertTrue(claims["selected_candidate_coverage_only"])
        self.assertFalse(claims["complete_game_error_coverage_claimed"])
        self.assertFalse(claims["engine_origin_independently_authenticated"])
        self.assertFalse(claims["store_presence_claimed"])

    def test_order_outcome_independence_and_black_expectation_formula(self):
        plan = _episode_plan()
        first_batch = _deep_result(plan, batch_size=1, batch_index=0)
        second_batch = _deep_result(plan, batch_size=1, batch_index=1)
        evidence = build_engine_deep_evidence_set((first_batch, second_batch))
        reversed_evidence = build_engine_deep_evidence_set((second_batch, first_batch))
        first = build_engine_deep_interpretation(evidence)
        # Canonical source order fixes identity despite resumable batch order.
        second = build_engine_deep_interpretation(reversed_evidence)
        self.assertEqual(first.interpretation_id, second.interpretation_id)
        # Engine evidence contains no result fields, so outcomes cannot enter this
        # adapter through its source contract.
        # The mover formula is symmetric: for Black, white losses are Black wins.
        line = evidence.observations[0]
        black_line = _line(line, wdl_white=(100, 200, 700))
        from probability_lab.engine_deep_interpretation import _expectation_millionths
        self.assertEqual(800_000, _expectation_millionths(black_line, "black"))

    def test_bytes_and_forged_dtos_fail_closed(self):
        value = build_engine_deep_interpretation(_base_evidence())
        raw = render_engine_deep_interpretation_bytes(value)
        self.assertEqual(value, validate_engine_deep_interpretation_bytes(raw, evidence_set=value._evidence_set))
        bad = json.loads(raw)
        bad["coverage"]["occurrence_count"] += 1
        with self.assertRaises(EngineDeepInterpretationError):
            validate_engine_deep_interpretation_bytes(
                (json.dumps(bad, sort_keys=True) + "\n").encode(), evidence_set=value._evidence_set
            )
        huge_integer = raw.replace(
            b'"occurrence_count":2',
            b'"occurrence_count":' + b"9" * 5_000,
            1,
        )
        with self.assertRaisesRegex(EngineDeepInterpretationError, "malformed"):
            validate_engine_deep_interpretation_bytes(
                huge_integer, evidence_set=value._evidence_set
            )
        for malformed in (
            b"[" * 2_000 + b"0" + b"]" * 2_000,
            b'"not-an-object"',
            b"\xff",
        ):
            with self.subTest(malformed=malformed[:20]), self.assertRaises(
                EngineDeepInterpretationError
            ):
                validate_engine_deep_interpretation_bytes(
                    malformed, evidence_set=value._evidence_set
                )
        wrong_coverage = EngineDeepInterpretationCoverage(
            planned_transition_count=1,
            assessed_transition_count=1,
            incomplete_transition_count=0,
            ambiguous_transition_count=0,
            matched_best_transition_count=0,
            below_threshold_transition_count=1,
            confirmed_missed_opportunity_transition_count=0,
            confirmed_severe_transition_count=0,
            categorical_mate_transition_count=0,
            categorical_mate_severe_count=0,
            occurrence_count=0,
        )
        forged = object.__new__(EngineDeepInterpretation)
        for name in ("evidence_set_id", "plan_id", "policy", "assessments", "occurrences", "coverage", "_evidence_set"):
            object.__setattr__(forged, name, getattr(value, name))
        object.__setattr__(forged, "coverage", wrong_coverage)
        with self.assertRaises(EngineDeepInterpretationError):
            validate_engine_deep_interpretation(forged)
        with self.assertRaises(EngineDeepInterpretationError):
            validate_engine_deep_interpretation(
                replace(value, coverage=wrong_coverage)
            )
        with self.assertRaises(EngineDeepInterpretationError):
            EngineDeepInterpretationCoverage(
                planned_transition_count=10**100,
                assessed_transition_count=1,
                incomplete_transition_count=0,
                ambiguous_transition_count=0,
                matched_best_transition_count=0,
                below_threshold_transition_count=1,
                confirmed_missed_opportunity_transition_count=0,
                confirmed_severe_transition_count=0,
                categorical_mate_transition_count=0,
                categorical_mate_severe_count=0,
                occurrence_count=0,
            )


if __name__ == "__main__":
    unittest.main()
