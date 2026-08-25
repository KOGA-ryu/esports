from __future__ import annotations

from copy import deepcopy
import unittest

from probability_lab.chess_notation import replay_uci_notation
from probability_lab.game_review_explanation import (
    GAME_REVIEW_EXPLANATION_VERSION,
    GameReviewExplanationError,
    build_game_review_explanations_from_report_mapping,
)
from tests.test_game_review import (
    ASSESSMENT_ID,
    BEST_OBSERVATION_ID,
    OCCURRENCE_ID,
    _move,
    _report,
    _seal,
)


def _line_report(
    mainline: tuple[str, ...],
    *,
    selected_ply: int,
    best_line: tuple[str, ...],
    played_line: tuple[str, ...],
    status: str = "confirmed_severe_error",
) -> dict[str, object]:
    report = _report()
    notation = replay_uci_notation(mainline, match_id="explanation-fixture")
    moves = []
    for item in notation:
        moves.append(
            _move(
                item.ply,
                san=item.san,
                uci=item.uci,
                mover=item.mover,
                player="Alice" if item.mover == "white" else "Bob",
                phase="opening",
                before_fen=item.before_fen,
                after_fen=item.after_fen,
                elapsed_ms=item.ply * 1_000,
                selected=item.ply == selected_ply,
            )
        )
    selected_move = moves[selected_ply - 1]
    report["presentation_context"]["moves"] = moves
    report["presentation_context"]["opening"][
        "deepest_exact_match_position_index"
    ] = selected_ply - 1
    report["presentation_context"]["opening"][
        "first_ply_after_deepest_exact_match"
    ] = selected_ply
    report["audit"]["selected_occurrence_count"] = 1
    report["audit"]["unselected_mainline_move_count"] = len(moves) - 1
    moment = report["selected_moments"][0]
    moment["source_move"] = deepcopy(selected_move)
    moment["assessment"].update(
        {
            "assessment_id": ASSESSMENT_ID,
            "best_move_uci": best_line[0],
            "best_observation_id": BEST_OBSERVATION_ID,
            "played_move_uci": played_line[0],
            "ply": selected_ply,
            "status": status,
        }
    )
    moment["occurrence"].update(
        {
            "assessment_id": ASSESSMENT_ID,
            "occurrence_id": OCCURRENCE_ID,
            "played_move_uci": played_line[0],
            "ply": selected_ply,
        }
    )
    moment["engine_lines"]["alternatives"][0]["engine_observation"].update(
        {
            "observation_id": BEST_OBSERVATION_ID,
            "pv_uci": list(best_line),
        }
    )
    moment["engine_lines"]["played_move"]["engine_observation"]["pv_uci"] = list(
        played_line
    )
    return _seal(report)


def _codes(report: dict[str, object]) -> set[str]:
    explanation = build_game_review_explanations_from_report_mapping(report)
    return {fact.code for fact in explanation.moments[0].facts}


class GameReviewExplanationTests(unittest.TestCase):
    def test_preferred_checkmate_is_replayed_and_explained(self) -> None:
        report = _line_report(
            ("f2f3", "e7e5", "g2g4", "a7a6"),
            selected_ply=4,
            best_line=("d8h4",),
            played_line=("a7a6",),
        )

        value = build_game_review_explanations_from_report_mapping(report)
        mapping = value.to_mapping()

        self.assertEqual(mapping["contract_version"], GAME_REVIEW_EXPLANATION_VERSION)
        self.assertEqual(value.moments[0].headline, "The preferred move delivers checkmate.")
        self.assertIn("best_move_checkmate", _codes(report))
        self.assertFalse(mapping["claim_boundary"]["causal_or_intent_explanation"])
        self.assertEqual(
            mapping,
            build_game_review_explanations_from_report_mapping(
                dict(reversed(tuple(report.items())))
            ).to_mapping(),
        )

    def test_preferred_capture_and_material_difference_are_separate_facts(self) -> None:
        report = _line_report(
            ("e2e4", "d7d5", "g1f3"),
            selected_ply=3,
            best_line=("e4d5",),
            played_line=("g1f3",),
        )

        explanation = build_game_review_explanations_from_report_mapping(report)
        codes = {fact.code for fact in explanation.moments[0].facts}
        material = next(
            fact
            for fact in explanation.moments[0].facts
            if fact.code == "retained_line_material_advantage"
        )

        self.assertIn("best_move_capture", codes)
        self.assertEqual(dict(material.values)["material_point_difference"], 1)
        self.assertEqual(
            explanation.moments[0].headline,
            "The preferred move captures material and keeps the stronger retained line.",
        )

    def test_quiet_preference_does_not_fabricate_a_tactical_mechanism(self) -> None:
        explanation = build_game_review_explanations_from_report_mapping(_report())
        codes = {fact.code for fact in explanation.moments[0].facts}

        self.assertEqual(explanation.moments[0].mechanical_fact_status, "not_observed")
        self.assertEqual(
            explanation.moments[0].comparison_status,
            "confirmed_under_engine_contract",
        )
        self.assertEqual(
            explanation.moments[0].headline,
            "No single mechanical cause is established by the retained lines.",
        )
        self.assertFalse(
            codes
            & {
                "best_move_capture",
                "best_move_check",
                "best_move_checkmate",
                "retained_line_material_advantage",
            }
        )

    def test_unstable_comparison_is_labeled_limited_not_explained(self) -> None:
        report = _line_report(
            ("e2e4", "d7d5", "g1f3"),
            selected_ply=3,
            best_line=("e4d5",),
            played_line=("g1f3",),
            status="ambiguous_engine_instability",
        )

        explanation = build_game_review_explanations_from_report_mapping(report)

        self.assertEqual(
            explanation.moments[0].comparison_status,
            "ambiguous_engine_stability",
        )
        self.assertEqual(explanation.moments[0].mechanical_fact_status, "observed")
        self.assertEqual(
            explanation.moments[0].headline,
            "Mechanical facts are visible, but the engine comparison is unstable.",
        )
        self.assertIn("engine_comparison_unstable", _codes(report))

    def test_opening_boundary_and_longest_move_are_context_not_causes(self) -> None:
        report = _line_report(
            ("e2e4", "d7d5", "g1f3"),
            selected_ply=3,
            best_line=("e4d5",),
            played_line=("g1f3",),
        )

        facts = build_game_review_explanations_from_report_mapping(report).moments[0].facts
        codes = {fact.code for fact in facts}

        self.assertIn("first_move_after_exact_opening_match", codes)
        self.assertIn("longest_observed_server_move", codes)
        self.assertTrue(
            all(fact.scope == "context" for fact in facts if fact.code in {
                "first_move_after_exact_opening_match",
                "longest_observed_server_move",
            })
        )

    def test_outcome_permutation_cannot_change_mechanical_explanation(self) -> None:
        report = _line_report(
            ("f2f3", "e7e5", "g2g4", "a7a6"),
            selected_ply=4,
            best_line=("d8h4",),
            played_line=("a7a6",),
        )
        changed = deepcopy(report)
        changed["presentation_context"]["game"]["result"] = "1-0"
        changed["presentation_context"]["outcome_audit"]["result"] = "1-0"
        _seal(changed)

        original = build_game_review_explanations_from_report_mapping(report)
        permuted = build_game_review_explanations_from_report_mapping(changed)

        self.assertEqual(
            [item.to_mapping() for item in original.moments],
            [item.to_mapping() for item in permuted.moments],
        )

    def test_illegal_or_crossed_retained_line_refuses(self) -> None:
        illegal = _report()
        illegal["selected_moments"][0]["engine_lines"]["alternatives"][0][
            "engine_observation"
        ]["pv_uci"] = ["a1a8"]
        illegal["selected_moments"][0]["assessment"]["best_move_uci"] = "a1a8"
        _seal(illegal)
        crossed = _report()
        crossed["selected_moments"][0]["engine_lines"]["played_move"][
            "engine_observation"
        ]["pv_uci"] = ["g8f6"]
        _seal(crossed)

        for report in (illegal, crossed):
            with self.subTest(report=report["report_id"]):
                with self.assertRaises(GameReviewExplanationError):
                    build_game_review_explanations_from_report_mapping(report)


if __name__ == "__main__":
    unittest.main()
