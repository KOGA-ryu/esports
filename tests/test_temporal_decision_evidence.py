from __future__ import annotations

from dataclasses import fields, replace
import json
import unittest
from unittest import mock

from probability_lab.chess_notation import replay_uci_notation
from probability_lab.temporal_decision_evidence import (
    DEFAULT_TEMPORAL_DECISION_POLICY,
    DEFAULT_TEMPORAL_FEATURE_REGISTRY,
    TemporalDecisionEvidenceError,
    TemporalDecisionEvidenceSet,
    TemporalDecisionPolicy,
    TemporalFeatureRegistry,
    build_temporal_decision_evidence_from_pgn,
    render_temporal_decision_evidence_bytes,
    validate_temporal_decision_evidence_bytes,
)
from test_clock_evidence import SIMPLE, _pgn


def _game(
    *,
    round_number: int,
    white: str,
    black: str,
    movetext: str,
) -> str:
    return (
        '[Event "Temporal Fixture"]\n'
        '[Site "Fixture"]\n'
        '[Date "2026.08.22"]\n'
        f'[Round "{round_number}"]\n'
        f'[White "{white}"]\n'
        f'[Black "{black}"]\n'
        '[Result "1/2-1/2"]\n'
        '[TimeControl "300"]\n\n'
        f"{movetext}\n"
    )


def _shared_prefix_source() -> bytes:
    first = _game(
        round_number=1,
        white="Alpha",
        black="Beta",
        movetext=(
            "1. e4 {[%clk 0:04:59]} e5 {[%clk 0:04:59]} "
            "2. Nf3 {[%clk 0:04:58]} Nc6 {[%clk 0:04:58]} "
            "3. Bb5 {[%clk 0:04:57]} a6 {[%clk 0:04:57]} 1/2-1/2"
        ),
    )
    second = _game(
        round_number=2,
        white="Gamma",
        black="Delta",
        movetext=(
            "1. e4 {[%clk 0:04:59]} e5 {[%clk 0:04:59]} "
            "2. Nf3 {[%clk 0:04:58]} Nf6 {[%clk 0:04:58]} "
            "3. Nxe5 {[%clk 0:04:57]} d6 {[%clk 0:04:57]} 1/2-1/2"
        ),
    )
    return (first + "\n" + second).encode("utf-8")


def _forced_move_source() -> bytes:
    moves = tuple(
        "d2d4 h7h6 f2f3 b8a6 a2a4 g8f6 e2e3 f6e4 g1e2 g7g5 "
        "e2g1 b7b5 e1e2 h6h5 e2d3 e7e5 h2h3 a6b8 h3h4 e4c3 "
        "a4a5 b5b4 a1a3 c3b5 d4e5 c8a6 a3b3 d8e7 h4g5 e7e5 "
        "f3f4 b5c3 d3d2".split()
    )
    notation = replay_uci_notation(moves, match_id="forced-temporal-fixture")
    side_move_counts = {"white": 0, "black": 0}
    tokens: list[str] = []
    for item in notation:
        if item.mover == "white":
            tokens.append(f"{item.move_number}.")
        side_move_counts[item.mover] += 1
        remaining = 300 - side_move_counts[item.mover]
        tokens.extend(
            (
                item.san,
                f"{{[%clk 0:{remaining // 60:02d}:{remaining % 60:02d}]}}",
            )
        )
    tokens.append("1/2-1/2")
    return (
        '[Event "Forced Temporal Fixture"]\n'
        '[Site "Fixture"]\n'
        '[Date "2026.08.22"]\n'
        '[Round "1"]\n'
        '[White "Forced White"]\n'
        '[Black "Forced Black"]\n'
        '[Result "1/2-1/2"]\n'
        '[TimeControl "300"]\n\n'
        + " ".join(tokens)
        + "\n"
    ).encode("utf-8")


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _all_keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _all_keys(item)}
    return set()


class TemporalDecisionEvidenceTests(unittest.TestCase):
    def test_raw_observations_are_exact_descriptive_and_unavailable_joins_stay_typed(self) -> None:
        value = build_temporal_decision_evidence_from_pgn(
            SIMPLE,
            source_id="temporal-fixture",
        )
        mapping = value.to_mapping()
        first = value.games[0].observations[0]

        self.assertEqual(6, value.coverage.decision_count)
        self.assertEqual("e2e4", first.played_move_uci)
        self.assertEqual("e4", first.played_move_san)
        self.assertEqual("opening", first.position_phase)
        self.assertGreater(first.legal_move_count, 1)
        self.assertEqual("nonforced", first.forcedness_status)
        self.assertEqual(300_000, first.decision_start_clock_ms)
        self.assertEqual(301_900, first.clock_remaining_after_move_ms)
        self.assertEqual(100, first.elapsed_move_ms)
        self.assertEqual("not-bound", first.source_availability_status)
        self.assertEqual("not-joined", first.move_quality_availability)
        self.assertFalse(mapping["claim_boundary"]["game_outcomes_retained"])
        self.assertFalse(mapping["claim_boundary"]["production_forecast_eligible"])
        self.assertFalse(mapping["claim_boundary"]["psychological_labels_retained"])
        self.assertEqual(
            "untrusted-pgn-header-only",
            mapping["claim_boundary"]["game_url_authority"],
        )
        self.assertEqual(0, mapping["claim_boundary"]["engine_processes_started"])
        self.assertEqual(0, mapping["claim_boundary"]["network_requests"])
        self.assertNotIn("result", _all_keys(mapping))
        self.assertNotIn("outcome", _all_keys(mapping))
        self.assertIn("source_acquisition_clock_not_bound", value.coverage.blockers)
        self.assertIn("game_url_source_authentication_not_bound", value.coverage.blockers)
        self.assertIn("player_relative_time_model_not_fitted", value.coverage.blockers)

    def test_outcome_permutation_cannot_change_observations_or_coverage(self) -> None:
        first = build_temporal_decision_evidence_from_pgn(
            SIMPLE,
            source_id="fixed-outcome-blind-source",
        )
        changed_source = SIMPLE.replace(b"1/2-1/2", b"1-0")
        second = build_temporal_decision_evidence_from_pgn(
            changed_source,
            source_id="fixed-outcome-blind-source",
        )

        self.assertEqual(first.games, second.games)
        self.assertEqual(first.coverage, second.coverage)
        self.assertNotEqual(first.evidence_id, second.evidence_id)
        self.assertNotEqual(
            first.source_clock_batch.source_content_sha256,
            second.source_clock_batch.source_content_sha256,
        )

    def test_missing_clocks_remain_missing_and_never_become_zero(self) -> None:
        source = _pgn(
            "1. e4 {[%clk 0:00:09]} e5 {[%clk 0:00:09]} "
            "2. Nf3 Nc6 {[%clk 0:00:08]} 3. Bb5 a6 1/2-1/2",
            time_control="10",
        )
        value = build_temporal_decision_evidence_from_pgn(source)
        third = value.games[0].observations[2]
        fifth = value.games[0].observations[4]

        self.assertEqual("missing_clock_annotation", third.elapsed_status)
        self.assertIsNone(third.elapsed_move_ms)
        self.assertIsNone(fifth.clock_remaining_after_move_ms)
        self.assertGreater(value.coverage.elapsed_missing_count, 0)
        self.assertLess(
            value.coverage.complete_clock_triplet_count,
            value.coverage.decision_count,
        )

    def test_forcedness_is_exact_legal_move_count_not_an_engine_label(self) -> None:
        source = _forced_move_source()
        value = build_temporal_decision_evidence_from_pgn(source)
        last = value.games[0].observations[-1]

        self.assertEqual(1, last.legal_move_count)
        self.assertEqual("forced-single-legal-move", last.forcedness_status)
        self.assertEqual(
            1,
            dict(value.coverage.forcedness_counts)["forced-single-legal-move"],
        )

    def test_exact_replay_state_cache_reuses_shared_prefix_computation(self) -> None:
        source = _shared_prefix_source()
        first = build_temporal_decision_evidence_from_pgn(
            source,
            source_id="shared-prefix-temporal",
        )
        second = build_temporal_decision_evidence_from_pgn(
            source,
            source_id="shared-prefix-temporal",
        )

        self.assertEqual(first.evidence_id, second.evidence_id)
        self.assertEqual(first.games, second.games)
        self.assertEqual(12, first.coverage.decision_count)
        self.assertEqual(4, first.coverage.replay_state_cache_hit_count)
        self.assertEqual(8, first.coverage.unique_replay_state_count)

    def test_registry_and_policy_bind_every_raw_feature_choice(self) -> None:
        names = tuple(
            item.feature_name for item in DEFAULT_TEMPORAL_FEATURE_REGISTRY.definitions
        )
        self.assertEqual(tuple(sorted(names)), names)
        self.assertEqual(8, len(names))
        self.assertTrue(
            all(not item.uses_game_outcome for item in DEFAULT_TEMPORAL_FEATURE_REGISTRY.definitions)
        )
        self.assertEqual(
            DEFAULT_TEMPORAL_FEATURE_REGISTRY.registry_id,
            DEFAULT_TEMPORAL_DECISION_POLICY.feature_registry_id,
        )
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "registry identity"):
            build_temporal_decision_evidence_from_pgn(
                SIMPLE,
                policy=replace(
                    DEFAULT_TEMPORAL_DECISION_POLICY,
                    feature_registry_id="chess-temporal-feature-registry-v1:" + "0" * 64,
                ),
            )
        alternate_registry = TemporalFeatureRegistry(
            definitions=DEFAULT_TEMPORAL_FEATURE_REGISTRY.definitions[:-1]
        )
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "exact supported"):
            build_temporal_decision_evidence_from_pgn(
                SIMPLE,
                feature_registry=alternate_registry,
                policy=replace(
                    DEFAULT_TEMPORAL_DECISION_POLICY,
                    feature_registry_id=alternate_registry.registry_id,
                ),
            )

    def test_policy_bounds_fail_before_temporal_derivation(self) -> None:
        policy = replace(DEFAULT_TEMPORAL_DECISION_POLICY, maximum_total_plies=5)
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "plies exceed"):
            build_temporal_decision_evidence_from_pgn(SIMPLE, policy=policy)
        for field_name, invalid in (
            ("maximum_games", True),
            ("maximum_total_plies", 1),
            ("forcedness_rule", "caller-choice"),
        ):
            with self.subTest(field_name=field_name):
                with self.assertRaises(TemporalDecisionEvidenceError):
                    replace(DEFAULT_TEMPORAL_DECISION_POLICY, **{field_name: invalid})

    def test_direct_fact_and_coverage_forgery_cannot_cross_public_boundary(self) -> None:
        value = build_temporal_decision_evidence_from_pgn(SIMPLE)
        game = value.games[0]
        forged_observation = replace(game.observations[0], played_move_san="d4")
        forged_game = replace(
            game,
            observations=(forged_observation, *game.observations[1:]),
        )
        forged = replace(value, games=(forged_game,))
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "retained-source replay"):
            forged.to_mapping()
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "retained-source replay"):
            render_temporal_decision_evidence_bytes(forged)

        forged_coverage = replace(
            value.coverage,
            largest_player_decision_share_ppm=499_999,
        )
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "retained-source replay"):
            replace(value, coverage=forged_coverage).to_mapping()

    def test_object_new_bypass_cannot_emit_policy_registry_or_evidence_claims(self) -> None:
        value = build_temporal_decision_evidence_from_pgn(SIMPLE)
        forged = object.__new__(TemporalDecisionEvidenceSet)
        for item in fields(TemporalDecisionEvidenceSet):
            object.__setattr__(forged, item.name, getattr(value, item.name))
        object.__setattr__(forged, "games", ())
        with self.assertRaises(TemporalDecisionEvidenceError):
            forged.to_mapping()

        policy = object.__new__(TemporalDecisionPolicy)
        for item in fields(TemporalDecisionPolicy):
            object.__setattr__(
                policy,
                item.name,
                getattr(DEFAULT_TEMPORAL_DECISION_POLICY, item.name),
            )
        object.__setattr__(policy, "result_use_rule", "outcome-aware")
        with self.assertRaises(TemporalDecisionEvidenceError):
            _ = policy.policy_id

        registry = object.__new__(TemporalFeatureRegistry)
        object.__setattr__(registry, "definitions", ())
        object.__setattr__(registry, "contract_version", "chess-temporal-feature-registry-v1")
        with self.assertRaises(TemporalDecisionEvidenceError):
            registry.to_mapping()

    def test_canonical_bytes_require_exact_source_replay_and_strict_json(self) -> None:
        value = build_temporal_decision_evidence_from_pgn(SIMPLE)
        raw = render_temporal_decision_evidence_bytes(value)
        replayed = validate_temporal_decision_evidence_bytes(
            raw,
            source_raw_content=SIMPLE,
        )
        self.assertEqual(value.evidence_id, replayed.evidence_id)

        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "source replay|differ"):
            validate_temporal_decision_evidence_bytes(
                raw,
                source_raw_content=SIMPLE.replace(b"Bb5", b"Bc4"),
            )
        invalid_values = (
            b'{"x":1,"x":2}\n',
            b'{"x":1.5}\n',
            b'{"x":NaN}\n',
            ('{"x":' + "9" * 100 + '}\n').encode(),
            ("[" * 40 + "0" + "]" * 40).encode(),
        )
        for invalid in invalid_values:
            with self.subTest(invalid=invalid[:30]):
                with self.assertRaises(TemporalDecisionEvidenceError):
                    validate_temporal_decision_evidence_bytes(
                        invalid,
                        source_raw_content=SIMPLE,
                    )

        parsed = json.loads(raw)
        parsed["games"][0]["observations"][0]["played_move_san"] = "d4"
        forged_raw = (
            json.dumps(parsed, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "canonical retained-source replay"):
            validate_temporal_decision_evidence_bytes(
                forged_raw,
                source_raw_content=SIMPLE,
            )

    def test_invalid_receipts_fail_before_expensive_source_replay(self) -> None:
        value = build_temporal_decision_evidence_from_pgn(SIMPLE)
        parsed = json.loads(render_temporal_decision_evidence_bytes(value))
        parsed["source_clock_receipt"]["source_byte_count"] += 1
        forged_raw = (
            json.dumps(parsed, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()

        with mock.patch(
            "probability_lab.temporal_decision_evidence.build_clock_evidence_batch"
        ) as replay:
            with self.assertRaisesRegex(
                TemporalDecisionEvidenceError,
                "byte count differs before replay",
            ):
                validate_temporal_decision_evidence_bytes(
                    forged_raw,
                    source_raw_content=SIMPLE,
                )
        replay.assert_not_called()

    def test_claimed_game_url_remains_untrusted_and_is_source_replayed(self) -> None:
        source = SIMPLE.replace(
            b'[Site "Fixture"]',
            b'[Site "Fixture"]\n[Link "https://www.chess.com/game/live/123456789"]',
        )
        value = build_temporal_decision_evidence_from_pgn(source)
        game = value.games[0]

        self.assertEqual(
            "https://www.chess.com/game/live/123456789",
            game.claimed_game_url,
        )
        self.assertEqual("untrusted-pgn-header", game.claimed_game_url_trust_state)
        forged_game = replace(
            game,
            claimed_game_url="https://www.chess.com/game/live/987654321",
        )
        with self.assertRaisesRegex(TemporalDecisionEvidenceError, "retained-source replay"):
            replace(value, games=(forged_game,)).to_mapping()


if __name__ == "__main__":
    unittest.main()
