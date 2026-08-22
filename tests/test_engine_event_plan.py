from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.engine_event_plan as event_plan_module
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.cli import main
from probability_lab.engine_event_plan import (
    MAX_ENGINE_PLAN_GAMES,
    MAX_ENGINE_PLAN_TOTAL_PLIES,
    EngineEventPlan,
    EngineEventPlanError,
    EngineEventPolicy,
    EngineOpeningPrefixIndex,
    build_engine_event_plan,
    load_bundled_engine_opening_prefix_index,
    render_engine_event_plan_bytes,
    validate_engine_event_plan_bytes,
    validate_engine_event_source_label,
)
from probability_lab.opening_classification import OpeningBook, load_lichess_opening_tsv
from probability_lab.stockfish import UciGame


FIXTURE = Path(__file__).parent / "fixtures" / "tactical_games.pgn"


def _opening_book():
    lines = (
        ("C60", "Ruy Lopez", ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5")),
        ("C50", "Italian Game", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4")),
    )
    rows = ["eco\tname\tpgn\tuci\tepd"]
    for eco, name, moves in lines:
        epd = replay_uci_positions(moves, match_id=f"opening-{eco}")[-1].position_key
        rows.append(f"{eco}\t{name}\t1. e4\t{' '.join(moves)}\t{epd}")
    raw = ("\n".join(rows) + "\n").encode("utf-8")
    return load_lichess_opening_tsv(
        raw,
        corpus_version="test-engine-event-book-v1",
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        corpus_name="test/engine-event-openings",
    )


def _shared_games() -> tuple[UciGame, ...]:
    return (
        UciGame(
            "game-a",
            "white-a",
            "black-a",
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"),
        ),
        UciGame(
            "game-b",
            "white-b",
            "black-b",
            ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"),
        ),
    )


class EngineEventPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.book = _opening_book()
        cls.opening_index = EngineOpeningPrefixIndex.from_opening_book(cls.book)

    def test_policy_bounds_and_future_deep_budget_are_explicit(self) -> None:
        policy = EngineEventPolicy()
        self.assertEqual(1_000, policy.screen_search_nodes_per_position)
        self.assertEqual(50_000, policy.deep_search_nodes_per_position)
        self.assertEqual(3, policy.deep_multi_pv)
        for field, invalid in (
            ("screen_search_nodes_per_position", True),
            ("screen_search_nodes_per_position", 999),
            ("deep_search_nodes_per_position", 1_000),
            ("deep_multi_pv", 9),
            ("high_choice_move_count", 1),
        ):
            with self.subTest(field=field, invalid=invalid):
                with self.assertRaises(EngineEventPlanError):
                    EngineEventPolicy(**{field: invalid})

        with self.assertRaisesRegex(EngineEventPlanError, "non-portable"):
            build_engine_event_plan(
                (UciGame("/tmp/local-path", "white", "black", ("e2e4", "e7e5")),),
                opening_book=self.book,
            )
        with self.assertRaisesRegex(EngineEventPlanError, "text bound"):
            build_engine_event_plan(
                (UciGame("game", "w" * 513, "black", ("e2e4", "e7e5")),),
                opening_book=self.book,
            )

        consumed = 0
        bounded_game = UciGame("bounded", "white", "black", ("e2e4", "e7e5"))

        def too_many_games():
            nonlocal consumed
            for _ in range(MAX_ENGINE_PLAN_GAMES + 100):
                consumed += 1
                yield bounded_game

        with self.assertRaisesRegex(EngineEventPlanError, "planning bound"):
            build_engine_event_plan(too_many_games(), opening_book=self.book)
        self.assertEqual(MAX_ENGINE_PLAN_GAMES + 1, consumed)

        over_budget_moves = ("e2e4",) * 700
        over_budget_games = tuple(
            UciGame(
                f"work-budget-{index}",
                "white",
                "black",
                over_budget_moves,
            )
            for index in range(MAX_ENGINE_PLAN_TOTAL_PLIES // 700 + 1)
        )
        with patch.object(event_plan_module, "replay_uci_positions") as replay:
            with self.assertRaisesRegex(EngineEventPlanError, "work budget"):
                build_engine_event_plan(
                    over_budget_games,
                    opening_index=self.opening_index,
                )
            replay.assert_not_called()

        for bad_source_id in (
            "/Users/private/game.pgn",
            "relative/game.pgn",
            "C:private-game.pgn",
            "..",
        ):
            with self.subTest(bad_source_id=bad_source_id):
                with self.assertRaisesRegex(
                    EngineEventPlanError, "non-portable|non-path"
                ):
                    validate_engine_event_source_label(bad_source_id)

        with self.assertRaisesRegex(EngineEventPlanError, "exactly one"):
            build_engine_event_plan(
                (bounded_game,),
                opening_book=self.book,
                opening_index=self.opening_index,
            )

    def test_exact_prefix_reuse_and_input_order_are_deterministic(self) -> None:
        first = build_engine_event_plan(_shared_games(), opening_book=self.book)
        second = build_engine_event_plan(
            reversed(_shared_games()), opening_book=self.book
        )
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.nodes, second.nodes)
        self.assertEqual(12, first.coverage.total_position_occurrences)
        self.assertEqual(7, first.coverage.unique_prefix_nodes)
        self.assertEqual(5, first.coverage.exact_prefix_searches_avoided)
        self.assertEqual(20, first.coverage.nonforced_endpoint_occurrences)
        self.assertEqual(20, first.coverage.screen_eligible_endpoint_occurrences)
        self.assertEqual(12, first.coverage.screen_game_position_occurrences)
        self.assertEqual(
            8, first.coverage.same_game_endpoint_closure_searches_avoided
        )
        self.assertEqual(5, first.coverage.cross_game_screen_searches_avoided)
        self.assertEqual(13, first.coverage.total_engine_searches_avoided)
        self.assertEqual(5, first.coverage.shared_prefix_nodes)

        shared_nc6 = next(
            item
            for item in first.nodes
            if item.ply == 4 and item.played_move_uci == "b8c6"
        )
        self.assertEqual(("game-a", "game-b"), shared_nc6.game_ids)
        self.assertEqual(("game-a", "game-b"), shared_nc6.screen_game_ids)

    def test_mechanical_tags_terminal_and_forced_moves_need_no_outcome(self) -> None:
        forced_prefix = tuple(
            "d2d4 h7h6 f2f3 b8a6 a2a4 g8f6 e2e3 f6e4 g1e2 g7g5 "
            "e2g1 b7b5 e1e2 h6h5 e2d3 e7e5 h2h3 a6b8 h3h4 e4c3 "
            "a4a5 b5b4 a1a3 c3b5 d4e5 c8a6 a3b3 d8e7 h4g5 e7e5 "
            "f3f4 b5c3 d3d2".split()
        )
        games = (
            UciGame("capture", "white", "black", ("e2e4", "d7d5", "e4d5")),
            UciGame("mate", "white-2", "black-2", ("f2f3", "e7e5", "g2g4", "d8h4")),
            UciGame("forced", "white-3", "black-3", forced_prefix),
        )
        plan = build_engine_event_plan(games, opening_book=self.book)
        tags = {
            candidate.played_move_uci: candidate.tag_kinds
            for candidate in plan.candidates
        }
        self.assertIn("capture", tags["e4d5"])
        self.assertIn("checkmate_terminal", tags["d8h4"])
        self.assertIn("gives_check", tags["d8h4"])
        forced = next(
            item
            for item in plan.candidates
            if item.ply == len(forced_prefix)
            and item.played_move_uci == "d3d2"
        )
        self.assertIn("forced_single_legal_move", forced.tag_kinds)
        terminal = next(item for item in plan.nodes if item.terminal_kind == "checkmate")
        self.assertEqual("terminal_exact", terminal.screen_status)
        self.assertEqual(0, terminal.legal_move_count)

        rendered = json.dumps(plan.to_mapping(), sort_keys=True)
        for forbidden in ('"result"', '"wdl"', '"centipawn"', '"blunder"'):
            self.assertNotIn(forbidden, rendered)
        self.assertTrue(plan.to_mapping()["claim_boundary"]["outcome_blind"])
        self.assertFalse(
            plan.to_mapping()["claim_boundary"]["blunders_identified"]
        )

        opening_exit_plan = build_engine_event_plan(
            (
                UciGame(
                    "opening-exit",
                    "white-4",
                    "black-4",
                    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"),
                ),
            ),
            opening_book=self.book,
        )
        self.assertEqual(1, opening_exit_plan.coverage.opening_exit_occurrences)
        exit_candidate = next(
            item
            for item in opening_exit_plan.candidates
            if item.played_move_uci == "a7a6"
        )
        self.assertIn("opening_exit", exit_candidate.tag_kinds)

    def test_complete_replay_rejects_broad_dto_tampering_and_object_new(self) -> None:
        plan = build_engine_event_plan(_shared_games(), opening_book=self.book)
        forged_node = replace(plan.nodes[0], fen="forged-but-nonempty")
        forged_nodes = (forged_node, *plan.nodes[1:])
        forged_plan = replace(plan, nodes=forged_nodes)
        with self.assertRaisesRegex(EngineEventPlanError, "complete retained-game replay"):
            forged_plan.to_mapping()

        wrong_graph = replace(
            plan,
            graph_id="chess-engine-prefix-graph-v1:" + "f" * 64,
        )
        with self.assertRaisesRegex(EngineEventPlanError, "graph_id"):
            wrong_graph.to_mapping()

        raw_forged = object.__new__(EngineEventPlan)
        with self.assertRaisesRegex(EngineEventPlanError, "structurally"):
            EngineEventPlan.to_mapping(raw_forged)
        with self.assertRaisesRegex(EngineEventPlanError, "structurally"):
            _ = raw_forged.plan_id
        with self.assertRaisesRegex(EngineEventPlanError, "structurally"):
            render_engine_event_plan_bytes(raw_forged)

        forged_index = object.__new__(EngineOpeningPrefixIndex)
        with self.assertRaisesRegex(EngineEventPlanError, "opening prefix index"):
            replace(plan, _opening_index=forged_index)

        with self.assertRaisesRegex(EngineEventPlanError, "structurally"):
            EngineOpeningPrefixIndex.to_mapping(forged_index)

    def test_pinned_prefix_index_replays_retained_bytes_without_full_book(self) -> None:
        pinned = load_bundled_engine_opening_prefix_index()
        mapping = pinned.to_mapping()
        self.assertEqual("pinned-bundled-content-hash", mapping["trust_state"])
        self.assertGreater(mapping["record_count"], 3_000)
        self.assertGreater(mapping["prefix_node_count"], mapping["record_count"])

        plan = build_engine_event_plan(_shared_games(), opening_index=pinned)
        self.assertTrue(
            plan.to_mapping()["claim_boundary"]["opening_source_authenticated"]
        )
        self.assertEqual(pinned.index_id, plan.opening_prefix_index_id)

        with self.assertRaisesRegex(EngineEventPlanError, "retained source bytes"):
            replace(pinned, prefix_node_ids=pinned.prefix_node_ids[:-1])

        self.assertFalse(
            build_engine_event_plan(
                _shared_games(), opening_index=self.opening_index
            ).to_mapping()["claim_boundary"]["opening_source_authenticated"]
        )

    def test_canonical_bytes_require_source_replay_and_relocation_is_private(self) -> None:
        games = _shared_games()
        plan = build_engine_event_plan(games, opening_book=self.book)
        raw = render_engine_event_plan_bytes(plan)
        validated = validate_engine_event_plan_bytes(
            raw, reversed(games), opening_book=self.book
        )
        self.assertEqual(plan.plan_id, validated.plan_id)
        self.assertNotIn(b"/Users/", raw)
        self.assertNotIn(b"resolved_path", raw)
        with self.assertRaisesRegex(EngineEventPlanError, "disagree"):
            validate_engine_event_plan_bytes(
                raw[:-2] + b"x\n", games, opening_book=self.book
            )

        with patch.object(event_plan_module, "MAX_ENGINE_PLAN_OUTPUT_BYTES", 1):
            with self.assertRaisesRegex(EngineEventPlanError, "byte bound"):
                plan.to_mapping()
            with self.assertRaisesRegex(EngineEventPlanError, "byte bound"):
                _ = plan.plan_id
            with self.assertRaisesRegex(EngineEventPlanError, "byte bound"):
                render_engine_event_plan_bytes(plan)

    def test_cli_is_no_engine_no_network_no_write_and_path_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.pgn"
            second = root / "relocated.pgn"
            first.write_bytes(FIXTURE.read_bytes())
            second.write_bytes(FIXTURE.read_bytes())

            outputs: list[dict[str, object]] = []
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=self.opening_index,
            ), patch("probability_lab.stockfish.subprocess.Popen") as process:
                for path in (first, second):
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        code = main(
                            [
                                "plan-stockfish-events-pgn",
                                str(path),
                                "--source-id",
                                "portable-fixture",
                                "--max-games",
                                "2",
                            ]
                        )
                    self.assertEqual(0, code, stderr.getvalue())
                    outputs.append(json.loads(stdout.getvalue()))

                rejected_stdout = io.StringIO()
                rejected_stderr = io.StringIO()
                with redirect_stdout(rejected_stdout), redirect_stderr(
                    rejected_stderr
                ):
                    rejected = main(
                        [
                            "plan-stockfish-events-pgn",
                            str(first),
                            "--source-id",
                            "relative/private.pgn",
                        ]
                    )
                self.assertEqual(2, rejected)
                self.assertEqual("", rejected_stdout.getvalue())
                self.assertIn("non-path", rejected_stderr.getvalue())
                process.assert_not_called()

            self.assertEqual(
                outputs[0]["plan"]["plan_id"], outputs[1]["plan"]["plan_id"]
            )
            self.assertEqual(0, outputs[0]["engine_processes"])
            self.assertEqual(0, outputs[0]["network_requests"])
            self.assertEqual(0, outputs[0]["writes_performed"])
            self.assertNotIn(str(root), json.dumps(outputs))


if __name__ == "__main__":
    unittest.main()
