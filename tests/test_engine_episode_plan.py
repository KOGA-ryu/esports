from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.engine_event_plan as event_plan_module
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.cli import main
from probability_lab.engine_episode_plan import (
    EngineEpisodePlan,
    EngineEpisodePlanError,
    EngineEpisodePolicy,
    build_engine_episode_plan,
    render_engine_episode_plan_bytes,
    validate_engine_episode_plan_bytes,
)
from probability_lab.engine_event_plan import (
    EngineOpeningPrefixIndex,
    build_engine_event_plan,
)
from probability_lab.engine_screen_store import (
    read_engine_screen_evidence_set,
    record_engine_screen_batch,
)
from probability_lab.engine_screening import (
    EngineScreenEngineContract,
    EngineScreenEvidenceSet,
    EngineScreenExecutionPolicy,
    EngineScreeningError,
    EngineScreenWorkPlan,
    build_engine_screen_evidence_set,
    build_engine_screen_work_plan,
    execute_engine_screen_batch,
    select_engine_screen_batch,
)
from probability_lab.opening_classification import load_lichess_opening_tsv
from probability_lab.stockfish import EngineIdentity, PositionEvaluation, UciGame
from probability_lab.tactical_pgn import load_tactical_pgn, parse_tactical_pgn


PGN_FIXTURE = Path(__file__).parent / "fixtures" / "tactical_games.pgn"


def _opening_index() -> EngineOpeningPrefixIndex:
    moves = ("e2e4", "e7e5", "g1f3", "b8c6")
    epd = replay_uci_positions(moves, match_id="episode-opening")[-1].position_key
    raw = (
        "eco\tname\tpgn\tuci\tepd\n"
        f"C50\tOpen Game\t1. e4 e5\t{' '.join(moves)}\t{epd}\n"
    ).encode("utf-8")
    book = load_lichess_opening_tsv(
        raw,
        corpus_version="test-episode-opening-v1",
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        corpus_name="test/episode-opening",
    )
    return EngineOpeningPrefixIndex.from_opening_book(book)


def _games() -> tuple[UciGame, ...]:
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


def _work(
    *,
    games: tuple[UciGame, ...] | None = None,
    batch_size: int = 2,
) -> EngineScreenWorkPlan:
    event_plan = build_engine_event_plan(
        games or _games(), opening_index=_opening_index()
    )
    return build_engine_screen_work_plan(
        event_plan,
        execution_policy=EngineScreenExecutionPolicy(
            request_batch_size=batch_size
        ),
    )


def _wdl_for_ply(ply: int) -> tuple[int, int, int]:
    if ply == 4:
        return (950, 0, 50)
    if ply == 5:
        return (600, 0, 400)
    return (500, 0, 500)


class _Evaluator:
    def __init__(
        self,
        work_plan: EngineScreenWorkPlan,
        *,
        binary_sha256: str = "a" * 64,
    ) -> None:
        self._contract = EngineScreenEngineContract.from_identity(
            EngineIdentity(
                name="Stockfish Episode Fake",
                author="Tests",
                binary_sha256=binary_sha256,
                resolved_path="/private/fake-stockfish",
            ),
            node_limit=(
                work_plan._event_plan.policy.screen_search_nodes_per_position
            ),
            execution_policy=work_plan.execution_policy,
        )

    @property
    def contract(self) -> EngineScreenEngineContract:
        return self._contract

    def evaluate(self, request) -> PositionEvaluation:
        wdl = _wdl_for_ply(request.ply)
        return PositionEvaluation(
            match_id=request.representative_game_id,
            position_index=request.ply,
            fen=request.fen,
            side_to_move=request.side_to_move,
            score_kind="cp",
            centipawns_white=0,
            mate_for_white=None,
            numeric_white=0,
            wdl_white=wdl,
            best_move_uci="a2a3",
            depth=7,
            selective_depth=9,
            nodes=request.node_limit,
            pv_uci="a2a3 a7a6",
        )


def _results(
    work_plan: EngineScreenWorkPlan,
    *,
    binary_sha256: str = "a" * 64,
) -> tuple:
    evaluator = _Evaluator(work_plan, binary_sha256=binary_sha256)
    batch_size = work_plan.execution_policy.request_batch_size
    count = math.ceil(len(work_plan.requests) / batch_size)
    return tuple(
        execute_engine_screen_batch(
            select_engine_screen_batch(work_plan, batch_index=index),
            evaluator,
        )
        for index in range(count)
    )


class EngineEpisodePlanTests(unittest.TestCase):
    def test_complete_plan_coalesces_shared_episode_and_deduplicates_deep_work(
        self,
    ) -> None:
        work = _work(batch_size=2)
        evidence = build_engine_screen_evidence_set(_results(work))
        plan = build_engine_episode_plan(evidence)
        mapping = plan.to_mapping()

        self.assertEqual(3, plan.coverage.qualifying_swing_count)
        self.assertEqual(2, plan.coverage.episode_count)
        self.assertEqual(2, plan.coverage.selected_episode_count)
        self.assertEqual(1, plan.coverage.selected_unique_transition_count)
        self.assertEqual(2, plan.coverage.deep_request_count)
        self.assertEqual(2, plan.coverage.shared_lineage_deep_searches_avoided)
        self.assertEqual((), plan.coverage.blockers)
        self.assertEqual(
            ["root_multipv_alternatives", "root_played_move"],
            [item.request_kind for item in plan.deep_requests],
        )
        self.assertEqual(3, plan.deep_requests[0].multi_pv)
        self.assertEqual((), plan.deep_requests[0].search_moves)
        self.assertEqual(
            (plan.deep_requests[1].played_move_uci,),
            plan.deep_requests[1].search_moves,
        )
        self.assertEqual(
            2, len(plan.deep_requests[0].episode_ids)
        )
        self.assertTrue(mapping["claim_boundary"]["outcome_blind"])
        self.assertFalse(mapping["claim_boundary"]["final_results_used"])
        self.assertFalse(mapping["claim_boundary"]["deep_analysis_performed"])
        self.assertFalse(mapping["claim_boundary"]["deep_execution_authorized"])
        self.assertNotIn("/private/fake-stockfish", json.dumps(mapping))

    def test_result_order_is_deterministic_and_incomplete_evidence_blocks_selection(
        self,
    ) -> None:
        work = _work(batch_size=2)
        results = _results(work)
        first = build_engine_episode_plan(
            build_engine_screen_evidence_set(results)
        )
        reversed_plan = build_engine_episode_plan(
            build_engine_screen_evidence_set(reversed(results))
        )
        self.assertEqual(first.plan_id, reversed_plan.plan_id)
        self.assertEqual(first.deep_requests, reversed_plan.deep_requests)

        partial = build_engine_episode_plan(
            build_engine_screen_evidence_set((results[0],))
        )
        self.assertEqual(("screening_incomplete",), partial.coverage.blockers)
        self.assertGreater(partial.coverage.missing_screen_request_count, 0)
        self.assertEqual((), partial.episodes)
        self.assertEqual((), partial.selected_episode_ids)
        self.assertEqual((), partial.deep_requests)

    def test_policy_is_content_addressed_and_threshold_is_not_a_hidden_cli_choice(
        self,
    ) -> None:
        evidence = build_engine_screen_evidence_set(_results(_work()))
        default = build_engine_episode_plan(evidence)
        strict_policy = EngineEpisodePolicy(
            minimum_wdl_loss_millionths=500_000
        )
        strict = build_engine_episode_plan(evidence, policy=strict_policy)
        self.assertNotEqual(default.policy.policy_id, strict.policy.policy_id)
        self.assertNotEqual(default.plan_id, strict.plan_id)
        self.assertEqual(0, strict.coverage.qualifying_swing_count)
        self.assertEqual(0, strict.coverage.deep_request_count)
        self.assertEqual((), strict.coverage.blockers)

        capped = build_engine_episode_plan(
            evidence,
            policy=EngineEpisodePolicy(
                max_selected_episodes=1,
                max_deep_transitions=1,
            ),
        )
        self.assertEqual(1, capped.coverage.selected_episode_count)
        self.assertEqual(2, capped.coverage.deep_request_count)
        self.assertEqual(1, capped.coverage.excluded_by_episode_cap)

    def test_outcome_permutation_does_not_change_plan_identity_or_selection(
        self,
    ) -> None:
        raw = PGN_FIXTURE.read_bytes()
        first_source = parse_tactical_pgn(
            raw,
            source_id="outcome-blind-fixture",
            resolved_path="/fixture/first.pgn",
            max_games=100,
        )
        changed_source = parse_tactical_pgn(
            raw.replace(b"1-0", b"0-1"),
            source_id="outcome-blind-fixture",
            resolved_path="/fixture/changed.pgn",
            max_games=100,
        )
        self.assertNotEqual(
            first_source.source_content_sha256,
            changed_source.source_content_sha256,
        )
        self.assertEqual(first_source.games, changed_source.games)
        first_work = _work(games=first_source.games)
        changed_work = _work(games=changed_source.games)
        first = build_engine_episode_plan(
            build_engine_screen_evidence_set(_results(first_work))
        )
        changed = build_engine_episode_plan(
            build_engine_screen_evidence_set(_results(changed_work))
        )
        self.assertEqual(first.plan_id, changed.plan_id)
        self.assertEqual(
            first.selected_episode_ids, changed.selected_episode_ids
        )
        self.assertEqual(first.deep_requests, changed.deep_requests)

    def test_terminal_child_is_mechanical_not_missing_screen_evidence(self) -> None:
        game = UciGame(
            "fools-mate",
            "white",
            "black",
            ("f2f3", "e7e5", "g2g4", "d8h4"),
        )
        work = _work(games=(game,), batch_size=32)
        terminal = work._event_plan.nodes[-1]
        self.assertEqual("checkmate", terminal.terminal_kind)
        self.assertNotIn(
            terminal.node_id, {item.node_id for item in work.requests}
        )
        plan = build_engine_episode_plan(
            build_engine_screen_evidence_set(_results(work))
        )
        self.assertEqual(0, plan.coverage.missing_screen_request_count)
        self.assertEqual(0, plan.coverage.incomplete_transition_count)
        self.assertEqual((), plan.coverage.blockers)

    def test_public_mapping_render_and_bytes_fail_closed_on_forgery(self) -> None:
        evidence = build_engine_screen_evidence_set(_results(_work()))
        forged_evidence = object.__new__(EngineScreenEvidenceSet)
        with self.assertRaises(EngineScreeningError):
            EngineScreenEvidenceSet.to_mapping(forged_evidence)
        with self.assertRaises(EngineScreeningError):
            replace(
                evidence,
                observations=tuple(reversed(evidence.observations)),
            )
        plan = build_engine_episode_plan(evidence)
        raw = render_engine_episode_plan_bytes(plan)
        self.assertEqual(plan, validate_engine_episode_plan_bytes(
            raw, evidence_set=evidence
        ))

        replaced_plan = replace(
            plan,
            selected_episode_ids=tuple(reversed(plan.selected_episode_ids)),
        )
        with self.assertRaisesRegex(
            EngineEpisodePlanError, "complete source replay"
        ):
            replaced_plan.to_mapping()

        forged = object.__new__(EngineEpisodePlan)
        with self.assertRaises(EngineEpisodePlanError):
            EngineEpisodePlan.to_mapping(forged)

        huge = raw.replace(
            b'"deep_request_count":2',
            b'"deep_request_count":' + b"9" * 5_000,
            1,
        )
        with self.assertRaisesRegex(EngineEpisodePlanError, "malformed"):
            validate_engine_episode_plan_bytes(huge, evidence_set=evidence)

        other_policy = EngineEpisodePolicy(
            minimum_wdl_loss_millionths=200_000
        )
        with self.assertRaisesRegex(
            EngineEpisodePlanError, "complete source replay"
        ):
            validate_engine_episode_plan_bytes(
                raw, evidence_set=evidence, policy=other_policy
            )

    def test_store_replays_exact_evidence_and_requires_contract_selection(self) -> None:
        work = _work(batch_size=2)
        first_results = _results(work)
        second_results = _results(work, binary_sha256="b" * 64)
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary).resolve() / "screen.sqlite3"
            for result in first_results:
                record_engine_screen_batch(store, result)
            first = read_engine_screen_evidence_set(store, work)
            self.assertEqual(len(work.requests), len(first.observations))

            for result in second_results:
                record_engine_screen_batch(store, result)
            with self.assertRaisesRegex(
                EngineScreeningError, "multiple runs"
            ):
                read_engine_screen_evidence_set(store, work)
            selected = read_engine_screen_evidence_set(
                store,
                work,
                engine_contract_id=first_results[0].engine_contract.contract_id,
            )
            self.assertEqual(first.evidence_set_id, selected.evidence_set_id)

    def test_cli_is_read_only_path_private_and_starts_no_engine(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            pgn = root / "games.pgn"
            pgn.write_bytes(PGN_FIXTURE.read_bytes())
            source = load_tactical_pgn(
                pgn,
                source_id="episode-cli-fixture",
                max_games=100,
                game_offset=0,
            )
            event_plan = build_engine_event_plan(
                source.games, opening_index=_opening_index()
            )
            work = build_engine_screen_work_plan(event_plan)
            store = root / "screen.sqlite3"
            for result in _results(work):
                record_engine_screen_batch(store, result)
            before_bytes = store.read_bytes()
            before_stat = store.stat()
            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index",
                return_value=_opening_index(),
            ), patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=event_plan_module._derive_plan,
            ) as derive_plan, patch(
                "probability_lab.stockfish.subprocess.Popen"
            ) as process, redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-stockfish-deep-requests-pgn",
                        str(pgn),
                        "--source-id",
                        "episode-cli-fixture",
                        "--screen-store",
                        str(store),
                    ]
                )
            self.assertEqual(0, code, stderr.getvalue())
            self.assertEqual(1, derive_plan.call_count)
            process.assert_not_called()
            output = json.loads(stdout.getvalue())
            self.assertEqual(
                "dry-run-local-pgn-stockfish-deep-request-plan",
                output["mode"],
            )
            self.assertEqual(0, output["engine_processes"])
            self.assertEqual(0, output["writes_performed"])
            self.assertEqual(0, output["network_requests"])
            self.assertTrue(output["store"]["read_only"])
            self.assertFalse(output["store"]["path_published"])
            self.assertNotIn(str(root), json.dumps(output))
            self.assertEqual(before_bytes, store.read_bytes())
            after_stat = store.stat()
            self.assertEqual(before_stat.st_size, after_stat.st_size)
            self.assertEqual(before_stat.st_mtime_ns, after_stat.st_mtime_ns)

            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.load_bundled_engine_opening_prefix_index"
            ) as opening, redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "plan-stockfish-deep-requests-pgn",
                        str(pgn),
                        "--screen-store",
                        "relative.sqlite3",
                    ]
                )
            self.assertEqual(2, code)
            self.assertEqual("", stdout.getvalue())
            self.assertIn("absolute", stderr.getvalue())
            opening.assert_not_called()


if __name__ == "__main__":
    unittest.main()
