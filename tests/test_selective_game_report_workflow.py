from __future__ import annotations

from dataclasses import fields, replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.engine_event_plan as event_plan_module
import probability_lab.selective_game_report_workflow as workflow_module
from analysis_integration_support import (
    create_legal_performance_run,
    opening_book_for_moves,
    tree_snapshot,
)
from probability_lab.chess_classification import legal_uci_moves, replay_uci_positions
from probability_lab.classification_evidence import (
    ClassificationEvidenceStore,
    derive_game_classification_evidence,
)
from probability_lab.clock_evidence import build_clock_evidence_batch
from probability_lab.engine_deep_execution import (
    EngineDeepEngineContract,
    EngineDeepExecutionPolicy,
    execute_engine_deep_batch,
    select_engine_deep_batch,
)
from probability_lab.engine_deep_store import record_engine_deep_batch
from probability_lab.engine_episode_plan import build_engine_episode_plan
from probability_lab.engine_event_plan import EngineOpeningPrefixIndex, build_engine_event_plan
from probability_lab.engine_screen_store import record_engine_screen_batch
from probability_lab.engine_screening import (
    EngineScreenEngineContract,
    EngineScreenExecutionPolicy,
    build_engine_screen_evidence_set,
    build_engine_screen_work_plan,
    execute_engine_screen_batch,
    select_engine_screen_batch,
)
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.performance import performance_game_fingerprint
from probability_lab.selective_game_report_workflow import (
    SelectiveGameReportWorkflowError,
    SelectiveGameReportWorkflowRequest,
    _rebuild_selective_game_analysis_report_and_bytes_from_workflow,
    rebuild_selective_game_analysis_report_from_workflow,
)
from probability_lab.selective_game_report import (
    render_selective_game_analysis_report_bytes,
)
from probability_lab.stockfish import EngineIdentity, PositionEvaluation
from probability_lab.tactical_pgn import parse_tactical_pgn
from test_game_analysis_report import _clock_pgn
from test_performance_evidence import MONTH_PGN


class _ScreenEvaluator:
    def __init__(self, work, positions, moves) -> None:
        self.positions = positions
        self.moves = moves
        self._contract = EngineScreenEngineContract.from_identity(
            EngineIdentity(
                name="Workflow Screen Fake",
                author="Tests",
                binary_sha256="e" * 64,
                resolved_path="/private/workflow-screen",
            ),
            node_limit=work._event_plan.policy.screen_search_nodes_per_position,
            execution_policy=work.execution_policy,
        )

    @property
    def contract(self):
        return self._contract

    def evaluate(self, request):
        position = self.positions[request.representative_game_id][request.ply]
        moves = self.moves[request.representative_game_id]
        played = moves[request.ply] if request.ply < len(moves) else None
        root = next(
            (move for move in legal_uci_moves(position) if move != played),
            legal_uci_moves(position)[0],
        )
        wdl = (950, 0, 50) if request.ply == 2 else (
            (100, 0, 900) if request.ply == 3 else (500, 0, 500)
        )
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
            best_move_uci=root,
            depth=7,
            selective_depth=9,
            nodes=request.node_limit,
            pv_uci=root,
        )


class _DeepEvaluator:
    def __init__(self, episode_plan, positions) -> None:
        self.positions = positions
        self._contract = EngineDeepEngineContract.from_identity(
            EngineIdentity(
                name="Workflow Deep Fake",
                author="Tests",
                binary_sha256="f" * 64,
                resolved_path="/private/workflow-deep",
            ),
            episode_policy=episode_plan.policy,
        )

    @property
    def contract(self):
        return self._contract

    def evaluate(self, request):
        position = next(item for item in self.positions if item.fen == request.root_fen)
        legal = legal_uci_moves(position)
        roots = (
            legal[: request.multi_pv]
            if request.request_kind == "root_multipv_alternatives"
            else request.search_moves
        )
        values = []
        for rank, root in enumerate(roots, start=1):
            if request.request_kind == "root_multipv_alternatives" and rank == 1:
                wdl, centipawns = (900, 0, 100), 100
            elif request.request_kind == "root_played_move":
                wdl, centipawns = (100, 0, 900), -100
            else:
                wdl, centipawns = (500, 0, 500), 0
            values.append(
                PositionEvaluation(
                    match_id=request.request_id,
                    position_index=position.position_index,
                    fen=request.root_fen,
                    side_to_move=position.side_to_move,
                    score_kind="cp",
                    centipawns_white=centipawns,
                    mate_for_white=None,
                    numeric_white=centipawns,
                    wdl_white=wdl,
                    best_move_uci=root,
                    depth=12,
                    selective_depth=15,
                    nodes=request.node_limit,
                    pv_uci=root,
                )
            )
        return tuple(values)


def _request(root: Path) -> SelectiveGameReportWorkflowRequest:
    root = root.resolve()
    performance_store = root / "performance.sqlite3"
    run_id, _engine = create_legal_performance_run(performance_store)
    persisted = read_persisted_performance_runs(performance_store, run_ids=(run_id,))[0]
    analysis = persisted.games[0]
    source = analysis.game
    book = opening_book_for_moves(source.uci_game.moves)
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=run_id,
        engine_contract=persisted.engine,
        book=book,
        derived_at_utc=persisted.recorded_at_utc,
    )
    ClassificationEvidenceStore(performance_store).record(
        classified,
        source_analysis=analysis,
        book=book,
    )

    first_record, second_record = MONTH_PGN.read_text().strip().split(
        "\n\n[Event ", 1
    )
    # The engine lane intentionally has the target as record 2, while the
    # independent clock PGN below has it as record 1.  Tactical match IDs
    # include record number, so their identities must not be equated.
    raw_pgn = ("[Event " + second_record + "\n\n" + first_record + "\n").encode()
    tactical = parse_tactical_pgn(
        raw_pgn,
        source_id=persisted.pgn_acquisition_id,
        resolved_path="workflow-fixture-pgn",
        max_games=10,
        game_offset=0,
    )
    index = EngineOpeningPrefixIndex.from_opening_book(book)
    event_plan = build_engine_event_plan(tactical.games, opening_index=index)
    screen_policy = EngineScreenExecutionPolicy(request_batch_size=64)
    work = build_engine_screen_work_plan(event_plan, execution_policy=screen_policy)
    positions_by_game = {
        game.match_id: replay_uci_positions(game.moves, match_id=game.match_id)
        for game in tactical.games
    }
    moves_by_game = {game.match_id: game.moves for game in tactical.games}
    screen_evaluator = _ScreenEvaluator(work, positions_by_game, moves_by_game)
    screen_store = root / "screen.sqlite3"
    screen_result = execute_engine_screen_batch(
        select_engine_screen_batch(work, batch_index=0), screen_evaluator
    )
    record_engine_screen_batch(screen_store, screen_result)
    episode_plan = build_engine_episode_plan(
        build_engine_screen_evidence_set((screen_result,))
    )
    deep_evaluator = _DeepEvaluator(
        episode_plan,
        tuple(item for positions in positions_by_game.values() for item in positions),
    )
    deep_store = root / "deep.sqlite3"
    deep_result = execute_engine_deep_batch(
        select_engine_deep_batch(
            episode_plan,
            batch_index=0,
            execution_policy=EngineDeepExecutionPolicy(request_batch_size=64),
        ),
        deep_evaluator,
    )
    record_engine_deep_batch(deep_store, deep_result)
    return SelectiveGameReportWorkflowRequest(
        performance_store_path=performance_store.resolve(),
        screen_store_path=screen_store.resolve(),
        deep_store_path=deep_store.resolve(),
        performance_run_id=run_id,
        source_game_id=source.source_game_id,
        classification_evidence_id=classified.evidence_id,
        screen_engine_contract_id=screen_evaluator.contract.contract_id,
        deep_engine_contract_id=deep_evaluator.contract.contract_id,
        opening_book=book,
        opening_index=index,
        engine_source_batch=tactical,
        clock_batch=build_clock_evidence_batch(_clock_pgn(source)),
        screen_execution_policy=screen_policy,
    )


class SelectiveGameReportWorkflowTests(unittest.TestCase):
    def test_rebuilds_one_report_from_exact_replayed_stores_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = _request(root)
            engine_target_id = next(
                item.tactical_match_id
                for item in request.engine_source_batch.link_claims
                if item.claimed_url == request.clock_batch._source_link_claims[0].claimed_url
            )
            self.assertNotEqual(
                engine_target_id,
                request.clock_batch._source_link_claims[0].tactical_match_id,
            )
            before = tree_snapshot(root)
            with patch("subprocess.Popen", side_effect=AssertionError("engine")), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ):
                report = rebuild_selective_game_analysis_report_from_workflow(request)
            after = tree_snapshot(root)
        self.assertEqual(before, after)
        self.assertTrue(
            report.report_id.startswith("chess-selective-game-analysis-report-v2:")
        )

    def test_same_call_workflow_does_not_repeat_intermediate_event_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _request(Path(directory))
            original = event_plan_module._derive_plan
            with patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=original,
            ) as derive:
                rebuild_selective_game_analysis_report_from_workflow(request)

        # One initial build plus one complete immediate report boundary.  The
        # private same-call presentation object cannot emit a claim by itself.
        # The screen/store/episode/deep/interpretation chain is same-call work
        # and must use the already-replayed typed values instead of nesting the
        # complete event-plan validator at every intermediate stage.
        self.assertEqual(2, derive.call_count)

    def test_private_same_call_bytes_equal_public_fail_closed_render(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _request(Path(directory))
            report, same_call = (
                _rebuild_selective_game_analysis_report_and_bytes_from_workflow(
                    request
                )
            )

        self.assertEqual(
            render_selective_game_analysis_report_bytes(report),
            same_call,
        )

    def test_rejects_mismatched_engine_run_and_cross_lineage_pins(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _request(Path(directory))
            forged_contract = request.screen_engine_contract_id[:-1] + "0"
            if forged_contract == request.screen_engine_contract_id:
                forged_contract = request.screen_engine_contract_id[:-1] + "1"
            with self.assertRaises(SelectiveGameReportWorkflowError):
                rebuild_selective_game_analysis_report_from_workflow(
                    SelectiveGameReportWorkflowRequest(
                        performance_store_path=request.performance_store_path,
                        screen_store_path=request.screen_store_path,
                        deep_store_path=request.deep_store_path,
                        performance_run_id=request.performance_run_id,
                        source_game_id=request.source_game_id,
                        classification_evidence_id=request.classification_evidence_id,
                        screen_engine_contract_id=forged_contract,
                        deep_engine_contract_id=request.deep_engine_contract_id,
                        opening_book=request.opening_book,
                        opening_index=request.opening_index,
                        engine_source_batch=request.engine_source_batch,
                        clock_batch=request.clock_batch,
                        screen_execution_policy=request.screen_execution_policy,
                    )
                )

    def test_public_request_is_structural_and_object_new_cannot_bypass_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _request(root)
            self.assertFalse(hasattr(request, "to_mapping"))
            self.assertFalse(hasattr(request, "workflow_id"))

            forged = object.__new__(SelectiveGameReportWorkflowRequest)
            for item in fields(SelectiveGameReportWorkflowRequest):
                object.__setattr__(forged, item.name, getattr(request, item.name))
            object.__setattr__(
                forged, "performance_store_path", root / "nonexistent.sqlite3"
            )
            with self.assertRaises(SelectiveGameReportWorkflowError):
                rebuild_selective_game_analysis_report_from_workflow(forged)

            forged_batch = object.__new__(type(request.engine_source_batch))
            forged_source = replace(request, engine_source_batch=forged_batch)
            with self.assertRaises(SelectiveGameReportWorkflowError):
                rebuild_selective_game_analysis_report_from_workflow(forged_source)

            mutated_raw = request.engine_source_batch.raw_content.replace(
                b'[White "opponent-two"]',
                b'[White "opponent-evil"]',
                1,
            )
            self.assertNotEqual(
                request.engine_source_batch.raw_content, mutated_raw
            )
            raw_forgery = replace(
                request.engine_source_batch,
                raw_content=mutated_raw,
                source_byte_length=len(mutated_raw),
                source_content_sha256=hashlib.sha256(mutated_raw).hexdigest(),
            )
            with self.assertRaises(SelectiveGameReportWorkflowError):
                rebuild_selective_game_analysis_report_from_workflow(
                    replace(request, engine_source_batch=raw_forgery)
                )
            with self.assertRaisesRegex(
                SelectiveGameReportWorkflowError, "exactly one pinned source game"
            ):
                rebuild_selective_game_analysis_report_from_workflow(
                    SelectiveGameReportWorkflowRequest(
                        performance_store_path=request.performance_store_path,
                        screen_store_path=request.screen_store_path,
                        deep_store_path=request.deep_store_path,
                        performance_run_id=request.performance_run_id,
                        source_game_id="absent-source-game",
                        classification_evidence_id=request.classification_evidence_id,
                        screen_engine_contract_id=request.screen_engine_contract_id,
                        deep_engine_contract_id=request.deep_engine_contract_id,
                        opening_book=request.opening_book,
                        opening_index=request.opening_index,
                        engine_source_batch=request.engine_source_batch,
                        clock_batch=request.clock_batch,
                        screen_execution_policy=request.screen_execution_policy,
                    )
                )

    def test_outcome_permutation_cannot_reach_selection_or_change_its_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _request(Path(directory).resolve())
            original = rebuild_selective_game_analysis_report_from_workflow(request)
            persisted = read_persisted_performance_runs(
                request.performance_store_path,
                run_ids=(request.performance_run_id,),
            )[0]
            source = original.presentation_context.source_game
            classified = original.presentation_context.classification_evidence
            replacement_result = "1-0" if source.result != "1-0" else "0-1"
            changed_source = replace(source, result=replacement_result)
            changed_classified = replace(
                classified,
                result=replacement_result,
                source_game_fingerprint=performance_game_fingerprint(changed_source),
            )
            changed_engine_raw = request.engine_source_batch.raw_content.replace(
                source.result.encode("ascii"),
                replacement_result.encode("ascii"),
            )
            changed_engine = parse_tactical_pgn(
                changed_engine_raw,
                source_id=request.engine_source_batch.source_id,
                resolved_path="relocated-outcome-permutation-engine.pgn",
                max_games=request.engine_source_batch.selected_game_count,
                game_offset=request.engine_source_batch.game_offset,
            )
            changed_clock_raw = request.clock_batch.raw_source_content.replace(
                source.result.encode("ascii"),
                replacement_result.encode("ascii"),
            )
            changed_clock = build_clock_evidence_batch(
                changed_clock_raw,
                source_id=request.clock_batch.source_id,
                policy=request.clock_policy,
                max_games=request.clock_batch.selected_game_count,
                game_offset=request.clock_batch.game_offset,
            )
            changed_request = replace(
                request,
                engine_source_batch=changed_engine,
                clock_batch=changed_clock,
            )

            selection_rebuilt: list[bool] = []
            original_interpret = (
                workflow_module._derive_engine_deep_interpretation_after_replay
            )

            def build_interpretation(*args, **kwargs):
                value = original_interpret(*args, **kwargs)
                selection_rebuilt.append(True)
                return value

            def replay_changed_source(_request):
                self.assertTrue(selection_rebuilt)
                return persisted, changed_source

            with patch.object(
                workflow_module,
                "_derive_engine_deep_interpretation_after_replay",
                side_effect=build_interpretation,
            ), patch.object(
                workflow_module,
                "_replay_source_game",
                side_effect=replay_changed_source,
            ), patch.object(
                workflow_module,
                "read_classification_evidence",
                return_value=changed_classified,
            ):
                changed = rebuild_selective_game_analysis_report_from_workflow(
                    changed_request
                )

        original_mapping = original.to_mapping()
        changed_mapping = changed.to_mapping()
        self.assertEqual(
            original_mapping["selection_receipt_id"],
            changed_mapping["selection_receipt_id"],
        )
        self.assertEqual(
            original_mapping["presentation_context"]["selection"][
                "selected_occurrences"
            ],
            changed_mapping["presentation_context"]["selection"][
                "selected_occurrences"
            ],
        )
        self.assertNotEqual(original.report_id, changed.report_id)


if __name__ == "__main__":
    unittest.main()
