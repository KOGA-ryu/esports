from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
import tempfile
import unittest

from analysis_integration_support import opening_book_for_moves
from probability_lab.chess_classification import legal_uci_moves, replay_uci_positions
from probability_lab.clock_evidence import build_clock_evidence_batch, load_clock_evidence_batch
from probability_lab.engine_deep_execution import (
    EngineDeepEngineContract,
    EngineDeepExecutionPolicy,
    build_engine_deep_evidence_set,
    execute_engine_deep_batch,
    select_engine_deep_batch,
)
from probability_lab.engine_deep_interpretation import build_engine_deep_interpretation
from probability_lab.engine_episode_plan import build_engine_episode_plan
from probability_lab.engine_event_plan import EngineOpeningPrefixIndex, build_engine_event_plan
from probability_lab.engine_screening import (
    EngineScreenEngineContract,
    EngineScreenExecutionPolicy,
    build_engine_screen_evidence_set,
    build_engine_screen_work_plan,
    execute_engine_screen_batch,
    select_engine_screen_batch,
)
from probability_lab.performance import performance_game_fingerprint
from probability_lab.selective_game_presentation import (
    SelectiveGamePresentationContext,
    SelectiveGamePresentationError,
    build_selective_game_presentation_context,
    render_selective_game_presentation_bytes,
    validate_selective_game_presentation_bytes,
)
from probability_lab.selective_game_report import (
    SelectiveGameAnalysisReport,
    SelectiveGameAnalysisReportError,
    build_selective_game_analysis_report,
    render_selective_game_analysis_report_bytes,
    validate_selective_game_analysis_report_bytes,
)
from probability_lab.stockfish import EngineIdentity, PositionEvaluation
from probability_lab.tactical_pgn import parse_tactical_pgn
from tests.test_game_analysis_report import _clock_pgn, _inputs
from tests.test_performance_evidence import MONTH_PGN


class _ScreenEvaluator:
    def __init__(self, work, positions, moves) -> None:
        self.positions = positions
        self.moves = moves
        self._contract = EngineScreenEngineContract.from_identity(
            EngineIdentity(
                name="Selective Screen Fake",
                author="Tests",
                binary_sha256="c" * 64,
                resolved_path="/private/selective-screen",
            ),
            node_limit=work._event_plan.policy.screen_search_nodes_per_position,
            execution_policy=work.execution_policy,
        )

    @property
    def contract(self):
        return self._contract

    def evaluate(self, request):
        position = self.positions[request.ply]
        played = self.moves[request.ply] if request.ply < len(self.moves) else None
        root = next(
            (move for move in legal_uci_moves(position) if move != played),
            legal_uci_moves(position)[0],
        )
        if request.ply == 2:
            wdl = (950, 0, 50)
        elif request.ply == 3:
            wdl = (100, 0, 900)
        else:
            wdl = (500, 0, 500)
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
                name="Selective Deep Fake",
                author="Tests",
                binary_sha256="d" * 64,
                resolved_path="/private/selective-deep",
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
        output = []
        for rank, root in enumerate(roots, start=1):
            if request.request_kind == "root_multipv_alternatives" and rank == 1:
                wdl = (900, 0, 100)
                centipawns = 100
            elif request.request_kind == "root_played_move":
                wdl = (100, 0, 900)
                centipawns = -100
            else:
                wdl = (500, 0, 500)
                centipawns = 0
            output.append(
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
        return tuple(output)


def _interpretation(source_game, *, engine_games=None):
    games = tuple(engine_games or (source_game.uci_game,))
    primary = games[0]
    positions = replay_uci_positions(
        primary.moves,
        match_id=primary.match_id,
    )
    opening = EngineOpeningPrefixIndex.from_opening_book(
        opening_book_for_moves(primary.moves)
    )
    event_plan = build_engine_event_plan(games, opening_index=opening)
    work = build_engine_screen_work_plan(
        event_plan,
        execution_policy=EngineScreenExecutionPolicy(request_batch_size=64),
    )
    screen = execute_engine_screen_batch(
        select_engine_screen_batch(work, batch_index=0),
        _ScreenEvaluator(work, positions, primary.moves),
    )
    episode_plan = build_engine_episode_plan(
        build_engine_screen_evidence_set((screen,))
    )
    deep = execute_engine_deep_batch(
        select_engine_deep_batch(
            episode_plan,
            batch_index=0,
            execution_policy=EngineDeepExecutionPolicy(request_batch_size=64),
        ),
        _DeepEvaluator(episode_plan, positions),
    )
    return build_engine_deep_interpretation(
        build_engine_deep_evidence_set((deep,))
    )


def _fixture(path: Path):
    _persisted, source, _move, classified, batch = _inputs(path)
    interpretation = _interpretation(source)
    context = build_selective_game_presentation_context(
        source,
        classified,
        clock_batch=batch,
        interpretation=interpretation,
    )
    return source, classified, batch, interpretation, context


class SelectiveGameReportTests(unittest.TestCase):
    def test_tactical_engine_identity_is_bound_to_separate_exact_raw_pgn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _persisted, source, _move, classified, clock_batch = _inputs(
                Path(directory) / "lab.sqlite3"
            )
        engine_batch = parse_tactical_pgn(
            clock_batch.raw_source_content,
            source_id="exact-engine-source",
            resolved_path="/private/original-engine-source.pgn",
            max_games=clock_batch.selected_game_count,
            game_offset=clock_batch.game_offset,
        )
        interpretation = _interpretation(
            source, engine_games=(engine_batch.games[0],)
        )
        context = build_selective_game_presentation_context(
            source,
            classified,
            clock_batch=clock_batch,
            interpretation=interpretation,
            engine_source_batch=engine_batch,
        )
        mapping = context.to_mapping()
        self.assertEqual(
            "strict_raw_pgn_tactical_identity",
            mapping["sources"]["engine_game_identity_binding"],
        )
        self.assertEqual(
            engine_batch.games[0].match_id,
            mapping["sources"]["engine_game_id"],
        )
        self.assertEqual(
            engine_batch.source_content_sha256,
            mapping["sources"]["engine_source_pgn"]["source_content_sha256"],
        )
        raw = render_selective_game_presentation_bytes(context)
        self.assertNotIn(engine_batch.resolved_path.encode(), raw)
        relocated = replace(
            engine_batch, resolved_path="/private/relocated-engine-source.pgn"
        )
        relocated_context = build_selective_game_presentation_context(
            source,
            classified,
            clock_batch=clock_batch,
            interpretation=interpretation,
            engine_source_batch=relocated,
        )
        self.assertEqual(context.context_id, relocated_context.context_id)
        self.assertEqual(
            context.context_id,
            validate_selective_game_presentation_bytes(
                raw,
                source_game=source,
                classification_evidence=classified,
                clock_batch=clock_batch,
                interpretation=interpretation,
                engine_source_batch=relocated,
            ).context_id,
        )
        with self.assertRaises(SelectiveGamePresentationError):
            build_selective_game_presentation_context(
                source,
                classified,
                clock_batch=clock_batch,
                interpretation=interpretation,
                engine_source_batch=replace(
                    engine_batch, source_id="/private/local-engine-source.pgn"
                ),
            )

        with self.assertRaisesRegex(
            SelectiveGamePresentationError, "bind exactly one"
        ):
            build_selective_game_presentation_context(
                source,
                classified,
                clock_batch=clock_batch,
                interpretation=interpretation,
            )

    def test_stable_and_tactical_engine_aliases_are_never_silently_chosen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _persisted, source, _move, classified, clock_batch = _inputs(
                Path(directory) / "lab.sqlite3"
            )
        engine_batch = parse_tactical_pgn(
            clock_batch.raw_source_content,
            source_id="exact-engine-source",
            resolved_path="/private/engine-source.pgn",
            max_games=clock_batch.selected_game_count,
            game_offset=clock_batch.game_offset,
        )
        interpretation = _interpretation(
            source,
            engine_games=(source.uci_game, engine_batch.games[0]),
        )
        with self.assertRaisesRegex(
            SelectiveGamePresentationError,
            "complete retained event-plan source|bind exactly one",
        ):
            build_selective_game_presentation_context(
                source,
                classified,
                clock_batch=clock_batch,
                interpretation=interpretation,
                engine_source_batch=engine_batch,
            )

    def test_tactical_target_cannot_front_for_a_different_full_engine_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _persisted, source, _move, classified, clock_batch = _inputs(
                Path(directory) / "lab.sqlite3"
            )
        full_batch = parse_tactical_pgn(
            MONTH_PGN.read_bytes(),
            source_id="full-engine-source",
            resolved_path="/private/full-engine-source.pgn",
            max_games=10,
        )
        target = next(
            game
            for game in full_batch.games
            if any(
                claim.claimed_url == source.canonical_game_url
                and claim.tactical_match_id == game.match_id
                for claim in full_batch.link_claims
            )
        )
        interpretation = _interpretation(source, engine_games=(target,))
        with self.assertRaisesRegex(
            SelectiveGamePresentationError, "complete retained event-plan source"
        ):
            build_selective_game_presentation_context(
                source,
                classified,
                clock_batch=clock_batch,
                interpretation=interpretation,
                engine_source_batch=full_batch,
            )

    def test_exact_context_and_report_are_useful_and_honest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, classified, batch, interpretation, context = _fixture(
                Path(directory) / "lab.sqlite3"
            )
        context_mapping = context.to_mapping()
        self.assertEqual(source.source_game_id, context_mapping["game"]["source_game_id"])
        self.assertEqual(len(source.uci_game.moves), len(context_mapping["moves"]))
        self.assertTrue(
            any(
                item["deep_selection_status"] == "selected_for_deep_assessment"
                for item in context_mapping["moves"]
            )
        )
        self.assertTrue(context_mapping["claim_boundary"]["presentation_facts_attached_after_selection"])
        self.assertFalse(context_mapping["claim_boundary"]["outcomes_available_to_engine_selection"])
        self.assertFalse(context_mapping["claim_boundary"]["source_origin_authenticated"])
        self.assertNotIn("result", context_mapping["selection"])
        self.assertNotIn("clock", context_mapping["selection"])
        self.assertNotIn("opening", context_mapping["selection"])
        self.assertEqual("observed_checkmate", context_mapping["outcome_audit"]["termination_observation"]["status"])

        report = build_selective_game_analysis_report(context)
        mapping = report.to_mapping()
        self.assertTrue(mapping["report_id"].startswith("chess-selective-game-analysis-report-v2:"))
        self.assertEqual(
            context_mapping["selection"]["selection_receipt_id"],
            mapping["selection_receipt_id"],
        )
        self.assertEqual(
            context_mapping["selection"]["selected_occurrences"].__len__(),
            len(mapping["selected_moments"]),
        )
        moment = mapping["selected_moments"][0]
        self.assertEqual(moment["assessment"]["played_move_uci"], moment["source_move"]["uci"])
        self.assertTrue(moment["engine_lines"]["alternatives"])
        self.assertEqual(
            "played_move_constrained_engine_line",
            moment["engine_lines"]["played_move"]["presentation_label"],
        )
        self.assertFalse(mapping["claim_boundary"]["unselected_moves_claimed_safe"])
        self.assertFalse(mapping["audit"]["effective_sample_size_estimated"])

        context_raw = render_selective_game_presentation_bytes(context)
        self.assertNotIn(b"/private/selective-", context_raw)
        self.assertEqual(
            context.context_id,
            validate_selective_game_presentation_bytes(
                context_raw,
                source_game=source,
                classification_evidence=classified,
                clock_batch=batch,
                interpretation=interpretation,
            ).context_id,
        )
        report_raw = render_selective_game_analysis_report_bytes(report)
        self.assertNotIn(b"/private/selective-", report_raw)
        self.assertEqual(
            report.report_id,
            validate_selective_game_analysis_report_bytes(
                report_raw, presentation_context=context
            ).report_id,
        )

    def test_outcome_permutation_cannot_change_selection_receipt_or_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, classified, _batch, interpretation, first = _fixture(
                Path(directory) / "lab.sqlite3"
            )
        replacement_result = "1-0" if source.result != "1-0" else "0-1"
        changed_source = replace(source, result=replacement_result)
        changed_classification = replace(
            classified,
            result=replacement_result,
            source_game_fingerprint=performance_game_fingerprint(changed_source),
        )
        changed_raw = _clock_pgn(source).replace(
            source.result.encode("ascii"), replacement_result.encode("ascii")
        )
        changed = build_selective_game_presentation_context(
            changed_source,
            changed_classification,
            clock_batch=build_clock_evidence_batch(
                changed_raw, source_id="portable-report-fixture"
            ),
            interpretation=interpretation,
        )
        first_mapping = first.to_mapping()
        changed_mapping = changed.to_mapping()
        self.assertEqual(
            first_mapping["selection"]["selection_receipt_id"],
            changed_mapping["selection"]["selection_receipt_id"],
        )
        self.assertEqual(
            first_mapping["selection"]["selected_occurrences"],
            changed_mapping["selection"]["selected_occurrences"],
        )
        self.assertNotEqual(first.context_id, changed.context_id)
        self.assertNotEqual(
            build_selective_game_analysis_report(first).report_id,
            build_selective_game_analysis_report(changed).report_id,
        )

    def test_relocation_is_private_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, classified, batch, interpretation, first = _fixture(
                root / "lab.sqlite3"
            )
            one = root / "one.pgn"
            two = root / "relocated.pgn"
            one.write_bytes(batch.raw_source_content)
            two.write_bytes(batch.raw_source_content)
            first_loaded = build_selective_game_presentation_context(
                source,
                classified,
                clock_batch=load_clock_evidence_batch(
                    one, source_id="portable-report-fixture"
                ),
                interpretation=interpretation,
            )
            second_loaded = build_selective_game_presentation_context(
                source,
                classified,
                clock_batch=load_clock_evidence_batch(
                    two, source_id="portable-report-fixture"
                ),
                interpretation=interpretation,
            )
            raw = render_selective_game_presentation_bytes(first_loaded)
        self.assertEqual(first.context_id, first_loaded.context_id)
        self.assertEqual(first_loaded.context_id, second_loaded.context_id)
        self.assertNotIn(str(one).encode(), raw)
        self.assertNotIn(str(two).encode(), raw)

    def test_cross_source_clock_and_dto_forgery_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, classified, batch, interpretation, context = _fixture(
                Path(directory) / "lab.sqlite3"
            )
        wrong_url = replace(
            source,
            canonical_game_url="https://www.chess.com/game/live/999999999",
        )
        with self.assertRaisesRegex(SelectiveGamePresentationError, "Link claim"):
            build_selective_game_presentation_context(
                wrong_url,
                replace(
                    classified,
                    source_game_fingerprint=performance_game_fingerprint(wrong_url),
                ),
                clock_batch=batch,
                interpretation=interpretation,
            )

        wrong_moves = replace(
            source.uci_game,
            moves=("f2f3", "e7e5", "g2g3", "d8h4"),
        )
        with self.assertRaises(SelectiveGamePresentationError):
            replace(context, source_game=replace(source, uci_game=wrong_moves))

        blank = object.__new__(SelectiveGamePresentationContext)
        for item in fields(SelectiveGamePresentationContext):
            object.__setattr__(blank, item.name, getattr(context, item.name))
        object.__setattr__(blank, "clock_batch", object.__new__(type(batch)))
        with self.assertRaises(SelectiveGamePresentationError):
            blank.to_mapping()

        report = build_selective_game_analysis_report(context)
        forged_report = object.__new__(SelectiveGameAnalysisReport)
        object.__setattr__(
            forged_report, "presentation_context", object.__new__(SelectiveGamePresentationContext)
        )
        with self.assertRaises(SelectiveGameAnalysisReportError):
            forged_report.to_mapping()
        self.assertTrue(report.report_id)

    def test_canonical_byte_mutation_huge_integer_and_nesting_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, classified, batch, interpretation, context = _fixture(
                Path(directory) / "lab.sqlite3"
            )
        report = build_selective_game_analysis_report(context)
        context_raw = render_selective_game_presentation_bytes(context)
        report_raw = render_selective_game_analysis_report_bytes(report)
        mutated = context_raw.replace(b'"rated":true', b'"rated":false', 1)
        with self.assertRaises(SelectiveGamePresentationError):
            validate_selective_game_presentation_bytes(
                mutated,
                source_game=source,
                classification_evidence=classified,
                clock_batch=batch,
                interpretation=interpretation,
            )
        huge = report_raw.replace(
            b'"selected_occurrence_count":1',
            b'"selected_occurrence_count":' + b"9" * 5_000,
            1,
        )
        for malformed in (
            huge,
            b"[" * 2_000 + b"0" + b"]" * 2_000,
            b'{"x":1,"x":2}',
            b"\xff",
        ):
            with self.subTest(prefix=malformed[:20]), self.assertRaises(
                SelectiveGameAnalysisReportError
            ):
                validate_selective_game_analysis_report_bytes(
                    malformed, presentation_context=context
                )


if __name__ == "__main__":
    unittest.main()
