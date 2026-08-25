from __future__ import annotations

from dataclasses import fields, replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.engine_event_plan as event_plan_module
import probability_lab.selective_analysis_batch_workflow as batch_module
from analysis_integration_support import create_legal_performance_run, tree_snapshot
from probability_lab.classification_evidence import (
    ClassificationEvidenceStore,
    derive_game_classification_evidence,
)
from probability_lab.performance import performance_game_fingerprint
from probability_lab.performance_replay import read_persisted_performance_runs
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisBatchBounds,
    SelectiveAnalysisBatchWorkflowError,
    SelectiveAnalysisBatchWorkflowRequest,
    SelectiveAnalysisMultiRunWorkflowRequest,
    _resolve_selective_analysis_batch_workflow,
    _resolve_selective_analysis_multi_run_workflow,
    rebuild_selective_game_analysis_reports_from_batch_workflow,
    rebuild_selective_game_analysis_reports_from_multi_run_workflow,
)
from probability_lab.selective_game_report import (
    render_selective_game_analysis_report_bytes,
)
from probability_lab.tactical_pgn import parse_tactical_pgn
from probability_lab.clock_evidence import build_clock_evidence_batch
from test_selective_game_report_workflow import _request


def _batch_request(root: Path) -> SelectiveAnalysisBatchWorkflowRequest:
    single = _request(root.resolve())
    return SelectiveAnalysisBatchWorkflowRequest(
        performance_store_path=single.performance_store_path,
        screen_store_path=single.screen_store_path,
        deep_store_path=single.deep_store_path,
        performance_run_id=single.performance_run_id,
        screen_engine_contract_id=single.screen_engine_contract_id,
        deep_engine_contract_id=single.deep_engine_contract_id,
        opening_book=single.opening_book,
        opening_index=single.opening_index,
        engine_source_batch=single.engine_source_batch,
        clock_batch=single.clock_batch,
        screen_execution_policy=single.screen_execution_policy,
    )


def _second_clock_pgn(source) -> bytes:
    date = source.start_time_utc.strftime("%Y.%m.%d")
    return (
        '[Event "Report Fixture Two"]\n'
        '[Site "Chess.com"]\n'
        f'[Date "{date}"]\n'
        '[Round "2"]\n'
        f'[White "{source.white_username}"]\n'
        f'[Black "{source.black_username}"]\n'
        f'[Result "{source.result}"]\n'
        f'[Link "{source.canonical_game_url}"]\n'
        f'[TimeControl "{source.time_control}"]\n\n'
        f"1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# {source.result}\n"
    ).encode("utf-8")


def _multi_run_request(root: Path) -> SelectiveAnalysisMultiRunWorkflowRequest:
    single = _batch_request(root.resolve())
    second_run_id, _engine = create_legal_performance_run(
        single.performance_store_path,
        game_offset=1,
        max_games=1,
    )
    second = read_persisted_performance_runs(
        single.performance_store_path,
        run_ids=(second_run_id,),
    )[0]
    analysis = second.games[0]
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=second_run_id,
        engine_contract=second.engine,
        book=single.opening_book,
        derived_at_utc=second.recorded_at_utc,
    )
    ClassificationEvidenceStore(single.performance_store_path).record(
        classified,
        source_analysis=analysis,
        book=single.opening_book,
    )
    clock_batch = build_clock_evidence_batch(
        single.clock_batch.raw_source_content
        + b"\n"
        + _second_clock_pgn(analysis.game),
        source_id=single.clock_batch.source_id,
        policy=single.clock_policy,
        max_games=2,
    )
    return SelectiveAnalysisMultiRunWorkflowRequest(
        performance_store_path=single.performance_store_path,
        screen_store_path=single.screen_store_path,
        deep_store_path=single.deep_store_path,
        performance_run_ids=(single.performance_run_id, second_run_id),
        screen_engine_contract_id=single.screen_engine_contract_id,
        deep_engine_contract_id=single.deep_engine_contract_id,
        opening_book=single.opening_book,
        opening_index=single.opening_index,
        engine_source_batch=single.engine_source_batch,
        clock_batch=clock_batch,
        screen_execution_policy=single.screen_execution_policy,
    )


class SelectiveAnalysisBatchWorkflowTests(unittest.TestCase):
    def test_batch_game_bound_supports_one_frozen_month(self) -> None:
        bounds = SelectiveAnalysisBatchBounds(max_engine_games=129)

        self.assertEqual(129, bounds.max_engine_games)
        self.assertEqual(200, batch_module.MAX_SELECTIVE_ANALYSIS_BATCH_GAMES)
        with self.assertRaises(SelectiveAnalysisBatchWorkflowError):
            SelectiveAnalysisBatchBounds(max_engine_games=201)
        with self.assertRaises(SelectiveAnalysisBatchWorkflowError):
            SelectiveAnalysisBatchBounds(max_reports=101)

    def test_multi_run_shares_engine_and_performance_replay_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            before = tree_snapshot(root)
            with patch(
                "subprocess.Popen", side_effect=AssertionError("engine")
            ), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ), patch.object(
                batch_module,
                "_resolve_selective_game_engine_lane",
                wraps=batch_module._resolve_selective_game_engine_lane,
            ) as lane, patch.object(
                batch_module,
                "read_persisted_performance_runs",
                wraps=batch_module.read_persisted_performance_runs,
            ) as performance_replay, patch.object(
                event_plan_module,
                "_derive_plan",
                wraps=event_plan_module._derive_plan,
            ) as derive_plan:
                resolved = _resolve_selective_analysis_multi_run_workflow(request)
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(1, lane.call_count)
        self.assertEqual(1, performance_replay.call_count)
        self.assertEqual(2, derive_plan.call_count)
        self.assertEqual(2, len(resolved.reports))
        self.assertEqual(2, resolved.performance_game_count)
        self.assertEqual(2, len(resolved.performance_run_game_counts))
        self.assertEqual({}, dict(resolved.exclusion_counts))
        self.assertEqual(
            set(request.performance_run_ids),
            {item.performance_run_id for item in resolved.reports},
        )
        for item in resolved.reports:
            self.assertEqual(
                item.performance_run_id,
                item.report.presentation_context.classification_evidence.source_run_id,
            )
            self.assertEqual(
                item.canonical_report_bytes,
                render_selective_game_analysis_report_bytes(item.report),
            )

    def test_multi_run_input_order_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _multi_run_request(Path(directory).resolve())
            first = _resolve_selective_analysis_multi_run_workflow(request)
            second = _resolve_selective_analysis_multi_run_workflow(
                replace(
                    request,
                    performance_run_ids=tuple(reversed(request.performance_run_ids)),
                )
            )

        self.assertEqual(
            [
                (item.report_id, item.source_game_id, item.engine_game_id, item.sha256)
                for item in first.reports
            ],
            [
                (item.report_id, item.source_game_id, item.engine_game_id, item.sha256)
                for item in second.reports
            ],
        )
        self.assertEqual(
            first._immediate_audit_mapping(),
            second._immediate_audit_mapping(),
        )

    def test_multi_run_public_api_and_forged_or_overlapping_pins_fail_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            reports = rebuild_selective_game_analysis_reports_from_multi_run_workflow(
                request
            )
            self.assertEqual(2, len(reports))

            forged = object.__new__(SelectiveAnalysisMultiRunWorkflowRequest)
            for item in fields(SelectiveAnalysisMultiRunWorkflowRequest):
                object.__setattr__(forged, item.name, getattr(request, item.name))
            object.__setattr__(
                forged,
                "performance_run_ids",
                (request.performance_run_ids[0], request.performance_run_ids[0]),
            )
            with patch.object(
                batch_module,
                "_resolve_selective_game_engine_lane",
                side_effect=AssertionError("expensive replay"),
            ):
                with self.assertRaisesRegex(
                    SelectiveAnalysisBatchWorkflowError, "bounded unique tuple"
                ):
                    rebuild_selective_game_analysis_reports_from_multi_run_workflow(
                        forged
                    )

            namespace = request.performance_run_ids[0].rsplit(":", 1)[0]
            too_many = tuple(
                f"{namespace}:{index:064x}" for index in range(17)
            )
            with self.assertRaisesRegex(
                SelectiveAnalysisBatchWorkflowError, "bounded unique tuple"
            ):
                replace(request, performance_run_ids=too_many)

            overlapping_run_id, _engine = create_legal_performance_run(
                request.performance_store_path,
                game_offset=0,
                max_games=2,
                node_limit=2_000,
            )
            overlapping = replace(
                request,
                performance_run_ids=(
                    request.performance_run_ids[0],
                    overlapping_run_id,
                ),
            )
            with self.assertRaisesRegex(
                SelectiveAnalysisBatchWorkflowError, "ambiguous across pinned runs"
            ):
                _resolve_selective_analysis_multi_run_workflow(overlapping)

    def test_rebuilds_reports_once_read_only_without_engine_or_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _batch_request(root)
            before = tree_snapshot(root)
            with patch("subprocess.Popen", side_effect=AssertionError("engine")), patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            ), patch.object(
                batch_module,
                "_resolve_selective_game_engine_lane",
                wraps=batch_module._resolve_selective_game_engine_lane,
            ) as lane, patch.object(
                batch_module,
                "read_persisted_performance_runs",
                wraps=batch_module.read_persisted_performance_runs,
            ) as performance_replay:
                reports = rebuild_selective_game_analysis_reports_from_batch_workflow(
                    request
                )
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(1, lane.call_count)
        self.assertEqual(1, performance_replay.call_count)
        self.assertEqual(1, len(reports))
        self.assertEqual(
            request.performance_run_id,
            reports[0].presentation_context.classification_evidence.source_run_id,
        )

    def test_request_is_structural_and_object_new_and_bounds_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _batch_request(root)
            self.assertFalse(hasattr(request, "to_mapping"))
            self.assertFalse(hasattr(request, "workflow_id"))

            forged = object.__new__(SelectiveAnalysisBatchWorkflowRequest)
            for item in fields(SelectiveAnalysisBatchWorkflowRequest):
                object.__setattr__(forged, item.name, getattr(request, item.name))
            object.__setattr__(
                forged, "performance_store_path", root / "missing.sqlite3"
            )
            with self.assertRaises(SelectiveAnalysisBatchWorkflowError):
                rebuild_selective_game_analysis_reports_from_batch_workflow(forged)

            bounded = object.__new__(SelectiveAnalysisBatchWorkflowRequest)
            for item in fields(SelectiveAnalysisBatchWorkflowRequest):
                object.__setattr__(bounded, item.name, getattr(request, item.name))
            object.__setattr__(
                bounded,
                "bounds",
                SelectiveAnalysisBatchBounds(max_engine_games=1),
            )
            with patch.object(
                batch_module,
                "_resolve_selective_game_engine_lane",
                side_effect=AssertionError("expensive replay"),
            ):
                with self.assertRaisesRegex(
                    SelectiveAnalysisBatchWorkflowError, "work bound"
                ):
                    rebuild_selective_game_analysis_reports_from_batch_workflow(
                        bounded
                    )

    def test_missing_classification_is_a_bounded_exclusion_not_a_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _batch_request(Path(directory))
            with patch.object(
                batch_module,
                "resolve_classification_evidence_ids",
                return_value={},
            ), patch.object(
                batch_module,
                "_read_classification_evidence_after_performance_replay",
                side_effect=AssertionError("absent selector was read"),
            ):
                resolved = _resolve_selective_analysis_batch_workflow(request)

        self.assertEqual((), resolved.reports)
        self.assertEqual(
            {
                "classification_evidence_missing": 1,
                "performance_source_missing": 1,
            },
            dict(resolved.exclusion_counts),
        )

    def test_outcome_permutation_cannot_change_selection_order_or_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _batch_request(Path(directory).resolve())
            original = _resolve_selective_analysis_batch_workflow(request)
            persisted = read_persisted_performance_runs(
                request.performance_store_path,
                run_ids=(request.performance_run_id,),
            )[0]
            target = original.reports[0].report.presentation_context.source_game
            classified = original.reports[
                0
            ].report.presentation_context.classification_evidence
            replacement_result = "1-0" if target.result != "1-0" else "0-1"
            changed_source = replace(target, result=replacement_result)
            changed_analysis = replace(persisted.games[0], game=changed_source)
            changed_persisted = object.__new__(type(persisted))
            for item in fields(type(persisted)):
                object.__setattr__(
                    changed_persisted,
                    item.name,
                    (
                        (changed_analysis,)
                        if item.name == "games"
                        else getattr(persisted, item.name)
                    ),
                )
            changed_classified = replace(
                classified,
                result=replacement_result,
                source_game_fingerprint=performance_game_fingerprint(changed_source),
            )
            changed_engine_raw = request.engine_source_batch.raw_content.replace(
                target.result.encode("ascii"), replacement_result.encode("ascii")
            )
            changed_engine = parse_tactical_pgn(
                changed_engine_raw,
                source_id=request.engine_source_batch.source_id,
                resolved_path="relocated-outcome-permutation-engine.pgn",
                max_games=request.engine_source_batch.selected_game_count,
                game_offset=request.engine_source_batch.game_offset,
            )
            changed_clock_raw = request.clock_batch.raw_source_content.replace(
                target.result.encode("ascii"), replacement_result.encode("ascii")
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

            lane_complete: list[bool] = []
            original_lane = batch_module._resolve_selective_game_engine_lane

            def replay_lane(value):
                result = original_lane(value)
                lane_complete.append(True)
                return result

            def replay_performance(*_args, **_kwargs):
                self.assertTrue(lane_complete)
                return (changed_persisted,)

            with patch.object(
                batch_module,
                "_resolve_selective_game_engine_lane",
                side_effect=replay_lane,
            ), patch.object(
                batch_module,
                "read_persisted_performance_runs",
                side_effect=replay_performance,
            ), patch.object(
                batch_module,
                "resolve_classification_evidence_ids",
                return_value={
                    changed_source.source_game_id: changed_classified.evidence_id
                },
            ), patch.object(
                batch_module,
                "_read_classification_evidence_after_performance_replay",
                return_value=changed_classified,
            ):
                changed = _resolve_selective_analysis_batch_workflow(
                    changed_request
                )

        self.assertEqual(
            [(item.start_time_utc, item.source_game_id) for item in original.reports],
            [(item.start_time_utc, item.source_game_id) for item in changed.reports],
        )
        self.assertEqual(
            [item.engine_game_id for item in original.reports],
            [item.engine_game_id for item in changed.reports],
        )
        self.assertEqual(
            original.reports[0]
            .report.to_mapping()["selection_receipt_id"],
            changed.reports[0].report.to_mapping()["selection_receipt_id"],
        )
        self.assertNotEqual(original.reports[0].report_id, changed.reports[0].report_id)

    def test_store_change_during_replay_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _batch_request(Path(directory).resolve())
            original = batch_module.read_persisted_performance_runs

            def mutate_after_read(*args, **kwargs):
                value = original(*args, **kwargs)
                metadata = request.performance_store_path.stat()
                os.utime(
                    request.performance_store_path,
                    ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 1_000_000),
                )
                return value

            with patch.object(
                batch_module,
                "read_persisted_performance_runs",
                side_effect=mutate_after_read,
            ):
                with self.assertRaisesRegex(
                    SelectiveAnalysisBatchWorkflowError, "changed or was rebound"
                ):
                    _resolve_selective_analysis_batch_workflow(request)

    def test_relocation_does_not_change_report_identity(self) -> None:
        with (
            tempfile.TemporaryDirectory() as first_dir,
            tempfile.TemporaryDirectory() as second_dir,
        ):
            first = _resolve_selective_analysis_batch_workflow(
                _batch_request(Path(first_dir))
            )
            second = _resolve_selective_analysis_batch_workflow(
                _batch_request(Path(second_dir))
            )

        self.assertEqual(
            [(item.report_id, item.sha256) for item in first.reports],
            [(item.report_id, item.sha256) for item in second.reports],
        )


if __name__ == "__main__":
    unittest.main()
