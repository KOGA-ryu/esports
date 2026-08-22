from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.selective_game_report_catalog as catalog_module
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisBatchBounds,
    SelectiveAnalysisMultiRunWorkflowRequest,
)
from probability_lab.selective_game_report_catalog import (
    MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES,
    SelectiveGameReportCatalog,
    SelectiveGameReportCatalogError,
    _build_selective_game_report_catalog_and_bytes,
    build_selective_game_report_catalog,
    render_selective_game_report_catalog_bytes,
    validate_selective_game_report_catalog_bytes,
)
from test_selective_analysis_batch_workflow import _multi_run_request


def _forged_request(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
    **changes: object,
) -> SelectiveAnalysisMultiRunWorkflowRequest:
    forged = object.__new__(SelectiveAnalysisMultiRunWorkflowRequest)
    for item in fields(SelectiveAnalysisMultiRunWorkflowRequest):
        object.__setattr__(
            forged,
            item.name,
            changes.get(item.name, getattr(request, item.name)),
        )
    return forged


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_all_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_all_keys(item) for item in value)) if value else set()
    return set()


class SelectiveGameReportCatalogTests(unittest.TestCase):
    def test_builds_canonical_portable_identity_only_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _multi_run_request(Path(directory).resolve())
            catalog, raw = _build_selective_game_report_catalog_and_bytes(request)
            parsed = json.loads(raw)
            replayed_mapping = catalog.to_mapping()
            rerendered = render_selective_game_report_catalog_bytes(catalog)

        self.assertEqual(parsed, replayed_mapping)
        self.assertEqual(raw, rerendered)
        self.assertEqual(2, parsed["coverage"]["report_count"])
        self.assertEqual(2, len(parsed["reports"]))
        self.assertTrue(
            parsed["source_replay"]["source_replay_id"].startswith(
                "chess-selective-game-report-source-replay-v1:"
            )
        )
        self.assertEqual(
            parsed["reports"],
            sorted(
                parsed["reports"],
                key=lambda item: (item["start_time_utc"], item["source_game_id"]),
            ),
        )
        self.assertEqual(
            {"byte_count", "engine_game_id", "performance_run_id", "report_id",
             "selected_occurrence_count", "sha256", "source_game_id", "start_time_utc"},
            set(parsed["reports"][0]),
        )
        self.assertTrue(parsed["claim_boundary"]["reports_rebuilt_from_retained_sources"])
        self.assertFalse(parsed["claim_boundary"]["outcome_fields_embedded"])
        self.assertTrue(
            parsed["claim_boundary"]["referenced_reports_include_postgame_context"]
        )
        self.assertFalse(parsed["claim_boundary"]["report_bodies_embedded"])
        self.assertNotIn("result", _all_keys(parsed))
        self.assertNotIn("white", _all_keys(parsed))
        self.assertNotIn("black", _all_keys(parsed))
        self.assertNotIn(str(request.performance_store_path), raw.decode("utf-8"))
        self.assertNotIn(str(request.screen_store_path), raw.decode("utf-8"))
        self.assertNotIn(str(request.deep_store_path), raw.decode("utf-8"))

    def test_input_order_and_relocation_are_identity_deterministic(self) -> None:
        with (
            tempfile.TemporaryDirectory() as first_directory,
            tempfile.TemporaryDirectory() as second_directory,
        ):
            first_request = _multi_run_request(Path(first_directory).resolve())
            second_request = _multi_run_request(Path(second_directory).resolve())
            _first, first_raw = _build_selective_game_report_catalog_and_bytes(
                first_request
            )
            _reversed, reversed_raw = _build_selective_game_report_catalog_and_bytes(
                replace(
                    first_request,
                    performance_run_ids=tuple(
                        reversed(first_request.performance_run_ids)
                    ),
                )
            )
            _second, second_raw = _build_selective_game_report_catalog_and_bytes(
                second_request
            )

        self.assertEqual(first_raw, reversed_raw)
        self.assertEqual(first_raw, second_raw)

    def test_every_public_emission_replays_and_object_new_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            catalog = build_selective_game_report_catalog(request)
            missing = _forged_request(
                request, performance_store_path=root / "missing.sqlite3"
            )
            forged = object.__new__(SelectiveGameReportCatalog)
            object.__setattr__(forged, "workflow_request", missing)

            for operation in (
                lambda: forged.catalog_id,
                forged.to_mapping,
                lambda: render_selective_game_report_catalog_bytes(forged),
            ):
                with self.assertRaises(SelectiveGameReportCatalogError):
                    operation()
            with self.assertRaises(SelectiveGameReportCatalogError):
                replace(catalog, workflow_request=missing)

            with patch.object(
                catalog_module,
                "_resolve_selective_analysis_multi_run_workflow",
                wraps=catalog_module._resolve_selective_analysis_multi_run_workflow,
            ) as replay:
                catalog.to_mapping()
                catalog.catalog_id
                render_selective_game_report_catalog_bytes(catalog)
            self.assertEqual(3, replay.call_count)

    def test_bounds_preflight_precedes_expensive_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _multi_run_request(Path(directory).resolve())
            forged = _forged_request(
                request,
                performance_run_ids=(
                    request.performance_run_ids[0],
                    request.performance_run_ids[0],
                ),
                bounds=SelectiveAnalysisBatchBounds(max_engine_games=1),
            )
            catalog = object.__new__(SelectiveGameReportCatalog)
            object.__setattr__(catalog, "workflow_request", forged)
            with patch.object(
                catalog_module,
                "_resolve_selective_analysis_multi_run_workflow",
                wraps=catalog_module._resolve_selective_analysis_multi_run_workflow,
            ), patch(
                "probability_lab.selective_analysis_batch_workflow."
                "_resolve_selective_game_engine_lane",
                side_effect=AssertionError("expensive replay"),
            ):
                with self.assertRaisesRegex(
                    SelectiveGameReportCatalogError, "retained-source replay"
                ):
                    catalog.to_mapping()

    def test_validator_rejects_mismatch_duplicates_nonfinite_huge_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = _multi_run_request(Path(directory).resolve())
            catalog, raw = _build_selective_game_report_catalog_and_bytes(request)
            validated = validate_selective_game_report_catalog_bytes(
                raw, workflow_request=request
            )
            self.assertEqual(catalog.catalog_id, validated.catalog_id)

            duplicate = raw.replace(
                b'{"blockers":', b'{"blockers":[],"blockers":', 1
            )
            nonfinite = b'{"value":NaN}\n'
            huge_integer = b'{"value":' + (b"9" * 10_000) + b'}\n'
            for malformed in (duplicate, nonfinite, huge_integer):
                with self.assertRaisesRegex(
                    SelectiveGameReportCatalogError, "JSON is malformed"
                ):
                    validate_selective_game_report_catalog_bytes(
                        malformed, workflow_request=request
                    )
            with self.assertRaisesRegex(
                SelectiveGameReportCatalogError, "empty or oversized"
            ):
                validate_selective_game_report_catalog_bytes(
                    b"x" * (MAX_SELECTIVE_GAME_REPORT_CATALOG_BYTES + 1),
                    workflow_request=request,
                )

            changed_bounds = replace(
                request,
                bounds=replace(request.bounds, max_reports=3),
            )
            with self.assertRaisesRegex(
                SelectiveGameReportCatalogError, "disagree with complete source replay"
            ):
                validate_selective_game_report_catalog_bytes(
                    raw, workflow_request=changed_bounds
                )


if __name__ == "__main__":
    unittest.main()
