from __future__ import annotations

from dataclasses import fields, replace
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.selective_analysis_delivery as delivery_module
from analysis_integration_support import tree_snapshot
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisMultiRunWorkflowRequest,
)
from probability_lab.selective_analysis_delivery import (
    MAX_SELECTIVE_ANALYSIS_DELIVERY_BYTES,
    SelectiveAnalysisDeliveryError,
    SelectiveAnalysisDeliveryResult,
    _deliver_selective_analysis_and_bytes,
    deliver_selective_analysis,
    render_selective_analysis_delivery_bytes,
    validate_selective_analysis_delivery_bytes,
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


class SelectiveAnalysisDeliveryTests(unittest.TestCase):
    def test_dry_delivery_replays_once_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            output = root / "delivery"
            output.mkdir()
            before = tree_snapshot(root)
            with patch(
                "subprocess.Popen", side_effect=AssertionError("engine process")
            ), patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("network request"),
            ), patch.object(
                delivery_module,
                "_resolve_selective_analysis_multi_run_workflow",
                wraps=delivery_module._resolve_selective_analysis_multi_run_workflow,
            ) as replay:
                _result, raw = _deliver_selective_analysis_and_bytes(
                    request,
                    output,
                )
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(1, replay.call_count)
        mapping = json.loads(raw)
        self.assertTrue(
            mapping["delivery_id"].startswith(
                "chess-selective-analysis-delivery-v1:"
            )
        )
        self.assertEqual(2, len(mapping["reports"]))
        self.assertEqual(2, mapping["coverage"]["report_count"])
        self.assertEqual("not-requested", mapping["publication"]["status"])
        self.assertFalse(mapping["publication"]["write_requested"])
        self.assertFalse(
            mapping["claim_boundary"]["file_presence_verified"]
        )
        self.assertEqual(
            [item["file_name"] for item in mapping["reports"]],
            mapping["publication"]["report_file_names"],
        )
        self.assertNotIn(str(output), raw.decode("utf-8"))
        self.assertNotIn(str(request.performance_store_path), raw.decode("utf-8"))
        self.assertNotIn(str(request.screen_store_path), raw.decode("utf-8"))
        self.assertNotIn(str(request.deep_store_path), raw.decode("utf-8"))

    def test_input_order_and_relocation_are_identity_deterministic(self) -> None:
        with (
            tempfile.TemporaryDirectory() as first_directory,
            tempfile.TemporaryDirectory() as second_directory,
        ):
            first_root = Path(first_directory).resolve()
            second_root = Path(second_directory).resolve()
            first_request = _multi_run_request(first_root)
            second_request = _multi_run_request(second_root)
            first_output = first_root / "delivery"
            second_output = second_root / "delivery"
            first_output.mkdir()
            second_output.mkdir()
            _first, first_raw = _deliver_selective_analysis_and_bytes(
                first_request,
                first_output,
            )
            _reversed, reversed_raw = _deliver_selective_analysis_and_bytes(
                replace(
                    first_request,
                    performance_run_ids=tuple(
                        reversed(first_request.performance_run_ids)
                    ),
                ),
                first_output,
            )
            _second, second_raw = _deliver_selective_analysis_and_bytes(
                second_request,
                second_output,
            )

        self.assertEqual(first_raw, reversed_raw)
        self.assertEqual(first_raw, second_raw)

    def test_public_emissions_replay_and_object_new_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            output = root / "delivery"
            output.mkdir()
            result = deliver_selective_analysis(request, output)
            expected_raw = render_selective_analysis_delivery_bytes(result)

            forged_request = _forged_request(
                request,
                performance_store_path=root / "missing.sqlite3",
            )
            forged = object.__new__(SelectiveAnalysisDeliveryResult)
            object.__setattr__(forged, "workflow_request", forged_request)
            object.__setattr__(forged, "output_directory", output)
            object.__setattr__(forged, "write_requested", False)
            for operation in (
                lambda: forged.delivery_id,
                forged.to_mapping,
                lambda: render_selective_analysis_delivery_bytes(forged),
            ):
                with self.assertRaises(SelectiveAnalysisDeliveryError):
                    operation()

            missing_output = root / "missing-output"
            forged_path = object.__new__(SelectiveAnalysisDeliveryResult)
            object.__setattr__(forged_path, "workflow_request", request)
            object.__setattr__(forged_path, "output_directory", missing_output)
            object.__setattr__(forged_path, "write_requested", False)
            with self.assertRaises(SelectiveAnalysisDeliveryError):
                forged_path.to_mapping()
            with self.assertRaises(SelectiveAnalysisDeliveryError):
                replace(result, workflow_request=forged_request)

            with patch.object(
                delivery_module,
                "_resolve_selective_analysis_multi_run_workflow",
                wraps=delivery_module._resolve_selective_analysis_multi_run_workflow,
            ) as replay:
                result.to_mapping()
                result.delivery_id
                render_selective_analysis_delivery_bytes(result)
            self.assertEqual(3, replay.call_count)
            self.assertEqual(
                expected_raw,
                render_selective_analysis_delivery_bytes(result),
            )

    def test_validator_rejects_mismatch_duplicate_nonfinite_huge_and_oversize(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            output = root / "delivery"
            output.mkdir()
            result, raw = _deliver_selective_analysis_and_bytes(request, output)
            validated = validate_selective_analysis_delivery_bytes(
                raw,
                workflow_request=request,
                output_directory=output,
                write_requested=False,
            )
            self.assertEqual(result.delivery_id, validated.delivery_id)

            duplicate = raw.replace(
                b'{"blockers":',
                b'{"blockers":[],"blockers":',
                1,
            )
            malformed_values = (
                duplicate,
                b'{"value":NaN}\n',
                b'{"value":' + (b"9" * 10_000) + b'}\n',
            )
            for malformed in malformed_values:
                with self.assertRaisesRegex(
                    SelectiveAnalysisDeliveryError,
                    "JSON is malformed",
                ):
                    validate_selective_analysis_delivery_bytes(
                        malformed,
                        workflow_request=request,
                        output_directory=output,
                        write_requested=False,
                    )
            with self.assertRaisesRegex(
                SelectiveAnalysisDeliveryError,
                "empty or oversized",
            ):
                validate_selective_analysis_delivery_bytes(
                    b"x" * (MAX_SELECTIVE_ANALYSIS_DELIVERY_BYTES + 1),
                    workflow_request=request,
                    output_directory=output,
                    write_requested=False,
                )
            changed = replace(
                request,
                bounds=replace(request.bounds, max_reports=3),
            )
            with self.assertRaisesRegex(
                SelectiveAnalysisDeliveryError,
                "disagree with complete source replay",
            ):
                validate_selective_analysis_delivery_bytes(
                    raw,
                    workflow_request=changed,
                    output_directory=output,
                    write_requested=False,
                )

    def test_output_preflight_precedes_expensive_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            direct = root / "direct"
            linked = root / "linked"
            direct.mkdir()
            linked.symlink_to(direct, target_is_directory=True)
            with patch.object(
                delivery_module,
                "_resolve_selective_analysis_multi_run_workflow",
                side_effect=AssertionError("expensive replay"),
            ):
                with self.assertRaises(SelectiveAnalysisDeliveryError):
                    deliver_selective_analysis(request, linked)

    def test_write_is_mode_0600_exact_reuse_and_relocation_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            first_output = root / "first-delivery"
            second_output = root / "second-delivery"
            first_output.mkdir()
            second_output.mkdir()
            first, first_raw = _deliver_selective_analysis_and_bytes(
                request,
                first_output,
                write_output=True,
            )
            first_mapping = first.to_mapping()
            expected_names = (
                *first_mapping["publication"]["report_file_names"],
                first_mapping["publication"]["catalog_file_name"],
            )
            for name in expected_names:
                path = first_output / name
                self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
                shutil.copyfile(path, second_output / name)
                os.chmod(second_output / name, 0o600)

            relocated = SelectiveAnalysisDeliveryResult(
                request,
                second_output,
                True,
            )
            self.assertEqual(first_mapping, relocated.to_mapping())
            self.assertEqual(first.delivery_id, relocated.delivery_id)

            _second, second_raw = _deliver_selective_analysis_and_bytes(
                request,
                first_output,
                write_output=True,
            )

        self.assertEqual(first_raw, second_raw)
        self.assertEqual("verified-present", first_mapping["publication"]["status"])
        self.assertTrue(first_mapping["publication"]["write_requested"])
        self.assertTrue(
            first_mapping["claim_boundary"]["file_presence_verified"]
        )
        self.assertFalse(
            first_mapping["claim_boundary"]["publication_history_claimed"]
        )

    def test_conflict_preflight_creates_no_missing_file_and_forgery_cannot_claim(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            output = root / "delivery"
            output.mkdir()
            _dry, dry_raw = _deliver_selective_analysis_and_bytes(request, output)
            mapping = json.loads(dry_raw)
            catalog_path = output / mapping["publication"]["catalog_file_name"]
            catalog_path.write_bytes(b"conflicting bytes\n")
            os.chmod(catalog_path, 0o600)
            report_paths = [
                output / name
                for name in mapping["publication"]["report_file_names"]
            ]
            with self.assertRaises(SelectiveAnalysisDeliveryError):
                _deliver_selective_analysis_and_bytes(
                    request,
                    output,
                    write_output=True,
                )
            self.assertTrue(all(not path.exists() for path in report_paths))
            self.assertEqual(b"conflicting bytes\n", catalog_path.read_bytes())

            forged = object.__new__(SelectiveAnalysisDeliveryResult)
            object.__setattr__(forged, "workflow_request", request)
            object.__setattr__(forged, "output_directory", output)
            object.__setattr__(forged, "write_requested", True)
            for operation in (
                lambda: forged.delivery_id,
                forged.to_mapping,
                lambda: render_selective_analysis_delivery_bytes(forged),
            ):
                with self.assertRaises(SelectiveAnalysisDeliveryError):
                    operation()

    def test_rebind_before_first_write_cannot_touch_old_or_replacement_directory(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            output = root / "delivery"
            old_output = root / "old-delivery"
            output.mkdir()
            real_write = delivery_module._write_direct_canonical_bytes
            rebound = False

            def rebind_then_write(*args, **kwargs):
                nonlocal rebound
                if not rebound:
                    rebound = True
                    output.rename(old_output)
                    output.mkdir()
                return real_write(*args, **kwargs)

            with patch.object(
                delivery_module,
                "_write_direct_canonical_bytes",
                side_effect=rebind_then_write,
            ):
                with self.assertRaises(SelectiveAnalysisDeliveryError):
                    _deliver_selective_analysis_and_bytes(
                        request,
                        output,
                        write_output=True,
                    )

            self.assertTrue(rebound)
            self.assertEqual([], list(old_output.iterdir()))
            self.assertEqual([], list(output.iterdir()))

    def test_exact_catalog_can_be_reused_after_missing_reports_are_written(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            request = _multi_run_request(root)
            output = root / "delivery"
            output.mkdir()
            resolution = (
                delivery_module._resolve_selective_analysis_multi_run_workflow(
                    request
                )
            )
            parts = delivery_module._parts_from_resolution(
                request,
                output,
                True,
                resolution,
            )
            catalog = next(item for item in parts.files if item.is_catalog)
            catalog.path.write_bytes(catalog.raw)
            os.chmod(catalog.path, 0o600)
            before = catalog.path.stat()

            result, _raw = _deliver_selective_analysis_and_bytes(
                request,
                output,
                write_output=True,
            )
            after = catalog.path.stat()
            mapping = result.to_mapping()

        self.assertEqual(before.st_ino, after.st_ino)
        self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
        self.assertTrue(
            mapping["claim_boundary"][
                "catalog_is_processed_after_reports_when_write_requested"
            ]
        )
        self.assertNotIn(
            "catalog_is_last_write_when_requested",
            mapping["claim_boundary"],
        )


if __name__ == "__main__":
    unittest.main()
