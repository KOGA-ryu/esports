from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import cohort_candidate_expansion_source_binding as wrapper
from probability_lab.candidate_expansion import build_candidate_expansion_plan
from probability_lab.canonical import semantic_id
from probability_lab.candidate_expansion_source_binding import (
    build_candidate_expansion_source_binding,
    render_candidate_expansion_source_binding_plan_bytes,
    write_candidate_expansion_source_binding_plan,
)
from probability_lab.candidate_inventory import build_game_candidate_inventory
from test_candidate_inventory import MANIFEST_ID, _acquisitions


def _result(root: Path):
    inventory = build_game_candidate_inventory(
        _acquisitions(root / "lab.sqlite3"), manifest_id=MANIFEST_ID
    )
    expansion = build_candidate_expansion_plan(inventory)
    binding = build_candidate_expansion_source_binding(expansion)
    raw = render_candidate_expansion_source_binding_plan_bytes(binding.plan)
    output = root / (
        "candidate-expansion-source-binding-plan-"
        f"{binding.plan.artifact_id.rsplit(':', 1)[1]}.json"
    )
    receipt = wrapper.CandidateExpansionSourceBindingFileReceipt(
        path=output,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )
    return wrapper.CohortCandidateExpansionSourceBindingResult(
        manifest_id=MANIFEST_ID,
        inventory=inventory,
        expansion_policy=expansion.policy,
        expansion_plan=expansion,
        binding_policy=binding.plan.policy,
        binding_result=binding,
        file_receipt=receipt,
    )


class CohortCandidateExpansionSourceBindingTests(unittest.TestCase):
    def test_fresh_plan_witness_is_identity_bound_single_use_and_poison_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            baseline = _result(root)
            manifest = SimpleNamespace(
                manifest_id=MANIFEST_ID,
                output_directory=root,
            )
            with (
                patch.object(wrapper, "CohortManifest", type(manifest)),
                patch.object(
                    wrapper,
                    "_rebuild_cohort_candidate_expansion",
                    return_value=(
                        baseline.inventory,
                        baseline.expansion_plan,
                    ),
                ),
                patch.object(
                    wrapper,
                    "_build_candidate_expansion_source_binding_plan_from_validated_source",
                    return_value=baseline.binding_result.plan,
                ),
                wrapper._capture_built_cohort_candidate_expansion_source_binding_plan_witnesses(),
            ):
                fresh = (
                    wrapper._build_cohort_candidate_expansion_source_binding_plan(
                        manifest
                    )
                )
                self.assertIs(
                    fresh,
                    wrapper._consume_fresh_cohort_source_binding_plan(
                        manifest,
                        fresh,
                    ),
                )
                self.assertIsNone(
                    wrapper._consume_fresh_cohort_source_binding_plan(
                        manifest,
                        fresh,
                    )
                )

            capture = (
                wrapper._capture_built_cohort_candidate_expansion_source_binding_plan_witnesses
            )
            with capture() as captured:
                captured.append(
                    object.__new__(
                        wrapper._FreshCohortSourceBindingPlanWitness
                    )
                )
                self.assertIsNone(
                    wrapper._consume_fresh_cohort_source_binding_plan(
                        manifest,
                        baseline.binding_result.plan,
                    )
                )

    def test_fresh_result_witness_is_identity_bound_single_use_and_poison_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            baseline = _result(root)
            manifest = SimpleNamespace(
                manifest_id=MANIFEST_ID,
                output_directory=root,
            )
            with (
                patch.object(wrapper, "CohortManifest", object),
                patch.object(
                    wrapper,
                    "_rebuild_cohort_candidate_expansion",
                    return_value=(baseline.inventory, baseline.expansion_plan),
                ),
                wrapper._capture_built_cohort_candidate_expansion_source_binding_witnesses(),
            ):
                fresh = wrapper.build_cohort_candidate_expansion_source_binding(
                    manifest
                )
                self.assertIs(
                    fresh.binding_result.plan,
                    wrapper._consume_fresh_cohort_source_binding(fresh),
                )
                self.assertIsNone(
                    wrapper._consume_fresh_cohort_source_binding(fresh)
                )

            with wrapper._capture_built_cohort_candidate_expansion_source_binding_witnesses() as captured:
                captured.append(
                    object.__new__(wrapper._FreshCohortSourceBindingWitness)
                )
                self.assertIsNone(
                    wrapper._consume_fresh_cohort_source_binding(baseline)
                )

    def test_dry_run_rebuild_orchestration_never_publishes_or_collects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dry = _result(root)
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, output_directory=root)
            with (
                patch.object(wrapper, "CohortManifest", object),
                patch.object(
                    wrapper,
                    "_rebuild_cohort_candidate_expansion",
                    return_value=(dry.inventory, dry.expansion_plan),
                ) as replay,
                patch.object(wrapper, "write_candidate_expansion_source_binding_plan") as writer,
            ):
                result = wrapper.build_cohort_candidate_expansion_source_binding(manifest)

        self.assertEqual("dry-run-read-only", result.mode)
        self.assertEqual("not-requested", result.to_mapping()["output"]["status"])
        self.assertFalse(result.to_mapping()["claim_boundary"]["acquisition_executed"])
        replay.assert_called_once()
        writer.assert_not_called()

    def test_public_result_replays_and_cannot_claim_manifest_origin_or_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = _result(Path(directory).resolve())
            mapping = result.to_mapping()

        self.assertTrue(mapping["inventory"]["retained_inventory_replay_validated"])
        self.assertFalse(mapping["source_trust"]["external_manifest_store_origin_authenticated"])
        self.assertNotIn("store_path", str(mapping))
        self.assertNotIn("lab.sqlite3", str(mapping))
        with self.assertRaises(wrapper.CohortCandidateExpansionSourceBindingError):
            replace(
                result,
                manifest_id=semantic_id("chess-cohort-manifest-v1", {"fake": True}),
            )

    def test_each_public_emission_performs_one_complete_binding_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = _result(Path(directory).resolve())
            original = wrapper.validate_candidate_expansion_source_binding_result
            with patch.object(
                wrapper,
                "validate_candidate_expansion_source_binding_result",
                wraps=original,
            ) as replay:
                mapping = result.to_mapping()
                self.assertEqual(1, replay.call_count)
                self.assertEqual(result._unchecked_result_id, mapping["result_id"])

                replay.reset_mock()
                self.assertEqual("dry-run-read-only", result.mode)
                self.assertEqual(1, replay.call_count)

                replay.reset_mock()
                self.assertEqual(result._unchecked_result_id, result.result_id)
                self.assertEqual(1, replay.call_count)

    def test_object_new_and_arbitrary_bytes_cannot_emit_a_public_semantic_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = _result(Path(directory).resolve())
            forged = object.__new__(wrapper.CohortCandidateExpansionSourceBindingResult)
            for name, value in {
                "manifest_id": result.manifest_id,
                "inventory": result.inventory,
                "expansion_policy": result.expansion_policy,
                "expansion_plan": result.expansion_plan,
                "binding_policy": result.binding_policy,
                "binding_result": result.binding_result,
                "file_receipt": result.file_receipt,
                "write_output": True,
            }.items():
                object.__setattr__(forged, name, value)
            for claim in (lambda: forged.to_mapping(), lambda: forged.result_id, lambda: forged.mode):
                with self.assertRaises(wrapper.CohortCandidateExpansionSourceBindingError):
                    claim()
            arbitrary = result.file_receipt.path
            arbitrary.write_bytes(b"arbitrary mode-0600 bytes\n")
            arbitrary.chmod(0o600)
            receipt = wrapper.CandidateExpansionSourceBindingFileReceipt(
                path=arbitrary,
                status="verified-present",
                sha256=hashlib.sha256(arbitrary.read_bytes()).hexdigest(),
                byte_count=arbitrary.stat().st_size,
            )
            self.assertNotIn("plan_id", receipt.to_mapping())
            self.assertNotIn("artifact_id", receipt.to_mapping())
            with self.assertRaises(wrapper.CohortCandidateExpansionSourceBindingError):
                replace(result, file_receipt=receipt, write_output=True)

            nonexistent = wrapper.CandidateExpansionSourceBindingFileReceipt(
                path=result.file_receipt.path,
                status="not-requested",
                sha256=result.file_receipt.sha256,
                byte_count=result.file_receipt.byte_count,
            )
            bypassed_receipt = object.__new__(
                wrapper.CandidateExpansionSourceBindingFileReceipt
            )
            for name, value in {
                "path": nonexistent.path,
                "status": "verified-present",
                "sha256": nonexistent.sha256,
                "byte_count": nonexistent.byte_count,
            }.items():
                object.__setattr__(bypassed_receipt, name, value)
            for claim in (
                lambda: bypassed_receipt.to_mapping(),
                lambda: bypassed_receipt.receipt_id,
                lambda: replace(result, file_receipt=bypassed_receipt, write_output=True),
            ):
                with self.assertRaises(wrapper.CohortCandidateExpansionSourceBindingError):
                    claim()

    def test_actual_writer_is_exposed_only_as_verified_present(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = _result(Path(directory).resolve())
            outcome = write_candidate_expansion_source_binding_plan(
                result.file_receipt.path,
                result.binding_result.plan,
            )
            receipt = wrapper._completed_receipt(outcome)
            published = replace(result, file_receipt=receipt, write_output=True)
            mapping = published.to_mapping()

        self.assertEqual("verified-present", mapping["output"]["status"])
        self.assertTrue(mapping["output"]["write_requested"])
        self.assertNotIn("created", mapping["output"].values())
        self.assertNotIn("reused", mapping["output"].values())


if __name__ == "__main__":
    unittest.main()
