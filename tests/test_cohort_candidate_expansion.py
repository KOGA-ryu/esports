from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.canonical import semantic_id
from probability_lab.candidate_expansion import (
    build_candidate_expansion_plan,
    render_candidate_expansion_plan_bytes,
    write_candidate_expansion_plan,
)
from probability_lab.candidate_inventory import build_game_candidate_inventory
from probability_lab import cohort_candidate_expansion as cohort_expansion
from test_candidate_inventory import MANIFEST_ID, _acquisitions


def _dry_result(root: Path, *, manifest_id: str = MANIFEST_ID):
    inventory = build_game_candidate_inventory(
        tuple(
            replace(item, manifest_id=manifest_id)
            for item in _acquisitions(root / "lab.sqlite3")
        ),
        manifest_id=manifest_id,
    )
    plan = build_candidate_expansion_plan(inventory)
    raw = render_candidate_expansion_plan_bytes(plan)
    output = root / (
        "candidate-expansion-plan-"
        f"{plan.artifact_id.rsplit(':', 1)[1]}.json"
    )
    receipt = cohort_expansion.CandidateExpansionFileReceipt(
        path=output,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )
    result = cohort_expansion.CohortCandidateExpansionResult(
        manifest_id=manifest_id,
        inventory=inventory,
        policy=plan.policy,
        plan=plan,
        file_receipt=receipt,
        write_output=False,
    )
    return result, raw, output


class CohortCandidateExpansionTests(unittest.TestCase):
    def test_workflow_dry_run_never_calls_writer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dry, _, _ = _dry_result(root)
            manifest = SimpleNamespace(
                manifest_id=MANIFEST_ID,
                output_directory=root,
            )
            inventory_result = SimpleNamespace(inventory=dry.inventory)
            with (
                patch.object(cohort_expansion, "CohortManifest", object),
                patch.object(
                    cohort_expansion,
                    "build_cohort_game_candidate_inventory",
                    return_value=inventory_result,
                ),
                patch.object(
                    cohort_expansion,
                    "write_candidate_expansion_plan",
                ) as writer,
            ):
                result = cohort_expansion.build_cohort_candidate_expansion(manifest)

            self.assertEqual("dry-run-read-only", result.mode)
            self.assertFalse(result.file_receipt.path.exists())
            writer.assert_not_called()

    def test_dry_result_is_compact_zero_write_and_source_trust_is_conservative(self) -> None:
        fake_manifest_id = semantic_id(
            "chess-cohort-manifest-v1", {"declared_only": True}
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            result, _, output = _dry_result(root, manifest_id=fake_manifest_id)
            mapping = result.to_mapping()

        self.assertFalse(output.exists())
        self.assertEqual("dry-run-read-only", mapping["mode"])
        self.assertFalse(mapping["output"]["write_requested"])
        self.assertEqual("not-requested", mapping["output"]["status"])
        self.assertFalse(
            mapping["source_trust"]["external_manifest_store_origin_authenticated"]
        )
        self.assertTrue(
            mapping["source_trust"]["retained_inventory_and_plan_replay_validated"]
        )
        self.assertNotIn("ranked_units", mapping["plan"])

    def test_arbitrary_bytes_are_only_a_file_receipt_and_result_rejects_them(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            result, _, output = _dry_result(root)
            arbitrary = b"arbitrary direct bytes, not a canonical plan\n"
            output.write_bytes(arbitrary)
            output.chmod(0o600)
            receipt = cohort_expansion.CandidateExpansionFileReceipt(
                path=output,
                status="verified-present",
                sha256=hashlib.sha256(arbitrary).hexdigest(),
                byte_count=len(arbitrary),
            )
            self.assertNotIn("plan_id", receipt.to_mapping())
            self.assertNotIn("artifact_id", receipt.to_mapping())
            with self.assertRaisesRegex(
                cohort_expansion.CohortCandidateExpansionError,
                "digest/size",
            ):
                cohort_expansion.CohortCandidateExpansionResult(
                    manifest_id=MANIFEST_ID,
                    inventory=result.inventory,
                    policy=result.policy,
                    plan=result.plan,
                    file_receipt=receipt,
                    write_output=True,
                )

    def test_object_new_cannot_emit_false_receipt_or_result_claims(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            result, raw, output = _dry_result(root)
            receipt = object.__new__(cohort_expansion.CandidateExpansionFileReceipt)
            for name, value in {
                "path": output,
                "status": "verified-present",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "byte_count": len(raw),
            }.items():
                object.__setattr__(receipt, name, value)
            with self.assertRaises(cohort_expansion.CohortCandidateExpansionError):
                receipt.to_mapping()
            with self.assertRaises(cohort_expansion.CohortCandidateExpansionError):
                _ = receipt.receipt_id

            forged = object.__new__(cohort_expansion.CohortCandidateExpansionResult)
            for name, value in {
                "manifest_id": result.manifest_id,
                "inventory": result.inventory,
                "policy": result.policy,
                "plan": result.plan,
                "file_receipt": receipt,
                "write_output": True,
            }.items():
                object.__setattr__(forged, name, value)
            for claim in (
                lambda: forged.to_mapping(),
                lambda: forged.result_id,
                lambda: forged.mode,
            ):
                with self.assertRaises(cohort_expansion.CohortCandidateExpansionError):
                    claim()

    def test_actual_writer_is_exposed_only_as_verified_present(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dry, _, output = _dry_result(root)
            outcome = write_candidate_expansion_plan(output, dry.plan)
            receipt = cohort_expansion._completed_receipt(outcome)
            result = cohort_expansion.CohortCandidateExpansionResult(
                manifest_id=MANIFEST_ID,
                inventory=dry.inventory,
                policy=dry.policy,
                plan=dry.plan,
                file_receipt=receipt,
                write_output=True,
            )
            mapping = result.to_mapping()

        self.assertEqual("verified-present", mapping["output"]["status"])
        self.assertTrue(mapping["output"]["write_requested"])
        self.assertNotIn("created", mapping["output"].values())
        self.assertNotIn("reused", mapping["output"].values())


if __name__ == "__main__":
    unittest.main()
