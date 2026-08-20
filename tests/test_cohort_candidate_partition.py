from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import cohort_candidate_partition as wrapper
from probability_lab.candidate_inventory import build_game_candidate_inventory
from test_candidate_inventory import MANIFEST_ID, _acquisitions


UTC = timezone.utc


def _spec() -> wrapper.CohortCandidatePartitionSpec:
    return wrapper.CohortCandidatePartitionSpec(
        development_start_utc=datetime(2025, 1, 1, tzinfo=UTC),
        development_end_utc=datetime(2025, 1, 2, tzinfo=UTC),
        holdout_start_utc=datetime(2025, 1, 2, tzinfo=UTC),
        holdout_end_utc=datetime(2025, 1, 4, tzinfo=UTC),
        minimum_distinct_players=1,
        minimum_distinct_pairs=1,
        minimum_event_days=1,
    )


def _result(root: Path):
    inventory = build_game_candidate_inventory(
        _acquisitions(root / "lab.sqlite3", same_context_second_rated=True),
        manifest_id=MANIFEST_ID,
    )
    spec = _spec()
    policy, dependence_policy = spec.bind(inventory)
    partition = dependence_policy.partition
    audit = __import__("probability_lab.candidate_partition", fromlist=["build_candidate_dependence_audit"]).build_candidate_dependence_audit(dependence_policy)
    artifact = __import__("probability_lab.candidate_partition", fromlist=["build_candidate_partition_planning_artifact"]).build_candidate_partition_planning_artifact(partition, audit)
    raw = __import__("probability_lab.candidate_partition", fromlist=["render_candidate_partition_planning_artifact_bytes"]).render_candidate_partition_planning_artifact_bytes(artifact)
    receipt = wrapper.CandidatePartitionFileReceipt(
        root / f"candidate-partition-planning-{artifact.artifact_id.rsplit(':', 1)[1]}.json",
        "not-requested",
        hashlib.sha256(raw).hexdigest(),
        len(raw),
    )
    return wrapper.CohortCandidatePartitionResult(
        MANIFEST_ID,
        inventory,
        spec,
        partition,
        audit,
        artifact,
        receipt,
    )


class CohortCandidatePartitionTests(unittest.TestCase):
    def test_dry_run_manifest_orchestration_replays_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = _result(Path(directory).resolve())
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, output_directory=Path(directory).resolve())
            inventory_result = SimpleNamespace(inventory=result.inventory)
            with (
                patch.object(wrapper, "CohortManifest", object),
                patch.object(wrapper, "build_cohort_game_candidate_inventory", return_value=inventory_result) as replay,
                patch.object(wrapper, "write_candidate_partition_planning_artifact") as writer,
            ):
                rebuilt = wrapper.build_cohort_candidate_partition(manifest, spec=result.spec)

        self.assertEqual("dry-run-read-only", rebuilt.mode)
        self.assertEqual("not_estimated", rebuilt.dependence_audit.to_mapping()["claim_boundary"]["effective_sample_size_status"])
        self.assertFalse(rebuilt.to_mapping()["claim_boundary"]["training_rows_constructed"])
        self.assertEqual(
            "retrospective_seen_outcomes_unverifiable",
            rebuilt.to_mapping()["claim_boundary"]["holdout_consumption_status"],
        )
        replay.assert_called_once()
        writer.assert_not_called()

    def test_result_complete_replay_and_object_new_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = _result(Path(directory).resolve())
        mapping = result.to_mapping()
        self.assertFalse(mapping["source_trust"]["external_manifest_store_origin_authenticated"])
        self.assertEqual("not-requested", mapping["output"]["status"])
        with self.assertRaises(wrapper.CohortCandidatePartitionError):
            replace(result, dependence_audit=replace(result.dependence_audit, largest_pair_game_count=0)).to_mapping()
        forged_receipt = object.__new__(wrapper.CandidatePartitionFileReceipt)
        for name, value in {
            "path": result.file_receipt.path,
            "status": "verified-present",
            "sha256": result.file_receipt.sha256,
            "byte_count": result.file_receipt.byte_count,
        }.items():
            object.__setattr__(forged_receipt, name, value)
        with self.assertRaises(wrapper.CohortCandidatePartitionError):
            forged_receipt.to_mapping()
        forged = object.__new__(wrapper.CohortCandidatePartitionResult)
        for name, value in {
            "manifest_id": result.manifest_id,
            "inventory": result.inventory,
            "spec": result.spec,
            "partition": result.partition,
            "dependence_audit": result.dependence_audit,
            "artifact": result.artifact,
            "file_receipt": forged_receipt,
            "write_output": True,
        }.items():
            object.__setattr__(forged, name, value)
        with self.assertRaises(wrapper.CohortCandidatePartitionError):
            forged.to_mapping()

    def test_source_free_spec_loader_is_direct_canonical_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            spec = _spec()
            path = root / "partition-spec.json"
            raw = (json.dumps(spec.to_mapping(), sort_keys=True, separators=(",", ":")) + "\n").encode()
            path.write_bytes(raw)
            path.chmod(0o600)
            self.assertEqual(spec, wrapper.load_cohort_candidate_partition_spec(path))
            payload = spec.to_mapping()
            payload["spec_id"] = "cohort-candidate-partition-spec-v1:" + "0" * 64
            with self.assertRaises(wrapper.CohortCandidatePartitionError):
                wrapper.parse_cohort_candidate_partition_spec(payload)
            path.chmod(0o644)
            with self.assertRaises(wrapper.CohortCandidatePartitionError):
                wrapper.load_cohort_candidate_partition_spec(path)
            forged = object.__new__(wrapper.CohortCandidatePartitionSpec)
            with self.assertRaises(wrapper.CohortCandidatePartitionError):
                forged.to_mapping()

    def test_public_file_receipt_is_bytes_only_and_result_binds_canonical_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            result = _result(root)
            arbitrary = b"arbitrary private bytes\n"
            path = result.file_receipt.path
            path.write_bytes(arbitrary)
            path.chmod(0o600)
            receipt = wrapper.CandidatePartitionFileReceipt(
                path,
                "verified-present",
                hashlib.sha256(arbitrary).hexdigest(),
                len(arbitrary),
            )
            self.assertNotIn("artifact_id", receipt.to_mapping())
            with self.assertRaises(wrapper.CohortCandidatePartitionError):
                wrapper.CohortCandidatePartitionResult(
                    result.manifest_id, result.inventory, result.spec, result.partition,
                    result.dependence_audit, result.artifact, receipt, True,
                )
            path.unlink()
            outcome = __import__(
                "probability_lab.candidate_partition",
                fromlist=["write_candidate_partition_planning_artifact"],
            ).write_candidate_partition_planning_artifact(path, result.artifact)
            published = wrapper.CohortCandidatePartitionResult(
                result.manifest_id,
                result.inventory,
                result.spec,
                result.partition,
                result.dependence_audit,
                result.artifact,
                wrapper._completed_receipt(outcome),
                True,
            )
            self.assertEqual("verified-present", published.to_mapping()["output"]["status"])


if __name__ == "__main__":
    unittest.main()
