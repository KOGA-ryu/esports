from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import hashlib
import os
import stat

from probability_lab import candidate_partition as partition_module
from probability_lab.candidate_inventory import (
    GameCandidateInventory,
    build_game_candidate_inventory,
)
from probability_lab.candidate_partition import (
    CandidatePartitionError,
    CandidatePartitionBounds,
    CandidatePartitionPolicy,
    CandidatePartitionPlanningArtifact,
    ChessDyadicDependencePolicy,
    build_candidate_dependence_audit,
    build_candidate_partition_decision,
    build_candidate_partition_planning_artifact,
    build_retrospective_candidate_partition,
    render_candidate_partition_planning_artifact_bytes,
    render_candidate_dependence_audit_bytes,
    render_retrospective_candidate_partition_bytes,
    validate_candidate_partition_decision,
    validate_candidate_partition_planning_artifact_bytes,
    validate_candidate_partition_planning_artifact_file_receipt,
    validate_candidate_dependence_audit_bytes,
    validate_retrospective_candidate_partition_bytes,
    write_candidate_partition_planning_artifact,
)
from test_candidate_expansion import _variant_acquisitions
from test_candidate_inventory import MANIFEST_ID, _acquisitions


UTC = timezone.utc


def _utc(day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(2025, 1, day, hour, minute, tzinfo=UTC)


def _inventory(path: Path):
    # The second fixture game has proven retrospective history.  The first is
    # retained but not eligible, so the receipt must report it as an exclusion.
    return build_game_candidate_inventory(
        _acquisitions(path, same_context_second_rated=True), manifest_id=MANIFEST_ID
    )


class CandidatePartitionTests(unittest.TestCase):
    def test_half_open_windows_embargo_and_strict_development_label_clock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = _inventory(Path(directory) / "lab.sqlite3")
            label_equal = CandidatePartitionPolicy(
                source_inventory=inventory,
                development_start_utc=_utc(1),
                # The eligible Jan-2 event is in development, but its label is
                # exactly this boundary and must not enter development.
                development_end_utc=_utc(2, 0, 10),
                holdout_start_utc=_utc(2, 0, 10),
                holdout_end_utc=_utc(4),
            )
            receipt = build_retrospective_candidate_partition(label_equal)
            self.assertEqual((), receipt.development_members)
            self.assertIn(
                "development-label-not-strictly-available",
                tuple(item.reason for item in receipt.exclusions),
            )

            # Equality at development end belongs to the later half-open
            # interval; equality at holdout start is holdout, not embargo.
            exact_boundary = CandidatePartitionPolicy(
                source_inventory=inventory,
                development_start_utc=_utc(1),
                development_end_utc=_utc(2),
                holdout_start_utc=_utc(2),
                holdout_end_utc=_utc(4),
                bounds=CandidatePartitionBounds(max_games=2, max_text_bytes=128),
            )
            receipt = build_retrospective_candidate_partition(exact_boundary)
            self.assertEqual(1, len(receipt.holdout_members))
            self.assertEqual((), receipt.embargo_members)

            embargo = CandidatePartitionPolicy(
                source_inventory=inventory,
                development_start_utc=_utc(1),
                development_end_utc=_utc(1, 12),
                holdout_start_utc=_utc(2, 12),
                holdout_end_utc=_utc(4),
                embargo_seconds=24 * 60 * 60,
            )
            receipt = build_retrospective_candidate_partition(embargo)
            self.assertEqual(1, len(receipt.embargo_members))

    def test_dependence_audit_is_outcome_blind_and_never_claims_effective_n(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = _inventory(Path(directory) / "lab.sqlite3")
            policy = CandidatePartitionPolicy(
                source_inventory=inventory,
                development_start_utc=_utc(1),
                development_end_utc=_utc(2, 0, 11),
                holdout_start_utc=_utc(3),
                holdout_end_utc=_utc(4),
            )
            receipt = build_retrospective_candidate_partition(policy)
            dependence = build_candidate_dependence_audit(
                ChessDyadicDependencePolicy(
                    partition=receipt,
                    minimum_distinct_players=3,
                    minimum_distinct_pairs=2,
                    minimum_event_days=2,
                )
            )

        mapping = dependence.to_mapping()
        self.assertEqual(1, mapping["game_count"])
        self.assertEqual("not_estimated", mapping["claim_boundary"]["effective_sample_size_status"])
        self.assertFalse(mapping["claim_boundary"]["fit_unlock"])
        self.assertFalse(mapping["claim_boundary"]["independence_claim"])
        self.assertIn("effective_sample_size_not_estimated", mapping["blockers"])
        self.assertIn("operational_evidence_unavailable", mapping["blockers"])
        self.assertEqual(2, len(mapping["player_game_counts"]))
        self.assertEqual(1, len(mapping["pair_game_counts"]))

    def test_membership_assignment_is_unchanged_when_outcomes_are_permuted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = build_game_candidate_inventory(
                _variant_acquisitions(root / "baseline.sqlite3", flipped=False),
                manifest_id=MANIFEST_ID,
            )
            flipped = build_game_candidate_inventory(
                _variant_acquisitions(root / "flipped.sqlite3", flipped=True),
                manifest_id=MANIFEST_ID,
            )
            policies = tuple(
                CandidatePartitionPolicy(
                    source_inventory=item,
                    development_start_utc=_utc(1),
                    development_end_utc=_utc(2),
                    holdout_start_utc=_utc(2),
                    holdout_end_utc=_utc(4),
                )
                for item in (baseline, flipped)
            )
            receipts = tuple(build_retrospective_candidate_partition(item) for item in policies)

        def assignment(receipt):
            return (
                tuple(item.source_game_id for item in receipt.development_members),
                tuple(item.source_game_id for item in receipt.embargo_members),
                tuple(item.source_game_id for item in receipt.holdout_members),
                tuple((item.member.source_game_id, item.reason) for item in receipt.exclusions),
            )

        self.assertNotEqual(baseline.inventory_id, flipped.inventory_id)
        self.assertEqual(assignment(receipts[0]), assignment(receipts[1]))

    def test_outcome_blind_decision_is_stable_while_source_bound_artifact_is_not(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventories = tuple(
                build_game_candidate_inventory(
                    _variant_acquisitions(root / f"{name}.sqlite3", flipped=flipped),
                    manifest_id=MANIFEST_ID,
                )
                for name, flipped in (("baseline", False), ("flipped", True))
            )
            artifacts = []
            for inventory in inventories:
                partition = build_retrospective_candidate_partition(
                    CandidatePartitionPolicy(
                        source_inventory=inventory,
                        development_start_utc=_utc(1),
                        development_end_utc=_utc(2),
                        holdout_start_utc=_utc(2),
                        holdout_end_utc=_utc(4),
                    )
                )
                audit = build_candidate_dependence_audit(ChessDyadicDependencePolicy(partition=partition))
                artifacts.append(build_candidate_partition_planning_artifact(partition, audit))

        self.assertEqual(artifacts[0].decision.decision_id, artifacts[1].decision.decision_id)
        self.assertNotEqual(artifacts[0].artifact_id, artifacts[1].artifact_id)
        with self.assertRaises(CandidatePartitionError):
            validate_candidate_partition_decision(
                replace(artifacts[0].decision, contract_version="forged")
            )

    def test_combined_artifact_writer_is_direct_no_overwrite_and_exact_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = _inventory(root / "lab.sqlite3")
            partition = build_retrospective_candidate_partition(
                CandidatePartitionPolicy(
                    source_inventory=inventory,
                    development_start_utc=_utc(1),
                    development_end_utc=_utc(2),
                    holdout_start_utc=_utc(2),
                    holdout_end_utc=_utc(4),
                )
            )
            artifact = build_candidate_partition_planning_artifact(
                partition,
                build_candidate_dependence_audit(ChessDyadicDependencePolicy(partition=partition)),
            )
            raw = render_candidate_partition_planning_artifact_bytes(artifact)
            path = root / "partition.json"
            first = write_candidate_partition_planning_artifact(path, artifact)
            second = write_candidate_partition_planning_artifact(path, artifact)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), first.sha256)
            self.assertEqual(first, second)
            self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
            self.assertEqual(raw, validate_candidate_partition_planning_artifact_file_receipt(
                path, expected_sha256=first.sha256, expected_byte_count=first.byte_count
            ))
            self.assertEqual(artifact, validate_candidate_partition_planning_artifact_bytes(path.read_bytes(), replayed=artifact))
            path.write_bytes(b"conflict\n")
            path.chmod(0o600)
            with self.assertRaisesRegex(CandidatePartitionError, "conflicting bytes"):
                write_candidate_partition_planning_artifact(path, artifact)

    def test_direct_writer_rejects_symlink_and_rebound_or_arbitrary_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = _inventory(root / "lab.sqlite3")
            partition = build_retrospective_candidate_partition(
                CandidatePartitionPolicy(
                    source_inventory=inventory,
                    development_start_utc=_utc(1), development_end_utc=_utc(2),
                    holdout_start_utc=_utc(2), holdout_end_utc=_utc(4),
                )
            )
            artifact = build_candidate_partition_planning_artifact(
                partition, build_candidate_dependence_audit(ChessDyadicDependencePolicy(partition=partition))
            )
            target = root / "target.json"
            linked = root / "linked.json"
            target.write_bytes(b"arbitrary\n")
            target.chmod(0o600)
            os.symlink(target, linked)
            with self.assertRaises(CandidatePartitionError):
                write_candidate_partition_planning_artifact(linked, artifact)
            with self.assertRaises(CandidatePartitionError):
                validate_candidate_partition_planning_artifact_file_receipt(
                    target,
                    expected_sha256=hashlib.sha256(b"different\n").hexdigest(),
                    expected_byte_count=len(b"different\n"),
                )
            # A predictable poisoned staging name is never followed or reused.
            stage = root / ".poisoned.json.poison.tmp"
            os.symlink(target, stage)
            with patch.object(partition_module.secrets, "token_hex", return_value="poison"):
                with self.assertRaisesRegex(CandidatePartitionError, "staging name"):
                    write_candidate_partition_planning_artifact(root / "poisoned.json", artifact)
            self.assertTrue(stage.is_symlink())
            with patch.object(partition_module, "_partition_binding_matches", return_value=False):
                with self.assertRaises(CandidatePartitionError):
                    write_candidate_partition_planning_artifact(root / "rebound.json", artifact)
            self.assertFalse((root / "rebound.json").exists())
            forged = object.__new__(CandidatePartitionPlanningArtifact)
            forged_decision = object.__new__(type(build_candidate_partition_decision(partition)))
            for name, value in {
                "partition": partition,
                "development_source_game_ids": (),
                "embargo_source_game_ids": (),
                "holdout_source_game_ids": (),
                "exclusions": (),
                "contract_version": "forged",
            }.items():
                object.__setattr__(forged_decision, name, value)
            for name, value in {
                "partition": partition,
                "dependence_audit": build_candidate_dependence_audit(ChessDyadicDependencePolicy(partition=partition)),
                "decision": forged_decision,
                "contract_version": partition_module.CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION,
            }.items():
                object.__setattr__(forged, name, value)
            with self.assertRaises(CandidatePartitionError):
                forged.to_mapping()

    def test_public_receipts_replay_and_bytes_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = _inventory(Path(directory) / "lab.sqlite3")
            receipt = build_retrospective_candidate_partition(
                CandidatePartitionPolicy(
                    source_inventory=inventory,
                    development_start_utc=_utc(1),
                    development_end_utc=_utc(2),
                    holdout_start_utc=_utc(2),
                    holdout_end_utc=_utc(4),
                    bounds=CandidatePartitionBounds(max_games=2, max_text_bytes=128),
                )
            )
            audit = build_candidate_dependence_audit(
                ChessDyadicDependencePolicy(partition=receipt)
            )
            raw_receipt = render_retrospective_candidate_partition_bytes(receipt)
            raw_audit = render_candidate_dependence_audit_bytes(audit)

        forged_receipt = replace(receipt, holdout_members=())
        with self.assertRaises(CandidatePartitionError):
            forged_receipt.to_mapping()
        forged_audit = replace(audit, largest_pair_game_count=0)
        with self.assertRaises(CandidatePartitionError):
            forged_audit.to_mapping()
        self.assertFalse(hasattr(receipt.holdout_members[0], "to_mapping"))
        with self.assertRaises(CandidatePartitionError):
            validate_retrospective_candidate_partition_bytes(raw_receipt + b" ", replayed=receipt)
        with self.assertRaises(CandidatePartitionError):
            validate_candidate_dependence_audit_bytes(raw_audit + b" ", replayed=audit)

        invalid_raws = (
            b"[" + b",".join(b"0" for _ in range(17)) + b"]\n",
            b'{"x":"' + b"x" * 129 + b'"}\n',
            b'{"x":1,"x":2}\n',
            b'{"x":NaN}\n',
            b"[" * 33 + b"0" + b"]" * 33 + b"\n",
            b'{"x":' + b"9" * 5_000 + b"}\n",
        )
        for raw in invalid_raws:
            with patch.object(
                partition_module,
                "render_retrospective_candidate_partition_bytes",
            ) as render:
                with self.assertRaises(CandidatePartitionError):
                    validate_retrospective_candidate_partition_bytes(raw, replayed=receipt)
                render.assert_not_called()
        with patch.object(
            partition_module,
            "render_candidate_dependence_audit_bytes",
        ) as render:
            with self.assertRaises(CandidatePartitionError):
                validate_candidate_dependence_audit_bytes(invalid_raws[0], replayed=audit)
            render.assert_not_called()

        empty_policy = object.__new__(type(receipt.policy))
        empty_receipt = object.__new__(type(receipt))
        empty_audit = object.__new__(type(audit))
        with self.assertRaises(CandidatePartitionError):
            empty_policy.to_mapping()
        with self.assertRaises(CandidatePartitionError):
            _ = empty_policy.policy_id
        fake_inventory_policy = CandidatePartitionPolicy(
            source_inventory=object.__new__(GameCandidateInventory),
            development_start_utc=_utc(1),
            development_end_utc=_utc(2),
            holdout_start_utc=_utc(2),
            holdout_end_utc=_utc(4),
        )
        with self.assertRaises(CandidatePartitionError):
            fake_inventory_policy.to_mapping()
        with self.assertRaises(CandidatePartitionError):
            empty_receipt.to_mapping()
        with self.assertRaises(CandidatePartitionError):
            empty_audit.to_mapping()

    def test_call_local_partition_reuse_never_trusts_equal_but_distinct_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            inventory = _inventory(Path(directory) / "lab.sqlite3")
            partition = build_retrospective_candidate_partition(
                CandidatePartitionPolicy(
                    source_inventory=inventory,
                    development_start_utc=_utc(1),
                    development_end_utc=_utc(2),
                    holdout_start_utc=_utc(2),
                    holdout_end_utc=_utc(4),
                )
            )
            audit = build_candidate_dependence_audit(
                ChessDyadicDependencePolicy(partition=partition)
            )
            artifact = build_candidate_partition_planning_artifact(
                partition,
                audit,
            )

        equal_partition = replace(partition)
        equal_audit = replace(
            audit,
            policy=replace(audit.policy, partition=equal_partition),
        )
        self.assertEqual(
            artifact.to_mapping(),
            build_candidate_partition_planning_artifact(
                partition,
                equal_audit,
            ).to_mapping(),
        )

        forged_policy = replace(
            partition.policy,
            source_inventory=object.__new__(GameCandidateInventory),
        )
        forged_partition = replace(partition, policy=forged_policy)
        forged_audit = replace(
            audit,
            policy=replace(audit.policy, partition=forged_partition),
        )
        with self.assertRaises(CandidatePartitionError):
            replace(artifact, dependence_audit=forged_audit).to_mapping()
        with self.assertRaises(CandidatePartitionError):
            replace(
                artifact,
                decision=replace(artifact.decision, partition=forged_partition),
            ).to_mapping()
