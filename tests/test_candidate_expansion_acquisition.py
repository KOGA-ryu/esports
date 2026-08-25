from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import candidate_expansion_acquisition as acquisition_module
from probability_lab import candidate_expansion_source_binding as binding_module
from probability_lab.candidate_expansion import build_candidate_expansion_plan
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionError,
    CandidateExpansionAcquisitionPermissions,
    CandidateExpansionAcquisitionPlan,
    CandidateExpansionAcquisitionPolicy,
    CandidateExpansionAcquisitionResult,
    execute_candidate_expansion_acquisition,
    load_candidate_expansion_acquisition_policy,
    load_candidate_expansion_store_destinations,
    plan_candidate_expansion_acquisition,
    render_candidate_expansion_acquisition_policy_bytes,
)
from probability_lab.candidate_inventory import build_game_candidate_inventory
from probability_lab.chesscom import ChessComRequest
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)

from test_candidate_expansion import _variant_acquisitions
from test_candidate_expansion_source_binding import (
    _bundle,
    _inventory,
    _source_plan,
)
from test_candidate_inventory import MANIFEST_ID
from test_performance_evidence import RETRIEVED, USERNAME
from test_performance_source_contracts import (
    _SequenceClient,
    _first_pgn_only,
    _mixed_json,
)


def _snapshot(root: Path) -> tuple[tuple[str, int, str], ...]:
    return tuple(
        (
            str(path.relative_to(root)),
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )


def _replace_username(raw: bytes, username: str) -> bytes:
    return raw.replace(USERNAME.encode("utf-8"), username.encode("utf-8"))


def _fixture(root: Path):
    source = _source_plan(root)
    selected = tuple(
        item
        for item in source.ranked_units
        if item.selection_status == "selected"
    )
    paths = {
        item.player_id: (root / f"{item.player_id}.sqlite3").resolve()
        for item in selected
    }
    checkpoints = (root / "checkpoints").resolve()
    checkpoints.mkdir(mode=0o700)
    return source, selected, paths, {}, checkpoints


class CandidateExpansionAcquisitionTests(unittest.TestCase):
    def test_bounded_directory_names_rewinds_advanced_descriptor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            child_name = "raw"
            (root / child_name).mkdir()
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with os.scandir(descriptor) as entries:
                    self.assertEqual([child_name], [entry.name for entry in entries])
                self.assertEqual(
                    (child_name,),
                    acquisition_module._bounded_directory_names(
                        descriptor,
                        maximum=1,
                        field_name="advanced test directory",
                    ),
                )
            finally:
                os.close(descriptor)

    def test_missing_store_destinations_are_zero_write_dry_and_created_only_live(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected = tuple(
                item
                for item in source.ranked_units
                if item.selection_status == "selected"
            )
            paths = {
                item.player_id: (root / f"new-{item.player_id}.sqlite3").resolve()
                for item in selected
            }
            checkpoints = (root / "checkpoints").resolve()
            checkpoints.mkdir(mode=0o700)

            dry = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )
            self.assertTrue(all(not path.exists() for path in paths.values()))
            self.assertTrue(
                all(item.action == "collect_fixed_month" for item in dry.plan.actions)
            )

            def collector_factory(player_id: str, store_path: Path):
                return ChessComStandardSubsetCollector(
                    _SequenceClient(
                        [
                            _replace_username(_mixed_json(), player_id),
                            _replace_username(_first_pgn_only(), player_id),
                        ]
                    ),  # type: ignore[arg-type]
                    ChessComStandardSubsetEvidenceStore(store_path),
                    clock=lambda: RETRIEVED,
                )

            collected = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                    allow_network=True,
                ),
                collector_factory=collector_factory,
            )
            self.assertTrue(all(path.is_file() for path in paths.values()))
            self.assertTrue(
                all(
                    item.action == "checkpoint_verified"
                    for item in collected.plan.actions
                )
            )

    def test_outcome_permutation_preserves_decision_but_not_source_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            baseline = build_candidate_expansion_plan(
                build_game_candidate_inventory(
                    _variant_acquisitions(root / "baseline.sqlite3", flipped=False),
                    manifest_id=MANIFEST_ID,
                )
            )
            flipped = build_candidate_expansion_plan(
                build_game_candidate_inventory(
                    _variant_acquisitions(root / "flipped.sqlite3", flipped=True),
                    manifest_id=MANIFEST_ID,
                )
            )
            selected_players = {
                item.player_id
                for item in baseline.ranked_units
                if item.selection_status == "selected"
            }
            paths = {
                player: (root / f"{player}.sqlite3").resolve()
                for player in selected_players
            }
            for path in paths.values():
                ChessComStandardSubsetEvidenceStore(path)
            checkpoints = (root / "checkpoints").resolve()
            checkpoints.mkdir(mode=0o700)
            first = plan_candidate_expansion_acquisition(
                baseline,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )
            second = plan_candidate_expansion_acquisition(
                flipped,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )

            self.assertEqual(baseline.plan_id, flipped.plan_id)
            self.assertEqual(first.plan_id, second.plan_id)
            self.assertNotEqual(first.artifact_id, second.artifact_id)

    def test_dry_run_is_fixed_month_zero_write_and_path_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, selected, paths, _, checkpoints = _fixture(root)
            before = _snapshot(root)

            result = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                collector_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("dry run constructed collector")
                ),
            )
            repeated = plan_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=dict(reversed(tuple(paths.items()))),
            )
            mapping = result.to_mapping()

            self.assertEqual(before, _snapshot(root))
            self.assertEqual("dry-run-read-only", result.mode)
            self.assertEqual(result.plan.plan_id, repeated.plan_id)
            self.assertEqual(result.plan.artifact_id, repeated.artifact_id)
            self.assertEqual(
                ("collect_fixed_month",) * len(selected),
                tuple(item.action for item in result.plan.actions),
            )
            self.assertFalse(
                mapping["plan"]["claim_boundary"]["latest_month_request_used"]
            )
            self.assertFalse(
                mapping["claim_boundary"]["cohort_source_intent_emitted"]
            )
            rendered = json.dumps(mapping, sort_keys=True)
            self.assertNotIn(str(root), rendered)
            self.assertNotIn("store_locator", rendered)

    def test_explicit_collection_checkpoints_exact_bundles_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, selected, paths, _, checkpoints = _fixture(root)
            requests: list[tuple[str, str]] = []

            def collector_factory(
                player_id: str,
                store_path: Path,
            ) -> ChessComStandardSubsetCollector:
                client = _SequenceClient(
                    [
                        _replace_username(_mixed_json(), player_id),
                        _replace_username(_first_pgn_only(), player_id),
                    ]
                )
                original = client.fetch_once

                def recording(
                    request: ChessComRequest,
                    *,
                    attempt: int,
                ):
                    requests.append((player_id, request.kind.value))
                    return original(request, attempt=attempt)

                client.fetch_once = recording  # type: ignore[method-assign]
                return ChessComStandardSubsetCollector(
                    client,  # type: ignore[arg-type]
                    ChessComStandardSubsetEvidenceStore(store_path),
                    clock=lambda: RETRIEVED,
                )

            result = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                    allow_network=True,
                ),
                collector_factory=collector_factory,
            )
            mapping = result.to_mapping()

            self.assertEqual(
                [
                    (item.player_id, "month_json")
                    for item in selected
                ]
                + [
                    (item.player_id, "month_pgn")
                    for item in selected
                ],
                sorted(requests, key=lambda item: (item[1], item[0])),
            )
            self.assertTrue(
                all(item.action == "checkpoint_verified" for item in result.plan.actions)
            )
            checkpoint_files = sorted(checkpoints.glob("*.json"))
            self.assertEqual(len(selected), len(checkpoint_files))
            self.assertTrue(
                all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in checkpoint_files)
            )
            self.assertEqual(len(selected), len(mapping["selection_candidates"]))
            self.assertTrue(
                all(
                    item["status"] == "review-and-freeze-exact-selection"
                    for item in mapping["selection_candidates"]
                )
            )
            self.assertFalse(
                mapping["claim_boundary"]["historical_network_execution_claimed"]
            )
            self.assertFalse(
                mapping["claim_boundary"]["source_store_write_history_claimed"]
            )
            for path in paths.values():
                self.assertFalse(Path(f"{path}-wal").exists())
                self.assertFalse(Path(f"{path}-shm").exists())
                self.assertFalse(Path(f"{path}-journal").exists())

            before_resume = _snapshot(root)
            resumed = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                    allow_network=True,
                ),
                collector_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("checkpoint resume attempted network")
                ),
            )
            self.assertEqual(before_resume, _snapshot(root))
            self.assertEqual(result.plan.artifact_id, resumed.plan.artifact_id)

    def test_source_write_without_network_freezes_one_available_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)

            def collector_factory(player_id: str, _path: Path):
                return ChessComStandardSubsetCollector(
                    _SequenceClient(
                        [
                            _replace_username(_mixed_json(), player_id),
                            _replace_username(_first_pgn_only(), player_id),
                        ]
                    ),  # type: ignore[arg-type]
                    ChessComStandardSubsetEvidenceStore(_path),
                    clock=lambda: RETRIEVED,
                )

            execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                    allow_network=True,
                ),
                collector_factory=collector_factory,
            )
            for path in checkpoints.glob("*.json"):
                path.unlink()
            result = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                ),
                collector_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("available bundle attempted network")
                ),
            )

            self.assertTrue(
                all(item.action == "checkpoint_verified" for item in result.plan.actions)
            )

    def test_missing_month_without_network_remains_typed_blocked_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)
            result = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                ),
                collector_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("network-disabled progress opened collector")
                ),
            )

            self.assertEqual(
                "source-checkpoint-progress-blocked-after-explicit-request",
                result.mode,
            )
            self.assertTrue(
                all(item.action == "collect_fixed_month" for item in result.plan.actions)
            )
            self.assertEqual([], result.to_mapping()["selection_candidates"])

    def test_public_replay_rejects_replace_object_new_and_checkpoint_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)
            plan = plan_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )
            action = plan.actions[0]
            forged_action = replace(
                action,
                action="blocked_store_unbound",
                blockers=("operator_store_binding_required",),
            )
            forged_plan = replace(
                plan,
                actions=(forged_action, *plan.actions[1:]),
            )
            with self.assertRaisesRegex(
                CandidateExpansionAcquisitionError,
                "differs from complete source/checkpoint replay",
            ):
                forged_plan.to_mapping()

            valid = CandidateExpansionAcquisitionResult(
                plan=plan,
                permissions=CandidateExpansionAcquisitionPermissions(),
            )
            bypassed = object.__new__(CandidateExpansionAcquisitionResult)
            object.__setattr__(bypassed, "plan", forged_plan)
            object.__setattr__(bypassed, "permissions", valid.permissions)
            for public_claim in (
                lambda: bypassed.to_mapping(),
                lambda: bypassed.result_id,
                lambda: bypassed.mode,
            ):
                with self.assertRaises(CandidateExpansionAcquisitionError):
                    public_claim()

    def test_multiple_existing_corrections_block_collection_and_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected = tuple(
                item
                for item in source.ranked_units
                if item.selection_status == "selected"
            )
            paths = {
                item.player_id: (root / f"{item.player_id}.sqlite3").resolve()
                for item in selected
            }
            for path in paths.values():
                path.write_bytes(b"synthetic nonempty store")
            checkpoints = (root / "checkpoints").resolve()
            checkpoints.mkdir(mode=0o700)

            def reader(_path, *, username, year, month, max_bundles):
                unit = next(item for item in selected if item.player_id == username)
                return _inventory(
                    username,
                    unit.month,
                    _bundle(username, unit.month, "a"),
                    _bundle(username, unit.month, "e"),
                )

            with patch.object(
                binding_module,
                "read_trusted_chesscom_bundle_inventory",
                side_effect=reader,
            ):
                result = execute_candidate_expansion_acquisition(
                    source,
                    checkpoint_directory=checkpoints,
                    operator_store_bindings=paths,
                    permissions=CandidateExpansionAcquisitionPermissions(
                        allow_source_writes=True,
                        allow_network=True,
                    ),
                    collector_factory=lambda *_: (_ for _ in ()).throw(
                        AssertionError("ambiguous correction attempted collection")
                    ),
                )
                mapping = result.to_mapping()

            self.assertTrue(
                all(
                    item.action == "blocked_ambiguous_corrections"
                    for item in result.plan.actions
                )
            )
            self.assertEqual([], mapping["selection_candidates"])
            self.assertEqual(
                "source-checkpoint-progress-blocked-after-explicit-request",
                mapping["mode"],
            )

    def test_policy_loader_requires_direct_mode_0600_canonical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            policy = CandidateExpansionAcquisitionPolicy()
            path = root / "policy.json"
            raw = render_candidate_expansion_acquisition_policy_bytes(policy)
            path.write_bytes(raw)
            path.chmod(0o600)
            self.assertEqual(policy, load_candidate_expansion_acquisition_policy(path))

            path.write_bytes(json.dumps(policy._content_mapping()).encode())
            with self.assertRaises(CandidateExpansionAcquisitionError):
                load_candidate_expansion_acquisition_policy(path)

    def test_policy_loader_rejects_duplicate_nonfinite_deep_and_huge_integer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "policy.json"
            malformed = (
                b'{"bounds":{},"bounds":{},"contract_version":"x",'
                b'"request_formats":[],"request_order":"x",'
                b'"source_contract":NaN}\n',
                (b'[' * 40) + b'0' + (b']' * 40) + b'\n',
                b'{"value":' + (b'9' * 5000) + b'}\n',
            )
            for raw in malformed:
                with self.subTest(size=len(raw)):
                    path.write_bytes(raw)
                    path.chmod(0o600)
                    with self.assertRaises(CandidateExpansionAcquisitionError):
                        load_candidate_expansion_acquisition_policy(path)

    def test_private_destination_loader_accepts_absent_final_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            destination = (root / "future.sqlite3").resolve()
            path = root / "destinations.json"
            raw = (
                json.dumps(
                    {"opponent-one": str(destination)},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            path.write_bytes(raw)
            path.chmod(0o600)

            self.assertEqual(
                {"opponent-one": destination},
                load_candidate_expansion_store_destinations(path),
            )
            self.assertFalse(destination.exists())
            destination.symlink_to(root / "elsewhere.sqlite3")
            with self.assertRaises(CandidateExpansionAcquisitionError):
                load_candidate_expansion_store_destinations(path)
            path.write_bytes(raw)
            path.chmod(0o644)
            with self.assertRaises(CandidateExpansionAcquisitionError):
                load_candidate_expansion_acquisition_policy(path)

    def test_checkpoint_directory_rejects_symlink_and_open_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)
            checkpoints.chmod(0o755)
            with self.assertRaisesRegex(
                CandidateExpansionAcquisitionError,
                "group/other",
            ):
                plan_candidate_expansion_acquisition(
                    source,
                    checkpoint_directory=checkpoints,
                    operator_store_bindings=paths,
                )
            checkpoints.chmod(0o700)
            link = root / "linked-checkpoints"
            link.symlink_to(checkpoints, target_is_directory=True)
            with self.assertRaises(CandidateExpansionAcquisitionError):
                plan_candidate_expansion_acquisition(
                    source,
                    checkpoint_directory=link,
                    operator_store_bindings=paths,
                )

    def test_checkpoint_writer_reuses_exact_bytes_and_cleans_failed_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)
            plan = plan_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )
            unit = plan.binding_plan.units[0]
            bundle = _bundle(unit.player_id, unit.month, "a")
            checkpoint = acquisition_module._checkpoint_from_bundle(
                unit,
                acquisition_plan_id=plan._unchecked_plan_id,
                bundle=bundle,
            )
            path = acquisition_module._checkpoint_path(
                checkpoints,
                acquisition_plan_id=plan._unchecked_plan_id,
                source_unit_id=unit.source_unit_id,
            )

            created = acquisition_module._write_checkpoint(
                path,
                checkpoint,
                maximum=plan.policy.bounds.max_checkpoint_bytes,
                expected_parent_identity=plan._checkpoint_directory_identity,
            )
            original = path.read_bytes()
            reused = acquisition_module._write_checkpoint(
                path,
                checkpoint,
                maximum=plan.policy.bounds.max_checkpoint_bytes,
                expected_parent_identity=plan._checkpoint_directory_identity,
            )
            self.assertEqual("created", created.status.value)
            self.assertEqual("reused", reused.status.value)
            self.assertEqual(original, path.read_bytes())
            self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))

            path.write_bytes(b"conflicting checkpoint\n")
            path.chmod(0o600)
            with self.assertRaisesRegex(
                CandidateExpansionAcquisitionError,
                "conflicting bytes",
            ):
                acquisition_module._write_checkpoint(
                    path,
                    checkpoint,
                    maximum=plan.policy.bounds.max_checkpoint_bytes,
                    expected_parent_identity=plan._checkpoint_directory_identity,
                )
            self.assertEqual(b"conflicting checkpoint\n", path.read_bytes())

            path.unlink()
            with patch.object(
                acquisition_module.os,
                "write",
                side_effect=OSError("injected staging write failure"),
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionAcquisitionError,
                    "publication failed",
                ):
                    acquisition_module._write_checkpoint(
                        path,
                        checkpoint,
                        maximum=plan.policy.bounds.max_checkpoint_bytes,
                        expected_parent_identity=plan._checkpoint_directory_identity,
                    )
            self.assertFalse(path.exists())
            self.assertEqual([], list(checkpoints.glob(".*.tmp")))

    def test_checkpoint_replay_rejects_same_inode_rewrite_and_parent_rebind(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)
            plan = plan_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )
            unit = plan.binding_plan.units[0]
            bundle = _bundle(unit.player_id, unit.month, "a")
            replay_unit = replace(
                unit,
                local_resolution_status="exact_bundle_available_unselected",
                candidate_bundles=(bundle,),
                blockers=("explicit_exact_bundle_selection_required",),
            )
            checkpoint = acquisition_module._checkpoint_from_bundle(
                unit,
                acquisition_plan_id=plan._unchecked_plan_id,
                bundle=bundle,
            )
            path = acquisition_module._checkpoint_path(
                checkpoints,
                acquisition_plan_id=plan._unchecked_plan_id,
                source_unit_id=unit.source_unit_id,
            )
            acquisition_module._write_checkpoint(
                path,
                checkpoint,
                maximum=plan.policy.bounds.max_checkpoint_bytes,
                expected_parent_identity=plan._checkpoint_directory_identity,
            )
            original_raw = path.read_bytes()
            original_bundle_from_mapping = acquisition_module._bundle_from_mapping

            def rewrite_same_inode(*args, **kwargs):
                path.write_bytes(original_raw)
                path.chmod(0o600)
                return original_bundle_from_mapping(*args, **kwargs)

            with patch.object(
                acquisition_module,
                "_bundle_from_mapping",
                side_effect=rewrite_same_inode,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionAcquisitionError,
                    "changed after semantic replay",
                ):
                    acquisition_module._read_checkpoint(
                        path,
                        acquisition_plan_id=plan._unchecked_plan_id,
                        unit=replay_unit,
                        bounds=plan.policy.bounds,
                    )

            path.unlink()
            old_checkpoints = root / "old-checkpoints"
            checkpoints.rename(old_checkpoints)
            checkpoints.mkdir(mode=0o700)
            with self.assertRaisesRegex(
                CandidateExpansionAcquisitionError,
                "parent changed before publication",
            ):
                acquisition_module._write_checkpoint(
                    path,
                    checkpoint,
                    maximum=plan.policy.bounds.max_checkpoint_bytes,
                    expected_parent_identity=plan._checkpoint_directory_identity,
                )
            self.assertEqual([], list(checkpoints.iterdir()))
            self.assertEqual([], list(old_checkpoints.iterdir()))

    def test_store_parent_rebind_is_rejected_before_collector_construction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected = tuple(
                item
                for item in source.ranked_units
                if item.selection_status == "selected"
            )
            stores_directory = (root / "stores").resolve()
            stores_directory.mkdir(mode=0o700)
            paths = {
                item.player_id: (
                    stores_directory / f"{item.player_id}.sqlite3"
                ).resolve()
                for item in selected
            }
            checkpoints = (root / "checkpoints").resolve()
            checkpoints.mkdir(mode=0o700)
            original_collect = acquisition_module._collect_unit
            rebound = False

            def rebind_before_collect(*args, **kwargs):
                nonlocal rebound
                if not rebound:
                    stores_directory.rename(root / "old-stores")
                    stores_directory.mkdir(mode=0o700)
                    rebound = True
                return original_collect(*args, **kwargs)

            with patch.object(
                acquisition_module,
                "_collect_unit",
                side_effect=rebind_before_collect,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionAcquisitionError,
                    "store parent changed before collection",
                ):
                    execute_candidate_expansion_acquisition(
                        source,
                        checkpoint_directory=checkpoints,
                        operator_store_bindings=paths,
                        permissions=CandidateExpansionAcquisitionPermissions(
                            allow_source_writes=True,
                            allow_network=True,
                        ),
                        collector_factory=lambda *_: (_ for _ in ()).throw(
                            AssertionError("rebound path constructed collector")
                        ),
                    )
            self.assertEqual([], list(stores_directory.iterdir()))
            self.assertEqual([], list((root / "old-stores").iterdir()))

    def test_mid_collection_rebind_cannot_receive_source_or_evidence_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = _source_plan(root)
            selected = tuple(
                item
                for item in source.ranked_units
                if item.selection_status == "selected"
            )
            stores_directory = (root / "stores").resolve()
            stores_directory.mkdir(mode=0o700)
            paths = {
                item.player_id: (
                    stores_directory / f"{item.player_id}.sqlite3"
                ).resolve()
                for item in selected
            }
            checkpoints = (root / "checkpoints").resolve()
            checkpoints.mkdir(mode=0o700)
            rebound = False

            def collector_factory(player_id: str, staging_path: Path):
                nonlocal rebound
                if not rebound:
                    stores_directory.rename(root / "old-stores")
                    stores_directory.mkdir(mode=0o700)
                    rebound = True
                return ChessComStandardSubsetCollector(
                    _SequenceClient(
                        [
                            _replace_username(_mixed_json(), player_id),
                            _replace_username(_first_pgn_only(), player_id),
                        ]
                    ),  # type: ignore[arg-type]
                    ChessComStandardSubsetEvidenceStore(staging_path),
                    clock=lambda: RETRIEVED,
                )

            with self.assertRaisesRegex(
                CandidateExpansionAcquisitionError,
                "parent changed before evidence publication",
            ):
                execute_candidate_expansion_acquisition(
                    source,
                    checkpoint_directory=checkpoints,
                    operator_store_bindings=paths,
                    permissions=CandidateExpansionAcquisitionPermissions(
                        allow_source_writes=True,
                        allow_network=True,
                    ),
                    collector_factory=collector_factory,
                )
            self.assertEqual([], list(stores_directory.iterdir()))
            self.assertEqual([], list((root / "old-stores").iterdir()))
            self.assertEqual([], list(checkpoints.iterdir()))

    def test_staged_evidence_member_symlink_swap_is_never_followed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stage = root / "stage.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(stage)
            collector = ChessComStandardSubsetCollector(
                _SequenceClient([_mixed_json(), _first_pgn_only()]),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
            )
            json_result = collector.collect(
                ChessComRequest.month_json(USERNAME, 2025, 1)
            )
            pgn_result = collector.collect(
                ChessComRequest.month_pgn(USERNAME, 2025, 1)
            )
            store.record_month_bundle(
                json_result,
                pgn_result,
                assessed_at_utc=RETRIEVED,
            )
            stage.chmod(0o600)
            evidence_member = next(
                path
                for path in Path(f"{stage}.evidence").rglob("*.bin")
            )
            external = root / "external.bin"
            real_open = acquisition_module.os.open
            swapped = False

            def swap_before_nofollow_open(name, flags, *args, **kwargs):
                nonlocal swapped
                if (
                    not swapped
                    and isinstance(name, str)
                    and name.endswith(".bin")
                    and kwargs.get("dir_fd") is not None
                ):
                    evidence_member.rename(external)
                    evidence_member.symlink_to(external)
                    swapped = True
                return real_open(name, flags, *args, **kwargs)

            with patch.object(
                acquisition_module.os,
                "open",
                side_effect=swap_before_nofollow_open,
            ):
                with self.assertRaises(CandidateExpansionAcquisitionError):
                    acquisition_module._staged_evidence_members(
                        stage,
                        maximum=64 * 1024 * 1024,
                    )
            self.assertTrue(swapped)
            self.assertTrue(evidence_member.is_symlink())

    def test_staged_evidence_member_count_rejects_before_any_member_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            stage = root / "stage.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(stage)
            collector = ChessComStandardSubsetCollector(
                _SequenceClient([_mixed_json(), _first_pgn_only()]),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
            )
            json_result = collector.collect(
                ChessComRequest.month_json(USERNAME, 2025, 1)
            )
            pgn_result = collector.collect(
                ChessComRequest.month_pgn(USERNAME, 2025, 1)
            )
            store.record_month_bundle(
                json_result,
                pgn_result,
                assessed_at_utc=RETRIEVED,
            )
            stage.chmod(0o600)
            prefix_directory = next(
                path
                for path in (Path(f"{stage}.evidence") / "raw" / "sha256").iterdir()
                if path.is_dir()
            )
            counter = 0
            while len(tuple(prefix_directory.iterdir())) < 3:
                filename = f"{prefix_directory.name}{counter:062x}.bin"
                candidate = prefix_directory / filename
                counter += 1
                if candidate.exists():
                    continue
                candidate.write_bytes(b"bounded preflight")
                candidate.chmod(0o600)

            with patch.object(
                acquisition_module,
                "_read_staged_evidence_member_at",
                side_effect=AssertionError("member read preceded count preflight"),
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionAcquisitionError,
                    "exceeds its entry bound",
                ):
                    acquisition_module._staged_evidence_members(
                        stage,
                        maximum=64 * 1024 * 1024,
                    )

    def test_authority_mode_change_and_existing_store_append_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, _, paths, _, checkpoints = _fixture(root)
            plan = plan_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
            )
            unit = plan.binding_plan.units[0]
            checkpoint = acquisition_module._checkpoint_from_bundle(
                unit,
                acquisition_plan_id=plan._unchecked_plan_id,
                bundle=_bundle(unit.player_id, unit.month, "a"),
            )
            checkpoint_path = acquisition_module._checkpoint_path(
                checkpoints,
                acquisition_plan_id=plan._unchecked_plan_id,
                source_unit_id=unit.source_unit_id,
            )
            checkpoints.chmod(0o777)
            with self.assertRaisesRegex(
                CandidateExpansionAcquisitionError,
                "parent changed before publication",
            ):
                acquisition_module._write_checkpoint(
                    checkpoint_path,
                    checkpoint,
                    maximum=plan.policy.bounds.max_checkpoint_bytes,
                    expected_parent_identity=plan._checkpoint_directory_identity,
                )
            self.assertFalse(checkpoint_path.exists())
            checkpoints.chmod(0o700)

            original_collect = acquisition_module._collect_unit

            def weaken_parent_then_collect(*args, **kwargs):
                root.chmod(0o777)
                try:
                    return original_collect(*args, **kwargs)
                finally:
                    root.chmod(0o700)

            with patch.object(
                acquisition_module,
                "_collect_unit",
                side_effect=weaken_parent_then_collect,
            ):
                with self.assertRaisesRegex(
                    CandidateExpansionAcquisitionError,
                    "store parent changed before collection",
                ):
                    execute_candidate_expansion_acquisition(
                        source,
                        checkpoint_directory=checkpoints,
                        operator_store_bindings=paths,
                        permissions=CandidateExpansionAcquisitionPermissions(
                            allow_source_writes=True,
                            allow_network=True,
                        ),
                        collector_factory=lambda *_: (_ for _ in ()).throw(
                            AssertionError(
                                "weakened store parent constructed collector"
                            )
                        ),
                    )

            for existing_path in paths.values():
                ChessComStandardSubsetEvidenceStore(existing_path)
            before = _snapshot(root)
            result = execute_candidate_expansion_acquisition(
                source,
                checkpoint_directory=checkpoints,
                operator_store_bindings=paths,
                permissions=CandidateExpansionAcquisitionPermissions(
                    allow_source_writes=True,
                    allow_network=True,
                ),
                collector_factory=lambda *_: (_ for _ in ()).throw(
                    AssertionError("existing store was opened for live append")
                ),
            )
            self.assertEqual(before, _snapshot(root))
            self.assertIn(
                "blocked_existing_store_collection_requires_absent_destination",
                {item.action for item in result.plan.actions},
            )


if __name__ == "__main__":
    unittest.main()
