from __future__ import annotations

from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import cohort_candidate_master as master
from probability_lab import candidate_expansion_acquisition as acquisition_module
from probability_lab import candidate_expansion_source_binding as binding_module
from probability_lab.candidate_inventory import build_game_candidate_inventory
from probability_lab.cohort_candidate_partition import CohortCandidatePartitionSpec
from probability_lab.runtime_metrics import RuntimeMetricsSession
from test_candidate_expansion import _variant_acquisitions
from test_candidate_expansion_source_binding import _bundle, _inventory
from test_candidate_inventory import MANIFEST_ID, _acquisitions


def _counts(session: RuntimeMetricsSession) -> dict[str, int]:
    assert session.report is not None
    return dict(session.report.counters)


def _spec(inventory) -> CohortCandidatePartitionSpec:
    start = min(item.event_start_utc for item in inventory.entries) - timedelta(seconds=1)
    end = max(
        item.retrospective_label_available_at_utc for item in inventory.entries
    ) + timedelta(seconds=1)
    return CohortCandidatePartitionSpec(
        development_start_utc=start,
        development_end_utc=end,
        holdout_start_utc=end,
        holdout_end_utc=end + timedelta(days=1),
        minimum_distinct_players=1,
        minimum_distinct_pairs=1,
        minimum_event_days=1,
        max_player_game_share_ppm=1_000_000,
        max_pair_game_share_ppm=1_000_000,
    )


def _fingerprint(*, inode: int = 11, sha: str = "a" * 64):
    return (
        master._StoreFingerprint(
            source_roles=("manifest-source-0",),
            device=7,
            inode=inode,
            size=123,
            mtime_ns=456,
            ctime_ns=789,
            mode=0o444,
            sha256=sha,
        ),
    )


def _checkpoints(root: Path) -> Path:
    path = root / "master-checkpoints"
    path.mkdir(mode=0o700, exist_ok=True)
    path.chmod(0o700)
    return path


def _render_inventory(inventory, *, fingerprint=None) -> bytes:
    manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())
    observed = _fingerprint() if fingerprint is None else fingerprint
    with tempfile.TemporaryDirectory() as directory:
        with (
            patch.object(master, "_validate_manifest"),
            patch.object(master, "_fingerprint_sources", return_value=observed),
            patch.object(
                master,
                "_rebuild_cohort_game_candidate_inventory",
                return_value=inventory,
            ),
        ):
            return master.render_cohort_candidate_master_dry_run_bytes(
                manifest,
                partition_spec=_spec(inventory),
                checkpoint_directory=_checkpoints(Path(directory).resolve()),
            )


class CohortCandidateMasterTests(unittest.TestCase):
    def test_one_atomic_emission_builds_inventory_once_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            acquisitions = _acquisitions(root / "fixture.sqlite3")
            seed = build_game_candidate_inventory(
                acquisitions,
                manifest_id=MANIFEST_ID,
            )
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())

            def rebuild(_manifest):
                return build_game_candidate_inventory(
                    acquisitions,
                    manifest_id=MANIFEST_ID,
                )

            acquisition_plans = []
            real_acquisition_replay = (
                master._build_candidate_expansion_acquisition_plan_from_validated_sources
            )

            def acquisition_rebuild(*args, **kwargs):
                plan = real_acquisition_replay(*args, **kwargs)
                acquisition_plans.append(plan)
                return plan

            with (
                patch.object(master, "_validate_manifest"),
                patch.object(master, "_fingerprint_sources", return_value=_fingerprint()),
                patch.object(
                    master,
                    "_rebuild_cohort_game_candidate_inventory",
                    side_effect=rebuild,
                ) as source_replay,
                patch.object(
                    master,
                    "_build_candidate_expansion_acquisition_plan_from_validated_sources",
                    side_effect=acquisition_rebuild,
                ) as acquisition_replay,
                patch.object(
                    acquisition_module,
                    "build_candidate_expansion_source_binding_plan",
                    side_effect=AssertionError(
                        "master acquisition readiness must reuse the binding witness"
                    ),
                ),
                RuntimeMetricsSession() as session,
            ):
                raw = master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=_spec(seed),
                    checkpoint_directory=_checkpoints(root),
                )

            mapping = json.loads(raw)
            counts = _counts(session)
            self.assertEqual(1, source_replay.call_count)
            self.assertEqual(1, acquisition_replay.call_count)
            self.assertEqual(
                acquisition_plans[0]._unchecked_plan_id,
                mapping["acquisition_readiness"]["plan_id"],
            )
            self.assertEqual(
                acquisition_plans[0]._unchecked_artifact_id,
                mapping["acquisition_readiness"]["artifact_id"],
            )
            self.assertEqual(1, counts["inventory_rebuilds"])
            self.assertEqual(1, counts["expansion_rebuilds"])
            self.assertEqual(1, counts["binding_rebuilds"])
            self.assertEqual(1, counts["partition_rebuilds"])
            self.assertEqual(1, counts["dependence_rebuilds"])
            self.assertEqual(7, counts["content_mapping_materializations"])
            self.assertEqual(0, counts["validate_calls"])
            self.assertEqual(0, counts["render_calls"])
            self.assertEqual(1, mapping["claim_boundary"]["candidate_inventory_builds"])
            self.assertEqual(0, mapping["claim_boundary"]["output_artifacts_written"])
            self.assertEqual(0, mapping["claim_boundary"]["network_requests"])
            self.assertTrue(
                mapping["claim_boundary"]["acquisition_readiness_replayed"]
            )
            self.assertEqual(
                mapping["expansion"]["selected_unit_count"],
                mapping["acquisition_readiness"]["selected_unit_count"],
            )
            self.assertEqual(
                {"blocked_store_unbound": mapping["expansion"]["selected_unit_count"]},
                mapping["acquisition_readiness"]["action_counts"],
            )
            self.assertFalse((root / "master-result.json").exists())
            self.assertEqual(
                mapping["result_id"],
                master.semantic_id(
                    master.COHORT_CANDIDATE_MASTER_VERSION,
                    {key: value for key, value in mapping.items() if key != "result_id"},
                ),
            )

    def test_outcome_permutation_preserves_master_decision_not_source_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventories = tuple(
                build_game_candidate_inventory(
                    _variant_acquisitions(
                        root / f"{name}.sqlite3",
                        flipped=flipped,
                    ),
                    manifest_id=MANIFEST_ID,
                )
                for name, flipped in (("baseline", False), ("flipped", True))
            )
            mappings = tuple(json.loads(_render_inventory(item)) for item in inventories)

        self.assertEqual(mappings[0]["decision_id"], mappings[1]["decision_id"])
        self.assertNotEqual(mappings[0]["result_id"], mappings[1]["result_id"])
        self.assertEqual(
            mappings[0]["expansion"]["plan_id"],
            mappings[1]["expansion"]["plan_id"],
        )
        self.assertEqual(
            mappings[0]["partition"]["decision_id"],
            mappings[1]["partition"]["decision_id"],
        )
        self.assertEqual(
            mappings[0]["acquisition_readiness"]["plan_id"],
            mappings[1]["acquisition_readiness"]["plan_id"],
        )
        self.assertNotEqual(
            mappings[0]["acquisition_readiness"]["artifact_id"],
            mappings[1]["acquisition_readiness"]["artifact_id"],
        )

    def test_acquisition_order_is_byte_deterministic_and_no_cache_crosses_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            acquisitions = _acquisitions(root / "fixture.sqlite3")
            inventories = tuple(
                build_game_candidate_inventory(
                    ordered,
                    manifest_id=MANIFEST_ID,
                )
                for ordered in (acquisitions, tuple(reversed(acquisitions)))
            )
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())
            with (
                patch.object(master, "_validate_manifest"),
                patch.object(master, "_fingerprint_sources", return_value=_fingerprint()),
                patch.object(
                    master,
                    "_rebuild_cohort_game_candidate_inventory",
                    side_effect=inventories,
                ) as replay,
            ):
                first = master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=_spec(inventories[0]),
                    checkpoint_directory=_checkpoints(root),
                )
                second = master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=_spec(inventories[1]),
                    checkpoint_directory=_checkpoints(root),
                )

        self.assertEqual(first, second)
        self.assertEqual(2, replay.call_count)

    def test_local_relocation_changes_run_receipt_not_portable_decision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "private-store.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            first = json.loads(_render_inventory(inventory, fingerprint=_fingerprint(inode=11)))
            second = json.loads(_render_inventory(inventory, fingerprint=_fingerprint(inode=99)))

        self.assertEqual(first["decision_id"], second["decision_id"])
        self.assertNotEqual(first["result_id"], second["result_id"])
        serialized = json.dumps(first, sort_keys=True)
        self.assertNotIn(str(root), serialized)
        self.assertNotIn("private-store.sqlite3", serialized)
        self.assertNotIn("master-checkpoints", serialized)
        self.assertNotIn("https://www.chess.com/game/", serialized)

    def test_local_bundle_resolution_changes_result_not_master_decision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "fixture.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())
            expansion = master._build_candidate_expansion_plan_from_validated_inventory(
                inventory
            )
            selected = tuple(
                item for item in expansion.ranked_units if item.selection_status == "selected"
            )
            paths = {
                item.player_id: root / f"{index}.sqlite3"
                for index, item in enumerate(selected)
            }
            for path in paths.values():
                path.write_bytes(b"private binding fixture")
                path.chmod(0o444)
            marker = "a"

            def reader(_path, *, username, year, month, max_bundles):
                del max_bundles
                target_month = f"{year}-{month:02d}"
                return _inventory(
                    username,
                    target_month,
                    _bundle(username, target_month, marker),
                )

            def replay(_manifest):
                return inventory

            with (
                patch.object(master, "_validate_manifest"),
                patch.object(master, "_fingerprint_sources", return_value=_fingerprint()),
                patch.object(
                    master,
                    "_rebuild_cohort_game_candidate_inventory",
                    side_effect=replay,
                ),
                patch.object(
                    binding_module,
                    "read_trusted_chesscom_bundle_inventory",
                    side_effect=reader,
                ),
            ):
                first = json.loads(
                    master.render_cohort_candidate_master_dry_run_bytes(
                        manifest,
                        partition_spec=_spec(inventory),
                        checkpoint_directory=_checkpoints(root),
                        operator_store_bindings=paths,
                    )
                )
                marker = "e"
                second = json.loads(
                    master.render_cohort_candidate_master_dry_run_bytes(
                        manifest,
                        partition_spec=_spec(inventory),
                        checkpoint_directory=_checkpoints(root),
                        operator_store_bindings=paths,
                    )
                )

        self.assertEqual(first["decision_id"], second["decision_id"])
        self.assertNotEqual(
            first["source_binding"]["plan_id"],
            second["source_binding"]["plan_id"],
        )
        self.assertEqual(
            first["acquisition_readiness"]["plan_id"],
            second["acquisition_readiness"]["plan_id"],
        )
        self.assertNotEqual(
            first["acquisition_readiness"]["artifact_id"],
            second["acquisition_readiness"]["artifact_id"],
        )
        self.assertNotEqual(first["result_id"], second["result_id"])

    def test_source_drift_and_structural_forgery_fail_before_claim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "fixture.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())
            forged_spec = object.__new__(CohortCandidatePartitionSpec)
            with (
                patch.object(master, "_validate_manifest"),
                self.assertRaises(master.CohortCandidateMasterError),
            ):
                master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=forged_spec,
                    checkpoint_directory=_checkpoints(root),
                )
            with (
                patch.object(master, "_validate_manifest"),
                patch.object(
                    master,
                    "_fingerprint_sources",
                    side_effect=(_fingerprint(inode=1), _fingerprint(inode=2)),
                ),
                patch.object(
                    master,
                    "_rebuild_cohort_game_candidate_inventory",
                    return_value=inventory,
                ),
                self.assertRaisesRegex(master.CohortCandidateMasterError, "changed"),
            ):
                master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=_spec(inventory),
                    checkpoint_directory=_checkpoints(root),
                )
        with self.assertRaisesRegex(master.CohortCandidateMasterError, "typed"):
            master.render_cohort_candidate_master_dry_run_bytes(
                object(),
                partition_spec=object(),
                checkpoint_directory=Path("/tmp"),
            )

    def test_checkpoint_authority_preflight_runs_before_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkpoint_directory = root / "unsafe-checkpoints"
            checkpoint_directory.mkdir(mode=0o755)
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "fixture.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())
            with (
                patch.object(master, "_validate_manifest"),
                patch.object(
                    master,
                    "_fingerprint_sources",
                    side_effect=AssertionError(
                        "unsafe checkpoint authority must fail before source hashing"
                    ),
                ),
                patch.object(
                    master,
                    "_rebuild_cohort_game_candidate_inventory",
                    side_effect=AssertionError(
                        "unsafe checkpoint authority must fail before inventory replay"
                    ),
                ),
                self.assertRaises(master.CohortCandidateMasterError),
            ):
                master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=_spec(inventory),
                    checkpoint_directory=checkpoint_directory,
                )

    def test_byte_preflight_rejects_hostile_input_without_replay(self) -> None:
        hostile = (
            b"[]\n",
            b"{}\n",
            b'{"a":1,"a":2}\n',
            b'{"value":NaN}\n',
            b'{"value":' + b"9" * 65 + b'}\n',
            b'{"value":' + b"[" * 20 + b"0" + b"]" * 20 + b'}\n',
            b'{ "value": 1 }\n',
            b"x" * (master.MAX_MASTER_RESULT_BYTES + 1),
        )
        with patch.object(
            master,
            "render_cohort_candidate_master_dry_run_bytes",
            side_effect=AssertionError("hostile bytes must fail before replay"),
        ):
            for raw in hostile:
                with self.subTest(raw=raw[:24]):
                    with self.assertRaises(master.CohortCandidateMasterError):
                        master.validate_cohort_candidate_master_dry_run_bytes(
                            raw,
                            object(),
                            partition_spec=object(),
                            checkpoint_directory=object(),
                        )

    def test_canonical_bytes_must_equal_a_fresh_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inventory = build_game_candidate_inventory(
                _acquisitions(root / "fixture.sqlite3"),
                manifest_id=MANIFEST_ID,
            )
            manifest = SimpleNamespace(manifest_id=MANIFEST_ID, players=())
            spec = _spec(inventory)
            with (
                patch.object(master, "_validate_manifest"),
                patch.object(master, "_fingerprint_sources", return_value=_fingerprint()),
                patch.object(
                    master,
                    "_rebuild_cohort_game_candidate_inventory",
                    return_value=inventory,
                ),
            ):
                raw = master.render_cohort_candidate_master_dry_run_bytes(
                    manifest,
                    partition_spec=spec,
                    checkpoint_directory=_checkpoints(root),
                )
                forged = json.loads(raw)
                forged["result_id"] = (
                    master.COHORT_CANDIDATE_MASTER_VERSION + ":" + "0" * 64
                )
                forged_raw = (master.canonical_json(forged) + "\n").encode("utf-8")
                with self.assertRaisesRegex(
                    master.CohortCandidateMasterError,
                    "differs from complete replay",
                ):
                    master.validate_cohort_candidate_master_dry_run_bytes(
                        forged_raw,
                        manifest,
                        partition_spec=spec,
                        checkpoint_directory=_checkpoints(root),
                    )

    def test_direct_store_fingerprint_rejects_sidecars_symlinks_and_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            store = root / "source.sqlite3"
            store.write_bytes(b"immutable source bytes")
            store.chmod(0o444)
            observed = master._fingerprint_store(
                store,
                source_roles=("manifest-source-0",),
            )
            self.assertEqual(hashlib_sha256(store.read_bytes()), observed.sha256)

            sidecar = root / "source.sqlite3-wal"
            sidecar.write_bytes(b"unexpected")
            with self.assertRaisesRegex(master.CohortCandidateMasterError, "sidecar"):
                master._fingerprint_store(
                    store,
                    source_roles=("manifest-source-0",),
                )
            sidecar.unlink()

            linked = root / "linked.sqlite3"
            linked.symlink_to(store)
            with self.assertRaises(master.CohortCandidateMasterError):
                master._fingerprint_store(
                    linked,
                    source_roles=("manifest-source-0",),
                )

            real_read = master.os.read
            changed = False

            def mutate(descriptor: int, size: int) -> bytes:
                nonlocal changed
                data = real_read(descriptor, size)
                if data and not changed:
                    changed = True
                    os.fchmod(descriptor, 0o400)
                return data

            with (
                patch.object(master.os, "read", side_effect=mutate),
                self.assertRaisesRegex(master.CohortCandidateMasterError, "changed"),
            ):
                master._fingerprint_store(
                    store,
                    source_roles=("manifest-source-0",),
                )

            bound_parent = root / "bound"
            replacement_parent = root / "replacement"
            bound_parent.mkdir()
            replacement_parent.mkdir()
            rebound_store = bound_parent / "source.sqlite3"
            rebound_store.write_bytes(b"parent-bound source")
            rebound_store.chmod(0o444)
            os.link(rebound_store, replacement_parent / rebound_store.name)
            real_read = master.os.read
            rebound = False

            def rebind_parent(descriptor: int, size: int) -> bytes:
                nonlocal rebound
                data = real_read(descriptor, size)
                if data and not rebound:
                    rebound = True
                    bound_parent.rename(root / "moved-bound")
                    replacement_parent.rename(bound_parent)
                return data

            with (
                patch.object(master.os, "read", side_effect=rebind_parent),
                self.assertRaisesRegex(master.CohortCandidateMasterError, "changed"),
            ):
                master._fingerprint_store(
                    rebound_store,
                    source_roles=("manifest-source-0",),
                )

    def test_manifest_and_operator_stores_are_deduplicated_and_role_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first = root / "first.sqlite3"
            second = root / "second.sqlite3"
            for index, path in enumerate((first, second)):
                path.write_bytes(f"source {index}".encode())
                path.chmod(0o444)
            manifest = SimpleNamespace(
                players=(
                    SimpleNamespace(store_path=first),
                    SimpleNamespace(store_path=second),
                )
            )

            observed = master._fingerprint_sources(
                manifest,
                {"player-a": first, "player-b": second},
            )

        self.assertEqual(2, len(observed))
        self.assertEqual(
            {
                ("manifest-source-0", "operator-binding-0"),
                ("manifest-source-1", "operator-binding-1"),
            },
            {item.source_roles for item in observed},
        )

    def test_file_entrypoint_loads_every_policy_before_one_render(self) -> None:
        paths = tuple(Path(f"/tmp/{name}.json") for name in (
            "manifest", "partition", "expansion", "binding", "acquisition", "stores"
        ))
        checkpoint_directory = Path("/tmp/master-checkpoints")
        manifest, spec, expansion, binding, acquisition, stores = (
            object() for _ in range(6)
        )
        expected = b'{"result_id":"master"}\n'
        with (
            patch.object(master, "_validate_checkpoint_directory") as validate_checkpoints,
            patch.object(master, "load_cohort_manifest", return_value=manifest) as load_manifest,
            patch.object(master, "load_cohort_candidate_partition_spec", return_value=spec) as load_spec,
            patch.object(master, "load_candidate_expansion_policy", return_value=expansion) as load_expansion,
            patch.object(master, "load_candidate_expansion_source_binding_policy", return_value=binding) as load_binding,
            patch.object(master, "load_candidate_expansion_acquisition_policy", return_value=acquisition) as load_acquisition,
            patch.object(master, "load_candidate_expansion_operator_store_bindings", return_value=stores) as load_stores,
            patch.object(master, "render_cohort_candidate_master_dry_run_bytes", return_value=expected) as render,
        ):
            observed = master.render_cohort_candidate_master_dry_run_from_files(
                paths[0],
                partition_spec_path=paths[1],
                checkpoint_directory=checkpoint_directory,
                expansion_policy_path=paths[2],
                binding_policy_path=paths[3],
                acquisition_policy_path=paths[4],
                operator_store_bindings_path=paths[5],
            )
        self.assertEqual(expected, observed)
        validate_checkpoints.assert_called_once_with(checkpoint_directory)
        load_manifest.assert_called_once_with(paths[0])
        load_spec.assert_called_once_with(paths[1])
        load_expansion.assert_called_once_with(paths[2])
        load_binding.assert_called_once_with(paths[3])
        load_acquisition.assert_called_once_with(paths[4])
        load_stores.assert_called_once_with(paths[5])
        render.assert_called_once_with(
            manifest,
            partition_spec=spec,
            checkpoint_directory=checkpoint_directory,
            expansion_policy=expansion,
            binding_policy=binding,
            acquisition_policy=acquisition,
            operator_store_bindings=stores,
        )


def hashlib_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


if __name__ == "__main__":
    unittest.main()
