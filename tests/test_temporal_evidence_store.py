from __future__ import annotations

from contextlib import closing
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import stat
import tempfile
import unittest
from unittest import mock

import probability_lab.temporal_evidence_store as temporal_store_module
from probability_lab.temporal_evidence_store import (
    DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
    CohortTemporalEvidenceStoreResult,
    TemporalEvidenceStoreError,
    TemporalEvidenceStorePlan,
    TemporalEvidenceStorePolicy,
    _build_store_plan_and_bytes,
    _materialize_cohort_temporal_evidence_store_mapping_from_file,
    _publish_store_bytes,
    materialize_cohort_temporal_evidence_store_from_file,
    render_temporal_evidence_store_bytes,
    validate_temporal_evidence_store_file,
)
from test_cohort import _prepare_derived_cohort, _tree_snapshot


class TemporalEvidenceStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name).resolve()
        _, cls.manifest_path = _prepare_derived_cohort(cls.root)
        cls.output = cls.root / "temporal-output"
        cls.output.mkdir(mode=0o700)
        cls.before = _tree_snapshot(cls.root)
        cls.plan, cls.raw = _build_store_plan_and_bytes(
            cls.manifest_path,
            cls.output,
            policy=DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
        )
        cls.after_build = _tree_snapshot(cls.root)
        cls.mapping = cls.plan.to_mapping()
        cls.after_mapping = _tree_snapshot(cls.root)
        cls.rendered = render_temporal_evidence_store_bytes(cls.plan)
        cls.after_render = _tree_snapshot(cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_normalized_store_is_deterministic_source_bound_and_zero_write(self) -> None:
        self.assertEqual(self.before, self.after_build)
        self.assertEqual(self.before, self.after_mapping)
        self.assertEqual(self.before, self.after_render)
        self.assertEqual(self.raw, self.rendered)
        self.assertGreater(len(self.raw), 0)
        self.assertEqual(2, self.plan.lineage_count)
        self.assertEqual(2, self.plan.game_count)
        self.assertEqual(11, self.plan.decision_count)
        self.assertEqual(
            hashlib.sha256(self.raw).hexdigest(),
            self.plan.expected_file_sha256,
        )
        self.assertNotIn(str(self.root).encode(), self.raw)
        self.assertFalse(self.mapping["coverage"]["raw_decision_count_is_effective_sample_size"])
        self.assertNotIn(str(self.root), json.dumps(self.mapping))

        with closing(sqlite3.connect(":memory:")) as connection:
            connection.row_factory = sqlite3.Row
            connection.deserialize(self.raw)
            counts = {
                table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in (
                    "temporal_games_v1",
                    "temporal_lineages_v1",
                    "temporal_decisions_v1",
                    "temporal_decision_lineages_v1",
                )
            }
            self.assertEqual(
                {
                    "temporal_games_v1": 2,
                    "temporal_lineages_v1": 2,
                    "temporal_decisions_v1": 11,
                    "temporal_decision_lineages_v1": 11,
                },
                counts,
            )
            columns = {
                str(row[1])
                for table in counts
                for row in connection.execute(f"PRAGMA table_info({table})")
            }
            forbidden = {
                "result",
                "rating",
                "fen",
                "pgn",
                "centipawn_loss",
                "wdl_loss_millionths",
                "best_move_uci",
                "severity",
            }
            self.assertTrue(forbidden.isdisjoint(columns))
            with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                connection.execute(
                    "UPDATE temporal_decisions_v1 SET ply = ply WHERE ply = 1"
                )
            row = connection.execute(
                "SELECT * FROM temporal_games_v1 ORDER BY source_game_id LIMIT 1"
            ).fetchone()
            columns = tuple(item[0] for item in connection.execute(
                "SELECT name FROM pragma_table_info('temporal_games_v1')"
            ))
            with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                connection.execute(
                    f"INSERT OR REPLACE INTO temporal_games_v1 "
                    f"({', '.join(columns)}) VALUES "
                    f"({', '.join('?' for _ in columns)})",
                    tuple(row[column] for column in columns),
                )

    def test_elapsed_observability_is_distinct_from_complete_clock_triplets(self) -> None:
        partial = replace(
            self.plan,
            complete_clock_triplet_count=self.plan.decision_count - 1,
            elapsed_observed_count=self.plan.decision_count,
            elapsed_missing_count=0,
        )
        partial.__post_init__()
        self.assertEqual(
            self.plan.decision_count,
            partial._unchecked_content_mapping()["coverage"]["elapsed_observed_count"],
        )

        with self.assertRaisesRegex(TemporalEvidenceStoreError, "does not partition"):
            replace(partial, elapsed_observed_count=self.plan.decision_count - 1)
        with self.assertRaisesRegex(
            TemporalEvidenceStoreError,
            "complete clocks exceed observed",
        ):
            replace(
                partial,
                complete_clock_triplet_count=self.plan.decision_count,
                elapsed_observed_count=self.plan.decision_count - 1,
                elapsed_missing_count=1,
            )

    def test_relocation_is_identity_private_and_byte_deterministic(self) -> None:
        relocated = self.root / "relocated-manifest.json"
        relocated.write_bytes(self.manifest_path.read_bytes())
        relocated.chmod(0o600)
        second_output = self.root / "second-output"
        second_output.mkdir(mode=0o700)
        second, raw = _build_store_plan_and_bytes(
            relocated,
            second_output,
            policy=DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
        )
        self.assertEqual(self.plan._store_id_value, second._store_id_value)
        self.assertEqual(self.raw, raw)
        self.assertEqual(
            self.plan._unchecked_content_mapping(),
            second._unchecked_content_mapping(),
        )
        self.assertNotIn(str(relocated), json.dumps(second._unchecked_content_mapping()))

    def test_dry_workflow_builds_once_and_writer_exactly_reuses_private_bytes(self) -> None:
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ) as build:
            dry = materialize_cohort_temporal_evidence_store_from_file(
                self.manifest_path,
                self.output,
            )
        build.assert_called_once()
        self.assertFalse(dry.write_requested)
        self.assertEqual("not-requested", dry.publication_status)
        self.assertFalse(dry.store_path.exists())

        _publish_store_bytes(
            dry.store_path,
            self.raw,
            maximum=DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY.maximum_store_bytes,
        )
        first = dry.store_path.read_bytes()
        _publish_store_bytes(
            dry.store_path,
            self.raw,
            maximum=DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY.maximum_store_bytes,
        )
        self.assertEqual(first, dry.store_path.read_bytes())
        metadata = dry.store_path.lstat()
        self.assertEqual(0o600, stat.S_IMODE(metadata.st_mode))
        self.assertEqual(1, metadata.st_nlink)
        for suffix in ("-wal", "-shm", "-journal"):
            self.assertFalse(Path(str(dry.store_path) + suffix).exists())

        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ):
            validated = validate_temporal_evidence_store_file(
                dry.store_path,
                manifest_path=self.manifest_path,
            )
        self.assertEqual(self.plan._store_id_value, validated._store_id_value)

        dry.store_path.chmod(0o644)
        with self.assertRaisesRegex(TemporalEvidenceStoreError, "unsafe|mode 0600"):
            validate_temporal_evidence_store_file(
                dry.store_path,
                manifest_path=self.manifest_path,
            )
        dry.store_path.chmod(0o600)
        raw = bytearray(dry.store_path.read_bytes())
        raw[-1] ^= 1
        dry.store_path.write_bytes(bytes(raw))
        dry.store_path.chmod(0o600)
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ), self.assertRaisesRegex(TemporalEvidenceStoreError, "differs"):
            validate_temporal_evidence_store_file(
                dry.store_path,
                manifest_path=self.manifest_path,
            )

    def test_writer_rejects_conflict_symlink_hardlink_rebind_and_staging_poison(self) -> None:
        maximum = DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY.maximum_store_bytes
        conflict = self.output / ("temporal-" + "a" * 64 + ".sqlite3")
        conflict.write_bytes(b"different")
        conflict.chmod(0o600)
        with self.assertRaisesRegex(TemporalEvidenceStoreError, "conflicts"):
            _publish_store_bytes(conflict, self.raw, maximum=maximum)

        linked = self.output / ("temporal-" + "b" * 64 + ".sqlite3")
        os.symlink(conflict, linked)
        with self.assertRaises(TemporalEvidenceStoreError):
            _publish_store_bytes(linked, self.raw, maximum=maximum)

        hardlink = self.output / ("temporal-" + "c" * 64 + ".sqlite3")
        os.link(conflict, hardlink)
        with self.assertRaisesRegex(TemporalEvidenceStoreError, "single-link"):
            _publish_store_bytes(hardlink, self.raw, maximum=maximum)
        hardlink.unlink()

        rebound = self.output / ("temporal-" + "d" * 64 + ".sqlite3")
        with mock.patch(
            "probability_lab.temporal_evidence_store._directory_still_bound",
            return_value=False,
        ), self.assertRaisesRegex(TemporalEvidenceStoreError, "directory changed"):
            _publish_store_bytes(rebound, self.raw, maximum=maximum)
        self.assertFalse(rebound.exists())

        poisoned = self.output / ("temporal-" + "e" * 64 + ".sqlite3")
        token = "f" * 24
        stage = self.output / f".{poisoned.name}.stage-{token}"
        os.symlink(conflict, stage)
        with mock.patch.object(secrets, "token_hex", return_value=token):
            with self.assertRaisesRegex(
                TemporalEvidenceStoreError,
                "allocate bounded",
            ):
                _publish_store_bytes(poisoned, self.raw, maximum=maximum)
        self.assertTrue(stage.is_symlink())
        self.assertFalse(poisoned.exists())

        reused = self.output / ("temporal-" + "1" * 64 + ".sqlite3")
        _publish_store_bytes(reused, self.raw, maximum=maximum)
        with self.assertRaisesRegex(RuntimeError, "source replay failed"):
            _publish_store_bytes(
                reused,
                self.raw,
                maximum=maximum,
                postcondition=lambda: (_ for _ in ()).throw(
                    RuntimeError("source replay failed")
                ),
            )
        self.assertEqual(self.raw, reused.read_bytes())

        sidecar_target = self.output / ("temporal-" + "2" * 64 + ".sqlite3")
        _publish_store_bytes(sidecar_target, self.raw, maximum=maximum)
        sidecar = Path(f"{sidecar_target}-wal")
        os.symlink(conflict, sidecar)
        with self.assertRaisesRegex(TemporalEvidenceStoreError, "sidecar"):
            validate_temporal_evidence_store_file(
                sidecar_target,
                manifest_path=self.manifest_path,
            )

        raced = self.output / ("temporal-" + "3" * 64 + ".sqlite3")
        _publish_store_bytes(raced, self.raw, maximum=maximum)
        raced_sidecar = Path(f"{raced}-journal")
        original_sidecar_check = temporal_store_module._assert_no_sidecars_at
        check_count = 0

        def inject_sidecar_after_initial_check(descriptor: int, name: str) -> None:
            nonlocal check_count
            original_sidecar_check(descriptor, name)
            check_count += 1
            if check_count == 1:
                os.symlink(conflict, raced_sidecar)

        with mock.patch.object(
            temporal_store_module,
            "_assert_no_sidecars_at",
            side_effect=inject_sidecar_after_initial_check,
        ), self.assertRaisesRegex(TemporalEvidenceStoreError, "sidecar"):
            temporal_store_module._read_exact_private_file(
                raced,
                maximum=maximum,
            )
        self.assertEqual(1, check_count)

    def test_bounds_and_destination_authority_fail_before_adapter_replay(self) -> None:
        bounded = replace(
            DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
            maximum_decisions=3,
        )
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_cohort_temporal_source_adapter",
            side_effect=AssertionError("adapter replay started"),
        ) as replay:
            with self.assertRaisesRegex(
                TemporalEvidenceStoreError,
                "minimum decisions exceed store policy before adapter replay",
            ):
                _build_store_plan_and_bytes(
                    self.manifest_path,
                    self.output,
                    policy=bounded,
                )
        replay.assert_not_called()

        open_directory = self.root / "open-output"
        open_directory.mkdir(mode=0o755)
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_cohort_temporal_source_adapter",
            side_effect=AssertionError("adapter replay started"),
        ) as replay:
            with self.assertRaisesRegex(TemporalEvidenceStoreError, "mode 0700"):
                _build_store_plan_and_bytes(
                    self.manifest_path,
                    open_directory,
                    policy=DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY,
                )
        replay.assert_not_called()

    def test_public_plan_and_result_reject_replace_and_object_new_forgery(self) -> None:
        forged_plan = replace(
            self.plan,
            expected_file_sha256="f" * 64,
        )
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ), self.assertRaisesRegex(TemporalEvidenceStoreError, "source replay"):
            forged_plan.to_mapping()

        bypass = object.__new__(TemporalEvidenceStorePlan)
        for item in fields(TemporalEvidenceStorePlan):
            object.__setattr__(bypass, item.name, getattr(self.plan, item.name))
        object.__setattr__(bypass, "manifest_path", self.root / "missing.json")
        with self.assertRaises(TemporalEvidenceStoreError):
            bypass.to_mapping()
        with self.assertRaises(TemporalEvidenceStoreError):
            render_temporal_evidence_store_bytes(bypass)

        dry = CohortTemporalEvidenceStoreResult(
            plan=self.plan,
            write_requested=False,
            publication_status="not-requested",
            file_sha256=None,
            file_byte_count=None,
            store_path=self.output / self.plan._unchecked_file_name,
        )
        forged_result = replace(
            dry,
            write_requested=True,
            publication_status="verified-present",
            file_sha256=self.plan.expected_file_sha256,
            file_byte_count=self.plan.expected_file_bytes,
        )
        forged_result.store_path.unlink(missing_ok=True)
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ), self.assertRaises(TemporalEvidenceStoreError):
            forged_result.to_mapping()

        bypass_result = object.__new__(CohortTemporalEvidenceStoreResult)
        for item in fields(CohortTemporalEvidenceStoreResult):
            object.__setattr__(
                bypass_result,
                item.name,
                getattr(forged_result, item.name),
            )
        object.__setattr__(bypass_result, "store_path", self.output / "missing.sqlite3")
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ), self.assertRaises(TemporalEvidenceStoreError):
            bypass_result.to_mapping()
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            return_value=(self.plan, self.raw),
        ), self.assertRaises(TemporalEvidenceStoreError):
            _ = bypass_result.result_id

        policy = object.__new__(TemporalEvidenceStorePolicy)
        for item in fields(TemporalEvidenceStorePolicy):
            object.__setattr__(
                policy,
                item.name,
                getattr(DEFAULT_TEMPORAL_EVIDENCE_STORE_POLICY, item.name),
            )
        object.__setattr__(policy, "identity_rule", "caller-asserted-v1")
        with self.assertRaises(TemporalEvidenceStoreError):
            _ = policy.policy_id

    def test_private_cli_projection_never_invokes_public_result_replay(self) -> None:
        result = CohortTemporalEvidenceStoreResult(
            plan=self.plan,
            write_requested=False,
            publication_status="not-requested",
            file_sha256=None,
            file_byte_count=None,
            store_path=self.output / self.plan._unchecked_file_name,
        )
        with (
            mock.patch(
                "probability_lab.temporal_evidence_store.materialize_cohort_temporal_evidence_store_from_file",
                return_value=result,
            ) as materialize,
            mock.patch.object(
                CohortTemporalEvidenceStoreResult,
                "to_mapping",
                side_effect=AssertionError("public result replay started"),
            ),
        ):
            mapping = _materialize_cohort_temporal_evidence_store_mapping_from_file(
                self.manifest_path,
                self.output,
            )
        materialize.assert_called_once()
        self.assertEqual("not-requested", mapping["publication_status"])
        self.assertEqual(11, mapping["plan"]["coverage"]["decision_count"])

    def test_explicit_workflow_replays_sources_after_link_and_cleans_new_stale_file(self) -> None:
        output = self.root / "postcondition-output"
        output.mkdir(mode=0o700)
        initial = replace(self.plan, output_directory=output)
        changed = replace(initial, expected_file_sha256="f" * 64)
        path = output / initial._unchecked_file_name
        with mock.patch(
            "probability_lab.temporal_evidence_store._build_store_plan_and_bytes",
            side_effect=((initial, self.raw), (changed, self.raw)),
        ) as replay:
            with self.assertRaisesRegex(
                TemporalEvidenceStoreError,
                "sources changed during publication",
            ):
                materialize_cohort_temporal_evidence_store_from_file(
                    self.manifest_path,
                    output,
                    write_output=True,
                )
        self.assertEqual(2, replay.call_count)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
