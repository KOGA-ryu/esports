from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from probability_lab import performance_replay as replay_module
from probability_lab.performance import (
    PerformanceTrustError,
    analyse_performance_games,
    read_validated_performance_source_bundle,
)
from probability_lab.performance_evidence import (
    PERFORMANCE_SOURCE_PERSISTENCE_MIGRATION_ID,
    PerformanceEvidenceStore,
    plan_performance_source_batch,
    run_performance_batch,
    run_performance_source_batch,
)
from probability_lab.performance_persistence_contracts import (
    DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2,
    PerformancePersistenceContractError,
    PerformancePersistencePolicyV2,
    PerformanceSourcePersistenceReceipt,
    build_performance_source_persistence_receipt,
)
from probability_lab.performance_replay import (
    PerformanceReplayError,
    read_persisted_performance_runs,
)
from test_performance_evidence import (
    RETRIEVED,
    USERNAME,
    _FakeEngine,
    _contract,
    _create_source_store,
    _raw_path,
)
from test_performance_source_contracts import (
    _create_legacy,
    _create_subset,
    _custom_start_bodies,
    _overlapping_bodies,
    _snapshot,
)


class PerformancePersistenceV2Tests(unittest.TestCase):
    def test_multi_run_reader_replays_one_exact_v2_source_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.sqlite3"
            _, bundle_id = _create_legacy(path)
            engine = _FakeEngine()
            first = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                game_offset=0,
                max_games=1,
            )
            second = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                game_offset=1,
                max_games=1,
            )
            assert first.run_id is not None and second.run_id is not None
            reader = (
                replay_module._read_validated_performance_source_bundle_with_inventory_receipt
            )
            with patch.object(
                replay_module,
                "_read_validated_performance_source_bundle_with_inventory_receipt",
                wraps=reader,
            ) as source_replay:
                runs = read_persisted_performance_runs(
                    path,
                    run_ids=(second.run_id, first.run_id),
                )

        self.assertEqual(1, source_replay.call_count)
        self.assertEqual(
            (second.run_id, first.run_id),
            tuple(item.run_id for item in runs),
        )

    def test_multi_run_source_cache_rejects_generation_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.sqlite3"
            _, bundle_id = _create_legacy(path)
            engine = _FakeEngine()
            first = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                game_offset=0,
                max_games=1,
            )
            second = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                game_offset=1,
                max_games=1,
            )
            assert first.run_id is not None and second.run_id is not None
            with patch.object(
                replay_module,
                "_performance_source_generation",
                side_effect=(("generation-a",), ("generation-b",)),
            ):
                with self.assertRaisesRegex(
                    PerformanceReplayError,
                    "cached source generation changed",
                ):
                    read_persisted_performance_runs(
                        path,
                        run_ids=(first.run_id, second.run_id),
                    )

    def test_policy_and_receipt_are_content_addressed_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.sqlite3"
            _, bundle_id = _create_legacy(path)
            source = read_validated_performance_source_bundle(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
            )
        policy = DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2
        receipt = build_performance_source_persistence_receipt(source)
        self.assertTrue(
            policy.policy_id.startswith(
                "chess-performance-source-persistence-policy-v2:"
            )
        )
        self.assertEqual(
            "chess-performance-source-persistence-policy-v2:"
            "ac95af330c63192fb0739025d71e78d004178bf9962d23aaab2756d165224ac6",
            policy.policy_id,
        )
        self.assertTrue(
            receipt.receipt_id.startswith(
                "chess-performance-source-bundle-receipt-v2:"
            )
        )
        self.assertEqual(policy.policy_id, policy.to_mapping()["policy_id"])
        self.assertEqual(receipt.receipt_id, receipt.to_mapping()["receipt_id"])
        with self.assertRaises(PerformancePersistenceContractError):
            replace(policy, chronology_overlap_policy="reject-overlap-v1")
        forged = object.__new__(PerformanceSourcePersistenceReceipt)
        with self.assertRaises(Exception):
            forged.to_mapping()

    def test_legacy_writer_identity_and_replay_remain_v1(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            json_id, _, _ = _create_source_store(path)
            engine = _FakeEngine()
            result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            assert result.run_id is not None
            replayed = read_persisted_performance_runs(
                path,
                run_ids=(result.run_id,),
            )[0]
            with closing(sqlite3.connect(path)) as connection:
                migration = connection.execute(
                    "SELECT count(*) FROM schema_migrations WHERE migration_id = ?",
                    (PERFORMANCE_SOURCE_PERSISTENCE_MIGRATION_ID,),
                ).fetchone()[0]
        self.assertEqual(
            "performance-analysis-run-v1:"
            "783e010552373733ca94a53cf9b73755e1022929e8ae6c18e2135b67bbc811b8",
            result.run_id,
        )
        self.assertIsNone(replayed.source_receipt)
        self.assertEqual(1, migration)

    def test_subset_v2_round_trip_retains_quarantine_and_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "subset.sqlite3"
            bundle_id = _create_subset(path)
            engine = _FakeEngine()
            plan = plan_performance_source_batch(
                path,
                username=USERNAME.upper(),
                bundle_id=bundle_id,
                engine_contract=engine.contract,
                max_games=10,
            )
            self.assertEqual(1, len(plan.selected_games))
            self.assertEqual(1, plan.source_receipt.source_bundle.quarantined_source_game_count)
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert result.run_id is not None
            before = _snapshot(root)
            replayed = read_persisted_performance_runs(
                path,
                run_ids=(result.run_id,),
            )[0]
            after = _snapshot(root)
            with closing(sqlite3.connect(path)) as connection:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                foreign_keys = connection.execute("PRAGMA foreign_key_check").fetchall()
        self.assertEqual(before, after)
        self.assertEqual("ok", integrity)
        self.assertEqual([], foreign_keys)
        self.assertTrue(result.run_id.startswith("performance-analysis-run-v2:"))
        self.assertEqual(1, result.analysed_game_count)
        self.assertEqual(1, len(engine.calls))
        self.assertIsNotNone(replayed.source_receipt)
        assert replayed.source_receipt is not None
        self.assertEqual(
            result.source_bundle_receipt_id,
            replayed.source_receipt.receipt_id,
        )
        self.assertEqual("standard-subset", replayed.source_receipt.source_bundle.contract.source_scope)

    def test_v2_resume_is_exact_and_does_not_call_engine_twice(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "subset.sqlite3"
            bundle_id = _create_subset(path)
            engine = _FakeEngine()
            first = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            before = _snapshot(root)
            second = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
                max_games=10,
            )
            after = _snapshot(root)
        self.assertIsNotNone(first.run_id)
        self.assertIsNone(second.run_id)
        self.assertEqual(0, second.analysed_game_count)
        self.assertEqual(1, second.already_completed_count)
        self.assertEqual(1, len(engine.calls))
        self.assertEqual(before, after)

    def test_custom_start_is_persisted_as_exclusion_and_never_sent_to_engine(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "custom.sqlite3"
            json_body, pgn_body = _custom_start_bodies()
            _, bundle_id = _create_legacy(
                path,
                json_body=json_body,
                pgn_body=pgn_body,
            )
            source = read_validated_performance_source_bundle(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
            )
            self.assertEqual(1, len(source.games))
            self.assertEqual(1, len(source.exclusions))
            excluded_id = source.exclusions[0].source_game_id
            engine = _FakeEngine()
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert result.run_id is not None
            replayed = read_persisted_performance_runs(
                path,
                run_ids=(result.run_id,),
            )[0]
            with closing(sqlite3.connect(path)) as connection:
                exclusions = connection.execute(
                    "SELECT source_game_id, reason_code "
                    "FROM performance_source_exclusions_v2"
                ).fetchall()
        self.assertEqual(1, result.excluded_game_count)
        self.assertNotIn(excluded_id, engine.calls)
        self.assertEqual(
            [(excluded_id, "unsupported_nonstandard_start_position")],
            exclusions,
        )
        assert replayed.source_receipt is not None
        self.assertEqual(source.exclusions, replayed.source_receipt.source_bundle.exclusions)

    def test_overlapping_games_are_analysed_but_overlap_remains_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "overlap.sqlite3"
            json_body, pgn_body = _overlapping_bodies()
            _, bundle_id = _create_legacy(
                path,
                json_body=json_body,
                pgn_body=pgn_body,
            )
            engine = _FakeEngine()
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert result.run_id is not None
            replayed = read_persisted_performance_runs(
                path,
                run_ids=(result.run_id,),
            )[0]
        self.assertEqual(2, result.analysed_game_count)
        self.assertEqual(1, result.chronology_overlap_pair_count)
        self.assertEqual(2, len(engine.calls))
        assert replayed.source_receipt is not None
        self.assertEqual(
            1,
            replayed.source_receipt.source_bundle.chronology_overlap_pair_count,
        )

    def test_v2_record_rejects_reordered_source_window_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.sqlite3"
            _, bundle_id = _create_legacy(path)
            source = read_validated_performance_source_bundle(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
            )
            engine = _FakeEngine()
            analysis = analyse_performance_games(
                tuple(reversed(source.games)),
                engine,
                requested_game_offset=0,
                requested_max_games=2,
            )
            store = PerformanceEvidenceStore(path)
            with self.assertRaisesRegex(Exception, "ordered pending"):
                store.record_source_replayed(
                    analysis,
                    source_bundle=source,
                    recorded_at_utc=RETRIEVED,
                )
            with closing(sqlite3.connect(path)) as connection:
                runs = connection.execute(
                    "SELECT count(*) FROM performance_analysis_runs_v1"
                ).fetchone()[0]
        self.assertEqual(0, runs)

    def test_receipt_and_run_contract_tampering_fail_replay(self) -> None:
        for target in ("receipt", "run_contract"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "subset.sqlite3"
                bundle_id = _create_subset(path)
                result = run_performance_source_batch(
                    path,
                    username=USERNAME,
                    bundle_id=bundle_id,
                    engine=_FakeEngine(),
                    clock=lambda: RETRIEVED,
                    max_games=10,
                )
                assert result.run_id is not None
                with closing(sqlite3.connect(path)) as connection:
                    if target == "receipt":
                        connection.execute(
                            "DROP TRIGGER "
                            "performance_source_bundle_receipts_v2_append_only_update"
                        )
                        connection.execute(
                            "UPDATE performance_source_bundle_receipts_v2 "
                            "SET contract_id = ?",
                            ("chesscom-performance-bundle-contract-v1:" + "0" * 64,),
                        )
                    else:
                        connection.execute(
                            "DROP TRIGGER "
                            "performance_analysis_run_contracts_v2_append_only_update"
                        )
                        connection.execute(
                            "UPDATE performance_analysis_run_contracts_v2 "
                            "SET source_registry_id = ? WHERE run_id = ?",
                            ("chesscom-performance-bundle-contract-registry-v1:" + "0" * 64, result.run_id),
                        )
                    connection.commit()
                with self.assertRaisesRegex(PerformanceReplayError, "content hash"):
                    read_persisted_performance_runs(path, run_ids=(result.run_id,))

    def test_missing_v2_run_contract_fails_before_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            bundle_id = _create_subset(path)
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=_FakeEngine(),
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert result.run_id is not None
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER "
                    "performance_analysis_run_contracts_v2_append_only_delete"
                )
                connection.execute(
                    "DELETE FROM performance_analysis_run_contracts_v2 "
                    "WHERE run_id = ?",
                    (result.run_id,),
                )
                connection.commit()
            with self.assertRaisesRegex(
                PerformanceReplayError, "one persistence contract"
            ):
                read_persisted_performance_runs(path, run_ids=(result.run_id,))

    def test_v2_raw_source_corruption_is_rejected_on_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            bundle_id = _create_subset(path)
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=_FakeEngine(),
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert result.run_id is not None
            source = read_validated_performance_source_bundle(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
            )
            raw_path = _raw_path(path, source.json_acquisition_id)
            raw = raw_path.read_bytes()
            raw_path.write_bytes(bytes((raw[0] ^ 1,)) + raw[1:])
            with self.assertRaisesRegex(
                PerformanceReplayError, "source bundle failed complete replay"
            ):
                read_persisted_performance_runs(path, run_ids=(result.run_id,))

    def test_v2_legacy_replay_rederives_normalized_rows_from_raw(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            _, bundle_id = _create_legacy(path)
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=_FakeEngine(),
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            assert result.run_id is not None
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_json_games_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_month_json_games_v2 "
                    "SET white_rating = white_rating + 1"
                )
                connection.commit()
            with self.assertRaisesRegex(
                PerformanceReplayError, "source bundle failed complete replay"
            ):
                read_persisted_performance_runs(path, run_ids=(result.run_id,))

    def test_v2_oversize_receipt_cell_fails_before_source_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            bundle_id = _create_subset(path)
            result = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
                engine=_FakeEngine(),
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert result.run_id is not None
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER "
                    "performance_source_bundle_receipts_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE performance_source_bundle_receipts_v2 "
                    "SET contract_id = ?",
                    ("x" * (64 * 1024 + 1),),
                )
                connection.commit()
            with patch(
                "probability_lab.performance_replay."
                "_read_validated_performance_source_bundle_with_inventory_receipt",
                side_effect=AssertionError("source replay must not run"),
            ):
                with self.assertRaisesRegex(PerformanceReplayError, "cell-size"):
                    read_persisted_performance_runs(path, run_ids=(result.run_id,))

    def test_source_mutation_during_engine_work_is_replayed_before_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.sqlite3"
            json_id, _, bundle_id = _create_source_store(path)
            raw_path = _raw_path(path, json_id)

            class _MutatingEngine(_FakeEngine):
                def analyse_complete_game(self, game):
                    positions = super().analyse_complete_game(game)
                    raw = raw_path.read_bytes()
                    raw_path.write_bytes(bytes((raw[0] ^ 1,)) + raw[1:])
                    return positions

            with self.assertRaisesRegex(Exception, "pre-persistence replay"):
                run_performance_source_batch(
                    path,
                    username=USERNAME,
                    bundle_id=bundle_id,
                    engine=_MutatingEngine(),
                    clock=lambda: RETRIEVED,
                    max_games=1,
                )
            with closing(sqlite3.connect(path)) as connection:
                run_count = connection.execute(
                    "SELECT count(*) FROM performance_analysis_runs_v1"
                ).fetchone()[0]
        self.assertEqual(0, run_count)

    def test_normalized_source_tamper_fails_before_engine_or_migration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.sqlite3"
            _, bundle_id = _create_legacy(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_json_games_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_month_json_games_v2 "
                    "SET white_rating = white_rating + 1"
                )
                connection.commit()
            engine = _FakeEngine()
            with self.assertRaisesRegex(Exception, "retained-source replay"):
                run_performance_source_batch(
                    path,
                    username=USERNAME,
                    bundle_id=bundle_id,
                    engine=engine,
                    clock=lambda: RETRIEVED,
                    max_games=1,
                )
            with closing(sqlite3.connect(path)) as connection:
                performance_table = connection.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'performance_analysis_runs_v1'"
                ).fetchone()[0]
        self.assertEqual([], engine.calls)
        self.assertEqual(0, performance_table)

    def test_mixed_v1_v2_replay_preserves_caller_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mixed.sqlite3"
            json_id, _, _ = _create_source_store(path)
            legacy = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=_FakeEngine(),
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            subset_bundle_id = _create_subset(path)
            v2 = run_performance_source_batch(
                path,
                username=USERNAME,
                bundle_id=subset_bundle_id,
                engine=_FakeEngine(_contract(node_limit=2_000)),
                clock=lambda: RETRIEVED,
                max_games=10,
            )
            assert legacy.run_id is not None and v2.run_id is not None
            replayed = read_persisted_performance_runs(
                path,
                run_ids=(v2.run_id, legacy.run_id),
            )
        self.assertEqual((v2.run_id, legacy.run_id), tuple(item.run_id for item in replayed))
        self.assertIsNotNone(replayed[0].source_receipt)
        self.assertIsNone(replayed[1].source_receipt)

    def test_subset_legacy_reader_still_refuses_v1_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            bundle_id = _create_subset(path)
            source = read_validated_performance_source_bundle(
                path,
                username=USERNAME,
                bundle_id=bundle_id,
            )
            with self.assertRaisesRegex(PerformanceTrustError, "read-only preflight"):
                run_performance_batch(
                    path,
                    username=USERNAME,
                    acquisition_id=source.json_acquisition_id,
                    engine=_FakeEngine(),
                    clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
                    max_games=1,
                )


if __name__ == "__main__":
    unittest.main()
