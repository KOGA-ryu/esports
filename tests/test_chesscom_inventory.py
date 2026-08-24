from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import probability_lab.chesscom_inventory as inventory_module
from probability_lab.canonical import semantic_id
from probability_lab.cli import main
from probability_lab.chesscom import ChessComRequest
from probability_lab.chesscom_inventory import (
    ChessComInventoryError,
    MAX_CHESSCOM_INVENTORY_BUNDLES,
    TrustedChessComBundleInventory,
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from test_chesscom_variant_quarantine import (
    _SequenceClient,
    _declared_bughouse_pgn,
    _first_pgn_only,
    _mixed_json,
    _response,
)
from test_performance_evidence import (
    RETRIEVED,
    USERNAME,
    _create_corrected_pgn_bundle,
    _create_source_store,
    _february_bodies,
    _raw_path,
)


def _tree_snapshot(root: Path) -> tuple[tuple[str, int, int, str], ...]:
    return tuple(
        (
            str(candidate.relative_to(root)),
            candidate.stat().st_size,
            candidate.stat().st_mtime_ns,
            hashlib.sha256(candidate.read_bytes()).hexdigest(),
        )
        for candidate in sorted(root.rglob("*"))
        if candidate.is_file()
    )


def _create_subset_source_store(database: Path) -> str:
    json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
    pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
    store = ChessComStandardSubsetEvidenceStore(database)
    collector = ChessComStandardSubsetCollector(
        _SequenceClient(
            [
                _response(json_request, _mixed_json()),
                _response(pgn_request, _first_pgn_only()),
            ]
        ),
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(json_request)
    pgn_result = collector.collect(pgn_request)
    return store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=RETRIEVED,
    )


class ChessComInventoryTests(unittest.TestCase):
    def test_public_inventory_preserves_broad_quarantine_opponent_tag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "subset.sqlite3"
            json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
            pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
            pgn_body = _declared_bughouse_pgn(malformed=True).replace(
                b'[White "opponent-two"]',
                b'[White "Not A ChessCom Handle"]',
                1,
            )
            store = ChessComStandardSubsetEvidenceStore(database)
            collector = ChessComStandardSubsetCollector(
                _SequenceClient(
                    [
                        _response(json_request, _mixed_json()),
                        _response(pgn_request, pgn_body),
                    ]
                ),
                store,
                clock=lambda: RETRIEVED,
            )
            bundle_id = store.record_month_bundle(
                collector.collect(json_request),
                collector.collect(pgn_request),
                assessed_at_utc=RETRIEVED,
            )
            public = read_trusted_chesscom_bundle_inventory(
                database,
                username=USERNAME,
                year=2025,
                month=1,
                max_bundles=2,
            )
            self.assertEqual((bundle_id,), tuple(
                item.bundle_id for item in public.bundles
            ))
            with self.assertRaisesRegex(
                ChessComInventoryError,
                "do not parse under pinned parsers",
            ):
                inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                    database,
                    username=USERNAME,
                    bundle_id=bundle_id,
                )

    def test_private_exact_subset_routing_reuses_one_parse_per_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "subset.sqlite3"
            bundle_id = _create_subset_source_store(database)
            public_before = read_trusted_chesscom_bundle_inventory(
                database,
                username=USERNAME,
                year=2025,
                month=1,
                max_bundles=2,
            )
            json_parser = getattr(
                inventory_module,
                "_parse_chesscom_month_json_standard_subset_with_routing",
            )
            pgn_parser = getattr(
                inventory_module,
                "_parse_chesscom_month_pgn_standard_subset_with_routing",
            )
            with (
                patch.object(
                    inventory_module,
                    "_parse_chesscom_month_json_standard_subset_with_routing",
                    wraps=json_parser,
                ) as json_replay,
                patch.object(
                    inventory_module,
                    "_parse_chesscom_month_pgn_standard_subset_with_routing",
                    wraps=pgn_parser,
                ) as pgn_replay,
            ):
                replay = inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                    database,
                    username=USERNAME,
                    bundle_id=bundle_id,
                )
            public_after = read_trusted_chesscom_bundle_inventory(
                database,
                username=USERNAME,
                year=2025,
                month=1,
                max_bundles=2,
            )

        self.assertEqual(1, json_replay.call_count)
        self.assertEqual(1, pgn_replay.call_count)
        self.assertEqual(public_before.inventory_id, public_after.inventory_id)
        self.assertEqual(public_before.to_mapping(), public_after.to_mapping())
        self.assertFalse(replay.inventory.truncated)
        self.assertEqual(
            (bundle_id,),
            tuple(item.bundle_id for item in replay.inventory.bundles),
        )
        routing = replay.routing
        self.assertEqual(bundle_id, routing.trusted_bundle.bundle_id)
        self.assertEqual(RETRIEVED, routing.json_parsed_at_utc)
        self.assertEqual(RETRIEVED, routing.pgn_parsed_at_utc)
        self.assertEqual(
            (1,), tuple(item[0] for item in routing.json_admitted_members)
        )
        self.assertEqual(
            (1,), tuple(item[0] for item in routing.pgn_admitted_members)
        )
        self.assertEqual(
            (2,), tuple(item.record_number for item in routing.json_quarantines)
        )
        self.assertEqual((), routing.pgn_quarantines)

    def test_private_exact_legacy_routing_conserves_zero_quarantine_members(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _, _, bundle_id = _create_source_store(database)
            replay = inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                database,
                username=USERNAME,
                bundle_id=bundle_id,
            )
        routing = replay.routing
        self.assertIsNone(routing.trusted_bundle.json_raw_game_count)
        self.assertIsNone(routing.trusted_bundle.pgn_raw_game_count)
        self.assertEqual((), routing.json_quarantines)
        self.assertEqual((), routing.pgn_quarantines)
        self.assertEqual(
            (1, 2), tuple(item[0] for item in routing.json_admitted_members)
        )
        self.assertEqual(
            (1, 2), tuple(item[0] for item in routing.pgn_admitted_members)
        )
        self.assertEqual(RETRIEVED, routing.json_parsed_at_utc)
        self.assertEqual(RETRIEVED, routing.pgn_parsed_at_utc)

    def test_private_exact_routing_never_falls_back_to_a_different_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _, _, original_bundle = _create_source_store(database)
            _, _, corrected_bundle = _create_corrected_pgn_bundle(database)
            original = inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                database,
                username=USERNAME,
                bundle_id=original_bundle,
            )
            self.assertEqual(
                original_bundle, original.routing.trusted_bundle.bundle_id
            )
            self.assertNotEqual(
                corrected_bundle, original.routing.trusted_bundle.bundle_id
            )
            missing_bundle = "chesscom-month-bundle-v2:" + "f" * 64
            with self.assertRaisesRegex(ChessComInventoryError, "exact bundle_id"):
                inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                    database,
                    username=USERNAME,
                    bundle_id=missing_bundle,
                )

    def test_private_legacy_routing_rejects_persisted_parse_clock_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _, _, bundle_id = _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER "
                    "chesscom_parsed_observations_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_parsed_observations_v2 "
                    "SET parsed_at_utc = '2025-02-02T00:00:00Z'"
                )
                connection.commit()
            with self.assertRaisesRegex(
                ChessComInventoryError, "legacy parse chronology differs"
            ):
                inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                    database,
                    username=USERNAME,
                    bundle_id=bundle_id,
                )

    def test_private_routing_rejects_persisted_quarantine_mismatch_and_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "subset.sqlite3"
            bundle_id = _create_subset_source_store(database)
            with patch.object(
                inventory_module,
                "_MAX_CHESSCOM_INVENTORY_TOTAL_QUARANTINE_ROUTING_FACTS",
                0,
            ):
                with self.assertRaisesRegex(
                    ChessComInventoryError, "routing facts exceed"
                ):
                    inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                        database,
                        username=USERNAME,
                        bundle_id=bundle_id,
                    )
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_subset_quarantine_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_month_standard_subset_quarantines_v4 "
                    "SET variant_detail = 'crazyhouse'"
                )
                connection.commit()
            with self.assertRaisesRegex(
                ChessComInventoryError, "quarantine rows differ"
            ):
                inventory_module._read_trusted_chesscom_bundle_quarantine_routing(
                    database,
                    username=USERNAME,
                    bundle_id=bundle_id,
                )

    def test_cli_lists_exact_bundle_ids_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "source.sqlite3"
            json_id, pgn_id, bundle_id = _create_source_store(database)
            before = _tree_snapshot(root)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "list-chesscom-bundles",
                        USERNAME.upper(),
                        "--store",
                        str(database),
                        "--year",
                        "2025",
                        "--month",
                        "1",
                        "--max-bundles",
                        "2",
                    ]
                )
            payload = json.loads(stdout.getvalue())
            self.assertEqual(0, code)
            self.assertEqual("", stderr.getvalue())
            self.assertEqual(before, _tree_snapshot(root))
            self.assertEqual(
                "read-only-trusted-chesscom-bundle-inventory",
                payload["mode"],
            )
            self.assertFalse(payload["database_writes"])
            self.assertEqual(0, payload["source_network_requests"])
            self.assertEqual(bundle_id, payload["bundles"][0]["bundle_id"])
            self.assertEqual(
                json_id, payload["bundles"][0]["json_acquisition_id"]
            )
            self.assertEqual(
                pgn_id, payload["bundles"][0]["pgn_acquisition_id"]
            )

    def test_exact_inventory_is_immutable_deterministic_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "source.sqlite3"
            json_id, pgn_id, bundle_id = _create_source_store(database)
            before = _tree_snapshot(root)

            with (
                patch("urllib.request.urlopen", side_effect=AssertionError("network")),
                patch(
                    "probability_lab.chesscom.ChessComEvidenceStore",
                    side_effect=AssertionError("migration"),
                ),
            ):
                inventory = read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME.upper()
                )
            repeated = read_trusted_chesscom_bundle_inventory(
                database, username=USERNAME
            )

            self.assertEqual(inventory, repeated)
            self.assertEqual(before, _tree_snapshot(root))
            self.assertIsInstance(inventory, TrustedChessComBundleInventory)
            self.assertEqual(inventory.username, USERNAME)
            self.assertFalse(inventory.truncated)
            self.assertEqual(len(inventory.bundles), 1)
            row = inventory.bundles[0]
            self.assertIsInstance(row, TrustedChessComMonthBundle)
            self.assertEqual(row.bundle_id, bundle_id)
            self.assertEqual(row.json_acquisition_id, json_id)
            self.assertEqual(row.pgn_acquisition_id, pgn_id)
            self.assertEqual((row.year, row.month, row.game_count), (2025, 1, 2))
            self.assertEqual(row.created_at_utc, RETRIEVED)
            self.assertEqual(row.json_retrieved_at_utc, RETRIEVED)
            self.assertEqual(row.pgn_retrieved_at_utc, RETRIEVED)
            self.assertEqual(row.bundle_dispositions, ("candidate", "validated"))
            self.assertEqual(row.json_dispositions, ("candidate", "validated"))
            self.assertEqual(row.pgn_dispositions, ("candidate", "validated"))

            row_mapping = row.to_mapping()
            row_id = row_mapping.pop("inventory_row_id")
            self.assertEqual(
                row_id,
                semantic_id("chesscom-trusted-bundle-inventory-row-v1", row_mapping),
            )
            self.assertEqual(
                inventory.inventory_id,
                semantic_id(
                    "chesscom-trusted-bundle-inventory-v1",
                    {
                        "bundle_row_ids": [row.inventory_row_id],
                        "max_bundles": 24,
                        "month": None,
                        "truncated": False,
                        "username": USERNAME,
                        "year": None,
                    },
                ),
            )
            with self.assertRaises(FrozenInstanceError):
                inventory.username = "different"  # type: ignore[misc]
            with self.assertRaises(FrozenInstanceError):
                row.game_count = 3  # type: ignore[misc]
            with self.assertRaises(ChessComInventoryError):
                replace(row, game_count=0)

    def test_corrected_versions_filters_order_and_truncation_are_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _, _, original_bundle = _create_source_store(database)
            _, _, corrected_bundle = _create_corrected_pgn_bundle(database)
            february_json, february_pgn = _february_bodies()
            _, _, february_bundle = _create_source_store(
                database,
                json_body=february_json,
                pgn_body=february_pgn,
                year=2025,
                month=2,
                retrieved_at_utc=datetime(2025, 3, 1, tzinfo=timezone.utc),
            )

            inventory = read_trusted_chesscom_bundle_inventory(
                database, username=USERNAME
            )
            self.assertEqual(
                [item.bundle_id for item in inventory.bundles],
                [february_bundle, corrected_bundle, original_bundle],
            )
            self.assertEqual([item.month for item in inventory.bundles], [2, 1, 1])

            january = read_trusted_chesscom_bundle_inventory(
                database, username=USERNAME, year=2025, month=1
            )
            self.assertEqual(
                [item.bundle_id for item in january.bundles],
                [corrected_bundle, original_bundle],
            )
            self.assertFalse(january.truncated)

            bounded = read_trusted_chesscom_bundle_inventory(
                database, username=USERNAME, max_bundles=2
            )
            self.assertTrue(bounded.truncated)
            self.assertEqual(
                [item.bundle_id for item in bounded.bundles],
                [february_bundle, corrected_bundle],
            )
            self.assertNotEqual(bounded.inventory_id, inventory.inventory_id)

            other = read_trusted_chesscom_bundle_inventory(
                database, username="magnuscarlsen"
            )
            self.assertEqual(other.bundles, ())
            self.assertFalse(other.truncated)
            self.assertNotIn(original_bundle, str(other.to_mapping()))

    def test_subsecond_correction_order_is_parsed_before_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _, _, original_bundle = _create_source_store(database)
            _, _, corrected_bundle = _create_corrected_pgn_bundle(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_bundles_v3_append_only_update"
                )
                connection.execute(
                    "DROP TRIGGER "
                    "chesscom_bundle_assessments_v3_append_only_update"
                )
                for bundle_id, timestamp in (
                    (original_bundle, "2025-02-02T00:00:00Z"),
                    (corrected_bundle, "2025-02-02T00:00:00.500000Z"),
                ):
                    connection.execute(
                        "UPDATE chesscom_month_bundles_v3 "
                        "SET created_at_utc = ? WHERE bundle_id = ?",
                        (timestamp, bundle_id),
                    )
                    connection.execute(
                        "UPDATE chesscom_month_bundle_assessments_v3 "
                        "SET assessed_at_utc = ? WHERE bundle_id = ?",
                        (timestamp, bundle_id),
                    )
                connection.commit()

            inventory = read_trusted_chesscom_bundle_inventory(
                database, username=USERNAME, max_bundles=1
            )
            self.assertTrue(inventory.truncated)
            self.assertEqual(inventory.bundles[0].bundle_id, corrected_bundle)
            self.assertEqual(
                inventory.bundles[0].created_at_utc.microsecond, 500_000
            )

    def test_input_bounds_fail_before_inventory_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database)

            for username in ("", "bad/name", "line\nbreak", None):
                with self.subTest(username=username):
                    with self.assertRaises(ChessComInventoryError):
                        read_trusted_chesscom_bundle_inventory(
                            database, username=username  # type: ignore[arg-type]
                        )
            for maximum in (
                True,
                0,
                -1,
                1.5,
                MAX_CHESSCOM_INVENTORY_BUNDLES + 1,
            ):
                with self.subTest(maximum=maximum):
                    with self.assertRaises(ChessComInventoryError):
                        read_trusted_chesscom_bundle_inventory(
                            database,
                            username=USERNAME,
                            max_bundles=maximum,  # type: ignore[arg-type]
                        )
            for year in (True, 2006, 10_000, 2025.0):
                with self.subTest(year=year):
                    with self.assertRaises(ChessComInventoryError):
                        read_trusted_chesscom_bundle_inventory(
                            database,
                            username=USERNAME,
                            year=year,  # type: ignore[arg-type]
                        )
            for month in (True, 0, 13, 1.0):
                with self.subTest(month=month):
                    with self.assertRaises(ChessComInventoryError):
                        read_trusted_chesscom_bundle_inventory(
                            database,
                            username=USERNAME,
                            year=2025,
                            month=month,  # type: ignore[arg-type]
                        )
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME, month=1
                )
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    str(database), username=USERNAME  # type: ignore[arg-type]
                )

    def test_missing_directory_symlink_and_incomplete_schema_fail_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.sqlite3"
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(missing, username=USERNAME)
            self.assertFalse(missing.exists())

            child_directory = root / "not-a-database"
            child_directory.mkdir()
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    child_directory, username=USERNAME
                )

            incomplete = root / "incomplete.sqlite3"
            with closing(sqlite3.connect(incomplete)) as connection:
                connection.execute("CREATE TABLE marker(value TEXT)")
            incomplete_before = _tree_snapshot(root)
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    incomplete, username=USERNAME
                )
            self.assertEqual(incomplete_before, _tree_snapshot(root))

            link = root / "linked.sqlite3"
            link.symlink_to(incomplete)
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(link, username=USERNAME)

    def test_candidate_only_sources_are_not_presented_as_bundles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database, pair=False)
            inventory = read_trusted_chesscom_bundle_inventory(
                database, username=USERNAME
            )
            self.assertEqual(inventory.bundles, ())
            self.assertFalse(inventory.truncated)

    def test_missing_required_migration_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DELETE FROM schema_migrations WHERE migration_id = ?",
                    ("2026-08-15-chesscom-standard-mainline-trust-v3",),
                )
                connection.commit()
            with self.assertRaisesRegex(
                ChessComInventoryError, "migration set"
            ):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME
                )

    def test_normalized_row_tamper_is_detected_by_raw_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_json_games_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_month_json_games_v2 "
                    "SET white_rating = white_rating + 1 "
                    "WHERE rowid = (SELECT min(rowid) "
                    "FROM chesscom_month_json_games_v2)"
                )
                connection.commit()
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME
                )

    def test_source_observation_semantic_identity_tamper_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            json_id, _, _ = _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER source_observations_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE source_observations_v2 SET request_id = ? "
                    "WHERE acquisition_id = ?",
                    ("chesscom-request-v1:" + "f" * 64, json_id),
                )
                connection.commit()
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME
                )

    def test_bundle_semantic_identity_tamper_is_detected_before_raw_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_bundles_v3_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_month_bundles_v3 SET month = 2"
                )
                connection.commit()
            with patch(
                "probability_lab.chesscom_inventory._open_raw_member",
                side_effect=AssertionError("raw admission should not start"),
            ) as verifier:
                with self.assertRaisesRegex(
                    ChessComInventoryError, "semantic identity"
                ):
                    read_trusted_chesscom_bundle_inventory(
                        database, username=USERNAME
                    )
            verifier.assert_not_called()

    def test_unexpected_bundle_child_is_detected_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _, _, bundle_id = _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_bundle_game_v3_requires_exact_members"
                )
                connection.execute(
                    """
                    INSERT INTO chesscom_month_bundle_games_v3(
                        bundle_id, source_game_id, json_mainline_hash,
                        pgn_mainline_hash, json_rules,
                        json_variant_semantics, pgn_variant_semantics
                    ) VALUES (?, ?, ?, ?, 'chess', 'standard_default',
                              'standard_default')
                    """,
                    (
                        bundle_id,
                        "chesscom-game-v1:" + "f" * 64,
                        "a" * 64,
                        "a" * 64,
                    ),
                )
                connection.commit()
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME
                )

    def test_raw_hash_and_no_follow_boundary_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "source.sqlite3"
            json_id, _, _ = _create_source_store(database)
            raw = _raw_path(database, json_id)
            body = raw.read_bytes()
            raw.write_bytes(bytes([body[0] ^ 1]) + body[1:])
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "source.sqlite3"
            json_id, _, _ = _create_source_store(database)
            raw = _raw_path(database, json_id)
            target = root / "outside.bin"
            target.write_bytes(raw.read_bytes())
            raw.unlink()
            raw.symlink_to(target)
            with self.assertRaises(ChessComInventoryError):
                read_trusted_chesscom_bundle_inventory(
                    database, username=USERNAME
                )

    def test_retained_descriptor_prevents_post_cap_path_swap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "source.sqlite3"
            json_id, pgn_id, _ = _create_source_store(database)
            json_raw = _raw_path(database, json_id)
            pgn_raw = _raw_path(database, pgn_id)
            saved_correct = root / "saved-correct-json.bin"
            os.replace(json_raw, saved_correct)
            json_raw.write_bytes(b"{}")
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER source_observations_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE source_observations_v2 SET content_length = NULL "
                    "WHERE acquisition_id = ?",
                    (json_id,),
                )
                connection.commit()

            original_reader = inventory_module._read_open_raw
            swapped = False

            def swap_then_read(member):
                nonlocal swapped
                if member.acquisition_id == json_id and not swapped:
                    os.replace(saved_correct, json_raw)
                    swapped = True
                return original_reader(member)

            with (
                patch(
                    "probability_lab.chesscom_inventory."
                    "MAX_CHESSCOM_INVENTORY_TOTAL_RAW_BYTES",
                    pgn_raw.stat().st_size + 2,
                ),
                patch(
                    "probability_lab.chesscom_inventory._read_open_raw",
                    side_effect=swap_then_read,
                ),
            ):
                with self.assertRaisesRegex(
                    ChessComInventoryError, "raw source integrity verification"
                ):
                    read_trusted_chesscom_bundle_inventory(
                        database, username=USERNAME
                    )
            self.assertTrue(swapped)

    def test_game_cap_uses_verified_parsed_count_not_summary_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database)
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    "DROP TRIGGER "
                    "chesscom_parsed_observations_v2_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_parsed_observations_v2 SET item_count = 1"
                )
                connection.commit()
            with (
                patch(
                    "probability_lab.chesscom_inventory."
                    "MAX_CHESSCOM_INVENTORY_TOTAL_GAMES",
                    1,
                ),
                patch(
                    "probability_lab.chesscom_inventory._verify_normalized_rows",
                    side_effect=AssertionError(
                        "normalized rows should not materialize after the parsed cap"
                    ),
                ) as normalized_verifier,
            ):
                with self.assertRaisesRegex(
                    ChessComInventoryError, "aggregate bound"
                ):
                    read_trusted_chesscom_bundle_inventory(
                        database, username=USERNAME
                    )
            normalized_verifier.assert_not_called()

    def test_aggregate_raw_cap_is_enforced_before_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "source.sqlite3"
            _create_source_store(database)
            with (
                patch(
                    "probability_lab.chesscom_inventory."
                    "MAX_CHESSCOM_INVENTORY_TOTAL_RAW_BYTES",
                    1,
                ),
                patch(
                    "probability_lab.chesscom_inventory._read_open_raw",
                    side_effect=AssertionError("raw reading should not start"),
                ) as verifier,
            ):
                with self.assertRaisesRegex(
                    ChessComInventoryError, "aggregate byte bound"
                ):
                    read_trusted_chesscom_bundle_inventory(
                        database, username=USERNAME
                    )
            verifier.assert_not_called()


if __name__ == "__main__":
    unittest.main()
