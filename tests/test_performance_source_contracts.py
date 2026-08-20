from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.chesscom import (
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComHttpResponse,
    ChessComRequest,
)
from probability_lab.chesscom_bundle_contracts import (
    CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
    CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    ChessComBundleContract,
    ChessComBundleContractError,
    LEGACY_FULL_MONTH_BUNDLE_CONTRACT,
    STANDARD_SUBSET_BUNDLE_CONTRACT,
    SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS,
    chesscom_bundle_contract_registry_id,
    resolve_chesscom_bundle_contract,
)
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.performance import (
    PerformanceTrustError,
    ValidatedPerformanceSourceBundle,
    performance_game_fingerprint,
    read_validated_performance_games,
    read_validated_performance_source_bundle,
)


FIXTURES = Path(__file__).parent / "fixtures"
MONTH_JSON = FIXTURES / "chesscom_month_2025_01.json"
MONTH_PGN = FIXTURES / "chesscom_month_2025_01.pgn"
USERNAME = "hikaru-fixture"
RETRIEVED = datetime(2025, 2, 1, tzinfo=timezone.utc)
LEGACY_FINGERPRINTS = (
    "913eeea45d25823cb66e2cc96780e797dc314491355556d581bb7c693fd7f788",
    "78acb4df0333dca84f527f66d202c1ced23035973d851f2881df53f9792f194d",
)


class _SequenceClient:
    def __init__(self, bodies: list[bytes]) -> None:
        self.bodies = bodies

    def fetch_once(
        self, request_contract: ChessComRequest, *, attempt: int
    ) -> ChessComHttpResponse:
        body = self.bodies.pop(0)
        content_type = (
            "application/x-chess-pgn"
            if request_contract.canonical_url.endswith("/pgn")
            else "application/json"
        )
        return ChessComHttpResponse(
            request=request_contract,
            attempt=attempt,
            status_code=200,
            content_type=content_type,
            content_length=len(body),
            retry_after=None,
            final_url=request_contract.canonical_url,
            body=body,
        )


def _mixed_json() -> bytes:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    payload["games"][1]["rules"] = "bughouse"
    payload["games"][1]["pgn"] = None
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def _first_pgn_only() -> bytes:
    text = MONTH_PGN.read_text(encoding="utf-8")
    marker = text.index('\n[Event "Synthetic Arena"]', 1)
    return text[:marker].strip().encode()


def _create_legacy(
    path: Path,
    *,
    json_body: bytes | None = None,
    pgn_body: bytes | None = None,
) -> tuple[str, str]:
    store = ChessComEvidenceStore(path)
    collector = ChessComCollector(
        _SequenceClient(  # type: ignore[arg-type]
            [json_body or MONTH_JSON.read_bytes(), pgn_body or MONTH_PGN.read_bytes()]
        ),
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(ChessComRequest.month_json(USERNAME, 2025, 1))
    pgn_result = collector.collect(ChessComRequest.month_pgn(USERNAME, 2025, 1))
    bundle_id = store.record_month_bundle(
        json_result, pgn_result, assessed_at_utc=RETRIEVED
    )
    return json_result.acquisition.acquisition_id, bundle_id


def _custom_start_bodies() -> tuple[bytes, bytes]:
    setup = (
        '[SetUp "1"]\n'
        '[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]'
    )
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    payload["games"][1]["pgn"] = payload["games"][1]["pgn"].replace(
        '[Round "2"]', f'[Round "2"]\n{setup}', 1
    )
    pgn = MONTH_PGN.read_text(encoding="utf-8").replace(
        '[Round "2"]', f'[Round "2"]\n{setup}', 1
    )
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(),
        pgn.encode(),
    )


def _overlapping_bodies() -> tuple[bytes, bytes]:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    payload["games"][1]["pgn"] = payload["games"][1]["pgn"].replace(
        '[UTCDate "2025.01.02"]', '[UTCDate "2025.01.01"]', 1
    )
    pgn = MONTH_PGN.read_text(encoding="utf-8").replace(
        '[UTCDate "2025.01.02"]', '[UTCDate "2025.01.01"]', 1
    )
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(),
        pgn.encode(),
    )


def _create_subset(path: Path) -> str:
    store = ChessComStandardSubsetEvidenceStore(path)
    collector = ChessComStandardSubsetCollector(
        _SequenceClient([_mixed_json(), _first_pgn_only()]),  # type: ignore[arg-type]
        store,
        clock=lambda: RETRIEVED,
    )
    json_result = collector.collect(ChessComRequest.month_json(USERNAME, 2025, 1))
    pgn_result = collector.collect(ChessComRequest.month_pgn(USERNAME, 2025, 1))
    return store.record_month_bundle(
        json_result, pgn_result, assessed_at_utc=RETRIEVED
    )


def _snapshot(root: Path) -> tuple[tuple[str, int, int, str], ...]:
    return tuple(
        (
            str(path.relative_to(root)),
            path.stat().st_size,
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    )


class PerformanceSourceContractTests(unittest.TestCase):
    def test_registry_is_exact_content_addressed_and_forgery_closed(self) -> None:
        self.assertEqual(2, len(SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS))
        self.assertEqual(
            "chesscom-performance-bundle-contract-registry-v1:"
            "54ecac03fe336c895a557a46c4ce8163f693d67150c758e45d26fd5896628f49",
            chesscom_bundle_contract_registry_id(),
        )
        for contract in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS:
            self.assertIs(
                contract,
                resolve_chesscom_bundle_contract(
                    json_parser_version=contract.json_parser_version,
                    pgn_parser_version=contract.pgn_parser_version,
                    trust_contract_version=contract.trust_contract_version,
                    assessor_version=contract.assessor_version,
                ),
            )
            self.assertEqual(contract.contract_id, contract.to_mapping()["contract_id"])
        with self.assertRaises(ChessComBundleContractError):
            resolve_chesscom_bundle_contract(
                json_parser_version=LEGACY_FULL_MONTH_BUNDLE_CONTRACT.json_parser_version,
                pgn_parser_version=LEGACY_FULL_MONTH_BUNDLE_CONTRACT.pgn_parser_version,
                trust_contract_version=(
                    LEGACY_FULL_MONTH_BUNDLE_CONTRACT.trust_contract_version
                ),
                assessor_version="forged-assessor-v1",
            )
        with self.assertRaises(ChessComBundleContractError):
            replace(
                STANDARD_SUBSET_BUNDLE_CONTRACT,
                full_month_completeness_claimed=True,
            )
        forged = object.__new__(ChessComBundleContract)
        with self.assertRaises(Exception):
            forged.to_mapping()

    def test_legacy_adapter_preserves_fingerprints_and_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "legacy.sqlite3"
            json_id, bundle_id = _create_legacy(path)
            before = _snapshot(root)
            source = read_validated_performance_source_bundle(
                path, username=USERNAME.upper(), bundle_id=bundle_id
            )
            bounded = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id
            )
            after = _snapshot(root)
        self.assertEqual(before, after)
        self.assertEqual(CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1, source.contract.source_replay_strategy)
        self.assertTrue(source.contract.full_month_completeness_claimed)
        self.assertTrue(source.contract.performance_persistence_supported)
        self.assertEqual((2, 2, 2, 0, 0, 0), (
            source.admitted_standard_game_count,
            source.json_raw_game_count,
            source.pgn_raw_game_count,
            source.json_quarantined_game_count,
            source.pgn_quarantined_game_count,
            source.quarantined_source_game_count,
        ))
        self.assertEqual(
            LEGACY_FINGERPRINTS,
            tuple(performance_game_fingerprint(game) for game in source.games),
        )
        self.assertEqual(source.games, bounded)

    def test_subset_replays_quarantine_and_emits_only_standard_games(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "subset.sqlite3"
            bundle_id = _create_subset(path)
            before = _snapshot(root)
            source = read_validated_performance_source_bundle(
                path, username=USERNAME, bundle_id=bundle_id
            )
            with self.assertRaisesRegex(
                PerformanceTrustError, "read-only preflight"
            ):
                read_validated_performance_games(
                    path,
                    username=USERNAME,
                    acquisition_id=source.json_acquisition_id,
                )
            after = _snapshot(root)
        self.assertEqual(before, after)
        self.assertEqual(CHESSCOM_STANDARD_SUBSET_REPLAY_V1, source.contract.source_replay_strategy)
        self.assertFalse(source.contract.full_month_completeness_claimed)
        self.assertFalse(source.contract.performance_persistence_supported)
        self.assertEqual((1, 2, 1, 1, 0, 1), (
            source.admitted_standard_game_count,
            source.json_raw_game_count,
            source.pgn_raw_game_count,
            source.json_quarantined_game_count,
            source.pgn_quarantined_game_count,
            source.quarantined_source_game_count,
        ))
        self.assertEqual(1, len(source.games))
        self.assertEqual("chess", source.games[0].rules)
        self.assertEqual(("f2f3", "e7e5", "g2g4", "d8h4"), source.games[0].uci_game.moves)

    def test_subset_receipt_tamper_fails_before_game_emission(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            bundle_id = _create_subset(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_subset_receipt_append_only_update"
                )
                connection.execute(
                    "UPDATE chesscom_month_standard_subset_bundle_receipts_v4 "
                    "SET json_raw_item_count = 3, json_quarantined_item_count = 2"
                )
                connection.commit()
            with self.assertRaisesRegex(
                PerformanceTrustError, "complete retained-source replay"
            ):
                read_validated_performance_source_bundle(
                    path, username=USERNAME, bundle_id=bundle_id
                )

    def test_custom_start_is_typed_exclusion_and_engine_batch_stays_closed(self) -> None:
        json_body, pgn_body = _custom_start_bodies()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            json_id, bundle_id = _create_legacy(
                path, json_body=json_body, pgn_body=pgn_body
            )
            source = read_validated_performance_source_bundle(
                path, username=USERNAME, bundle_id=bundle_id
            )
            with self.assertRaisesRegex(
                PerformanceTrustError, "unsupported by the engine-batch adapter"
            ):
                read_validated_performance_games(
                    path, username=USERNAME, acquisition_id=json_id
                )
        self.assertEqual(2, source.admitted_standard_game_count)
        self.assertEqual(1, len(source.games))
        self.assertEqual(1, len(source.exclusions))
        self.assertEqual(
            "unsupported_nonstandard_start_position",
            source.exclusions[0].reason_code,
        )

    def test_overlap_is_audited_but_engine_batch_preserves_strict_refusal(self) -> None:
        json_body, pgn_body = _overlapping_bodies()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            json_id, bundle_id = _create_legacy(
                path, json_body=json_body, pgn_body=pgn_body
            )
            source = read_validated_performance_source_bundle(
                path, username=USERNAME, bundle_id=bundle_id
            )
            with self.assertRaisesRegex(
                Exception, "overlap or have ambiguous chronological order"
            ):
                read_validated_performance_games(
                    path, username=USERNAME, acquisition_id=json_id
                )
        self.assertEqual(2, len(source.games))
        self.assertEqual(1, source.chronology_overlap_pair_count)

    def test_wrong_contract_or_assessor_is_rejected(self) -> None:
        for damage in ("contract", "assessor"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "legacy.sqlite3"
                _, bundle_id = _create_legacy(path)
                with closing(sqlite3.connect(path)) as connection:
                    if damage == "contract":
                        connection.execute(
                            "DROP TRIGGER chesscom_bundles_v3_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_bundles_v3 "
                            "SET trust_contract_version = 'unsupported-contract-v1'"
                        )
                    else:
                        connection.execute(
                            "DROP TRIGGER chesscom_bundle_assessments_v3_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_bundle_assessments_v3 "
                            "SET assessor_version = 'forged-assessor-v1' "
                            "WHERE disposition = 'validated' AND assessor_version = ?",
                            (CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,),
                        )
                    connection.commit()
                with self.assertRaises(PerformanceTrustError):
                    read_validated_performance_source_bundle(
                        path, username=USERNAME, bundle_id=bundle_id
                    )

    def test_source_bundle_direct_replace_and_object_new_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            _, bundle_id = _create_legacy(path)
            source = read_validated_performance_source_bundle(
                path, username=USERNAME, bundle_id=bundle_id
            )
        with self.assertRaises(PerformanceTrustError):
            replace(source, admitted_standard_game_count=1)
        with self.assertRaises(PerformanceTrustError):
            replace(source, games=tuple(reversed(source.games)))
        with self.assertRaises(PerformanceTrustError):
            replace(
                source,
                contract=replace(
                    source.contract,
                    performance_persistence_supported=False,
                ),
            )
        forged = object.__new__(ValidatedPerformanceSourceBundle)
        with self.assertRaises(Exception):
            forged.__post_init__()


if __name__ == "__main__":
    unittest.main()
