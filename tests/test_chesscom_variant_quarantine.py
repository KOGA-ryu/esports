from __future__ import annotations

from contextlib import closing, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.chesscom import (
    ChessComCollector,
    ChessComHttpResponse,
    ChessComParseError,
    ChessComRequest,
)
from probability_lab.chesscom_variant_quarantine import (
    CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
    parse_chesscom_month_json_standard_subset,
    parse_chesscom_month_pgn_standard_subset,
)
from probability_lab.chesscom_inventory import (
    ChessComInventoryError,
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.cli import main


FIXTURES = Path(__file__).parent / "fixtures"
MONTH_JSON = FIXTURES / "chesscom_month_2025_01.json"
MONTH_PGN = FIXTURES / "chesscom_month_2025_01.pgn"
INDEX = FIXTURES / "chesscom_archive_index.json"
USERNAME = "hikaru-fixture"
RETRIEVED = datetime(2025, 2, 1, tzinfo=timezone.utc)


def _mixed_json() -> bytes:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    payload["games"][1]["rules"] = "bughouse"
    payload["games"][1]["pgn"] = None
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _first_pgn_only() -> bytes:
    text = MONTH_PGN.read_text(encoding="utf-8")
    marker = text.index('\n[Event "Synthetic Arena"]', 1)
    return text[:marker].strip().encode("utf-8")


def _declared_bughouse_pgn(*, malformed: bool) -> bytes:
    text = MONTH_PGN.read_text(encoding="utf-8")
    marker = text.index('\n[Event "Synthetic Arena"]', 1)
    first = text[:marker].strip()
    second = text[marker:].strip().replace(
        '[Round "2"]', '[Round "2"]\n[Variant "Bughouse"]', 1
    )
    if malformed:
        second = second.replace(
            "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0",
            "this is deliberately not valid standard movetext",
        )
    return f"{first}\n\n{second}\n".encode("utf-8")


def _mixed_json_with_declared_variant() -> bytes:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    payload["games"][1]["rules"] = "bughouse"
    payload["games"][1]["pgn"] = payload["games"][1]["pgn"].replace(
        '[Round "2"]', '[Round "2"]\n[Variant "Bughouse"]', 1
    )
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _response(request: ChessComRequest, body: bytes) -> ChessComHttpResponse:
    return ChessComHttpResponse(
        request=request,
        attempt=1,
        status_code=200,
        content_type=(
            "application/x-chess-pgn"
            if request.canonical_url.endswith("/pgn")
            else "application/json"
        ),
        content_length=len(body),
        retry_after=None,
        final_url=request.canonical_url,
        body=body,
    )


class _SequenceClient:
    def __init__(self, responses: list[ChessComHttpResponse]) -> None:
        self.responses = responses
        self.calls: list[ChessComRequest] = []

    def fetch_once(
        self, request_contract: ChessComRequest, *, attempt: int
    ) -> ChessComHttpResponse:
        self.calls.append(request_contract)
        response = self.responses.pop(0)
        return replace(response, request=request_contract, attempt=attempt)


class ChessComVariantQuarantineTests(unittest.TestCase):
    def test_cli_dry_run_is_fixed_contract_and_zero_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "must-not-exist.sqlite3"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "ingest-chesscom-standard-subset",
                        USERNAME,
                        "--store",
                        str(store),
                    ]
                )
            payload = json.loads(stdout.getvalue())
            self.assertFalse(store.exists())
        self.assertEqual(0, code)
        self.assertEqual("dry-run-standard-subset-quarantine", payload["mode"])
        self.assertFalse(payload["network_access"])
        self.assertFalse(payload["would_create_store"])
        self.assertEqual(CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION, payload["contract_version"])

    def test_json_missing_pgn_nonstandard_record_is_typed_quarantine(self) -> None:
        parsed = parse_chesscom_month_json_standard_subset(
            _mixed_json(),
            request_contract=ChessComRequest.month_json(USERNAME, 2025, 1),
        )
        self.assertEqual(2, parsed.raw_item_count)
        self.assertEqual(1, len(parsed.games))
        self.assertEqual((1,), parsed.game_record_numbers)
        self.assertEqual(1, len(parsed.quarantined_games))
        item = parsed.quarantined_games[0]
        self.assertEqual(2, item.record_number)
        self.assertEqual("nonstandard_json_rules", item.reason_code)
        self.assertEqual("bughouse", item.variant_detail)
        self.assertEqual(64, len(item.raw_record_hash))

    def test_missing_pgn_is_never_quarantined_for_standard_rules(self) -> None:
        payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        payload["games"][0]["pgn"] = None
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with self.assertRaisesRegex(ChessComParseError, "pgn must be non-empty"):
            parse_chesscom_month_json_standard_subset(
                body,
                request_contract=ChessComRequest.month_json(USERNAME, 2025, 1),
            )

    def test_declared_nonstandard_pgn_skips_malformed_movetext_only_for_quarantine(self) -> None:
        parsed = parse_chesscom_month_pgn_standard_subset(
            _declared_bughouse_pgn(malformed=True),
            request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
        )
        self.assertEqual(2, parsed.raw_item_count)
        self.assertEqual(1, len(parsed.games))
        self.assertEqual("nonstandard_pgn_variant", parsed.quarantined_games[0].reason_code)
        self.assertEqual("Bughouse", parsed.quarantined_games[0].variant_detail)

    def test_exact_standard_sets_are_bundled_with_append_only_receipt(self) -> None:
        index_request = ChessComRequest.archives(USERNAME)
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        responses = [
            _response(index_request, INDEX.read_bytes()),
            _response(json_request, _mixed_json()),
            _response(pgn_request, _first_pgn_only()),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(path)
            client = _SequenceClient(responses)
            result = ChessComStandardSubsetCollector(
                client, store, clock=lambda: RETRIEVED
            ).collect_latest_months(USERNAME, month_count=1)  # type: ignore[arg-type]
            with closing(sqlite3.connect(path)) as connection:
                bundle = connection.execute(
                    "SELECT json_parser_version, pgn_parser_version, "
                    "trust_contract_version FROM chesscom_month_bundles_v3"
                ).fetchone()
                receipt = connection.execute(
                    "SELECT json_raw_item_count, json_quarantined_item_count, "
                    "pgn_raw_item_count, pgn_quarantined_item_count, "
                    "admitted_item_count, quarantined_source_game_count "
                    "FROM chesscom_month_standard_subset_bundle_receipts_v4"
                ).fetchone()
                assessments = connection.execute(
                    "SELECT disposition FROM chesscom_month_bundle_assessments_v3 "
                    "ORDER BY disposition"
                ).fetchall()
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "UPDATE chesscom_month_standard_subset_bundle_receipts_v4 "
                        "SET admitted_item_count = 2"
                    )
            inventory = read_trusted_chesscom_bundle_inventory(
                path, username=USERNAME, year=2025, month=1, max_bundles=2
            )
        self.assertEqual(3, result.network_requests)
        self.assertEqual(1, result.months[0].admitted_game_count)
        self.assertEqual(1, result.months[0].quarantined_source_game_count)
        self.assertEqual(CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION, bundle[2])
        self.assertEqual((2, 1, 1, 0, 1, 1), receipt)
        self.assertEqual([("candidate",), ("validated",)], assessments)
        self.assertEqual(1, len(inventory.bundles))
        trusted = inventory.bundles[0]
        self.assertEqual(1, trusted.game_count)
        self.assertEqual(2, trusted.json_raw_game_count)
        self.assertEqual(1, trusted.json_quarantined_game_count)
        self.assertEqual(1, trusted.quarantined_source_game_count)
        self.assertFalse(
            trusted.to_mapping()["subset_coverage"]["full_month_completeness_claimed"]
        )
        with self.assertRaises(ChessComInventoryError):
            replace(trusted, json_raw_game_count=999).to_mapping()
        forged = object.__new__(TrustedChessComMonthBundle)
        with self.assertRaises(Exception):
            forged.to_mapping()

    def test_standard_set_mismatch_is_never_promoted(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(path)
            client = _SequenceClient(
                [
                    _response(json_request, _mixed_json()),
                    _response(pgn_request, MONTH_PGN.read_bytes()),
                ]
            )
            collector = ChessComStandardSubsetCollector(
                client, store, clock=lambda: RETRIEVED
            )
            json_result = collector.collect(json_request)  # type: ignore[arg-type]
            pgn_result = collector.collect(pgn_request)  # type: ignore[arg-type]
            with self.assertRaisesRegex(Exception, "identity sets differ"):
                store.record_month_bundle(
                    json_result, pgn_result, assessed_at_utc=RETRIEVED
                )
            with closing(sqlite3.connect(path)) as connection:
                count = connection.execute(
                    "SELECT count(*) FROM chesscom_month_bundles_v3"
                ).fetchone()[0]
        self.assertEqual(0, count)

    def test_posthoc_subset_parser_reuses_preserved_legacy_error_with_later_clock(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        later = RETRIEVED + timedelta(days=3)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(path)
            with self.assertRaises(ChessComParseError):
                ChessComCollector(
                    _SequenceClient([_response(json_request, _mixed_json())]),  # type: ignore[arg-type]
                    store.base,
                    clock=lambda: RETRIEVED,
                ).collect(json_request)
            collector = ChessComStandardSubsetCollector(
                _SequenceClient(  # type: ignore[arg-type]
                    [
                        _response(json_request, _mixed_json()),
                        _response(pgn_request, _first_pgn_only()),
                    ]
                ),
                store,
                clock=lambda: later,
            )
            json_result = collector.collect(json_request)
            pgn_result = collector.collect(pgn_request)
            bundle_id = store.record_month_bundle(
                json_result, pgn_result, assessed_at_utc=later
            )
            inventory = read_trusted_chesscom_bundle_inventory(
                path, username=USERNAME, year=2025, month=1, max_bundles=2
            )
        self.assertEqual(bundle_id, inventory.bundles[0].bundle_id)
        self.assertEqual(RETRIEVED, json_result.acquisition.retrieved_at_utc)
        self.assertEqual(later, inventory.bundles[0].created_at_utc)

    def test_subset_replay_allows_exact_prior_legacy_source_validations(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        json_body = _mixed_json_with_declared_variant()
        pgn_body = _declared_bughouse_pgn(malformed=False)
        later = RETRIEVED + timedelta(days=4)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(path)
            legacy = ChessComCollector(
                _SequenceClient(  # type: ignore[arg-type]
                    [_response(json_request, json_body), _response(pgn_request, pgn_body)]
                ),
                store.base,
                clock=lambda: RETRIEVED,
            )
            legacy.collect(json_request)
            legacy.collect(pgn_request)
            subset = ChessComStandardSubsetCollector(
                _SequenceClient(  # type: ignore[arg-type]
                    [_response(json_request, json_body), _response(pgn_request, pgn_body)]
                ),
                store,
                clock=lambda: later,
            )
            json_result = subset.collect(json_request)
            pgn_result = subset.collect(pgn_request)
            bundle_id = store.record_month_bundle(
                json_result, pgn_result, assessed_at_utc=later
            )
            inventory = read_trusted_chesscom_bundle_inventory(
                path, username=USERNAME, year=2025, month=1, max_bundles=2
            )
        self.assertEqual(bundle_id, inventory.bundles[0].bundle_id)


if __name__ == "__main__":
    unittest.main()
