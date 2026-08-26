from __future__ import annotations

from contextlib import closing, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest

import probability_lab.chesscom_variant_quarantine as quarantine_module
from probability_lab.chesscom import (
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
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
STANDARD_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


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



def _second_pgn_as_odds_chess(
    *,
    event: str = "Live Chess - Odds Chess",
    include_setup: bool = True,
    include_fen: bool = True,
) -> str:
    text = MONTH_PGN.read_text(encoding="utf-8")
    marker = text.index('\n[Event "Synthetic Arena"]', 1)
    second = text[marker:].strip().replace(
        '[Event "Synthetic Arena"]', f'[Event "{event}"]', 1
    )
    tags: list[str] = []
    if include_setup:
        tags.append('[SetUp "1"]')
    if include_fen:
        tags.append(f'[FEN "{STANDARD_FEN}"]')
    if tags:
        second = second.replace('[Round "2"]', '[Round "2"]\n' + "\n".join(tags), 1)
    return second


def _mixed_json_with_oddschess() -> bytes:
    payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
    payload["games"][1]["rules"] = "oddschess"
    payload["games"][1]["pgn"] = _second_pgn_as_odds_chess()
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _mixed_pgn_with_oddschess(
    *,
    event: str = "Live Chess - Odds Chess",
    include_setup: bool = True,
    include_fen: bool = True,
) -> bytes:
    text = MONTH_PGN.read_text(encoding="utf-8")
    marker = text.index('\n[Event "Synthetic Arena"]', 1)
    first = text[:marker].strip()
    second = _second_pgn_as_odds_chess(
        event=event, include_setup=include_setup, include_fen=include_fen
    )
    return f"{first}\n\n{second}\n".encode("utf-8")


def _first_pgn_with_standard_setup_fen() -> bytes:
    text = _first_pgn_only().decode("utf-8")
    text = text.replace(
        '[Round "1"]',
        f'[Round "1"]\n[SetUp "1"]\n[FEN "{STANDARD_FEN}"]',
        1,
    )
    return text.encode("utf-8")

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

    def test_oddschess_json_and_pgn_quarantine_same_standard_identity(self) -> None:
        json_parsed = parse_chesscom_month_json_standard_subset(
            _mixed_json_with_oddschess(),
            request_contract=ChessComRequest.month_json(USERNAME, 2025, 1),
        )
        pgn_replay = (
            quarantine_module._parse_chesscom_month_pgn_standard_subset_with_routing(
                _mixed_pgn_with_oddschess(),
                request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
            )
        )
        pgn_parsed = pgn_replay.parsed

        self.assertEqual((1,), json_parsed.game_record_numbers)
        self.assertEqual((1,), pgn_parsed.game_record_numbers)
        self.assertEqual(
            (json_parsed.games[0].source_game_id,),
            (pgn_parsed.games[0].source_game_id,),
        )
        self.assertEqual(1, len(json_parsed.quarantined_games))
        self.assertEqual(1, len(pgn_parsed.quarantined_games))
        json_quarantine = json_parsed.quarantined_games[0]
        pgn_quarantine = pgn_parsed.quarantined_games[0]
        self.assertEqual(json_quarantine.source_game_id, pgn_quarantine.source_game_id)
        self.assertEqual("nonstandard_json_rules", json_quarantine.reason_code)
        self.assertEqual("nonstandard_pgn_variant", pgn_quarantine.reason_code)
        self.assertEqual("oddschess", json_quarantine.variant_detail)
        self.assertEqual("oddschess", pgn_quarantine.variant_detail)
        self.assertEqual("oddschess", pgn_replay.quarantine_routing_facts[0].normalized_variant)

    def test_oddschess_edges_fail_closed_and_standard_setup_fen_passes(self) -> None:
        payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        payload["games"][1]["rules"] = "atomic"
        with self.assertRaisesRegex(ChessComParseError, "unsupported rules value"):
            parse_chesscom_month_json_standard_subset(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                ),
                request_contract=ChessComRequest.month_json(USERNAME, 2025, 1),
            )

        with self.assertRaisesRegex(
            ChessComParseError, "incomplete or ambiguous Odds Chess marker"
        ):
            parse_chesscom_month_pgn_standard_subset(
                _mixed_pgn_with_oddschess(include_setup=False, include_fen=False),
                request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
            )

        parsed = parse_chesscom_month_pgn_standard_subset(
            _first_pgn_with_standard_setup_fen(),
            request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
        )
        self.assertEqual(1, len(parsed.games))
        self.assertEqual((), parsed.quarantined_games)
        self.assertEqual("1", parsed.games[0].pgn_headers["SetUp"])
        self.assertEqual(STANDARD_FEN, parsed.games[0].pgn_headers["FEN"])

    def test_private_json_routing_distinguishes_absent_null_and_present_pgn(self) -> None:
        request = ChessComRequest.month_json(USERNAME, 2025, 1)
        base = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        base["games"][1]["rules"] = "bughouse"
        bodies: dict[str, tuple[bytes, str | None]] = {}
        for state in ("absent", "explicit_null"):
            payload = json.loads(json.dumps(base))
            if state == "absent":
                payload["games"][1].pop("pgn")
            else:
                payload["games"][1]["pgn"] = None
            bodies[state] = (
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                ),
                None,
            )
        present_payload = json.loads(_mixed_json_with_declared_variant())
        present_pgn = present_payload["games"][1]["pgn"]
        assert isinstance(present_pgn, str)
        bodies["present"] = (
            json.dumps(
                present_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8"),
            hashlib.sha256(present_pgn.encode("utf-8")).hexdigest(),
        )

        for expected_state, (body, expected_hash) in bodies.items():
            with self.subTest(expected_state=expected_state):
                replay = quarantine_module._parse_chesscom_month_json_standard_subset_with_routing(
                    body, request_contract=request
                )
                public = parse_chesscom_month_json_standard_subset(
                    body, request_contract=request
                )
                self.assertEqual(public, replay.parsed)
                self.assertEqual(1, len(replay.quarantine_routing_facts))
                fact = replay.quarantine_routing_facts[0]
                self.assertEqual(expected_state, fact.embedded_pgn_state)
                self.assertEqual(expected_hash, fact.embedded_pgn_sha256)
                self.assertEqual("bughouse", fact.normalized_variant)
                self.assertEqual(
                    (("white", "opponent-two"), ("black", USERNAME)),
                    fact.player_ids_by_color,
                )
                self.assertEqual(
                    "canonical-json-record-sha256-v1",
                    fact.record_commitment_rule,
                )
                self.assertEqual(
                    {
                        "canonical_game_url",
                        "raw_record_hash",
                        "reason_code",
                        "record_number",
                        "source_game_id",
                        "variant_detail",
                    },
                    set(public.quarantined_games[0].to_mapping()),
                )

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

    def test_private_pgn_routing_retains_canonical_handles_and_commitment(self) -> None:
        body = _declared_bughouse_pgn(malformed=True)
        request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        replay = (
            quarantine_module._parse_chesscom_month_pgn_standard_subset_with_routing(
                body, request_contract=request
            )
        )
        public = parse_chesscom_month_pgn_standard_subset(
            body, request_contract=request
        )
        self.assertEqual(public, replay.parsed)
        self.assertEqual(1, len(replay.quarantine_routing_facts))
        fact = replay.quarantine_routing_facts[0]
        self.assertEqual("bughouse", fact.normalized_variant)
        self.assertEqual(
            (("white", "opponent-two"), ("black", USERNAME)),
            fact.player_ids_by_color,
        )
        self.assertEqual(
            "trimmed-utf8-pgn-block-sha256-v1",
            fact.record_commitment_rule,
        )
        self.assertEqual(
            public.quarantined_games[0].raw_record_hash,
            fact.raw_record_hash,
        )

    def test_private_pgn_routing_rejects_non_handle_player_identity(self) -> None:
        body = _declared_bughouse_pgn(malformed=True).replace(
            b'[White "opponent-two"]', b'[White "Not A ChessCom Handle"]', 1
        )
        public = parse_chesscom_month_pgn_standard_subset(
            body,
            request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
        )
        self.assertEqual(1, len(public.games))
        self.assertEqual(1, len(public.quarantined_games))
        self.assertEqual(
            "nonstandard_pgn_variant",
            public.quarantined_games[0].reason_code,
        )
        with self.assertRaisesRegex(
            ChessComParseError, "not a canonical Chess.com player handle"
        ):
            quarantine_module._parse_chesscom_month_pgn_standard_subset_with_routing(
                body,
                request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
            )

    def test_standard_pgn_retains_v1_broader_opponent_tag_acceptance(self) -> None:
        body = _first_pgn_only().replace(
            b'[Black "opponent-one"]', b'[Black "Opponent One"]', 1
        )
        parsed = parse_chesscom_month_pgn_standard_subset(
            body,
            request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
        )
        self.assertEqual(1, len(parsed.games))
        self.assertEqual("Opponent One", parsed.games[0].pgn_headers["Black"])
        self.assertEqual((), parsed.quarantined_games)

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

    def test_zero_quarantine_subset_falls_back_to_strict_full_month_bundle(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "subset.sqlite3"
            store = ChessComStandardSubsetEvidenceStore(path)
            client = _SequenceClient(
                [
                    _response(json_request, MONTH_JSON.read_bytes()),
                    _response(pgn_request, MONTH_PGN.read_bytes()),
                ]
            )
            collector = ChessComStandardSubsetCollector(
                client, store, clock=lambda: RETRIEVED
            )
            json_result = collector.collect(json_request)  # type: ignore[arg-type]
            pgn_result = collector.collect(pgn_request)  # type: ignore[arg-type]
            bundle_id = store.record_month_bundle(
                json_result, pgn_result, assessed_at_utc=RETRIEVED
            )
            with closing(sqlite3.connect(path)) as connection:
                bundle_rows = connection.execute(
                    "SELECT bundle_id, json_parser_version, pgn_parser_version, "
                    "trust_contract_version FROM chesscom_month_bundles_v3"
                ).fetchall()
                subset_receipt_count = connection.execute(
                    "SELECT count(*) "
                    "FROM chesscom_month_standard_subset_bundle_receipts_v4"
                ).fetchone()[0]
            inventory = read_trusted_chesscom_bundle_inventory(
                path, username=USERNAME, year=2025, month=1, max_bundles=2
            )
        self.assertEqual([json_request, pgn_request], client.calls)
        self.assertEqual(2, json_result.attempts + pgn_result.attempts)
        self.assertEqual(1, len(bundle_rows))
        self.assertEqual(bundle_id, bundle_rows[0][0])
        self.assertEqual(CHESSCOM_MONTH_JSON_PARSER_VERSION, bundle_rows[0][1])
        self.assertEqual(CHESSCOM_MONTH_PGN_PARSER_VERSION, bundle_rows[0][2])
        self.assertEqual(CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION, bundle_rows[0][3])
        self.assertEqual(0, subset_receipt_count)
        self.assertEqual(1, len(inventory.bundles))
        trusted = inventory.bundles[0]
        self.assertEqual(bundle_id, trusted.bundle_id)
        self.assertEqual(2, trusted.game_count)
        self.assertEqual(CHESSCOM_MONTH_JSON_PARSER_VERSION, trusted.json_parser_version)
        self.assertEqual(CHESSCOM_MONTH_PGN_PARSER_VERSION, trusted.pgn_parser_version)
        self.assertEqual(CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION, trusted.trust_contract_version)
        self.assertNotIn("subset_coverage", trusted.to_mapping())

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
