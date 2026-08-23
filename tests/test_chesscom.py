from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.message import Message
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from probability_lab.acquisition import read_acquisition_rows
from probability_lab.canonical import semantic_id
from probability_lab.chesscom import (
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
    MAX_RESPONSE_BYTES,
    ChessComCollector,
    ChessComConsistencyError,
    ChessComEvidenceStore,
    ChessComHttpClient,
    ChessComHttpResponse,
    ChessComMonthlyJson,
    ChessComMonthlyPgn,
    ChessComParseError,
    ChessComRequest,
    ChessComResponseError,
    ChessComTransportError,
    classify_chesscom_response,
    load_validated_chesscom_pgn,
    load_validated_chesscom_pgn_read_only,
    parse_chesscom_archive_index,
    parse_chesscom_month_json,
    parse_chesscom_month_pgn,
    read_chesscom_game_rows,
)
from probability_lab.cli import main
from probability_lab.ledger import LedgerConflictError, assert_integrity


FIXTURES = Path(__file__).parent / "fixtures"
INDEX = FIXTURES / "chesscom_archive_index.json"
MONTH_JSON = FIXTURES / "chesscom_month_2025_01.json"
MONTH_PGN = FIXTURES / "chesscom_month_2025_01.pgn"
RETRIEVED = datetime(2025, 2, 1, tzinfo=timezone.utc)
USERNAME = "hikaru-fixture"


def _response(
    request: ChessComRequest,
    body: bytes,
    *,
    attempt: int = 1,
    status: int = 200,
    content_type: str | None = None,
    retry_after: str | None = None,
    final_url: str | None = None,
) -> ChessComHttpResponse:
    if content_type is None:
        content_type = (
            "application/x-chess-pgn; charset=utf-8"
            if request.canonical_url.endswith("/pgn")
            else "application/json; charset=utf-8"
        )
    return ChessComHttpResponse(
        request=request,
        attempt=attempt,
        status_code=status,
        content_type=content_type,
        content_length=len(body),
        retry_after=retry_after,
        final_url=final_url or request.canonical_url,
        body=body,
    )


def _database_snapshot(path: Path) -> tuple[bytes, tuple[int, int, int], tuple[tuple, ...]]:
    stat = path.stat()
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        schema = tuple(
            connection.execute(
                """
                SELECT type, name, tbl_name, sql
                FROM sqlite_master
                ORDER BY type, name
                """
            ).fetchall()
        )
    return (
        path.read_bytes(),
        (stat.st_mode & 0o777, stat.st_mtime_ns, stat.st_size),
        schema,
    )


def _tree_snapshot(root: Path) -> tuple[tuple[object, ...], ...]:
    paths = (root, *sorted(root.rglob("*")))
    rows = []
    for path in paths:
        stat = path.stat()
        relative = "." if path == root else str(path.relative_to(root))
        body_hash = (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file()
            else None
        )
        rows.append(
            (
                relative,
                path.is_dir(),
                stat.st_mode & 0o777,
                stat.st_mtime_ns,
                stat.st_size,
                body_hash,
            )
        )
    return tuple(rows)


class _SequenceClient:
    def __init__(self, responses: list[ChessComHttpResponse]) -> None:
        self.responses = responses
        self.calls: list[tuple[ChessComRequest, int]] = []

    def fetch_once(
        self, request_contract: ChessComRequest, *, attempt: int
    ) -> ChessComHttpResponse:
        self.calls.append((request_contract, attempt))
        response = self.responses.pop(0)
        return replace(response, request=request_contract, attempt=attempt)


class ChessComTests(unittest.TestCase):
    def test_requests_are_canonical_public_and_contact_free(self) -> None:
        index = ChessComRequest.archives("HiKaRu")
        month_json = ChessComRequest.month_json("HiKaRu", 2025, 1)
        month_pgn = ChessComRequest.month_pgn("HiKaRu", 2025, 1)
        self.assertEqual(
            "https://api.chess.com/pub/player/hikaru/games/archives",
            index.canonical_url,
        )
        self.assertEqual(
            "https://api.chess.com/pub/player/hikaru/games/2025/01",
            month_json.canonical_url,
        )
        self.assertEqual(month_json.canonical_url + "/pgn", month_pgn.canonical_url)
        self.assertEqual(index.request_id, ChessComRequest.archives("hikaru").request_id)
        for request in (index, month_json, month_pgn):
            self.assertNotIn("contact", request.canonical_url)
            self.assertNotIn("token", request.canonical_url)

    def test_client_is_identified_anonymous_and_one_request_at_a_time(self) -> None:
        seen = []
        contract = ChessComRequest.archives(USERNAME)

        class FakeResponse:
            headers = Message()
            headers["Content-Type"] = "application/json"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, limit):
                self.limit = limit
                return INDEX.read_bytes()

            def getcode(self):
                return 200

            def geturl(self):
                return contract.canonical_url

        def opener(request, *, timeout):
            seen.append((request, timeout))
            with self.assertRaisesRegex(ChessComTransportError, "parallel"):
                client.fetch_once(contract, attempt=1)
            return FakeResponse()

        client = ChessComHttpClient(
            live=True, contact="operator@example.test", opener=opener
        )
        response = client.fetch_once(contract, attempt=1)
        self.assertEqual(1, len(seen))
        request, timeout = seen[0]
        self.assertEqual(30.0, timeout)
        self.assertEqual("application/json", request.get_header("Accept"))
        self.assertIn("operator@example.test", request.get_header("User-agent"))
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(INDEX.read_bytes(), response.body)
        self.assertNotIn("operator@example.test", repr(response))

    def test_live_and_contact_are_explicit(self) -> None:
        with self.assertRaises(ValueError):
            ChessComHttpClient(live=False, contact="operator@example.test")
        with self.assertRaises(ValueError):
            ChessComHttpClient(live=True, contact="")

    def test_archive_index_is_strict_ordered_and_typed(self) -> None:
        request = ChessComRequest.archives(USERNAME)
        parsed = parse_chesscom_archive_index(INDEX.read_bytes(), request_contract=request)
        self.assertEqual([(2024, 12), (2025, 1)], [(m.year, m.month) for m in parsed.months])
        payload = json.loads(INDEX.read_text())
        payload["archives"].reverse()
        with self.assertRaisesRegex(ChessComParseError, "ascending"):
            parse_chesscom_archive_index(
                json.dumps(payload).encode(), request_contract=request
            )
        payload["archives"] = [
            "https://evil.example/pub/player/hikaru-fixture/games/2025/01"
        ]
        with self.assertRaisesRegex(ChessComParseError, "host"):
            parse_chesscom_archive_index(
                json.dumps(payload).encode(), request_contract=request
            )

    def test_json_rejects_duplicate_keys_at_root_game_and_player_depth(self) -> None:
        index_request = ChessComRequest.archives(USERNAME)
        with self.assertRaisesRegex(ChessComParseError, "duplicate key: archives"):
            parse_chesscom_archive_index(
                b'{"archives": [], "archives": []}',
                request_contract=index_request,
            )

        monthly_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        original = MONTH_JSON.read_text(encoding="utf-8")
        duplicate_game_field = original.replace(
            '"rated": true,', '"rated": true, "rated": false,', 1
        )
        duplicate_player_field = original.replace(
            '"result": "checkmated",',
            '"result": "checkmated", "result": "win",',
            1,
        )
        for field, body in (
            ("rated", duplicate_game_field),
            ("result", duplicate_player_field),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(
                ChessComParseError, f"duplicate key: {field}"
            ):
                parse_chesscom_month_json(
                    body.encode("utf-8"), request_contract=monthly_request
                )

    def test_deep_json_is_bounded_preserved_and_reported_safely(self) -> None:
        deep_body = (
            '{"games":[],"ignored":'
            + "[" * 80
            + "0"
            + "]" * 80
            + "}"
        ).encode("utf-8")
        request = ChessComRequest.month_json(USERNAME, 2025, 1)
        with self.assertRaisesRegex(ChessComParseError, "nesting limit"):
            parse_chesscom_month_json(deep_body, request_contract=request)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            client = _SequenceClient(
                [
                    _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
                    _response(request, deep_body),
                ]
            )
            stderr = io.StringIO()
            with patch(
                "probability_lab.cli.ChessComHttpClient", return_value=client
            ), redirect_stderr(stderr):
                code = main(
                    [
                        "ingest-chesscom-player",
                        USERNAME,
                        "--store",
                        str(path),
                        "--months",
                        "1",
                        "--live",
                        "--contact",
                        "operator@example.test",
                    ]
                )
            rows = read_acquisition_rows(path)
            deep_rows = [
                row
                for row in rows
                if row["source_kind"] == "chesscom_player_month_json"
            ]
        self.assertEqual(2, code)
        self.assertIn("nesting limit", stderr.getvalue())
        self.assertNotIn("ignored", stderr.getvalue())
        self.assertEqual(1, len(deep_rows))
        self.assertEqual(["candidate", "parser_error"], deep_rows[0]["dispositions"])

    def test_month_json_retains_complete_pgn_moves_and_stable_identity(self) -> None:
        request = ChessComRequest.month_json(USERNAME, 2025, 1)
        parsed = parse_chesscom_month_json(
            MONTH_JSON.read_bytes(), request_contract=request
        )
        self.assertIsInstance(parsed, ChessComMonthlyJson)
        self.assertEqual(2, len(parsed.games))
        first = parsed.games[0]
        self.assertIn('[Link "https://www.chess.com/game/live/100000001"]', first.pgn_text)
        self.assertEqual("1. f3 e5 2. g4 Qh4# 0-1", first.moves_text)
        self.assertEqual("hikaru-fixture", first.white.username)
        self.assertEqual(datetime(2025, 1, 1, 0, 10, tzinfo=timezone.utc), first.end_time_utc)
        replay = parse_chesscom_month_json(MONTH_JSON.read_bytes(), request_contract=request)
        self.assertEqual(first.source_game_id, replay.games[0].source_game_id)

    def test_month_json_rejects_wrong_link_user_month_order_and_shape(self) -> None:
        request = ChessComRequest.month_json(USERNAME, 2025, 1)
        original = json.loads(MONTH_JSON.read_text())
        mutations = []
        wrong_link = json.loads(MONTH_JSON.read_text())
        wrong_link["games"][0]["url"] = "https://www.chess.com/game/live/999999999"
        mutations.append(wrong_link)
        wrong_user = json.loads(MONTH_JSON.read_text())
        wrong_user["games"][0]["white"]["username"] = "someone-else"
        wrong_user["games"][0]["white"]["@id"] = "https://api.chess.com/pub/player/someone-else"
        mutations.append(wrong_user)
        wrong_month = json.loads(MONTH_JSON.read_text())
        wrong_month["games"][0]["end_time"] = 1738368000
        mutations.append(wrong_month)
        reversed_games = json.loads(MONTH_JSON.read_text())
        reversed_games["games"].reverse()
        mutations.append(reversed_games)
        wrong_type = dict(original)
        wrong_type["games"] = "not-a-list"
        mutations.append(wrong_type)
        for payload in mutations:
            with self.subTest(payload=str(payload)[:80]), self.assertRaises(ChessComParseError):
                parse_chesscom_month_json(
                    json.dumps(payload).encode(), request_contract=request
                )

    def test_month_pgn_provides_same_stable_games_and_complete_text(self) -> None:
        json_result = parse_chesscom_month_json(
            MONTH_JSON.read_bytes(),
            request_contract=ChessComRequest.month_json(USERNAME, 2025, 1),
        )
        pgn_result = parse_chesscom_month_pgn(
            MONTH_PGN.read_bytes(),
            request_contract=ChessComRequest.month_pgn(USERNAME, 2025, 1),
        )
        self.assertIsInstance(pgn_result, ChessComMonthlyPgn)
        self.assertEqual(
            {game.source_game_id for game in json_result.games},
            {game.source_game_id for game in pgn_result.games},
        )
        self.assertIn("Qxf7#", pgn_result.games[1].moves_text)
        self.assertIn('[Event "Synthetic Arena"]', pgn_result.games[1].pgn_text)

    def test_game_url_authority_is_strict_in_json_and_pgn(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        canonical_url = "https://www.chess.com/game/live/100000001"
        rejected_urls = {
            "userinfo": "https://attacker@www.chess.com/game/live/100000001",
            "explicit-standard-port": "https://www.chess.com:443/game/live/100000001",
            "explicit-nonstandard-port": "https://www.chess.com:444/game/live/100000001",
            "invalid-port": "https://www.chess.com:notaport/game/live/100000001",
        }
        for label, rejected_url in rejected_urls.items():
            json_payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
            json_payload["games"][0]["url"] = rejected_url
            with self.subTest(format="json", authority=label), self.assertRaises(
                ChessComParseError
            ):
                parse_chesscom_month_json(
                    json.dumps(json_payload).encode("utf-8"),
                    request_contract=json_request,
                )

            pgn_body = MONTH_PGN.read_text(encoding="utf-8").replace(
                canonical_url, rejected_url, 1
            )
            with self.subTest(format="pgn", authority=label), self.assertRaises(
                ChessComParseError
            ):
                parse_chesscom_month_pgn(
                    pgn_body.encode("utf-8"), request_contract=pgn_request
                )

        bare_json = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        bare_json["games"][0]["url"] = canonical_url.replace(
            "www.chess.com", "chess.com"
        )
        bare_json["games"][0]["pgn"] = bare_json["games"][0]["pgn"].replace(
            canonical_url, canonical_url.replace("www.chess.com", "chess.com")
        )
        parsed_json = parse_chesscom_month_json(
            json.dumps(bare_json).encode("utf-8"), request_contract=json_request
        )
        self.assertEqual(canonical_url, parsed_json.games[0].canonical_game_url)

        bare_pgn = MONTH_PGN.read_text(encoding="utf-8").replace(
            "https://www.chess.com/game/", "https://chess.com/game/"
        )
        parsed_pgn = parse_chesscom_month_pgn(
            bare_pgn.encode("utf-8"), request_contract=pgn_request
        )
        self.assertTrue(
            all(
                game.canonical_game_url.startswith("https://www.chess.com/game/")
                for game in parsed_pgn.games
            )
        )

    def test_results_must_resolve_and_agree_across_each_source_record(self) -> None:
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        pgn_text = MONTH_PGN.read_text(encoding="utf-8")
        conflicting_header = pgn_text.replace(
            '[Result "0-1"]', '[Result "1-0"]', 1
        )
        unresolved = pgn_text.replace('[Result "0-1"]', '[Result "*"]', 1).replace(
            "Qh4# 0-1", "Qh4# *", 1
        )
        for label, body, error in (
            ("conflicting", conflicting_header, "results differ"),
            ("unresolved", unresolved, "must be resolved"),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(
                ChessComParseError, error
            ):
                parse_chesscom_month_pgn(
                    body.encode("utf-8"), request_contract=pgn_request
                )

        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        both_winners = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        both_winners["games"][0]["white"]["result"] = "win"
        reversed_outcome = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        reversed_outcome["games"][0]["white"]["result"] = "win"
        reversed_outcome["games"][0]["black"]["result"] = "checkmated"
        for label, payload, error in (
            ("both-winners", both_winners, "do not describe one outcome"),
            ("reversed", reversed_outcome, "player and PGN results disagree"),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(
                ChessComParseError, error
            ):
                parse_chesscom_month_json(
                    json.dumps(payload).encode("utf-8"),
                    request_contract=json_request,
                )

    def test_mainline_result_cannot_be_supplied_or_spoofed_by_pgn_syntax(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        monthly_pgn = MONTH_PGN.read_text(encoding="utf-8")
        mutations = {
            "unterminated-comment": monthly_pgn.replace(
                "Qh4# 0-1", "Qh4# { fake result 0-1", 1
            ),
            "variation-only-result": monthly_pgn.replace(
                "Qh4# 0-1", "Qh4# (0-1)", 1
            ),
            "post-result-san": monthly_pgn.replace(
                "Qh4# 0-1", "Qh4# 0-1 3. e4 0-1", 1
            ),
            "semicolon-result-spoof": monthly_pgn.replace(
                '[Result "0-1"]', '[Result "1-0"]', 1
            ).replace(
                "Qh4# 0-1", "Qh4# 0-1 ; annotation claims 1-0", 1
            ),
        }
        for label, mutated_pgn in mutations.items():
            with self.subTest(format="pgn", mutation=label), self.assertRaises(
                ChessComParseError
            ):
                parse_chesscom_month_pgn(
                    mutated_pgn.encode("utf-8"), request_contract=pgn_request
                )

            payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
            original_record = payload["games"][0]["pgn"]
            replacement_record = mutated_pgn[: mutated_pgn.index('\n\n[Event', 1)]
            payload["games"][0]["pgn"] = replacement_record
            if label == "semicolon-result-spoof":
                payload["games"][0]["white"]["result"] = "win"
                payload["games"][0]["black"]["result"] = "checkmated"
            self.assertNotEqual(original_record, replacement_record)
            with self.subTest(format="json", mutation=label), self.assertRaises(
                ChessComParseError
            ):
                parse_chesscom_month_json(
                    json.dumps(payload).encode("utf-8"),
                    request_contract=json_request,
                )

        annotated = monthly_pgn.replace(
            "Qh4# 0-1",
            "Qh4# { comment says 1-0 } (2... Qh4 1-0) "
            "; line comment says 1-0\n0-1 $1 { complete }",
            1,
        )
        parsed = parse_chesscom_month_pgn(
            annotated.encode("utf-8"), request_contract=pgn_request
        )
        self.assertEqual("0-1", parsed.games[0].pgn_headers["Result"])

    def test_classifier_fails_closed_on_redirect_status_and_content_type(self) -> None:
        request = ChessComRequest.archives(USERNAME)
        valid = _response(request, INDEX.read_bytes())
        self.assertEqual(
            ("candidate", "official_chesscom_pubapi_candidate"),
            classify_chesscom_response(valid),
        )
        cases = (
            replace(valid, final_url="https://evil.example/pub/player/x"),
            replace(
                valid,
                final_url=valid.final_url.replace(
                    "https://", "https://attacker@", 1
                ),
            ),
            replace(
                valid,
                final_url=valid.final_url.replace("api.chess.com", "api.chess.com:443"),
            ),
            replace(
                valid,
                final_url=valid.final_url.replace("api.chess.com", "api.chess.com:444"),
            ),
            replace(
                valid,
                final_url=valid.final_url.replace(
                    "api.chess.com", "api.chess.com:notaport"
                ),
            ),
            replace(valid, status_code=503),
            replace(valid, content_type="text/html"),
        )
        for response in cases:
            with self.subTest(response=response):
                self.assertEqual("blocked", classify_chesscom_response(response)[0])

    def test_content_type_is_part_of_v2_observation_trust_identity(self) -> None:
        request = ChessComRequest.archives(USERNAME)
        valid = _response(
            request,
            INDEX.read_bytes(),
            content_type="Application/JSON; Charset=UTF-8",
        )
        blocked = _response(
            request,
            INDEX.read_bytes(),
            content_type="text/html; charset=utf-8",
        )
        for label, responses in (
            ("blocked-then-valid", (blocked, valid)),
            ("valid-then-blocked", (valid, blocked)),
        ):
            with self.subTest(order=label), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "lab.sqlite3"
                store = ChessComEvidenceStore(path)
                results = []
                for response in responses:
                    collector = ChessComCollector(
                        _SequenceClient([response]),  # type: ignore[arg-type]
                        store,
                        clock=lambda: RETRIEVED,
                    )
                    if response.content_type.startswith("text/html"):
                        with self.assertRaises(ChessComResponseError):
                            collector.collect(request)
                    else:
                        results.append(collector.collect(request))
                rows = read_acquisition_rows(path)
                with closing(sqlite3.connect(path)) as connection:
                    observations = connection.execute(
                        """
                        SELECT acquisition_id, normalized_content_type
                        FROM source_observations_v2
                        ORDER BY normalized_content_type
                        """
                    ).fetchall()
            self.assertEqual(1, len(results))
            self.assertEqual(2, len(rows))
            self.assertEqual(2, len({row[0] for row in observations}))
            self.assertEqual(
                ["application/json", "text/html"],
                [row[1] for row in observations],
            )
            dispositions = {
                row["content_type"].split(";", 1)[0].casefold(): row["dispositions"]
                for row in rows
            }
            self.assertEqual(["candidate", "validated"], dispositions["application/json"])
            self.assertEqual(["blocked"], dispositions["text/html"])

    def test_collector_preserves_retries_exact_bytes_and_normalizes_success(self) -> None:
        request = ChessComRequest.archives(USERNAME)
        limited = _response(
            request,
            b"slow down",
            status=429,
            content_type="text/plain",
            retry_after="2",
        )
        success = _response(request, INDEX.read_bytes(), attempt=2)
        sleeps = []
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            client = _SequenceClient([limited, success])
            result = ChessComCollector(
                client,  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
                sleeper=sleeps.append,
            ).collect(request)
            acquisitions = read_acquisition_rows(path)
            with closing(sqlite3.connect(path)) as connection:
                parsed_rows = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_parsed_observations_v2"
                ).fetchone()[0]
            assert_integrity(path)
        self.assertEqual(2, result.attempts)
        self.assertEqual([2.0], sleeps)
        self.assertEqual(2, len(acquisitions))
        dispositions = {tuple(row["dispositions"]) for row in acquisitions}
        self.assertEqual(
            {("blocked",), ("candidate", "validated")}, dispositions
        )
        self.assertEqual(1, parsed_rows)

    def test_identical_replay_is_idempotent_and_changed_bytes_are_versioned(self) -> None:
        request = ChessComRequest.month_json(USERNAME, 2025, 1)
        original = _response(request, MONTH_JSON.read_bytes())
        changed_body = MONTH_JSON.read_bytes() + b"\n"
        changed = _response(request, changed_body)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            first = ChessComCollector(
                _SequenceClient([original]),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
            ).collect(request)
            repeated = ChessComCollector(
                _SequenceClient([original]),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED + timedelta(days=1),
            ).collect(request)
            revised = ChessComCollector(
                _SequenceClient([changed]),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED + timedelta(days=2),
            ).collect(request)
            trusted_rows = read_chesscom_game_rows(path)
            with closing(sqlite3.connect(path)) as connection:
                normalized_rows = connection.execute(
                    "SELECT acquisition_id FROM chesscom_month_json_games_v2"
                ).fetchall()
            acquisitions = read_acquisition_rows(path)
            assert_integrity(path)
        self.assertEqual(first.acquisition.acquisition_id, repeated.acquisition.acquisition_id)
        self.assertNotEqual(first.acquisition.acquisition_id, revised.acquisition.acquisition_id)
        self.assertEqual(2, len(acquisitions))
        self.assertEqual(0, len(trusted_rows))
        self.assertEqual(4, len(normalized_rows))
        self.assertEqual(2, len({row[0] for row in normalized_rows}))

    def test_parser_error_preserves_raw_without_normalized_rows(self) -> None:
        request = ChessComRequest.month_json(USERNAME, 2025, 1)
        response = _response(request, b'{"games": [null]}')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            with self.assertRaises(ChessComParseError):
                ChessComCollector(
                    _SequenceClient([response]),  # type: ignore[arg-type]
                    store,
                    clock=lambda: RETRIEVED,
                ).collect(request)
            acquisitions = read_acquisition_rows(path)
            with closing(sqlite3.connect(path)) as connection:
                normalized = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_parsed_observations_v2"
                ).fetchone()[0]
        self.assertEqual(["candidate", "parser_error"], acquisitions[0]["dispositions"])
        self.assertEqual(0, normalized)

    def test_normalized_response_must_match_exact_acquisition_request(self) -> None:
        index_request = ChessComRequest.archives(USERNAME)
        with tempfile.TemporaryDirectory() as temporary:
            store = ChessComEvidenceStore(Path(temporary) / "lab.sqlite3")
            index = ChessComCollector(
                _SequenceClient(  # type: ignore[arg-type]
                    [_response(index_request, INDEX.read_bytes())]
                ),
                store,
                clock=lambda: RETRIEVED,
            ).collect(index_request)
            monthly = parse_chesscom_month_json(
                MONTH_JSON.read_bytes(),
                request_contract=ChessComRequest.month_json(USERNAME, 2025, 1),
            )
            with self.assertRaisesRegex(LedgerConflictError, "does not match"):
                store.record(
                    index.acquisition, monthly, parsed_at_utc=RETRIEVED
                )

    def test_latest_month_workflow_is_serial_and_cross_validated(self) -> None:
        responses = [
            _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
            _response(ChessComRequest.month_json(USERNAME, 2025, 1), MONTH_JSON.read_bytes()),
            _response(ChessComRequest.month_pgn(USERNAME, 2025, 1), MONTH_PGN.read_bytes()),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            client = _SequenceClient(responses)
            result = ChessComCollector(
                client, store, clock=lambda: RETRIEVED
            ).collect_latest_months(USERNAME, month_count=1)  # type: ignore[arg-type]
            trusted_rows = read_chesscom_game_rows(path)
            pgn_acquisition_id = result.months[0].pgn.acquisition.acquisition_id
            exported = load_validated_chesscom_pgn(store, pgn_acquisition_id)
            with closing(sqlite3.connect(path)) as connection:
                assessments = connection.execute(
                    """
                    SELECT disposition FROM chesscom_month_bundle_assessments_v3
                    WHERE bundle_id = ? ORDER BY disposition
                    """,
                    (result.months[0].bundle_id,),
                ).fetchall()
        self.assertEqual(3, result.network_requests)
        self.assertEqual(1, len(result.months))
        self.assertTrue(result.months[0].bundle_id.startswith("chesscom-month-bundle-v2:"))
        self.assertEqual([("candidate",), ("validated",)], assessments)
        self.assertEqual(2, len(trusted_rows))
        self.assertEqual(MONTH_PGN.read_bytes(), exported)
        self.assertEqual(
            [
                ChessComRequest.archives(USERNAME).canonical_url,
                ChessComRequest.month_json(USERNAME, 2025, 1).canonical_url,
                ChessComRequest.month_pgn(USERNAME, 2025, 1).canonical_url,
            ],
            [request.canonical_url for request, _ in client.calls],
        )

    def test_read_only_validated_pgn_rejects_symlink_and_oversize_raw_evidence(self) -> None:
        responses = [
            _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
            _response(ChessComRequest.month_json(USERNAME, 2025, 1), MONTH_JSON.read_bytes()),
            _response(ChessComRequest.month_pgn(USERNAME, 2025, 1), MONTH_PGN.read_bytes()),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            result = ChessComCollector(
                _SequenceClient(responses),  # type: ignore[arg-type]
                ChessComEvidenceStore(path),
                clock=lambda: RETRIEVED,
            ).collect_latest_months(USERNAME, month_count=1)
            pgn_id = result.months[0].pgn.acquisition.acquisition_id
            with closing(sqlite3.connect(path)) as connection:
                content_hash = connection.execute(
                    "SELECT content_hash FROM source_observations_v2 WHERE acquisition_id = ?",
                    (pgn_id,),
                ).fetchone()[0]
            raw_path = (
                path.parent
                / f"{path.name}.evidence"
                / "raw"
                / "sha256"
                / content_hash[:2]
                / f"{content_hash}.bin"
            )
            alternate = path.parent / "alternate-pgn.bin"
            alternate.write_bytes(raw_path.read_bytes())
            raw_path.unlink()
            os.symlink(alternate, raw_path)
            with self.assertRaisesRegex(ChessComResponseError, "unavailable"):
                load_validated_chesscom_pgn_read_only(path, pgn_id)

            raw_path.unlink()
            raw_path.write_bytes(MONTH_PGN.read_bytes())
            with raw_path.open("r+b") as stream:
                stream.truncate(MAX_RESPONSE_BYTES + 1)
            with self.assertRaisesRegex(ChessComResponseError, "excessive"):
                load_validated_chesscom_pgn_read_only(path, pgn_id)

    def test_bundle_trust_is_scoped_to_its_exact_parser_versions(self) -> None:
        responses = [
            _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
            _response(
                ChessComRequest.month_json(USERNAME, 2025, 1),
                MONTH_JSON.read_bytes(),
            ),
            _response(
                ChessComRequest.month_pgn(USERNAME, 2025, 1),
                MONTH_PGN.read_bytes(),
            ),
        ]
        future_json_parser = "chesscom-month-json-future-test-v2"
        future_pgn_parser = "chesscom-month-pgn-future-test-v2"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            ingest = ChessComCollector(
                _SequenceClient(responses),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
            ).collect_latest_months(USERNAME, month_count=1)
            current = ingest.months[0]
            json_id = current.json.acquisition.acquisition_id
            pgn_id = current.pgn.acquisition.acquisition_id
            baseline = read_chesscom_game_rows(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute(
                    """
                    INSERT INTO chesscom_parsed_observations_v2
                    SELECT acquisition_id, ?, response_kind, username, year,
                           month, item_count, parsed_at_utc
                    FROM chesscom_parsed_observations_v2
                    WHERE acquisition_id = ? AND parser_version = ?
                    """,
                    (
                        future_json_parser,
                        json_id,
                        CHESSCOM_MONTH_JSON_PARSER_VERSION,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO chesscom_parsed_observations_v2
                    SELECT acquisition_id, ?, response_kind, username, year,
                           month, item_count, parsed_at_utc
                    FROM chesscom_parsed_observations_v2
                    WHERE acquisition_id = ? AND parser_version = ?
                    """,
                    (
                        future_pgn_parser,
                        pgn_id,
                        CHESSCOM_MONTH_PGN_PARSER_VERSION,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO chesscom_month_json_games_v2
                    SELECT acquisition_id, ?, source_game_id, username, year,
                           month, canonical_game_url, source_uuid, end_time_utc,
                           rated, rules, time_class, time_control, white_username,
                           white_rating, white_result, black_username,
                           black_rating, black_result, pgn_result,
                           pgn_text || '\n{future parser row}', moves_text,
                           'future-' || normalized_hash
                    FROM chesscom_month_json_games_v2
                    WHERE acquisition_id = ? AND parser_version = ?
                    """,
                    (
                        future_json_parser,
                        json_id,
                        CHESSCOM_MONTH_JSON_PARSER_VERSION,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO chesscom_month_pgn_games_v2
                    SELECT acquisition_id, ?, source_game_id, username, year,
                           month, canonical_game_url, white_username,
                           black_username, pgn_result, pgn_text, moves_text,
                           'future-' || normalized_hash
                    FROM chesscom_month_pgn_games_v2
                    WHERE acquisition_id = ? AND parser_version = ?
                    """,
                    (
                        future_pgn_parser,
                        pgn_id,
                        CHESSCOM_MONTH_PGN_PARSER_VERSION,
                    ),
                )
                connection.commit()

            self.assertEqual(baseline, read_chesscom_game_rows(path))
            with self.assertRaisesRegex(LedgerConflictError, "parser-version"):
                load_validated_chesscom_pgn_read_only(
                    path, pgn_id, pgn_parser_version=future_pgn_parser
                )

            bundle_id = semantic_id(
                "chesscom-month-bundle-v2",
                {
                    "json_acquisition_id": json_id,
                    "json_parser_version": future_json_parser,
                    "month": 1,
                    "pgn_acquisition_id": pgn_id,
                    "pgn_parser_version": future_pgn_parser,
                    "username": USERNAME,
                    "year": 2025,
                    "trust_contract_version": (
                        CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
                    ),
                },
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute(
                    """
                    INSERT INTO chesscom_month_bundles_v3(
                        bundle_id, username, year, month, json_acquisition_id,
                        pgn_acquisition_id, json_parser_version,
                        pgn_parser_version, trust_contract_version, created_at_utc
                    ) VALUES (?, ?, 2025, 1, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bundle_id,
                        USERNAME,
                        json_id,
                        pgn_id,
                        future_json_parser,
                        future_pgn_parser,
                        CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
                        RETRIEVED.isoformat(),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO chesscom_month_bundle_games_v3(
                        bundle_id, source_game_id, json_mainline_hash,
                        pgn_mainline_hash, json_rules,
                        json_variant_semantics, pgn_variant_semantics
                    )
                    SELECT ?, source_game_id, json_mainline_hash,
                           pgn_mainline_hash, json_rules,
                           json_variant_semantics, pgn_variant_semantics
                    FROM chesscom_month_bundle_games_v3
                    WHERE bundle_id = ?
                    """,
                    (bundle_id, current.bundle_id),
                )
                for disposition, reason in (
                    ("candidate", "future_pair_candidate"),
                    ("validated", "future_pair_contracts_agree"),
                ):
                    connection.execute(
                        """
                        INSERT INTO chesscom_month_bundle_assessments_v3(
                            bundle_id, disposition, reason_code,
                            assessor_version, detail, assessed_at_utc
                        ) VALUES (?, ?, ?, ?, 'fixture', ?)
                        """,
                        (
                            bundle_id,
                            disposition,
                            reason,
                            CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                            RETRIEVED.isoformat(),
                        ),
                    )
                connection.commit()
            trusted = read_chesscom_game_rows(path)
            future_rows = [
                row for row in trusted if row["parser_version"] == future_json_parser
            ]
            future_export = load_validated_chesscom_pgn_read_only(
                path, pgn_id, pgn_parser_version=future_pgn_parser
            )
        self.assertEqual(2, len(baseline))
        self.assertEqual(4, len(trusted))
        self.assertEqual(2, len(future_rows))
        self.assertTrue(all("future parser row" in row["pgn_text"] for row in future_rows))
        self.assertEqual(MONTH_PGN.read_bytes(), future_export)

    def test_legacy_v2_bundle_trust_is_not_promoted_to_strict_v3(self) -> None:
        responses = [
            _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
            _response(
                ChessComRequest.month_json(USERNAME, 2025, 1),
                MONTH_JSON.read_bytes(),
            ),
            _response(
                ChessComRequest.month_pgn(USERNAME, 2025, 1),
                MONTH_PGN.read_bytes(),
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            ingest = ChessComCollector(
                _SequenceClient(responses),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
            ).collect_latest_months(USERNAME, month_count=1)
            pgn_id = ingest.months[0].pgn.acquisition.acquisition_id
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                legacy_rows = connection.execute(
                    """
                    SELECT b.bundle_id, a.disposition
                    FROM chesscom_month_bundles_v2 AS b
                    JOIN chesscom_month_bundle_assessments_v2 AS a USING(bundle_id)
                    ORDER BY a.disposition
                    """
                ).fetchall()
                connection.execute("DROP TABLE chesscom_month_bundle_assessments_v3")
                connection.execute("DROP TABLE chesscom_month_bundle_games_v3")
                connection.execute("DROP TABLE chesscom_month_bundles_v3")
                connection.execute(
                    "DELETE FROM schema_migrations WHERE migration_id = ?",
                    ("2026-08-15-chesscom-standard-mainline-trust-v3",),
                )
                connection.commit()
            reopened = ChessComEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                preserved_legacy_rows = connection.execute(
                    """
                    SELECT b.bundle_id, a.disposition
                    FROM chesscom_month_bundles_v2 AS b
                    JOIN chesscom_month_bundle_assessments_v2 AS a USING(bundle_id)
                    ORDER BY a.disposition
                    """
                ).fetchall()
                strict_count = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_month_bundles_v3"
                ).fetchone()[0]
                migration_present = connection.execute(
                    "SELECT COUNT(*) FROM schema_migrations WHERE migration_id = ?",
                    ("2026-08-15-chesscom-standard-mainline-trust-v3",),
                ).fetchone()[0]
            evidence_root = path.parent / f"{path.name}.evidence"
            database_before_read = _database_snapshot(path)
            evidence_before_read = _tree_snapshot(evidence_root)
            with self.assertRaisesRegex(LedgerConflictError, "strict validated"):
                load_validated_chesscom_pgn_read_only(path, pgn_id)
            self.assertEqual(database_before_read, _database_snapshot(path))
            self.assertEqual(evidence_before_read, _tree_snapshot(evidence_root))

            replayed_bundle_id = reopened.record_month_bundle(
                ingest.months[0].json,
                ingest.months[0].pgn,
                assessed_at_utc=RETRIEVED + timedelta(seconds=1),
            )
            body = load_validated_chesscom_pgn_read_only(path, pgn_id)
        self.assertEqual(legacy_rows, preserved_legacy_rows)
        self.assertEqual(0, strict_count)
        self.assertEqual(1, migration_present)
        self.assertEqual(ingest.months[0].bundle_id, replayed_bundle_id)
        self.assertEqual(MONTH_PGN.read_bytes(), body)

    def test_cross_format_identity_divergence_fails_closed(self) -> None:
        original = MONTH_PGN.read_text(encoding="utf-8")
        alterations = {
            "identity": original.replace("100000002", "100000099"),
            "outcome": original.replace('[Result "0-1"]', '[Result "1-0"]', 1).replace(
                "Qh4# 0-1", "Qh4# 1-0", 1
            ),
        }
        for label, altered in alterations.items():
            responses = [
                _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
                _response(
                    ChessComRequest.month_json(USERNAME, 2025, 1),
                    MONTH_JSON.read_bytes(),
                ),
                _response(
                    ChessComRequest.month_pgn(USERNAME, 2025, 1),
                    altered.encode("utf-8"),
                ),
            ]
            with self.subTest(divergence=label), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "lab.sqlite3"
                store = ChessComEvidenceStore(path)
                with self.assertRaises(ChessComConsistencyError):
                    ChessComCollector(
                        _SequenceClient(responses),  # type: ignore[arg-type]
                        store,
                        clock=lambda: RETRIEVED,
                    ).collect_latest_months(USERNAME, month_count=1)
                with closing(sqlite3.connect(path)) as connection:
                    pgn_id = connection.execute(
                        "SELECT acquisition_id FROM chesscom_month_pgn_games_v2 LIMIT 1"
                    ).fetchone()[0]
                    normalized_members = connection.execute(
                        """
                        SELECT
                          (SELECT COUNT(*) FROM chesscom_month_json_games_v2),
                          (SELECT COUNT(*) FROM chesscom_month_pgn_games_v2)
                        """
                    ).fetchone()
                    assessments = connection.execute(
                        """
                        SELECT disposition FROM chesscom_month_bundle_assessments_v2
                        ORDER BY disposition
                        """
                    ).fetchall()
                self.assertEqual((2, 2), normalized_members)
                self.assertEqual([("candidate",), ("divergent",)], assessments)
                self.assertEqual((), read_chesscom_game_rows(path))
                with self.assertRaises(LedgerConflictError):
                    load_validated_chesscom_pgn(store, pgn_id)

    def test_changed_standalone_mainline_is_preserved_but_not_trusted(self) -> None:
        changed_pgn = MONTH_PGN.read_text(encoding="utf-8").replace(
            "1. f3 e5 2. g4 Qh4# 0-1",
            "1. f3 e5 2. g3 Qh4 0-1",
            1,
        ).encode("utf-8")
        responses = [
            _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
            _response(
                ChessComRequest.month_json(USERNAME, 2025, 1),
                MONTH_JSON.read_bytes(),
            ),
            _response(
                ChessComRequest.month_pgn(USERNAME, 2025, 1),
                changed_pgn,
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            with self.assertRaisesRegex(ChessComConsistencyError, "mainline"):
                ChessComCollector(
                    _SequenceClient(responses),  # type: ignore[arg-type]
                    store,
                    clock=lambda: RETRIEVED,
                ).collect_latest_months(USERNAME, month_count=1)
            with closing(sqlite3.connect(path)) as connection:
                pgn_id = connection.execute(
                    "SELECT acquisition_id FROM chesscom_month_pgn_games_v2 LIMIT 1"
                ).fetchone()[0]
                legacy_assessments = connection.execute(
                    """
                    SELECT disposition FROM chesscom_month_bundle_assessments_v2
                    ORDER BY disposition
                    """
                ).fetchall()
                strict_assessments = connection.execute(
                    """
                    SELECT disposition FROM chesscom_month_bundle_assessments_v3
                    ORDER BY disposition
                    """
                ).fetchall()
                contract_hashes = connection.execute(
                    """
                    SELECT json_mainline_hash, pgn_mainline_hash
                    FROM chesscom_month_bundle_games_v3
                    ORDER BY source_game_id
                    """
                ).fetchall()
            acquisition = store.acquisitions.get(pgn_id)
            preserved = store.acquisitions.load_raw(acquisition)
            trusted_rows = read_chesscom_game_rows(path)
            with self.assertRaisesRegex(LedgerConflictError, "strict"):
                load_validated_chesscom_pgn_read_only(path, pgn_id)
        self.assertEqual(changed_pgn, preserved)
        self.assertEqual([("candidate",), ("validated",)], legacy_assessments)
        self.assertEqual([("candidate",), ("divergent",)], strict_assessments)
        self.assertEqual(1, sum(left != right for left, right in contract_hashes))
        self.assertEqual((), trusted_rows)

    def test_nonstandard_variant_semantics_fail_closed(self) -> None:
        payload = json.loads(MONTH_JSON.read_text(encoding="utf-8"))
        payload["games"][0]["rules"] = "chess960"
        chess960_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        pgn_with_chess960 = MONTH_PGN.read_text(encoding="utf-8").replace(
            '[Round "1"]',
            '[Round "1"]\n[Variant "Chess960"]',
            1,
        ).encode("utf-8")
        cases = {
            "json_chess960_missing_pgn_variant": (
                chess960_json,
                MONTH_PGN.read_bytes(),
                ("chess960", "standard_default", "standard_default"),
            ),
            "standalone_pgn_chess960": (
                MONTH_JSON.read_bytes(),
                pgn_with_chess960,
                ("chess", "standard_default", "nonstandard"),
            ),
        }
        for label, (json_body, pgn_body, expected_contract) in cases.items():
            responses = [
                _response(ChessComRequest.archives(USERNAME), INDEX.read_bytes()),
                _response(
                    ChessComRequest.month_json(USERNAME, 2025, 1), json_body
                ),
                _response(ChessComRequest.month_pgn(USERNAME, 2025, 1), pgn_body),
            ]
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "lab.sqlite3"
                store = ChessComEvidenceStore(path)
                with self.assertRaisesRegex(ChessComConsistencyError, "mainline"):
                    ChessComCollector(
                        _SequenceClient(responses),  # type: ignore[arg-type]
                        store,
                        clock=lambda: RETRIEVED,
                    ).collect_latest_months(USERNAME, month_count=1)
                with closing(sqlite3.connect(path)) as connection:
                    pgn_id = connection.execute(
                        "SELECT acquisition_id FROM chesscom_month_pgn_games_v2 LIMIT 1"
                    ).fetchone()[0]
                    legacy = connection.execute(
                        """
                        SELECT disposition FROM chesscom_month_bundle_assessments_v2
                        ORDER BY disposition
                        """
                    ).fetchall()
                    strict = connection.execute(
                        """
                        SELECT disposition FROM chesscom_month_bundle_assessments_v3
                        ORDER BY disposition
                        """
                    ).fetchall()
                    contracts = connection.execute(
                        """
                        SELECT json_rules, json_variant_semantics,
                               pgn_variant_semantics
                        FROM chesscom_month_bundle_games_v3
                        ORDER BY source_game_id
                        """
                    ).fetchall()
                self.assertIn(expected_contract, contracts)
                self.assertEqual([("candidate",), ("validated",)], legacy)
                self.assertEqual([("candidate",), ("divergent",)], strict)
                self.assertEqual((), read_chesscom_game_rows(path))
                with self.assertRaisesRegex(LedgerConflictError, "strict"):
                    load_validated_chesscom_pgn_read_only(path, pgn_id)

    def test_explicit_standard_variant_is_compatible_with_default(self) -> None:
        pgn_body = MONTH_PGN.read_text(encoding="utf-8").replace(
            '[Round "1"]',
            '[Round "1"]\n[Variant "Standard"]',
            1,
        ).encode("utf-8")
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            collector = ChessComCollector(
                _SequenceClient(  # type: ignore[arg-type]
                    [
                        _response(json_request, MONTH_JSON.read_bytes()),
                        _response(pgn_request, pgn_body),
                    ]
                ),
                store,
                clock=lambda: RETRIEVED,
            )
            json_result = collector.collect(json_request)
            pgn_result = collector.collect(pgn_request)
            store.record_month_bundle(
                json_result, pgn_result, assessed_at_utc=RETRIEVED
            )
            exported = load_validated_chesscom_pgn(
                store, pgn_result.acquisition.acquisition_id
            )
            trusted_rows = read_chesscom_game_rows(path)
        self.assertEqual(pgn_body, exported)
        self.assertEqual(2, len(trusted_rows))

    def test_exact_validated_pgn_export_boundary_and_append_only_tables(self) -> None:
        json_request = ChessComRequest.month_json(USERNAME, 2025, 1)
        pgn_request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            collector = ChessComCollector(
                _SequenceClient(
                    [
                        _response(json_request, MONTH_JSON.read_bytes()),
                        _response(pgn_request, MONTH_PGN.read_bytes()),
                    ]
                ),  # type: ignore[arg-type]
                store,
                clock=lambda: RETRIEVED,
            )
            json_result = collector.collect(json_request)
            result = collector.collect(pgn_request)
            with self.assertRaisesRegex(LedgerConflictError, "month bundle"):
                load_validated_chesscom_pgn(
                    store, result.acquisition.acquisition_id
                )
            store.record_month_bundle(
                json_result, result, assessed_at_utc=RETRIEVED
            )
            exported = load_validated_chesscom_pgn(
                store, result.acquisition.acquisition_id
            )
            evidence_root = path.parent / f"{path.name}.evidence"
            database_before_export = _database_snapshot(path)
            evidence_before_export = _tree_snapshot(evidence_root)
            output_path = Path(temporary) / "accepted-month.pgn"
            dry_stdout = io.StringIO()
            with redirect_stdout(dry_stdout):
                code = main(
                    [
                        "export-chesscom-pgn",
                        "--store",
                        str(path),
                        "--acquisition",
                        result.acquisition.acquisition_id,
                        "--output",
                        str(output_path),
                    ]
                )
            self.assertEqual(0, code)
            self.assertFalse(output_path.exists())
            self.assertFalse(json.loads(dry_stdout.getvalue())["wrote_output"])
            self.assertEqual(database_before_export, _database_snapshot(path))
            self.assertEqual(evidence_before_export, _tree_snapshot(evidence_root))
            write_stdout = io.StringIO()
            with redirect_stdout(write_stdout):
                code = main(
                    [
                        "export-chesscom-pgn",
                        "--store",
                        str(path),
                        "--acquisition",
                        result.acquisition.acquisition_id,
                        "--output",
                        str(output_path),
                        "--write",
                    ]
                )
            self.assertEqual(0, code)
            self.assertEqual(MONTH_PGN.read_bytes(), output_path.read_bytes())
            self.assertEqual(0o600, output_path.stat().st_mode & 0o777)
            self.assertEqual(database_before_export, _database_snapshot(path))
            self.assertEqual(evidence_before_export, _tree_snapshot(evidence_root))
            repeated_stderr = io.StringIO()
            with redirect_stderr(repeated_stderr):
                code = main(
                    [
                        "export-chesscom-pgn",
                        "--store",
                        str(path),
                        "--acquisition",
                        result.acquisition.acquisition_id,
                        "--output",
                        str(output_path),
                        "--write",
                    ]
                )
            self.assertEqual(2, code)
            self.assertIn("already exists", repeated_stderr.getvalue())
            self.assertEqual(database_before_export, _database_snapshot(path))
            self.assertEqual(evidence_before_export, _tree_snapshot(evidence_root))
            with closing(sqlite3.connect(path)) as connection:
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE chesscom_month_pgn_games_v2 SET pgn_text = pgn_text"
                    )
        self.assertEqual(MONTH_PGN.read_bytes(), exported)

    def test_legacy_v1_rows_survive_but_do_not_inherit_paired_trust(self) -> None:
        request = ChessComRequest.month_pgn(USERNAME, 2025, 1)
        response = _response(request, MONTH_PGN.read_bytes())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            store = ChessComEvidenceStore(path)
            legacy = store.acquisitions.preserve_source_response(
                response,
                source_kind=request.source_kind,
                retrieved_at_utc=RETRIEVED,
            )
            store.acquisitions.assess(
                legacy,
                disposition="candidate",
                reason_code="legacy_candidate",
                classifier_version="legacy-test-v1",
                detail="synthetic compatibility row",
                assessed_at_utc=RETRIEVED,
            )
            store.acquisitions.assess(
                legacy,
                disposition="validated",
                reason_code="legacy_validated",
                classifier_version="legacy-test-v1",
                detail="synthetic compatibility row",
                assessed_at_utc=RETRIEVED,
            )
            parsed = parse_chesscom_month_pgn(
                MONTH_PGN.read_bytes(), request_contract=request
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute(
                    """
                    INSERT INTO chesscom_parsed_acquisitions(
                        acquisition_id, parser_version, response_kind, username,
                        year, month, item_count, parsed_at_utc
                    ) VALUES (?, ?, 'month_pgn', ?, 2025, 1, ?, ?)
                    """,
                    (
                        legacy.acquisition_id,
                        CHESSCOM_MONTH_PGN_PARSER_VERSION,
                        USERNAME,
                        len(parsed.games),
                        RETRIEVED.isoformat(),
                    ),
                )
                for index, game in enumerate(parsed.games):
                    connection.execute(
                        """
                        INSERT INTO chesscom_month_pgn_games(
                            acquisition_id, parser_version, source_game_id,
                            username, year, month, canonical_game_url, pgn_text,
                            moves_text, normalized_hash
                        ) VALUES (?, ?, ?, ?, 2025, 1, ?, ?, ?, ?)
                        """,
                        (
                            legacy.acquisition_id,
                            CHESSCOM_MONTH_PGN_PARSER_VERSION,
                            game.source_game_id,
                            USERNAME,
                            game.canonical_game_url,
                            game.pgn_text,
                            game.moves_text,
                            f"legacy-normalized-hash-{index}",
                        ),
                    )
                connection.commit()
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                for table in (
                    "chesscom_month_bundle_assessments_v3",
                    "chesscom_month_bundle_games_v3",
                    "chesscom_month_bundles_v3",
                    "chesscom_month_bundle_assessments_v2",
                    "chesscom_month_bundles_v2",
                    "chesscom_month_bundle_assessments_v1",
                    "chesscom_month_bundles_v1",
                    "chesscom_month_pgn_games_v2",
                    "chesscom_month_json_games_v2",
                    "chesscom_archive_months_v2",
                    "chesscom_parsed_observations_v2",
                    "source_observation_assessments_v2",
                    "source_observations_v2",
                ):
                    connection.execute(f"DROP TABLE {table}")
                connection.execute(
                    "DELETE FROM schema_migrations WHERE migration_id IN (?, ?, ?, ?)",
                    (
                        "2026-08-15-source-observations-v2",
                        "2026-08-15-chesscom-paired-trust-v2",
                        "2026-08-15-chesscom-parser-scoped-bundles-v2",
                        "2026-08-15-chesscom-standard-mainline-trust-v3",
                    ),
                )
                connection.commit()
            evidence_root = path.parent / f"{path.name}.evidence"
            legacy_database_before_export = _database_snapshot(path)
            legacy_evidence_before_export = _tree_snapshot(evidence_root)
            legacy_output = Path(temporary) / "legacy-should-not-export.pgn"
            legacy_stderr = io.StringIO()
            with redirect_stderr(legacy_stderr):
                export_code = main(
                    [
                        "export-chesscom-pgn",
                        "--store",
                        str(path),
                        "--acquisition",
                        legacy.acquisition_id,
                        "--output",
                        str(legacy_output),
                    ]
                )
            self.assertEqual(2, export_code)
            self.assertIn("read-only validated", legacy_stderr.getvalue())
            self.assertFalse(legacy_output.exists())
            self.assertEqual(
                legacy_database_before_export, _database_snapshot(path)
            )
            self.assertEqual(
                legacy_evidence_before_export, _tree_snapshot(evidence_root)
            )
            reopened = ChessComEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                legacy_count = connection.execute(
                    "SELECT COUNT(*) FROM source_acquisitions WHERE acquisition_id = ?",
                    (legacy.acquisition_id,),
                ).fetchone()[0]
                legacy_game_count = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_month_pgn_games"
                ).fetchone()[0]
                migrations = {
                    row[0]
                    for row in connection.execute(
                        "SELECT migration_id FROM schema_migrations"
                    ).fetchall()
                }
            with self.assertRaisesRegex(LedgerConflictError, "month bundle"):
                load_validated_chesscom_pgn(reopened, legacy.acquisition_id)
        self.assertEqual(1, legacy_count)
        self.assertEqual(2, legacy_game_count)
        self.assertIn("2026-08-15-source-acquisitions-v1", migrations)
        self.assertIn("2026-08-15-source-observations-v2", migrations)
        self.assertIn("2026-08-15-chesscom-archives-v1", migrations)
        self.assertIn("2026-08-15-chesscom-paired-trust-v2", migrations)
        self.assertIn("2026-08-15-chesscom-parser-scoped-bundles-v2", migrations)
        self.assertIn("2026-08-15-chesscom-standard-mainline-trust-v3", migrations)

    def test_dry_run_and_read_only_cli_create_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "missing" / "lab.sqlite3"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "ingest-chesscom-player",
                        "hikaru",
                        "--store",
                        str(path),
                        "--months",
                        "2",
                    ]
                )
            self.assertEqual(0, code)
            payload = json.loads(stdout.getvalue())
            self.assertFalse(payload["network_access"])
            self.assertFalse(payload["would_create_store"])
            self.assertFalse(path.parent.exists())
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = main(["chesscom-games", "--store", str(path)])
            self.assertEqual(2, code)
            self.assertIn("ledger does not exist", stderr.getvalue())
            self.assertFalse(path.parent.exists())


if __name__ == "__main__":
    unittest.main()
