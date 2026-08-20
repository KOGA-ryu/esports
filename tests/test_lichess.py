from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.message import Message
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from urllib.error import HTTPError

from probability_lab.acquisition import AcquisitionStore, read_acquisition_rows
from probability_lab.backtest import RatingSource
from probability_lab.calibration import (
    CalibrationStore,
    calibrate_models,
    read_calibration_report,
)
from probability_lab.cli import main
from probability_lab.ledger import assert_integrity, read_forecast_ledger_rows
from probability_lab.ledger import ProbabilityLedger
from probability_lab.lichess import (
    LICHESS_CLASSIFIER_VERSION,
    LICHESS_NDJSON_CONTENT_TYPE,
    LICHESS_PARSER_VERSION,
    LichessExportRequest,
    LichessHttpClient,
    LichessParseError,
    LichessHttpResponse,
    classify_lichess_response,
    parse_lichess_ndjson,
)
from probability_lab.backtest import ChronologicalBacktester
from probability_lab.model import DavidsonEloModel
from probability_lab.pgn import parse_pgn_file


FIXTURE = Path(__file__).parent / "fixtures" / "lichess_user_games.ndjson"
RETRIEVED = datetime(2026, 8, 15, 22, tzinfo=timezone.utc)


def _request() -> LichessExportRequest:
    return LichessExportRequest(
        "calibrator", max_games=10, perf_types=("rapid", "blitz")
    )


def _response(body: bytes | None = None, *, status: int = 200) -> LichessHttpResponse:
    request = _request()
    payload = FIXTURE.read_bytes() if body is None else body
    return LichessHttpResponse(
        request=request,
        status_code=status,
        content_type=LICHESS_NDJSON_CONTENT_TYPE,
        content_length=len(payload),
        retry_after=None,
        final_url=request.canonical_url,
        body=payload,
    )


def _validated_experiment(root: Path):
    acquisition_store = AcquisitionStore(root / "lab.sqlite3")
    response = _response()
    acquisition = acquisition_store.preserve_lichess_response(
        response, retrieved_at_utc=RETRIEVED
    )
    acquisition_store.assess(
        acquisition,
        disposition="candidate",
        reason_code="official_lichess_ndjson_candidate",
        classifier_version=LICHESS_CLASSIFIER_VERSION,
        detail="fixture candidate",
        assessed_at_utc=RETRIEVED,
    )
    parsed = parse_lichess_ndjson(response.body, request_contract=response.request)
    experiment = calibrate_models(
        parsed.observations,
        acquisition_id=acquisition.acquisition_id,
        created_at_utc=RETRIEVED,
        draw_parameters=(0.4, 0.6),
        side_a_advantages=(0.0, 35.0),
    )
    acquisition_store.assess(
        acquisition,
        disposition="validated",
        reason_code="strict_games_and_chronology_validated",
        classifier_version=LICHESS_PARSER_VERSION,
        detail="validated fixture",
        assessed_at_utc=RETRIEVED,
    )
    return acquisition_store, acquisition, parsed, experiment


class LichessTests(unittest.TestCase):
    def test_request_is_bounded_public_and_deterministic(self) -> None:
        request = _request()
        self.assertTrue(request.canonical_url.startswith("https://lichess.org/api/games/user/calibrator?"))
        self.assertIn("max=10", request.canonical_url)
        self.assertIn("perfType=blitz%2Crapid", request.canonical_url)
        self.assertIn("rated=true", request.canonical_url)
        self.assertIn("sort=dateAsc", request.canonical_url)
        self.assertIn("moves=false", request.canonical_url)
        self.assertNotIn("token", request.canonical_url.casefold())
        self.assertEqual(request.request_id, _request().request_id)

    def test_client_uses_one_anonymous_ndjson_request(self) -> None:
        seen = []

        class FakeResponse:
            headers = Message()
            headers["Content-Type"] = LICHESS_NDJSON_CONTENT_TYPE

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, limit):
                self.limit = limit
                return FIXTURE.read_bytes()

            def getcode(self):
                return 200

            def geturl(self):
                return _request().canonical_url

        def opener(request, *, timeout):
            seen.append((request, timeout))
            return FakeResponse()

        result = LichessHttpClient(live=True, opener=opener).fetch(_request())
        self.assertEqual(1, len(seen))
        request, timeout = seen[0]
        self.assertEqual(30.0, timeout)
        self.assertEqual(LICHESS_NDJSON_CONTENT_TYPE, request.get_header("Accept"))
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(200, result.status_code)
        self.assertEqual(FIXTURE.read_bytes(), result.body)

    def test_http_429_is_returned_for_preservation_without_retry(self) -> None:
        headers = Message()
        headers["Content-Type"] = "text/plain"
        headers["Retry-After"] = "60"
        limited = HTTPError(
            _request().canonical_url,
            429,
            "rate limited",
            headers,
            io.BytesIO(b"slow down"),
        )
        try:
            response = LichessHttpClient(
                live=True, opener=lambda *args, **kwargs: (_ for _ in ()).throw(limited)
            ).fetch(_request())
        finally:
            limited.close()
        self.assertEqual(429, response.status_code)
        self.assertEqual(b"slow down", response.body)
        self.assertEqual(("blocked", "rate_limited_wait_one_minute"), classify_lichess_response(response))

    def test_fixture_parses_start_result_time_ratings_and_stable_id(self) -> None:
        parsed = parse_lichess_ndjson(FIXTURE.read_bytes(), request_contract=_request())
        self.assertEqual(10, len(parsed.observations))
        self.assertEqual(10, parsed.response_game_count)
        self.assertEqual(10, parsed.locally_capped_game_count)
        self.assertEqual(0, parsed.overlap_excluded_count)
        first = parsed.observations[0]
        self.assertEqual(datetime(2025, 1, 1, tzinfo=timezone.utc), first.event_start_utc)
        self.assertEqual(datetime(2025, 1, 1, 0, 10, tzinfo=timezone.utc), first.observed_at_utc)
        self.assertEqual("1600", first.metadata["side_a_declared_rating"])
        self.assertEqual("lichess-user:calibrator", first.side_a.competitor_id)
        self.assertEqual("true", first.metadata["declared_ratings_retrospective"])

    def test_live_shape_overshoot_is_validated_locally_capped_and_overlap_safe(self) -> None:
        lines = FIXTURE.read_text(encoding="utf-8").splitlines()
        first = json.loads(lines[0])
        first["id"] = "a_b-c123"
        first["createdAt"] = 1_735_689_600_000
        first["lastMoveAt"] = 1_735_690_200_000
        overlapping = json.loads(lines[1])
        overlapping["id"] = "overlap1"
        overlapping["createdAt"] = 1_735_689_900_000
        overlapping["lastMoveAt"] = 1_735_690_500_000
        later = json.loads(lines[2])
        later["id"] = "later001"
        later["createdAt"] = 1_735_690_200_000
        later["lastMoveAt"] = 1_735_691_400_000
        body = b"\n".join(json.dumps(item).encode() for item in (first, overlapping, later))
        request = LichessExportRequest(
            "calibrator", max_games=3, perf_types=("rapid", "blitz")
        )
        parsed = parse_lichess_ndjson(body, request_contract=request)
        self.assertEqual(3, parsed.response_game_count)
        self.assertEqual(3, parsed.locally_capped_game_count)
        self.assertEqual(2, parsed.overlap_excluded_count)
        self.assertEqual(1, len(parsed.observations))

        capped_request = LichessExportRequest(
            "calibrator", max_games=2, perf_types=("rapid", "blitz")
        )
        capped = parse_lichess_ndjson(body, request_contract=capped_request)
        self.assertEqual(3, capped.response_game_count)
        self.assertEqual(2, capped.locally_capped_game_count)
        self.assertEqual(1, capped.overlap_excluded_count)
        self.assertEqual(1, len(capped.observations))

    def test_parser_rejects_filter_identity_order_and_result_violations(self) -> None:
        lines = FIXTURE.read_text(encoding="utf-8").splitlines()
        payload = json.loads(lines[0])
        mutations = []
        for field, value in (("rated", False), ("variant", "atomic"), ("perf", "bullet")):
            changed = dict(payload)
            changed[field] = value
            mutations.append(json.dumps(changed).encode())
        wrong_user = json.loads(lines[0])
        wrong_user["players"]["white"]["user"]["id"] = "not-calibrator"
        mutations.append(json.dumps(wrong_user).encode())
        unresolved = json.loads(lines[0])
        unresolved.pop("winner")
        unresolved["status"] = "aborted"
        mutations.append(json.dumps(unresolved).encode())
        mutations.append((lines[1] + "\n" + lines[0]).encode())
        for body in mutations:
            with self.subTest(body=body[:40]), self.assertRaises(LichessParseError):
                parse_lichess_ndjson(body, request_contract=_request())

    def test_exact_acquisition_calibration_linkage_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store, acquisition, parsed, experiment = _validated_experiment(root)
            replayed_acquisition = store.preserve_lichess_response(
                _response(), retrieved_at_utc=RETRIEVED + timedelta(days=1)
            )
            self.assertEqual(acquisition.acquisition_id, replayed_acquisition.acquisition_id)
            self.assertEqual(RETRIEVED, replayed_acquisition.retrieved_at_utc)
            calibration = CalibrationStore(root / "lab.sqlite3")
            self.assertEqual(20, calibration.record(acquisition, experiment))
            self.assertEqual(
                10,
                store.link_matches(
                    acquisition,
                    (item.match_id for item in parsed.observations),
                    parser_version=LICHESS_PARSER_VERSION,
                    linked_at_utc=RETRIEVED,
                ),
            )
            self.assertEqual(0, calibration.record(acquisition, experiment))
            self.assertEqual(
                0,
                store.link_matches(
                    acquisition,
                    (item.match_id for item in parsed.observations),
                    parser_version=LICHESS_PARSER_VERSION,
                    linked_at_utc=RETRIEVED,
                ),
            )
            report = read_calibration_report(
                root / "lab.sqlite3", experiment_id=experiment.experiment_id
            )
            acquisitions = read_acquisition_rows(root / "lab.sqlite3")
            rows = read_forecast_ledger_rows(root / "lab.sqlite3")
            raw = store.load_raw(acquisition)
            evidence_mode = (root / "lab.sqlite3.evidence").stat().st_mode & 0o777
            raw_path = root / "lab.sqlite3.evidence" / acquisition.raw_content_path
            raw_mode = raw_path.stat().st_mode & 0o777
            assert_integrity(root / "lab.sqlite3")
        self.assertEqual(7, report["train_count"])
        self.assertEqual(3, report["test_count"])
        self.assertEqual(8, len(report["candidates"]))
        self.assertEqual(2, sum(item["selected"] for item in report["candidates"]))
        self.assertEqual(3, report["reports"][RatingSource.INTERNAL.value]["test"]["forecast_count"])
        self.assertEqual(3, report["reports"][RatingSource.DECLARED_PRE_MATCH.value]["test"]["forecast_count"])
        self.assertEqual(1, len(acquisitions))
        self.assertEqual(10, acquisitions[0]["linked_matches"])
        self.assertEqual(20, len(rows))
        self.assertEqual(FIXTURE.read_bytes(), raw)
        self.assertEqual(0o700, evidence_mode)
        self.assertEqual(0o600, raw_mode)

    def test_acquisition_and_experiment_tables_are_append_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, acquisition, _, experiment = _validated_experiment(root)
            CalibrationStore(root / "lab.sqlite3").record(acquisition, experiment)
            with closing(sqlite3.connect(root / "lab.sqlite3")) as connection:
                for statement in (
                    "UPDATE source_acquisitions SET status_code = status_code",
                    "DELETE FROM calibration_experiments",
                    "UPDATE experiment_forecasts SET partition = partition",
                ):
                    with self.subTest(statement=statement), self.assertRaisesRegex(
                        sqlite3.IntegrityError, "append-only"
                    ):
                        connection.execute(statement)

    def test_parser_error_is_preserved_without_links_or_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = AcquisitionStore(root / "lab.sqlite3")
            response = _response(b"{not-json}\n")
            acquisition = store.preserve_lichess_response(
                response, retrieved_at_utc=RETRIEVED
            )
            store.assess(
                acquisition,
                disposition="candidate",
                reason_code="official_lichess_ndjson_candidate",
                classifier_version=LICHESS_CLASSIFIER_VERSION,
                detail="candidate",
                assessed_at_utc=RETRIEVED,
            )
            with self.assertRaises(LichessParseError):
                parse_lichess_ndjson(response.body, request_contract=response.request)
            store.assess(
                acquisition,
                disposition="parser_error",
                reason_code="strict_parser_or_chronology_rejected",
                classifier_version=LICHESS_PARSER_VERSION,
                detail="parser rejected fixture",
                assessed_at_utc=RETRIEVED,
            )
            rows = read_acquisition_rows(root / "lab.sqlite3")
            raw = store.load_raw(acquisition)
        self.assertEqual(["candidate", "parser_error"], rows[0]["dispositions"])
        self.assertEqual(0, rows[0]["linked_matches"])
        self.assertEqual(response.body, raw)

    def test_blocked_response_is_terminal_and_cannot_link(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = AcquisitionStore(root / "lab.sqlite3")
            response = _response(b"slow down", status=429)
            acquisition = store.preserve_lichess_response(
                response, retrieved_at_utc=RETRIEVED
            )
            store.assess(
                acquisition,
                disposition="blocked",
                reason_code="rate_limited_wait_one_minute",
                classifier_version=LICHESS_CLASSIFIER_VERSION,
                detail="blocked",
                assessed_at_utc=RETRIEVED,
            )
            with self.assertRaisesRegex(sqlite3.IntegrityError, "terminal"):
                store.assess(
                    acquisition,
                    disposition="candidate",
                    reason_code="later-candidate",
                    classifier_version=LICHESS_CLASSIFIER_VERSION,
                    detail="must fail",
                    assessed_at_utc=RETRIEVED,
                )
            rows = read_acquisition_rows(root / "lab.sqlite3")
        self.assertEqual(["blocked"], rows[0]["dispositions"])
        self.assertEqual(0, rows[0]["linked_matches"])

    def test_held_out_outcome_changes_do_not_select_parameters(self) -> None:
        parsed = parse_lichess_ndjson(FIXTURE.read_bytes(), request_contract=_request())
        original = calibrate_models(
            parsed.observations,
            acquisition_id="source-acquisition-v1:original",
            created_at_utc=RETRIEVED,
            draw_parameters=(0.2, 0.8),
            side_a_advantages=(0.0, 50.0),
        )
        changed = list(parsed.observations)
        for index in range(original.train_count, len(changed)):
            replacement = {
                "side_a_win": "side_b_win",
                "side_b_win": "side_a_win",
                "draw": "side_a_win",
            }[changed[index].outcome.value]
            changed[index] = replace(changed[index], outcome=type(changed[index].outcome)(replacement))
        modified = calibrate_models(
            changed,
            acquisition_id="source-acquisition-v1:modified",
            created_at_utc=RETRIEVED,
            draw_parameters=(0.2, 0.8),
            side_a_advantages=(0.0, 50.0),
        )
        self.assertEqual(
            {source: result.model_id for source, result in original.selected_results},
            {source: result.model_id for source, result in modified.selected_results},
        )

    def test_additive_migrations_preserve_milestone_one_forecasts(self) -> None:
        pgn_fixture = Path(__file__).parent / "fixtures" / "synthetic_games.pgn"
        result = ChronologicalBacktester(DavidsonEloModel()).run(
            parse_pgn_file(pgn_fixture, source_id="m1-fixture")
        )
        with tempfile.TemporaryDirectory() as temporary:
            store_path = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store_path) as ledger:
                ledger.record_backtest(result)
                before = ledger.counts()
            AcquisitionStore(store_path)
            CalibrationStore(store_path)
            with ProbabilityLedger(store_path) as reopened:
                after = reopened.counts()
                migration_count = reopened._connection.execute(  # type: ignore[attr-defined]
                    "SELECT COUNT(*) FROM schema_migrations"
                ).fetchone()[0]
        self.assertEqual(before, after)
        self.assertEqual(4, migration_count)

    def test_read_only_acquisition_view_accepts_pre_v2_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store_path = Path(temporary) / "lab.sqlite3"
            store = AcquisitionStore(store_path)
            acquisition = store.preserve_lichess_response(
                _response(), retrieved_at_utc=RETRIEVED
            )
            with closing(sqlite3.connect(store_path)) as connection:
                connection.execute("DROP TABLE source_observation_assessments_v2")
                connection.execute("DROP TABLE source_observations_v2")
                connection.execute(
                    "DELETE FROM schema_migrations "
                    "WHERE migration_id = '2026-08-15-source-observations-v2'"
                )
                connection.commit()
            rows = read_acquisition_rows(store_path)
        self.assertEqual(1, len(rows))
        self.assertEqual(acquisition.acquisition_id, rows[0]["acquisition_id"])
        self.assertEqual("source-acquisition-v1", rows[0]["identity_version"])

    def test_dry_run_and_read_only_commands_create_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            missing = root / "missing" / "lab.sqlite3"
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(
                    [
                        "calibrate-lichess-user",
                        "calibrator",
                        "--store",
                        str(missing),
                        "--max-games",
                        "10",
                    ]
                )
            self.assertEqual(0, result)
            self.assertFalse(missing.exists())
            self.assertFalse(missing.parent.exists())
            payload = json.loads(output.getvalue())
            self.assertFalse(payload["network_access"])
            self.assertFalse(payload["would_create_store"])

            for command in ("source-acquisitions", "calibration-report"):
                error = io.StringIO()
                with redirect_stderr(error):
                    result = main([command, "--store", str(missing)])
                self.assertEqual(2, result)
                self.assertIn("ledger does not exist", error.getvalue())
                self.assertFalse(missing.exists())
                self.assertFalse(missing.parent.exists())


if __name__ == "__main__":
    unittest.main()
