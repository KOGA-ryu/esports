from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
from types import SimpleNamespace
import tempfile
import unittest

from probability_lab.canonical import canonical_json
from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComHttpResponse,
    ChessComRequest,
    parse_chesscom_archive_index,
)
from probability_lab.cohort_resolution import (
    COHORT_RESOLVED_SOURCES_CONTRACT_VERSION,
    COHORT_SOURCE_INTENT_CONTRACT_VERSION,
    CohortSourceResolutionError,
    parse_cohort_source_intent,
    resolve_cohort_sources,
)
from test_performance_evidence import (
    MONTH_JSON,
    MONTH_PGN,
    USERNAME,
    _create_corrected_pgn_bundle,
    _create_source_store,
    _february_bodies,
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


def _intent(
    store: Path,
    *,
    bundle_ids: list[str] | None = None,
    live_latest_months: int | None = None,
):
    player: dict[str, object] = {
        "store_locator": str(store),
        "username": USERNAME.upper(),
    }
    if bundle_ids is not None:
        player["bundle_ids"] = bundle_ids
    if live_latest_months is not None:
        player["live_latest_months"] = live_latest_months
    return parse_cohort_source_intent(
        {
            "contract_version": COHORT_SOURCE_INTENT_CONTRACT_VERSION,
            "players": [player],
        }
    )


class _RecordingClient:
    def __init__(self, responses: list[bytes | Exception]) -> None:
        self.responses = responses
        self.requests: list[str] = []

    def fetch_once(
        self, request_contract: ChessComRequest, *, attempt: int
    ) -> ChessComHttpResponse:
        self.requests.append(request_contract.canonical_url)
        if not self.responses:
            raise AssertionError("unexpected source request")
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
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
            content_length=len(value),
            retry_after=None,
            final_url=request_contract.canonical_url,
            body=value,
        )


def _archive_body(*months: tuple[int, int]) -> bytes:
    return json.dumps(
        {
            "archives": [
                f"https://api.chess.com/pub/player/{USERNAME}/games/"
                f"{year:04d}/{month:02d}"
                for year, month in months
            ]
        },
        separators=(",", ":"),
    ).encode()


class CohortSourceResolutionTests(unittest.TestCase):
    def test_output_path_rejects_a_symlinked_parent_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            direct = root / "direct"
            direct.mkdir()
            linked = root / "linked"
            linked.symlink_to(direct, target_is_directory=True)
            before = _snapshot(root)

            with self.assertRaisesRegex(
                CohortSourceResolutionError, "direct directory"
            ):
                resolve_cohort_sources(
                    _intent(store, bundle_ids=[bundle_id]),
                    linked / "resolved.json",
                    live=False,
                )

            self.assertEqual(before, _snapshot(root))
            self.assertFalse((direct / "resolved.json").exists())

    def test_dry_resolution_is_zero_write_zero_network_and_reports_actions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            output = root / "resolved.json"
            intent = _intent(store, bundle_ids=[bundle_id])
            before = _snapshot(root)

            result = resolve_cohort_sources(
                intent,
                output,
                live=False,
                collector_factory=lambda _: (_ for _ in ()).throw(
                    AssertionError("collector")
                ),
                inventory_reader=lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError("inventory")
                ),
            )

            self.assertEqual("dry-run-cohort-source-resolution", result.mode)
            self.assertEqual(0, result.bytes_written)
            self.assertIsNone(result.resolved_sources)
            self.assertFalse(output.exists())
            self.assertEqual(before, _snapshot(root))
            plan = result.plan.to_mapping()
            self.assertEqual("verify_exact_bundles", plan["actions"][0]["action"])
            self.assertFalse(plan["source_network_required"])
            self.assertTrue(plan["resolved_manifest_write_required"])

    def test_exact_resolution_freezes_canonical_mode_0600_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            json_id, pgn_id, bundle_id = _create_source_store(store)
            output = root / "resolved.json"
            intent = _intent(store, bundle_ids=[bundle_id])

            result = resolve_cohort_sources(intent, output, live=True)

            self.assertEqual("created-frozen-cohort-sources", result.mode)
            self.assertGreater(result.bytes_written, 0)
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))
            payload = json.loads(output.read_text())
            self.assertEqual(
                (canonical_json(payload) + "\n").encode(), output.read_bytes()
            )
            self.assertEqual(
                COHORT_RESOLVED_SOURCES_CONTRACT_VERSION,
                payload["contract_version"],
            )
            self.assertEqual(intent.intent_id, payload["intent_id"])
            self.assertTrue(
                payload["resolved_source_id"].startswith(
                    COHORT_RESOLVED_SOURCES_CONTRACT_VERSION + ":"
                )
            )
            month = payload["players"][0]["months"][0]
            self.assertEqual(bundle_id, month["bundle_id"])
            self.assertEqual(json_id, month["json_acquisition_id"])
            self.assertEqual(pgn_id, month["pgn_acquisition_id"])
            self.assertEqual(2, month["game_count"])
            self.assertEqual(64, len(month["json_content_hash"]))
            self.assertEqual(64, len(month["pgn_content_hash"]))
            self.assertEqual("2025-02-01T00:00:00Z", month["json_retrieved_at_utc"])

    def test_live_collection_is_injected_then_existing_manifest_reuses_without_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            output = root / "resolved.json"
            intent = _intent(store, live_latest_months=1)
            client = _RecordingClient(
                [_archive_body((2025, 1)), MONTH_JSON.read_bytes(), MONTH_PGN.read_bytes()]
            )
            collector = ChessComCollector(
                client,  # type: ignore[arg-type]
                ChessComEvidenceStore(store),
                clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
            )

            created = resolve_cohort_sources(
                intent,
                output,
                live=True,
                collector_factory=lambda player: collector,
            )
            self.assertEqual(3, len(client.requests))
            self.assertEqual("created-frozen-cohort-sources", created.mode)
            before = output.read_bytes()
            payload = json.loads(before)
            self.assertIn("source_selection", payload["players"][0])
            self.assertEqual(
                [(2025, 1)],
                [
                    (item["year"], item["month"])
                    for item in payload["players"][0]["source_selection"]["months"]
                ],
            )

            reused = resolve_cohort_sources(
                intent,
                output,
                live=True,
                collector_factory=lambda player: (_ for _ in ()).throw(
                    AssertionError("latest was rediscovered")
                ),
            )

            self.assertEqual("reused-frozen-cohort-sources", reused.mode)
            self.assertEqual(0, reused.bytes_written)
            self.assertEqual(before, output.read_bytes())
            self.assertEqual(3, len(client.requests))

    def test_existing_live_manifest_replays_exact_archive_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            output = root / "resolved.json"
            intent = _intent(store, live_latest_months=1)
            client = _RecordingClient(
                [_archive_body((2025, 1)), MONTH_JSON.read_bytes(), MONTH_PGN.read_bytes()]
            )
            collector = ChessComCollector(
                client,  # type: ignore[arg-type]
                ChessComEvidenceStore(store),
                clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
            )
            resolve_cohort_sources(
                intent,
                output,
                live=True,
                collector_factory=lambda player: collector,
            )
            payload = json.loads(output.read_text())
            archive_id = payload["players"][0]["source_selection"][
                "archive_acquisition_id"
            ]
            with closing(sqlite3.connect(store)) as connection:
                raw_relative = connection.execute(
                    "SELECT raw_content_path FROM source_observations_v2 "
                    "WHERE acquisition_id = ?",
                    (archive_id,),
                ).fetchone()[0]
            raw_path = root / f"{store.name}.evidence" / raw_relative
            raw_path.unlink()

            with self.assertRaisesRegex(
                CohortSourceResolutionError, "archive evidence failed strict replay"
            ):
                resolve_cohort_sources(intent, output, live=False)

    def test_invalid_archive_result_does_not_publish_a_poison_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store_path = root / "source.sqlite3"
            output = root / "resolved.json"
            intent = _intent(store_path, live_latest_months=1)
            request = ChessComRequest.archives(USERNAME)
            parsed = parse_chesscom_archive_index(
                _archive_body((2025, 1)), request_contract=request
            )
            store = ChessComEvidenceStore(store_path)
            bad_result = SimpleNamespace(
                acquisition=SimpleNamespace(
                    acquisition_id="bad",
                    content_hash="0" * 64,
                    retrieved_at_utc=datetime(2025, 2, 1, tzinfo=timezone.utc),
                ),
                parsed=parsed,
            )
            collector = SimpleNamespace(
                clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
                collect=lambda request_contract: bad_result,
                store=store,
            )

            with self.assertRaisesRegex(
                CohortSourceResolutionError, "archive_acquisition_id.*malformed"
            ):
                resolve_cohort_sources(
                    intent,
                    output,
                    live=True,
                    collector_factory=lambda player: collector,
                )

            self.assertFalse(output.exists())
            self.assertFalse(
                tuple(root.glob(".*.source-selection-checkpoint.json"))
            )
            dry = resolve_cohort_sources(intent, output, live=False)
            self.assertEqual(
                "collect_and_freeze_latest_selection",
                dry.plan.actions[0].action,
            )

    def test_live_resolution_resumes_frozen_months_without_refetching_completed_months(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            output = root / "resolved.json"
            intent = _intent(store, live_latest_months=2)
            february_json, february_pgn = _february_bodies()
            first_client = _RecordingClient(
                [
                    _archive_body((2025, 1), (2025, 2)),
                    MONTH_JSON.read_bytes(),
                    MONTH_PGN.read_bytes(),
                    february_json,
                    RuntimeError("injected PGN transport failure"),
                ]
            )
            first = ChessComCollector(
                first_client,  # type: ignore[arg-type]
                ChessComEvidenceStore(store),
                clock=lambda: datetime(2025, 3, 1, tzinfo=timezone.utc),
            )

            with self.assertRaisesRegex(
                CohortSourceResolutionError, "live month collection failed"
            ):
                resolve_cohort_sources(
                    intent,
                    output,
                    live=True,
                    collector_factory=lambda player: first,
                )
            self.assertFalse(output.exists())
            dry = resolve_cohort_sources(intent, output, live=False)
            self.assertEqual("resume_frozen_months", dry.plan.actions[0].action)

            second_client = _RecordingClient([february_json, february_pgn])
            second = ChessComCollector(
                second_client,  # type: ignore[arg-type]
                ChessComEvidenceStore(store),
                clock=lambda: datetime(2025, 3, 2, tzinfo=timezone.utc),
            )
            resumed = resolve_cohort_sources(
                intent,
                output,
                live=True,
                collector_factory=lambda player: second,
            )

            self.assertEqual("created-frozen-cohort-sources", resumed.mode)
            self.assertEqual(
                [
                    ChessComRequest.month_json(USERNAME, 2025, 2).canonical_url,
                    ChessComRequest.month_pgn(USERNAME, 2025, 2).canonical_url,
                ],
                second_client.requests,
            )
            payload = json.loads(output.read_text())
            self.assertEqual(
                [(2025, 1), (2025, 2)],
                [
                    (item["year"], item["month"])
                    for item in payload["players"][0]["months"]
                ],
            )
            self.assertEqual(0o600, stat.S_IMODE(output.stat().st_mode))

            output.unlink()
            player_checkpoints = tuple(
                root.glob(f".{output.name}.*.source-checkpoint.json")
            )
            self.assertEqual(1, len(player_checkpoints))
            player_checkpoints[0].unlink()
            assembly_plan = resolve_cohort_sources(intent, output, live=False)
            self.assertEqual(
                "assemble_frozen_months", assembly_plan.plan.actions[0].action
            )
            self.assertFalse(assembly_plan.plan.requires_network)
            assembled = resolve_cohort_sources(
                intent,
                output,
                live=True,
                collector_factory=None,
            )
            self.assertEqual("created-frozen-cohort-sources", assembled.mode)
            self.assertEqual(
                2, len(json.loads(output.read_text())["players"][0]["months"])
            )

    def test_multi_player_resume_never_refetches_a_completed_player(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_store = root / "first.sqlite3"
            second_store = root / "second.sqlite3"
            output = root / "resolved.json"
            second_username = "zeta-fixture"
            intent = parse_cohort_source_intent(
                {
                    "contract_version": COHORT_SOURCE_INTENT_CONTRACT_VERSION,
                    "players": [
                        {
                            "username": USERNAME,
                            "store_locator": str(first_store),
                            "live_latest_months": 1,
                        },
                        {
                            "username": second_username,
                            "store_locator": str(second_store),
                            "live_latest_months": 1,
                        },
                    ],
                }
            )
            second_json = MONTH_JSON.read_bytes().replace(
                USERNAME.encode(), second_username.encode()
            )
            second_pgn = MONTH_PGN.read_bytes().replace(
                USERNAME.encode(), second_username.encode()
            )
            first_client = _RecordingClient(
                [
                    _archive_body((2025, 1)),
                    MONTH_JSON.read_bytes(),
                    MONTH_PGN.read_bytes(),
                ]
            )
            failing_second_client = _RecordingClient(
                [
                    json.dumps(
                        {
                            "archives": [
                                "https://api.chess.com/pub/player/"
                                f"{second_username}/games/2025/01"
                            ]
                        },
                        separators=(",", ":"),
                    ).encode(),
                    RuntimeError("injected second-player month failure"),
                ]
            )
            collectors = {
                USERNAME: ChessComCollector(
                    first_client,  # type: ignore[arg-type]
                    ChessComEvidenceStore(first_store),
                    clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
                ),
                second_username: ChessComCollector(
                    failing_second_client,  # type: ignore[arg-type]
                    ChessComEvidenceStore(second_store),
                    clock=lambda: datetime(2025, 2, 1, tzinfo=timezone.utc),
                ),
            }

            with self.assertRaisesRegex(
                CohortSourceResolutionError, "live month collection failed"
            ):
                resolve_cohort_sources(
                    intent,
                    output,
                    live=True,
                    collector_factory=lambda player: collectors[player.username],
                )

            self.assertFalse(output.exists())
            completed = tuple(root.glob(f".{output.name}.*.source-checkpoint.json"))
            self.assertEqual(1, len(completed))
            self.assertEqual(0o600, stat.S_IMODE(completed[0].stat().st_mode))

            resumed_second_client = _RecordingClient([second_json, second_pgn])
            resumed_second = ChessComCollector(
                resumed_second_client,  # type: ignore[arg-type]
                ChessComEvidenceStore(second_store),
                clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
            )
            retry_factory_calls: list[str] = []

            def retry_factory(player):
                retry_factory_calls.append(player.username)
                if player.username == USERNAME:
                    raise AssertionError("completed first player was refetched")
                return resumed_second

            result = resolve_cohort_sources(
                intent,
                output,
                live=True,
                collector_factory=retry_factory,
            )

            self.assertEqual("created-frozen-cohort-sources", result.mode)
            self.assertEqual([second_username], retry_factory_calls)
            self.assertEqual(2, len(json.loads(output.read_text())["players"]))
            self.assertEqual(
                [
                    ChessComRequest.month_json(
                        second_username, 2025, 1
                    ).canonical_url,
                    ChessComRequest.month_pgn(
                        second_username, 2025, 1
                    ).canonical_url,
                ],
                resumed_second_client.requests,
            )

    def test_corrected_month_keeps_the_explicit_exact_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            _create_corrected_pgn_bundle(store)
            output = root / "resolved.json"

            result = resolve_cohort_sources(
                _intent(store, bundle_ids=[bundle_id]), output, live=True
            )

            self.assertEqual("created-frozen-cohort-sources", result.mode)
            payload = json.loads(output.read_text())
            self.assertEqual(bundle_id, payload["players"][0]["months"][0]["bundle_id"])

    def test_existing_conflict_fails_before_collector_factory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / "source.sqlite3"
            _, _, bundle_id = _create_source_store(store)
            output = root / "resolved.json"
            resolve_cohort_sources(
                _intent(store, bundle_ids=[bundle_id]), output, live=True
            )

            with self.assertRaisesRegex(
                CohortSourceResolutionError, "existing resolved source intent conflicts"
            ):
                resolve_cohort_sources(
                    _intent(store, live_latest_months=1),
                    output,
                    live=True,
                    collector_factory=lambda player: (_ for _ in ()).throw(
                        AssertionError("collector must not be constructed")
                    ),
                )

    def test_intent_is_an_exact_bounded_union(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "source.sqlite3"
            base = {
                "contract_version": COHORT_SOURCE_INTENT_CONTRACT_VERSION,
                "players": [
                    {
                        "username": USERNAME,
                        "store_locator": str(store),
                        "live_latest_months": 1,
                    }
                ],
            }
            parsed = parse_cohort_source_intent(base)
            self.assertEqual(USERNAME, parsed.players[0].username)
            self.assertTrue(Path(parsed.players[0].store_locator).is_absolute())

            malformed = json.loads(json.dumps(base))
            malformed["players"][0]["bundle_ids"] = ["not-an-id"]
            with self.assertRaises(CohortSourceResolutionError):
                parse_cohort_source_intent(malformed)

            too_many = json.loads(json.dumps(base))
            too_many["players"][0]["live_latest_months"] = 25
            with self.assertRaises(CohortSourceResolutionError):
                parse_cohort_source_intent(too_many)

            extra = json.loads(json.dumps(base))
            extra["players"][0]["extra"] = True
            with self.assertRaises(CohortSourceResolutionError):
                parse_cohort_source_intent(extra)


if __name__ == "__main__":
    unittest.main()
