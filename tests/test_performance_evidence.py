from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import textwrap
import unittest

from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComHttpResponse,
    ChessComRequest,
    read_chesscom_player_game_ids,
)
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_POSITIONS,
    PERFORMANCE_ADAPTER_VERSION,
    PERFORMANCE_CONTRACT_VERSION,
    CompleteStockfishPerformanceEngine,
    PerformanceEngineContract,
    PerformanceEvidenceError,
    PerformanceGameAnalysis,
    PerformancePosition,
    PerformanceSourceSelector,
    PerformanceTrustError,
    analyse_performance_games,
    derive_performance_game,
    read_validated_performance_games,
)
from probability_lab.performance_evidence import (
    PERFORMANCE_MIGRATION_ID,
    PerformanceDatasetSelection,
    PerformanceEvidenceStore,
    plan_performance_batch,
    read_chronological_player_performance,
    read_performance_dataset_provenance,
    read_performance_status,
    run_performance_batch,
)
from probability_lab.ledger import LedgerConflictError, LedgerNotFoundError
from probability_lab.stockfish import StockfishConfig, StockfishProtocolError, UciGame


FIXTURES = Path(__file__).parent / "fixtures"
MONTH_JSON = FIXTURES / "chesscom_month_2025_01.json"
MONTH_PGN = FIXTURES / "chesscom_month_2025_01.pgn"
USERNAME = "hikaru-fixture"
RETRIEVED = datetime(2025, 2, 1, tzinfo=timezone.utc)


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


def _create_source_store(
    path: Path,
    *,
    json_body: bytes | None = None,
    pgn_body: bytes | None = None,
    pair: bool = True,
    year: int = 2025,
    month: int = 1,
    retrieved_at_utc: datetime = RETRIEVED,
) -> tuple[str, str, str]:
    json_body = json_body or MONTH_JSON.read_bytes()
    pgn_body = pgn_body or MONTH_PGN.read_bytes()
    store = ChessComEvidenceStore(path)
    json_request = ChessComRequest.month_json(USERNAME, year, month)
    pgn_request = ChessComRequest.month_pgn(USERNAME, year, month)
    collector = ChessComCollector(
        _SequenceClient([json_body, pgn_body]),  # type: ignore[arg-type]
        store,
        clock=lambda: retrieved_at_utc,
    )
    json_result = collector.collect(json_request)
    pgn_result = collector.collect(pgn_request)
    bundle_id = ""
    if pair:
        bundle_id = store.record_month_bundle(
            json_result, pgn_result, assessed_at_utc=retrieved_at_utc
        )
    return (
        json_result.acquisition.acquisition_id,
        pgn_result.acquisition.acquisition_id,
        bundle_id,
    )


def _create_corrected_pgn_bundle(path: Path) -> tuple[str, str, str]:
    corrected = MONTH_PGN.read_text().replace(
        '[Event "Synthetic Arena"]', '[Event "Synthetic Arena Corrected"]'
    ).encode()
    store = ChessComEvidenceStore(path)
    collector = ChessComCollector(
        _SequenceClient([MONTH_JSON.read_bytes(), corrected]),  # type: ignore[arg-type]
        store,
        clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    json_result = collector.collect(ChessComRequest.month_json(USERNAME, 2025, 1))
    pgn_result = collector.collect(ChessComRequest.month_pgn(USERNAME, 2025, 1))
    bundle_id = store.record_month_bundle(
        json_result,
        pgn_result,
        assessed_at_utc=datetime(2025, 2, 2, tzinfo=timezone.utc),
    )
    return (
        json_result.acquisition.acquisition_id,
        pgn_result.acquisition.acquisition_id,
        bundle_id,
    )


def _february_bodies() -> tuple[bytes, bytes]:
    payload = json.loads(MONTH_JSON.read_text())
    replacements = (
        ("2025.01.01", "2025.02.01"),
        ("2025.01.02", "2025.02.02"),
        ("100000001", "100000101"),
        ("100000002", "100000102"),
    )
    for index, game in enumerate(payload["games"], start=1):
        text = str(game["pgn"])
        url = str(game["url"])
        for old, new in replacements:
            text = text.replace(old, new)
            url = url.replace(old, new)
        game["pgn"] = text
        game["url"] = url
        game["end_time"] = int(
            datetime(2025, 2, index, 0, 10, tzinfo=timezone.utc).timestamp()
        )
        game["uuid"] = f"00000000-0000-4000-8000-{100 + index:012d}"
    pgn_text = MONTH_PGN.read_text()
    for old, new in replacements:
        pgn_text = pgn_text.replace(old, new)
    return json.dumps(payload, separators=(",", ":")).encode(), pgn_text.encode()


def _raw_path(database_path: Path, acquisition_id: str) -> Path:
    with closing(sqlite3.connect(database_path)) as connection:
        relative = connection.execute(
            "SELECT raw_content_path FROM source_observations_v2 "
            "WHERE acquisition_id = ?",
            (acquisition_id,),
        ).fetchone()[0]
    return database_path.parent / f"{database_path.name}.evidence" / relative


def _snapshot(path: Path) -> tuple[str, int, int, tuple[tuple[str, str], ...]]:
    stat = path.stat()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        schema = tuple(
            db.execute(
                "SELECT type, name FROM sqlite_master ORDER BY type, name"
            ).fetchall()
        )
    return (
        hashlib.sha256(path.read_bytes()).hexdigest(),
        stat.st_size,
        stat.st_mtime_ns,
        schema,
    )


def _raw_snapshot(path: Path) -> tuple[tuple[str, int, int, str], ...]:
    root = path.parent / f"{path.name}.evidence"
    return tuple(
        (
            str(candidate.relative_to(root)),
            candidate.stat().st_size,
            candidate.stat().st_mtime_ns,
            hashlib.sha256(candidate.read_bytes()).hexdigest(),
        )
        for candidate in sorted(root.glob("raw/sha256/*/*.bin"))
    )


def _contract(*, node_limit: int = 1_000) -> PerformanceEngineContract:
    return PerformanceEngineContract(
        engine_name="Stockfish Fake",
        engine_author="Test authors",
        engine_binary_sha256="a" * 64,
        engine_resolved_path="/tests/stockfish-fake",
        node_limit=node_limit,
        hash_mebibytes=1,
        wdl_loss_thresholds=(25_000, 100_000, 250_000),
        winning_expectation_millionths=750_000,
    )


def _reconstruct_reader_contract(row: object) -> PerformanceEngineContract:
    assert getattr(row, "contract_version") == PERFORMANCE_CONTRACT_VERSION
    return PerformanceEngineContract(
        engine_name=getattr(row, "engine_name"),
        engine_author=getattr(row, "engine_author"),
        engine_binary_sha256=getattr(row, "engine_binary_sha256"),
        engine_resolved_path=getattr(row, "engine_resolved_path"),
        node_limit=getattr(row, "node_limit"),
        threads=getattr(row, "threads"),
        hash_mebibytes=getattr(row, "hash_mebibytes"),
        wdl_loss_thresholds=getattr(row, "wdl_loss_thresholds"),
        winning_expectation_millionths=getattr(
            row, "winning_expectation_millionths"
        ),
        adapter_version=getattr(row, "engine_adapter_version"),
    )


class _FakeEngine:
    def __init__(
        self,
        contract: PerformanceEngineContract | None = None,
        *,
        node_overage: int = 0,
    ) -> None:
        self._contract = contract or _contract()
        self._node_overage = node_overage
        self.calls: list[str] = []

    @property
    def contract(self) -> PerformanceEngineContract:
        return self._contract

    def analyse_complete_game(self, game):
        self.calls.append(game.match_id)
        positions = []
        for index in range(len(game.moves) + 1):
            # The first mover begins with a forced win, then throws it away.
            if index == 0:
                wdl, cp, mate, kind = (900, 0, 100), None, 3, "mate"
            elif index == 1:
                wdl, cp, mate, kind = (400, 200, 400), 20, None, "cp"
            elif index % 2 == 0:
                wdl, cp, mate, kind = (300, 400, 300), 0, None, "cp"
            else:
                wdl, cp, mate, kind = (700, 200, 100), 40, None, "cp"
            positions.append(
                PerformancePosition(
                    source_game_id=game.match_id,
                    position_index=index,
                    fen=f"fake-fen-{game.match_id}-{index}",
                    side_to_move="white" if index % 2 == 0 else "black",
                    score_kind=kind,
                    centipawns_white=cp,
                    mate_for_white=mate,
                    wdl_white=wdl,
                    best_move_uci="a2a3",
                    depth=8,
                    selective_depth=10,
                    nodes=self.contract.node_limit + self._node_overage,
                    pv_uci="a2a3",
                )
            )
        return tuple(positions)


class PerformanceEvidenceTests(unittest.TestCase):
    def test_strict_player_game_id_reader_is_distinct_bounded_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            _create_source_store(path)
            before = _snapshot(path)
            one = read_chesscom_player_game_ids(
                path, username=USERNAME.upper(), max_rows=1
            )
            all_ids = read_chesscom_player_game_ids(
                path, username=USERNAME, max_rows=3
            )
            after = _snapshot(path)
        self.assertEqual(1, len(one))
        self.assertEqual(2, len(all_ids))
        self.assertEqual(tuple(sorted(all_ids)), all_ids)
        self.assertEqual(before, after)

    def test_default_record_clock_is_sampled_after_engine_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            engine = _FakeEngine()
            recorded = datetime(2025, 2, 2, tzinfo=timezone.utc)

            def clock() -> datetime:
                self.assertEqual(1, len(engine.calls))
                return recorded

            result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=clock,
                max_games=1,
            )
            assert result.run_id is not None
            provenance = read_performance_dataset_provenance(
                path,
                config_id=result.config_id,
                selection=PerformanceDatasetSelection(run_ids=(result.run_id,)),
            )
        self.assertEqual(recorded, provenance[0].analysis_recorded_at_utc)

    def test_read_only_adapter_retains_exact_trusted_source_and_uci(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, pgn_id, bundle_id = _create_source_store(path)
            before = _snapshot(path)
            raw_before = _raw_snapshot(path)
            games = read_validated_performance_games(
                path, username=USERNAME.upper(), acquisition_id=json_id
            )
            after = _snapshot(path)
            raw_after = _raw_snapshot(path)
        self.assertEqual(before, after)
        self.assertEqual(raw_before, raw_after)
        self.assertEqual(2, len(games))
        first = games[0]
        self.assertEqual(bundle_id, first.bundle_id)
        self.assertEqual(json_id, first.json_acquisition_id)
        self.assertEqual(pgn_id, first.pgn_acquisition_id)
        self.assertEqual(first.source_game_id, first.uci_game.match_id)
        self.assertEqual(("f2f3", "e7e5", "g2g4", "d8h4"), first.uci_game.moves)
        self.assertEqual("UTCDate+UTCTime", first.start_time_source)
        self.assertEqual(datetime(2025, 1, 1, tzinfo=timezone.utc), first.start_time_utc)
        self.assertEqual(datetime(2025, 1, 1, 0, 10, tzinfo=timezone.utc), first.end_time_utc)
        self.assertEqual(3200, first.white_rating_postgame_observed)
        self.assertEqual("white", first.player_color)

    def test_adapter_hash_verifies_both_exact_raw_observations_fail_closed(self) -> None:
        for damage in ("missing", "tampered", "symlink", "recorded_path_escape"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "lab.sqlite3"
                json_id, pgn_id, _ = _create_source_store(path)
                target_id = json_id if damage != "symlink" else pgn_id
                raw_path = _raw_path(path, target_id)
                if damage == "missing":
                    raw_path.unlink()
                elif damage == "tampered":
                    body = raw_path.read_bytes()
                    raw_path.write_bytes(bytes([body[0] ^ 1]) + body[1:])
                elif damage == "symlink":
                    outside = Path(temporary) / "outside.bin"
                    outside.write_bytes(raw_path.read_bytes())
                    raw_path.unlink()
                    raw_path.symlink_to(outside)
                else:
                    with closing(sqlite3.connect(path)) as connection:
                        connection.execute(
                            "DROP TRIGGER source_observations_v2_append_only_update"
                        )
                        connection.execute(
                            "UPDATE source_observations_v2 "
                            "SET raw_content_path = '../outside.bin' "
                            "WHERE acquisition_id = ?",
                            (target_id,),
                        )
                        connection.commit()
                with self.assertRaisesRegex(
                    PerformanceTrustError, "integrity verification"
                ):
                    read_validated_performance_games(
                        path, username=USERNAME, acquisition_id=json_id
                    )

    def test_explicit_bundle_lineage_handles_pgn_correction_without_silent_choice(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, first_pgn_id, first_bundle_id = _create_source_store(path)
            corrected_json_id, corrected_pgn_id, corrected_bundle_id = (
                _create_corrected_pgn_bundle(path)
            )
            self.assertEqual(json_id, corrected_json_id)
            self.assertNotEqual(first_pgn_id, corrected_pgn_id)
            self.assertNotEqual(first_bundle_id, corrected_bundle_id)
            with self.assertRaisesRegex(PerformanceTrustError, "source selector"):
                read_validated_performance_games(
                    path, username=USERNAME, acquisition_id=json_id
                )
            with self.assertRaisesRegex(PerformanceTrustError, "source selector"):
                read_validated_performance_games(
                    path,
                    username=USERNAME,
                    acquisition_id=json_id,
                    source_selector=PerformanceSourceSelector(
                        bundle_id=first_bundle_id,
                        pgn_acquisition_id=corrected_pgn_id,
                    ),
                )
            original = read_validated_performance_games(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                source_selector=PerformanceSourceSelector(bundle_id=first_bundle_id),
            )
            corrected = read_validated_performance_games(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                source_selector=PerformanceSourceSelector(
                    pgn_acquisition_id=corrected_pgn_id
                ),
            )
            self.assertEqual({first_bundle_id}, {game.bundle_id for game in original})
            self.assertEqual(
                {corrected_bundle_id}, {game.bundle_id for game in corrected}
            )

            engine = _FakeEngine()
            recorded = datetime(2025, 2, 3, tzinfo=timezone.utc)
            first_result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                source_selector=PerformanceSourceSelector(bundle_id=first_bundle_id),
                engine=engine,
                clock=lambda: recorded,
                max_games=2,
            )
            corrected_result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                source_selector=PerformanceSourceSelector(
                    bundle_id=corrected_bundle_id,
                    pgn_acquisition_id=corrected_pgn_id,
                ),
                engine=engine,
                clock=lambda: recorded,
                max_games=2,
            )
            self.assertEqual(2, first_result.analysed_game_count)
            self.assertEqual(2, corrected_result.analysed_game_count)
            overall = read_performance_status(
                path, config_id=engine.contract.config_id, acquisition_id=json_id
            )
            exact = PerformanceDatasetSelection(bundle_ids=(corrected_bundle_id,))
            corrected_status = read_performance_status(
                path, config_id=engine.contract.config_id, selection=exact
            )
            with self.assertRaisesRegex(LedgerConflictError, "bounded row limit"):
                read_performance_status(
                    path,
                    config_id=engine.contract.config_id,
                    selection=PerformanceDatasetSelection(
                        json_acquisition_ids=(json_id,), max_rows=1
                    ),
                )
            with self.assertRaises(LedgerNotFoundError):
                read_performance_status(
                    path,
                    config_id=engine.contract.config_id,
                    selection=PerformanceDatasetSelection(
                        bundle_ids=("missing-bundle",)
                    ),
                )
            with self.assertRaisesRegex(LedgerConflictError, "duplicate"):
                read_chronological_player_performance(
                    path, config_id=engine.contract.config_id, username=USERNAME
                )
            rows = read_chronological_player_performance(
                path,
                config_id=engine.contract.config_id,
                username=USERNAME,
                selection=exact,
            )
            provenance = read_performance_dataset_provenance(
                path, config_id=engine.contract.config_id, selection=exact
            )
        self.assertEqual(4, overall["completion_versions"])
        self.assertEqual(2, overall["distinct_logical_games"])
        self.assertEqual(2, corrected_status["completion_versions"])
        self.assertEqual(2, corrected_status["distinct_logical_games"])
        self.assertEqual(2, len(rows))
        self.assertEqual({corrected_bundle_id}, {row.bundle_id for row in rows})
        self.assertEqual({corrected_pgn_id}, {row.pgn_acquisition_id for row in rows})
        self.assertEqual(1, len(provenance))
        self.assertEqual(corrected_result.run_id, provenance[0].run_id)
        self.assertEqual(corrected_bundle_id, provenance[0].bundle_id)
        self.assertEqual(json_id, provenance[0].json_acquisition_id)
        self.assertEqual(corrected_pgn_id, provenance[0].pgn_acquisition_id)
        self.assertEqual(2, provenance[0].analysed_game_count)
        self.assertEqual(2, provenance[0].strict_bundle_item_count)
        self.assertEqual("Stockfish Fake", provenance[0].engine_name)
        self.assertEqual("Test authors", provenance[0].engine_author)
        self.assertEqual(PERFORMANCE_ADAPTER_VERSION, provenance[0].source_adapter_version)
        self.assertEqual("a" * 64, provenance[0].engine_binary_sha256)
        self.assertEqual("/tests/stockfish-fake", provenance[0].engine_resolved_path)
        self.assertEqual(1, provenance[0].threads)
        self.assertEqual((25_000, 100_000, 250_000), provenance[0].wdl_loss_thresholds)
        self.assertEqual(
            750_000, provenance[0].winning_expectation_millionths
        )
        self.assertEqual(
            provenance[0].config_id,
            _reconstruct_reader_contract(provenance[0]).config_id,
        )
        self.assertEqual(
            datetime(2025, 2, 2, tzinfo=timezone.utc),
            provenance[0].pgn_source_retrieved_at_utc,
        )
        self.assertEqual(recorded, provenance[0].analysis_recorded_at_utc)

    def test_normal_multi_month_dataset_remains_chronological(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            january_json, _, january_bundle = _create_source_store(path)
            february_json_body, february_pgn_body = _february_bodies()
            february_retrieved = datetime(2025, 3, 1, tzinfo=timezone.utc)
            february_json, _, february_bundle = _create_source_store(
                path,
                json_body=february_json_body,
                pgn_body=february_pgn_body,
                year=2025,
                month=2,
                retrieved_at_utc=february_retrieved,
            )
            engine = _FakeEngine()
            run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=january_json,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=2,
            )
            run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=february_json,
                engine=engine,
                clock=lambda: february_retrieved,
                max_games=2,
            )
            selection = PerformanceDatasetSelection(
                bundle_ids=(january_bundle, february_bundle)
            )
            rows = read_chronological_player_performance(
                path,
                config_id=engine.contract.config_id,
                username=USERNAME,
                selection=selection,
            )
            provenance = read_performance_dataset_provenance(
                path,
                config_id=engine.contract.config_id,
                selection=selection,
            )
        self.assertEqual(4, len(rows))
        self.assertEqual(
            sorted(row.start_time_utc for row in rows),
            [row.start_time_utc for row in rows],
        )
        self.assertEqual({january_bundle, february_bundle}, {row.bundle_id for row in rows})
        self.assertEqual(2, len(provenance))

    def test_adapter_rejects_unpaired_wrong_player_and_invalid_chronology(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            unpaired = Path(temporary) / "unpaired.sqlite3"
            json_id, _, _ = _create_source_store(unpaired, pair=False)
            with self.assertRaises(PerformanceTrustError):
                read_validated_performance_games(
                    unpaired, username=USERNAME, acquisition_id=json_id
                )

            trusted = Path(temporary) / "trusted.sqlite3"
            trusted_id, _, _ = _create_source_store(trusted)
            with self.assertRaises(PerformanceTrustError):
                read_validated_performance_games(
                    trusted, username="someone-else", acquisition_id=trusted_id
                )

            payload = json.loads(MONTH_JSON.read_text())
            payload["games"][0]["pgn"] = payload["games"][0]["pgn"].replace(
                '[UTCTime "00:00:00"]', '[UTCTime "00:20:00"]'
            )
            bad_json = json.dumps(payload, separators=(",", ":")).encode()
            bad_pgn = MONTH_PGN.read_text().replace(
                '[UTCTime "00:00:00"]', '[UTCTime "00:20:00"]', 1
            ).encode()
            chronology = Path(temporary) / "chronology.sqlite3"
            chronology_id, _, _ = _create_source_store(
                chronology, json_body=bad_json, pgn_body=bad_pgn
            )
            with self.assertRaisesRegex(PerformanceEvidenceError, "start must precede"):
                read_validated_performance_games(
                    chronology, username=USERNAME, acquisition_id=chronology_id
                )

    def test_wdl_expected_score_math_thresholds_and_missed_mate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            game = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id, max_games=1
            )[0]
        engine = _FakeEngine()
        positions = engine.analyse_complete_game(game.uci_game)
        result = derive_performance_game(
            game,
            positions,
            thresholds=engine.contract.wdl_loss_thresholds,
            winning_expectation_millionths=(
                engine.contract.winning_expectation_millionths
            ),
        )
        first = result.transitions[0]
        self.assertEqual(900_000, first.expected_before_millionths)
        self.assertEqual(500_000, first.expected_after_millionths)
        self.assertEqual(400_000, first.wdl_loss_millionths)
        self.assertTrue(first.missed_winning_advantage)
        self.assertTrue(first.missed_forced_mate)
        white = result.player_summaries[0]
        self.assertEqual(2, white.move_count)
        self.assertEqual(400_000, white.max_wdl_loss_millionths)
        self.assertEqual(400_000, white.p90_wdl_loss_millionths)
        self.assertEqual((1, 1, 1), white.wdl_loss_threshold_counts)
        self.assertEqual(1, white.missed_forced_mates)

    def test_aggregate_position_cap_rejects_before_any_engine_work(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            template = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id, max_games=1
            )[0]
        games = tuple(
            replace(
                template,
                source_game_id=f"oversized-{index}",
                canonical_game_url=f"https://example.test/oversized/{index}",
                uci_game=UciGame(
                    match_id=f"oversized-{index}",
                    white_competitor_id=template.uci_game.white_competitor_id,
                    black_competitor_id=template.uci_game.black_competitor_id,
                    moves=("a2a3",) * 700,
                ),
            )
            for index in range(8)
        )
        self.assertGreater(
            sum(len(game.uci_game.moves) + 1 for game in games),
            MAX_PERFORMANCE_BATCH_POSITIONS,
        )
        engine = _FakeEngine()
        with self.assertRaisesRegex(PerformanceEvidenceError, "position-work cap"):
            analyse_performance_games(
                games,
                engine,
                requested_game_offset=0,
                requested_max_games=8,
            )
        self.assertEqual([], engine.calls)

    def test_reported_nodes_above_request_are_preserved_as_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            engine = _FakeEngine(node_overage=5)
            result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            with closing(sqlite3.connect(path)) as connection:
                reported = {
                    int(row[0])
                    for row in connection.execute(
                        "SELECT nodes FROM performance_positions_v1 WHERE run_id = ?",
                        (result.run_id,),
                    )
                }
        self.assertEqual({1_005}, reported)

    def test_complete_engine_reentry_and_failed_contract_close_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "quit.log"
            script = textwrap.dedent(
                f"""\
                #!/usr/bin/env python3
                from pathlib import Path
                import sys
                marker = Path({str(marker)!r})
                for raw in sys.stdin:
                    command = raw.strip()
                    if command == "uci":
                        print("id name Stockfish Fake", flush=True)
                        print("id author Test", flush=True)
                        print("option name Threads type spin default 1 min 1 max 1", flush=True)
                        print("option name Hash type spin default 16 min 1 max 32", flush=True)
                        print("option name Clear Hash type button", flush=True)
                        print("option name UCI_ShowWDL type check default false", flush=True)
                        print("uciok", flush=True)
                    elif command == "isready":
                        print("readyok", flush=True)
                    elif command == "quit":
                        with marker.open("a", encoding="utf-8") as output:
                            output.write("quit\\n")
                        break
                """
            )
            binary = root / "fake-stockfish"
            binary.write_text(script, encoding="utf-8")
            binary.chmod(0o700)
            config = StockfishConfig(
                binary, node_limit=1_000, hash_mebibytes=1, timeout_seconds=5
            )

            wrapper = CompleteStockfishPerformanceEngine(config)
            wrapper.__enter__()
            with self.assertRaisesRegex(StockfishProtocolError, "entered twice"):
                wrapper.__enter__()
            wrapper.__exit__(None, None, None)

            invalid = CompleteStockfishPerformanceEngine(
                config, wdl_loss_thresholds=(100, 100)
            )
            with self.assertRaisesRegex(PerformanceEvidenceError, "unique increasing"):
                invalid.__enter__()
            invalid.__exit__(None, None, None)
            quit_events = marker.read_text().splitlines()
        self.assertEqual(["quit", "quit"], quit_events)

    def test_record_rederives_and_rejects_forged_derived_evidence_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            games = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id, max_games=1
            )
            analysis = analyse_performance_games(
                games,
                _FakeEngine(),
                requested_game_offset=0,
                requested_max_games=1,
            )
            item = analysis.games[0]
            forged_summary = replace(
                item.player_summaries[0], player_username="forged-player"
            )
            summary_analysis = replace(
                analysis,
                games=(
                    PerformanceGameAnalysis(
                        game=item.game,
                        positions=item.positions,
                        transitions=item.transitions,
                        player_summaries=(forged_summary, item.player_summaries[1]),
                    ),
                ),
            )
            first_transition = item.transitions[0]
            forged_transition = replace(
                first_transition,
                expected_before_millionths=(
                    first_transition.expected_before_millionths - 1_000
                ),
                wdl_loss_millionths=first_transition.wdl_loss_millionths - 1_000,
            )
            transition_analysis = replace(
                analysis,
                games=(
                    PerformanceGameAnalysis(
                        game=item.game,
                        positions=item.positions,
                        transitions=(forged_transition, *item.transitions[1:]),
                        player_summaries=item.player_summaries,
                    ),
                ),
            )
            store = PerformanceEvidenceStore(path)
            for forged in (summary_analysis, transition_analysis):
                with self.assertRaisesRegex(
                    PerformanceEvidenceError, "deterministic derivations"
                ):
                    store.record(forged, recorded_at_utc=RETRIEVED)
            with closing(sqlite3.connect(path)) as connection:
                counts = tuple(
                    connection.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0]
                    for table in (
                        "performance_analysis_runs_v1",
                        "performance_games_v1",
                        "performance_completed_games_v1",
                    )
                )
        self.assertEqual((0, 0, 0), counts)

    def test_record_cannot_predate_exact_source_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            games = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id, max_games=1
            )
            analysis = analyse_performance_games(
                games,
                _FakeEngine(),
                requested_game_offset=0,
                requested_max_games=1,
            )
            store = PerformanceEvidenceStore(path)
            with self.assertRaisesRegex(PerformanceEvidenceError, "source retrieval"):
                store.record(
                    analysis,
                    recorded_at_utc=datetime(2025, 1, 3, tzinfo=timezone.utc),
                )
            with closing(sqlite3.connect(path)) as connection:
                runs = connection.execute(
                    "SELECT COUNT(*) FROM performance_analysis_runs_v1"
                ).fetchone()[0]
                completions = connection.execute(
                    "SELECT COUNT(*) FROM performance_completed_games_v1"
                ).fetchone()[0]
        self.assertEqual((0, 0), (runs, completions))

    def test_existing_v1_schema_remains_append_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            PerformanceEvidenceStore(path)
            with closing(sqlite3.connect(path)) as connection:
                columns = {
                    str(row[1])
                    for row in connection.execute(
                        "PRAGMA table_info(performance_games_v1)"
                    )
                }
            self.assertIn("ratings_available_at_utc", columns)
            self.assertNotIn("json_source_retrieved_at_utc", columns)
            result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=_FakeEngine(),
                clock=lambda: RETRIEVED,
                max_games=1,
            )
        self.assertEqual(1, result.analysed_game_count)

    def test_additive_migration_atomic_record_idempotency_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            with closing(sqlite3.connect(path)) as connection:
                source_count = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_month_json_games_v2"
                ).fetchone()[0]
                source_rows = tuple(
                    connection.execute(
                        "SELECT * FROM chesscom_month_json_games_v2 "
                        "ORDER BY acquisition_id, parser_version, source_game_id"
                    ).fetchall()
                )
            before = _snapshot(path)
            self.assertEqual(
                {
                    "migration_present": False,
                    "runs": 0,
                    "completion_versions": 0,
                    "distinct_logical_games": 0,
                    "positions": 0,
                    "transitions": 0,
                },
                read_performance_status(path),
            )
            self.assertEqual(before, _snapshot(path))
            plan = plan_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine_contract=_contract(),
                max_games=1,
            )
            self.assertEqual(1, len(plan.pending_games))
            self.assertEqual(before, _snapshot(path))

            engine = _FakeEngine()
            first = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            self.assertEqual(1, first.analysed_game_count)
            self.assertEqual(1, len(engine.calls))
            self.assertEqual(5, first.inserted_positions)
            self.assertEqual(4, first.inserted_transitions)
            self.assertEqual(2, first.inserted_player_summaries)
            after_first = _snapshot(path)

            replay = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: datetime(2025, 2, 2, tzinfo=timezone.utc),
                max_games=1,
            )
            self.assertEqual(0, replay.analysed_game_count)
            self.assertEqual(1, replay.already_completed_count)
            self.assertEqual(1, len(engine.calls))
            self.assertEqual(after_first, _snapshot(path))

            second = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                game_offset=1,
                max_games=1,
            )
            self.assertEqual(1, second.analysed_game_count)
            self.assertEqual(2, len(engine.calls))
            status = read_performance_status(
                path, config_id=engine.contract.config_id, acquisition_id=json_id
            )
            self.assertEqual(2, status["completion_versions"])
            self.assertEqual(2, status["distinct_logical_games"])
            self.assertEqual(2, status["runs"])
            self.assertEqual(13, status["positions"])
            self.assertEqual(11, status["transitions"])

            changed = _FakeEngine(_contract(node_limit=2_000))
            changed_result = run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=changed,
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            self.assertEqual(1, changed_result.analysed_game_count)
            self.assertNotEqual(first.config_id, changed_result.config_id)
            with closing(sqlite3.connect(path)) as connection:
                self.assertEqual(
                    source_count,
                    connection.execute(
                        "SELECT COUNT(*) FROM chesscom_month_json_games_v2"
                    ).fetchone()[0],
                )
                self.assertEqual(
                    source_rows,
                    tuple(
                        connection.execute(
                            "SELECT * FROM chesscom_month_json_games_v2 "
                            "ORDER BY acquisition_id, parser_version, source_game_id"
                        ).fetchall()
                    ),
                )
                self.assertEqual(
                    (PERFORMANCE_MIGRATION_ID,),
                    connection.execute(
                        "SELECT migration_id FROM schema_migrations WHERE migration_id = ?",
                        (PERFORMANCE_MIGRATION_ID,),
                    ).fetchone(),
                )
                self.assertEqual(
                    "ok", connection.execute("PRAGMA integrity_check").fetchone()[0]
                )
                self.assertEqual([], connection.execute("PRAGMA foreign_key_check").fetchall())

    def test_low_level_exact_replay_is_idempotent_with_new_record_time(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            games = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id, max_games=1
            )
            engine = _FakeEngine()
            analysis = analyse_performance_games(
                games,
                engine,
                requested_game_offset=0,
                requested_max_games=1,
            )
            store = PerformanceEvidenceStore(path)
            run_id, inserted = store.record(
                analysis, recorded_at_utc=RETRIEVED
            )
            replay_id, replay = store.record(
                analysis,
                recorded_at_utc=datetime(2025, 2, 2, tzinfo=timezone.utc),
            )
        self.assertEqual(run_id, replay_id)
        self.assertTrue(inserted["run"])
        self.assertEqual(0, replay["run"])
        self.assertEqual(0, replay["games"])
        self.assertEqual(0, replay["positions"])
        self.assertEqual(0, replay["transitions"])
        self.assertEqual(0, replay["summaries"])
        self.assertEqual(0, replay["completions"])

    def test_chronological_reader_marks_features_and_ratings_postgame(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            engine = _FakeEngine()
            run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=2,
            )
            rows = read_chronological_player_performance(
                path, config_id=engine.contract.config_id, username=USERNAME.upper()
            )
            status = read_performance_status(
                path, config_id=engine.contract.config_id
            )
        self.assertEqual(2, len(rows))
        self.assertEqual(1, status["runs"])
        self.assertEqual(2, status["completion_versions"])
        self.assertEqual(2, status["distinct_logical_games"])
        self.assertEqual(13, status["positions"])
        self.assertEqual(11, status["transitions"])
        self.assertLess(rows[0].start_time_utc, rows[1].start_time_utc)
        self.assertEqual(RETRIEVED, rows[0].features_available_at_utc)
        self.assertEqual(
            rows[0].end_time_utc,
            rows[0].retrospective_features_eligible_at_utc,
        )
        self.assertEqual(
            rows[0].end_time_utc, rows[0].ratings_observed_for_game_at_utc
        )
        self.assertEqual(RETRIEVED, rows[0].json_source_retrieved_at_utc)
        self.assertEqual(RETRIEVED, rows[0].pgn_source_retrieved_at_utc)
        self.assertEqual(RETRIEVED, rows[0].analysis_recorded_at_utc)
        self.assertEqual(2, rows[0].strict_bundle_item_count)
        self.assertEqual(3200, rows[0].player_rating_postgame_observed)
        self.assertEqual(3100, rows[0].opponent_rating_postgame_observed)
        self.assertEqual("loss", rows[0].player_outcome)
        self.assertEqual(PERFORMANCE_ADAPTER_VERSION, rows[0].source_adapter_version)
        self.assertEqual("Stockfish Fake", rows[0].engine_name)
        self.assertEqual("Test authors", rows[0].engine_author)
        self.assertEqual("/tests/stockfish-fake", rows[0].engine_resolved_path)
        self.assertEqual(1, rows[0].threads)
        self.assertEqual((25_000, 100_000, 250_000), rows[0].wdl_loss_thresholds)
        self.assertEqual(750_000, rows[0].winning_expectation_millionths)
        self.assertEqual(
            rows[0].config_id, _reconstruct_reader_contract(rows[0]).config_id
        )
        self.assertEqual(3, len(rows[0].wdl_loss_threshold_counts))

    def test_readers_reject_engine_fields_that_do_not_reconstruct_config_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, bundle_id = _create_source_store(path)
            engine = _FakeEngine()
            run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER performance_engine_configs_v1_append_only_update"
                )
                connection.execute(
                    "UPDATE performance_engine_configs_v1 "
                    "SET engine_name = 'Stockfish Forged' WHERE config_id = ?",
                    (engine.contract.config_id,),
                )
                connection.commit()
            selection = PerformanceDatasetSelection(bundle_ids=(bundle_id,))
            with self.assertRaisesRegex(LedgerConflictError, "config identity"):
                read_chronological_player_performance(
                    path,
                    config_id=engine.contract.config_id,
                    username=USERNAME,
                    selection=selection,
                )
            with self.assertRaisesRegex(LedgerConflictError, "config identity"):
                read_performance_dataset_provenance(
                    path,
                    config_id=engine.contract.config_id,
                    selection=selection,
                )

    def test_store_rejects_forged_bundle_linkage_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            games = read_validated_performance_games(
                path, username=USERNAME, acquisition_id=json_id, max_games=1
            )
            forged = replace(games[0], bundle_id="forged-bundle")
            engine = _FakeEngine()
            analysis = analyse_performance_games(
                (forged,),
                engine,
                requested_game_offset=0,
                requested_max_games=1,
            )
            store = PerformanceEvidenceStore(path)
            with self.assertRaises(PerformanceEvidenceError):
                store.record(analysis, recorded_at_utc=RETRIEVED)
            with closing(sqlite3.connect(path)) as connection:
                run_count = connection.execute(
                    "SELECT COUNT(*) FROM performance_analysis_runs_v1"
                ).fetchone()[0]
        self.assertEqual(0, run_count)

    def test_all_performance_tables_are_append_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            json_id, _, _ = _create_source_store(path)
            engine = _FakeEngine()
            run_performance_batch(
                path,
                username=USERNAME,
                acquisition_id=json_id,
                engine=engine,
                clock=lambda: RETRIEVED,
                max_games=1,
            )
            tables = (
                "performance_engine_configs_v1",
                "performance_analysis_runs_v1",
                "performance_games_v1",
                "performance_positions_v1",
                "performance_move_transitions_v1",
                "performance_player_game_aggregates_v1",
                "performance_completed_games_v1",
            )
            with closing(sqlite3.connect(path)) as connection:
                for table in tables:
                    with self.assertRaises(sqlite3.IntegrityError, msg=table):
                        connection.execute(
                            f"UPDATE {table} SET content_hash = content_hash"
                        )
                    connection.rollback()
                    with self.assertRaises(sqlite3.IntegrityError, msg=table):
                        connection.execute(f"DELETE FROM {table}")
                    connection.rollback()


if __name__ == "__main__":
    unittest.main()
