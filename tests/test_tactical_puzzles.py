from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.chesscom import (
    ChessComCollector,
    ChessComEvidenceStore,
    ChessComHttpResponse,
    ChessComMonthlyPgn,
    ChessComRequest,
)
from probability_lab.canonical import semantic_id
from probability_lab.cli import main
from probability_lab.domain import DomainValidationError
from probability_lab.ledger import LedgerConflictError, ProbabilityLedger
from probability_lab.puzzles import PuzzleStatus, read_puzzle_jsonl
from probability_lab.stockfish import EngineIdentity
from probability_lab.tactical import (
    TacticalCandidate,
    TacticalExtraction,
    TacticalExtractionConfig,
    TacticalStageEvidence,
)
from probability_lab.tactical_evidence import (
    _MIGRATION,
    _MIGRATION_ID,
    TacticalEvidenceStore,
    read_tactical_report,
)
from probability_lab.tactical_pgn import TacticalPgnBatch, parse_tactical_pgn
from probability_lab.tactical_puzzles import read_tactical_puzzle_export


UTC = timezone.utc
T0 = datetime(2026, 8, 15, 20, tzinfo=UTC)
MONTH_PGN = Path(__file__).parent / "fixtures" / "chesscom_month_2025_01.pgn"
MONTH_JSON = Path(__file__).parent / "fixtures" / "chesscom_month_2025_01.json"
ARCHIVE_INDEX = Path(__file__).parent / "fixtures" / "chesscom_archive_index.json"
ENGINE = EngineIdentity(
    name="Stockfish Fixture",
    author="Test",
    binary_sha256="a" * 64,
    resolved_path="/fixture/stockfish",
)


class _SequenceClient:
    def __init__(self, responses: list[ChessComHttpResponse]) -> None:
        self.responses = list(responses)

    def fetch_once(self, request: ChessComRequest, *, attempt: int) -> ChessComHttpResponse:
        response = self.responses.pop(0)
        assert request == response.request
        return replace(response, attempt=attempt)


def _response(request: ChessComRequest, body: bytes) -> ChessComHttpResponse:
    content_type = (
        "application/x-chess-pgn"
        if request.kind.value == "month_pgn"
        else "application/json"
    )
    return ChessComHttpResponse(
        request=request,
        attempt=1,
        status_code=200,
        content_type=content_type,
        content_length=len(body),
        retry_after=None,
        final_url=request.canonical_url,
        body=body,
    )


def _stage(
    run_id: str,
    *,
    best_move: str = "d2d4",
    pv: str = "d2d4 d7d5",
    centipawn_loss: int = 250,
) -> TacticalStageEvidence:
    return TacticalStageEvidence(
        run_id=run_id,
        pre_score_kind="cp",
        pre_centipawns_for_mover=300,
        pre_mate_for_mover=None,
        post_score_kind="cp",
        post_centipawns_for_mover=300 - centipawn_loss,
        post_mate_for_mover=None,
        centipawn_loss=centipawn_loss,
        mate_transition=False,
        ordering_loss=centipawn_loss,
        best_move_uci=best_move,
        pv_uci=pv,
        pre_depth=14,
        post_depth=13,
        pre_nodes=5_000,
        post_nodes=5_000,
    )


def _extraction(
    batch: TacticalPgnBatch,
    *,
    pv: str = "d2d4 d7d5",
    include_rejected: bool = True,
) -> TacticalExtraction:
    cheap_run = "fixture-cheap-run"
    deep_run = "fixture-deep-run"
    candidates = [
        TacticalCandidate(
            candidate_id="fixture-validated-candidate",
            match_id=batch.games[0].match_id,
            ply=1,
            side_to_move="white",
            pre_move_fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            played_move_uci=batch.games[0].moves[0],
            cheap=_stage(cheap_run),
            deep=_stage(deep_run, pv=pv),
            status="validated",
            reason_code="deep_centipawn_loss_threshold_met",
        )
    ]
    if include_rejected and len(batch.games) > 1:
        candidates.append(
            TacticalCandidate(
                candidate_id="fixture-rejected-candidate",
                match_id=batch.games[1].match_id,
                ply=1,
                side_to_move="white",
                pre_move_fen=(
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/"
                    "RNBQKBNR w KQkq - 0 1"
                ),
                played_move_uci=batch.games[1].moves[0],
                cheap=_stage(cheap_run),
                deep=_stage(deep_run, centipawn_loss=10),
                status="rejected",
                reason_code="deep_loss_below_threshold",
            )
        )
    return TacticalExtraction(
        config=TacticalExtractionConfig(
            scan_node_limit=2_000,
            validation_node_limit=5_000,
            scan_minimum_loss_cp=150,
            validation_minimum_loss_cp=200,
            max_candidates=10,
            hash_mebibytes=16,
            timeout_seconds=5,
        ),
        games=batch.games,
        cheap_engine=ENGINE,
        deep_engine=ENGINE,
        cheap_run_id=cheap_run,
        deep_run_id=deep_run,
        shallow_shortlist_count=len(candidates),
        candidates=tuple(candidates),
    )


def _empty_extraction(batch: TacticalPgnBatch) -> TacticalExtraction:
    return TacticalExtraction(
        config=TacticalExtractionConfig(),
        games=batch.games,
        cheap_engine=ENGINE,
        deep_engine=None,
        cheap_run_id="fixture-empty-cheap-run",
        deep_run_id=None,
        shallow_shortlist_count=0,
        candidates=(),
    )


def _validated_chesscom_month(
    path: Path,
) -> tuple[ChessComEvidenceStore, str, str, str]:
    index_request = ChessComRequest.archives("hikaru-fixture")
    json_request = ChessComRequest.month_json("hikaru-fixture", 2025, 1)
    pgn_request = ChessComRequest.month_pgn("hikaru-fixture", 2025, 1)
    store = ChessComEvidenceStore(path)
    result = ChessComCollector(
        _SequenceClient(
            [
                _response(index_request, ARCHIVE_INDEX.read_bytes()),
                _response(json_request, MONTH_JSON.read_bytes()),
                _response(pgn_request, MONTH_PGN.read_bytes()),
            ]
        ),  # type: ignore[arg-type]
        store,
        clock=lambda: T0,
    ).collect_latest_months("hikaru-fixture", month_count=1)
    month = result.months[0]
    assert isinstance(month.pgn.parsed, ChessComMonthlyPgn)
    return (
        store,
        month.pgn.acquisition.acquisition_id,
        month.bundle_id,
        month.pgn.parsed.games[0].source_game_id,
    )


def _tactical_raw_path(store_path: Path, batch: TacticalPgnBatch) -> Path:
    return (
        store_path.parent
        / f"{store_path.name}.tactical-evidence"
        / "raw"
        / "sha256"
        / batch.source_content_sha256[:2]
        / f"{batch.source_content_sha256}.pgn"
    )


def _evidence_file_snapshot(store_path: Path) -> dict[str, bytes]:
    evidence_root = store_path.parent / f"{store_path.name}.tactical-evidence"
    return {
        path.relative_to(evidence_root).as_posix(): path.read_bytes()
        for path in sorted(evidence_root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def _tree_snapshot(root: Path) -> tuple[tuple[str, str, object], ...]:
    snapshot: list[tuple[str, str, object]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            snapshot.append((relative, "symlink", str(path.readlink())))
        elif path.is_file():
            snapshot.append((relative, "file", path.read_bytes()))
        elif path.is_dir():
            snapshot.append((relative, "directory", ""))
        else:
            snapshot.append((relative, "other", ""))
    return tuple(snapshot)


def _insert_future_parser_contamination(path: Path, *, bundle_id: str) -> None:
    """Add same-acquisition rows that the recorded bundle never validated."""

    future_parser = "fixture-future-parser-v99"
    future_game_id = "fixture-future-parser-game"
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        bundle = connection.execute(
            "SELECT * FROM chesscom_month_bundles_v3 WHERE bundle_id = ?",
            (bundle_id,),
        ).fetchone()
        assert bundle is not None
        for acquisition_column, parser_column in (
            ("json_acquisition_id", "json_parser_version"),
            ("pgn_acquisition_id", "pgn_parser_version"),
        ):
            connection.execute(
                """
                INSERT INTO chesscom_parsed_observations_v2(
                    acquisition_id, parser_version, response_kind, username,
                    year, month, item_count, parsed_at_utc
                )
                SELECT acquisition_id, ?, response_kind, username, year, month,
                       item_count, parsed_at_utc
                FROM chesscom_parsed_observations_v2
                WHERE acquisition_id = ? AND parser_version = ?
                """,
                (
                    future_parser,
                    bundle[acquisition_column],
                    bundle[parser_column],
                ),
            )
        connection.execute(
            """
            INSERT INTO chesscom_month_pgn_games_v2(
                acquisition_id, parser_version, source_game_id, username,
                year, month, canonical_game_url, white_username,
                black_username, pgn_result, pgn_text, moves_text,
                normalized_hash
            )
            SELECT acquisition_id, ?, ?, username, year, month,
                   canonical_game_url, white_username, black_username,
                   pgn_result, pgn_text, moves_text, 'future-pgn-normalized'
            FROM chesscom_month_pgn_games_v2
            WHERE acquisition_id = ? AND parser_version = ?
            ORDER BY source_game_id LIMIT 1
            """,
            (
                future_parser,
                future_game_id,
                bundle["pgn_acquisition_id"],
                bundle["pgn_parser_version"],
            ),
        )
        connection.execute(
            """
            INSERT INTO chesscom_month_json_games_v2(
                acquisition_id, parser_version, source_game_id, username,
                year, month, canonical_game_url, source_uuid, end_time_utc,
                rated, rules, time_class, time_control, white_username,
                white_rating, white_result, black_username, black_rating,
                black_result, pgn_result, pgn_text, moves_text, normalized_hash
            )
            SELECT acquisition_id, ?, ?, username, year, month,
                   canonical_game_url, source_uuid, end_time_utc, rated,
                   rules, time_class, time_control, white_username,
                   white_rating, white_result, black_username, black_rating,
                   black_result, pgn_result, pgn_text, moves_text,
                   'future-json-normalized'
            FROM chesscom_month_json_games_v2
            WHERE acquisition_id = ? AND parser_version = ?
            ORDER BY source_game_id LIMIT 1
            """,
            (
                future_parser,
                future_game_id,
                bundle["json_acquisition_id"],
                bundle["json_parser_version"],
            ),
        )
        connection.commit()


class TacticalPuzzleBridgeTests(unittest.TestCase):
    def test_exact_chesscom_acquisition_and_game_url_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path = root / "lab.sqlite3"
            _, acquisition_id, bundle_id, source_game_id = _validated_chesscom_month(
                store_path
            )
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id=acquisition_id,
                resolved_path="/fixture/chesscom-month.pgn",
                max_games=10,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch, _extraction(batch), preserved_at_utc=T0 + timedelta(hours=1)
            )
            _insert_future_parser_contamination(store_path, bundle_id=bundle_id)
            before = store_path.read_bytes()
            evidence_before = _evidence_file_snapshot(store_path)
            exported = read_tactical_puzzle_export(store_path, run_id=recorded.run_id)
            after = store_path.read_bytes()
            evidence_after = _evidence_file_snapshot(store_path)

            self.assertEqual(before, after)
            self.assertEqual(evidence_before, evidence_after)
            self.assertEqual(
                "validated_chesscom_month_bundle", exported.provenance_mode
            )
            self.assertEqual(1, len(exported.records))
            puzzle = exported.records[0]
            self.assertIs(PuzzleStatus.ENGINE_VALIDATED, puzzle.status)
            self.assertEqual(acquisition_id, puzzle.source_game.acquisition_id)
            self.assertEqual(
                hashlib.sha256(MONTH_PGN.read_bytes()).hexdigest(),
                puzzle.source_game.acquisition_sha256,
            )
            self.assertEqual(T0, puzzle.source_game.acquired_at_utc)
            self.assertEqual("chesscom", puzzle.source_game.provider)
            self.assertNotEqual(batch.games[0].match_id, puzzle.source_game.game_id)
            self.assertEqual(source_game_id, puzzle.source_game.game_id)
            self.assertEqual(
                bundle_id, puzzle.source_game.metadata["chesscom_bundle_id"]
            )
            self.assertEqual(
                bundle_id, puzzle.source_game.metadata["chesscom_bundle_ids"]
            )
            self.assertEqual(
                "chesscom-json-pgn-pair-v2",
                puzzle.source_game.metadata["chesscom_bundle_assessor_version"],
            )
            self.assertEqual(
                "chesscom-standard-normalized-mainline-pair-v1",
                puzzle.source_game.metadata[
                    "chesscom_bundle_trust_contract_version"
                ],
            )
            self.assertEqual(0, puzzle.source_game.source_ply)
            self.assertEqual(
                "https://www.chess.com/game/live/100000001",
                puzzle.source_game.source_url,
            )
            self.assertEqual(("d2d4", "d7d5"), puzzle.solution_uci)
            self.assertEqual((), puzzle.themes)
            self.assertEqual({}, dict(puzzle.theme_evidence))
            assert puzzle.engine_evidence is not None
            self.assertEqual("fixture-deep-run", puzzle.engine_evidence.run_id)
            self.assertEqual("a" * 64, puzzle.engine_evidence.engine_binary_sha256)
            self.assertEqual(0, puzzle.engine_evidence.source_position_index)
            self.assertEqual(
                "5000", puzzle.engine_evidence.analysis_parameters["node_limit"]
            )
            self.assertEqual(
                "1", puzzle.engine_evidence.analysis_parameters["threads"]
            )
            self.assertEqual(
                "d2d4 d7d5",
                puzzle.engine_evidence.analysis_parameters["deep_pv_uci"],
            )
            self.assertEqual(
                "deep_centipawn_loss_threshold_met",
                puzzle.validation_evidence[0].details["reason_code"],
            )
            self.assertEqual(250.0, puzzle.difficulty_features["deep_centipawn_loss"])

    def test_bare_chesscom_host_canonicalizes_through_full_trust_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store_path = Path(temporary) / "lab.sqlite3"
            bare_json = MONTH_JSON.read_bytes().replace(
                b"https://www.chess.com/game/", b"https://chess.com/game/"
            )
            bare_pgn = MONTH_PGN.read_bytes().replace(
                b"https://www.chess.com/game/", b"https://chess.com/game/"
            )
            index_request = ChessComRequest.archives("hikaru-fixture")
            json_request = ChessComRequest.month_json("hikaru-fixture", 2025, 1)
            pgn_request = ChessComRequest.month_pgn("hikaru-fixture", 2025, 1)
            store = ChessComEvidenceStore(store_path)
            result = ChessComCollector(
                _SequenceClient(
                    [
                        _response(index_request, ARCHIVE_INDEX.read_bytes()),
                        _response(json_request, bare_json),
                        _response(pgn_request, bare_pgn),
                    ]
                ),  # type: ignore[arg-type]
                store,
                clock=lambda: T0,
            ).collect_latest_months("hikaru-fixture", month_count=1)
            month = result.months[0]
            batch = parse_tactical_pgn(
                bare_pgn,
                source_id=month.pgn.acquisition.acquisition_id,
                resolved_path="/fixture/bare-host-month.pgn",
                max_games=10,
            )
            self.assertEqual(
                "https://www.chess.com/game/live/100000001",
                batch.link_claims[0].claimed_url,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch, _extraction(batch), preserved_at_utc=T0
            )
            puzzle = read_tactical_puzzle_export(
                store_path, run_id=recorded.run_id
            ).records[0]

        self.assertEqual("chesscom", puzzle.source_game.provider)
        self.assertEqual(
            "https://www.chess.com/game/live/100000001",
            puzzle.source_game.source_url,
        )

    def test_reobserved_json_can_share_one_pgn_when_all_bundles_agree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store_path = Path(temporary) / "lab.sqlite3"
            json_request = ChessComRequest.month_json("hikaru-fixture", 2025, 1)
            pgn_request = ChessComRequest.month_pgn("hikaru-fixture", 2025, 1)
            store = ChessComEvidenceStore(store_path)
            first_collector = ChessComCollector(
                _SequenceClient(
                    [
                        _response(json_request, MONTH_JSON.read_bytes()),
                        _response(pgn_request, MONTH_PGN.read_bytes()),
                    ]
                ),  # type: ignore[arg-type]
                store,
                clock=lambda: T0,
            )
            first_json = first_collector.collect(json_request)
            pgn = first_collector.collect(pgn_request)
            first_bundle = store.record_month_bundle(
                first_json, pgn, assessed_at_utc=T0
            )
            second_json = ChessComCollector(
                _SequenceClient(
                    [_response(json_request, b"\n" + MONTH_JSON.read_bytes())]
                ),  # type: ignore[arg-type]
                store,
                clock=lambda: T0 + timedelta(minutes=1),
            ).collect(json_request)
            second_bundle = store.record_month_bundle(
                second_json,
                pgn,
                assessed_at_utc=T0 + timedelta(minutes=1),
            )
            self.assertNotEqual(
                first_json.acquisition.acquisition_id,
                second_json.acquisition.acquisition_id,
            )
            self.assertNotEqual(first_bundle, second_bundle)
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id=pgn.acquisition.acquisition_id,
                resolved_path="/fixture/reobserved-month.pgn",
                max_games=10,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch, _extraction(batch), preserved_at_utc=T0
            )
            puzzle = read_tactical_puzzle_export(
                store_path, run_id=recorded.run_id
            ).records[0]
            with closing(sqlite3.connect(store_path)) as connection:
                bundle_count = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_month_bundles_v3 "
                    "WHERE pgn_acquisition_id = ?",
                    (pgn.acquisition.acquisition_id,),
                ).fetchone()[0]
                validated_count = connection.execute(
                    "SELECT COUNT(DISTINCT bundle_id) "
                    "FROM chesscom_month_bundle_assessments_v3 "
                    "WHERE disposition = 'validated' "
                    "AND assessor_version = 'chesscom-json-pgn-pair-v2'"
                ).fetchone()[0]

        bundle_ids = tuple(sorted((first_bundle, second_bundle)))
        self.assertEqual(2, bundle_count)
        self.assertEqual(2, validated_count)
        self.assertEqual(
            ",".join(bundle_ids),
            puzzle.source_game.metadata["chesscom_bundle_ids"],
        )
        self.assertNotIn("chesscom_bundle_id", puzzle.source_game.metadata)
        self.assertEqual(
            "https://www.chess.com/game/live/100000001",
            puzzle.source_game.source_url,
        )

    def test_legacy_v2_bundle_cannot_authorize_puzzle_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store_path = Path(temporary) / "lab.sqlite3"
            _, acquisition_id, _, _ = _validated_chesscom_month(store_path)
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id=acquisition_id,
                resolved_path="/fixture/legacy-v2-month.pgn",
                max_games=1,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch,
                _extraction(batch, include_rejected=False),
                preserved_at_utc=T0,
            )
            with closing(sqlite3.connect(store_path)) as connection:
                legacy_validated = connection.execute(
                    "SELECT COUNT(*) FROM chesscom_month_bundle_assessments_v2 "
                    "WHERE disposition = 'validated'"
                ).fetchone()[0]
                connection.execute("DROP TABLE chesscom_month_bundle_assessments_v3")
                connection.execute("DROP TABLE chesscom_month_bundle_games_v3")
                connection.execute("DROP TABLE chesscom_month_bundles_v3")
                connection.commit()
            before = store_path.read_bytes()

            with self.assertRaisesRegex(DomainValidationError, "month bundle"):
                read_tactical_puzzle_export(store_path, run_id=recorded.run_id)

            self.assertGreater(legacy_validated, 0)
            self.assertEqual(before, store_path.read_bytes())

    def test_strict_bundle_contract_is_rechecked_for_each_game(self) -> None:
        cases = {
            "changed_contract": "month bundle",
            "nonstandard_variant": "map exactly once",
        }
        for scenario, expected_error in cases.items():
            with (
                self.subTest(scenario=scenario),
                tempfile.TemporaryDirectory() as temporary,
            ):
                store_path = Path(temporary) / "lab.sqlite3"
                _, acquisition_id, bundle_id, _ = _validated_chesscom_month(
                    store_path
                )
                batch = parse_tactical_pgn(
                    MONTH_PGN.read_bytes(),
                    source_id=acquisition_id,
                    resolved_path=f"/fixture/{scenario}.pgn",
                    max_games=1,
                )
                recorded = TacticalEvidenceStore(store_path).record(
                    batch,
                    _extraction(batch, include_rejected=False),
                    preserved_at_utc=T0,
                )
                with closing(sqlite3.connect(store_path)) as connection:
                    if scenario == "changed_contract":
                        connection.execute(
                            "DROP TRIGGER chesscom_bundles_v3_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_bundles_v3 "
                            "SET trust_contract_version = 'fixture-unsupported' "
                            "WHERE bundle_id = ?",
                            (bundle_id,),
                        )
                    else:
                        connection.execute(
                            "DROP TRIGGER chesscom_bundle_games_v3_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_bundle_games_v3 "
                            "SET pgn_variant_semantics = 'nonstandard' "
                            "WHERE bundle_id = ?",
                            (bundle_id,),
                        )
                    connection.commit()
                before = store_path.read_bytes()

                with self.assertRaisesRegex(DomainValidationError, expected_error):
                    read_tactical_puzzle_export(
                        store_path, run_id=recorded.run_id
                    )

                self.assertEqual(before, store_path.read_bytes())

    def test_local_source_reuses_first_preservation_time(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "lab.sqlite3"
            _validated_chesscom_month(path)
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id="local-month-copy",
                resolved_path="/fixture/local-month.pgn",
                max_games=10,
            )
            store = TacticalEvidenceStore(path)
            extraction = _extraction(batch)
            first = store.record(batch, extraction, preserved_at_utc=T0)
            repeated = store.record(
                batch, extraction, preserved_at_utc=T0 + timedelta(days=1)
            )
            report = read_tactical_report(path, run_id=first.run_id)
            exported = read_tactical_puzzle_export(path, run_id=first.run_id)

            self.assertEqual(first.run_id, repeated.run_id)
            self.assertFalse(repeated.inserted_source)
            self.assertTrue(first.inserted_source_preservation)
            self.assertFalse(repeated.inserted_source_preservation)
            self.assertEqual("2026-08-15T20:00:00Z", report["source"]["preserved_at_utc"])
            self.assertEqual("recorded", report["source"]["preservation_status"])
            self.assertEqual(
                "content_addressed_local_tactical_pgn", exported.provenance_mode
            )
            puzzle = exported.records[0]
            self.assertEqual("local_tactical_pgn", puzzle.source_game.provider)
            self.assertEqual(T0, puzzle.source_game.acquired_at_utc)
            self.assertEqual(first.run_id, exported.run_id)
            self.assertEqual(exported.source_record_id, puzzle.source_game.acquisition_id)
            self.assertIsNone(puzzle.source_game.source_url)

    def test_export_fails_closed_on_untrusted_raw_pgn_storage(self) -> None:
        for scenario in (
            "missing",
            "tampered",
            "symlink_escape",
            "recorded_path_escape",
        ):
            with (
                self.subTest(scenario=scenario),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                store_path = root / "lab.sqlite3"
                batch = parse_tactical_pgn(
                    MONTH_PGN.read_bytes(),
                    source_id=f"integrity-{scenario}",
                    resolved_path=f"/fixture/integrity-{scenario}.pgn",
                    max_games=1,
                )
                recorded = TacticalEvidenceStore(store_path).record(
                    batch,
                    _extraction(batch, include_rejected=False),
                    preserved_at_utc=T0,
                )
                raw_path = _tactical_raw_path(store_path, batch)
                original = raw_path.read_bytes()
                if scenario == "missing":
                    raw_path.unlink()
                elif scenario == "tampered":
                    changed = bytearray(original)
                    changed[0] ^= 1
                    raw_path.write_bytes(changed)
                elif scenario == "symlink_escape":
                    escaped = root / "outside-exact-source.pgn"
                    escaped.write_bytes(original)
                    raw_path.unlink()
                    raw_path.symlink_to(escaped)
                else:
                    with closing(sqlite3.connect(store_path)) as connection:
                        connection.execute(
                            "DROP TRIGGER tactical_pgn_sources_append_only_update"
                        )
                        connection.execute(
                            "UPDATE tactical_pgn_sources "
                            "SET raw_content_path = '../outside-exact-source.pgn'"
                        )
                        connection.commit()
                before = _tree_snapshot(root)

                with self.assertRaisesRegex(
                    DomainValidationError,
                    "raw evidence failed integrity verification",
                ):
                    read_tactical_puzzle_export(
                        store_path, run_id=recorded.run_id
                    )

                self.assertEqual(before, _tree_snapshot(root))

    def test_exact_old_tactical_schema_requires_replay_before_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seed_path = root / "seed.sqlite3"
            old_path = root / "old-6d2a583.sqlite3"
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id="old-local-month",
                resolved_path="/fixture/old-local-month.pgn",
                max_games=10,
            )
            self.assertEqual(len(batch.games), len(batch.link_claims))
            v1_games = tuple(
                replace(
                    game,
                    match_id=semantic_id(
                        "chesscom-game-v1",
                        {"canonical_game_url": claim.claimed_url},
                    ),
                )
                for game, claim in zip(batch.games, batch.link_claims, strict=True)
            )
            v1_batch = replace(batch, games=v1_games, link_claims=())
            extraction = _extraction(v1_batch)
            seed = TacticalEvidenceStore(seed_path).record(
                v1_batch, extraction, preserved_at_utc=T0
            )
            with closing(sqlite3.connect(seed_path)) as connection:
                connection.row_factory = sqlite3.Row
                seed_source = connection.execute(
                    "SELECT * FROM tactical_pgn_sources"
                ).fetchone()
            assert seed_source is not None
            source_values = {
                column: seed_source[column]
                for column in seed_source.keys()
                if column != "content_hash"
            }
            source_values["parser_version"] = "strict-tactical-pgn-v1"
            source_content_hash = semantic_id("row-v1", source_values)
            with ProbabilityLedger(old_path):
                pass
            with closing(sqlite3.connect(old_path)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                self.assertEqual(
                    "82644112ce601c43e55a343a0b2712da09dcee45d7dce0dcce0bdeebfde319e4",
                    hashlib.sha256(_MIGRATION.encode("utf-8")).hexdigest(),
                )
                connection.executescript(_MIGRATION)
                connection.execute(
                    "INSERT INTO schema_migrations(migration_id) VALUES (?)",
                    (_MIGRATION_ID,),
                )
                source_columns = (*source_values.keys(), "content_hash")
                connection.execute(
                    f"INSERT INTO tactical_pgn_sources "
                    f"({', '.join(source_columns)}) VALUES "
                    f"({', '.join('?' for _ in source_columns)})",
                    (*source_values.values(), source_content_hash),
                )
                connection.execute("ATTACH DATABASE ? AS seed", (str(seed_path),))
                for table in ("tactical_extraction_runs", "tactical_candidates"):
                    connection.execute(
                        f"INSERT INTO {table} SELECT * FROM seed.{table}"
                    )
                connection.commit()
                columns = [
                    row[1]
                    for row in connection.execute(
                        "PRAGMA table_info(tactical_pgn_sources)"
                    ).fetchall()
                ]
                preservation_table = connection.execute(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'tactical_source_preservations'"
                ).fetchone()
            old_raw = (
                root
                / f"{old_path.name}.tactical-evidence"
                / source_values["raw_content_path"]
            )
            old_raw.parent.mkdir(parents=True)
            old_raw.write_bytes(MONTH_PGN.read_bytes())
            self.assertEqual(
                [
                    "source_record_id",
                    "source_id",
                    "source_content_sha256",
                    "source_byte_length",
                    "parser_version",
                    "san_converter_version",
                    "raw_content_path",
                    "response_game_count",
                    "content_hash",
                ],
                columns,
            )
            self.assertIsNone(preservation_table)

            upgraded = TacticalEvidenceStore(old_path)
            before_replay = read_tactical_report(old_path, run_id=seed.run_id)
            self.assertIsNone(before_replay["source"]["preserved_at_utc"])
            self.assertEqual(
                "missing_exact_replay_required",
                before_replay["source"]["preservation_status"],
            )
            with self.assertRaisesRegex(
                DomainValidationError, "preservation provenance is missing"
            ):
                read_tactical_puzzle_export(old_path, run_id=seed.run_id)

            old_raw.write_bytes(b"not-the-recorded-source")
            with self.assertRaisesRegex(
                LedgerConflictError, "content-addressed PGN evidence conflicts"
            ):
                upgraded.record_source_preservation(batch, preserved_at_utc=T0)
            old_raw.write_bytes(MONTH_PGN.read_bytes())
            replayed = upgraded.record_source_preservation(
                batch, preserved_at_utc=T0
            )
            repeated = upgraded.record_source_preservation(
                batch, preserved_at_utc=T0 + timedelta(days=1)
            )
            exported = read_tactical_puzzle_export(old_path, run_id=seed.run_id)
            after_replay = read_tactical_report(old_path, run_id=seed.run_id)
            with closing(sqlite3.connect(old_path)) as connection:
                source_parser = connection.execute(
                    "SELECT parser_version FROM tactical_pgn_sources"
                ).fetchone()[0]
                run_count = connection.execute(
                    "SELECT COUNT(*) FROM tactical_extraction_runs"
                ).fetchone()[0]
                link_count = connection.execute(
                    "SELECT COUNT(*) FROM tactical_pgn_link_claims"
                ).fetchone()[0]

        self.assertTrue(replayed.inserted)
        self.assertFalse(repeated.inserted)
        self.assertEqual(replayed.preserved_at_utc, repeated.preserved_at_utc)
        self.assertEqual("recorded", after_replay["source"]["preservation_status"])
        self.assertEqual(
            "2026-08-15T20:00:00Z", after_replay["source"]["preserved_at_utc"]
        )
        self.assertEqual(T0, exported.records[0].source_game.acquired_at_utc)
        self.assertEqual("local_tactical_pgn", exported.records[0].source_game.provider)
        self.assertEqual(v1_games[0].match_id, exported.records[0].source_game.game_id)
        self.assertIsNone(exported.records[0].source_game.source_url)
        self.assertEqual("strict-tactical-pgn-v1", source_parser)
        self.assertEqual(1, run_count)
        self.assertEqual(0, link_count)

    def test_unpaired_and_legacy_chesscom_sources_fail_closed(self) -> None:
        request = ChessComRequest.month_pgn("hikaru-fixture", 2025, 1)
        response = _response(request, MONTH_PGN.read_bytes())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unpaired.sqlite3"
            store = ChessComEvidenceStore(path)
            result = ChessComCollector(
                _SequenceClient([response]),  # type: ignore[arg-type]
                store,
                clock=lambda: T0,
            ).collect(request)
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id=result.acquisition.acquisition_id,
                resolved_path="/fixture/unpaired.pgn",
                max_games=1,
            )
            recorded = TacticalEvidenceStore(path).record(
                batch,
                _extraction(batch, include_rejected=False),
                preserved_at_utc=T0,
            )
            with self.assertRaisesRegex(DomainValidationError, "month bundle"):
                read_tactical_puzzle_export(path, run_id=recorded.run_id)

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.sqlite3"
            store = ChessComEvidenceStore(path)
            legacy = store.acquisitions.preserve_source_response(
                response,
                source_kind=request.source_kind,
                retrieved_at_utc=T0,
            )
            for disposition in ("candidate", "validated"):
                store.acquisitions.assess(
                    legacy,
                    disposition=disposition,
                    reason_code=f"fixture_{disposition}",
                    classifier_version="fixture-legacy-v1",
                    detail="synthetic legacy compatibility evidence",
                    assessed_at_utc=T0,
                )
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id=legacy.acquisition_id,
                resolved_path="/fixture/legacy.pgn",
                max_games=1,
            )
            recorded = TacticalEvidenceStore(path).record(
                batch,
                _extraction(batch, include_rejected=False),
                preserved_at_utc=T0,
            )
            with self.assertRaisesRegex(DomainValidationError, "legacy Chess.com"):
                read_tactical_puzzle_export(path, run_id=recorded.run_id)

    def test_cli_is_read_only_by_default_and_writes_atomically_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path = root / "lab.sqlite3"
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id="local-month-copy",
                resolved_path="/fixture/local-month.pgn",
                max_games=10,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch, _extraction(batch), preserved_at_utc=T0
            )
            output_path = root / "puzzles.jsonl"
            database_before = store_path.read_bytes()
            dry_stdout = io.StringIO()
            with redirect_stdout(dry_stdout):
                code = main(
                    [
                        "export-tactical-puzzles",
                        "--store",
                        str(store_path),
                        "--run",
                        recorded.run_id,
                        "--output",
                        str(output_path),
                    ]
                )
            self.assertEqual(0, code)
            self.assertFalse(output_path.exists())
            self.assertEqual(database_before, store_path.read_bytes())
            self.assertEqual("dry-run-read-only", json.loads(dry_stdout.getvalue())["mode"])

            write_stdout = io.StringIO()
            with redirect_stdout(write_stdout):
                code = main(
                    [
                        "export-tactical-puzzles",
                        "--store",
                        str(store_path),
                        "--run",
                        recorded.run_id,
                        "--output",
                        str(output_path),
                        "--write",
                    ]
                )
            self.assertEqual(0, code)
            self.assertEqual(1, len(read_puzzle_jsonl(output_path)))
            self.assertEqual(0o600, output_path.stat().st_mode & 0o777)
            self.assertEqual(database_before, store_path.read_bytes())

            repeated_stderr = io.StringIO()
            with redirect_stderr(repeated_stderr):
                code = main(
                    [
                        "export-tactical-puzzles",
                        "--store",
                        str(store_path),
                        "--run",
                        recorded.run_id,
                        "--output",
                        str(output_path),
                        "--write",
                    ]
                )
            self.assertEqual(2, code)
            self.assertIn("already exists", repeated_stderr.getvalue())

    def test_zero_candidates_is_explicit_and_creates_an_empty_file_only_on_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path = root / "lab.sqlite3"
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id="quiet-local-month",
                resolved_path="/fixture/quiet.pgn",
                max_games=1,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch, _empty_extraction(batch), preserved_at_utc=T0
            )
            output_path = root / "empty.jsonl"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [
                        "export-tactical-puzzles",
                        "--store",
                        str(store_path),
                        "--run",
                        recorded.run_id,
                        "--output",
                        str(output_path),
                    ]
                )
            payload = json.loads(stdout.getvalue())
            self.assertEqual(0, code)
            self.assertEqual(0, payload["candidate_count"])
            self.assertIn("output would be empty", payload["message"])
            self.assertFalse(output_path.exists())

            with redirect_stdout(io.StringIO()):
                code = main(
                    [
                        "export-tactical-puzzles",
                        "--store",
                        str(store_path),
                        "--run",
                        recorded.run_id,
                        "--output",
                        str(output_path),
                        "--write",
                    ]
                )
            self.assertEqual(0, code)
            self.assertEqual(b"", output_path.read_bytes())

    def test_inconsistent_deep_pv_fails_closed_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store_path = root / "lab.sqlite3"
            batch = parse_tactical_pgn(
                MONTH_PGN.read_bytes(),
                source_id="broken-pv",
                resolved_path="/fixture/broken.pgn",
                max_games=1,
            )
            recorded = TacticalEvidenceStore(store_path).record(
                batch,
                _extraction(batch, pv="e2e4 e7e5", include_rejected=False),
                preserved_at_utc=T0,
            )
            with self.assertRaisesRegex(DomainValidationError, "inconsistent deep PV"):
                read_tactical_puzzle_export(store_path, run_id=recorded.run_id)
            output_path = root / "must-not-exist.jsonl"
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = main(
                    [
                        "export-tactical-puzzles",
                        "--store",
                        str(store_path),
                        "--run",
                        recorded.run_id,
                        "--output",
                        str(output_path),
                        "--write",
                    ]
                )
            self.assertEqual(2, code)
            self.assertIn("inconsistent deep PV", stderr.getvalue())
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
