from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from chess_analysis_engine import (
    AnalysisOptions,
    AnalysisStore,
    GameAnalysis,
    acquire_chesscom_archive,
    analyze_pgn_file,
    run_incremental_chesscom,
)
from chess_analysis_engine.acquisition import _plan_or_create_mode_0600_file
from chess_analysis_engine.engine import _validated_stockfish_path
from chess_analysis_engine.incremental import (
    ChessComIncrementalError,
    _PreparedMonth,
    _pin_database,
)
from chess_analysis_engine.models import LEGACY_SCHEMA_VERSION
from chess_analysis_engine.repair import repair_corpus


CONTACT = "private-contact@example.com"
SEED_PGN = """[Event "Seed"]
[Site "Local"]
[Date "2024.12.01"]
[Round "-"]
[White "SeedA"]
[Black "SeedB"]
[Result "1/2-1/2"]
[UTCDate "2024.12.01"]
[UTCTime "12:00:00"]
[TimeControl "180"]

1. d4 d5 2. c4 e6 1/2-1/2
"""


def _game_pgn(month: int, white: str, black: str, result: str, moves: str) -> str:
    return f"""[Event "Live Chess"]
[Site "Chess.com"]
[Date "2025.{month:02d}.15"]
[Round "-"]
[White "{white}"]
[Black "{black}"]
[Result "{result}"]
[UTCDate "2025.{month:02d}.15"]
[UTCTime "12:00:00"]
[TimeControl "180"]

{moves} {result}
"""


PGN_ONE = _game_pgn(
    1,
    "Caesar",
    "OpponentOne",
    "1-0",
    "1. e4 e5 2. Nf3 Nc6",
)
PGN_TWO = _game_pgn(
    2,
    "OpponentTwo",
    "Caesar",
    "0-1",
    "1. d4 d5 2. c4 e6",
)


def _archive(
    month: int,
    pgn: str,
    *,
    white: str,
    black: str,
    variant: bool = False,
    end_month: int | None = None,
    uuid: str | None = None,
) -> bytes:
    source_month = month if end_month is None else end_month
    games: list[dict[str, object]] = [
        {
            "black": {"username": black},
            "end_time": int(
                datetime(
                    2025,
                    source_month,
                    15,
                    12,
                    5,
                    tzinfo=timezone.utc,
                ).timestamp()
            ),
            "pgn": pgn,
            "rules": "chess",
            "url": f"https://www.chess.com/game/live/{month}0001",
            "uuid": (
                f"synthetic-{month}-{source_month}-{white}-{black}"
                if uuid is None
                else uuid
            ),
            "white": {"username": white},
        }
    ]
    if variant:
        games.append({"rules": "bughouse"})
    return json.dumps(
        {"games": games},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _without_game_fields(raw: bytes, *fields: str) -> bytes:
    value = json.loads(raw)
    for field in fields:
        value["games"][0].pop(field, None)
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


class _FakeResponse:
    def __init__(self, raw: bytes, url: str) -> None:
        self.status = 200
        self._raw = raw
        self._offset = 0
        self._url = url
        self.headers = Message()
        self.headers["Content-Length"] = str(len(raw))
        self.headers["Content-Type"] = "application/json"

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_: object) -> bool:
        return False

    def geturl(self) -> str:
        return self._url

    def read(self, size: int) -> bytes:
        chunk = self._raw[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


class _FakeEngineContext:
    def __enter__(self) -> object:
        return object()

    def __exit__(self, *_: object) -> bool:
        return False


class IncrementalChessComTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="clean-chess-incremental-test-"
        )
        self.root = Path(self.temporary.name)
        self.archive_root = self.root / "raw"
        self.archive_root.mkdir()
        self.database = self.root / "corpus.sqlite3"
        seed_path = self.root / "seed.pgn"
        seed_path.write_text(SEED_PGN, encoding="utf-8")
        self.store = AnalysisStore(self.database)
        seed = analyze_pgn_file(seed_path, options=AnalysisOptions())[0]
        self.assertEqual(self.store.save(seed), "created")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _run_with_archives(
        self,
        archives: dict[str, bytes],
        *,
        months: tuple[tuple[int, int], ...],
    ):
        calls: list[str] = []

        def urlopen(request: object, timeout: int) -> _FakeResponse:
            del timeout
            url = str(request.full_url)
            key = "/".join(url.rsplit("/", 2)[-2:])
            calls.append(key)
            return _FakeResponse(archives[key], url)

        with patch(
            "chess_analysis_engine.acquisition.urllib.request.urlopen",
            urlopen,
        ):
            report = run_incremental_chesscom(
                self.store,
                player="caesar",
                months=months,
                archive_root=self.archive_root,
                contact_email=CONTACT,
                execute=True,
            )
        return report, calls

    def test_dry_run_orders_months_and_performs_zero_io(self) -> None:
        before_database = self.database.read_bytes()
        with patch(
            "chess_analysis_engine.acquisition.urllib.request.urlopen",
            side_effect=AssertionError("dry run reached the network"),
        ):
            report = run_incremental_chesscom(
                self.store,
                player="Caesar",
                months=((2025, 2), (2025, 1)),
                archive_root=self.archive_root,
                contact_email=CONTACT,
            )

        self.assertEqual(report.status, "planned-with-unmaterialized-inputs")
        self.assertEqual([item.month for item in report.months], [1, 2])
        self.assertEqual(self.database.read_bytes(), before_database)
        self.assertEqual(tuple(self.archive_root.iterdir()), ())

    def test_execute_then_restart_is_exact_and_memory_bounded(self) -> None:
        archives = {
            "2025/01": _archive(
                1,
                PGN_ONE,
                white="Caesar",
                black="OpponentOne",
            ),
            "2025/02": _archive(
                2,
                PGN_TWO,
                white="OpponentTwo",
                black="Caesar",
                variant=True,
            ),
        }
        report, calls = self._run_with_archives(
            archives,
            months=((2025, 2), (2025, 1)),
        )
        self.assertEqual(calls, ["2025/01", "2025/02"])
        self.assertEqual(self.store.count(), 3)
        self.assertEqual(len(self.store.source_availability_records()), 2)
        self.assertEqual(
            report.to_mapping()["totals"]["excluded_variant_game_count_known"],
            1,
        )
        self.assertNotIn("archive_bytes", _PreparedMonth.__slots__)
        self.assertNotIn("parsed_archive", _PreparedMonth.__slots__)
        self.assertNotIn("derived_pgn_bytes", _PreparedMonth.__slots__)
        for month in report.months:
            self.assertIsNotNone(month.final_binding)
            path = Path(month.derived_pgn.path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

        with patch(
            "chess_analysis_engine.acquisition.urllib.request.urlopen",
            side_effect=AssertionError("exact restart reached the network"),
        ):
            restarted = run_incremental_chesscom(
                self.store,
                player="caesar",
                months=((2025, 1), (2025, 2)),
                archive_root=self.archive_root,
                contact_email=CONTACT,
                execute=True,
            )
        self.assertIsNone(restarted.intake)
        self.assertEqual(restarted.skipped_completed_pgn_count, 2)

        before_bounded_plan = self.database.read_bytes()
        with (
            patch(
                "chess_analysis_engine.acquisition.urllib.request.urlopen",
                side_effect=AssertionError("bounded dry run reached the network"),
            ),
            patch(
                "chess_analysis_engine.incremental.MAXIMUM_STANDARD_GAMES_PER_RUN",
                1,
            ),
        ):
            with self.assertRaisesRegex(
                ChessComIncrementalError,
                "aggregate standard-game bound",
            ):
                run_incremental_chesscom(
                    self.store,
                    player="caesar",
                    months=((2025, 1), (2025, 2)),
                    archive_root=self.archive_root,
                    contact_email=CONTACT,
                )
        self.assertEqual(self.database.read_bytes(), before_bounded_plan)

    def test_wrong_player_or_game_end_month_refuses_before_publication(self) -> None:
        cases = (
            (
                3,
                _archive(
                    3,
                    _game_pgn(3, "OtherOne", "OtherTwo", "1-0", "1. e4 e5"),
                    white="OtherOne",
                    black="OtherTwo",
                ),
                "requested player",
            ),
            (
                4,
                _archive(
                    4,
                    _game_pgn(3, "Caesar", "OtherThree", "1-0", "1. d4 d5"),
                    white="Caesar",
                    black="OtherThree",
                    end_month=3,
                ),
                "requested UTC month",
            ),
            (
                5,
                _without_game_fields(
                    _archive(
                        5,
                        _game_pgn(5, "Caesar", "OtherFour", "1-0", "1. c4 e5"),
                        white="Caesar",
                        black="OtherFour",
                    ),
                    "uuid",
                ),
                "stable source UUID",
            ),
        )
        for month, raw, expected_message in cases:
            with self.subTest(month=month):
                before_count = self.store.count()
                key = f"2025/{month:02d}"
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._run_with_archives(
                        {key: raw},
                        months=((2025, month),),
                    )
                self.assertEqual(self.store.count(), before_count)
                stem = self.archive_root / f"caesar-2025-{month:02d}"
                self.assertFalse(Path(f"{stem}.json").exists())
                self.assertFalse(Path(f"{stem}.pgn").exists())

        before_count = self.store.count()
        conflicting_archives = {
            "2025/08": _archive(
                8,
                _game_pgn(8, "Caesar", "SourcePeerA", "1-0", "1. e4 e5"),
                white="Caesar",
                black="SourcePeerA",
                uuid="shared-source-key",
            ),
            "2025/09": _archive(
                9,
                _game_pgn(9, "Caesar", "SourcePeerB", "1-0", "1. d4 d5"),
                white="Caesar",
                black="SourcePeerB",
                uuid="shared-source-key",
            ),
        }
        with self.assertRaisesRegex(
            ChessComIncrementalError,
            "conflict on a source game key",
        ):
            self._run_with_archives(
                conflicting_archives,
                months=((2025, 8), (2025, 9)),
            )
        self.assertEqual(self.store.count(), before_count)
        self.assertEqual(len(self.store.source_availability_records()), 0)

    def test_standalone_acquisition_retains_legacy_pgn_participant_fallback(self) -> None:
        raw = _without_game_fields(
            _archive(
                6,
                _game_pgn(6, "Caesar", "LegacyPeer", "1-0", "1. e4 c5"),
                white="Caesar",
                black="LegacyPeer",
            ),
            "white",
            "black",
        )
        archive = self.archive_root / "legacy-2025-06.json"

        def urlopen(request: object, timeout: int) -> _FakeResponse:
            del timeout
            return _FakeResponse(raw, str(request.full_url))

        with patch(
            "chess_analysis_engine.acquisition.urllib.request.urlopen",
            urlopen,
        ):
            report = acquire_chesscom_archive(
                self.store,
                player="caesar",
                year=2025,
                month=6,
                archive_path=archive,
                contact_email=CONTACT,
                execute=True,
            )
        self.assertEqual(report.status, "created-and-bound")
        self.assertIsNotNone(report.binding)
        self.assertEqual(report.binding.standard_chess_game_count, 1)
        self.assertEqual(report.binding.matched_game_count, 0)

    def test_legacy_engine_refresh_requires_explicit_stockfish(self) -> None:
        raw = _archive(
            7,
            _game_pgn(7, "Caesar", "LegacyEnginePeer", "1-0", "1. e4 e5"),
            white="Caesar",
            black="LegacyEnginePeer",
        )
        self._run_with_archives({"2025/07": raw}, months=((2025, 7),))
        current = next(
            analysis
            for analysis in self.store.analyses()
            if analysis.white == "Caesar" and analysis.black == "LegacyEnginePeer"
        )
        legacy_mapping = current.to_mapping()
        legacy_mapping.update(
            {
                "engine": {"name": "legacy-engine-evidence"},
                "event_time": None,
                "opening_resolution": None,
                "schema": LEGACY_SCHEMA_VERSION,
            }
        )
        self.assertEqual(
            self.store.save(GameAnalysis.from_mapping(legacy_mapping), replace=True),
            "replaced",
        )

        with patch(
            "chess_analysis_engine.acquisition.urllib.request.urlopen",
            side_effect=AssertionError("legacy repair reached the network"),
        ):
            with self.assertRaisesRegex(
                ChessComIncrementalError,
                "explicit Stockfish path",
            ):
                run_incremental_chesscom(
                    self.store,
                    player="caesar",
                    months=((2025, 7),),
                    archive_root=self.archive_root,
                    contact_email=CONTACT,
                    execute=True,
                )

    def test_changed_pgn_is_rejected_after_read_before_database_save(self) -> None:
        source = self.root / "fenced.pgn"
        source.write_text(PGN_ONE, encoding="utf-8")
        original = source.read_bytes()
        expected = (hashlib.sha256(original).hexdigest(), len(original))
        replacement = _game_pgn(
            5,
            "ForeignOne",
            "ForeignTwo",
            "1-0",
            "1. c4 e5 2. Nc3 Nf6",
        )
        from chess_analysis_engine import corpus as corpus_module

        real_reader = corpus_module.read_pgn_file

        def replace_before_read(path: Path):
            path.write_text(replacement, encoding="utf-8")
            return real_reader(path)

        before_count = self.store.count()
        with patch(
            "chess_analysis_engine.corpus.read_pgn_file",
            side_effect=replace_before_read,
        ):
            with self.assertRaisesRegex(ValueError, "changed while it was being read"):
                repair_corpus(
                    (source,),
                    store=self.store,
                    dry_run=False,
                    fail_fast=True,
                    _expected_path_fingerprints={source: expected},
                )
        self.assertEqual(self.store.count(), before_count)

    def test_interrupted_exact_file_publication_never_exposes_partial_final(self) -> None:
        target = self.archive_root / "atomic.bin"
        original_write = os.write
        calls = 0

        def interrupted_write(descriptor: int, raw: object) -> int:
            nonlocal calls
            calls += 1
            if calls == 1:
                return original_write(descriptor, bytes(raw)[:2])
            raise OSError("synthetic interruption")

        with patch("chess_analysis_engine.acquisition.os.write", interrupted_write):
            with self.assertRaisesRegex(OSError, "synthetic interruption"):
                _plan_or_create_mode_0600_file(
                    target,
                    b"complete-bytes",
                    maximum_bytes=100,
                    execute=True,
                )
        self.assertFalse(target.exists())
        self.assertEqual(tuple(self.archive_root.glob(".chess-acq-*.tmp")), ())

        dead_process_id = os.getpid() + 100_000
        while True:
            try:
                os.kill(dead_process_id, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                dead_process_id += 1
            else:
                dead_process_id += 1
        name_digest = hashlib.sha256(target.name.encode("utf-8")).hexdigest()[:16]
        stale = self.archive_root / (
            f".chess-acq-{name_digest}-{dead_process_id}-{'a' * 24}.tmp"
        )
        stale.write_bytes(b"private-staged-bytes")
        stale.chmod(0o600)
        self.assertEqual(
            _plan_or_create_mode_0600_file(
                target,
                b"complete-bytes",
                maximum_bytes=100,
                execute=True,
            ),
            "created",
        )
        self.assertFalse(stale.exists())
        self.assertEqual(target.read_bytes(), b"complete-bytes")

    def test_runner_lock_refuses_a_second_executor_before_network(self) -> None:
        with _pin_database(self.store, exclusive=True):
            with patch(
                "chess_analysis_engine.acquisition.urllib.request.urlopen",
                side_effect=AssertionError("locked run reached the network"),
            ):
                with self.assertRaisesRegex(
                    ChessComIncrementalError,
                    "already holds",
                ):
                    run_incremental_chesscom(
                        self.store,
                        player="caesar",
                        months=((2025, 1),),
                        archive_root=self.archive_root,
                        contact_email=CONTACT,
                        execute=True,
                    )

    def test_runner_database_and_archive_writes_cannot_be_redirected(self) -> None:
        current = self.root / "current"
        alternate = self.root / "alternate"
        saved = self.root / "saved"
        current.mkdir()
        alternate.mkdir()
        current_store = AnalysisStore(current / "corpus.sqlite3")
        alternate_store = AnalysisStore(alternate / "corpus.sqlite3")
        seed = analyze_pgn_file(
            self.root / "seed.pgn",
            options=AnalysisOptions(),
        )[0]
        current_store.save(seed)
        alternate_store.save(seed)
        with alternate_store._connect(write=True) as connection:
            connection.execute("PRAGMA user_version = 77")
        additional_path = self.root / "additional.pgn"
        additional_path.write_text(PGN_ONE, encoding="utf-8")
        additional = analyze_pgn_file(additional_path, options=AnalysisOptions())[0]

        from chess_analysis_engine import storage as storage_module

        real_connect = storage_module.sqlite3.connect

        def connect_during_parent_swap(*args: object, **kwargs: object):
            current.rename(saved)
            alternate.rename(current)
            try:
                return real_connect(*args, **kwargs)
            finally:
                current.rename(alternate)
                saved.rename(current)

        with patch.object(
            storage_module.sqlite3,
            "connect",
            side_effect=connect_during_parent_swap,
        ):
            with _pin_database(current_store, exclusive=False):
                connection = current_store._session_connection
                self.assertIsNotNone(connection)
                self.assertEqual(
                    connection.execute("PRAGMA user_version").fetchone()[0],
                    0,
                )

        entry_replacement_path = current / "entry-replacement.sqlite3"
        entry_replacement_store = AnalysisStore(entry_replacement_path)
        entry_replacement_store.save(seed)
        held_entry_path = current / "held-entry.sqlite3"
        spoof_descriptors: list[int] = []

        def connect_during_database_entry_swap(*args: object, **kwargs: object):
            current_store.path.rename(held_entry_path)
            entry_replacement_path.rename(current_store.path)
            try:
                return real_connect(*args, **kwargs)
            finally:
                current_store.path.rename(entry_replacement_path)
                held_entry_path.rename(current_store.path)
                spoof_descriptors.append(
                    os.open(current_store.path, os.O_RDONLY)
                )

        try:
            with patch.object(
                storage_module.sqlite3,
                "connect",
                side_effect=connect_during_database_entry_swap,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "opened an ambiguous or different file",
                ):
                    with _pin_database(current_store, exclusive=False):
                        self.fail("transient database-entry swap was accepted")
        finally:
            for descriptor in spoof_descriptors:
                os.close(descriptor)
        self.assertEqual(current_store.count(), 1)
        self.assertEqual(entry_replacement_store.count(), 1)

        held_missing_path = current / "held-missing.sqlite3"
        created_during_connect = current / "created-during-connect.sqlite3"

        def connect_during_database_entry_removal(*args: object, **kwargs: object):
            current_store.path.rename(held_missing_path)
            try:
                try:
                    return real_connect(*args, **kwargs)
                finally:
                    if current_store.path.exists():
                        current_store.path.rename(created_during_connect)
            finally:
                held_missing_path.rename(current_store.path)

        with patch.object(
            storage_module.sqlite3,
            "connect",
            side_effect=connect_during_database_entry_removal,
        ):
            with self.assertRaisesRegex(
                ChessComIncrementalError,
                "could not open or use",
            ):
                with _pin_database(current_store, exclusive=True):
                    self.fail("missing database entry was recreated")
        self.assertFalse(created_during_connect.exists())

        release_thread = threading.Event()
        background = threading.Thread(target=release_thread.wait)
        background.start()
        try:
            with self.assertRaisesRegex(
                ChessComIncrementalError,
                "single-threaded",
            ):
                with _pin_database(current_store, exclusive=False):
                    self.fail("multithreaded database guard unexpectedly opened")
        finally:
            release_thread.set()
            background.join()

        with _pin_database(current_store, exclusive=True):
            current.rename(saved)
            alternate.rename(current)
            try:
                with self.assertRaisesRegex(
                    ChessComIncrementalError,
                    "database path changed",
                ):
                    current_store.save(additional)
            finally:
                current.rename(alternate)
                saved.rename(current)

        self.assertEqual(current_store.count(), 1)
        self.assertEqual(alternate_store.count(), 1)

        replacement_path = current / "replacement.sqlite3"
        replacement_store = AnalysisStore(replacement_path)
        replacement_store.save(seed)
        original_path = current / "original.sqlite3"
        with _pin_database(current_store, exclusive=True):
            current_store.path.rename(original_path)
            replacement_path.rename(current_store.path)
            try:
                with self.assertRaises(ChessComIncrementalError) as raised:
                    current_store.save(additional)
                self.assertIn("database path changed", str(raised.exception))
            finally:
                current_store.path.rename(replacement_path)
                original_path.rename(current_store.path)
        self.assertEqual(current_store.count(), 1)
        self.assertEqual(replacement_store.count(), 1)

        archive_current = self.root / "archive-current"
        archive_alternate = self.root / "archive-alternate"
        archive_saved = self.root / "archive-saved"
        archive_current.mkdir()
        archive_alternate.mkdir()
        archive_metadata = archive_current.stat()
        expected_identity = (archive_metadata.st_dev, archive_metadata.st_ino)
        target = archive_current / "protected.bin"
        archive_current.rename(archive_saved)
        archive_alternate.rename(archive_current)
        try:
            with self.assertRaisesRegex(ValueError, "retained root"):
                _plan_or_create_mode_0600_file(
                    target,
                    b"must-not-be-redirected",
                    maximum_bytes=100,
                    execute=True,
                    _expected_parent_identity=expected_identity,
                )
        finally:
            archive_current.rename(archive_alternate)
            archive_saved.rename(archive_current)
        self.assertFalse(target.exists())
        self.assertEqual(tuple(archive_alternate.iterdir()), ())

    def test_stockfish_binary_drift_is_rejected_before_result_can_escape(self) -> None:
        binary = self.root / "stockfish"
        binary.write_bytes(b"pinned-binary")
        binary.chmod(0o700)
        with patch(
            "chess_analysis_engine.engine.chess.engine.SimpleEngine.popen_uci",
            return_value=_FakeEngineContext(),
        ):
            with self.assertRaisesRegex(ValueError, "changed during analysis"):
                with _validated_stockfish_path(binary):
                    binary.write_bytes(b"changed-binary")
                    binary.chmod(0o700)


if __name__ == "__main__":
    unittest.main()
