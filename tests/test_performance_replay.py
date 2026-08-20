from __future__ import annotations

from contextlib import closing
import itertools
from pathlib import Path
import sqlite3
import tempfile
import unittest

from analysis_integration_support import (
    create_legal_performance_run,
    tree_snapshot,
)
from probability_lab.ledger import LedgerNotFoundError
from probability_lab.performance_replay import (
    PerformanceReplayBounds,
    PerformanceReplayError,
    performance_analysis_digest,
    read_persisted_performance_runs,
)
from test_performance_evidence import _raw_path


class PerformanceReplayTests(unittest.TestCase):
    def test_exact_round_trip_is_read_only_down_to_bytes_and_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            run_id, engine = create_legal_performance_run(path)
            before = tree_snapshot(root)
            runs = read_persisted_performance_runs(path, run_ids=(run_id,))
            after = tree_snapshot(root)

        self.assertEqual(before, after)
        self.assertEqual(1, len(runs))
        reconstructed = runs[0]
        self.assertEqual(run_id, reconstructed.run_id)
        self.assertEqual(engine.contract, reconstructed.engine)
        self.assertEqual(1, len(reconstructed.games))
        self.assertEqual(reconstructed.games, reconstructed.batch.games)
        self.assertTrue(
            performance_analysis_digest(reconstructed.games[0]).startswith(
                "performance-game-snapshot-v1:"
            )
        )

    def test_exact_selection_and_global_max_plus_one_bounds_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path, max_games=2)
            with self.assertRaisesRegex(PerformanceReplayError, "games exceed"):
                read_persisted_performance_runs(
                    path,
                    run_ids=(run_id,),
                    bounds=PerformanceReplayBounds(max_games=1),
                )
            missing = "performance-analysis-run-v1:" + "f" * 64
            with self.assertRaises(LedgerNotFoundError):
                read_persisted_performance_runs(path, run_ids=(missing,))

    def test_row_hash_tamper_is_rejected_before_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER performance_positions_v1_append_only_update"
                )
                connection.execute(
                    "UPDATE performance_positions_v1 SET pv_uci = 'h2h3' "
                    "WHERE run_id = ? AND position_index = 0",
                    (run_id,),
                )
                connection.commit()
            with self.assertRaisesRegex(PerformanceReplayError, "content hash"):
                read_persisted_performance_runs(path, run_ids=(run_id,))

    def test_reader_never_creates_a_missing_database(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "absent.sqlite3"
            run_id = "performance-analysis-run-v1:" + "a" * 64
            with self.assertRaises(LedgerNotFoundError):
                read_persisted_performance_runs(path, run_ids=(run_id,))
            self.assertFalse(path.exists())

    def test_raw_source_corruption_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            with closing(sqlite3.connect(path)) as connection:
                acquisition_id = str(
                    connection.execute(
                        "SELECT json_acquisition_id FROM performance_analysis_runs_v1 "
                        "WHERE run_id = ?",
                        (run_id,),
                    ).fetchone()[0]
                )
            raw_path = _raw_path(path, acquisition_id)
            raw = raw_path.read_bytes()
            raw_path.write_bytes(bytes((raw[0] ^ 1,)) + raw[1:])
            with self.assertRaisesRegex(PerformanceReplayError, "strict v3"):
                read_persisted_performance_runs(path, run_ids=(run_id,))

    def test_posthoc_blocked_source_assessment_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            with closing(sqlite3.connect(path)) as connection:
                acquisition_id = str(
                    connection.execute(
                        "SELECT json_acquisition_id FROM performance_analysis_runs_v1 "
                        "WHERE run_id = ?",
                        (run_id,),
                    ).fetchone()[0]
                )
                connection.execute(
                    "DROP TRIGGER source_observation_v2_terminal_trust_conflict"
                )
                connection.execute(
                    "INSERT INTO source_observation_assessments_v2 "
                    "(acquisition_id, disposition, reason_code, classifier_version, "
                    "detail, assessed_at_utc) VALUES (?, 'blocked', 'review-block', "
                    "'review-v1', '', '2025-02-02T00:00:00Z')",
                    (acquisition_id,),
                )
                connection.commit()
            with self.assertRaisesRegex(PerformanceReplayError, "strict v3"):
                read_persisted_performance_runs(path, run_ids=(run_id,))

    def test_raw_bytes_rederive_every_normalized_source_contract(self) -> None:
        mutations = (
            "observation_metadata",
            "normalized_hash",
            "normalized_row",
            "bundle_game_hash",
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "lab.sqlite3"
                run_id, _ = create_legal_performance_run(path)
                with closing(sqlite3.connect(path)) as connection:
                    source = connection.execute(
                        "SELECT json_acquisition_id, bundle_id "
                        "FROM performance_analysis_runs_v1 WHERE run_id = ?",
                        (run_id,),
                    ).fetchone()
                    assert source is not None
                    acquisition_id, bundle_id = map(str, source)
                    if mutation == "observation_metadata":
                        connection.execute(
                            "DROP TRIGGER source_observations_v2_append_only_update"
                        )
                        connection.execute(
                            "UPDATE source_observations_v2 "
                            "SET canonical_url = canonical_url || '/changed' "
                            "WHERE acquisition_id = ?",
                            (acquisition_id,),
                        )
                    elif mutation == "normalized_hash":
                        connection.execute(
                            "DROP TRIGGER chesscom_json_games_v2_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_json_games_v2 "
                            "SET normalized_hash = ? WHERE acquisition_id = ?",
                            ("0" * 64, acquisition_id),
                        )
                    elif mutation == "normalized_row":
                        connection.execute(
                            "DROP TRIGGER chesscom_json_games_v2_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_json_games_v2 "
                            "SET white_rating = white_rating + 1 "
                            "WHERE acquisition_id = ?",
                            (acquisition_id,),
                        )
                    else:
                        connection.execute(
                            "DROP TRIGGER chesscom_bundle_games_v3_append_only_update"
                        )
                        connection.execute(
                            "UPDATE chesscom_month_bundle_games_v3 "
                            "SET json_mainline_hash = ? WHERE bundle_id = ?",
                            ("0" * 64, bundle_id),
                        )
                    connection.commit()
                with self.assertRaisesRegex(
                    PerformanceReplayError, "source trust|source slice"
                ):
                    read_persisted_performance_runs(path, run_ids=(run_id,))

    def test_exact_nonzero_offset_slice_and_changed_source_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(
                path, game_offset=1, max_games=1
            )
            exact = read_persisted_performance_runs(path, run_ids=(run_id,))[0]
            self.assertEqual(1, exact.requested_game_offset)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "DROP TRIGGER chesscom_json_games_v2_append_only_update"
                )
                first_id = str(
                    connection.execute(
                        "SELECT source_game_id FROM chesscom_month_json_games_v2 "
                        "ORDER BY end_time_utc, source_game_id LIMIT 1"
                    ).fetchone()[0]
                )
                connection.execute(
                    "UPDATE chesscom_month_json_games_v2 "
                    "SET end_time_utc = '2025-01-31T23:59:59Z' "
                    "WHERE source_game_id = ?",
                    (first_id,),
                )
                connection.commit()
            with self.assertRaisesRegex(
                PerformanceReplayError, "chronolog|overlap|source slice"
            ):
                read_persisted_performance_runs(path, run_ids=(run_id,))

    def test_missing_completion_and_oversize_cell_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            completion_path = Path(directory) / "completion.sqlite3"
            run_id, _ = create_legal_performance_run(completion_path)
            with closing(sqlite3.connect(completion_path)) as connection:
                connection.execute(
                    "DROP TRIGGER performance_completed_games_v1_append_only_delete"
                )
                connection.execute(
                    "DELETE FROM performance_completed_games_v1 WHERE run_id = ?",
                    (run_id,),
                )
                connection.commit()
            with self.assertRaisesRegex(PerformanceReplayError, "completion"):
                read_persisted_performance_runs(
                    completion_path, run_ids=(run_id,)
                )

            cell_path = Path(directory) / "cell.sqlite3"
            cell_run_id, _ = create_legal_performance_run(cell_path)
            with closing(sqlite3.connect(cell_path)) as connection:
                connection.execute(
                    "DROP TRIGGER performance_games_v1_append_only_update"
                )
                connection.execute(
                    "UPDATE performance_games_v1 SET moves_json = ? WHERE run_id = ?",
                    ("x" * (64 * 1024 + 1), cell_run_id),
                )
                connection.commit()
            with self.assertRaisesRegex(PerformanceReplayError, "cell-size"):
                read_persisted_performance_runs(
                    cell_path, run_ids=(cell_run_id,)
                )

    def test_infinite_run_id_iterable_and_database_symlink_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "lab.sqlite3"
            run_id, _ = create_legal_performance_run(path)
            with self.assertRaisesRegex(PerformanceReplayError, "1-64"):
                read_persisted_performance_runs(
                    path, run_ids=itertools.repeat(run_id)
                )
            alias = root / "alias.sqlite3"
            alias.symlink_to(path)
            with self.assertRaisesRegex(PerformanceReplayError, "regular file"):
                read_persisted_performance_runs(alias, run_ids=(run_id,))


if __name__ == "__main__":
    unittest.main()
