from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import tempfile
import unittest

from probability_lab.backtest import ChronologicalBacktester
from probability_lab.domain import WdlProbabilities
from probability_lab.ledger import (
    LedgerConflictError,
    LedgerNotFoundError,
    ProbabilityLedger,
    assert_integrity,
    read_forecast_ledger_rows,
    read_forecasts,
)
from probability_lab.model import DavidsonEloModel
from probability_lab.pgn import parse_pgn, parse_pgn_file


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_games.pgn"


def _result():
    observations = parse_pgn_file(FIXTURE, source_id="fixture-v1")
    return ChronologicalBacktester(DavidsonEloModel()).run(observations)


class LedgerTests(unittest.TestCase):
    def test_record_and_identical_replay_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                self.assertEqual(ledger.record_backtest(_result()), 3)
                first_counts = ledger.counts()
                self.assertEqual(ledger.record_backtest(_result()), 0)
                self.assertEqual(ledger.counts(), first_counts)
            self.assertEqual(len(read_forecasts(store)), 3)
            assert_integrity(store)

    def test_conflicting_replay_fails_closed_and_is_atomic(self) -> None:
        text = FIXTURE.read_text(encoding="utf-8")
        changed = text.replace('[Result "1-0"]', '[Result "0-1"]', 1)
        changed_result = ChronologicalBacktester(DavidsonEloModel()).run(
            parse_pgn(changed, source_id="fixture-v1")
        )
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                ledger.record_backtest(_result())
                before = ledger.counts()
                with self.assertRaises(LedgerConflictError):
                    ledger.record_backtest(changed_result)
                self.assertEqual(ledger.counts(), before)

    def test_conflicting_forecast_for_same_match_and_model_fails_closed(self) -> None:
        original = _result()
        first = original.records[0]
        conflicting_forecast = replace(
            first.forecast,
            forecast_id="forecast-v1:deliberate-conflict",
            probabilities=WdlProbabilities(0.5, 0.25, 0.25),
        )
        conflicting = replace(
            original,
            records=(replace(first, forecast=conflicting_forecast), *original.records[1:]),
        )
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                ledger.record_backtest(original)
                before = ledger.counts()
                with self.assertRaisesRegex(LedgerConflictError, "existing match and model"):
                    ledger.record_backtest(conflicting)
                self.assertEqual(ledger.counts(), before)

    def test_tables_enforce_append_only_updates_and_deletes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                ledger.record_backtest(_result())
            with closing(sqlite3.connect(store)) as connection:
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute(
                        "UPDATE forecasts SET probability_draw = probability_draw"
                    )
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    connection.execute("DELETE FROM outcomes")

    def test_database_enforces_forecast_snapshot_relationship(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                ledger.record_backtest(_result())
            with closing(sqlite3.connect(store)) as connection:
                source = connection.execute("SELECT * FROM forecasts LIMIT 1").fetchone()
                assert source is not None
                with self.assertRaisesRegex(sqlite3.IntegrityError, "evidence snapshot"):
                    connection.execute(
                        """
                        INSERT INTO forecasts(
                            forecast_id, match_id, model_id, snapshot_id, as_of_utc,
                            event_start_utc, probability_side_a, probability_draw,
                            probability_side_b, model_parameters_json, content_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "forecast-v1:invalid",
                            source[1],
                            "model:wrong",
                            source[3],
                            source[4],
                            source[5],
                            source[6],
                            source[7],
                            source[8],
                            source[9],
                            "row-v1:invalid",
                        ),
                    )

    def test_reopening_applies_no_destructive_migration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                ledger.record_backtest(_result())
                before = ledger.counts()
            with ProbabilityLedger(store) as reopened:
                self.assertEqual(reopened.counts(), before)
                migrations = reopened._connection.execute(  # type: ignore[attr-defined]
                    "SELECT COUNT(*) FROM schema_migrations"
                ).fetchone()[0]
                self.assertEqual(migrations, 1)

    def test_forecast_ledger_exposes_exact_inputs_and_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "lab.sqlite3"
            with ProbabilityLedger(store) as ledger:
                ledger.record_backtest(_result())
            rows = read_forecast_ledger_rows(store)
            self.assertEqual(rows[0]["side_a"]["rating"], 1500.0)
            self.assertIn("draw_parameter", rows[0]["model_parameters"])
            self.assertEqual(
                rows[0]["features"]["rating_source"],
                "prior_resolved_matches_or_model_initial_rating",
            )

    def test_read_only_lookup_does_not_create_missing_store(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = Path(temporary) / "missing" / "lab.sqlite3"
            with self.assertRaises(LedgerNotFoundError):
                read_forecasts(store)
            self.assertFalse(store.exists())
            self.assertFalse(store.parent.exists())


if __name__ == "__main__":
    unittest.main()
