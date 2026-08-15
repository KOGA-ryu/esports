"""Append-only SQLite authority for evidence, forecasts, and evaluation."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable

from probability_lab.backtest import BacktestResult
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    ProbabilityForecast,
    ResolvedOutcome,
    WdlProbabilities,
    parse_utc_text,
    utc_text,
)
from probability_lab.metrics import EvaluationRecord, evaluate_forecast


_INITIAL_MIGRATION_ID = "2026-08-15-probability-ledger-v1"


class LedgerError(RuntimeError):
    """Base ledger failure."""


class LedgerConflictError(LedgerError):
    """An existing semantic identity was redefined with different content."""


class LedgerNotFoundError(LedgerError):
    """A read-only command was pointed at no database."""


_TABLES = (
    "competitors",
    "match_observations",
    "evidence_inputs",
    "forecasts",
    "outcomes",
    "evaluation_records",
)


def _migration_sql() -> str:
    schema = """
        CREATE TABLE competitors (
            competitor_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            content_hash TEXT NOT NULL
        ) STRICT;

        CREATE TABLE match_observations (
            match_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            event_start_utc TEXT NOT NULL,
            observed_at_utc TEXT NOT NULL,
            side_a_competitor_id TEXT NOT NULL REFERENCES competitors(competitor_id),
            side_b_competitor_id TEXT NOT NULL REFERENCES competitors(competitor_id),
            metadata_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            CHECK (side_a_competitor_id <> side_b_competitor_id),
            CHECK (observed_at_utc >= event_start_utc)
        ) STRICT;

        CREATE TABLE evidence_inputs (
            snapshot_id TEXT PRIMARY KEY,
            match_id TEXT NOT NULL REFERENCES match_observations(match_id),
            model_id TEXT NOT NULL,
            as_of_utc TEXT NOT NULL,
            event_start_utc TEXT NOT NULL,
            side_a_competitor_id TEXT NOT NULL REFERENCES competitors(competitor_id),
            side_b_competitor_id TEXT NOT NULL REFERENCES competitors(competitor_id),
            side_a_rating REAL NOT NULL,
            side_b_rating REAL NOT NULL,
            features_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            CHECK (as_of_utc <= event_start_utc)
        ) STRICT;

        CREATE TABLE forecasts (
            forecast_id TEXT PRIMARY KEY,
            match_id TEXT NOT NULL REFERENCES match_observations(match_id),
            model_id TEXT NOT NULL,
            snapshot_id TEXT NOT NULL REFERENCES evidence_inputs(snapshot_id),
            as_of_utc TEXT NOT NULL,
            event_start_utc TEXT NOT NULL,
            probability_side_a REAL NOT NULL CHECK (probability_side_a >= 0.0),
            probability_draw REAL NOT NULL CHECK (probability_draw >= 0.0),
            probability_side_b REAL NOT NULL CHECK (probability_side_b >= 0.0),
            model_parameters_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            UNIQUE (match_id, model_id),
            CHECK (as_of_utc <= event_start_utc),
            CHECK (abs(probability_side_a + probability_draw + probability_side_b - 1.0) <= 1e-12)
        ) STRICT;

        CREATE TABLE outcomes (
            match_id TEXT PRIMARY KEY REFERENCES match_observations(match_id),
            event_start_utc TEXT NOT NULL,
            observed_at_utc TEXT NOT NULL,
            outcome TEXT NOT NULL CHECK (outcome IN ('side_a_win', 'draw', 'side_b_win')),
            content_hash TEXT NOT NULL,
            CHECK (observed_at_utc >= event_start_utc)
        ) STRICT;

        CREATE TABLE evaluation_records (
            evaluation_id TEXT PRIMARY KEY,
            forecast_id TEXT NOT NULL UNIQUE REFERENCES forecasts(forecast_id),
            match_id TEXT NOT NULL REFERENCES outcomes(match_id),
            outcome TEXT NOT NULL CHECK (outcome IN ('side_a_win', 'draw', 'side_b_win')),
            brier_score REAL NOT NULL CHECK (brier_score >= 0.0 AND brier_score <= 2.0),
            log_loss REAL NOT NULL CHECK (log_loss >= 0.0),
            correct INTEGER NOT NULL CHECK (correct IN (0, 1)),
            content_hash TEXT NOT NULL
        ) STRICT;

        CREATE INDEX forecasts_event_order ON forecasts(event_start_utc, forecast_id);
        CREATE INDEX observations_source_order ON match_observations(source_id, event_start_utc);

        CREATE TRIGGER evidence_inputs_match_observation
        BEFORE INSERT ON evidence_inputs
        WHEN NOT EXISTS (
            SELECT 1 FROM match_observations AS m
            WHERE m.match_id = NEW.match_id
              AND m.event_start_utc = NEW.event_start_utc
              AND m.side_a_competitor_id = NEW.side_a_competitor_id
              AND m.side_b_competitor_id = NEW.side_b_competitor_id
        )
        BEGIN
            SELECT RAISE(ABORT, 'evidence snapshot does not match observation');
        END;

        CREATE TRIGGER forecasts_match_snapshot
        BEFORE INSERT ON forecasts
        WHEN NOT EXISTS (
            SELECT 1 FROM evidence_inputs AS s
            WHERE s.snapshot_id = NEW.snapshot_id
              AND s.match_id = NEW.match_id
              AND s.model_id = NEW.model_id
              AND s.as_of_utc = NEW.as_of_utc
              AND s.event_start_utc = NEW.event_start_utc
        )
        BEGIN
            SELECT RAISE(ABORT, 'forecast does not match evidence snapshot');
        END;

        CREATE TRIGGER outcomes_match_observation
        BEFORE INSERT ON outcomes
        WHEN NOT EXISTS (
            SELECT 1 FROM match_observations AS m
            WHERE m.match_id = NEW.match_id
              AND m.event_start_utc = NEW.event_start_utc
        )
        BEGIN
            SELECT RAISE(ABORT, 'outcome does not match observation');
        END;

        CREATE TRIGGER evaluations_match_forecast_and_outcome
        BEFORE INSERT ON evaluation_records
        WHEN NOT EXISTS (
            SELECT 1 FROM forecasts AS f
            JOIN outcomes AS o ON o.match_id = f.match_id
            WHERE f.forecast_id = NEW.forecast_id
              AND f.match_id = NEW.match_id
              AND o.outcome = NEW.outcome
        )
        BEGIN
            SELECT RAISE(ABORT, 'evaluation does not match forecast and outcome');
        END;
    """
    for table in _TABLES:
        schema += f"""
        CREATE TRIGGER {table}_append_only_update
        BEFORE UPDATE ON {table}
        BEGIN
            SELECT RAISE(ABORT, '{table} is append-only');
        END;
        CREATE TRIGGER {table}_append_only_delete
        BEFORE DELETE ON {table}
        BEGIN
            SELECT RAISE(ABORT, '{table} is append-only');
        END;
        """
    return schema


def _content_hash(values: dict[str, Any]) -> str:
    return semantic_id("row-v1", values)


def _readonly_connection(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


class ProbabilityLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._apply_migrations()

    def __enter__(self) -> "ProbabilityLedger":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def _apply_migrations(self) -> None:
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (migration_id TEXT PRIMARY KEY) STRICT"
        )
        applied = self._connection.execute(
            "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
            (_INITIAL_MIGRATION_ID,),
        ).fetchone()
        if applied is not None:
            return
        script = (
            "BEGIN IMMEDIATE;\n"
            + _migration_sql()
            + "\nINSERT INTO schema_migrations(migration_id) VALUES "
            + f"('{_INITIAL_MIGRATION_ID}');\nCOMMIT;"
        )
        try:
            self._connection.executescript(script)
        except Exception:
            if self._connection.in_transaction:
                self._connection.rollback()
            raise

    @staticmethod
    def _insert_idempotent(
        connection: sqlite3.Connection,
        *,
        table: str,
        key_column: str,
        key_value: str,
        values: dict[str, Any],
    ) -> bool:
        content_hash = _content_hash(values)
        existing = connection.execute(
            f"SELECT content_hash FROM {table} WHERE {key_column} = ?",
            (key_value,),
        ).fetchone()
        if existing is not None:
            if existing["content_hash"] == content_hash:
                return False
            raise LedgerConflictError(f"conflicting redefinition of {table}.{key_value}")
        columns = (*values.keys(), "content_hash")
        placeholders = ", ".join("?" for _ in columns)
        connection.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
            (*values.values(), content_hash),
        )
        return True

    def record_backtest(self, result: BacktestResult) -> int:
        inserted_forecasts = 0
        with self._connection:
            for record in result.records:
                observation = record.observation
                for competitor in (observation.side_a, observation.side_b):
                    self._insert_idempotent(
                        self._connection,
                        table="competitors",
                        key_column="competitor_id",
                        key_value=competitor.competitor_id,
                        values={
                            "competitor_id": competitor.competitor_id,
                            "display_name": competitor.display_name,
                        },
                    )
                self._insert_idempotent(
                    self._connection,
                    table="match_observations",
                    key_column="match_id",
                    key_value=observation.match_id,
                    values={
                        "match_id": observation.match_id,
                        "source_id": observation.source_id,
                        "event_start_utc": utc_text(observation.event_start_utc),
                        "observed_at_utc": utc_text(observation.observed_at_utc),
                        "side_a_competitor_id": observation.side_a.competitor_id,
                        "side_b_competitor_id": observation.side_b.competitor_id,
                        "metadata_json": canonical_json(dict(observation.metadata)),
                    },
                )
                snapshot = record.snapshot
                self._insert_idempotent(
                    self._connection,
                    table="evidence_inputs",
                    key_column="snapshot_id",
                    key_value=snapshot.snapshot_id,
                    values={
                        "snapshot_id": snapshot.snapshot_id,
                        "match_id": snapshot.match_id,
                        "model_id": snapshot.model_id,
                        "as_of_utc": utc_text(snapshot.as_of_utc),
                        "event_start_utc": utc_text(snapshot.event_start_utc),
                        "side_a_competitor_id": snapshot.side_a_competitor_id,
                        "side_b_competitor_id": snapshot.side_b_competitor_id,
                        "side_a_rating": snapshot.side_a_rating,
                        "side_b_rating": snapshot.side_b_rating,
                        "features_json": canonical_json(dict(snapshot.features)),
                    },
                )
                forecast = record.forecast
                existing_semantic_forecast = self._connection.execute(
                    "SELECT forecast_id FROM forecasts WHERE match_id = ? AND model_id = ?",
                    (forecast.match_id, forecast.model_id),
                ).fetchone()
                if (
                    existing_semantic_forecast is not None
                    and existing_semantic_forecast["forecast_id"] != forecast.forecast_id
                ):
                    raise LedgerConflictError(
                        "conflicting forecast for existing match and model identity"
                    )
                if self._insert_idempotent(
                    self._connection,
                    table="forecasts",
                    key_column="forecast_id",
                    key_value=forecast.forecast_id,
                    values={
                        "forecast_id": forecast.forecast_id,
                        "match_id": forecast.match_id,
                        "model_id": forecast.model_id,
                        "snapshot_id": forecast.snapshot_id,
                        "as_of_utc": utc_text(forecast.as_of_utc),
                        "event_start_utc": utc_text(forecast.event_start_utc),
                        "probability_side_a": forecast.probabilities.side_a_win,
                        "probability_draw": forecast.probabilities.draw,
                        "probability_side_b": forecast.probabilities.side_b_win,
                        "model_parameters_json": canonical_json(dict(forecast.model_parameters)),
                    },
                ):
                    inserted_forecasts += 1
                outcome = record.outcome
                self._insert_idempotent(
                    self._connection,
                    table="outcomes",
                    key_column="match_id",
                    key_value=outcome.match_id,
                    values={
                        "match_id": outcome.match_id,
                        "event_start_utc": utc_text(outcome.event_start_utc),
                        "observed_at_utc": utc_text(outcome.observed_at_utc),
                        "outcome": outcome.outcome.value,
                    },
                )
                evaluation = evaluate_forecast(forecast, outcome)
                self._insert_idempotent(
                    self._connection,
                    table="evaluation_records",
                    key_column="evaluation_id",
                    key_value=evaluation.evaluation_id,
                    values={
                        "evaluation_id": evaluation.evaluation_id,
                        "forecast_id": evaluation.forecast_id,
                        "match_id": evaluation.match_id,
                        "outcome": evaluation.outcome.value,
                        "brier_score": evaluation.brier_score,
                        "log_loss": evaluation.log_loss,
                        "correct": int(evaluation.correct),
                    },
                )
        return inserted_forecasts

    def counts(self) -> dict[str, int]:
        return {
            table: int(self._connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in _TABLES
        }


def _forecast_from_row(row: sqlite3.Row) -> ProbabilityForecast:
    return ProbabilityForecast(
        forecast_id=row["forecast_id"],
        match_id=row["match_id"],
        model_id=row["model_id"],
        snapshot_id=row["snapshot_id"],
        as_of_utc=parse_utc_text(row["as_of_utc"], "forecast.as_of_utc"),
        event_start_utc=parse_utc_text(row["event_start_utc"], "forecast.event_start_utc"),
        probabilities=WdlProbabilities(
            side_a_win=row["probability_side_a"],
            draw=row["probability_draw"],
            side_b_win=row["probability_side_b"],
        ),
        model_parameters=json.loads(row["model_parameters_json"]),
    )


def read_forecasts(path: Path) -> tuple[ProbabilityForecast, ...]:
    with closing(_readonly_connection(path)) as connection:
        rows = connection.execute(
            "SELECT * FROM forecasts ORDER BY event_start_utc, forecast_id"
        ).fetchall()
        return tuple(_forecast_from_row(row) for row in rows)


def read_forecasts_and_outcomes(
    path: Path,
) -> tuple[tuple[ProbabilityForecast, ResolvedOutcome], ...]:
    with closing(_readonly_connection(path)) as connection:
        rows = connection.execute(
            """
            SELECT f.*, o.observed_at_utc AS outcome_observed_at_utc,
                   o.event_start_utc AS outcome_event_start_utc, o.outcome
            FROM forecasts AS f
            JOIN outcomes AS o USING (match_id)
            ORDER BY f.event_start_utc, f.forecast_id
            """
        ).fetchall()
        pairs: list[tuple[ProbabilityForecast, ResolvedOutcome]] = []
        for row in rows:
            forecast = _forecast_from_row(row)
            outcome = ResolvedOutcome(
                match_id=row["match_id"],
                event_start_utc=parse_utc_text(
                    row["outcome_event_start_utc"], "outcome.event_start_utc"
                ),
                observed_at_utc=parse_utc_text(
                    row["outcome_observed_at_utc"], "outcome.observed_at_utc"
                ),
                outcome=Outcome(row["outcome"]),
            )
            pairs.append((forecast, outcome))
        return tuple(pairs)


def read_evaluations(path: Path) -> tuple[EvaluationRecord, ...]:
    with closing(_readonly_connection(path)) as connection:
        rows = connection.execute(
            "SELECT * FROM evaluation_records ORDER BY evaluation_id"
        ).fetchall()
        return tuple(
            EvaluationRecord(
                evaluation_id=row["evaluation_id"],
                forecast_id=row["forecast_id"],
                match_id=row["match_id"],
                outcome=Outcome(row["outcome"]),
                brier_score=row["brier_score"],
                log_loss=row["log_loss"],
                correct=bool(row["correct"]),
            )
            for row in rows
        )


def read_forecast_ledger_rows(path: Path) -> tuple[dict[str, Any], ...]:
    with closing(_readonly_connection(path)) as connection:
        rows = connection.execute(
            """
            SELECT f.forecast_id, f.match_id, f.model_id, f.as_of_utc,
                   f.event_start_utc, f.probability_side_a, f.probability_draw,
                   f.probability_side_b, f.model_parameters_json,
                   s.side_a_rating, s.side_b_rating, s.features_json,
                   ca.display_name AS side_a_name, cb.display_name AS side_b_name,
                   o.outcome, o.observed_at_utc
            FROM forecasts AS f
            JOIN evidence_inputs AS s USING (snapshot_id)
            JOIN competitors AS ca ON ca.competitor_id = s.side_a_competitor_id
            JOIN competitors AS cb ON cb.competitor_id = s.side_b_competitor_id
            LEFT JOIN outcomes AS o USING (match_id)
            ORDER BY f.event_start_utc, f.forecast_id
            """
        ).fetchall()
        return tuple(
            {
                "as_of_utc": row["as_of_utc"],
                "event_start_utc": row["event_start_utc"],
                "features": json.loads(row["features_json"]),
                "forecast_id": row["forecast_id"],
                "match_id": row["match_id"],
                "model_id": row["model_id"],
                "model_parameters": json.loads(row["model_parameters_json"]),
                "observed_at_utc": row["observed_at_utc"],
                "outcome": row["outcome"],
                "probabilities": {
                    "draw": row["probability_draw"],
                    "side_a_win": row["probability_side_a"],
                    "side_b_win": row["probability_side_b"],
                },
                "side_a": {"name": row["side_a_name"], "rating": row["side_a_rating"]},
                "side_b": {"name": row["side_b_name"], "rating": row["side_b_rating"]},
            }
            for row in rows
        )


def assert_integrity(path: Path) -> None:
    with closing(_readonly_connection(path)) as connection:
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    if foreign_key_errors or integrity != "ok":
        raise LedgerError("ledger integrity check failed")
