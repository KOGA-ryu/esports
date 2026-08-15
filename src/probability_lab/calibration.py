"""Deterministic train/held-out calibration over chronological forecasts."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import sqlite3
from typing import Iterable

from probability_lab.acquisition import AcquisitionStore, SourceAcquisition
from probability_lab.backtest import (
    BacktestResult,
    ChronologicalBacktester,
    RatingSource,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    MatchObservation,
    require_utc,
    utc_text,
)
from probability_lab.ledger import (
    LedgerConflictError,
    LedgerNotFoundError,
    ProbabilityLedger,
    read_forecasts_and_outcomes,
)
from probability_lab.metrics import MetricReport, summarize_metrics
from probability_lab.model import DavidsonEloConfig, DavidsonEloModel


_MIGRATION_ID = "2026-08-15-calibration-experiments-v1"
_MIGRATION = """
CREATE TABLE calibration_experiments (
    experiment_id TEXT PRIMARY KEY,
    acquisition_id TEXT NOT NULL REFERENCES source_acquisitions(acquisition_id),
    created_at_utc TEXT NOT NULL,
    train_count INTEGER NOT NULL CHECK(train_count >= 1),
    test_count INTEGER NOT NULL CHECK(test_count >= 1),
    first_test_event_utc TEXT NOT NULL,
    train_fraction REAL NOT NULL CHECK(train_fraction > 0.0 AND train_fraction < 1.0),
    grid_json TEXT NOT NULL,
    selected_models_json TEXT NOT NULL,
    content_hash TEXT NOT NULL
) STRICT;

CREATE TABLE calibration_candidates (
    candidate_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES calibration_experiments(experiment_id),
    rating_source TEXT NOT NULL CHECK(
        rating_source IN ('internal_chronological', 'declared_pre_match')
    ),
    model_id TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    train_brier REAL NOT NULL CHECK(train_brier >= 0.0),
    train_log_loss REAL NOT NULL CHECK(train_log_loss >= 0.0),
    train_accuracy REAL NOT NULL CHECK(train_accuracy >= 0.0 AND train_accuracy <= 1.0),
    selected INTEGER NOT NULL CHECK(selected IN (0, 1)),
    content_hash TEXT NOT NULL,
    UNIQUE(experiment_id, rating_source, model_id)
) STRICT;

CREATE UNIQUE INDEX calibration_one_selected_per_rating_source
ON calibration_candidates(experiment_id, rating_source)
WHERE selected = 1;

CREATE TABLE experiment_forecasts (
    experiment_id TEXT NOT NULL REFERENCES calibration_experiments(experiment_id),
    forecast_id TEXT NOT NULL REFERENCES forecasts(forecast_id),
    rating_source TEXT NOT NULL CHECK(
        rating_source IN ('internal_chronological', 'declared_pre_match')
    ),
    partition TEXT NOT NULL CHECK(partition IN ('train', 'test')),
    content_hash TEXT NOT NULL,
    PRIMARY KEY(experiment_id, forecast_id)
) STRICT;

CREATE TRIGGER calibration_experiments_append_only_update
BEFORE UPDATE ON calibration_experiments
BEGIN SELECT RAISE(ABORT, 'calibration experiments are append-only'); END;
CREATE TRIGGER calibration_experiments_append_only_delete
BEFORE DELETE ON calibration_experiments
BEGIN SELECT RAISE(ABORT, 'calibration experiments are append-only'); END;
CREATE TRIGGER calibration_candidates_append_only_update
BEFORE UPDATE ON calibration_candidates
BEGIN SELECT RAISE(ABORT, 'calibration candidates are append-only'); END;
CREATE TRIGGER calibration_candidates_append_only_delete
BEFORE DELETE ON calibration_candidates
BEGIN SELECT RAISE(ABORT, 'calibration candidates are append-only'); END;
CREATE TRIGGER experiment_forecasts_append_only_update
BEFORE UPDATE ON experiment_forecasts
BEGIN SELECT RAISE(ABORT, 'experiment forecasts are append-only'); END;
CREATE TRIGGER experiment_forecasts_append_only_delete
BEFORE DELETE ON experiment_forecasts
BEGIN SELECT RAISE(ABORT, 'experiment forecasts are append-only'); END;

CREATE TRIGGER calibration_experiment_requires_validated_acquisition
BEFORE INSERT ON calibration_experiments
WHEN NOT EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'validated'
) OR EXISTS (
    SELECT 1 FROM source_acquisition_assessments
    WHERE acquisition_id = NEW.acquisition_id AND disposition = 'blocked'
)
BEGIN SELECT RAISE(ABORT, 'calibration requires a validated acquisition'); END;

CREATE TRIGGER experiment_forecast_matches_selected_candidate
BEFORE INSERT ON experiment_forecasts
WHEN NOT EXISTS (
    SELECT 1
    FROM forecasts AS forecast
    JOIN calibration_candidates AS candidate
      ON candidate.experiment_id = NEW.experiment_id
     AND candidate.model_id = forecast.model_id
     AND candidate.rating_source = NEW.rating_source
     AND candidate.selected = 1
    WHERE forecast.forecast_id = NEW.forecast_id
)
BEGIN SELECT RAISE(ABORT, 'experiment forecast does not match selected candidate'); END;
"""


@dataclass(frozen=True, slots=True)
class CandidateCalibration:
    rating_source: RatingSource
    result: BacktestResult
    parameters: dict[str, str]
    train_report: MetricReport
    selected: bool


@dataclass(frozen=True, slots=True)
class CalibrationExperiment:
    experiment_id: str
    acquisition_id: str
    created_at_utc: datetime
    train_fraction: float
    train_count: int
    test_count: int
    first_test_event_utc: datetime
    grid: dict[str, object]
    candidates: tuple[CandidateCalibration, ...]
    selected_results: tuple[tuple[RatingSource, BacktestResult], ...]


def _pairs(result: BacktestResult, start: int, stop: int):
    return tuple(
        (record.forecast, record.outcome) for record in result.records[start:stop]
    )


def _finite_grid(
    values: Iterable[float], field_name: str, *, minimum: float
) -> tuple[float, ...]:
    normalized = tuple(sorted(set(float(value) for value in values)))
    if not normalized or any(
        not math.isfinite(value) or value < minimum for value in normalized
    ):
        raise DomainValidationError(f"{field_name} contains an invalid value")
    return normalized


def calibrate_models(
    observations: Iterable[MatchObservation],
    *,
    acquisition_id: str,
    created_at_utc: datetime,
    train_fraction: float = 0.7,
    draw_parameters: Iterable[float] = (0.2, 0.4, 0.6, 0.8),
    side_a_advantages: Iterable[float] = (0.0, 20.0, 35.0, 50.0),
    initial_rating: float = 1500.0,
    rating_scale: float = 400.0,
    k_factor: float = 20.0,
) -> CalibrationExperiment:
    require_utc(created_at_utc, "created_at_utc")
    if not math.isfinite(train_fraction) or not 0.5 <= train_fraction <= 0.9:
        raise DomainValidationError("train_fraction must be between 0.5 and 0.9")
    ordered = tuple(sorted(observations, key=lambda item: item.event_start_utc))
    if len(ordered) < 6:
        raise DomainValidationError("calibration requires at least six chronological games")
    train_count = int(len(ordered) * train_fraction)
    train_count = min(max(train_count, 3), len(ordered) - 2)
    test_count = len(ordered) - train_count
    draw_grid = _finite_grid(draw_parameters, "draw_parameters", minimum=0.0)
    advantage_grid = _finite_grid(
        side_a_advantages, "side_a_advantages", minimum=-1_000.0
    )
    if any(value > 1_000.0 for value in advantage_grid):
        raise DomainValidationError("side_a_advantages exceeds the safe range")

    raw_candidates: list[
        tuple[RatingSource, BacktestResult, dict[str, str], MetricReport]
    ] = []
    for rating_source, draw_parameter, advantage in itertools.product(
        tuple(RatingSource), draw_grid, advantage_grid
    ):
        model = DavidsonEloModel(
            DavidsonEloConfig(
                initial_rating=initial_rating,
                rating_scale=rating_scale,
                k_factor=k_factor,
                side_a_advantage=advantage,
                draw_parameter=draw_parameter,
            )
        )
        result = ChronologicalBacktester(model, rating_source=rating_source).run(ordered)
        report = summarize_metrics(_pairs(result, 0, train_count))
        assert (
            report.mean_brier_score is not None
            and report.mean_log_loss is not None
            and report.accuracy is not None
        )
        parameters = {
            **model.parameters(),
            "rating_source": rating_source.value,
        }
        raw_candidates.append((rating_source, result, parameters, report))

    selected_ids: dict[RatingSource, str] = {}
    for rating_source in RatingSource:
        eligible = [item for item in raw_candidates if item[0] is rating_source]
        selected = min(
            eligible,
            key=lambda item: (
                item[3].mean_brier_score,
                item[3].mean_log_loss,
                item[1].model_id,
            ),
        )
        selected_ids[rating_source] = selected[1].model_id

    candidates = tuple(
        CandidateCalibration(
            rating_source=rating_source,
            result=result,
            parameters=parameters,
            train_report=report,
            selected=result.model_id == selected_ids[rating_source],
        )
        for rating_source, result, parameters, report in raw_candidates
    )
    selected_results = tuple(
        (
            rating_source,
            next(
                candidate.result
                for candidate in candidates
                if candidate.rating_source is rating_source and candidate.selected
            ),
        )
        for rating_source in RatingSource
    )
    grid: dict[str, object] = {
        "draw_parameters": list(draw_grid),
        "initial_rating": initial_rating,
        "k_factor": k_factor,
        "rating_scale": rating_scale,
        "side_a_advantages": list(advantage_grid),
    }
    identity = {
        "acquisition_id": acquisition_id,
        "first_test_match_id": ordered[train_count].match_id,
        "grid": grid,
        "selected_models": {
            key.value: value
            for key, value in sorted(
                selected_ids.items(), key=lambda item: item[0].value
            )
        },
        "train_count": train_count,
    }
    return CalibrationExperiment(
        experiment_id=semantic_id("calibration-experiment-v1", identity),
        acquisition_id=acquisition_id,
        created_at_utc=created_at_utc,
        train_fraction=train_fraction,
        train_count=train_count,
        test_count=test_count,
        first_test_event_utc=ordered[train_count].event_start_utc,
        grid=grid,
        candidates=candidates,
        selected_results=selected_results,
    )


def _row_hash(values: dict[str, object]) -> str:
    return semantic_id("row-v1", values)


class CalibrationStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        AcquisitionStore(database_path)
        with closing(sqlite3.connect(database_path)) as connection:
            with connection:
                connection.execute("PRAGMA foreign_keys = ON")
                applied = connection.execute(
                    "SELECT 1 FROM schema_migrations WHERE migration_id = ?",
                    (_MIGRATION_ID,),
                ).fetchone()
                if applied is None:
                    connection.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _MIGRATION
                        + "\nINSERT INTO schema_migrations(migration_id) VALUES "
                        + f"('{_MIGRATION_ID}');\nCOMMIT;"
                    )

    def record(self, acquisition: SourceAcquisition, experiment: CalibrationExperiment) -> int:
        if acquisition.acquisition_id != experiment.acquisition_id:
            raise DomainValidationError("experiment acquisition identity mismatch")
        inserted_forecasts = 0
        with ProbabilityLedger(self.database_path) as ledger:
            for _, result in experiment.selected_results:
                inserted_forecasts += ledger.record_backtest(result)

        selected_models = {
            source.value: result.model_id for source, result in experiment.selected_results
        }
        experiment_values: dict[str, object] = {
            "experiment_id": experiment.experiment_id,
            "acquisition_id": experiment.acquisition_id,
            "created_at_utc": utc_text(experiment.created_at_utc),
            "train_count": experiment.train_count,
            "test_count": experiment.test_count,
            "first_test_event_utc": utc_text(experiment.first_test_event_utc),
            "train_fraction": experiment.train_fraction,
            "grid_json": canonical_json(experiment.grid),
            "selected_models_json": canonical_json(selected_models),
        }
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    """
                    SELECT content_hash FROM calibration_experiments
                    WHERE experiment_id = ?
                    """,
                    (experiment.experiment_id,),
                ).fetchone()
                experiment_hash = _row_hash(experiment_values)
                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO calibration_experiments(
                            experiment_id, acquisition_id, created_at_utc, train_count,
                            test_count, first_test_event_utc, train_fraction, grid_json,
                            selected_models_json, content_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (*experiment_values.values(), experiment_hash),
                    )
                elif existing["content_hash"] != experiment_hash:
                    raise LedgerConflictError("calibration experiment identity conflict")

                for candidate in experiment.candidates:
                    report = candidate.train_report
                    assert (
                        report.mean_brier_score is not None
                        and report.mean_log_loss is not None
                        and report.accuracy is not None
                    )
                    candidate_id = semantic_id(
                        "calibration-candidate-v1",
                        {
                            "experiment_id": experiment.experiment_id,
                            "model_id": candidate.result.model_id,
                            "rating_source": candidate.rating_source.value,
                        },
                    )
                    values: dict[str, object] = {
                        "candidate_id": candidate_id,
                        "experiment_id": experiment.experiment_id,
                        "rating_source": candidate.rating_source.value,
                        "model_id": candidate.result.model_id,
                        "parameters_json": canonical_json(candidate.parameters),
                        "train_brier": report.mean_brier_score,
                        "train_log_loss": report.mean_log_loss,
                        "train_accuracy": report.accuracy,
                        "selected": int(candidate.selected),
                    }
                    content_hash = _row_hash(values)
                    current = connection.execute(
                        """
                        SELECT content_hash FROM calibration_candidates
                        WHERE candidate_id = ?
                        """,
                        (candidate_id,),
                    ).fetchone()
                    if current is None:
                        connection.execute(
                            """
                            INSERT INTO calibration_candidates(
                                candidate_id, experiment_id, rating_source, model_id,
                                parameters_json, train_brier, train_log_loss,
                                train_accuracy, selected, content_hash
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (*values.values(), content_hash),
                        )
                    elif current["content_hash"] != content_hash:
                        raise LedgerConflictError("calibration candidate identity conflict")

                for rating_source, result in experiment.selected_results:
                    for index, record in enumerate(result.records):
                        values = {
                            "experiment_id": experiment.experiment_id,
                            "forecast_id": record.forecast.forecast_id,
                            "rating_source": rating_source.value,
                            "partition": (
                                "train" if index < experiment.train_count else "test"
                            ),
                        }
                        connection.execute(
                            """
                            INSERT OR IGNORE INTO experiment_forecasts(
                                experiment_id, forecast_id, rating_source,
                                partition, content_hash
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (*values.values(), _row_hash(values)),
                        )
        return inserted_forecasts


def _metric_dict(report: MetricReport) -> dict[str, object]:
    return {
        "accuracy": report.accuracy,
        "forecast_count": report.forecast_count,
        "mean_brier_score": report.mean_brier_score,
        "mean_log_loss": report.mean_log_loss,
        "calibration": [
            {
                "bin_index": item.bin_index,
                "count": item.count,
                "empirical_frequency": item.empirical_frequency,
                "lower_bound": item.lower_bound,
                "mean_probability": item.mean_probability,
                "outcome_class": item.outcome_class.value,
                "upper_bound": item.upper_bound,
            }
            for item in report.calibration_bins
        ],
    }


def read_calibration_report(
    database_path: Path,
    *,
    experiment_id: str | None = None,
    bin_count: int = 10,
) -> dict[str, object]:
    if not database_path.is_file():
        raise LedgerNotFoundError(f"ledger does not exist: {database_path}")
    with closing(sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        if experiment_id is None:
            try:
                row = connection.execute(
                    "SELECT * FROM calibration_experiments ORDER BY created_at_utc DESC LIMIT 1"
                ).fetchone()
            except sqlite3.OperationalError as exc:
                raise LedgerNotFoundError("ledger has no calibration migration") from exc
        else:
            row = connection.execute(
                "SELECT * FROM calibration_experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        if row is None:
            raise LedgerNotFoundError("calibration experiment does not exist")
        experiment_id = row["experiment_id"]
        candidates = connection.execute(
            """
            SELECT rating_source, model_id, parameters_json, train_brier,
                   train_log_loss, train_accuracy, selected
            FROM calibration_candidates
            WHERE experiment_id = ?
            ORDER BY rating_source, train_brier, train_log_loss, model_id
            """,
            (experiment_id,),
        ).fetchall()
        mappings = connection.execute(
            """
            SELECT forecast_id, rating_source, partition
            FROM experiment_forecasts WHERE experiment_id = ?
            """,
            (experiment_id,),
        ).fetchall()
    all_pairs = {
        forecast.forecast_id: (forecast, outcome)
        for forecast, outcome in read_forecasts_and_outcomes(database_path)
    }
    reports: dict[str, dict[str, object]] = {}
    for rating_source in RatingSource:
        reports[rating_source.value] = {}
        for partition in ("train", "test"):
            pairs = tuple(
                all_pairs[mapping["forecast_id"]]
                for mapping in mappings
                if mapping["rating_source"] == rating_source.value
                and mapping["partition"] == partition
            )
            reports[rating_source.value][partition] = _metric_dict(
                summarize_metrics(pairs, bin_count=bin_count)
            )
    return {
        "experiment_id": experiment_id,
        "acquisition_id": row["acquisition_id"],
        "created_at_utc": row["created_at_utc"],
        "first_test_event_utc": row["first_test_event_utc"],
        "train_count": row["train_count"],
        "test_count": row["test_count"],
        "selected_models": json.loads(row["selected_models_json"]),
        "candidates": [
            {
                "accuracy": candidate["train_accuracy"],
                "mean_brier_score": candidate["train_brier"],
                "mean_log_loss": candidate["train_log_loss"],
                "model_id": candidate["model_id"],
                "parameters": json.loads(candidate["parameters_json"]),
                "rating_source": candidate["rating_source"],
                "selected": bool(candidate["selected"]),
            }
            for candidate in candidates
        ],
        "reports": reports,
        "scope_note": (
            "Retrospective held-out scoring only; not evidence of profitability, "
            "market edge, or a forecast that existed live."
        ),
    }
