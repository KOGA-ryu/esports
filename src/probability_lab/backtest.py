"""Chronological, forecast-before-update backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from probability_lab.canonical import semantic_id
from probability_lab.domain import (
    DomainValidationError,
    MatchObservation,
    PreMatchFeatureSnapshot,
    ProbabilityForecast,
    ResolvedOutcome,
    utc_text,
)
from probability_lab.model import DavidsonEloConfig, ProbabilityModel


@dataclass(frozen=True, slots=True)
class BacktestRecord:
    observation: MatchObservation
    snapshot: PreMatchFeatureSnapshot
    forecast: ProbabilityForecast
    outcome: ResolvedOutcome


@dataclass(frozen=True, slots=True)
class BacktestResult:
    model_id: str
    records: tuple[BacktestRecord, ...]


class ChronologicalBacktester:
    """Runs a model without allowing future results into earlier forecasts."""

    def __init__(self, model: ProbabilityModel, *, initial_rating: float | None = None) -> None:
        self.model = model
        if initial_rating is None:
            config = getattr(model, "config", None)
            if not isinstance(config, DavidsonEloConfig):
                raise DomainValidationError("initial_rating is required for a generic model")
            initial_rating = config.initial_rating
        self.initial_rating = float(initial_rating)

    def run(self, observations: Iterable[MatchObservation]) -> BacktestResult:
        ordered = sorted(observations, key=lambda item: item.event_start_utc)
        seen_ids: set[str] = set()
        for index, observation in enumerate(ordered):
            if observation.match_id in seen_ids:
                raise DomainValidationError(f"duplicate match_id: {observation.match_id}")
            seen_ids.add(observation.match_id)
            if index:
                previous = ordered[index - 1]
                if previous.event_start_utc == observation.event_start_utc:
                    raise DomainValidationError(
                        "matches with identical timestamps are ambiguous and rejected"
                    )
                if previous.observed_at_utc >= observation.event_start_utc:
                    raise DomainValidationError(
                        "a prior outcome must be observed strictly before the next event"
                    )

        ratings: dict[str, float] = {}
        records: list[BacktestRecord] = []
        model_parameters = self.model.parameters()
        for observation in ordered:
            rating_a = ratings.get(observation.side_a.competitor_id, self.initial_rating)
            rating_b = ratings.get(observation.side_b.competitor_id, self.initial_rating)
            as_of = observation.event_start_utc
            snapshot_payload = {
                "as_of_utc": utc_text(as_of),
                "match_id": observation.match_id,
                "model_id": self.model.model_id,
                "side_a_competitor_id": observation.side_a.competitor_id,
                "side_a_rating": format(rating_a, ".17g"),
                "side_b_competitor_id": observation.side_b.competitor_id,
                "side_b_rating": format(rating_b, ".17g"),
            }
            snapshot_id = semantic_id("snapshot-v1", snapshot_payload)
            snapshot = PreMatchFeatureSnapshot(
                snapshot_id=snapshot_id,
                match_id=observation.match_id,
                model_id=self.model.model_id,
                as_of_utc=as_of,
                event_start_utc=observation.event_start_utc,
                side_a_competitor_id=observation.side_a.competitor_id,
                side_b_competitor_id=observation.side_b.competitor_id,
                side_a_rating=rating_a,
                side_b_rating=rating_b,
                features={
                    "rating_source": "prior_resolved_matches_or_model_initial_rating",
                    "side_a_role": "white",
                },
            )
            probabilities = self.model.predict(rating_a, rating_b)
            forecast_id = semantic_id(
                "forecast-v1",
                {
                    "model_parameters": model_parameters,
                    "probabilities": [format(value, ".17g") for value in probabilities.ordered()],
                    "snapshot_id": snapshot_id,
                },
            )
            forecast = ProbabilityForecast(
                forecast_id=forecast_id,
                match_id=observation.match_id,
                model_id=self.model.model_id,
                snapshot_id=snapshot_id,
                as_of_utc=as_of,
                event_start_utc=observation.event_start_utc,
                probabilities=probabilities,
                model_parameters=model_parameters,
            )
            outcome = ResolvedOutcome(
                match_id=observation.match_id,
                event_start_utc=observation.event_start_utc,
                observed_at_utc=observation.observed_at_utc,
                outcome=observation.outcome,
            )
            # This update intentionally occurs only after the immutable forecast
            # and exact rating snapshot have been constructed.
            new_a, new_b = self.model.update_ratings(
                rating_a,
                rating_b,
                observation.outcome,
                probabilities,
            )
            ratings[observation.side_a.competitor_id] = new_a
            ratings[observation.side_b.competitor_id] = new_b
            records.append(BacktestRecord(observation, snapshot, forecast, outcome))

        return BacktestResult(model_id=self.model.model_id, records=tuple(records))
