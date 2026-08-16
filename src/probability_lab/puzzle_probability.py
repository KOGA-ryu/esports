"""Attempt-trained solve probabilities and no-lookahead puzzle calibration."""

from __future__ import annotations

from bisect import insort
from dataclasses import dataclass
from datetime import datetime
import math
from types import MappingProxyType
from typing import Iterable, Mapping

from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_nonempty, utc_text
from probability_lab.puzzles import (
    AttemptOutcome,
    PuzzleAttempt,
    PuzzleCandidate,
    PuzzleStatus,
    unique_attempt_records,
)


PUZZLE_SOLVE_MODEL_VERSION = "empirical-puzzle-solve-v1"
PUZZLE_FEATURE_VERSION = "puzzle-theme-solution-length-v1"
LOG_LOSS_EPSILON = 1e-15


class MissingAttemptOutcomesError(DomainValidationError):
    """Raised when a solve model would otherwise invent its training labels."""


@dataclass(frozen=True, slots=True)
class SolveProbabilityEstimate:
    model_id: str
    puzzle_id: str
    puzzle_record_id: str
    solver_id: str
    solve_probability: float
    training_attempt_count: int
    matching_attempt_count: int
    matching_attempt_ids: tuple[str, ...]
    shared_feature_tokens: tuple[str, ...]
    scope_note: str


@dataclass(frozen=True, slots=True)
class PuzzleCalibrationRecord:
    evaluation_id: str
    attempt_id: str
    puzzle_id: str
    solver_id: str
    forecast_as_of_utc: datetime
    solve_probability: float
    solved: bool
    brier_score: float
    log_loss: float
    training_attempt_count: int
    matching_attempt_count: int


@dataclass(frozen=True, slots=True)
class BinaryCalibrationBin:
    bin_index: int
    lower_bound: float
    upper_bound: float
    count: int
    mean_probability: float | None
    empirical_solve_rate: float | None


@dataclass(frozen=True, slots=True)
class PuzzleCalibrationReport:
    solver_id: str
    input_attempt_count: int
    evaluated_attempt_count: int
    skipped_without_prior_outcomes: int
    mean_brier_score: float | None
    mean_log_loss: float | None
    calibration_bins: tuple[BinaryCalibrationBin, ...]
    evaluations: tuple[PuzzleCalibrationRecord, ...]
    scope_note: str


def _record_index(
    records: Iterable[PuzzleCandidate],
) -> Mapping[str, PuzzleCandidate]:
    index: dict[str, PuzzleCandidate] = {}
    for record in records:
        if not isinstance(record, PuzzleCandidate):
            raise DomainValidationError("puzzle records must be PuzzleCandidate values")
        existing = index.get(record.record_id)
        if existing is not None and existing != record:
            raise DomainValidationError("conflicting puzzle record identity")
        index[record.record_id] = record
    return MappingProxyType(index)


def _validated_attempt_pairs(
    records: Mapping[str, PuzzleCandidate], attempts: Iterable[PuzzleAttempt]
) -> tuple[tuple[PuzzleAttempt, PuzzleCandidate], ...]:
    pairs: list[tuple[PuzzleAttempt, PuzzleCandidate]] = []
    for attempt in unique_attempt_records(attempts):
        record = records.get(attempt.puzzle_record_id)
        if record is None:
            raise DomainValidationError(
                "attempt references an unknown puzzle record version"
            )
        if record.puzzle_id != attempt.puzzle_id:
            raise DomainValidationError("attempt puzzle identity disagrees with its record")
        if record.status is not PuzzleStatus.ENGINE_VALIDATED:
            raise DomainValidationError(
                "solve probabilities require attempts on engine_validated puzzles"
            )
        pairs.append((attempt, record))
    return tuple(pairs)


def _feature_tokens(record: PuzzleCandidate) -> frozenset[str]:
    tokens = {f"theme:{theme}" for theme in record.themes}
    solution_plies = int(record.difficulty_features["solution_plies"])
    tokens.add(f"solution_plies:{solution_plies}")
    return frozenset(tokens)


def _clean_prior_strength(value: float) -> float:
    if isinstance(value, bool):
        raise DomainValidationError("prior_strength must be finite and positive")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise DomainValidationError(
            "prior_strength must be finite and positive"
        ) from exc
    if not math.isfinite(converted) or converted <= 0.0:
        raise DomainValidationError("prior_strength must be finite and positive")
    return converted


def _solve_model_id(
    *,
    solver_id: str,
    sorted_attempt_ids: Iterable[str],
    prior_strength: float,
) -> str:
    identity = {
        "attempt_ids": list(sorted_attempt_ids),
        "feature_version": PUZZLE_FEATURE_VERSION,
        "model_version": PUZZLE_SOLVE_MODEL_VERSION,
        "prior_strength": format(prior_strength, ".17g"),
        "solver_id": solver_id,
    }
    return semantic_id(PUZZLE_SOLVE_MODEL_VERSION, identity)


class EmpiricalPuzzleSolveModel:
    """A small auditable model fitted only from one solver's observed attempts.

    It uses an explicit uniform Beta(1, 1) global estimate. For a target puzzle,
    attempts sharing a declared theme or exact solution length are counted once
    and shrunk toward that global estimate. Other numeric evidence stays in the
    interchange record for future versioned models; v1 does not silently decide
    that an engine feature means "hard" or "easy".
    """

    def __init__(
        self,
        *,
        solver_id: str,
        records: Mapping[str, PuzzleCandidate],
        samples: tuple[tuple[PuzzleAttempt, PuzzleCandidate], ...],
        prior_strength: float,
    ) -> None:
        self.solver_id = require_nonempty(solver_id, "solver_id")
        prior_strength = _clean_prior_strength(prior_strength)
        if not samples:
            raise MissingAttemptOutcomesError(
                "cannot train a solve model without recorded attempt outcomes"
            )
        self.prior_strength = float(prior_strength)
        self._records = records
        self._samples = samples
        self._solved_count = sum(
            attempt.outcome is AttemptOutcome.SOLVED for attempt, _ in samples
        )
        self.model_id = _solve_model_id(
            solver_id=self.solver_id,
            sorted_attempt_ids=sorted(
                attempt.attempt_id for attempt, _ in samples
            ),
            prior_strength=self.prior_strength,
        )

    @classmethod
    def fit(
        cls,
        records: Iterable[PuzzleCandidate],
        attempts: Iterable[PuzzleAttempt],
        *,
        solver_id: str,
        prior_strength: float = 4.0,
    ) -> EmpiricalPuzzleSolveModel:
        clean_solver_id = require_nonempty(solver_id, "solver_id")
        record_index = _record_index(records)
        selected = tuple(
            pair
            for pair in _validated_attempt_pairs(record_index, attempts)
            if pair[0].solver_id == clean_solver_id
        )
        return cls(
            solver_id=clean_solver_id,
            records=record_index,
            samples=selected,
            prior_strength=prior_strength,
        )

    @property
    def training_attempt_count(self) -> int:
        return len(self._samples)

    @property
    def global_solve_probability(self) -> float:
        # The explicit Beta(1, 1) prior avoids absolute zero/one from tiny data.
        return (self._solved_count + 1.0) / (len(self._samples) + 2.0)

    def predict(self, record: PuzzleCandidate) -> SolveProbabilityEstimate:
        if not isinstance(record, PuzzleCandidate):
            raise DomainValidationError("record must be PuzzleCandidate")
        if record.status is not PuzzleStatus.ENGINE_VALIDATED:
            raise DomainValidationError(
                "solve probability is only defined for engine_validated puzzles"
            )
        target_tokens = _feature_tokens(record)
        matching: list[tuple[PuzzleAttempt, frozenset[str]]] = []
        for attempt, training_record in self._samples:
            shared = target_tokens & _feature_tokens(training_record)
            if shared:
                matching.append((attempt, shared))
        global_probability = self.global_solve_probability
        if matching:
            matching_solved = sum(
                attempt.outcome is AttemptOutcome.SOLVED for attempt, _ in matching
            )
            probability = (
                matching_solved + self.prior_strength * global_probability
            ) / (len(matching) + self.prior_strength)
        else:
            probability = global_probability
        matching_ids = tuple(sorted(attempt.attempt_id for attempt, _ in matching))
        shared_tokens = tuple(
            sorted({token for _, tokens in matching for token in tokens})
        )
        return SolveProbabilityEstimate(
            model_id=self.model_id,
            puzzle_id=record.puzzle_id,
            puzzle_record_id=record.record_id,
            solver_id=self.solver_id,
            solve_probability=probability,
            training_attempt_count=len(self._samples),
            matching_attempt_count=len(matching),
            matching_attempt_ids=matching_ids,
            shared_feature_tokens=shared_tokens,
            scope_note=(
                "Estimate for this solver from recorded outcomes only; it is not "
                "a universal puzzle rating or evidence of betting value."
            ),
        )


class _WalkForwardSolveState:
    """Incremental sufficient statistics for one solver's eligible attempts."""

    def __init__(self, *, solver_id: str, prior_strength: float) -> None:
        self.solver_id = solver_id
        self.prior_strength = prior_strength
        self.attempt_count = 0
        self.solved_count = 0
        self._solved_mask = 0
        self._feature_masks: dict[str, int] = {}
        self._sorted_attempt_ids: list[str] = []
        self._model_id_cache: str | None = None

    def add(self, attempt: PuzzleAttempt, record: PuzzleCandidate) -> None:
        bit = 1 << self.attempt_count
        self.attempt_count += 1
        if attempt.outcome is AttemptOutcome.SOLVED:
            self.solved_count += 1
            self._solved_mask |= bit
        for token in _feature_tokens(record):
            self._feature_masks[token] = self._feature_masks.get(token, 0) | bit
        insort(self._sorted_attempt_ids, attempt.attempt_id)
        self._model_id_cache = None

    @property
    def model_id(self) -> str:
        model_id = self._model_id_cache
        if model_id is None:
            model_id = _solve_model_id(
                solver_id=self.solver_id,
                sorted_attempt_ids=self._sorted_attempt_ids,
                prior_strength=self.prior_strength,
            )
            self._model_id_cache = model_id
        return model_id

    def predict(self, record: PuzzleCandidate) -> tuple[float, int]:
        global_probability = (self.solved_count + 1.0) / (
            self.attempt_count + 2.0
        )
        matching_mask = 0
        for token in _feature_tokens(record):
            matching_mask |= self._feature_masks.get(token, 0)
        matching_count = matching_mask.bit_count()
        if not matching_count:
            return global_probability, 0
        matching_solved = (matching_mask & self._solved_mask).bit_count()
        probability = (
            matching_solved + self.prior_strength * global_probability
        ) / (matching_count + self.prior_strength)
        return probability, matching_count


def walk_forward_puzzle_calibration(
    records: Iterable[PuzzleCandidate],
    attempts: Iterable[PuzzleAttempt],
    *,
    solver_id: str,
    prior_strength: float = 4.0,
    bin_count: int = 10,
) -> PuzzleCalibrationReport:
    """Evaluate attempts using only outcomes observed before each attempt began."""

    if isinstance(bin_count, bool) or not isinstance(bin_count, int) or bin_count < 1:
        raise DomainValidationError("bin_count must be a positive integer")
    clean_solver_id = require_nonempty(solver_id, "solver_id")
    prior_strength = _clean_prior_strength(prior_strength)
    record_values = tuple(records)
    record_index = _record_index(record_values)
    selected_pairs = tuple(
        pair
        for pair in _validated_attempt_pairs(record_index, attempts)
        if pair[0].solver_id == clean_solver_id
    )
    if not selected_pairs:
        raise MissingAttemptOutcomesError(
            "cannot calibrate without recorded attempt outcomes for the solver"
        )
    ordered = tuple(
        sorted(
            selected_pairs,
            key=lambda pair: (
                pair[0].started_at_utc,
                pair[0].observed_at_utc,
                pair[0].attempt_id,
            ),
        )
    )
    observed = tuple(
        sorted(
            selected_pairs,
            key=lambda pair: (
                pair[0].observed_at_utc,
                pair[0].attempt_id,
            ),
        )
    )
    state = _WalkForwardSolveState(
        solver_id=clean_solver_id,
        prior_strength=prior_strength,
    )
    observation_index = 0
    evaluations: list[PuzzleCalibrationRecord] = []
    skipped = 0
    for target, target_record in ordered:
        while (
            observation_index < len(observed)
            and observed[observation_index][0].observed_at_utc
            < target.started_at_utc
        ):
            state.add(*observed[observation_index])
            observation_index += 1
        if not state.attempt_count:
            skipped += 1
            continue
        probability, matching_attempt_count = state.predict(target_record)
        model_id = state.model_id
        actual = 1.0 if target.outcome is AttemptOutcome.SOLVED else 0.0
        brier = (probability - actual) ** 2
        actual_probability = probability if actual == 1.0 else 1.0 - probability
        log_loss = -math.log(max(LOG_LOSS_EPSILON, actual_probability))
        evaluation_id = semantic_id(
            "puzzle-calibration-v1",
            {
                "attempt_id": target.attempt_id,
                "model_id": model_id,
                "probability": format(probability, ".17g"),
            },
        )
        evaluations.append(
            PuzzleCalibrationRecord(
                evaluation_id=evaluation_id,
                attempt_id=target.attempt_id,
                puzzle_id=target.puzzle_id,
                solver_id=clean_solver_id,
                forecast_as_of_utc=target.started_at_utc,
                solve_probability=probability,
                solved=bool(actual),
                brier_score=brier,
                log_loss=log_loss,
                training_attempt_count=state.attempt_count,
                matching_attempt_count=matching_attempt_count,
            )
        )

    bins: list[BinaryCalibrationBin] = []
    for bin_index in range(bin_count):
        members = [
            item
            for item in evaluations
            if min(int(item.solve_probability * bin_count), bin_count - 1)
            == bin_index
        ]
        count = len(members)
        bins.append(
            BinaryCalibrationBin(
                bin_index=bin_index,
                lower_bound=bin_index / bin_count,
                upper_bound=(bin_index + 1) / bin_count,
                count=count,
                mean_probability=(
                    sum(item.solve_probability for item in members) / count
                    if count
                    else None
                ),
                empirical_solve_rate=(
                    sum(item.solved for item in members) / count if count else None
                ),
            )
        )
    count = len(evaluations)
    return PuzzleCalibrationReport(
        solver_id=clean_solver_id,
        input_attempt_count=len(ordered),
        evaluated_attempt_count=count,
        skipped_without_prior_outcomes=skipped,
        mean_brier_score=(
            sum(item.brier_score for item in evaluations) / count if count else None
        ),
        mean_log_loss=(
            sum(item.log_loss for item in evaluations) / count if count else None
        ),
        calibration_bins=tuple(bins),
        evaluations=tuple(evaluations),
        scope_note=(
            "Walk-forward evaluation only: every probability used outcomes observed "
            "strictly before that attempt began. This is not a held-out population claim."
        ),
    )
