"""Content-addressed, read-only evidence for one Chess.com player profile.

This module composes two already-strict boundaries without weakening either:

* :mod:`probability_lab.profile_adapter` fully verifies every selected game and
  then partitions it by the caller's exact rated status; and
* :mod:`probability_lab.pregame_ratings` treats archive ratings as postgame
  facts and resolves only strictly prior, exact-context evidence.

Excluded partition games remain visible in the complete verification lineage,
but do not enter the profile rating corpus.  Both retrospective reconstruction
and operational-source availability are retained as separate walk-forward
results.  This module never writes, runs Stockfish, supplies a fallback rating,
fits matchup coefficients, or represents over-the-board/tournament evidence.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Iterator

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError, require_utc, utc_text
from probability_lab.opening_classification import OpeningBook
from probability_lab.performance import performance_game_fingerprint
from probability_lab.performance_replay import (
    PersistedPerformanceRun,
    performance_analysis_digest,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import PERFORMANCE_RUN_ID_RE
from probability_lab.player_profiles import PlayEnvironment
from probability_lab.pregame_ratings import (
    PREGAME_RATING_ADAPTER_VERSION,
    PostgameRatingObservation,
    PregameRatingBounds,
    RatingAvailabilityPolicy,
    RatingObservationBatch,
    WalkForwardRatingBatch,
    build_postgame_rating_observations,
    pregame_rating_context_id,
    resolve_walk_forward_pregame_ratings,
)
from probability_lab.profile_adapter import (
    ProfileAdapterBounds,
    ProfileAdapterSelection,
    ProfileEvidenceLineage,
    ProfileMetricVocabulary,
    ProfileObservationBatch,
    _ProfileObservationReplayWitness,
    _read_player_profile_observations_with_replay,
)


PLAYER_PROFILE_EVIDENCE_CONTRACT_VERSION = "player-profile-evidence-artifact-v1"
PROFILE_EVIDENCE_CLAIM_BOUNDARY_VERSION = (
    "online-chesscom-descriptive-profile-evidence-only-v1"
)
MAX_PROFILE_EVIDENCE_MAPPING_BYTES = 256 * 1024 * 1024

_RUN_ID_RE = PERFORMANCE_RUN_ID_RE
_GAME_ID_RE = re.compile(r"chesscom-game-v1:[0-9a-f]{64}")
_ENGINE_ID_RE = re.compile(r"performance-engine-config-v1:[0-9a-f]{64}")
_FINGERPRINT_RE = re.compile(r"[0-9a-f]{64}")
_SNAPSHOT_ID_RE = re.compile(r"performance-game-snapshot-v1:[0-9a-f]{64}")
_PROFILE_LINEAGE_ID_RE = re.compile(r"profile-evidence-lineage-v1:[0-9a-f]{64}")
_PARTITION_ENTRY_ID_RE = re.compile(r"profile-rated-partition-entry-v2:[0-9a-f]{64}")


class ProfileEvidenceError(DomainValidationError):
    """The composed artifact does not bind one exact verified selection."""


def _exact_id(value: object, field_name: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ProfileEvidenceError(f"{field_name} is malformed")
    return value


def _profile_bounds_mapping(bounds: ProfileAdapterBounds) -> dict[str, int]:
    return {
        "max_games": bounds.max_games,
        "max_groups": bounds.max_groups,
        "max_moves": bounds.max_moves,
        "max_opening_rows": bounds.max_opening_rows,
        "max_positions": bounds.max_positions,
        "max_runs": bounds.max_runs,
    }


def _selection_mapping(selection: ProfileAdapterSelection) -> dict[str, object]:
    return {
        "expected_engine_config_id": selection.expected_engine_config_id,
        "expected_rated": selection.expected_rated,
        "move_vocabulary_id": selection.move_vocabulary_id,
        "opening_corpus_id": selection.opening_corpus_id,
        "selection_id": selection.selection_id,
        "source_run_ids": list(selection.source_run_ids),
        "tracked_username": selection.tracked_username,
    }


def _vocabulary_mapping(vocabulary: ProfileMetricVocabulary) -> dict[str, object]:
    return {
        "bucket_ids": list(vocabulary.bucket_ids),
        "contract_version": vocabulary.contract_version,
        "engine_config_id": vocabulary.engine_config_id,
        "metric_specs": [item.to_mapping() for item in vocabulary.metric_specs],
        "metric_vocabulary_id": vocabulary.metric_vocabulary_id,
        "move_vocabulary_id": vocabulary.move_vocabulary_id,
        "opening_classifier_id": vocabulary.opening_classifier_id,
        "opening_corpus_id": vocabulary.opening_corpus_id,
        "opening_vocabulary_id": vocabulary.opening_vocabulary_id,
        "position_classifier_id": vocabulary.position_classifier_id,
        "status_policies": [
            {
                "metric_name": item.metric_name,
                "missing_reasons": list(item.missing_reasons),
                "not_applicable_reason": item.not_applicable_reason,
                "observed_when": item.observed_when,
            }
            for item in vocabulary.status_policies
        ],
    }


def _profile_lineage_mapping(lineage: ProfileEvidenceLineage) -> dict[str, object]:
    return {
        "classification_derived_at_utc": utc_text(lineage.classification_derived_at_utc),
        "classification_evidence_id": lineage.classification_evidence_id,
        "engine_config_id": lineage.engine_config_id,
        "game_end_utc": utc_text(lineage.game_end_utc),
        "json_source_retrieved_at_utc": utc_text(
            lineage.json_source_retrieved_at_utc
        ),
        "lineage_id": lineage.lineage_id,
        "metric_vocabulary_id": lineage.metric_vocabulary_id,
        "move_derived_at_utc": utc_text(lineage.move_derived_at_utc),
        "move_evidence_id": lineage.move_evidence_id,
        "move_vocabulary_id": lineage.move_vocabulary_id,
        "observed_at_utc": utc_text(lineage.observed_at_utc),
        "opening_corpus_id": lineage.opening_corpus_id,
        "performance_run_recorded_at_utc": utc_text(
            lineage.performance_run_recorded_at_utc
        ),
        "pgn_source_retrieved_at_utc": utc_text(lineage.pgn_source_retrieved_at_utc),
        "source_game_fingerprint": lineage.source_game_fingerprint,
        "source_game_id": lineage.source_game_id,
        "source_run_id": lineage.source_run_id,
    }


def _profile_batch_mapping(batch: ProfileObservationBatch) -> dict[str, object]:
    return {
        "batch_id": batch.batch_id,
        "bounds": _profile_bounds_mapping(batch.bounds),
        "lineage": [_profile_lineage_mapping(item) for item in batch.lineage],
        "observation_ids": [item.observation_id for item in batch.observations],
        "observations": [
            {"observation_id": item.observation_id, **item.to_mapping()}
            for item in batch.observations
        ],
        "rated_partition": batch.rated_partition.to_mapping(),
        "selection": _selection_mapping(batch.selection),
        "verified_lineage": [
            _profile_lineage_mapping(item) for item in batch.verified_lineage
        ],
        "vocabulary": _vocabulary_mapping(batch.vocabulary),
    }


def _rating_observation_batch_mapping(
    batch: RatingObservationBatch,
) -> dict[str, object]:
    return {
        "adapter_version": PREGAME_RATING_ADAPTER_VERSION,
        "batch_id": batch.batch_id,
        "bounds": batch.bounds.to_mapping(),
        "observations": [
            {
                "observation_id": item.observation_id,
                "rating_fact_id": item.rating_fact_id,
                **item.to_mapping(),
            }
            for item in batch.observations
        ],
        "source_game_count": batch.source_game_count,
        "source_game_ids": list(batch.source_game_ids),
    }


def _walk_forward_mapping(batch: WalkForwardRatingBatch) -> dict[str, object]:
    resolutions: list[dict[str, object]] = []
    for item in batch.resolutions:
        mapped = item.to_mapping()
        mapped["resolution_id"] = item.resolution_id
        mapped["audit"] = {
            "audit_id": item.audit.audit_id,
            **item.audit.to_mapping(),
        }
        mapped["target"] = {
            "target_id": item.target.target_id,
            **item.target.to_mapping(),
        }
        if item.lineage is not None:
            source_observation = item.lineage.observation
            mapped["lineage"] = {
                **item.lineage.to_mapping(),
                "lineage_id": item.lineage.lineage_id,
                "rating_evidence": item.lineage.rating_evidence.to_mapping(),
                "source_observation": {
                    "observation_id": source_observation.observation_id,
                    "rating_fact_id": source_observation.rating_fact_id,
                    **source_observation.to_mapping(),
                },
                "target": {
                    "target_id": item.lineage.target.target_id,
                    **item.lineage.target.to_mapping(),
                },
            }
        resolutions.append(mapped)
    selected_count = sum(item.evidence is not None for item in batch.resolutions)
    return {
        "availability_policy": batch.availability_policy.value,
        "bounds": batch.bounds.to_mapping(),
        "indexed_work": batch.indexed_work,
        "missing_count": len(batch.resolutions) - selected_count,
        "resolution_ids": [item.resolution_id for item in batch.resolutions],
        "resolutions": resolutions,
        "selected_count": selected_count,
        "source_batch_id": batch.source_batch_id,
        "walk_forward_id": batch.walk_forward_id,
    }


def _claim_boundary_mapping() -> dict[str, object]:
    return {
        "calibrated_matchup_probability_available": False,
        "environment": PlayEnvironment.ONLINE.value,
        "operational_rating_semantics": (
            "available only after game end and both exact source retrievals"
        ),
        "otb_context_supported": False,
        "platform": "chesscom",
        "retrospective_rating_semantics": (
            "historical reconstruction available after source game end only"
        ),
        "serialization_limit_bytes": MAX_PROFILE_EVIDENCE_MAPPING_BYTES,
        "tournament_context_supported": False,
        "version": PROFILE_EVIDENCE_CLAIM_BOUNDARY_VERSION,
    }


@dataclass(frozen=True, slots=True)
class ProfilePerformanceReplayEntry:
    """Exact replay identity for one game, including excluded partition games."""

    source_run_id: str
    source_game_id: str
    source_game_fingerprint: str
    performance_snapshot_id: str
    engine_config_id: str
    performance_run_recorded_at_utc: datetime
    event_start_utc: datetime
    game_end_utc: datetime
    white_player_id: str
    black_player_id: str
    rated: bool
    profile_lineage_id: str
    rated_partition_entry_id: str

    def __post_init__(self) -> None:
        _exact_id(self.source_run_id, "source_run_id", _RUN_ID_RE)
        _exact_id(self.source_game_id, "source_game_id", _GAME_ID_RE)
        _exact_id(
            self.source_game_fingerprint,
            "source_game_fingerprint",
            _FINGERPRINT_RE,
        )
        _exact_id(
            self.performance_snapshot_id,
            "performance_snapshot_id",
            _SNAPSHOT_ID_RE,
        )
        _exact_id(self.engine_config_id, "engine_config_id", _ENGINE_ID_RE)
        _exact_id(self.profile_lineage_id, "profile_lineage_id", _PROFILE_LINEAGE_ID_RE)
        _exact_id(
            self.rated_partition_entry_id,
            "rated_partition_entry_id",
            _PARTITION_ENTRY_ID_RE,
        )
        require_utc(
            self.performance_run_recorded_at_utc,
            "performance_run_recorded_at_utc",
        )
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(self.game_end_utc, "game_end_utc")
        if self.event_start_utc >= self.game_end_utc:
            raise ProfileEvidenceError("replayed game start must precede its end")
        if self.performance_run_recorded_at_utc < self.game_end_utc:
            raise ProfileEvidenceError("performance replay record predates its game")
        for field_name in ("white_player_id", "black_player_id"):
            value = getattr(self, field_name)
            if (
                not isinstance(value, str)
                or not value
                or value != value.strip().casefold()
                or len(value) > 256
            ):
                raise ProfileEvidenceError(f"{field_name} must be a casefolded player ID")
        if self.white_player_id == self.black_player_id:
            raise ProfileEvidenceError("performance replay participants must differ")
        if type(self.rated) is not bool:
            raise ProfileEvidenceError("rated must be boolean")

    @property
    def replay_entry_id(self) -> str:
        return semantic_id(
            "profile-performance-replay-entry-v1",
            self._content_mapping(),
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "black_player_id": self.black_player_id,
            "engine_config_id": self.engine_config_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "performance_run_recorded_at_utc": utc_text(
                self.performance_run_recorded_at_utc
            ),
            "performance_snapshot_id": self.performance_snapshot_id,
            "profile_lineage_id": self.profile_lineage_id,
            "rated": self.rated,
            "rated_partition_entry_id": self.rated_partition_entry_id,
            "source_game_fingerprint": self.source_game_fingerprint,
            "source_game_id": self.source_game_id,
            "source_run_id": self.source_run_id,
            "white_player_id": self.white_player_id,
        }

    def to_mapping(self) -> dict[str, object]:
        return {"replay_entry_id": self.replay_entry_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class PlayerProfileEvidenceArtifact:
    """One immutable profile corpus with both non-interchangeable rating views."""

    contract_version: str
    profile_batch: ProfileObservationBatch
    performance_replay: tuple[ProfilePerformanceReplayEntry, ...]
    rating_observations: RatingObservationBatch
    retrospective_ratings: WalkForwardRatingBatch
    operational_ratings: WalkForwardRatingBatch

    def __post_init__(self) -> None:
        if self.contract_version != PLAYER_PROFILE_EVIDENCE_CONTRACT_VERSION:
            raise ProfileEvidenceError("profile evidence artifact contract is unsupported")
        if not isinstance(self.profile_batch, ProfileObservationBatch):
            raise ProfileEvidenceError("profile_batch must be ProfileObservationBatch")
        if type(self.performance_replay) is not tuple or any(
            not isinstance(item, ProfilePerformanceReplayEntry)
            for item in self.performance_replay
        ):
            raise ProfileEvidenceError("performance_replay must be an immutable typed tuple")
        if not isinstance(self.rating_observations, RatingObservationBatch):
            raise ProfileEvidenceError("rating_observations must be RatingObservationBatch")
        if not isinstance(self.retrospective_ratings, WalkForwardRatingBatch) or not isinstance(
            self.operational_ratings, WalkForwardRatingBatch
        ):
            raise ProfileEvidenceError("both walk-forward rating batches are required")

        partition = self.profile_batch.rated_partition
        if len(self.performance_replay) != partition.verified_game_count:
            raise ProfileEvidenceError("performance replay count differs from verified partition")
        if tuple(
            sorted(
                self.performance_replay,
                key=lambda item: (item.source_run_id, item.source_game_id),
            )
        ) != self.performance_replay:
            raise ProfileEvidenceError("performance replay entries are not canonical")
        if len({item.source_game_id for item in self.performance_replay}) != len(
            self.performance_replay
        ):
            raise ProfileEvidenceError("performance replay repeats a source game")

        replay_by_game = {item.source_game_id: item for item in self.performance_replay}
        lineage_by_game = {
            item.source_game_id: item for item in self.profile_batch.verified_lineage
        }
        partition_by_game = {item.source_game_id: item for item in partition.entries}
        if set(replay_by_game) != set(lineage_by_game) or set(replay_by_game) != set(
            partition_by_game
        ):
            raise ProfileEvidenceError(
                "performance replay, verified lineage, and partition cover different games"
            )
        if any(
            replay.source_run_id != lineage_by_game[game_id].source_run_id
            or replay.source_game_fingerprint
            != lineage_by_game[game_id].source_game_fingerprint
            or replay.engine_config_id != lineage_by_game[game_id].engine_config_id
            or replay.performance_run_recorded_at_utc
            != lineage_by_game[game_id].performance_run_recorded_at_utc
            or replay.profile_lineage_id != lineage_by_game[game_id].lineage_id
            or replay.rated_partition_entry_id != partition_by_game[game_id].entry_id
            or replay.rated is not partition_by_game[game_id].rated
            for game_id, replay in replay_by_game.items()
        ):
            raise ProfileEvidenceError("performance replay disagrees with verified profile lineage")

        included_ids = set(partition.included_game_ids)
        if set(self.rating_observations.source_game_ids) != included_ids:
            raise ProfileEvidenceError(
                "rating observation games must exactly equal the rated inclusion set"
            )
        if self.rating_observations.source_game_count != partition.included_game_count:
            raise ProfileEvidenceError("rating observation count differs from rated inclusion")
        rating_rows_by_game: dict[str, list[PostgameRatingObservation]] = {}
        for item in self.rating_observations.observations:
            rating_rows_by_game.setdefault(item.source_game_id, []).append(item)
        rating_observation_ids = frozenset(
            item.observation_id for item in self.rating_observations.observations
        )
        if any(
            len(rows) != 2
            or {row.subject_player_id for row in rows}
            != {
                replay_by_game[game_id].white_player_id,
                replay_by_game[game_id].black_player_id,
            }
            or any(
                row.source_game_fingerprint
                != replay_by_game[game_id].source_game_fingerprint
                or row.game_start_utc != replay_by_game[game_id].event_start_utc
                or row.game_end_utc != replay_by_game[game_id].game_end_utc
                or row.rated is not replay_by_game[game_id].rated
                for row in rows
            )
            for game_id, rows in rating_rows_by_game.items()
        ):
            raise ProfileEvidenceError("rating facts disagree with replayed game participants")

        expected_target_count = partition.included_game_count * 2
        for batch, policy in (
            (
                self.retrospective_ratings,
                RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
            ),
            (self.operational_ratings, RatingAvailabilityPolicy.OPERATIONAL_SOURCE),
        ):
            if batch.availability_policy is not policy:
                raise ProfileEvidenceError("walk-forward rating policies are interchanged")
            if (
                batch.source_observations != self.rating_observations
                or batch.source_batch_id != self.rating_observations.batch_id
                or batch.bounds != self.rating_observations.bounds
                or len(batch.resolutions) != expected_target_count
            ):
                raise ProfileEvidenceError("walk-forward batch differs from its rating corpus")
            targets_by_game: dict[str, set[str]] = {}
            for resolution in batch.resolutions:
                game_id = resolution.target.source_game_id
                targets_by_game.setdefault(game_id, set()).add(
                    resolution.target.subject_player_id
                )
                replay = replay_by_game.get(game_id)
                if (
                    replay is None
                    or game_id not in included_ids
                    or resolution.target.event_start_utc != replay.event_start_utc
                    or resolution.target.scope
                    != rating_rows_by_game[game_id][0].scope
                ):
                    raise ProfileEvidenceError("rating target is not an included replayed game")
                if resolution.evidence is not None:
                    if resolution.lineage is None:
                        raise ProfileEvidenceError("selected rating lost its complete lineage")
                    expected_context = pregame_rating_context_id(
                        resolution.target.scope,
                        policy,
                    )
                    if (
                        resolution.evidence.competition_context_id != expected_context
                        or resolution.lineage.availability_policy is not policy
                        or resolution.lineage.observation.observation_id
                        not in rating_observation_ids
                    ):
                        raise ProfileEvidenceError(
                            "selected rating evidence loses its policy-specific lineage"
                        )
            if set(targets_by_game) != included_ids or any(
                subjects
                != {
                    replay_by_game[game_id].white_player_id,
                    replay_by_game[game_id].black_player_id,
                }
                for game_id, subjects in targets_by_game.items()
            ):
                raise ProfileEvidenceError(
                    "walk-forward targets must cover both participants in every included game"
                )

        observation_by_event = {
            item.event_id: item for item in self.profile_batch.observations
        }
        if len(observation_by_event) != partition.included_game_count:
            raise ProfileEvidenceError("profile observations differ from rated inclusion count")
        for game_id in included_ids:
            event_id = semantic_id("chess-game-event-v1", {"source_game_id": game_id})
            observation = observation_by_event.get(event_id)
            replay = replay_by_game[game_id]
            if (
                observation is None
                or observation.event_start_utc != replay.event_start_utc
                or {observation.player_id, observation.opponent_id}
                != {replay.white_player_id, replay.black_player_id}
                or observation.normalized_control_id
                != rating_rows_by_game[game_id][0].scope.normalized_control_id
                or observation.environment
                is not rating_rows_by_game[game_id][0].scope.environment
                or observation.rated is not replay.rated
            ):
                raise ProfileEvidenceError(
                    "profile observation does not resolve its included replayed game"
                )

    @property
    def verified_game_count(self) -> int:
        return self.profile_batch.rated_partition.verified_game_count

    @property
    def included_game_count(self) -> int:
        return self.profile_batch.rated_partition.included_game_count

    @property
    def excluded_game_count(self) -> int:
        return self.profile_batch.rated_partition.excluded_game_count

    @property
    def retrospective_selected_count(self) -> int:
        return sum(item.evidence is not None for item in self.retrospective_ratings.resolutions)

    @property
    def retrospective_missing_count(self) -> int:
        return len(self.retrospective_ratings.resolutions) - self.retrospective_selected_count

    @property
    def operational_selected_count(self) -> int:
        return sum(item.evidence is not None for item in self.operational_ratings.resolutions)

    @property
    def operational_missing_count(self) -> int:
        return len(self.operational_ratings.resolutions) - self.operational_selected_count

    @property
    def indexed_rating_work(self) -> int:
        return self.retrospective_ratings.indexed_work + self.operational_ratings.indexed_work

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": _claim_boundary_mapping(),
            "contract_version": self.contract_version,
            "counts": {
                "excluded_games": self.excluded_game_count,
                "included_games": self.included_game_count,
                "operational_missing_ratings": self.operational_missing_count,
                "operational_selected_ratings": self.operational_selected_count,
                "retrospective_missing_ratings": self.retrospective_missing_count,
                "retrospective_selected_ratings": self.retrospective_selected_count,
                "verified_games": self.verified_game_count,
            },
            "indexed_rating_work": self.indexed_rating_work,
            "performance_replay": {
                "entry_ids": [item.replay_entry_id for item in self.performance_replay],
                "game_count": len(self.performance_replay),
                "games": [item.to_mapping() for item in self.performance_replay],
                "source_run_ids": list(self.profile_batch.selection.source_run_ids),
            },
            "profile_observation_batch": _profile_batch_mapping(self.profile_batch),
            "rating_observation_batch": _rating_observation_batch_mapping(
                self.rating_observations
            ),
            "walk_forward_ratings": {
                "operational": _walk_forward_mapping(self.operational_ratings),
                "retrospective": _walk_forward_mapping(self.retrospective_ratings),
            },
        }

    @property
    def artifact_id(self) -> str:
        return semantic_id(
            "player-profile-evidence-artifact-v1",
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        """Return complete deterministic JSON-compatible evidence and lineage."""

        content = self._content_mapping()
        mapping = {
            "artifact_id": semantic_id(
                "player-profile-evidence-artifact-v1",
                content,
            ),
            **content,
        }
        publication_size = len(canonical_json(mapping).encode("utf-8")) + 1
        if publication_size > MAX_PROFILE_EVIDENCE_MAPPING_BYTES:
            raise ProfileEvidenceError(
                "profile evidence mapping exceeds the fixed serialization bound"
            )
        return mapping


@dataclass(frozen=True, slots=True)
class _PlayerProfileEvidenceReplayWitness:
    """Private same-call source objects bound to one finished profile artifact."""

    artifact: PlayerProfileEvidenceArtifact
    runs: tuple[PersistedPerformanceRun, ...]
    observation_replay: _ProfileObservationReplayWitness

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, PlayerProfileEvidenceArtifact):
            raise ProfileEvidenceError("captured profile artifact must be typed")
        if type(self.runs) is not tuple or any(
            not isinstance(item, PersistedPerformanceRun) for item in self.runs
        ):
            raise ProfileEvidenceError("captured profile runs must be typed")
        if not isinstance(
            self.observation_replay, _ProfileObservationReplayWitness
        ) or self.observation_replay.batch is not self.artifact.profile_batch:
            raise ProfileEvidenceError(
                "captured profile evidence differs from its observation replay"
            )
        if tuple(item.run_id for item in self.runs) != (
            self.artifact.profile_batch.selection.source_run_ids
        ):
            raise ProfileEvidenceError("captured profile runs differ from selection")
        replay_keys = {
            (run.run_id, analysis.game.source_game_id)
            for run in self.runs
            for analysis in run.games
        }
        if replay_keys != set(self.observation_replay.derived_by_key()):
            raise ProfileEvidenceError(
                "captured profile performance and derived replay differ"
            )

    def derived_by_key(self):
        return self.observation_replay.derived_by_key()


_PROFILE_EVIDENCE_REPLAY_WITNESS_CAPTURE: ContextVar[
    list[_PlayerProfileEvidenceReplayWitness] | None
] = ContextVar("player_profile_evidence_replay_witness_capture", default=None)


@contextmanager
def _capture_player_profile_evidence_replay_witnesses() -> Iterator[
    list[_PlayerProfileEvidenceReplayWitness]
]:
    """Capture one finished artifact's source replay in a private call stack."""

    captured: list[_PlayerProfileEvidenceReplayWitness] = []
    token = _PROFILE_EVIDENCE_REPLAY_WITNESS_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _PROFILE_EVIDENCE_REPLAY_WITNESS_CAPTURE.reset(token)


def _record_player_profile_evidence_replay_witness(
    *,
    artifact: PlayerProfileEvidenceArtifact,
    runs: tuple[PersistedPerformanceRun, ...],
    observation_replay: _ProfileObservationReplayWitness,
) -> None:
    capture = _PROFILE_EVIDENCE_REPLAY_WITNESS_CAPTURE.get()
    if capture is None:
        return
    capture.append(
        _PlayerProfileEvidenceReplayWitness(
            artifact=artifact,
            runs=runs,
            observation_replay=observation_replay,
        )
    )


def render_player_profile_evidence_bytes(
    artifact: PlayerProfileEvidenceArtifact,
) -> bytes:
    """Render the exactly bounded canonical UTF-8 publication with one LF."""

    if not isinstance(artifact, PlayerProfileEvidenceArtifact):
        raise ProfileEvidenceError("artifact must be PlayerProfileEvidenceArtifact")
    rendered = (canonical_json(artifact.to_mapping()) + "\n").encode("utf-8")
    if len(rendered) > MAX_PROFILE_EVIDENCE_MAPPING_BYTES:
        raise ProfileEvidenceError(
            "profile evidence publication exceeds the fixed serialization bound"
        )
    return rendered


def _derived_rating_bounds(profile_bounds: ProfileAdapterBounds) -> PregameRatingBounds:
    return PregameRatingBounds(
        max_games=profile_bounds.max_games,
        max_observations=profile_bounds.max_games * 2,
        max_targets=profile_bounds.max_games * 2,
        max_candidate_checks=profile_bounds.max_games * 6,
    )


def build_player_profile_evidence(
    database_path: Path,
    *,
    selection: ProfileAdapterSelection,
    opening_book: OpeningBook,
    profile_bounds: ProfileAdapterBounds,
    rating_bounds: PregameRatingBounds | None = None,
) -> PlayerProfileEvidenceArtifact:
    """Strictly re-read and compose one exact per-player evidence artifact.

    The database is opened only through the existing query-only readers.  The
    selected performance runs are reconstructed a second time here so the
    artifact can independently bind their complete snapshot digests to the
    profile adapter's verified lineage and rated partition.
    """

    if not isinstance(selection, ProfileAdapterSelection):
        raise ProfileEvidenceError("selection must be ProfileAdapterSelection")
    if not isinstance(opening_book, OpeningBook):
        raise ProfileEvidenceError("opening_book must be OpeningBook")
    if not isinstance(profile_bounds, ProfileAdapterBounds):
        raise ProfileEvidenceError("profile_bounds must be ProfileAdapterBounds")
    if rating_bounds is not None and not isinstance(rating_bounds, PregameRatingBounds):
        raise ProfileEvidenceError("rating_bounds must be PregameRatingBounds or None")

    profile_batch, observation_replay = _read_player_profile_observations_with_replay(
        database_path,
        selection=selection,
        opening_book=opening_book,
        bounds=profile_bounds,
    )
    runs = read_persisted_performance_runs(
        database_path,
        run_ids=selection.source_run_ids,
        bounds=profile_bounds.replay_bounds(),
    )
    lineage_by_game = {
        item.source_game_id: item for item in profile_batch.verified_lineage
    }
    partition_by_game = {
        item.source_game_id: item for item in profile_batch.rated_partition.entries
    }
    replay_entries: list[ProfilePerformanceReplayEntry] = []
    analyses = []
    for run in runs:
        if (
            run.run_id not in selection.source_run_ids
            or run.username.casefold() != selection.tracked_username
            or run.engine.config_id != selection.expected_engine_config_id
        ):
            raise ProfileEvidenceError("re-read performance run differs from selection")
        for analysis in run.games:
            game = analysis.game
            lineage = lineage_by_game.get(game.source_game_id)
            partition_entry = partition_by_game.get(game.source_game_id)
            if lineage is None or partition_entry is None:
                raise ProfileEvidenceError("re-read game is absent from verified partition")
            replay_entries.append(
                ProfilePerformanceReplayEntry(
                    source_run_id=run.run_id,
                    source_game_id=game.source_game_id,
                    source_game_fingerprint=performance_game_fingerprint(game),
                    performance_snapshot_id=performance_analysis_digest(analysis),
                    engine_config_id=run.engine.config_id,
                    performance_run_recorded_at_utc=run.recorded_at_utc,
                    event_start_utc=game.start_time_utc,
                    game_end_utc=game.end_time_utc,
                    white_player_id=game.white_username.casefold(),
                    black_player_id=game.black_username.casefold(),
                    rated=game.rated,
                    profile_lineage_id=lineage.lineage_id,
                    rated_partition_entry_id=partition_entry.entry_id,
                )
            )
            analyses.append(analysis)
    replay = tuple(
        sorted(replay_entries, key=lambda item: (item.source_run_id, item.source_game_id))
    )
    if len(replay) != profile_batch.rated_partition.verified_game_count:
        raise ProfileEvidenceError("re-read performance selection is incomplete")

    included_ids = set(profile_batch.rated_partition.included_game_ids)
    included_analyses = tuple(
        analysis for analysis in analyses if analysis.game.source_game_id in included_ids
    )
    effective_rating_bounds = rating_bounds or _derived_rating_bounds(profile_bounds)
    included_count = len(included_analyses)
    if (
        effective_rating_bounds.max_games < included_count
        or effective_rating_bounds.max_observations < included_count * 2
        or effective_rating_bounds.max_targets < included_count * 2
        or effective_rating_bounds.max_candidate_checks < included_count * 6
    ):
        raise ProfileEvidenceError(
            "rating bounds cannot cover the complete rated inclusion set"
        )

    rating_observations = build_postgame_rating_observations(
        included_analyses,
        bounds=effective_rating_bounds,
    )
    retrospective = resolve_walk_forward_pregame_ratings(
        included_analyses,
        availability_policy=RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED,
        bounds=effective_rating_bounds,
    )
    operational = resolve_walk_forward_pregame_ratings(
        included_analyses,
        availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
        bounds=effective_rating_bounds,
    )
    artifact = PlayerProfileEvidenceArtifact(
        contract_version=PLAYER_PROFILE_EVIDENCE_CONTRACT_VERSION,
        profile_batch=profile_batch,
        performance_replay=replay,
        rating_observations=rating_observations,
        retrospective_ratings=retrospective,
        operational_ratings=operational,
    )
    # Enforce the exact full-mapping-plus-LF publication bound before the
    # public builder accepts and returns the composed artifact.
    render_player_profile_evidence_bytes(artifact)
    _record_player_profile_evidence_replay_witness(
        artifact=artifact,
        runs=runs,
        observation_replay=observation_replay,
    )
    return artifact


__all__ = [
    "MAX_PROFILE_EVIDENCE_MAPPING_BYTES",
    "PLAYER_PROFILE_EVIDENCE_CONTRACT_VERSION",
    "PROFILE_EVIDENCE_CLAIM_BOUNDARY_VERSION",
    "PlayerProfileEvidenceArtifact",
    "ProfileEvidenceError",
    "ProfilePerformanceReplayEntry",
    "build_player_profile_evidence",
    "render_player_profile_evidence_bytes",
]
