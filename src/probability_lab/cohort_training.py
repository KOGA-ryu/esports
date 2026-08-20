"""Frozen-cohort orchestration for chronological matchup feature rows.

This boundary rebuilds every player profile from one strict cohort manifest and
delegates coefficient-free, past-only row construction to
``probability_lab.matchup_training``.  It deliberately does not fit a model,
consume a holdout, score a target, start Stockfish, access the network, or write
to any source database.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import hashlib
from pathlib import Path
import re
from typing import Mapping, Protocol

from probability_lab.cohort import (
    CohortManifest,
    build_cohort_player_profile_evidence,
    load_cohort_manifest,
)
from probability_lab.cohort_matchup import (
    COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
    READINESS_BASE_DRAW_PROBABILITY,
    READINESS_DRAW_RATING_DECAY,
    READINESS_MAX_ABS_LOGIT_ADJUSTMENT,
    READINESS_MAX_SCORING_WORK,
    READINESS_MINIMUM_PROBABILITY,
    READINESS_OPENING_PRIOR_STRENGTH,
)
from probability_lab.domain import DomainValidationError, Outcome
from probability_lab.matchup_calibration import (
    MatchupCalibrationContext,
    MatchupCalibrationFeatureDefinition,
    MatchupCalibrationReadinessPolicy,
)
from probability_lab.matchup_training import (
    MatchupChronologyMode,
    MatchupDatasetPurpose,
    MatchupTrainingBounds,
    MatchupTrainingPolicy,
    MatchupTrainingWindow,
)
from probability_lab.opening_classification import (
    OpeningBook,
    load_bundled_lichess_openings,
)
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    PlayEnvironment,
    PlayerProfileConfig,
)
from probability_lab.pregame_ratings import (
    CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
    RatingScope,
    chesscom_normalized_control_id,
    chesscom_rating_competition_context_id,
    chesscom_rating_pool_id,
    pregame_rating_context_id,
)
from probability_lab.profile_adapter import (
    PROFILE_COMPETITION_CONTEXT_ID,
    PROFILE_SOURCE_AUTHORITY_ID,
)
from probability_lab.profile_evidence import PlayerProfileEvidenceArtifact


COHORT_TRAINING_WORKFLOW_VERSION = (
    "frozen-cohort-chronological-matchup-dataset-v1"
)
COHORT_TRAINING_RULES = "chess"
COHORT_TRAINING_RATED = True
_SEMANTIC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")


class CohortTrainingError(DomainValidationError):
    """The frozen cohort cannot truthfully produce the requested dataset."""


class CohortTrainingChronologyMode(str, Enum):
    """Stable operator-facing names for the two non-interchangeable timelines."""

    RETROSPECTIVE_RESEARCH = "retrospective-research"
    OPERATIONAL_REPLAY = "operational-replay"

    @property
    def training_mode(self) -> MatchupChronologyMode:
        return (
            MatchupChronologyMode.RETROSPECTIVE_RESEARCH
            if self is CohortTrainingChronologyMode.RETROSPECTIVE_RESEARCH
            else MatchupChronologyMode.OPERATIONAL_REPLAY
        )


class ChronologicalDatasetLike(Protocol):
    @property
    def dataset_id(self) -> str: ...

    def to_mapping(self) -> Mapping[str, object]: ...


class MatchupTrainingWriteResultLike(Protocol):
    @property
    def status(self) -> object: ...

    @property
    def path(self) -> Path: ...

    @property
    def dataset_id(self) -> str: ...

    @property
    def sha256(self) -> str: ...

    @property
    def byte_count(self) -> int: ...


class _DefaultMatchupTrainingAdapter:
    """Late-bound core adapter so the cohort boundary owns no row arithmetic."""

    def build(
        self,
        artifacts: tuple[PlayerProfileEvidenceArtifact, ...],
        *,
        profile_config: PlayerProfileConfig,
        features: tuple[MatchupCalibrationFeatureDefinition, ...],
        context: MatchupCalibrationContext,
        policy: MatchupTrainingPolicy,
        bounds: MatchupTrainingBounds,
    ) -> ChronologicalDatasetLike:
        from probability_lab import matchup_training

        return matchup_training.build_chronological_matchup_dataset(
            artifacts,
            profile_config=profile_config,
            features=features,
            context=context,
            policy=policy,
            bounds=bounds,
        )

    def render(self, dataset: ChronologicalDatasetLike) -> bytes:
        from probability_lab import matchup_training

        return matchup_training.render_chronological_matchup_dataset_bytes(dataset)

    def write(
        self,
        path: Path,
        dataset: ChronologicalDatasetLike,
    ) -> MatchupTrainingWriteResultLike:
        from probability_lab import matchup_training

        return matchup_training.write_chronological_matchup_dataset(path, dataset)


@dataclass(frozen=True, slots=True)
class CohortTrainingProfileReceipt:
    username: str
    artifact_id: str
    verified_game_count: int
    included_game_count: int
    excluded_game_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "excluded_game_count": self.excluded_game_count,
            "included_game_count": self.included_game_count,
            "username": self.username,
            "verified_game_count": self.verified_game_count,
        }


@dataclass(frozen=True, slots=True)
class CohortTrainingPublication:
    dataset_id: str
    path: Path
    status: str
    sha256: str
    byte_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "dataset_id": self.dataset_id,
            "path": str(self.path),
            "sha256": self.sha256,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class CohortTrainingResult:
    manifest_id: str
    chronology_mode: CohortTrainingChronologyMode
    profile_receipts: tuple[CohortTrainingProfileReceipt, ...]
    dataset: ChronologicalDatasetLike
    publication: CohortTrainingPublication
    write_output: bool

    @property
    def mode(self) -> str:
        return (
            "canonical-dataset-publication"
            if self.write_output
            else "dry-run-read-only"
        )

    def to_mapping(self) -> dict[str, object]:
        dataset = dict(self.dataset.to_mapping())
        counts_value = dataset.get("counts", {})
        counts = dict(counts_value) if isinstance(counts_value, Mapping) else {}
        blocker_counts_value = dataset.get("summary_blocker_counts", {})
        blocker_counts = (
            dict(blocker_counts_value)
            if isinstance(blocker_counts_value, Mapping)
            else {}
        )
        readiness_value = dataset.get("readiness", {})
        readiness = (
            dict(readiness_value) if isinstance(readiness_value, Mapping) else {}
        )
        candidate_count = int(
            readiness.get("candidate_count", counts.get("candidate_events", 0))
        )
        admitted_count = int(
            readiness.get("admitted_row_count", counts.get("admitted_rows", 0))
        )
        blocked_count = int(
            readiness.get(
                "blocked_candidate_count",
                max(0, candidate_count - admitted_count),
            )
        )
        next_gate = _development_fit_gate(dataset)
        policy_value = dataset.get("policy", {})
        context_value = dataset.get("context", {})
        features_value = dataset.get("features", [])
        return {
            "chronology_mode": self.chronology_mode.value,
            "dataset": {
                "blocker_counts": blocker_counts,
                "counts": counts,
                "dataset_id": self.dataset.dataset_id,
                "dispositions": {
                    "admitted": admitted_count,
                    "blocked": blocked_count,
                },
                "context": (
                    dict(context_value)
                    if isinstance(context_value, Mapping)
                    else {}
                ),
                "features": (
                    list(features_value) if isinstance(features_value, list) else []
                ),
                "policy": (
                    dict(policy_value) if isinstance(policy_value, Mapping) else {}
                ),
                "readiness": readiness,
            },
            "manifest_id": self.manifest_id,
            "mode": self.mode,
            "next_gate": next_gate,
            "output": self.publication.to_mapping(),
            "permissions": {
                "database_writes": False,
                "derived_writes": False,
                "engine_process_started": False,
                "fit_performed": False,
                "holdout_consumed": False,
                "network_requests": 0,
                "output_write_permission": self.write_output,
                "profile_writes": False,
                "scoring_performed": False,
            },
            "profiles": [item.to_mapping() for item in self.profile_receipts],
            "source_trust": {
                "manifest_id": self.manifest_id,
                "profile_artifacts_loaded_from_output_files": False,
                "profiles_rebuilt_from_frozen_manifest": True,
            },
            "workflow_version": COHORT_TRAINING_WORKFLOW_VERSION,
        }


def _development_fit_gate(dataset: Mapping[str, object]) -> dict[str, object]:
    """Report readiness arithmetic without fitting or constructing a fit input."""

    counts_value = dataset.get("counts", {})
    counts = dict(counts_value) if isinstance(counts_value, Mapping) else {}
    features_value = dataset.get("features", [])
    feature_count = len(features_value) if isinstance(features_value, list) else 0
    policy = MatchupCalibrationReadinessPolicy()
    required = policy.required_examples(feature_count)
    admitted = int(counts.get("admitted_rows", 0))
    candidates = int(counts.get("candidate_events", 0))
    outcomes_value = counts.get("outcomes", {})
    outcomes = dict(outcomes_value) if isinstance(outcomes_value, Mapping) else {}
    blockers = {
        "player_pair_dependence_not_audited",
        "sealed_holdout_partition_not_bound",
        "sealed_untouched_holdout_required",
    }
    no_paired_evidence_cells = int(
        counts.get("no_paired_evidence_feature_cells", 0)
    )
    incomplete_feature_rows = int(counts.get("incomplete_feature_rows", 0))
    if no_paired_evidence_cells or incomplete_feature_rows:
        blockers.add("incomplete_paired_feature_evidence")
    rows_value = dataset.get("rows")
    nonvarying_features: list[str] = []
    if not isinstance(rows_value, list):
        blockers.add("feature_variation_not_audited")
    else:
        feature_names = (
            tuple(
                item.get("metric_name")
                for item in features_value
                if isinstance(item, Mapping)
                and isinstance(item.get("metric_name"), str)
            )
            if isinstance(features_value, list)
            else ()
        )
        for name in feature_names:
            observed: set[object] = set()
            for row in rows_value:
                if not isinstance(row, Mapping):
                    continue
                feature_values = row.get("feature_values")
                if isinstance(feature_values, Mapping) and name in feature_values:
                    observed.add(feature_values[name])
            if len(observed) < 2:
                nonvarying_features.append(name)
        if nonvarying_features:
            blockers.add("nonvarying_development_features")
    if candidates < required:
        blockers.add("insufficient_reciprocal_examples")
    if admitted < required:
        blockers.add("insufficient_constructed_feature_rows")
    for outcome, blocker in (
        (Outcome.SIDE_A_WIN.value, "insufficient_side_a_wins"),
        (Outcome.DRAW.value, "insufficient_draws"),
        (Outcome.SIDE_B_WIN.value, "insufficient_side_b_wins"),
    ):
        if int(outcomes.get(outcome, 0)) < policy.minimum_each_outcome:
            blockers.add(blocker)
    return {
        "blockers": sorted(blockers),
        "development_fit_performed": False,
        "incomplete_feature_rows": incomplete_feature_rows,
        "minimum_each_outcome": policy.minimum_each_outcome,
        "no_paired_evidence_feature_cells": no_paired_evidence_cells,
        "nonvarying_feature_names": nonvarying_features,
        "required_example_count": required,
        "sealed_holdout_supplied": False,
        "status": "blocked" if blockers else "ready_for_separate_fit",
    }


def _semantic_digest(value: str, field_name: str) -> str:
    if not isinstance(value, str) or _SEMANTIC_ID_RE.fullmatch(value) is None:
        raise CohortTrainingError(f"{field_name} is not a content-addressed identity")
    return value.rsplit(":", 1)[1]


def _profile_config(
    artifacts: tuple[PlayerProfileEvidenceArtifact, ...],
    *,
    rating_scope: RatingScope,
    chronology_mode: MatchupChronologyMode,
) -> PlayerProfileConfig:
    if len(artifacts) < 2:
        raise CohortTrainingError("chronological training requires at least two profiles")
    vocabularies = tuple(item.profile_batch.vocabulary for item in artifacts)
    vocabulary = vocabularies[0]
    if any(item != vocabulary for item in vocabularies[1:]):
        raise CohortTrainingError(
            "profile artifacts do not share one exact metric/opening vocabulary"
        )
    return PlayerProfileConfig(
        metric_vocabulary_id=vocabulary.metric_vocabulary_id,
        source_authority_id=PROFILE_SOURCE_AUTHORITY_ID,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=PROFILE_COMPETITION_CONTEXT_ID,
        rated=COHORT_TRAINING_RATED,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        rating_authority_id=rating_scope.source_authority_id,
        rating_pool_id=rating_scope.rating_pool_id,
        rating_context_id=pregame_rating_context_id(
            rating_scope,
            chronology_mode.rating_policy,
        ),
        opening_vocabulary_id=vocabulary.opening_vocabulary_id,
        opening_corpus_id=vocabulary.opening_corpus_id,
        opening_classifier_id=vocabulary.opening_classifier_id,
        metric_specs=vocabulary.metric_specs,
    )


def _feature_definitions(
    profile_config: PlayerProfileConfig,
) -> tuple[MatchupCalibrationFeatureDefinition, ...]:
    features = tuple(
        sorted(
            (
                MatchupCalibrationFeatureDefinition.from_metric_spec(spec)
                for spec in profile_config.all_metric_specs
                if spec.name != "score"
            ),
            key=lambda item: item.metric_name,
        )
    )
    if not features:
        raise CohortTrainingError("chronological feature set cannot be empty")
    return features


def _rating_scope(*, time_class: str, time_control: str) -> RatingScope:
    normalized_control_id = chesscom_normalized_control_id(
        time_class=time_class,
        time_control=time_control,
    )
    return RatingScope(
        source_authority_id=CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
        rating_pool_id=chesscom_rating_pool_id(time_class),
        competition_context_id=chesscom_rating_competition_context_id(
            rules=COHORT_TRAINING_RULES,
            rated=COHORT_TRAINING_RATED,
        ),
        environment=PlayEnvironment.ONLINE,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=normalized_control_id,
    )


def _profile_receipt(
    artifact: PlayerProfileEvidenceArtifact,
) -> CohortTrainingProfileReceipt:
    return CohortTrainingProfileReceipt(
        username=artifact.profile_batch.selection.tracked_username,
        artifact_id=artifact.artifact_id,
        verified_game_count=artifact.verified_game_count,
        included_game_count=artifact.included_game_count,
        excluded_game_count=artifact.excluded_game_count,
    )


def _planned_publication(
    *,
    dataset_id: str,
    path: Path,
    raw: bytes,
) -> CohortTrainingPublication:
    return CohortTrainingPublication(
        dataset_id=dataset_id,
        path=path,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )


def _completed_publication(
    result: MatchupTrainingWriteResultLike,
) -> CohortTrainingPublication:
    status = result.status
    status_value = getattr(status, "value", status)
    return CohortTrainingPublication(
        dataset_id=result.dataset_id,
        path=result.path,
        status=str(status_value),
        sha256=result.sha256,
        byte_count=result.byte_count,
    )


def build_cohort_matchup_training_dataset(
    manifest: CohortManifest,
    *,
    chronology_mode: CohortTrainingChronologyMode,
    time_class: str,
    time_control: str,
    window_start_utc: datetime,
    window_end_utc: datetime,
    write_output: bool = False,
    opening_book: OpeningBook | None = None,
) -> CohortTrainingResult:
    """Rebuild all frozen profiles and construct coefficient-free rows only."""

    if not isinstance(chronology_mode, CohortTrainingChronologyMode):
        raise CohortTrainingError("chronology_mode must use a named cohort mode")
    if type(write_output) is not bool:
        raise CohortTrainingError("write_output must be boolean")
    if len(manifest.players) < 2:
        raise CohortTrainingError("chronological training requires at least two players")

    book = opening_book or load_bundled_lichess_openings()
    rebuilt = tuple(
        build_cohort_player_profile_evidence(
            manifest,
            player.username,
            opening_book=book,
        )
        for player in manifest.players
    )
    artifacts = tuple(sorted(rebuilt, key=lambda item: item.artifact_id))
    if len({item.artifact_id for item in artifacts}) != len(artifacts):
        raise CohortTrainingError("rebuilt profile artifacts must be distinct")

    core_mode = chronology_mode.training_mode
    rating_scope = _rating_scope(
        time_class=time_class,
        time_control=time_control,
    )
    profile_config = _profile_config(
        artifacts,
        rating_scope=rating_scope,
        chronology_mode=core_mode,
    )
    features = _feature_definitions(profile_config)
    context = MatchupCalibrationContext.from_profile_config(
        profile_config,
        audit_context_id=COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
        normalized_control_id=rating_scope.normalized_control_id,
        base_draw_probability=READINESS_BASE_DRAW_PROBABILITY,
        draw_rating_decay=READINESS_DRAW_RATING_DECAY,
        opening_prior_strength=READINESS_OPENING_PRIOR_STRENGTH,
        max_abs_logit_adjustment=READINESS_MAX_ABS_LOGIT_ADJUSTMENT,
        minimum_probability=READINESS_MINIMUM_PROBABILITY,
        max_scoring_work=READINESS_MAX_SCORING_WORK,
    )
    policy = MatchupTrainingPolicy(
        chronology_mode=core_mode,
        window=MatchupTrainingWindow(
            start_utc=window_start_utc,
            end_utc=window_end_utc,
            purpose=MatchupDatasetPurpose.DEVELOPMENT,
        ),
        rating_scope=rating_scope,
    )
    bounds = MatchupTrainingBounds()
    adapter = _DefaultMatchupTrainingAdapter()
    dataset = adapter.build(
        artifacts,
        profile_config=profile_config,
        features=features,
        context=context,
        policy=policy,
        bounds=bounds,
    )
    raw = adapter.render(dataset)
    digest = _semantic_digest(dataset.dataset_id, "dataset_id")
    output_path = manifest.output_directory / (
        f"matchup-chronological-dataset-{digest}.json"
    )
    publication = _planned_publication(
        dataset_id=dataset.dataset_id,
        path=output_path,
        raw=raw,
    )
    if write_output:
        publication = _completed_publication(adapter.write(output_path, dataset))

    return CohortTrainingResult(
        manifest_id=manifest.manifest_id,
        chronology_mode=chronology_mode,
        profile_receipts=tuple(_profile_receipt(item) for item in rebuilt),
        dataset=dataset,
        publication=publication,
        write_output=write_output,
    )


def build_cohort_matchup_training_dataset_from_file(
    manifest_path: Path,
    *,
    chronology_mode: CohortTrainingChronologyMode,
    time_class: str,
    time_control: str,
    window_start_utc: datetime,
    window_end_utc: datetime,
    write_output: bool = False,
    opening_book: OpeningBook | None = None,
) -> CohortTrainingResult:
    """Strictly load one frozen manifest before any profile reconstruction."""

    if not isinstance(manifest_path, Path) or not manifest_path.is_absolute():
        raise CohortTrainingError("manifest path must be absolute")
    manifest = load_cohort_manifest(manifest_path)
    return build_cohort_matchup_training_dataset(
        manifest,
        chronology_mode=chronology_mode,
        time_class=time_class,
        time_control=time_control,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
        write_output=write_output,
        opening_book=opening_book,
    )


__all__ = [
    "COHORT_TRAINING_WORKFLOW_VERSION",
    "CohortTrainingChronologyMode",
    "CohortTrainingError",
    "CohortTrainingProfileReceipt",
    "CohortTrainingPublication",
    "CohortTrainingResult",
    "build_cohort_matchup_training_dataset",
    "build_cohort_matchup_training_dataset_from_file",
]
