"""Dry-run-first orchestration from one frozen cohort to matchup readiness.

This module deliberately stops before fitting or scoring.  It rebuilds two
profile-evidence artifacts from the frozen cohort, prepares one exact target,
and asks a narrow calibration adapter for a readiness artifact.  The default
adapter is imported lazily so the cohort/CLI boundary does not own calibration
internals.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Mapping, Protocol

from probability_lab.cohort import (
    CohortManifest,
    build_cohort_player_profile_evidence,
    load_cohort_manifest,
)
from probability_lab.domain import DomainValidationError
from probability_lab.matchup_preparation import (
    ChessComTargetEventArtifact,
    PreparedMatchup,
    load_chesscom_target_event,
    prepare_player_matchup,
    render_prepared_matchup,
    write_prepared_matchup,
)
from probability_lab.opening_classification import (
    OpeningBook,
    load_bundled_lichess_openings,
)
from probability_lab.player_profiles import PlayerProfileConfig
from probability_lab.pregame_ratings import RatingAvailabilityPolicy
from probability_lab.profile_evidence import PlayerProfileEvidenceArtifact


COHORT_MATCHUP_WORKFLOW_VERSION = "frozen-two-player-cohort-matchup-v1"
COHORT_MATCHUP_READINESS_CONTEXT_VERSION = "matchup-readiness-audit-context-v1"
READINESS_BASE_DRAW_PROBABILITY = 0.25
READINESS_DRAW_RATING_DECAY = 400.0
READINESS_OPENING_PRIOR_STRENGTH = 20.0
READINESS_MAX_ABS_LOGIT_ADJUSTMENT = 1.5
READINESS_MINIMUM_PROBABILITY = 1e-12
READINESS_MAX_SCORING_WORK = 250_000
_SEMANTIC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")


class CohortMatchupError(DomainValidationError):
    """The frozen cohort cannot truthfully produce this matchup preparation."""


class CalibrationReadinessArtifactLike(Protocol):
    @property
    def artifact_id(self) -> str: ...

    def to_mapping(self) -> Mapping[str, object]: ...


class CalibrationReadinessWriteResultLike(Protocol):
    @property
    def status(self) -> object: ...

    @property
    def path(self) -> Path: ...

    @property
    def artifact_id(self) -> str: ...

    @property
    def sha256(self) -> str: ...

    @property
    def byte_count(self) -> int: ...


class CalibrationReadinessAdapter(Protocol):
    """The only calibration surface the cohort workflow is allowed to call."""

    def assess(
        self,
        side_a_artifact: PlayerProfileEvidenceArtifact,
        side_b_artifact: PlayerProfileEvidenceArtifact,
        *,
        profile_config: PlayerProfileConfig,
        metric_names: tuple[str, ...],
        normalized_control_id: str,
    ) -> CalibrationReadinessArtifactLike: ...

    def render(self, artifact: CalibrationReadinessArtifactLike) -> bytes: ...

    def write(
        self,
        path: Path,
        artifact: CalibrationReadinessArtifactLike,
    ) -> CalibrationReadinessWriteResultLike: ...


class _DefaultCalibrationReadinessAdapter:
    """Late-bound adapter; it never fits coefficients or calls the scorer."""

    def assess(
        self,
        side_a_artifact: PlayerProfileEvidenceArtifact,
        side_b_artifact: PlayerProfileEvidenceArtifact,
        *,
        profile_config: PlayerProfileConfig,
        metric_names: tuple[str, ...],
        normalized_control_id: str,
    ) -> CalibrationReadinessArtifactLike:
        from probability_lab import matchup_calibration

        holdout = matchup_calibration.MatchupCalibrationHoldout.no_holdout()
        context = matchup_calibration.MatchupCalibrationContext.from_profile_config(
            profile_config,
            audit_context_id=COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
            normalized_control_id=normalized_control_id,
            base_draw_probability=READINESS_BASE_DRAW_PROBABILITY,
            draw_rating_decay=READINESS_DRAW_RATING_DECAY,
            opening_prior_strength=READINESS_OPENING_PRIOR_STRENGTH,
            max_abs_logit_adjustment=READINESS_MAX_ABS_LOGIT_ADJUSTMENT,
            minimum_probability=READINESS_MINIMUM_PROBABILITY,
            max_scoring_work=READINESS_MAX_SCORING_WORK,
        )
        return matchup_calibration.assess_profile_pair_calibration_readiness(
            side_a_artifact,
            side_b_artifact,
            profile_config=profile_config,
            metric_names=metric_names,
            context=context,
            holdout=holdout,
        )

    def render(self, artifact: CalibrationReadinessArtifactLike) -> bytes:
        from probability_lab import matchup_calibration

        return matchup_calibration.render_matchup_calibration_readiness_bytes(artifact)

    def write(
        self,
        path: Path,
        artifact: CalibrationReadinessArtifactLike,
    ) -> CalibrationReadinessWriteResultLike:
        from probability_lab import matchup_calibration

        return matchup_calibration.write_matchup_calibration_readiness_artifact(
            path,
            artifact,
        )


@dataclass(frozen=True, slots=True)
class CohortMatchupProfileReceipt:
    color: str
    username: str
    artifact_id: str
    verified_game_count: int
    included_game_count: int
    excluded_game_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "color": self.color,
            "excluded_game_count": self.excluded_game_count,
            "included_game_count": self.included_game_count,
            "username": self.username,
            "verified_game_count": self.verified_game_count,
        }


@dataclass(frozen=True, slots=True)
class CohortMatchupPublication:
    artifact_id: str
    path: Path
    status: str
    sha256: str
    byte_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "byte_count": self.byte_count,
            "path": str(self.path),
            "sha256": self.sha256,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class CohortMatchupResult:
    manifest_id: str
    target_event: ChessComTargetEventArtifact
    profiles: tuple[CohortMatchupProfileReceipt, CohortMatchupProfileReceipt]
    prepared: PreparedMatchup
    calibration_readiness: CalibrationReadinessArtifactLike
    metric_names: tuple[str, ...]
    write_outputs: bool
    prepared_publication: CohortMatchupPublication
    calibration_publication: CohortMatchupPublication

    @property
    def mode(self) -> str:
        return (
            "canonical-output-publication"
            if self.write_outputs
            else "dry-run-read-only"
        )

    def to_mapping(self) -> dict[str, object]:
        calibration = dict(self.calibration_readiness.to_mapping())
        calibration_summary = {
            "artifact_id": self.calibration_readiness.artifact_id,
            "blockers": calibration.get("blockers", []),
            "context": calibration.get("context"),
            "corpus_audit": calibration.get("corpus_audit", {}),
            "feature_row_builder_available": calibration.get(
                "feature_row_builder_available"
            ),
            "holdout": calibration.get("holdout"),
            "status": calibration.get("status"),
        }
        return {
            "calibration_readiness": calibration_summary,
            "manifest_id": self.manifest_id,
            "metric_names": list(self.metric_names),
            "mode": self.mode,
            "outputs": {
                "calibration_readiness": self.calibration_publication.to_mapping(),
                "prepared_matchup": self.prepared_publication.to_mapping(),
            },
            "permissions": {
                "database_writes": False,
                "derived_writes": False,
                "engine_process_started": False,
                "network_requests": 0,
                "output_write_permission": self.write_outputs,
                "profile_writes": False,
            },
            "source_trust": {
                "manifest_id": self.manifest_id,
                "prepared_artifact_authentication_requires_cohort_reconstruction": True,
                "profile_artifacts_loaded_from_output_files": False,
                "profiles_rebuilt_from_frozen_manifest": True,
            },
            "prepared_matchup": {
                "artifact_id": self.prepared.artifact_id,
                "readiness": self.prepared.readiness.to_mapping(),
            },
            "profiles": [item.to_mapping() for item in self.profiles],
            "target_event": {
                "artifact_id": self.target_event.artifact_id,
                "event_evidence_kind": self.target_event.provenance.kind.value,
                "event_id": self.target_event.event_id,
            },
            "readiness_context_version": COHORT_MATCHUP_READINESS_CONTEXT_VERSION,
            "workflow_version": COHORT_MATCHUP_WORKFLOW_VERSION,
        }


def _semantic_digest(value: str, field_name: str) -> str:
    if not isinstance(value, str) or _SEMANTIC_ID_RE.fullmatch(value) is None:
        raise CohortMatchupError(f"{field_name} is not a content-addressed identity")
    return value.rsplit(":", 1)[1]


def _calibration_metric_names(config: PlayerProfileConfig) -> tuple[str, ...]:
    """Freeze the admissible v1 set without consulting any outcomes."""

    if not isinstance(config, PlayerProfileConfig):
        raise CohortMatchupError("prepared profile config is invalid")
    names = tuple(
        sorted(spec.name for spec in config.all_metric_specs if spec.name != "score")
    )
    if not names or len(set(names)) != len(names):
        raise CohortMatchupError("calibration metric set is empty or ambiguous")
    return names


def _profile_receipt(
    color: str,
    artifact: PlayerProfileEvidenceArtifact,
) -> CohortMatchupProfileReceipt:
    return CohortMatchupProfileReceipt(
        color=color,
        username=artifact.profile_batch.selection.tracked_username,
        artifact_id=artifact.artifact_id,
        verified_game_count=artifact.verified_game_count,
        included_game_count=artifact.included_game_count,
        excluded_game_count=artifact.excluded_game_count,
    )


def _planned_publication(
    *,
    artifact_id: str,
    path: Path,
    raw: bytes,
) -> CohortMatchupPublication:
    return CohortMatchupPublication(
        artifact_id=artifact_id,
        path=path,
        status="not-requested",
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_count=len(raw),
    )


def _completed_publication(result: object) -> CohortMatchupPublication:
    status = getattr(result, "status")
    status_value = getattr(status, "value", status)
    return CohortMatchupPublication(
        artifact_id=getattr(result, "artifact_id"),
        path=getattr(result, "path"),
        status=str(status_value),
        sha256=getattr(result, "sha256"),
        byte_count=getattr(result, "byte_count"),
    )


def prepare_cohort_matchup(
    manifest: CohortManifest,
    target_event: ChessComTargetEventArtifact,
    *,
    write_outputs: bool = False,
    opening_book: OpeningBook | None = None,
) -> CohortMatchupResult:
    """Rebuild exactly two profiles, prepare a target, and stop at readiness."""

    if type(write_outputs) is not bool:
        raise CohortMatchupError("write_outputs must be boolean")
    if len(manifest.players) != 2:
        raise CohortMatchupError("cohort matchup requires exactly two manifest players")
    manifest_usernames = tuple(item.username for item in manifest.players)
    target_usernames = (target_event.white_player_id, target_event.black_player_id)
    if set(manifest_usernames) != set(target_usernames):
        raise CohortMatchupError(
            "target players must exactly equal the two manifest players"
        )

    book = opening_book or load_bundled_lichess_openings()
    evidence_by_username = {
        username: build_cohort_player_profile_evidence(
            manifest,
            username,
            opening_book=book,
        )
        for username in manifest_usernames
    }
    white_evidence = evidence_by_username[target_event.white_player_id]
    black_evidence = evidence_by_username[target_event.black_player_id]
    prepared = prepare_player_matchup(
        white_evidence,
        black_evidence,
        target_event=target_event,
        availability_policy=RatingAvailabilityPolicy.OPERATIONAL_SOURCE,
    )
    metric_names = _calibration_metric_names(prepared.profile_config)
    adapter = _DefaultCalibrationReadinessAdapter()
    readiness = adapter.assess(
        white_evidence,
        black_evidence,
        profile_config=prepared.profile_config,
        metric_names=metric_names,
        normalized_control_id=target_event.normalized_control_id,
    )

    prepared_path = manifest.output_directory / (
        f"prepared-matchup-{_semantic_digest(prepared.artifact_id, 'prepared artifact_id')}"
        ".json"
    )
    calibration_path = manifest.output_directory / (
        "matchup-calibration-readiness-"
        f"{_semantic_digest(readiness.artifact_id, 'calibration readiness artifact_id')}"
        ".json"
    )
    prepared_raw = render_prepared_matchup(prepared)
    calibration_raw = adapter.render(readiness)
    prepared_publication = _planned_publication(
        artifact_id=prepared.artifact_id,
        path=prepared_path,
        raw=prepared_raw,
    )
    calibration_publication = _planned_publication(
        artifact_id=readiness.artifact_id,
        path=calibration_path,
        raw=calibration_raw,
    )
    if write_outputs:
        prepared_publication = _completed_publication(
            write_prepared_matchup(prepared_path, prepared)
        )
        calibration_publication = _completed_publication(
            adapter.write(calibration_path, readiness)
        )

    return CohortMatchupResult(
        manifest_id=manifest.manifest_id,
        target_event=target_event,
        profiles=(
            _profile_receipt("white", white_evidence),
            _profile_receipt("black", black_evidence),
        ),
        prepared=prepared,
        calibration_readiness=readiness,
        metric_names=metric_names,
        write_outputs=write_outputs,
        prepared_publication=prepared_publication,
        calibration_publication=calibration_publication,
    )


def prepare_cohort_matchup_from_files(
    manifest_path: Path,
    target_event_path: Path,
    *,
    write_outputs: bool = False,
    opening_book: OpeningBook | None = None,
) -> CohortMatchupResult:
    """Strictly load the frozen inputs before running the read-only workflow."""

    if not isinstance(manifest_path, Path) or not manifest_path.is_absolute():
        raise CohortMatchupError("manifest path must be absolute")
    if not isinstance(target_event_path, Path) or not target_event_path.is_absolute():
        raise CohortMatchupError("target-event path must be absolute")
    manifest = load_cohort_manifest(manifest_path)
    target_event = load_chesscom_target_event(target_event_path)
    return prepare_cohort_matchup(
        manifest,
        target_event,
        write_outputs=write_outputs,
        opening_book=opening_book,
    )


__all__ = [
    "COHORT_MATCHUP_READINESS_CONTEXT_VERSION",
    "COHORT_MATCHUP_WORKFLOW_VERSION",
    "CohortMatchupError",
    "CohortMatchupProfileReceipt",
    "CohortMatchupPublication",
    "CohortMatchupResult",
    "prepare_cohort_matchup",
    "prepare_cohort_matchup_from_files",
]
