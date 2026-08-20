"""Strict target-event identity and descriptive matchup preparation.

This module stops immediately before probability scoring.  It distinguishes a
caller-declared scenario from a schedule record observed in an external source,
pins one exact online Chess.com context, resolves policy-specific pregame
ratings from two exact profile-evidence artifacts, and compiles one
chronological profile snapshot per player.

It deliberately does not import the matchup scorer, accept calibration
parameters, run an engine, use the network, or write a source database.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
from typing import Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_utc,
    utc_text,
)
from probability_lab.player_profiles import (
    NORMALIZED_CONTROL_POLICY,
    OpeningEvidence,
    OpeningStatus,
    PlayEnvironment,
    PlayerProfileConfig,
    PlayerProfileSnapshot,
    PlayerProfileTarget,
    ProfileColor,
    ProfileOutcome,
    compile_player_profile,
)
from probability_lab.pregame_ratings import (
    CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
    PregameRatingResolution,
    PregameRatingTarget,
    RatingAvailabilityPolicy,
    RatingScope,
    chesscom_normalized_control_id,
    chesscom_rating_competition_context_id,
    chesscom_rating_pool_id,
    pregame_rating_context_id,
    resolve_pregame_rating,
)
from probability_lab.profile_adapter import (
    PROFILE_COMPETITION_CONTEXT_ID,
    PROFILE_SOURCE_AUTHORITY_ID,
)
from probability_lab.profile_evidence import PlayerProfileEvidenceArtifact


CHESSCOM_TARGET_EVENT_CONTRACT_VERSION = "chesscom-target-event-v1"
PREPARED_MATCHUP_CONTRACT_VERSION = "prepared-chesscom-matchup-v1"
MATCHUP_PREPARATION_VERSION = "exact-two-profile-preparation-v1"
TARGET_EVENT_CLAIM_BOUNDARY_VERSION = (
    "declared-online-chesscom-scenario-no-schedule-authentication-v1"
)
MATCHUP_PREPARATION_CLAIM_BOUNDARY_VERSION = (
    "descriptive-preparation-caller-supplied-profile-evidence-no-probability-v2"
)
CALIBRATION_REQUIRED_BLOCKER = "fitted-frozen-calibration-artifact-required-v1"
TARGET_OPENING_NOT_OBSERVED_REASON = "target-opening-not-yet-observed"
MAX_TARGET_EVENT_BYTES = 1024 * 1024
MAX_PREPARED_MATCHUP_BYTES = 64 * 1024 * 1024

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_PLAYER_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,255}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class MatchupPreparationError(DomainValidationError):
    """Target identity or prepared evidence fails its exact contract."""


def _text(value: object, field_name: str, *, maximum: int = 4096) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise MatchupPreparationError(f"{field_name} must be nonempty canonical text")
    if len(value.encode("utf-8")) > maximum:
        raise MatchupPreparationError(f"{field_name} exceeds its byte bound")
    return value


def _identifier(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if _IDENTIFIER_RE.fullmatch(clean) is None:
        raise MatchupPreparationError(f"{field_name} must be an identifier")
    return clean


def _player_id(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if clean != clean.casefold() or _PLAYER_RE.fullmatch(clean) is None:
        raise MatchupPreparationError(
            f"{field_name} must be a casefolded Chess.com username"
        )
    return clean


def _sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise MatchupPreparationError(f"{field_name} must be lowercase SHA-256")
    return value


def _exact_keys(
    value: object,
    expected: frozenset[str],
    field_name: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise MatchupPreparationError(
            f"{field_name} must contain exactly {sorted(expected)}"
        )
    return value


def _reject_constant(value: str) -> object:
    raise MatchupPreparationError(f"non-finite JSON value is forbidden: {value}")


def _finite_json_float(value: str) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise MatchupPreparationError(f"non-finite JSON value is forbidden: {value}")
    return converted


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MatchupPreparationError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


class TargetEventEvidenceKind(str, Enum):
    DECLARED_SCENARIO = "declared-scenario"
    SOURCE_OBSERVED_SCHEDULED_EVENT = "source-observed-scheduled-event"


@dataclass(frozen=True, slots=True)
class DeclaredScenarioProvenance:
    """A bounded hypothetical declaration, never schedule-source evidence."""

    declaration_id: str
    declared_at_utc: datetime

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "declaration_id",
            _identifier(self.declaration_id, "declaration_id"),
        )
        require_utc(self.declared_at_utc, "declared_at_utc")

    @property
    def kind(self) -> TargetEventEvidenceKind:
        return TargetEventEvidenceKind.DECLARED_SCENARIO

    @property
    def observed_at_utc(self) -> datetime:
        return self.declared_at_utc

    def event_anchor_mapping(self) -> dict[str, str]:
        return {
            "declaration_id": self.declaration_id,
            "kind": self.kind.value,
        }

    def to_mapping(self) -> dict[str, str]:
        return {
            "declaration_id": self.declaration_id,
            "declared_at_utc": utc_text(self.declared_at_utc),
            "kind": self.kind.value,
        }


@dataclass(frozen=True, slots=True)
class SourceObservedScheduleProvenance:
    """One exact source record that actually asserted a scheduled event."""

    source_authority_id: str
    source_record_id: str
    source_payload_sha256: str
    source_retrieved_at_utc: datetime

    def __post_init__(self) -> None:
        for field_name in ("source_authority_id", "source_record_id"):
            object.__setattr__(
                self,
                field_name,
                _identifier(getattr(self, field_name), field_name),
            )
        object.__setattr__(
            self,
            "source_payload_sha256",
            _sha256(self.source_payload_sha256, "source_payload_sha256"),
        )
        require_utc(self.source_retrieved_at_utc, "source_retrieved_at_utc")

    @property
    def kind(self) -> TargetEventEvidenceKind:
        return TargetEventEvidenceKind.SOURCE_OBSERVED_SCHEDULED_EVENT

    @property
    def observed_at_utc(self) -> datetime:
        return self.source_retrieved_at_utc

    def event_anchor_mapping(self) -> dict[str, str]:
        return {
            "kind": self.kind.value,
            "source_authority_id": self.source_authority_id,
            "source_record_id": self.source_record_id,
        }

    def to_mapping(self) -> dict[str, str]:
        return {
            "kind": self.kind.value,
            "source_authority_id": self.source_authority_id,
            "source_payload_sha256": self.source_payload_sha256,
            "source_record_id": self.source_record_id,
            "source_retrieved_at_utc": utc_text(self.source_retrieved_at_utc),
        }


TargetEventProvenance = DeclaredScenarioProvenance | SourceObservedScheduleProvenance


@dataclass(frozen=True, slots=True)
class ChessComTargetEventArtifact:
    """One exact reciprocal online Chess.com target, without an outcome."""

    contract_version: str
    provenance: TargetEventProvenance
    event_start_utc: datetime
    white_player_id: str
    black_player_id: str
    rated: bool
    time_class: str
    time_control: str
    opening: OpeningEvidence

    def __post_init__(self) -> None:
        if self.contract_version != CHESSCOM_TARGET_EVENT_CONTRACT_VERSION:
            raise MatchupPreparationError("target-event contract version is unsupported")
        if not isinstance(
            self.provenance,
            (DeclaredScenarioProvenance, SourceObservedScheduleProvenance),
        ):
            raise MatchupPreparationError("target provenance must use one exact tagged type")
        if isinstance(self.provenance, SourceObservedScheduleProvenance):
            raise MatchupPreparationError(
                "source-observed schedule evidence is unavailable until a verified "
                "schedule-source adapter exists"
            )
        require_utc(self.event_start_utc, "event_start_utc")
        if self.provenance.observed_at_utc >= self.event_start_utc:
            raise MatchupPreparationError(
                "target provenance must be observed strictly before the event"
            )
        object.__setattr__(
            self,
            "white_player_id",
            _player_id(self.white_player_id, "white_player_id"),
        )
        object.__setattr__(
            self,
            "black_player_id",
            _player_id(self.black_player_id, "black_player_id"),
        )
        if self.white_player_id == self.black_player_id:
            raise MatchupPreparationError("target players must be distinct")
        if type(self.rated) is not bool:
            raise MatchupPreparationError("rated must be boolean")
        time_class = _identifier(self.time_class, "time_class")
        if time_class != time_class.casefold():
            raise MatchupPreparationError("time_class must be casefolded")
        object.__setattr__(self, "time_class", time_class)
        object.__setattr__(
            self,
            "time_control",
            _text(self.time_control, "time_control", maximum=256),
        )
        if not isinstance(self.opening, OpeningEvidence):
            raise MatchupPreparationError("opening must be OpeningEvidence")

    @property
    def normalized_control_id(self) -> str:
        return chesscom_normalized_control_id(
            time_class=self.time_class,
            time_control=self.time_control,
        )

    @property
    def rating_pool_id(self) -> str:
        return chesscom_rating_pool_id(self.time_class)

    @property
    def rating_competition_context_id(self) -> str:
        return chesscom_rating_competition_context_id(
            rules="chess",
            rated=self.rated,
        )

    @property
    def rating_scope(self) -> RatingScope:
        return RatingScope(
            source_authority_id=CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
            rating_pool_id=self.rating_pool_id,
            competition_context_id=self.rating_competition_context_id,
            environment=PlayEnvironment.ONLINE,
            normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
            normalized_control_id=self.normalized_control_id,
        )

    def _event_mapping(self) -> dict[str, object]:
        return {
            "contexts": {
                "normalized_control_id": self.normalized_control_id,
                "normalized_control_policy_id": NORMALIZED_CONTROL_POLICY,
                "profile_competition_context_id": PROFILE_COMPETITION_CONTEXT_ID,
                "profile_source_authority_id": PROFILE_SOURCE_AUTHORITY_ID,
                "rating_competition_context_id": self.rating_competition_context_id,
                "rating_pool_id": self.rating_pool_id,
                "rating_source_authority_id": CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
            },
            "environment": PlayEnvironment.ONLINE.value,
            "event_start_utc": utc_text(self.event_start_utc),
            "opening": self.opening.to_mapping(),
            "participants": {
                "black_player_id": self.black_player_id,
                "white_player_id": self.white_player_id,
            },
            "platform": "chesscom",
            "rated": self.rated,
            "rules": "chess",
            "time_class": self.time_class,
            "time_control": self.time_control,
        }

    @property
    def event_id(self) -> str:
        return semantic_id(
            "chesscom-target-event-v1",
            {
                "event": self._event_mapping(),
                "provenance_anchor": self.provenance.event_anchor_mapping(),
            },
        )

    def _claim_boundary_mapping(self) -> dict[str, object]:
        observed = isinstance(self.provenance, SourceObservedScheduleProvenance)
        return {
            "calibrated_matchup_probability_available": False,
            "declared_scenario_is_schedule_evidence": False,
            "environment": PlayEnvironment.ONLINE.value,
            "event_evidence_kind": self.provenance.kind.value,
            "otb_context_supported": False,
            "platform": "chesscom",
            "source_observed_scheduled_event": observed,
            "version": TARGET_EVENT_CLAIM_BOUNDARY_VERSION,
        }

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": self._claim_boundary_mapping(),
            "contract_version": self.contract_version,
            "event": self._event_mapping(),
            "event_id": self.event_id,
            "provenance": self.provenance.to_mapping(),
        }

    @property
    def artifact_id(self) -> str:
        return semantic_id("chesscom-target-event-artifact-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"artifact_id": self.artifact_id, **self._content_mapping()}


def _parse_opening(value: object) -> OpeningEvidence:
    row = _exact_keys(
        value,
        frozenset(
            {
                "opening_classifier_id",
                "opening_corpus_id",
                "opening_vocabulary_id",
                "reason",
                "status",
                "terminal_path",
            }
        ),
        "event.opening",
    )
    try:
        status = OpeningStatus(row["status"])
    except (TypeError, ValueError) as exc:
        raise MatchupPreparationError("event.opening.status is unsupported") from exc
    raw_path = row["terminal_path"]
    if not isinstance(raw_path, list) or any(not isinstance(item, str) for item in raw_path):
        raise MatchupPreparationError("event.opening.terminal_path must be a text array")
    reason = row["reason"]
    if reason is not None and not isinstance(reason, str):
        raise MatchupPreparationError("event.opening.reason must be text or null")
    try:
        return OpeningEvidence(
            status=status,
            opening_vocabulary_id=row["opening_vocabulary_id"],  # type: ignore[arg-type]
            opening_corpus_id=row["opening_corpus_id"],  # type: ignore[arg-type]
            opening_classifier_id=row["opening_classifier_id"],  # type: ignore[arg-type]
            terminal_path=tuple(raw_path),
            reason=reason,
        )
    except DomainValidationError as exc:
        raise MatchupPreparationError("event.opening is invalid") from exc


def _parse_provenance(value: object) -> TargetEventProvenance:
    if not isinstance(value, Mapping):
        raise MatchupPreparationError("provenance must be an object")
    kind = value.get("kind")
    try:
        parsed_kind = TargetEventEvidenceKind(kind)
    except (TypeError, ValueError) as exc:
        raise MatchupPreparationError("provenance.kind is unsupported") from exc
    try:
        if parsed_kind is TargetEventEvidenceKind.DECLARED_SCENARIO:
            row = _exact_keys(
                value,
                frozenset({"declaration_id", "declared_at_utc", "kind"}),
                "provenance",
            )
            return DeclaredScenarioProvenance(
                declaration_id=row["declaration_id"],  # type: ignore[arg-type]
                declared_at_utc=parse_utc_text(
                    row["declared_at_utc"],  # type: ignore[arg-type]
                    "provenance.declared_at_utc",
                ),
            )
        row = _exact_keys(
            value,
            frozenset(
                {
                    "kind",
                    "source_authority_id",
                    "source_payload_sha256",
                    "source_record_id",
                    "source_retrieved_at_utc",
                }
            ),
            "provenance",
        )
        return SourceObservedScheduleProvenance(
            source_authority_id=row["source_authority_id"],  # type: ignore[arg-type]
            source_record_id=row["source_record_id"],  # type: ignore[arg-type]
            source_payload_sha256=row["source_payload_sha256"],  # type: ignore[arg-type]
            source_retrieved_at_utc=parse_utc_text(
                row["source_retrieved_at_utc"],  # type: ignore[arg-type]
                "provenance.source_retrieved_at_utc",
            ),
        )
    except DomainValidationError as exc:
        if isinstance(exc, MatchupPreparationError):
            raise
        raise MatchupPreparationError("provenance is invalid") from exc


def parse_chesscom_target_event(value: object) -> ChessComTargetEventArtifact:
    """Parse an exact target mapping and recompute every derived identity."""

    root = _exact_keys(
        value,
        frozenset(
            {
                "artifact_id",
                "claim_boundary",
                "contract_version",
                "event",
                "event_id",
                "provenance",
            }
        ),
        "target event",
    )
    event = _exact_keys(
        root["event"],
        frozenset(
            {
                "contexts",
                "environment",
                "event_start_utc",
                "opening",
                "participants",
                "platform",
                "rated",
                "rules",
                "time_class",
                "time_control",
            }
        ),
        "event",
    )
    _exact_keys(
        root["claim_boundary"],
        frozenset(
            {
                "calibrated_matchup_probability_available",
                "declared_scenario_is_schedule_evidence",
                "environment",
                "event_evidence_kind",
                "otb_context_supported",
                "platform",
                "source_observed_scheduled_event",
                "version",
            }
        ),
        "claim_boundary",
    )
    _exact_keys(
        event["contexts"],
        frozenset(
            {
                "normalized_control_id",
                "normalized_control_policy_id",
                "profile_competition_context_id",
                "profile_source_authority_id",
                "rating_competition_context_id",
                "rating_pool_id",
                "rating_source_authority_id",
            }
        ),
        "event.contexts",
    )
    participants = _exact_keys(
        event["participants"],
        frozenset({"black_player_id", "white_player_id"}),
        "event.participants",
    )
    try:
        artifact = ChessComTargetEventArtifact(
            contract_version=root["contract_version"],  # type: ignore[arg-type]
            provenance=_parse_provenance(root["provenance"]),
            event_start_utc=parse_utc_text(
                event["event_start_utc"],  # type: ignore[arg-type]
                "event.event_start_utc",
            ),
            white_player_id=participants["white_player_id"],  # type: ignore[arg-type]
            black_player_id=participants["black_player_id"],  # type: ignore[arg-type]
            rated=event["rated"],  # type: ignore[arg-type]
            time_class=event["time_class"],  # type: ignore[arg-type]
            time_control=event["time_control"],  # type: ignore[arg-type]
            opening=_parse_opening(event["opening"]),
        )
    except DomainValidationError as exc:
        if isinstance(exc, MatchupPreparationError):
            raise
        raise MatchupPreparationError("target event is invalid") from exc
    if artifact.to_mapping() != dict(root):
        raise MatchupPreparationError(
            "target event disagrees with its exact derived identities or claim boundary"
        )
    return artifact


def render_chesscom_target_event(artifact: ChessComTargetEventArtifact) -> bytes:
    """Render bounded canonical UTF-8 JSON with exactly one trailing LF."""

    if not isinstance(artifact, ChessComTargetEventArtifact):
        raise MatchupPreparationError("artifact must be ChessComTargetEventArtifact")
    raw = (canonical_json(artifact.to_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_TARGET_EVENT_BYTES:
        raise MatchupPreparationError("rendered target event exceeds its byte bound")
    return raw


def _open_direct_parent(path: Path, *, label: str) -> int:
    """Pin a canonical path's parent without following component symlinks."""

    if not isinstance(path, Path) or not path.is_absolute():
        raise MatchupPreparationError(f"{label} path must be absolute")
    if path != path.resolve(strict=False):
        raise MatchupPreparationError(f"{label} path must be canonical and direct")
    if not path.name:
        raise MatchupPreparationError(f"{label} path must name a file")
    try:
        expected_parent = os.lstat(path.parent)
    except OSError as exc:
        raise MatchupPreparationError(f"{label} parent is unavailable") from exc
    if stat.S_ISLNK(expected_parent.st_mode) or not stat.S_ISDIR(
        expected_parent.st_mode
    ):
        raise MatchupPreparationError(f"{label} parent must be a direct directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        descriptor = os.open(path.anchor, flags)
        for component in path.parent.parts[1:]:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except BaseException:
                os.close(descriptor)
                raise
            os.close(descriptor)
            descriptor = child
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise MatchupPreparationError(
                f"{label} parent must be a direct directory"
            )
        if (
            metadata.st_dev != expected_parent.st_dev
            or metadata.st_ino != expected_parent.st_ino
        ):
            os.close(descriptor)
            raise MatchupPreparationError(
                f"{label} parent was rebound while being opened"
            )
        return descriptor
    except MatchupPreparationError:
        raise
    except OSError as exc:
        raise MatchupPreparationError(
            f"{label} parent cannot be opened directly"
        ) from exc


def _binding_matches(
    path: Path,
    *,
    parent_descriptor: int,
    file_metadata: os.stat_result,
    label: str,
) -> bool:
    """Rewalk the path and bind it to the pinned parent and opened file."""

    rebound_parent = _open_direct_parent(path, label=label)
    try:
        original_parent = os.fstat(parent_descriptor)
        current_parent = os.fstat(rebound_parent)
        if (
            current_parent.st_dev != original_parent.st_dev
            or current_parent.st_ino != original_parent.st_ino
        ):
            return False
        try:
            rebound = os.stat(
                path.name,
                dir_fd=rebound_parent,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return (
            stat.S_ISREG(rebound.st_mode)
            and rebound.st_dev == file_metadata.st_dev
            and rebound.st_ino == file_metadata.st_ino
            and rebound.st_mode == file_metadata.st_mode
            and rebound.st_size == file_metadata.st_size
            and rebound.st_mtime_ns == file_metadata.st_mtime_ns
        )
    finally:
        os.close(rebound_parent)


def _read_direct_file_at(
    parent_descriptor: int,
    name: str,
    *,
    maximum: int,
    label: str,
) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as exc:
        raise MatchupPreparationError(f"{label} cannot be opened directly") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise MatchupPreparationError(f"{label} must be a direct regular file")
        if stat.S_IMODE(before.st_mode) != 0o600:
            raise MatchupPreparationError(f"{label} must have mode 0600")
        if not 1 <= before.st_size <= maximum:
            raise MatchupPreparationError(f"{label} size is outside its bound")
        chunks: list[bytes] = []
        remaining = maximum + 1
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        if (
            len(raw) != before.st_size
            or after.st_dev != before.st_dev
            or after.st_ino != before.st_ino
            or after.st_mode != before.st_mode
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            raise MatchupPreparationError(f"{label} changed while being read")
        return raw, after
    finally:
        os.close(descriptor)


def _read_direct_file(path: Path, *, maximum: int, label: str) -> bytes:
    if not isinstance(path, Path) or not path.is_absolute():
        raise MatchupPreparationError(f"{label} path must be absolute")
    if path != path.resolve(strict=False):
        raise MatchupPreparationError(f"{label} path must be canonical and direct")
    parent_descriptor = _open_direct_parent(path, label=label)
    try:
        raw, metadata = _read_direct_file_at(
            parent_descriptor,
            path.name,
            maximum=maximum,
            label=label,
        )
        if not _binding_matches(
            path,
            parent_descriptor=parent_descriptor,
            file_metadata=metadata,
            label=label,
        ):
            raise MatchupPreparationError(
                f"{label} pathname was rebound while being read"
            )
        return raw
    finally:
        os.close(parent_descriptor)


def _load_json_bytes(raw: bytes, *, maximum: int, label: str) -> object:
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= maximum:
        raise MatchupPreparationError(f"{label} bytes are outside the bound")
    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_float=_finite_json_float,
        )
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        if isinstance(exc, MatchupPreparationError):
            raise
        raise MatchupPreparationError(f"{label} is not strict UTF-8 JSON") from exc


def load_chesscom_target_event(path: Path) -> ChessComTargetEventArtifact:
    """Load a direct mode-0600 canonical target artifact."""

    raw = _read_direct_file(path, maximum=MAX_TARGET_EVENT_BYTES, label="target event")
    value = _load_json_bytes(raw, maximum=MAX_TARGET_EVENT_BYTES, label="target event")
    artifact = parse_chesscom_target_event(value)
    if raw != render_chesscom_target_event(artifact):
        raise MatchupPreparationError(
            "target event must use canonical JSON plus exactly one LF"
        )
    return artifact


@dataclass(frozen=True, slots=True)
class MatchupPreparationReadiness:
    descriptive_profile_status: str
    rating_status: str
    missing_reasons: tuple[str, ...]
    calibrated_scoring_status: str
    calibrated_scoring_blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.descriptive_profile_status not in {"ready", "ready-with-missingness"}:
            raise MatchupPreparationError("descriptive profile status is unsupported")
        if self.rating_status not in {"complete", "partial", "missing"}:
            raise MatchupPreparationError("rating status is unsupported")
        if self.calibrated_scoring_status != "blocked":
            raise MatchupPreparationError("calibrated scoring must remain blocked")
        for field_name in ("missing_reasons", "calibrated_scoring_blockers"):
            value = getattr(self, field_name)
            if type(value) is not tuple:
                raise MatchupPreparationError(f"{field_name} must be an immutable tuple")
            normalized = tuple(_identifier(item, f"{field_name} item") for item in value)
            if tuple(sorted(set(normalized))) != normalized:
                raise MatchupPreparationError(f"{field_name} must be sorted and unique")
            object.__setattr__(self, field_name, normalized)
        if CALIBRATION_REQUIRED_BLOCKER not in self.calibrated_scoring_blockers:
            raise MatchupPreparationError("calibrated scoring lost its calibration blocker")
        if (not self.missing_reasons) != (self.descriptive_profile_status == "ready"):
            raise MatchupPreparationError(
                "descriptive status disagrees with explicit missingness"
            )

    def to_mapping(self) -> dict[str, object]:
        return {
            "calibrated_scoring_blockers": list(self.calibrated_scoring_blockers),
            "calibrated_scoring_status": self.calibrated_scoring_status,
            "descriptive_profile_status": self.descriptive_profile_status,
            "missing_reasons": list(self.missing_reasons),
            "rating_status": self.rating_status,
        }


def _snapshot_receipt(snapshot: PlayerProfileSnapshot) -> dict[str, object]:
    estimate_digest = semantic_id(
        "prepared-profile-estimate-set-v1",
        [item.to_mapping() for item in snapshot.estimates],
    )
    opening_digest = semantic_id(
        "prepared-profile-opening-frequency-set-v1",
        [item.to_mapping() for item in snapshot.opening_frequencies],
    )
    return {
        "comparable_context_observation_count": len(
            snapshot.comparable_context_observation_ids
        ),
        "eligible_observation_count": len(snapshot.eligible_observation_ids),
        "eligible_observation_ids": list(snapshot.eligible_observation_ids),
        "estimate_count": len(snapshot.estimates),
        "estimate_set_digest": estimate_digest,
        "excluded_counts": {
            "foreign_perspective": snapshot.foreign_perspective_count,
            "not_strictly_prior": snapshot.not_strictly_prior_count,
            "same_event": snapshot.same_event_count,
        },
        "input_observation_count": snapshot.input_observation_count,
        "opening_frequency_count": len(snapshot.opening_frequencies),
        "opening_frequency_set_digest": opening_digest,
        "profile_config_id": snapshot.config.config_id,
        "snapshot_id": snapshot.snapshot_id,
        "target_id": snapshot.target.target_id,
    }


def _side_missing_reasons(
    color: ProfileColor,
    resolution: PregameRatingResolution,
    snapshot: PlayerProfileSnapshot,
) -> tuple[str, ...]:
    prefix = color.value
    reasons: set[str] = set()
    if resolution.evidence is None:
        if resolution.missing_reason is None:
            raise MatchupPreparationError("missing target rating lost its typed reason")
        reasons.add(f"{prefix}-pregame-rating-{resolution.missing_reason.value}")
    if not snapshot.eligible_observation_ids:
        reasons.add(f"{prefix}-no-strictly-prior-profile-observations")
    if not snapshot.comparable_context_observation_ids:
        reasons.add(f"{prefix}-no-exact-control-color-profile-observations")
    return tuple(sorted(reasons))


def _derive_readiness(
    target: ChessComTargetEventArtifact,
    white_resolution: PregameRatingResolution,
    black_resolution: PregameRatingResolution,
    white_snapshot: PlayerProfileSnapshot,
    black_snapshot: PlayerProfileSnapshot,
) -> MatchupPreparationReadiness:
    reasons = set(
        _side_missing_reasons(ProfileColor.WHITE, white_resolution, white_snapshot)
    ) | set(_side_missing_reasons(ProfileColor.BLACK, black_resolution, black_snapshot))
    if target.opening.status is not OpeningStatus.CLASSIFIED:
        reasons.add(f"target-opening-{target.opening.status.value}")
    selected = sum(
        item.evidence is not None for item in (white_resolution, black_resolution)
    )
    rating_status = {0: "missing", 1: "partial", 2: "complete"}[selected]
    blockers = {CALIBRATION_REQUIRED_BLOCKER}
    if white_resolution.evidence is None:
        blockers.add("white-pregame-rating-required-v1")
    if black_resolution.evidence is None:
        blockers.add("black-pregame-rating-required-v1")
    return MatchupPreparationReadiness(
        descriptive_profile_status="ready" if not reasons else "ready-with-missingness",
        rating_status=rating_status,
        missing_reasons=tuple(sorted(reasons)),
        calibrated_scoring_status="blocked",
        calibrated_scoring_blockers=tuple(sorted(blockers)),
    )


def _profile_config(
    target: ChessComTargetEventArtifact,
    white_evidence: PlayerProfileEvidenceArtifact,
    black_evidence: PlayerProfileEvidenceArtifact,
    availability_policy: RatingAvailabilityPolicy,
) -> PlayerProfileConfig:
    white_vocabulary = white_evidence.profile_batch.vocabulary
    black_vocabulary = black_evidence.profile_batch.vocabulary
    if white_vocabulary != black_vocabulary:
        raise MatchupPreparationError(
            "profile artifacts do not share one exact metric/opening vocabulary"
        )
    if (
        target.opening.opening_vocabulary_id != white_vocabulary.opening_vocabulary_id
        or target.opening.opening_corpus_id != white_vocabulary.opening_corpus_id
        or target.opening.opening_classifier_id != white_vocabulary.opening_classifier_id
    ):
        raise MatchupPreparationError(
            "target opening identities disagree with the profile artifacts"
        )
    return PlayerProfileConfig(
        metric_vocabulary_id=white_vocabulary.metric_vocabulary_id,
        source_authority_id=PROFILE_SOURCE_AUTHORITY_ID,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=PROFILE_COMPETITION_CONTEXT_ID,
        rated=target.rated,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        rating_authority_id=target.rating_scope.source_authority_id,
        rating_pool_id=target.rating_scope.rating_pool_id,
        rating_context_id=pregame_rating_context_id(
            target.rating_scope,
            availability_policy,
        ),
        opening_vocabulary_id=white_vocabulary.opening_vocabulary_id,
        opening_corpus_id=white_vocabulary.opening_corpus_id,
        opening_classifier_id=white_vocabulary.opening_classifier_id,
        metric_specs=white_vocabulary.metric_specs,
    )


def _rating_resolution(
    evidence: PlayerProfileEvidenceArtifact,
    target: ChessComTargetEventArtifact,
    player_id: str,
    availability_policy: RatingAvailabilityPolicy,
) -> PregameRatingResolution:
    return resolve_pregame_rating(
        evidence.rating_observations,
        PregameRatingTarget(
            source_game_id=target.event_id,
            subject_player_id=player_id,
            event_start_utc=target.event_start_utc,
            scope=target.rating_scope,
        ),
        availability_policy=availability_policy,
    )


def _player_target(
    *,
    target: ChessComTargetEventArtifact,
    color: ProfileColor,
    availability_policy: RatingAvailabilityPolicy,
    white_resolution: PregameRatingResolution,
    black_resolution: PregameRatingResolution,
) -> PlayerProfileTarget:
    white = color is ProfileColor.WHITE
    player_id = target.white_player_id if white else target.black_player_id
    opponent_id = target.black_player_id if white else target.white_player_id
    player_resolution = white_resolution if white else black_resolution
    opponent_resolution = black_resolution if white else white_resolution
    return PlayerProfileTarget(
        target_id=semantic_id(
            "prepared-player-profile-target-v1",
            {
                "availability_policy": availability_policy.value,
                "color": color.value,
                "player_id": player_id,
                "target_event_id": target.event_id,
            },
        ),
        event_id=target.event_id,
        source_authority_id=PROFILE_SOURCE_AUTHORITY_ID,
        player_id=player_id,
        opponent_id=opponent_id,
        event_start_utc=target.event_start_utc,
        environment=PlayEnvironment.ONLINE,
        competition_context_id=PROFILE_COMPETITION_CONTEXT_ID,
        rated=target.rated,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=target.normalized_control_id,
        color=color,
        opening=target.opening,
        player_rating_evidence=player_resolution.evidence,
        opponent_rating_evidence=opponent_resolution.evidence,
    )


def _validate_shared_rating_game_facts(
    white_evidence: PlayerProfileEvidenceArtifact,
    black_evidence: PlayerProfileEvidenceArtifact,
) -> None:
    """Reconcile source facts when the two exact corpora overlap.

    The two players may have retrieved the same Chess.com game through
    different archive requests, so acquisition IDs, retrieval times, bundles,
    and provenance-sensitive fingerprints need not match.  The actual game and
    rating facts must.
    """

    def replay_facts(artifact: PlayerProfileEvidenceArtifact) -> dict[str, object]:
        return {
            item.source_game_id: {
                "black_player_id": item.black_player_id,
                "event_start_utc": utc_text(item.event_start_utc),
                "game_end_utc": utc_text(item.game_end_utc),
                "rated": item.rated,
                "white_player_id": item.white_player_id,
            }
            for item in artifact.performance_replay
        }

    white_replay = replay_facts(white_evidence)
    black_replay = replay_facts(black_evidence)
    shared_game_ids = set(white_replay) & set(black_replay)
    for game_id in shared_game_ids:
        if white_replay[game_id] != black_replay[game_id]:
            raise MatchupPreparationError(
                "shared source game facts disagree across profile artifacts"
            )

    def profile_facts(
        artifact: PlayerProfileEvidenceArtifact,
    ) -> dict[str, object]:
        return {
            item.event_id: item
            for item in artifact.profile_batch.observations
        }

    white_profiles = profile_facts(white_evidence)
    black_profiles = profile_facts(black_evidence)
    for game_id in shared_game_ids:
        event_id = semantic_id("chess-game-event-v1", {"source_game_id": game_id})
        white = white_profiles.get(event_id)
        black = black_profiles.get(event_id)
        if (white is None) != (black is None):
            raise MatchupPreparationError(
                "shared source game has inconsistent profile admission"
            )
        if white is None or black is None:
            continue
        reciprocal_outcome = (
            (white.outcome is ProfileOutcome.WIN and black.outcome is ProfileOutcome.LOSS)
            or (
                white.outcome is ProfileOutcome.LOSS
                and black.outcome is ProfileOutcome.WIN
            )
            or (
                white.outcome is ProfileOutcome.DRAW
                and black.outcome is ProfileOutcome.DRAW
            )
        )
        if (
            white.player_id != black.opponent_id
            or white.opponent_id != black.player_id
            or white.color is not black.color.opposite
            or not reciprocal_outcome
            or white.event_start_utc != black.event_start_utc
            or white.environment is not black.environment
            or white.competition_context_id != black.competition_context_id
            or white.rated is not black.rated
            or white.normalized_control_policy_id
            != black.normalized_control_policy_id
            or white.normalized_control_id != black.normalized_control_id
            or white.opening != black.opening
        ):
            raise MatchupPreparationError(
                "shared source profile game facts are not reciprocal"
            )

    def rating_facts(artifact: PlayerProfileEvidenceArtifact) -> dict[str, object]:
        grouped: dict[str, list[dict[str, object]]] = {}
        for item in artifact.rating_observations.observations:
            grouped.setdefault(item.source_game_id, []).append(
                {
                    "game_end_utc": utc_text(item.game_end_utc),
                    "game_start_utc": utc_text(item.game_start_utc),
                    "opponent_player_id": item.opponent_player_id,
                    "rated": item.rated,
                    "rules": item.rules,
                    "scope": item.scope.to_mapping(),
                    "subject_color": item.subject_color,
                    "subject_player_id": item.subject_player_id,
                    "time_class": item.time_class,
                    "time_control": item.time_control,
                    "value": item.value,
                }
            )
        return {
            game_id: tuple(sorted(rows, key=lambda row: str(row["subject_player_id"])))
            for game_id, rows in grouped.items()
        }

    white_ratings = rating_facts(white_evidence)
    black_ratings = rating_facts(black_evidence)
    for game_id in set(white_ratings) & set(black_ratings):
        if white_ratings[game_id] != black_ratings[game_id]:
            raise MatchupPreparationError(
                "shared source rating facts disagree across profile artifacts"
            )


def _derive_prepared_fields(
    white_evidence: PlayerProfileEvidenceArtifact,
    black_evidence: PlayerProfileEvidenceArtifact,
    target_event: ChessComTargetEventArtifact,
    availability_policy: RatingAvailabilityPolicy,
) -> tuple[
    PlayerProfileConfig,
    PregameRatingResolution,
    PregameRatingResolution,
    PlayerProfileSnapshot,
    PlayerProfileSnapshot,
    MatchupPreparationReadiness,
]:
    if not isinstance(white_evidence, PlayerProfileEvidenceArtifact) or not isinstance(
        black_evidence, PlayerProfileEvidenceArtifact
    ):
        raise MatchupPreparationError(
            "both inputs must be exact PlayerProfileEvidenceArtifact objects"
        )
    if not isinstance(target_event, ChessComTargetEventArtifact):
        raise MatchupPreparationError("target_event must be ChessComTargetEventArtifact")
    if not isinstance(availability_policy, RatingAvailabilityPolicy):
        raise MatchupPreparationError(
            "availability_policy must be RatingAvailabilityPolicy"
        )
    if white_evidence is black_evidence or white_evidence.artifact_id == black_evidence.artifact_id:
        raise MatchupPreparationError("white and black require distinct profile artifacts")
    if (
        white_evidence.profile_batch.selection.tracked_username
        != target_event.white_player_id
        or black_evidence.profile_batch.selection.tracked_username
        != target_event.black_player_id
    ):
        raise MatchupPreparationError(
            "profile artifact subjects disagree with the target colors"
        )
    if (
        white_evidence.profile_batch.selection.expected_rated is not target_event.rated
        or black_evidence.profile_batch.selection.expected_rated is not target_event.rated
    ):
        raise MatchupPreparationError(
            "profile rated partitions disagree with the target rated identity"
        )
    _validate_shared_rating_game_facts(white_evidence, black_evidence)
    config = _profile_config(
        target_event,
        white_evidence,
        black_evidence,
        availability_policy,
    )
    white_resolution = _rating_resolution(
        white_evidence,
        target_event,
        target_event.white_player_id,
        availability_policy,
    )
    black_resolution = _rating_resolution(
        black_evidence,
        target_event,
        target_event.black_player_id,
        availability_policy,
    )
    white_target = _player_target(
        target=target_event,
        color=ProfileColor.WHITE,
        availability_policy=availability_policy,
        white_resolution=white_resolution,
        black_resolution=black_resolution,
    )
    black_target = _player_target(
        target=target_event,
        color=ProfileColor.BLACK,
        availability_policy=availability_policy,
        white_resolution=white_resolution,
        black_resolution=black_resolution,
    )
    # Historical adapter observations deliberately retain absent rating fields.
    # Injecting mixed-control policy-specific ratings into them would violate the
    # profile config's single exact rating-pool/context binding.
    white_snapshot = compile_player_profile(
        white_evidence.profile_batch.observations,
        white_target,
        config,
    )
    black_snapshot = compile_player_profile(
        black_evidence.profile_batch.observations,
        black_target,
        config,
    )
    readiness = _derive_readiness(
        target_event,
        white_resolution,
        black_resolution,
        white_snapshot,
        black_snapshot,
    )
    return (
        config,
        white_resolution,
        black_resolution,
        white_snapshot,
        black_snapshot,
        readiness,
    )


@dataclass(frozen=True, slots=True)
class PreparedMatchup:
    """Reconstructable descriptive evidence immediately before model scoring."""

    contract_version: str
    target_event: ChessComTargetEventArtifact
    availability_policy: RatingAvailabilityPolicy
    profile_config: PlayerProfileConfig
    white_profile_evidence: PlayerProfileEvidenceArtifact = field(repr=False)
    black_profile_evidence: PlayerProfileEvidenceArtifact = field(repr=False)
    white_rating_resolution: PregameRatingResolution
    black_rating_resolution: PregameRatingResolution
    white_profile_snapshot: PlayerProfileSnapshot
    black_profile_snapshot: PlayerProfileSnapshot
    readiness: MatchupPreparationReadiness

    def __post_init__(self) -> None:
        if self.contract_version != PREPARED_MATCHUP_CONTRACT_VERSION:
            raise MatchupPreparationError("prepared matchup contract is unsupported")
        if not isinstance(self.target_event, ChessComTargetEventArtifact):
            raise MatchupPreparationError("prepared target event is invalid")
        if not isinstance(self.availability_policy, RatingAvailabilityPolicy):
            raise MatchupPreparationError("prepared availability policy is invalid")
        if not isinstance(self.profile_config, PlayerProfileConfig):
            raise MatchupPreparationError("prepared profile config is invalid")
        if not isinstance(self.readiness, MatchupPreparationReadiness):
            raise MatchupPreparationError("prepared readiness is invalid")
        if not all(
            isinstance(item, PlayerProfileEvidenceArtifact)
            for item in (self.white_profile_evidence, self.black_profile_evidence)
        ):
            raise MatchupPreparationError("prepared profile artifacts are invalid")
        if not all(
            isinstance(item, PregameRatingResolution)
            for item in (self.white_rating_resolution, self.black_rating_resolution)
        ):
            raise MatchupPreparationError("prepared rating resolutions are invalid")
        if not all(
            isinstance(item, PlayerProfileSnapshot)
            for item in (self.white_profile_snapshot, self.black_profile_snapshot)
        ):
            raise MatchupPreparationError("prepared profile snapshots are invalid")
        expected = _derive_prepared_fields(
            self.white_profile_evidence,
            self.black_profile_evidence,
            self.target_event,
            self.availability_policy,
        )
        actual = (
            self.profile_config,
            self.white_rating_resolution,
            self.black_rating_resolution,
            self.white_profile_snapshot,
            self.black_profile_snapshot,
            self.readiness,
        )
        if actual != expected:
            raise MatchupPreparationError(
                "prepared matchup disagrees with deterministic evidence reconstruction"
            )

    def _side_mapping(
        self,
        *,
        color: ProfileColor,
        evidence: PlayerProfileEvidenceArtifact,
        resolution: PregameRatingResolution,
        snapshot: PlayerProfileSnapshot,
    ) -> dict[str, object]:
        return {
            "color": color.value,
            "missing_reasons": list(_side_missing_reasons(color, resolution, snapshot)),
            "player_id": snapshot.player_id,
            "profile_evidence": {
                "artifact_id": evidence.artifact_id,
                "profile_batch_id": evidence.profile_batch.batch_id,
                "rated_partition_id": evidence.profile_batch.rated_partition.partition_id,
                "rating_observation_batch_id": evidence.rating_observations.batch_id,
            },
            "profile_snapshot_receipt": _snapshot_receipt(snapshot),
            "rating_resolution": {
                "resolution_id": resolution.resolution_id,
                **resolution.to_mapping(),
            },
        }

    @property
    def white_player_id(self) -> str:
        """The authoritative white username from the exact target artifact."""

        return self.target_event.white_player_id

    @property
    def black_player_id(self) -> str:
        """The authoritative black username from the exact target artifact."""

        return self.target_event.black_player_id

    def _content_mapping(self) -> dict[str, object]:
        return {
            "availability_policy": self.availability_policy.value,
            "claim_boundary": {
                "calibration_artifact_present": False,
                "calibrated_matchup_probability_available": False,
                "content_addressing_authenticates_profile_origin": False,
                "matchup_scoring_invoked": False,
                "profile_evidence_rebuilt_from_persisted_store": False,
                "profile_evidence_typed_graph_reconstructed": True,
                "source_database_write_performed": False,
                "version": MATCHUP_PREPARATION_CLAIM_BOUNDARY_VERSION,
            },
            "contract_version": self.contract_version,
            "preparation_version": MATCHUP_PREPARATION_VERSION,
            "profile_config": {
                "config_id": self.profile_config.config_id,
                **self.profile_config.to_mapping(),
            },
            "readiness": self.readiness.to_mapping(),
            "sides": {
                "black": self._side_mapping(
                    color=ProfileColor.BLACK,
                    evidence=self.black_profile_evidence,
                    resolution=self.black_rating_resolution,
                    snapshot=self.black_profile_snapshot,
                ),
                "white": self._side_mapping(
                    color=ProfileColor.WHITE,
                    evidence=self.white_profile_evidence,
                    resolution=self.white_rating_resolution,
                    snapshot=self.white_profile_snapshot,
                ),
            },
            "target_event": self.target_event.to_mapping(),
            "target_event_artifact_id": self.target_event.artifact_id,
            "target_event_id": self.target_event.event_id,
        }

    @property
    def artifact_id(self) -> str:
        return semantic_id("prepared-chesscom-matchup-v1", self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        """Return a complete compact receipt, reconstructable from exact inputs."""

        return {"artifact_id": self.artifact_id, **self._content_mapping()}


def prepare_player_matchup(
    white_evidence: PlayerProfileEvidenceArtifact,
    black_evidence: PlayerProfileEvidenceArtifact,
    *,
    target_event: ChessComTargetEventArtifact,
    availability_policy: RatingAvailabilityPolicy,
) -> PreparedMatchup:
    """Prepare supplied typed profile graphs, without authenticating their origin."""

    (
        config,
        white_resolution,
        black_resolution,
        white_snapshot,
        black_snapshot,
        readiness,
    ) = _derive_prepared_fields(
        white_evidence,
        black_evidence,
        target_event,
        availability_policy,
    )
    prepared = PreparedMatchup(
        contract_version=PREPARED_MATCHUP_CONTRACT_VERSION,
        target_event=target_event,
        availability_policy=availability_policy,
        profile_config=config,
        white_profile_evidence=white_evidence,
        black_profile_evidence=black_evidence,
        white_rating_resolution=white_resolution,
        black_rating_resolution=black_resolution,
        white_profile_snapshot=white_snapshot,
        black_profile_snapshot=black_snapshot,
        readiness=readiness,
    )
    validate_prepared_matchup(prepared)
    return prepared


def validate_prepared_matchup(prepared: PreparedMatchup) -> None:
    """Rebuild every nested resolution/snapshot/receipt from the exact inputs."""

    if not isinstance(prepared, PreparedMatchup):
        raise MatchupPreparationError("prepared must be PreparedMatchup")
    expected = _derive_prepared_fields(
        prepared.white_profile_evidence,
        prepared.black_profile_evidence,
        prepared.target_event,
        prepared.availability_policy,
    )
    actual = (
        prepared.profile_config,
        prepared.white_rating_resolution,
        prepared.black_rating_resolution,
        prepared.white_profile_snapshot,
        prepared.black_profile_snapshot,
        prepared.readiness,
    )
    if actual != expected:
        raise MatchupPreparationError(
            "prepared matchup disagrees with deterministic evidence reconstruction"
        )
    mapping = prepared.to_mapping()
    expected_id = semantic_id(
        "prepared-chesscom-matchup-v1",
        {key: value for key, value in mapping.items() if key != "artifact_id"},
    )
    if mapping["artifact_id"] != expected_id:
        raise MatchupPreparationError("prepared matchup semantic ID is inconsistent")


def render_prepared_matchup(prepared: PreparedMatchup) -> bytes:
    """Validate and render one bounded canonical prepared-matchup receipt."""

    validate_prepared_matchup(prepared)
    raw = (canonical_json(prepared.to_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_PREPARED_MATCHUP_BYTES:
        raise MatchupPreparationError("prepared matchup exceeds its byte bound")
    return raw


def validate_prepared_matchup_bytes(
    raw: bytes,
    *,
    white_evidence: PlayerProfileEvidenceArtifact,
    black_evidence: PlayerProfileEvidenceArtifact,
    target_event: ChessComTargetEventArtifact,
    availability_policy: RatingAvailabilityPolicy,
) -> PreparedMatchup:
    """Safely reuse bytes only by exact input reconstruction and byte comparison.

    This is intentionally not a trust-on-read object loader.  The compact
    receipt omits the complete profile corpora, so safe reuse must possess both
    original typed artifacts and reconstruct every nested receipt.
    """

    _load_json_bytes(
        raw,
        maximum=MAX_PREPARED_MATCHUP_BYTES,
        label="prepared matchup",
    )
    expected = prepare_player_matchup(
        white_evidence,
        black_evidence,
        target_event=target_event,
        availability_policy=availability_policy,
    )
    if raw != render_prepared_matchup(expected):
        raise MatchupPreparationError(
            "prepared matchup bytes differ from exact evidence reconstruction"
        )
    return expected


class PreparedMatchupWriteStatus(str, Enum):
    CREATED = "created"
    REUSED = "reused"


@dataclass(frozen=True, slots=True)
class PreparedMatchupWriteResult:
    status: PreparedMatchupWriteStatus
    path: Path
    artifact_id: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, PreparedMatchupWriteStatus):
            raise MatchupPreparationError("write status is invalid")
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise MatchupPreparationError("write result path must be absolute")
        if self.path != self.path.resolve(strict=False):
            raise MatchupPreparationError("write result path must be canonical and direct")
        _identifier(self.artifact_id, "artifact_id")
        _sha256(self.sha256, "sha256")
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= MAX_PREPARED_MATCHUP_BYTES
        ):
            raise MatchupPreparationError("write byte_count is outside the bound")


def _existing_prepared_bytes_at(
    parent_descriptor: int,
    name: str,
) -> tuple[bytes, os.stat_result] | None:
    try:
        return _read_direct_file_at(
            parent_descriptor,
            name,
            maximum=MAX_PREPARED_MATCHUP_BYTES,
            label="existing prepared matchup",
        )
    except MatchupPreparationError as exc:
        try:
            os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None
        except OSError:
            raise exc
        raise


def _unlink_created_file(
    parent_descriptor: int,
    name: str,
    expected: os.stat_result,
) -> None:
    """Remove only the inode created by this publication attempt."""

    try:
        current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    if current.st_dev == expected.st_dev and current.st_ino == expected.st_ino:
        os.unlink(name, dir_fd=parent_descriptor)
        os.fsync(parent_descriptor)


def write_prepared_matchup(
    path: Path,
    prepared: PreparedMatchup,
) -> PreparedMatchupWriteResult:
    """Publish canonical mode-0600 bytes without overwrite; exact reuse is safe."""

    if not isinstance(path, Path) or not path.is_absolute():
        raise MatchupPreparationError("prepared matchup output path must be absolute")
    if path != path.resolve(strict=False):
        raise MatchupPreparationError(
            "prepared matchup output path must be canonical and direct"
        )
    raw = render_prepared_matchup(prepared)
    digest = hashlib.sha256(raw).hexdigest()
    parent_descriptor = _open_direct_parent(path, label="prepared matchup output")
    temporary: str | None = None
    staging_descriptor: int | None = None
    created_metadata: os.stat_result | None = None
    status_value: PreparedMatchupWriteStatus
    try:
        existing = _existing_prepared_bytes_at(parent_descriptor, path.name)
        if existing is not None:
            existing_raw, existing_metadata = existing
            if existing_raw != raw:
                raise MatchupPreparationError(
                    "existing prepared matchup conflicts with the requested artifact"
                )
            if not _binding_matches(
                path,
                parent_descriptor=parent_descriptor,
                file_metadata=existing_metadata,
                label="existing prepared matchup",
            ):
                raise MatchupPreparationError(
                    "existing prepared matchup pathname was rebound"
                )
            return PreparedMatchupWriteResult(
                status=PreparedMatchupWriteStatus.REUSED,
                path=path,
                artifact_id=prepared.artifact_id,
                sha256=digest,
                byte_count=len(raw),
            )

        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                staging_descriptor = os.open(
                    candidate,
                    flags,
                    0o600,
                    dir_fd=parent_descriptor,
                )
            except FileExistsError:
                continue
            temporary = candidate
            break
        else:
            raise MatchupPreparationError(
                "cannot allocate a unique prepared matchup staging file"
            )
        try:
            view = memoryview(raw)
            written = 0
            while written < len(view):
                count = os.write(staging_descriptor, view[written:])
                if count <= 0:
                    raise MatchupPreparationError(
                        "prepared matchup staging write did not progress"
                    )
                written += count
            os.fsync(staging_descriptor)
            staged_metadata = os.fstat(staging_descriptor)
        except BaseException:
            os.close(staging_descriptor)
            staging_descriptor = None
            raise
        try:
            os.link(
                temporary,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            concurrent = _existing_prepared_bytes_at(parent_descriptor, path.name)
            if concurrent is None or concurrent[0] != raw:
                raise MatchupPreparationError(
                    "concurrent prepared matchup publication conflicts"
                )
            status_value = PreparedMatchupWriteStatus.REUSED
        else:
            created_metadata = os.stat(
                path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            current_staged_metadata = os.fstat(staging_descriptor)
            if (
                created_metadata.st_dev != staged_metadata.st_dev
                or created_metadata.st_ino != staged_metadata.st_ino
                or stat.S_IMODE(created_metadata.st_mode) != 0o600
                or created_metadata.st_size != len(raw)
                or current_staged_metadata.st_mode != staged_metadata.st_mode
                or current_staged_metadata.st_size != staged_metadata.st_size
                or current_staged_metadata.st_mtime_ns != staged_metadata.st_mtime_ns
                or created_metadata.st_mtime_ns != staged_metadata.st_mtime_ns
            ):
                raise MatchupPreparationError(
                    "prepared matchup publication changed its staged inode"
                )
            status_value = PreparedMatchupWriteStatus.CREATED
        os.unlink(temporary, dir_fd=parent_descriptor)
        temporary = None
        os.fsync(parent_descriptor)
        published = _existing_prepared_bytes_at(parent_descriptor, path.name)
        if published is None or published[0] != raw:
            raise MatchupPreparationError(
                "published prepared matchup failed exact byte verification"
            )
        if not _binding_matches(
            path,
            parent_descriptor=parent_descriptor,
            file_metadata=published[1],
            label="published prepared matchup",
        ):
            if created_metadata is not None:
                _unlink_created_file(
                    parent_descriptor,
                    path.name,
                    created_metadata,
                )
            raise MatchupPreparationError(
                "prepared matchup output parent or pathname was rebound"
            )
    except BaseException:
        if created_metadata is not None:
            _unlink_created_file(
                parent_descriptor,
                path.name,
                created_metadata,
            )
        raise
    finally:
        if staging_descriptor is not None:
            os.close(staging_descriptor)
        if temporary is not None:
            try:
                os.unlink(temporary, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        os.close(parent_descriptor)
    return PreparedMatchupWriteResult(
        status=status_value,
        path=path,
        artifact_id=prepared.artifact_id,
        sha256=digest,
        byte_count=len(raw),
    )


__all__ = [
    "CALIBRATION_REQUIRED_BLOCKER",
    "CHESSCOM_TARGET_EVENT_CONTRACT_VERSION",
    "ChessComTargetEventArtifact",
    "DeclaredScenarioProvenance",
    "MATCHUP_PREPARATION_CLAIM_BOUNDARY_VERSION",
    "MATCHUP_PREPARATION_VERSION",
    "MAX_PREPARED_MATCHUP_BYTES",
    "MAX_TARGET_EVENT_BYTES",
    "MatchupPreparationError",
    "MatchupPreparationReadiness",
    "PREPARED_MATCHUP_CONTRACT_VERSION",
    "PreparedMatchup",
    "PreparedMatchupWriteResult",
    "PreparedMatchupWriteStatus",
    "SourceObservedScheduleProvenance",
    "TARGET_EVENT_CLAIM_BOUNDARY_VERSION",
    "TARGET_OPENING_NOT_OBSERVED_REASON",
    "TargetEventEvidenceKind",
    "load_chesscom_target_event",
    "parse_chesscom_target_event",
    "prepare_player_matchup",
    "render_chesscom_target_event",
    "render_prepared_matchup",
    "validate_prepared_matchup",
    "validate_prepared_matchup_bytes",
    "write_prepared_matchup",
]
