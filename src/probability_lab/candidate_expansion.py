"""Outcome-blind planning for expanding a frozen candidate-game corpus.

The planner consumes a fully source-replayed :class:`GameCandidateInventory`
and emits player-month acquisition units.  It never resolves those units,
contacts Chess.com, starts an engine, constructs training rows, or scores a
model.  Known overlap opportunities are limited to already-retained stable
game IDs.  They are counterfactual targets, not proof that a future counterpart
archive contains the game.  Everything about archive yield remains unknown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
from typing import Final, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.runtime_metrics import record_content_mapping_materialization, runtime_operation
from probability_lab.candidate_inventory import (
    CandidateGameEntry,
    CandidateInventoryError,
    GameCandidateInventory,
    validate_game_candidate_inventory,
)
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text


CANDIDATE_EXPANSION_PLAN_VERSION: Final = "chess-candidate-expansion-plan-v1"
CANDIDATE_EXPANSION_ARTIFACT_VERSION: Final = (
    "chess-candidate-expansion-plan-artifact-v1"
)
CANDIDATE_EXPANSION_POLICY_VERSION: Final = (
    "chess-candidate-expansion-policy-v1"
)
CANDIDATE_EXPANSION_OBJECTIVE: Final = (
    "known-overlap-opportunity-then-diversity-v1"
)
CANDIDATE_EXPANSION_CLAIM_BOUNDARY: Final = (
    "candidate-expansion-is-planning-not-acquisition-or-model-readiness-v1"
)
MAX_EXPANSION_GAMES: Final = 2_000
MAX_EXPANSION_UNITS: Final = 2_000
MAX_EXPANSION_EVIDENCE_REFERENCES: Final = 1_000_000
MAX_EXPANSION_ARTIFACT_BYTES: Final = 64 * 1024 * 1024
MAX_EXPANSION_JSON_DEPTH: Final = 32
MAX_EXPANSION_TEXT_BYTES: Final = 4_096
MAX_EXPANSION_POLICY_BYTES: Final = 128 * 1024
MAX_EXPANSION_RANK_WORK: Final = 100_000_000

_UNIT_DECISION_KEYS: Final = (
    "known_overlap_counterfactual_concentration",
    "known_reciprocal_overlap_opportunity_source_game_ids",
    "known_pair_ids",
    "known_player_ids",
    "marginal_reciprocal_overlap_opportunity_source_game_ids",
    "month",
    "neutral_history_gap_target_game_ids",
    "normalized_control_color_scopes",
    "player_id",
    "rank",
    "selection_status",
    "source_revision_status",
    "strictly_prior_target_game_ids",
    "unit_kind",
)

_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9-]*:[^\s:]+(?::[^\s]+)?$")
_PLAYER_RE = re.compile(r"^[^\s\x00]{1,128}$")
_MONTH_RE = re.compile(r"^[0-9]{4}-(0[1-9]|1[0-2])$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CandidateExpansionError(DomainValidationError):
    """An expansion policy, plan, or publication is unsafe or inconsistent."""


class ExpansionWriteStatus(str, Enum):
    CREATED = "created"
    REUSED = "reused"


def _strict_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise CandidateExpansionError(f"{field_name} must be boolean")
    return value


def _identified_mapping(
    prefix: str,
    id_key: str,
    content: Mapping[str, object],
) -> dict[str, object]:
    """Attach a semantic ID to one already-materialized mapping."""

    return {id_key: semantic_id(prefix, content), **content}


def _bounded_int(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
    maximum: int,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise CandidateExpansionError(
            f"{field_name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, field_name: str, *, maximum: int = MAX_EXPANSION_TEXT_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise CandidateExpansionError(f"{field_name} must be bounded canonical text")
    return value


def _identifier(value: object, field_name: str) -> str:
    text = _text(value, field_name)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise CandidateExpansionError(f"{field_name} is malformed")
    return text


def _player(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=128)
    if text != text.casefold() or _PLAYER_RE.fullmatch(text) is None:
        raise CandidateExpansionError(f"{field_name} must be a canonical player ID")
    return text


def _month(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=7)
    if _MONTH_RE.fullmatch(text) is None:
        raise CandidateExpansionError(f"{field_name} must be YYYY-MM")
    return text


def _typed_tuple(
    value: object,
    field_name: str,
    item_type: type,
    *,
    maximum: int,
    nonempty: bool = False,
) -> tuple:
    if type(value) is not tuple or len(value) > maximum or (nonempty and not value):
        raise CandidateExpansionError(f"{field_name} must be a bounded immutable tuple")
    if not all(isinstance(item, item_type) for item in value):
        raise CandidateExpansionError(f"{field_name} contains an invalid value")
    return value


def _canonical_text_tuple(
    value: object,
    field_name: str,
    *,
    maximum: int,
    validator=_text,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CandidateExpansionError(f"{field_name} must be a bounded tuple")
    observed = tuple(validator(item, f"{field_name} item") for item in value)
    if observed != tuple(sorted(set(observed))):
        raise CandidateExpansionError(f"{field_name} must be sorted and unique")
    return observed


def _strict_json(value: object, field_name: str, *, depth: int = 0) -> None:
    if depth > MAX_EXPANSION_JSON_DEPTH:
        raise CandidateExpansionError(f"{field_name} exceeds its JSON depth bound")
    if value is None or type(value) in {bool, int, str}:
        if isinstance(value, str) and len(value.encode("utf-8")) > MAX_EXPANSION_TEXT_BYTES:
            raise CandidateExpansionError(f"{field_name} contains oversized text")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CandidateExpansionError(f"{field_name} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        if len(value) > MAX_EXPANSION_UNITS * 8:
            raise CandidateExpansionError(f"{field_name} contains an oversized mapping")
        for key, member in value.items():
            _text(key, f"{field_name} key", maximum=256)
            _strict_json(member, field_name, depth=depth + 1)
        return
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_EXPANSION_EVIDENCE_REFERENCES:
            raise CandidateExpansionError(f"{field_name} contains an oversized collection")
        for member in value:
            _strict_json(member, field_name, depth=depth + 1)
        return
    raise CandidateExpansionError(f"{field_name} contains a non-JSON value")


@dataclass(frozen=True, slots=True)
class CandidateExpansionBounds:
    max_games: int = 400
    max_units: int = 512
    max_evidence_references: int = 250_000
    max_rank_work: int = MAX_EXPANSION_RANK_WORK
    max_artifact_bytes: int = MAX_EXPANSION_ARTIFACT_BYTES

    def __post_init__(self) -> None:
        _bounded_int(self.max_games, "max_games", minimum=1, maximum=MAX_EXPANSION_GAMES)
        _bounded_int(self.max_units, "max_units", minimum=1, maximum=MAX_EXPANSION_UNITS)
        _bounded_int(
            self.max_evidence_references,
            "max_evidence_references",
            minimum=1,
            maximum=MAX_EXPANSION_EVIDENCE_REFERENCES,
        )
        _bounded_int(
            self.max_artifact_bytes,
            "max_artifact_bytes",
            minimum=1,
            maximum=MAX_EXPANSION_ARTIFACT_BYTES,
        )
        _bounded_int(
            self.max_rank_work,
            "max_rank_work",
            minimum=1,
            maximum=MAX_EXPANSION_RANK_WORK,
        )

    @property
    def bounds_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-bounds-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "max_artifact_bytes": self.max_artifact_bytes,
            "max_evidence_references": self.max_evidence_references,
            "max_games": self.max_games,
            "max_rank_work": self.max_rank_work,
            "max_units": self.max_units,
        }


@dataclass(frozen=True, slots=True)
class CandidateExpansionPolicy:
    objective_id: str = CANDIDATE_EXPANSION_OBJECTIVE
    rated_targets_only: bool = True
    allowed_rules: tuple[str, ...] = ("chess",)
    allowed_time_classes: tuple[str, ...] = ("blitz", "bullet", "rapid")
    lookback_months: int = 1
    minimum_known_overlap_opportunities: int = 1
    max_selected_units: int = 14
    max_ranked_units: int = 256
    readiness_min_candidates: int = 200
    readiness_min_unique_players: int = 32
    readiness_min_unique_pairs: int = 40
    readiness_max_player_game_share_ppm: int = 500_000
    readiness_max_pair_game_share_ppm: int = 100_000
    sealed_holdout_partition_id: str | None = None
    dependence_policy_id: str | None = None
    contract_version: str = CANDIDATE_EXPANSION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_EXPANSION_POLICY_VERSION:
            raise CandidateExpansionError("expansion policy contract version is unsupported")
        if self.objective_id != CANDIDATE_EXPANSION_OBJECTIVE:
            raise CandidateExpansionError("expansion objective is unsupported")
        _strict_bool(self.rated_targets_only, "rated_targets_only")
        _canonical_text_tuple(self.allowed_rules, "allowed_rules", maximum=16)
        _canonical_text_tuple(
            self.allowed_time_classes,
            "allowed_time_classes",
            maximum=16,
        )
        _bounded_int(self.lookback_months, "lookback_months", maximum=12)
        _bounded_int(
            self.minimum_known_overlap_opportunities,
            "minimum_known_overlap_opportunities",
            minimum=1,
            maximum=MAX_EXPANSION_GAMES,
        )
        _bounded_int(
            self.max_selected_units,
            "max_selected_units",
            minimum=1,
            maximum=64,
        )
        _bounded_int(
            self.max_ranked_units,
            "max_ranked_units",
            minimum=1,
            maximum=MAX_EXPANSION_UNITS,
        )
        if self.max_selected_units > self.max_ranked_units:
            raise CandidateExpansionError("selected-unit cap exceeds ranked-unit cap")
        for name, maximum in (
            ("readiness_min_candidates", MAX_EXPANSION_GAMES),
            ("readiness_min_unique_players", MAX_EXPANSION_GAMES * 2),
            ("readiness_min_unique_pairs", MAX_EXPANSION_GAMES),
        ):
            _bounded_int(getattr(self, name), name, minimum=1, maximum=maximum)
        for name in (
            "readiness_max_player_game_share_ppm",
            "readiness_max_pair_game_share_ppm",
        ):
            _bounded_int(getattr(self, name), name, minimum=1, maximum=1_000_000)
        if self.sealed_holdout_partition_id is not None:
            raise CandidateExpansionError(
                "sealed holdout IDs require a typed replayable partition receipt"
            )
        if self.dependence_policy_id is not None:
            raise CandidateExpansionError(
                "dependence policy IDs require a typed replayable policy receipt"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "allowed_rules": list(self.allowed_rules),
            "allowed_time_classes": list(self.allowed_time_classes),
            "contract_version": self.contract_version,
            "dependence_policy_id": self.dependence_policy_id,
            "lookback_months": self.lookback_months,
            "max_ranked_units": self.max_ranked_units,
            "max_selected_units": self.max_selected_units,
            "minimum_known_overlap_opportunities": (
                self.minimum_known_overlap_opportunities
            ),
            "objective_id": self.objective_id,
            "rated_targets_only": self.rated_targets_only,
            "readiness_max_pair_game_share_ppm": self.readiness_max_pair_game_share_ppm,
            "readiness_max_player_game_share_ppm": self.readiness_max_player_game_share_ppm,
            "readiness_min_candidates": self.readiness_min_candidates,
            "readiness_min_unique_pairs": self.readiness_min_unique_pairs,
            "readiness_min_unique_players": self.readiness_min_unique_players,
            "sealed_holdout_partition_id": self.sealed_holdout_partition_id,
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(CANDIDATE_EXPANSION_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return _identified_mapping(
            CANDIDATE_EXPANSION_POLICY_VERSION,
            "policy_id",
            content,
        )


DEFAULT_CANDIDATE_EXPANSION_POLICY: Final = CandidateExpansionPolicy()


def parse_candidate_expansion_policy(value: object) -> CandidateExpansionPolicy:
    if type(value) is not dict:
        raise CandidateExpansionError("expansion policy must be an exact object")
    allowed = set(CandidateExpansionPolicy().__dataclass_fields__)
    keys = set(value)
    if keys != allowed:
        raise CandidateExpansionError(
            f"expansion policy must contain exactly {sorted(allowed)}"
        )
    raw_rules = value["allowed_rules"]
    raw_classes = value["allowed_time_classes"]
    if not isinstance(raw_rules, list) or not isinstance(raw_classes, list):
        raise CandidateExpansionError("expansion policy scopes must be JSON lists")
    normalized = dict(value)
    normalized["allowed_rules"] = tuple(raw_rules)
    normalized["allowed_time_classes"] = tuple(raw_classes)
    try:
        return CandidateExpansionPolicy(**normalized)  # type: ignore[arg-type]
    except TypeError as exc:
        raise CandidateExpansionError("expansion policy has invalid field types") from exc


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CandidateExpansionError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise CandidateExpansionError(f"non-finite JSON value is forbidden: {value}")


def load_candidate_expansion_policy(path: Path) -> CandidateExpansionPolicy:
    parent_fd: int | None = None
    try:
        try:
            parent_fd = _open_direct_parent(path)
            raw, metadata = _read_direct_at(
                parent_fd,
                path,
                MAX_EXPANSION_POLICY_BYTES,
            )
        except OSError as exc:
            raise CandidateExpansionError(
                "expansion policy cannot be opened directly"
            ) from exc
        if not raw:
            raise CandidateExpansionError("expansion policy must not be empty")
        try:
            parsed = json.loads(
                raw,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except CandidateExpansionError:
            raise
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            RecursionError,
            ValueError,
        ) as exc:
            raise CandidateExpansionError("expansion policy is not strict JSON") from exc
        _strict_json(parsed, "expansion policy")
        policy = parse_candidate_expansion_policy(parsed)
        if parent_fd is None or not _binding_matches(
            path,
            parent_fd,
            path.name,
            metadata,
        ):
            raise CandidateExpansionError(
                "expansion policy lost its final pathname binding"
            )
        return policy
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


@dataclass(frozen=True, slots=True)
class ExpansionEvidenceJustification:
    source_game_id: str
    event_start_utc: datetime
    game_end_utc: datetime
    player_id: str
    player_color: str
    counterpart_player_id: str
    unordered_pair_id: str
    normalized_control_id: str
    side_evidence_id: str
    acquisition_lineage_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.source_game_id, "justification source_game_id")
        _player(self.player_id, "justification player_id")
        _player(self.counterpart_player_id, "justification counterpart_player_id")
        if self.player_id == self.counterpart_player_id:
            raise CandidateExpansionError("justification players must differ")
        if self.player_color not in {"white", "black"}:
            raise CandidateExpansionError("justification color is unsupported")
        for value, name in (
            (self.unordered_pair_id, "justification unordered_pair_id"),
            (self.normalized_control_id, "justification normalized_control_id"),
            (self.side_evidence_id, "justification side_evidence_id"),
        ):
            _identifier(value, name)
        if (
            not isinstance(self.event_start_utc, datetime)
            or not isinstance(self.game_end_utc, datetime)
            or self.event_start_utc.tzinfo is None
            or self.game_end_utc.tzinfo is None
            or self.event_start_utc.utcoffset() != timezone.utc.utcoffset(self.event_start_utc)
            or self.game_end_utc.utcoffset() != timezone.utc.utcoffset(self.game_end_utc)
            or not self.event_start_utc < self.game_end_utc
        ):
            raise CandidateExpansionError("justification chronology is invalid")
        _canonical_text_tuple(
            self.acquisition_lineage_ids,
            "justification acquisition_lineage_ids",
            maximum=64,
            validator=_identifier,
        )
        if not self.acquisition_lineage_ids:
            raise CandidateExpansionError("justification requires retained evidence lineage")

    @property
    def justification_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-justification-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "acquisition_lineage_ids": list(self.acquisition_lineage_ids),
            "counterpart_player_id": self.counterpart_player_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "normalized_control_id": self.normalized_control_id,
            "player_color": self.player_color,
            "player_id": self.player_id,
            "side_evidence_id": self.side_evidence_id,
            "source_game_id": self.source_game_id,
            "unordered_pair_id": self.unordered_pair_id,
        }

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-expansion-justification-v1",
            "justification_id",
            content,
        )


@dataclass(frozen=True, slots=True)
class FrozenPlayerMonthAudit:
    player_id: str
    month: str
    bundle_ids: tuple[str, ...]
    source_game_ids: tuple[str, ...]
    acquisition_lineage_ids: tuple[str, ...]
    exclusion_reason: str

    def __post_init__(self) -> None:
        _player(self.player_id, "frozen player_id")
        _month(self.month, "frozen month")
        _canonical_text_tuple(
            self.bundle_ids,
            "frozen bundle_ids",
            maximum=64,
            validator=_identifier,
        )
        _canonical_text_tuple(
            self.source_game_ids,
            "frozen source_game_ids",
            maximum=MAX_EXPANSION_GAMES,
            validator=_identifier,
        )
        _canonical_text_tuple(
            self.acquisition_lineage_ids,
            "frozen acquisition_lineage_ids",
            maximum=MAX_EXPANSION_EVIDENCE_REFERENCES,
            validator=_identifier,
        )
        if not self.bundle_ids or not self.source_game_ids or not self.acquisition_lineage_ids:
            raise CandidateExpansionError("frozen player-month audit requires exact evidence")
        expected = (
            "already-frozen-exact-player-month"
            if len(self.bundle_ids) == 1
            else "already-frozen-multiple-exact-bundles-no-revision-preference"
        )
        if self.exclusion_reason != expected:
            raise CandidateExpansionError("frozen player-month exclusion reason is inconsistent")

    @property
    def audit_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-frozen-month-audit-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "acquisition_lineage_ids": list(self.acquisition_lineage_ids),
            "bundle_ids": list(self.bundle_ids),
            "exclusion_reason": self.exclusion_reason,
            "month": self.month,
            "player_id": self.player_id,
            "source_game_ids": list(self.source_game_ids),
        }

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-expansion-frozen-month-audit-v1",
            "audit_id",
            content,
        )


def _ratio_mapping(numerator: int, denominator: int) -> dict[str, int]:
    return {"denominator": denominator, "numerator": numerator}


@dataclass(frozen=True, slots=True)
class ExpansionConcentrationReceipt:
    reciprocal_game_count: int
    unique_player_count: int
    unique_pair_count: int
    largest_player_game_count: int
    largest_pair_game_count: int
    largest_player_game_share_numerator: int
    largest_player_game_share_denominator: int
    largest_pair_share_numerator: int
    largest_pair_share_denominator: int
    player_exposure_hhi_numerator: int
    player_exposure_hhi_denominator: int
    pair_hhi_numerator: int
    pair_hhi_denominator: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _bounded_int(
                getattr(self, name),
                f"concentration {name}",
                maximum=MAX_EXPANSION_EVIDENCE_REFERENCES**2,
            )
        if self.reciprocal_game_count == 0:
            if any(
                getattr(self, name) != 0
                for name in self.__dataclass_fields__
                if name != "reciprocal_game_count"
            ):
                raise CandidateExpansionError("empty concentration receipt must be all zero")
            return
        if (
            self.largest_player_game_share_denominator != self.reciprocal_game_count
            or self.largest_pair_share_denominator != self.reciprocal_game_count
            or self.player_exposure_hhi_denominator
            != (2 * self.reciprocal_game_count) ** 2
            or self.pair_hhi_denominator != self.reciprocal_game_count**2
            or self.unique_player_count < 2
            or self.unique_pair_count < 1
        ):
            raise CandidateExpansionError("concentration receipt denominators are inconsistent")

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-concentration-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "effective_sample_size_estimated": False,
            "independence_claimed": False,
            "largest_pair_game_count": self.largest_pair_game_count,
            "largest_pair_share": _ratio_mapping(
                self.largest_pair_share_numerator,
                self.largest_pair_share_denominator,
            ),
            "largest_player_game_count": self.largest_player_game_count,
            "largest_player_game_share": _ratio_mapping(
                self.largest_player_game_share_numerator,
                self.largest_player_game_share_denominator,
            ),
            "pair_hhi": _ratio_mapping(
                self.pair_hhi_numerator,
                self.pair_hhi_denominator,
            ),
            "player_exposure_hhi": _ratio_mapping(
                self.player_exposure_hhi_numerator,
                self.player_exposure_hhi_denominator,
            ),
            "raw_game_count": self.reciprocal_game_count,
            "unique_pair_count": self.unique_pair_count,
            "unique_player_count": self.unique_player_count,
        }


@dataclass(frozen=True, slots=True)
class CandidateExpansionUnit:
    rank: int
    player_id: str
    month: str
    unit_kind: str
    selection_status: str
    source_revision_status: str
    justifications: tuple[ExpansionEvidenceJustification, ...]
    known_reciprocal_overlap_opportunity_source_game_ids: tuple[str, ...]
    marginal_reciprocal_overlap_opportunity_source_game_ids: tuple[str, ...]
    known_player_ids: tuple[str, ...]
    known_pair_ids: tuple[str, ...]
    normalized_control_color_scopes: tuple[str, ...]
    neutral_history_gap_target_game_ids: tuple[str, ...]
    post_selection_rating_gap_target_game_ids: tuple[str, ...]
    strictly_prior_target_game_ids: tuple[str, ...]
    known_overlap_counterfactual_concentration: ExpansionConcentrationReceipt

    def __post_init__(self) -> None:
        _bounded_int(self.rank, "unit rank", minimum=1, maximum=MAX_EXPANSION_UNITS)
        _player(self.player_id, "unit player_id")
        _month(self.month, "unit month")
        if self.unit_kind not in {"observed-overlap-month", "strict-prior-lookback-month"}:
            raise CandidateExpansionError("unit kind is unsupported")
        if self.selection_status not in {
            "selected",
            "not-selected-cap",
            "not-selected-planning-only",
        }:
            raise CandidateExpansionError("unit selection status is unsupported")
        if self.source_revision_status != "exact-bundle-selection-required":
            raise CandidateExpansionError("unit source revision status is unsupported")
        justifications = _typed_tuple(
            self.justifications,
            "unit justifications",
            ExpansionEvidenceJustification,
            maximum=MAX_EXPANSION_GAMES,
            nonempty=True,
        )
        for item in justifications:
            item.__post_init__()
            if item.player_id != self.player_id:
                raise CandidateExpansionError("unit justification identifies another player")
        if tuple(item.source_game_id for item in justifications) != tuple(
            sorted({item.source_game_id for item in justifications})
        ):
            raise CandidateExpansionError("unit justifications must be game-canonical")
        for name in (
            "known_reciprocal_overlap_opportunity_source_game_ids",
            "marginal_reciprocal_overlap_opportunity_source_game_ids",
            "known_pair_ids",
            "neutral_history_gap_target_game_ids",
            "post_selection_rating_gap_target_game_ids",
            "strictly_prior_target_game_ids",
        ):
            _canonical_text_tuple(
                getattr(self, name),
                f"unit {name}",
                maximum=MAX_EXPANSION_GAMES,
                validator=_identifier,
            )
        _canonical_text_tuple(
            self.known_player_ids,
            "unit known_player_ids",
            maximum=MAX_EXPANSION_GAMES * 2,
            validator=_player,
        )
        _canonical_text_tuple(
            self.normalized_control_color_scopes,
            "unit normalized_control_color_scopes",
            maximum=MAX_EXPANSION_GAMES,
        )
        justification_ids = {item.source_game_id for item in justifications}
        if not set(
            self.known_reciprocal_overlap_opportunity_source_game_ids
        ) <= justification_ids:
            raise CandidateExpansionError(
                "known overlap opportunities lack retained justification"
            )
        if not set(
            self.marginal_reciprocal_overlap_opportunity_source_game_ids
        ) <= set(
            self.known_reciprocal_overlap_opportunity_source_game_ids
        ):
            raise CandidateExpansionError(
                "marginal games are not known overlap opportunities"
            )
        if self.unit_kind == "strict-prior-lookback-month":
            if (
                self.known_reciprocal_overlap_opportunity_source_game_ids
                or not self.strictly_prior_target_game_ids
            ):
                raise CandidateExpansionError(
                    "lookback units cannot claim known archive overlap"
                )
        elif self.strictly_prior_target_game_ids:
            raise CandidateExpansionError("overlap units cannot claim pregame lookback")
        if not isinstance(
            self.known_overlap_counterfactual_concentration,
            ExpansionConcentrationReceipt,
        ):
            raise CandidateExpansionError(
                "unit overlap counterfactual concentration must be typed"
            )
        self.known_overlap_counterfactual_concentration.__post_init__()

    @property
    def unit_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-unit-v1", self._content_mapping())

    def _decision_mapping(self) -> dict[str, object]:
        return {
            "known_overlap_counterfactual_concentration": (
                self.known_overlap_counterfactual_concentration.to_mapping()
            ),
            "known_reciprocal_overlap_opportunity_source_game_ids": list(
                self.known_reciprocal_overlap_opportunity_source_game_ids
            ),
            "known_pair_ids": list(self.known_pair_ids),
            "known_player_ids": list(self.known_player_ids),
            "marginal_reciprocal_overlap_opportunity_source_game_ids": list(
                self.marginal_reciprocal_overlap_opportunity_source_game_ids
            ),
            "month": self.month,
            "neutral_history_gap_target_game_ids": list(
                self.neutral_history_gap_target_game_ids
            ),
            "normalized_control_color_scopes": list(
                self.normalized_control_color_scopes
            ),
            "player_id": self.player_id,
            "rank": self.rank,
            "selection_status": self.selection_status,
            "source_revision_status": self.source_revision_status,
            "strictly_prior_target_game_ids": list(self.strictly_prior_target_game_ids),
            "unit_kind": self.unit_kind,
        }

    def _content_mapping(self) -> dict[str, object]:
        return {
            **self._decision_mapping(),
            "claim_boundary": {
                "counterpart_archive_presence_confirmed": False,
                "expected_model_gain_computed": False,
                "guaranteed_new_candidate_games": 0,
                "guaranteed_new_eligible_candidates": 0,
                "guaranteed_operational_repairs": 0,
                "known_overlap_opportunity_status": (
                    "conditional-on-exact-counterpart-bundle-confirmation"
                ),
                "operational_repair_status": "impossible-posthoc",
                "projected_archive_yield": "unknown-not-estimated",
                "projected_feature_repairs": "unknown-not-estimated",
                "projected_history_repairs": "unknown-not-estimated",
                "projected_rating_repairs": "unknown-not-estimated",
            },
            "justifications": [item.to_mapping() for item in self.justifications],
            "post_selection_rating_gap_target_game_ids": list(
                self.post_selection_rating_gap_target_game_ids
            ),
        }

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-expansion-unit-v1",
            "unit_id",
            content,
        )


@dataclass(frozen=True, slots=True)
class CandidateExpansionSplitReadinessAudit:
    current_candidate_count: int
    current_unique_player_count: int
    current_unique_pair_count: int
    chronology_start_utc: datetime
    chronology_end_utc: datetime
    control_candidate_counts: tuple[tuple[str, int], ...]
    concentration: ExpansionConcentrationReceipt
    planning_ready: bool
    split_ready: bool
    fit_unlock: bool
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        _bounded_int(
            self.current_candidate_count,
            "readiness candidate count",
            maximum=MAX_EXPANSION_GAMES,
        )
        _bounded_int(
            self.current_unique_player_count,
            "readiness unique player count",
            maximum=MAX_EXPANSION_GAMES * 2,
        )
        _bounded_int(
            self.current_unique_pair_count,
            "readiness unique pair count",
            maximum=MAX_EXPANSION_GAMES,
        )
        if (
            not isinstance(self.chronology_start_utc, datetime)
            or not isinstance(self.chronology_end_utc, datetime)
            or self.chronology_start_utc.tzinfo is None
            or self.chronology_end_utc.tzinfo is None
            or self.chronology_start_utc > self.chronology_end_utc
        ):
            raise CandidateExpansionError("readiness chronology is invalid")
        if type(self.control_candidate_counts) is not tuple or len(
            self.control_candidate_counts
        ) > 64:
            raise CandidateExpansionError("readiness controls must be bounded")
        if self.control_candidate_counts != tuple(
            sorted(self.control_candidate_counts)
        ) or any(
            type(item) is not tuple
            or len(item) != 2
            or not isinstance(item[0], str)
            or isinstance(item[1], bool)
            or not isinstance(item[1], int)
            or item[1] < 0
            for item in self.control_candidate_counts
        ):
            raise CandidateExpansionError("readiness controls must be canonical counts")
        if not isinstance(self.concentration, ExpansionConcentrationReceipt):
            raise CandidateExpansionError("readiness concentration must be typed")
        self.concentration.__post_init__()
        for name in ("planning_ready", "split_ready", "fit_unlock"):
            _strict_bool(getattr(self, name), f"readiness {name}")
        _canonical_text_tuple(self.blockers, "readiness blockers", maximum=64)
        if self.split_ready or self.fit_unlock:
            raise CandidateExpansionError("expansion planning cannot unlock a split or fit")

    @property
    def audit_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-split-readiness-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {
            "blockers": list(self.blockers),
            "chronology_end_utc": utc_text(self.chronology_end_utc),
            "chronology_start_utc": utc_text(self.chronology_start_utc),
            "concentration": self.concentration.to_mapping(),
            "control_candidate_counts": {
                key: count for key, count in self.control_candidate_counts
            },
            "current_candidate_count": self.current_candidate_count,
            "current_unique_pair_count": self.current_unique_pair_count,
            "current_unique_player_count": self.current_unique_player_count,
            "effective_sample_size_estimated": False,
            "fit_unlock": self.fit_unlock,
            "planning_ready": self.planning_ready,
            "split_ready": self.split_ready,
        }


@dataclass(frozen=True, slots=True)
class _UnitSeed:
    player_id: str
    month: str
    unit_kind: str
    justifications: tuple[ExpansionEvidenceJustification, ...]
    known_overlap_opportunity_game_ids: tuple[str, ...]
    history_gap_ids: tuple[str, ...]
    rating_gap_ids: tuple[str, ...]
    strictly_prior_target_ids: tuple[str, ...]


def _entry_month(entry: CandidateGameEntry) -> str:
    return f"{entry.event_start_utc.year:04d}-{entry.event_start_utc.month:02d}"


def _subtract_months(value: str, amount: int) -> str:
    year, month = (int(item) for item in value.split("-"))
    index = year * 12 + month - 1 - amount
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _month_end_utc(value: str) -> datetime:
    return parse_utc_text(f"{_subtract_months(value, -1)}-01T00:00:00Z")


def _entry_side(entry: CandidateGameEntry, player_id: str):
    return next(
        item
        for item in entry.perspectives
        if item.side_evidence.player_id == player_id
    )


def _neutral_prior_exists(
    entries: tuple[CandidateGameEntry, ...],
    *,
    target: CandidateGameEntry,
    player_id: str,
    color: str,
    normalized_control_id: str,
    policy: CandidateExpansionPolicy,
) -> bool:
    for prior in entries:
        if prior.source_game_id == target.source_game_id:
            continue
        if (
            prior.game_end_utc >= target.event_start_utc
            or not prior.rated
            or prior.rules not in policy.allowed_rules
            or prior.time_class not in policy.allowed_time_classes
            or prior.normalized_control_id != normalized_control_id
        ):
            continue
        if color == "white" and prior.white_player_id == player_id:
            return True
        if color == "black" and prior.black_player_id == player_id:
            return True
    return False


def _justification(entry: CandidateGameEntry, player_id: str) -> ExpansionEvidenceJustification:
    if entry.white_player_id == player_id:
        color = "white"
        counterpart = entry.black_player_id
        perspective = entry.perspectives[0]
    elif entry.black_player_id == player_id:
        color = "black"
        counterpart = entry.white_player_id
        perspective = entry.perspectives[1]
    else:
        raise CandidateExpansionError("unit player is absent from its justification")
    return ExpansionEvidenceJustification(
        source_game_id=entry.source_game_id,
        event_start_utc=entry.event_start_utc,
        game_end_utc=entry.game_end_utc,
        player_id=player_id,
        player_color=color,
        counterpart_player_id=counterpart,
        unordered_pair_id=entry.unordered_pair_id,
        normalized_control_id=entry.normalized_control_id,
        side_evidence_id=perspective.side_evidence.side_evidence_id,
        acquisition_lineage_ids=tuple(
            sorted(item.lineage_id for item in entry.acquisition_lineages)
        ),
    )


def _concentration_receipt(
    source_game_ids: set[str],
    entry_by_id: Mapping[str, CandidateGameEntry],
) -> ExpansionConcentrationReceipt:
    if not source_game_ids:
        return ExpansionConcentrationReceipt(*(0 for _ in range(13)))
    player_counts: dict[str, int] = {}
    pair_counts: dict[str, int] = {}
    for source_game_id in source_game_ids:
        entry = entry_by_id[source_game_id]
        for player_id in (entry.white_player_id, entry.black_player_id):
            player_counts[player_id] = player_counts.get(player_id, 0) + 1
        pair_counts[entry.unordered_pair_id] = pair_counts.get(entry.unordered_pair_id, 0) + 1
    game_count = len(source_game_ids)
    player_total = 2 * game_count
    return ExpansionConcentrationReceipt(
        reciprocal_game_count=game_count,
        unique_player_count=len(player_counts),
        unique_pair_count=len(pair_counts),
        largest_player_game_count=max(player_counts.values()),
        largest_pair_game_count=max(pair_counts.values()),
        largest_player_game_share_numerator=max(player_counts.values()),
        largest_player_game_share_denominator=game_count,
        largest_pair_share_numerator=max(pair_counts.values()),
        largest_pair_share_denominator=game_count,
        player_exposure_hhi_numerator=sum(item * item for item in player_counts.values()),
        player_exposure_hhi_denominator=player_total * player_total,
        pair_hhi_numerator=sum(item * item for item in pair_counts.values()),
        pair_hhi_denominator=game_count * game_count,
    )


def _receipt_fractions(value: ExpansionConcentrationReceipt) -> tuple[Fraction, ...]:
    if value.reciprocal_game_count == 0:
        return (Fraction(0), Fraction(0), Fraction(0), Fraction(0))
    return (
        Fraction(value.pair_hhi_numerator, value.pair_hhi_denominator),
        Fraction(
            value.player_exposure_hhi_numerator,
            value.player_exposure_hhi_denominator,
        ),
        Fraction(value.largest_pair_share_numerator, value.largest_pair_share_denominator),
        Fraction(
            value.largest_player_game_share_numerator,
            value.largest_player_game_share_denominator,
        ),
    )


def _frozen_month_audits(
    entries: tuple[CandidateGameEntry, ...],
) -> tuple[FrozenPlayerMonthAudit, ...]:
    groups: dict[tuple[str, str], dict[str, set[str]]] = {}
    for entry in entries:
        month = _entry_month(entry)
        for lineage in entry.acquisition_lineages:
            key = (lineage.cohort_username, month)
            group = groups.setdefault(
                key,
                {"bundle_ids": set(), "source_game_ids": set(), "lineage_ids": set()},
            )
            group["bundle_ids"].add(lineage.analysis.game.bundle_id)
            group["source_game_ids"].add(entry.source_game_id)
            group["lineage_ids"].add(lineage.lineage_id)
    audits = []
    for (player_id, month), values in sorted(groups.items()):
        bundle_ids = tuple(sorted(values["bundle_ids"]))
        audits.append(
            FrozenPlayerMonthAudit(
                player_id=player_id,
                month=month,
                bundle_ids=bundle_ids,
                source_game_ids=tuple(sorted(values["source_game_ids"])),
                acquisition_lineage_ids=tuple(sorted(values["lineage_ids"])),
                exclusion_reason=(
                    "already-frozen-exact-player-month"
                    if len(bundle_ids) == 1
                    else "already-frozen-multiple-exact-bundles-no-revision-preference"
                ),
            )
        )
    return tuple(audits)


def _target_entries(
    inventory: GameCandidateInventory,
    policy: CandidateExpansionPolicy,
) -> tuple[CandidateGameEntry, ...]:
    return tuple(
        entry
        for entry in inventory.entries
        if (entry.rated or not policy.rated_targets_only)
        and entry.rules in policy.allowed_rules
        and entry.time_class in policy.allowed_time_classes
    )


def _build_unit_seeds(
    inventory: GameCandidateInventory,
    policy: CandidateExpansionPolicy,
    frozen: tuple[FrozenPlayerMonthAudit, ...],
) -> tuple[_UnitSeed, ...]:
    entries = inventory.entries
    targets = _target_entries(inventory, policy)
    frozen_keys = {(item.player_id, item.month) for item in frozen}
    grouped: dict[tuple[str, str], list[CandidateGameEntry]] = {}
    for entry in targets:
        month = _entry_month(entry)
        for player_id in (entry.white_player_id, entry.black_player_id):
            if (player_id, month) not in frozen_keys:
                grouped.setdefault((player_id, month), []).append(entry)

    seeds: dict[tuple[str, str], _UnitSeed] = {}
    for (player_id, month), games in sorted(grouped.items()):
        ordered = tuple(sorted(games, key=lambda item: item.source_game_id))
        history_gaps: set[str] = set()
        rating_gaps: set[str] = set()
        for entry in ordered:
            side = _entry_side(entry, player_id)
            if not _neutral_prior_exists(
                entries,
                target=entry,
                player_id=player_id,
                color=side.side_evidence.color,
                normalized_control_id=entry.normalized_control_id,
                policy=policy,
            ):
                history_gaps.add(entry.source_game_id)
            if (
                side.retrospective_rating is None
                or side.retrospective_rating.evidence is None
            ):
                rating_gaps.add(entry.source_game_id)
        seeds[(player_id, month)] = _UnitSeed(
            player_id=player_id,
            month=month,
            unit_kind="observed-overlap-month",
            justifications=tuple(_justification(entry, player_id) for entry in ordered),
            known_overlap_opportunity_game_ids=tuple(
                entry.source_game_id for entry in ordered
            ),
            history_gap_ids=tuple(sorted(history_gaps)),
            rating_gap_ids=tuple(sorted(rating_gaps)),
            strictly_prior_target_ids=(),
        )

    if policy.lookback_months:
        observed = tuple(seeds.values())
        entry_by_id = {entry.source_game_id: entry for entry in entries}
        for seed in observed:
            # Lookback-unit existence is a neutral chronology decision. Rating
            # missingness is retained only in the post-selection audit and can
            # never create, rank, select, or stop an acquisition unit.
            needed = seed.history_gap_ids
            if not needed:
                continue
            lookback_month = _subtract_months(seed.month, policy.lookback_months)
            strict_ids = tuple(
                source_game_id
                for source_game_id in needed
                if _month_end_utc(lookback_month)
                < entry_by_id[source_game_id].event_start_utc
            )
            if not strict_ids or (seed.player_id, lookback_month) in frozen_keys:
                continue
            strict_games = tuple(entry_by_id[item] for item in strict_ids)
            key = (seed.player_id, lookback_month)
            if key in seeds:
                current = seeds[key]
                seeds[key] = _UnitSeed(
                    player_id=current.player_id,
                    month=current.month,
                    unit_kind=current.unit_kind,
                    justifications=current.justifications,
                    known_overlap_opportunity_game_ids=(
                        current.known_overlap_opportunity_game_ids
                    ),
                    history_gap_ids=current.history_gap_ids,
                    rating_gap_ids=current.rating_gap_ids,
                    strictly_prior_target_ids=tuple(
                        sorted(set(current.strictly_prior_target_ids) | set(strict_ids))
                    ),
                )
            else:
                seeds[key] = _UnitSeed(
                    player_id=seed.player_id,
                    month=lookback_month,
                    unit_kind="strict-prior-lookback-month",
                    justifications=tuple(
                        _justification(entry, seed.player_id) for entry in strict_games
                    ),
                    known_overlap_opportunity_game_ids=(),
                    history_gap_ids=tuple(
                        item for item in strict_ids if item in seed.history_gap_ids
                    ),
                    rating_gap_ids=tuple(
                        item for item in strict_ids if item in seed.rating_gap_ids
                    ),
                    strictly_prior_target_ids=strict_ids,
                )
    return tuple(seeds[key] for key in sorted(seeds))


def _current_reciprocal_game_ids(
    entries: tuple[CandidateGameEntry, ...],
) -> set[str]:
    result: set[str] = set()
    for entry in entries:
        owners = {item.cohort_username for item in entry.acquisition_lineages}
        if {entry.white_player_id, entry.black_player_id} <= owners:
            result.add(entry.source_game_id)
    return result


def _seed_rank_key(
    seed: _UnitSeed,
    *,
    covered: set[str],
    entry_by_id: Mapping[str, CandidateGameEntry],
) -> tuple[object, ...]:
    marginal = set(seed.known_overlap_opportunity_game_ids) - covered
    before_players = {
        player
        for source_game_id in covered
        for player in (
            entry_by_id[source_game_id].white_player_id,
            entry_by_id[source_game_id].black_player_id,
        )
    }
    before_pairs = {entry_by_id[item].unordered_pair_id for item in covered}
    marginal_players = {
        player
        for source_game_id in marginal
        for player in (
            entry_by_id[source_game_id].white_player_id,
            entry_by_id[source_game_id].black_player_id,
        )
    } - before_players
    marginal_pairs = {
        entry_by_id[source_game_id].unordered_pair_id for source_game_id in marginal
    } - before_pairs
    after_receipt = _concentration_receipt(covered | marginal, entry_by_id)
    earliest = min(item.event_start_utc for item in seed.justifications)
    return (
        0 if seed.unit_kind == "observed-overlap-month" else 1,
        -len(marginal),
        -len(marginal_players),
        -len(marginal_pairs),
        *_receipt_fractions(after_receipt),
        -len(seed.history_gap_ids),
        -len(
            {
                f"{item.normalized_control_id}:{item.player_color}"
                for item in seed.justifications
            }
        ),
        earliest,
        seed.player_id,
        seed.month,
    )


def _rank_units(
    seeds: tuple[_UnitSeed, ...],
    *,
    entries: tuple[CandidateGameEntry, ...],
    policy: CandidateExpansionPolicy,
) -> tuple[CandidateExpansionUnit, ...]:
    entry_by_id = {entry.source_game_id: entry for entry in entries}
    covered = _current_reciprocal_game_ids(entries)
    remaining = list(seeds)
    ranked: list[CandidateExpansionUnit] = []
    selected_count = 0
    while remaining and len(ranked) < policy.max_ranked_units:
        seed = min(
            remaining,
            key=lambda item: _seed_rank_key(item, covered=covered, entry_by_id=entry_by_id),
        )
        remaining.remove(seed)
        marginal = tuple(
            sorted(set(seed.known_overlap_opportunity_game_ids) - covered)
        )
        covered.update(marginal)
        if (
            seed.unit_kind == "observed-overlap-month"
            and len(marginal) >= policy.minimum_known_overlap_opportunities
            and selected_count < policy.max_selected_units
        ):
            selection_status = "selected"
            selected_count += 1
        elif seed.unit_kind == "strict-prior-lookback-month":
            selection_status = "not-selected-planning-only"
        else:
            selection_status = "not-selected-cap"
        known_players = tuple(
            sorted(
                {
                    player
                    for item in seed.justifications
                    for player in (item.player_id, item.counterpart_player_id)
                }
            )
        )
        known_pairs = tuple(sorted({item.unordered_pair_id for item in seed.justifications}))
        scopes = tuple(
            sorted(
                {
                    f"{item.normalized_control_id}:{item.player_color}"
                    for item in seed.justifications
                }
            )
        )
        ranked.append(
            CandidateExpansionUnit(
                rank=len(ranked) + 1,
                player_id=seed.player_id,
                month=seed.month,
                unit_kind=seed.unit_kind,
                selection_status=selection_status,
                source_revision_status="exact-bundle-selection-required",
                justifications=seed.justifications,
                known_reciprocal_overlap_opportunity_source_game_ids=(
                    seed.known_overlap_opportunity_game_ids
                ),
                marginal_reciprocal_overlap_opportunity_source_game_ids=marginal,
                known_player_ids=known_players,
                known_pair_ids=known_pairs,
                normalized_control_color_scopes=scopes,
                neutral_history_gap_target_game_ids=seed.history_gap_ids,
                post_selection_rating_gap_target_game_ids=seed.rating_gap_ids,
                strictly_prior_target_game_ids=seed.strictly_prior_target_ids,
                known_overlap_counterfactual_concentration=(
                    _concentration_receipt(covered, entry_by_id)
                ),
            )
        )
    return tuple(ranked)


def _source_structure_mapping(
    inventory: GameCandidateInventory,
    policy: CandidateExpansionPolicy,
) -> dict[str, object]:
    return {
        "objective_id": policy.objective_id,
        "games": [
            {
                "black_player_id": entry.black_player_id,
                "current_acquisition_owners": sorted(
                    {item.cohort_username for item in entry.acquisition_lineages}
                ),
                "event_start_utc": utc_text(entry.event_start_utc),
                "game_end_utc": utc_text(entry.game_end_utc),
                "normalized_control_id": entry.normalized_control_id,
                "rated": entry.rated,
                "rules": entry.rules,
                "source_game_id": entry.source_game_id,
                "time_class": entry.time_class,
                "time_control": entry.time_control,
                "white_player_id": entry.white_player_id,
            }
            for entry in inventory.entries
        ],
    }


def _selected_overlap_counterfactual(
    units: tuple[CandidateExpansionUnit, ...],
    *,
    entries: tuple[CandidateGameEntry, ...],
) -> ExpansionConcentrationReceipt:
    covered = _current_reciprocal_game_ids(entries)
    for unit in units:
        if unit.selection_status == "selected":
            covered.update(
                unit.known_reciprocal_overlap_opportunity_source_game_ids
            )
    return _concentration_receipt(
        covered,
        {entry.source_game_id: entry for entry in entries},
    )


def _split_readiness(
    inventory: GameCandidateInventory,
    policy: CandidateExpansionPolicy,
    units: tuple[CandidateExpansionUnit, ...],
) -> CandidateExpansionSplitReadinessAudit:
    candidates = tuple(
        entry for entry in inventory.entries if entry.tiers.retrospective_eligible
    )
    candidate_ids = {entry.source_game_id for entry in candidates}
    entry_by_id = {entry.source_game_id: entry for entry in inventory.entries}
    concentration = _concentration_receipt(candidate_ids, entry_by_id)
    players = {
        player
        for entry in candidates
        for player in (entry.white_player_id, entry.black_player_id)
    }
    pairs = {entry.unordered_pair_id for entry in candidates}
    controls: dict[str, int] = {}
    for entry in candidates:
        key = f"{entry.time_class} {entry.time_control}"
        controls[key] = controls.get(key, 0) + 1
    blockers = {
        "dependence_policy_not_frozen",
        "effective_sample_size_not_estimated",
        "expansion_yield_unverified",
        "exact_bundle_selection_not_bound",
        "exact_rating_history_replay_after_expansion_pending",
        "outcome_balance_unassessed",
        "sealed_holdout_partition_not_bound",
        "source_completeness_conflict_pending",
        "target_feature_observability_unassessed",
    }
    if not any(entry.tiers.operational_eligible for entry in inventory.entries):
        blockers.add("operational_evidence_unavailable")
    if len(candidates) < policy.readiness_min_candidates:
        blockers.add("candidate_count_below_policy_threshold")
    if len(players) < policy.readiness_min_unique_players:
        blockers.add("unique_player_count_below_policy_threshold")
    if len(pairs) < policy.readiness_min_unique_pairs:
        blockers.add("unique_pair_count_below_policy_threshold")
    if candidates:
        if (
            Fraction(
                concentration.largest_player_game_share_numerator,
                concentration.largest_player_game_share_denominator,
            )
            > Fraction(policy.readiness_max_player_game_share_ppm, 1_000_000)
        ):
            blockers.add("player_concentration_above_policy_threshold")
        if (
            Fraction(
                concentration.largest_pair_share_numerator,
                concentration.largest_pair_share_denominator,
            )
            > Fraction(policy.readiness_max_pair_game_share_ppm, 1_000_000)
        ):
            blockers.add("pair_concentration_above_policy_threshold")
    planning_ready = any(item.selection_status == "selected" for item in units)
    chronology_source = candidates or inventory.entries
    return CandidateExpansionSplitReadinessAudit(
        current_candidate_count=len(candidates),
        current_unique_player_count=len(players),
        current_unique_pair_count=len(pairs),
        chronology_start_utc=min(item.event_start_utc for item in chronology_source),
        chronology_end_utc=max(item.event_start_utc for item in chronology_source),
        control_candidate_counts=tuple(sorted(controls.items())),
        concentration=concentration,
        planning_ready=planning_ready,
        split_ready=False,
        fit_unlock=False,
        blockers=tuple(sorted(blockers)),
    )


def _plan_evidence_reference_count(
    frozen: tuple[FrozenPlayerMonthAudit, ...],
    units: tuple[CandidateExpansionUnit, ...],
) -> int:
    unit_references = sum(
        1
        + len(item.justifications) * 6
        + len(item.known_reciprocal_overlap_opportunity_source_game_ids)
        + len(item.marginal_reciprocal_overlap_opportunity_source_game_ids)
        + len(item.known_player_ids)
        + len(item.known_pair_ids)
        + len(item.normalized_control_color_scopes)
        + len(item.neutral_history_gap_target_game_ids)
        + len(item.post_selection_rating_gap_target_game_ids)
        + len(item.strictly_prior_target_game_ids)
        + sum(len(row.acquisition_lineage_ids) for row in item.justifications)
        for item in units
    )
    frozen_references = sum(
        1
        + len(item.bundle_ids)
        + len(item.source_game_ids)
        + len(item.acquisition_lineage_ids)
        for item in frozen
    )
    return unit_references + frozen_references


@dataclass(frozen=True, slots=True)
class CandidateExpansionPlan:
    source_inventory: GameCandidateInventory = field(repr=False, compare=False)
    policy: CandidateExpansionPolicy
    bounds: CandidateExpansionBounds
    source_structure_id: str
    frozen_player_months: tuple[FrozenPlayerMonthAudit, ...]
    ranked_units: tuple[CandidateExpansionUnit, ...]
    coverage_before: ExpansionConcentrationReceipt
    coverage_known_after_selected: ExpansionConcentrationReceipt
    known_overlap_counterfactual_after_selected: ExpansionConcentrationReceipt
    split_readiness: CandidateExpansionSplitReadinessAudit
    contract_version: str = CANDIDATE_EXPANSION_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_EXPANSION_PLAN_VERSION:
            raise CandidateExpansionError("expansion plan contract version is unsupported")
        if not isinstance(self.source_inventory, GameCandidateInventory):
            raise CandidateExpansionError("plan source inventory must be typed")
        if not isinstance(self.policy, CandidateExpansionPolicy):
            raise CandidateExpansionError("plan policy must be typed")
        self.policy.__post_init__()
        if not isinstance(self.bounds, CandidateExpansionBounds):
            raise CandidateExpansionError("plan bounds must be typed")
        self.bounds.__post_init__()
        _identifier(self.source_structure_id, "plan source_structure_id")
        frozen = _typed_tuple(
            self.frozen_player_months,
            "plan frozen_player_months",
            FrozenPlayerMonthAudit,
            maximum=self.bounds.max_units,
        )
        for item in frozen:
            item.__post_init__()
        if tuple((item.player_id, item.month) for item in frozen) != tuple(
            sorted({(item.player_id, item.month) for item in frozen})
        ):
            raise CandidateExpansionError("plan frozen months must be canonical")
        units = _typed_tuple(
            self.ranked_units,
            "plan ranked_units",
            CandidateExpansionUnit,
            maximum=self.bounds.max_units,
        )
        for item in units:
            item.__post_init__()
        if tuple(item.rank for item in units) != tuple(range(1, len(units) + 1)):
            raise CandidateExpansionError("plan unit ranks must be contiguous")
        if len({(item.player_id, item.month) for item in units}) != len(units):
            raise CandidateExpansionError("plan repeats a player-month unit")
        if sum(item.selection_status == "selected" for item in units) > self.policy.max_selected_units:
            raise CandidateExpansionError("plan exceeds the selected-unit policy cap")
        for receipt in (
            self.coverage_before,
            self.coverage_known_after_selected,
            self.known_overlap_counterfactual_after_selected,
        ):
            if not isinstance(receipt, ExpansionConcentrationReceipt):
                raise CandidateExpansionError("plan coverage receipts must be typed")
            receipt.__post_init__()
        if self.coverage_known_after_selected != self.coverage_before:
            raise CandidateExpansionError(
                "known coverage must remain unchanged before acquisition replay"
            )
        if (
            self.known_overlap_counterfactual_after_selected.reciprocal_game_count
            < self.coverage_before.reciprocal_game_count
        ):
            raise CandidateExpansionError("overlap counterfactual cannot decrease")
        if not isinstance(
            self.split_readiness,
            CandidateExpansionSplitReadinessAudit,
        ):
            raise CandidateExpansionError("plan split readiness must be typed")
        self.split_readiness.__post_init__()
        references = _plan_evidence_reference_count(frozen, units)
        if references > self.bounds.max_evidence_references:
            raise CandidateExpansionError("plan evidence references exceed their bound")

    def _decision_mapping(self) -> dict[str, object]:
        return {
            "bounds_id": self.bounds.bounds_id,
            "contract_version": self.contract_version,
            "coverage_before": self.coverage_before.to_mapping(),
            "coverage_known_after_selected": (
                self.coverage_known_after_selected.to_mapping()
            ),
            "known_overlap_counterfactual_after_selected": (
                self.known_overlap_counterfactual_after_selected.to_mapping()
            ),
            "policy_id": self.policy.policy_id,
            "ranked_units": [item._decision_mapping() for item in self.ranked_units],
            "source_structure_id": self.source_structure_id,
        }

    def _decision_mapping_from_content(
        self,
        content: Mapping[str, object],
    ) -> dict[str, object]:
        """Project the blind decision from content built in this same call."""

        bounds = content.get("bounds")
        policy = content.get("policy")
        ranked_units = content.get("ranked_units")
        if (
            not isinstance(bounds, Mapping)
            or not isinstance(policy, Mapping)
            or not isinstance(ranked_units, list)
            or any(not isinstance(item, Mapping) for item in ranked_units)
        ):
            raise CandidateExpansionError("internal plan content projection is invalid")
        return {
            "bounds_id": bounds["bounds_id"],
            "contract_version": content["contract_version"],
            "coverage_before": content["coverage_before"],
            "coverage_known_after_selected": content[
                "coverage_known_after_selected"
            ],
            "known_overlap_counterfactual_after_selected": content[
                "known_overlap_counterfactual_after_selected"
            ],
            "policy_id": policy["policy_id"],
            "ranked_units": [
                {key: item[key] for key in _UNIT_DECISION_KEYS}
                for item in ranked_units
            ],
            "source_structure_id": self.source_structure_id,
        }

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(CANDIDATE_EXPANSION_PLAN_VERSION, self._decision_mapping())

    @property
    def plan_id(self) -> str:
        validate_candidate_expansion_plan(self)
        return self._unchecked_plan_id

    def _content_mapping(
        self,
        *,
        source_inventory_id: str | None = None,
    ) -> dict[str, object]:
        record_content_mapping_materialization()
        return {
            "bounds": _identified_mapping(
                "candidate-expansion-bounds-v1",
                "bounds_id",
                self.bounds.to_mapping(),
            ),
            "claim_boundary": {
                "acquisition_executed": False,
                "calibration_rows_constructed": False,
                "claim_boundary_version": CANDIDATE_EXPANSION_CLAIM_BOUNDARY,
                "coefficient_fitting_performed": False,
                "effective_sample_size_estimated": False,
                "coverage_known_after_status": "unchanged-no-acquisition",
                "guaranteed_gain_scope": "none-no-acquisition",
                "holdout_consumption_status": "unverifiable-partition-not-bound",
                "independence_claimed": False,
                "known_overlap_counterfactual_status": (
                    "conditional-on-exact-counterpart-bundle-confirmation"
                ),
                "known_overlap_opportunity_scope": (
                    "retained-stable-game-targets-not-confirmed-archive-presence"
                ),
                "model_gain_estimated": False,
                "network_requests": 0,
                "operational_repair_available": False,
                "scoring_performed": False,
                "unseen_archive_yield": "unknown-not-estimated",
            },
            "contract_version": self.contract_version,
            "coverage_before": self.coverage_before.to_mapping(),
            "coverage_known_after_selected": self.coverage_known_after_selected.to_mapping(),
            "known_overlap_counterfactual_after_selected": (
                self.known_overlap_counterfactual_after_selected.to_mapping()
            ),
            "frozen_player_months": [item.to_mapping() for item in self.frozen_player_months],
            "policy": self.policy.to_mapping(),
            "ranked_units": [item.to_mapping() for item in self.ranked_units],
            "source_inventory_receipt": {
                "declared_inventory_id": (
                    self.source_inventory._unchecked_inventory_id
                    if source_inventory_id is None
                    else source_inventory_id
                ),
                "external_manifest_store_origin_authenticated": False,
                "source_structure_id": self.source_structure_id,
            },
            "source_resolution_handoff": {
                "automatic_execution": False,
                "exact_bundle_selection_required": True,
                "required_future_contract": "chess-cohort-source-intent-v1",
                "store_locator_binding_required": True,
            },
            "split_readiness": _identified_mapping(
                "candidate-expansion-split-readiness-v1",
                "audit_id",
                self.split_readiness.to_mapping(),
            ),
        }

    @property
    def _unchecked_artifact_id(self) -> str:
        return semantic_id(CANDIDATE_EXPANSION_ARTIFACT_VERSION, self._content_mapping())

    @property
    def artifact_id(self) -> str:
        validate_candidate_expansion_plan(self)
        return self._unchecked_artifact_id

    def _unchecked_to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        decision = self._decision_mapping_from_content(content)
        return {
            "artifact_id": semantic_id(
                CANDIDATE_EXPANSION_ARTIFACT_VERSION,
                content,
            ),
            "plan_id": semantic_id(
                CANDIDATE_EXPANSION_PLAN_VERSION,
                decision,
            ),
            **content,
        }

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_expansion_plan(self)
        return self._unchecked_to_mapping()


def _preflight(
    inventory: GameCandidateInventory,
    policy: CandidateExpansionPolicy,
    bounds: CandidateExpansionBounds,
) -> None:
    if not isinstance(inventory, GameCandidateInventory):
        raise CandidateExpansionError("source inventory must be typed")
    if not isinstance(policy, CandidateExpansionPolicy):
        raise CandidateExpansionError("expansion policy must be typed")
    policy.__post_init__()
    if not isinstance(bounds, CandidateExpansionBounds):
        raise CandidateExpansionError("expansion bounds must be typed")
    bounds.__post_init__()
    if len(inventory.entries) > bounds.max_games:
        raise CandidateExpansionError("source inventory exceeds the game preflight bound")
    source_refs = len(inventory.entries) + sum(
        len(entry.acquisition_lineages) for entry in inventory.entries
    )
    if source_refs > bounds.max_evidence_references:
        raise CandidateExpansionError("source inventory exceeds the reference preflight bound")


def _rank_work_preflight(
    *,
    game_count: int,
    unit_count: int,
    ranked_unit_cap: int,
    bounds: CandidateExpansionBounds,
) -> None:
    ranked = min(unit_count, ranked_unit_cap)
    comparisons = ranked * (2 * unit_count - ranked + 1) // 2
    # One rank-key comparison visits at most 24 game-sized collections:
    # candidate/difference sets, player/pair projections and differences,
    # union plus concentration scans, justifications, and scope extraction.
    # The factor deliberately includes slack for the per-ranked-row marginal
    # sort/update work, so this is a conservative upper work bound.
    projected_visits = comparisons * max(1, game_count) * 24
    if projected_visits > bounds.max_rank_work:
        raise CandidateExpansionError(
            "projected expansion ranking work exceeds its preflight bound"
        )


@runtime_operation("expansion_rebuild", "expansion_rebuilds")
def _derive_candidate_expansion_plan_from_validated_inventory(
    inventory: GameCandidateInventory,
    *,
    policy: CandidateExpansionPolicy,
    bounds: CandidateExpansionBounds,
) -> CandidateExpansionPlan:
    frozen = _frozen_month_audits(inventory.entries)
    seeds = _build_unit_seeds(inventory, policy, frozen)
    if len(seeds) > bounds.max_units:
        raise CandidateExpansionError("expansion units exceed their preflight bound")
    _rank_work_preflight(
        game_count=len(inventory.entries),
        unit_count=len(seeds),
        ranked_unit_cap=policy.max_ranked_units,
        bounds=bounds,
    )
    units = _rank_units(seeds, entries=inventory.entries, policy=policy)
    entry_by_id = {entry.source_game_id: entry for entry in inventory.entries}
    coverage_before = _concentration_receipt(
        _current_reciprocal_game_ids(inventory.entries),
        entry_by_id,
    )
    structure = _source_structure_mapping(inventory, policy)
    source_structure_id = semantic_id(
        "candidate-expansion-outcome-blind-structure-v1",
        structure,
    )
    return CandidateExpansionPlan(
        source_inventory=inventory,
        policy=policy,
        bounds=bounds,
        source_structure_id=source_structure_id,
        frozen_player_months=frozen,
        ranked_units=units,
        coverage_before=coverage_before,
        coverage_known_after_selected=coverage_before,
        known_overlap_counterfactual_after_selected=(
            _selected_overlap_counterfactual(
                units,
                entries=inventory.entries,
            )
        ),
        split_readiness=_split_readiness(inventory, policy, units),
    )


def _build_candidate_expansion_plan_from_validated_inventory(
    inventory: GameCandidateInventory,
    *,
    policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
) -> CandidateExpansionPlan:
    """Build from a fresh private inventory witness without replaying it."""

    _preflight(inventory, policy, bounds)
    return _derive_candidate_expansion_plan_from_validated_inventory(
        inventory,
        policy=policy,
        bounds=bounds,
    )


def _build_candidate_expansion_plan(
    inventory: GameCandidateInventory,
    *,
    policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
) -> CandidateExpansionPlan:
    """Build one deterministic plan without I/O, acquisition, fitting, or scoring."""

    _preflight(inventory, policy, bounds)
    try:
        validate_game_candidate_inventory(inventory)
    except CandidateInventoryError as exc:
        raise CandidateExpansionError("source inventory failed complete replay") from exc
    return _derive_candidate_expansion_plan_from_validated_inventory(
        inventory,
        policy=policy,
        bounds=bounds,
    )


def build_candidate_expansion_plan(
    inventory: GameCandidateInventory,
    *,
    policy: CandidateExpansionPolicy = DEFAULT_CANDIDATE_EXPANSION_POLICY,
    bounds: CandidateExpansionBounds = CandidateExpansionBounds(),
) -> CandidateExpansionPlan:
    """Build one deterministic plan without I/O, acquisition, fitting, or scoring."""

    try:
        return _build_candidate_expansion_plan(
            inventory,
            policy=policy,
            bounds=bounds,
        )
    except CandidateExpansionError:
        raise
    except Exception as exc:
        raise CandidateExpansionError(
            "candidate expansion source or policy is structurally forged"
        ) from exc


@runtime_operation("validate", "validate_calls")
def validate_candidate_expansion_plan(value: CandidateExpansionPlan) -> None:
    if not isinstance(value, CandidateExpansionPlan):
        raise CandidateExpansionError("candidate expansion plan must be typed")
    try:
        value.__post_init__()
        rebuilt = build_candidate_expansion_plan(
            value.source_inventory,
            policy=value.policy,
            bounds=value.bounds,
        )
        if value != rebuilt:
            raise CandidateExpansionError(
                "candidate expansion plan differs from complete source replay"
            )
        mapping = value._unchecked_to_mapping()
        _strict_json(mapping, "candidate expansion plan")
        try:
            raw = (canonical_json(mapping) + "\n").encode("utf-8")
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise CandidateExpansionError(
                "candidate expansion plan is not canonical JSON"
            ) from exc
        if len(raw) > value.bounds.max_artifact_bytes:
            raise CandidateExpansionError(
                "candidate expansion artifact exceeds its byte bound"
            )
    except CandidateExpansionError:
        raise
    except Exception as exc:
        raise CandidateExpansionError(
            "candidate expansion plan is structurally forged"
        ) from exc


@runtime_operation("render", "render_calls")
def render_candidate_expansion_plan_bytes(value: CandidateExpansionPlan) -> bytes:
    validate_candidate_expansion_plan(value)
    raw = (canonical_json(value._unchecked_to_mapping()) + "\n").encode("utf-8")
    if len(raw) > value.bounds.max_artifact_bytes:
        raise CandidateExpansionError("candidate expansion artifact exceeds its byte bound")
    return raw


def _json_depth(value: object, depth: int = 0) -> int:
    if depth > MAX_EXPANSION_JSON_DEPTH:
        raise CandidateExpansionError("candidate expansion JSON exceeds its depth bound")
    if isinstance(value, Mapping):
        return max((_json_depth(item, depth + 1) for item in value.values()), default=depth)
    if isinstance(value, list):
        return max((_json_depth(item, depth + 1) for item in value), default=depth)
    return depth


@runtime_operation("validate", "validate_calls")
def validate_candidate_expansion_plan_bytes(
    raw: bytes,
    *,
    replayed: CandidateExpansionPlan,
) -> CandidateExpansionPlan:
    if not isinstance(replayed, CandidateExpansionPlan):
        raise CandidateExpansionError("expansion source replay must be a typed plan")
    try:
        if not isinstance(replayed.bounds, CandidateExpansionBounds):
            raise CandidateExpansionError("expansion replay bounds must be typed")
        replayed.bounds.__post_init__()
    except CandidateExpansionError:
        raise
    except Exception as exc:
        raise CandidateExpansionError(
            "expansion source replay is structurally forged"
        ) from exc
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= replayed.bounds.max_artifact_bytes:
        raise CandidateExpansionError("candidate expansion bytes exceed their bound")
    if not raw.endswith(b"\n"):
        raise CandidateExpansionError("candidate expansion artifact requires one trailing LF")
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except CandidateExpansionError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise CandidateExpansionError("candidate expansion artifact is not strict JSON") from exc
    _json_depth(parsed)
    expected = render_candidate_expansion_plan_bytes(replayed)
    if raw != expected:
        raise CandidateExpansionError(
            "candidate expansion artifact differs from canonical source replay"
        )
    return replayed


@dataclass(frozen=True, slots=True)
class _ExpansionPlanWriteOutcome:
    status: ExpansionWriteStatus
    path: Path
    plan_artifact_id: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, ExpansionWriteStatus):
            raise CandidateExpansionError("expansion write status must be typed")
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
        ):
            raise CandidateExpansionError("expansion write path must be canonical")
        _identifier(self.plan_artifact_id, "expansion write artifact ID")
        if not isinstance(self.sha256, str) or _SHA256_RE.fullmatch(self.sha256) is None:
            raise CandidateExpansionError("expansion write sha256 is malformed")
        _bounded_int(
            self.byte_count,
            "expansion write byte_count",
            minimum=1,
            maximum=MAX_EXPANSION_ARTIFACT_BYTES,
        )


def _open_direct_parent(path: Path) -> int:
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
    ):
        raise CandidateExpansionError("expansion publication path must be canonical")
    parts = path.parent.parts
    if not parts or parts[0] != os.sep:
        raise CandidateExpansionError("expansion publication parent must be absolute")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(os.sep, flags)
    try:
        for component in parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _binding_matches(
    path: Path,
    parent_fd: int,
    name: str,
    metadata: os.stat_result,
) -> bool:
    try:
        path_metadata = os.lstat(path)
        parent_metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        return False
    expected = (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )
    return (
        not stat.S_ISLNK(path_metadata.st_mode)
        and stat.S_ISREG(path_metadata.st_mode)
        and stat.S_IMODE(path_metadata.st_mode) == 0o600
        and stat.S_IMODE(parent_metadata.st_mode) == 0o600
        and (
            path_metadata.st_dev,
            path_metadata.st_ino,
            path_metadata.st_mode,
            path_metadata.st_size,
            path_metadata.st_mtime_ns,
            path_metadata.st_ctime_ns,
        )
        == expected
        and (
            parent_metadata.st_dev,
            parent_metadata.st_ino,
            parent_metadata.st_mode,
            parent_metadata.st_size,
            parent_metadata.st_mtime_ns,
            parent_metadata.st_ctime_ns,
        )
        == expected
    )


def _read_direct_at(
    parent_fd: int,
    path: Path,
    maximum: int,
) -> tuple[bytes, os.stat_result]:
    descriptor = os.open(
        path.name,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o600:
            raise CandidateExpansionError(
                "existing expansion artifact must be direct mode 0600"
            )
        chunks = bytearray()
        while len(chunks) <= maximum:
            piece = os.read(descriptor, min(1024 * 1024, maximum + 1 - len(chunks)))
            if not piece:
                break
            chunks.extend(piece)
        if len(chunks) > maximum:
            raise CandidateExpansionError("existing expansion artifact exceeds its bound")
        after = os.fstat(descriptor)
        if (
            (
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_size,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
                metadata.st_mode,
            )
            != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
                after.st_mode,
            )
            or not _binding_matches(path, parent_fd, path.name, after)
        ):
            raise CandidateExpansionError("expansion artifact changed during direct read")
        return bytes(chunks), after
    finally:
        os.close(descriptor)


def validate_expansion_plan_file_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int = MAX_EXPANSION_ARTIFACT_BYTES,
) -> bytes:
    if not isinstance(path, Path):
        raise CandidateExpansionError("expansion receipt path must be typed")
    if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise CandidateExpansionError("expansion receipt sha256 is malformed")
    _bounded_int(maximum, "expansion receipt maximum", minimum=1, maximum=MAX_EXPANSION_ARTIFACT_BYTES)
    _bounded_int(
        expected_byte_count,
        "expansion receipt byte_count",
        minimum=1,
        maximum=maximum,
    )
    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(path)
        raw, metadata = _read_direct_at(parent_fd, path, maximum)
        if (
            len(raw) != expected_byte_count
            or hashlib.sha256(raw).hexdigest() != expected_sha256
        ):
            raise CandidateExpansionError(
                "expansion publication differs from its file receipt"
            )
        if not _binding_matches(path, parent_fd, path.name, metadata):
            raise CandidateExpansionError(
                "expansion file receipt lost its final pathname binding"
            )
        return raw
    except CandidateExpansionError:
        raise
    except OSError as exc:
        raise CandidateExpansionError(
            "expansion receipt path is not a verified direct file"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def _unlink_if_inode(parent_fd: int, name: str, metadata: os.stat_result) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == (metadata.st_dev, metadata.st_ino):
        os.unlink(name, dir_fd=parent_fd)


def write_candidate_expansion_plan(
    path: Path,
    value: CandidateExpansionPlan,
) -> _ExpansionPlanWriteOutcome:
    """Create or exactly reuse one canonical direct mode-0600 plan."""

    raw = render_candidate_expansion_plan_bytes(value)
    digest = hashlib.sha256(raw).hexdigest()
    try:
        parent_fd = _open_direct_parent(path)
    except OSError as exc:
        raise CandidateExpansionError("expansion publication parent is unavailable") from exc
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned_metadata: os.stat_result | None = None
    try:
        try:
            existing, existing_metadata = _read_direct_at(
                parent_fd,
                path,
                value.bounds.max_artifact_bytes,
            )
        except FileNotFoundError:
            existing = None
            existing_metadata = None
        if existing is not None:
            if existing != raw:
                raise CandidateExpansionError(
                    "expansion publication path has conflicting bytes"
                )
            validate_candidate_expansion_plan_bytes(existing, replayed=value)
            if existing_metadata is None or not _binding_matches(
                path, parent_fd, path.name, existing_metadata
            ):
                raise CandidateExpansionError(
                    "expansion exact reuse lost its final pathname binding"
                )
            return _ExpansionPlanWriteOutcome(
                status=ExpansionWriteStatus.REUSED,
                path=path,
                plan_artifact_id=value.artifact_id,
                sha256=digest,
                byte_count=len(raw),
            )

        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        else:
            raise CandidateExpansionError("unable to allocate expansion staging name")
        try:
            try:
                stage_metadata = os.fstat(descriptor)
            except OSError:
                stage_metadata = os.stat(
                    stage_name,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
                raise
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise CandidateExpansionError("expansion staging inode is invalid")
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidateExpansionError(
                        "expansion staging write made no progress"
                    )
                offset += written
            os.fsync(descriptor)
            completed = os.fstat(descriptor)
            if (
                not stat.S_ISREG(completed.st_mode)
                or stat.S_IMODE(completed.st_mode) != 0o600
                or completed.st_size != len(raw)
                or (completed.st_dev, completed.st_ino)
                != (stage_metadata.st_dev, stage_metadata.st_ino)
            ):
                raise CandidateExpansionError("expansion staging inode is invalid")
        finally:
            os.close(descriptor)
        try:
            os.link(
                stage_name,
                path.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
                follow_symlinks=False,
            )
            created = True
            published_owned_metadata = stage_metadata
        except FileExistsError:
            created = False
        if stage_name is None or stage_metadata is None:
            raise CandidateExpansionError("expansion staging state was lost")
        _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, published_metadata = _read_direct_at(
            parent_fd,
            path,
            value.bounds.max_artifact_bytes,
        )
        if published != raw:
            raise CandidateExpansionError(
                "expansion publication has conflicting bytes"
            )
        validate_candidate_expansion_plan_bytes(published, replayed=value)
        if not _binding_matches(path, parent_fd, path.name, published_metadata):
            raise CandidateExpansionError(
                "expansion publication lost its final pathname binding"
            )
        result = _ExpansionPlanWriteOutcome(
            status=(ExpansionWriteStatus.CREATED if created else ExpansionWriteStatus.REUSED),
            path=path,
            plan_artifact_id=value.artifact_id,
            sha256=digest,
            byte_count=len(raw),
        )
        published_owned_metadata = None
        return result
    except CandidateExpansionError:
        raise
    except OSError as exc:
        raise CandidateExpansionError("expansion publication failed") from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned_metadata is not None:
            _unlink_if_inode(parent_fd, path.name, published_owned_metadata)
            os.fsync(parent_fd)
        os.close(parent_fd)
