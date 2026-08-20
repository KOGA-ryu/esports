"""Outcome-blind, source-replayed chronology and dependence receipts.

This module deliberately stops before training-row construction, fitting, or
holdout evaluation.  It turns a fully replayed game inventory into a
retrospective chronology membership receipt, then audits the crossed player /
pair / day structure of that membership.  The public DTO methods replay their
retained inventory before emitting an ID or mapping: a syntactically plausible
``dataclasses.replace`` or ``object.__new__`` object is not a validated claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import hashlib
import json
import math
import os
import re
import secrets
import stat
from pathlib import Path
from typing import Final, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.runtime_metrics import record_content_mapping_materialization, runtime_operation
from probability_lab.candidate_inventory import (
    CandidateGameEntry,
    CandidateInventoryError,
    GameCandidateInventory,
    validate_game_candidate_inventory,
)
from probability_lab.domain import DomainValidationError, require_utc, utc_text


CANDIDATE_PARTITION_POLICY_VERSION: Final = "chess-candidate-partition-policy-v1"
CANDIDATE_PARTITION_RECEIPT_VERSION: Final = (
    "chess-retrospective-candidate-partition-receipt-v1"
)
CHESS_DYADIC_DEPENDENCE_POLICY_VERSION: Final = "chess-dyadic-dependence-policy-v1"
CANDIDATE_DEPENDENCE_AUDIT_VERSION: Final = "chess-candidate-dependence-audit-v1"
CANDIDATE_PARTITION_DECISION_VERSION: Final = "chess-candidate-partition-decision-v1"
CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION: Final = (
    "chess-candidate-partition-planning-artifact-v1"
)

MAX_PARTITION_GAMES: Final = 2_000
MAX_PARTITION_ARTIFACT_BYTES: Final = 64 * 1024 * 1024
MAX_PARTITION_JSON_DEPTH: Final = 32
MAX_PARTITION_TEXT_BYTES: Final = 4_096
MAX_EMBARGO_SECONDS: Final = 366 * 24 * 60 * 60
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*:[0-9a-f]{64}$")
_PLAYER_RE = re.compile(r"^[^\s\x00]{1,256}$")
_DAY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class CandidatePartitionError(DomainValidationError):
    """A chronology or dependence receipt is not a safe public claim."""


def _strict_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise CandidatePartitionError(f"{field_name} must be boolean")
    return value


def _text(value: object, field_name: str, *, maximum: int = MAX_PARTITION_TEXT_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise CandidatePartitionError(f"{field_name} must be bounded canonical text")
    return value


def _identifier(value: object, field_name: str) -> str:
    text = _text(value, field_name)
    if _ID_RE.fullmatch(text) is None:
        raise CandidatePartitionError(f"{field_name} is malformed")
    return text


def _player(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=256)
    if text != text.casefold() or _PLAYER_RE.fullmatch(text) is None:
        raise CandidatePartitionError(f"{field_name} must be a canonical player ID")
    return text


def _bounded_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise CandidatePartitionError(
            f"{field_name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _canonical_text_tuple(
    value: object,
    field_name: str,
    *,
    maximum: int,
    validator=_text,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CandidatePartitionError(f"{field_name} must be a bounded tuple")
    result = tuple(validator(item, f"{field_name} item") for item in value)
    if result != tuple(sorted(set(result))):
        raise CandidatePartitionError(f"{field_name} must be sorted and unique")
    return result


def _typed_tuple(
    value: object,
    field_name: str,
    item_type: type,
    *,
    maximum: int,
) -> tuple:
    if type(value) is not tuple or len(value) > maximum:
        raise CandidatePartitionError(f"{field_name} must be a bounded immutable tuple")
    if not all(isinstance(item, item_type) for item in value):
        raise CandidatePartitionError(f"{field_name} contains an invalid value")
    return value


def _strict_json(value: object, field_name: str, *, depth: int = 0) -> None:
    if depth > MAX_PARTITION_JSON_DEPTH:
        raise CandidatePartitionError(f"{field_name} exceeds its JSON depth bound")
    if value is None or type(value) in {bool, int, str}:
        if isinstance(value, str) and len(value.encode("utf-8")) > MAX_PARTITION_TEXT_BYTES:
            raise CandidatePartitionError(f"{field_name} contains oversized text")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CandidatePartitionError(f"{field_name} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        if len(value) > MAX_PARTITION_GAMES * 8:
            raise CandidatePartitionError(f"{field_name} contains an oversized mapping")
        for key, member in value.items():
            _text(key, f"{field_name} key", maximum=256)
            _strict_json(member, field_name, depth=depth + 1)
        return
    if isinstance(value, (tuple, list)):
        if len(value) > MAX_PARTITION_GAMES * 8:
            raise CandidatePartitionError(f"{field_name} contains an oversized collection")
        for member in value:
            _strict_json(member, field_name, depth=depth + 1)
        return
    raise CandidatePartitionError(f"{field_name} contains a non-JSON value")


def _entry_sort_key(entry: CandidateGameEntry) -> tuple[datetime, str]:
    return (entry.event_start_utc, entry.source_game_id)


def _identified_mapping(
    prefix: str,
    id_key: str,
    content: Mapping[str, object],
) -> dict[str, object]:
    """Attach a semantic ID to one already-materialized mapping."""

    return {id_key: semantic_id(prefix, content), **content}


@dataclass(frozen=True, slots=True)
class CandidatePartitionBounds:
    max_games: int = MAX_PARTITION_GAMES
    max_artifact_bytes: int = MAX_PARTITION_ARTIFACT_BYTES
    max_text_bytes: int = MAX_PARTITION_TEXT_BYTES

    def __post_init__(self) -> None:
        _bounded_int(self.max_games, "max_games", minimum=1, maximum=MAX_PARTITION_GAMES)
        _bounded_int(
            self.max_artifact_bytes,
            "max_artifact_bytes",
            minimum=1,
            maximum=MAX_PARTITION_ARTIFACT_BYTES,
        )
        _bounded_int(
            self.max_text_bytes,
            "max_text_bytes",
            minimum=128,
            maximum=MAX_PARTITION_TEXT_BYTES,
        )

    @property
    def bounds_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-partition-bounds-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "max_artifact_bytes": self.max_artifact_bytes,
            "max_games": self.max_games,
            "max_text_bytes": self.max_text_bytes,
        }


@dataclass(frozen=True, slots=True)
class CandidatePartitionPolicy:
    """A fixed outcome-blind chronology policy bound to one source inventory."""

    source_inventory: GameCandidateInventory = field(repr=False, compare=False)
    development_start_utc: datetime
    development_end_utc: datetime
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    embargo_seconds: int = 0
    allowed_rules: tuple[str, ...] = ("chess",)
    allowed_normalized_control_ids: tuple[str, ...] = ()
    bounds: CandidatePartitionBounds = CandidatePartitionBounds()
    contract_version: str = CANDIDATE_PARTITION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_PARTITION_POLICY_VERSION:
            raise CandidatePartitionError("partition policy contract version is unsupported")
        if not isinstance(self.source_inventory, GameCandidateInventory):
            raise CandidatePartitionError("partition policy source inventory must be typed")
        for name in (
            "development_start_utc",
            "development_end_utc",
            "holdout_start_utc",
            "holdout_end_utc",
        ):
            require_utc(getattr(self, name), name)
        if not self.development_start_utc < self.development_end_utc:
            raise CandidatePartitionError("development interval must be nonempty")
        if not self.holdout_start_utc < self.holdout_end_utc:
            raise CandidatePartitionError("holdout interval must be nonempty")
        embargo = _bounded_int(
            self.embargo_seconds,
            "embargo_seconds",
            minimum=0,
            maximum=MAX_EMBARGO_SECONDS,
        )
        if self.holdout_start_utc < self.development_end_utc + timedelta(seconds=embargo):
            raise CandidatePartitionError("holdout begins before the required embargo")
        _canonical_text_tuple(self.allowed_rules, "allowed_rules", maximum=64)
        _canonical_text_tuple(
            self.allowed_normalized_control_ids,
            "allowed_normalized_control_ids",
            maximum=256,
            validator=_identifier,
        )
        if not isinstance(self.bounds, CandidatePartitionBounds):
            raise CandidatePartitionError("partition bounds must be typed")
        self.bounds.__post_init__()

    @property
    def _unchecked_source_inventory_id(self) -> str:
        return self.source_inventory._unchecked_inventory_id

    @property
    def source_inventory_id(self) -> str:
        validate_candidate_partition_policy(self)
        return self._unchecked_source_inventory_id

    def _unchecked_content_mapping(
        self,
        *,
        source_inventory_id: str | None = None,
    ) -> dict[str, object]:
        return {
            "allowed_normalized_control_ids": list(self.allowed_normalized_control_ids),
            "allowed_rules": list(self.allowed_rules),
            "bounds": _identified_mapping(
                "candidate-partition-bounds-v1",
                "bounds_id",
                self.bounds.to_mapping(),
            ),
            "contract_version": self.contract_version,
            "development_end_utc": utc_text(self.development_end_utc),
            "development_start_utc": utc_text(self.development_start_utc),
            "embargo_seconds": self.embargo_seconds,
            "entry_selector": "retrospective-eligible-only-v1",
            "estimand_id": "future-games-observed-player-universe-v1",
            "holdout_end_utc": utc_text(self.holdout_end_utc),
            "holdout_start_utc": utc_text(self.holdout_start_utc),
            "label_availability_rule": "retrospective-label-strictly-before-development-end-v1",
            "membership_clock": "event-start-utc-v1",
            "source_inventory_id": (
                self._unchecked_source_inventory_id
                if source_inventory_id is None
                else source_inventory_id
            ),
        }

    @property
    def policy_id(self) -> str:
        validate_candidate_partition_policy(self)
        return semantic_id(CANDIDATE_PARTITION_POLICY_VERSION, self._unchecked_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_partition_policy(self)
        content = self._unchecked_content_mapping()
        return _identified_mapping(
            CANDIDATE_PARTITION_POLICY_VERSION,
            "policy_id",
            content,
        )


def validate_candidate_partition_policy(value: CandidatePartitionPolicy) -> None:
    try:
        if not isinstance(value, CandidatePartitionPolicy):
            raise CandidatePartitionError("partition policy must be typed")
        value.__post_init__()
        inventory = value.source_inventory
        if not isinstance(inventory, GameCandidateInventory):
            raise CandidatePartitionError("partition source inventory must be typed")
        entries = getattr(inventory, "entries", None)
        if type(entries) is not tuple or len(entries) > value.bounds.max_games:
            raise CandidatePartitionError("partition preflight game bound is exceeded")
        validate_game_candidate_inventory(inventory)
    except CandidatePartitionError:
        raise
    except (AttributeError, CandidateInventoryError, TypeError, ValueError, OverflowError) as exc:
        raise CandidatePartitionError("partition policy cannot authenticate its source inventory") from exc


@dataclass(frozen=True, slots=True)
class CandidatePartitionMember:
    source_game_id: str
    entry_id: str
    source_game_facts_id: str
    event_start_utc: datetime
    retrospective_label_available_at_utc: datetime
    white_player_id: str
    black_player_id: str
    unordered_pair_id: str
    normalized_control_id: str
    canonical_analysis_lineage_id: str
    acquisition_lineage_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "source_game_id",
            "entry_id",
            "source_game_facts_id",
            "unordered_pair_id",
            "normalized_control_id",
            "canonical_analysis_lineage_id",
        ):
            _identifier(getattr(self, name), name)
        _player(self.white_player_id, "white_player_id")
        _player(self.black_player_id, "black_player_id")
        if self.white_player_id == self.black_player_id:
            raise CandidatePartitionError("partition member players must differ")
        require_utc(self.event_start_utc, "event_start_utc")
        require_utc(
            self.retrospective_label_available_at_utc,
            "retrospective_label_available_at_utc",
        )
        if self.retrospective_label_available_at_utc < self.event_start_utc:
            raise CandidatePartitionError("partition member label precedes event")
        lineages = _canonical_text_tuple(
            self.acquisition_lineage_ids,
            "acquisition_lineage_ids",
            maximum=MAX_PARTITION_GAMES * 8,
            validator=_identifier,
        )
        if not lineages or self.canonical_analysis_lineage_id not in lineages:
            raise CandidatePartitionError("partition member lacks its canonical lineage")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "acquisition_lineage_ids": list(self.acquisition_lineage_ids),
            "black_player_id": self.black_player_id,
            "canonical_analysis_lineage_id": self.canonical_analysis_lineage_id,
            "entry_id": self.entry_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "normalized_control_id": self.normalized_control_id,
            "retrospective_label_available_at_utc": utc_text(
                self.retrospective_label_available_at_utc
            ),
            "source_game_facts_id": self.source_game_facts_id,
            "source_game_id": self.source_game_id,
            "unordered_pair_id": self.unordered_pair_id,
            "white_player_id": self.white_player_id,
        }

    # Intentionally no public ``to_mapping``: this nested structural DTO has no
    # retained inventory of its own and therefore cannot authenticate source
    # claims.  Only a completely replayed parent receipt may use its private
    # mapping helper.


@dataclass(frozen=True, slots=True)
class CandidatePartitionExclusion:
    member: CandidatePartitionMember
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.member, CandidatePartitionMember):
            raise CandidatePartitionError("partition exclusion member must be typed")
        self.member.__post_init__()
        if self.reason not in {
            "after-holdout-window",
            "before-development-window",
            "development-label-not-strictly-available",
            "embargo-or-gap",
            "not-retrospective-eligible",
            "normalized-control-not-allowed",
            "rule-not-allowed",
        }:
            raise CandidatePartitionError("partition exclusion reason is unsupported")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {"member": self.member._unchecked_mapping(), "reason": self.reason}


@dataclass(frozen=True, slots=True)
class RetrospectiveCandidatePartitionReceipt:
    policy: CandidatePartitionPolicy
    development_members: tuple[CandidatePartitionMember, ...]
    embargo_members: tuple[CandidatePartitionMember, ...]
    holdout_members: tuple[CandidatePartitionMember, ...]
    exclusions: tuple[CandidatePartitionExclusion, ...]
    contract_version: str = CANDIDATE_PARTITION_RECEIPT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_PARTITION_RECEIPT_VERSION:
            raise CandidatePartitionError("partition receipt contract version is unsupported")
        if not isinstance(self.policy, CandidatePartitionPolicy):
            raise CandidatePartitionError("partition receipt policy must be typed")
        for name, item_type in (
            ("development_members", CandidatePartitionMember),
            ("embargo_members", CandidatePartitionMember),
            ("holdout_members", CandidatePartitionMember),
            ("exclusions", CandidatePartitionExclusion),
        ):
            values = _typed_tuple(
                getattr(self, name), name, item_type, maximum=self.policy.bounds.max_games
            )
            if name == "exclusions":
                observed = tuple(item.member.source_game_id for item in values)
                keys = tuple(
                    (item.member.event_start_utc, item.member.source_game_id) for item in values
                )
            else:
                observed = tuple(item.source_game_id for item in values)
                keys = tuple((item.event_start_utc, item.source_game_id) for item in values)
            if keys != tuple(sorted(keys)) or len(set(observed)) != len(observed):
                raise CandidatePartitionError(f"{name} is not canonical")
        all_ids = tuple(
            item.source_game_id
            for group in (
                self.development_members,
                self.embargo_members,
                self.holdout_members,
            )
            for item in group
        ) + tuple(item.member.source_game_id for item in self.exclusions)
        if len(set(all_ids)) != len(all_ids):
            raise CandidatePartitionError("partition receipt repeats a source game")

    @property
    def _unchecked_source_inventory_id(self) -> str:
        return self.policy._unchecked_source_inventory_id

    @property
    def source_inventory_id(self) -> str:
        validate_retrospective_candidate_partition_receipt(self)
        return self._unchecked_source_inventory_id

    def _unchecked_content_mapping(
        self,
        *,
        source_inventory_id: str | None = None,
    ) -> dict[str, object]:
        record_content_mapping_materialization()
        policy_content = self.policy._unchecked_content_mapping(
            source_inventory_id=source_inventory_id
        )
        return {
            "claim_boundary": {
                "fit_unlock": False,
                "outcomes_used_for_membership": False,
                "partition_status": "retrospective_seen_outcomes",
                "untouched_holdout_proven": False,
            },
            "contract_version": self.contract_version,
            "development_members": [item._unchecked_mapping() for item in self.development_members],
            "embargo_members": [item._unchecked_mapping() for item in self.embargo_members],
            "exclusions": [item._unchecked_mapping() for item in self.exclusions],
            "holdout_members": [item._unchecked_mapping() for item in self.holdout_members],
            "membership_audit": {
                "development": _membership_summary(self.development_members),
                "embargo": _membership_summary(self.embargo_members),
                "holdout": _membership_summary(self.holdout_members),
                "excluded": _membership_summary(
                    tuple(item.member for item in self.exclusions)
                ),
            },
            "policy_id": semantic_id(
                CANDIDATE_PARTITION_POLICY_VERSION,
                policy_content,
            ),
            "source_inventory_id": policy_content["source_inventory_id"],
        }

    @property
    def receipt_id(self) -> str:
        validate_retrospective_candidate_partition_receipt(self)
        return semantic_id(CANDIDATE_PARTITION_RECEIPT_VERSION, self._unchecked_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        validate_retrospective_candidate_partition_receipt(self)
        content = self._unchecked_content_mapping()
        return _identified_mapping(
            CANDIDATE_PARTITION_RECEIPT_VERSION,
            "receipt_id",
            content,
        )


def _membership_summary(
    members: tuple[CandidatePartitionMember, ...],
) -> dict[str, object]:
    """Outcome-blind descriptive structure for one already-fixed membership."""

    player_counts: dict[str, int] = {}
    pair_counts: dict[str, int] = {}
    controls: dict[str, int] = {}
    for member in members:
        for player in (member.white_player_id, member.black_player_id):
            player_counts[player] = player_counts.get(player, 0) + 1
        pair_counts[member.unordered_pair_id] = pair_counts.get(member.unordered_pair_id, 0) + 1
        controls[member.normalized_control_id] = (
            controls.get(member.normalized_control_id, 0) + 1
        )
    n = len(members)
    player_values = tuple(player_counts.values())
    pair_values = tuple(pair_counts.values())
    return {
        "chronology_range": (
            None
            if not members
            else {
                "first_event_start_utc": utc_text(members[0].event_start_utc),
                "last_event_start_utc": utc_text(members[-1].event_start_utc),
            }
        ),
        "control_game_counts": [
            {"game_count": controls[key], "normalized_control_id": key}
            for key in sorted(controls)
        ],
        "game_count": n,
        "largest_pair_game_count": max(pair_values, default=0),
        "largest_pair_game_share_ppm": _ppm(max(pair_values, default=0), n),
        "largest_player_game_count": max(player_values, default=0),
        "largest_player_game_share_ppm": _ppm(max(player_values, default=0), n),
        "pair_game_hhi": {
            "denominator": n**2,
            "numerator": sum(value * value for value in pair_values),
        },
        "player_game_hhi": {
            "denominator": (2 * n) ** 2,
            "numerator": sum(value * value for value in player_values),
        },
        "unique_pair_count": len(pair_counts),
        "unique_player_count": len(player_counts),
    }


def _member_from_entry(entry: CandidateGameEntry) -> CandidatePartitionMember:
    return CandidatePartitionMember(
        source_game_id=entry.source_game_id,
        entry_id=entry.entry_id,
        source_game_facts_id=entry.source_game_facts_id,
        event_start_utc=entry.event_start_utc,
        retrospective_label_available_at_utc=entry.retrospective_label_available_at_utc,
        white_player_id=entry.white_player_id,
        black_player_id=entry.black_player_id,
        unordered_pair_id=entry.unordered_pair_id,
        normalized_control_id=entry.normalized_control_id,
        canonical_analysis_lineage_id=entry.canonical_analysis_lineage_id,
        acquisition_lineage_ids=tuple(item.lineage_id for item in entry.acquisition_lineages),
    )


def _entry_exclusion_reason(
    entry: CandidateGameEntry, policy: CandidatePartitionPolicy
) -> str | None:
    if not entry.tiers.retrospective_eligible:
        return "not-retrospective-eligible"
    if entry.rules not in policy.allowed_rules:
        return "rule-not-allowed"
    if (
        policy.allowed_normalized_control_ids
        and entry.normalized_control_id not in policy.allowed_normalized_control_ids
    ):
        return "normalized-control-not-allowed"
    if entry.event_start_utc < policy.development_start_utc:
        return "before-development-window"
    if entry.event_start_utc < policy.development_end_utc:
        if entry.retrospective_label_available_at_utc >= policy.development_end_utc:
            return "development-label-not-strictly-available"
        return None
    if entry.event_start_utc < policy.holdout_start_utc:
        return "embargo-or-gap"
    if entry.event_start_utc < policy.holdout_end_utc:
        return None
    return "after-holdout-window"


@runtime_operation("partition_rebuild", "partition_rebuilds")
def _build_retrospective_candidate_partition_from_validated_policy(
    policy: CandidatePartitionPolicy,
) -> RetrospectiveCandidatePartitionReceipt:
    development: list[CandidatePartitionMember] = []
    embargo: list[CandidatePartitionMember] = []
    holdout: list[CandidatePartitionMember] = []
    exclusions: list[CandidatePartitionExclusion] = []
    for entry in policy.source_inventory.entries:
        member = _member_from_entry(entry)
        reason = _entry_exclusion_reason(entry, policy)
        if reason == "embargo-or-gap":
            embargo.append(member)
        elif reason is not None:
            exclusions.append(CandidatePartitionExclusion(member=member, reason=reason))
        elif entry.event_start_utc < policy.development_end_utc:
            development.append(member)
        elif entry.event_start_utc >= policy.holdout_start_utc:
            holdout.append(member)
        else:  # Defensive; exact policy comparisons above leave no unclassified entry.
            embargo.append(member)
    # The embargo list is explicit even though a noneligible game in the gap is
    # classified by its stronger scientific exclusion reason first.
    return RetrospectiveCandidatePartitionReceipt(
        policy=policy,
        development_members=tuple(development),
        embargo_members=tuple(embargo),
        holdout_members=tuple(holdout),
        exclusions=tuple(exclusions),
    )


def build_retrospective_candidate_partition(
    policy: CandidatePartitionPolicy,
) -> RetrospectiveCandidatePartitionReceipt:
    """Rebuild deterministic half-open memberships without reading outcomes."""

    validate_candidate_partition_policy(policy)
    return _build_retrospective_candidate_partition_from_validated_policy(policy)


@runtime_operation("validate", "validate_calls")
def validate_retrospective_candidate_partition_receipt(
    value: RetrospectiveCandidatePartitionReceipt,
) -> None:
    try:
        if not isinstance(value, RetrospectiveCandidatePartitionReceipt):
            raise CandidatePartitionError("partition receipt must be typed")
        value.__post_init__()
        validate_candidate_partition_policy(value.policy)
        rebuilt = _build_retrospective_candidate_partition_from_validated_policy(
            value.policy
        )
        if value != rebuilt:
            raise CandidatePartitionError(
                "partition receipt differs from complete source-replayed chronology"
            )
        _strict_json(value._unchecked_content_mapping(), "partition receipt")
    except CandidatePartitionError:
        raise
    except (AttributeError, CandidateInventoryError, TypeError, ValueError, OverflowError) as exc:
        raise CandidatePartitionError("partition receipt cannot authenticate its source") from exc


@dataclass(frozen=True, slots=True)
class ChessDyadicDependencePolicy:
    """Frozen structural thresholds; it deliberately cannot clear fit readiness."""

    partition: RetrospectiveCandidatePartitionReceipt = field(repr=False, compare=False)
    membership_scope: str = "all-partition-members"
    minimum_distinct_players: int = 32
    minimum_distinct_pairs: int = 40
    minimum_event_days: int = 8
    max_player_game_share_ppm: int = 500_000
    max_pair_game_share_ppm: int = 100_000
    contract_version: str = CHESS_DYADIC_DEPENDENCE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CHESS_DYADIC_DEPENDENCE_POLICY_VERSION:
            raise CandidatePartitionError("dependence policy contract version is unsupported")
        if not isinstance(self.partition, RetrospectiveCandidatePartitionReceipt):
            raise CandidatePartitionError("dependence policy partition must be typed")
        if self.membership_scope not in {
            "all-partition-members",
            "development-members",
            "holdout-members",
        }:
            raise CandidatePartitionError("dependence policy membership scope is unsupported")
        for name, maximum in (
            ("minimum_distinct_players", MAX_PARTITION_GAMES * 2),
            ("minimum_distinct_pairs", MAX_PARTITION_GAMES),
            ("minimum_event_days", MAX_PARTITION_GAMES),
        ):
            _bounded_int(getattr(self, name), name, minimum=1, maximum=maximum)
        for name in ("max_player_game_share_ppm", "max_pair_game_share_ppm"):
            _bounded_int(getattr(self, name), name, minimum=1, maximum=1_000_000)

    def _unchecked_content_mapping(
        self,
        *,
        partition_content: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if partition_content is None:
            partition_content = self.partition._unchecked_content_mapping()
        return {
            "actor_membership": ["white_player_id", "black_player_id"],
            "candidate_uncertainty_family": "dyadic-cluster-robust-loss-difference-v1",
            "contract_version": self.contract_version,
            "dyad_id": "canonical-unordered-player-pair-v1",
            "effective_sample_size_method": "none-at-planning-boundary",
            "estimand_id": "future-games-observed-player-universe-v1",
            "max_pair_game_share_ppm": self.max_pair_game_share_ppm,
            "max_player_game_share_ppm": self.max_player_game_share_ppm,
            "membership_scope": self.membership_scope,
            "minimum_distinct_pairs": self.minimum_distinct_pairs,
            "minimum_distinct_players": self.minimum_distinct_players,
            "minimum_event_days": self.minimum_event_days,
            "observation_unit": "stable-source-game",
            "partition_receipt_id": semantic_id(
                CANDIDATE_PARTITION_RECEIPT_VERSION,
                partition_content,
            ),
            "raw_n_is_effective_n": False,
            "small_cluster_policy": "block-inferential-claims",
            "time_block": "utc-event-day",
        }

    @property
    def policy_id(self) -> str:
        validate_chess_dyadic_dependence_policy(self)
        return semantic_id(CHESS_DYADIC_DEPENDENCE_POLICY_VERSION, self._unchecked_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        validate_chess_dyadic_dependence_policy(self)
        content = self._unchecked_content_mapping()
        return _identified_mapping(
            CHESS_DYADIC_DEPENDENCE_POLICY_VERSION,
            "policy_id",
            content,
        )


def validate_chess_dyadic_dependence_policy(value: ChessDyadicDependencePolicy) -> None:
    try:
        if not isinstance(value, ChessDyadicDependencePolicy):
            raise CandidatePartitionError("dependence policy must be typed")
        value.__post_init__()
        validate_retrospective_candidate_partition_receipt(value.partition)
    except CandidatePartitionError:
        raise
    except (AttributeError, CandidateInventoryError, TypeError, ValueError, OverflowError) as exc:
        raise CandidatePartitionError("dependence policy cannot authenticate its partition") from exc


@dataclass(frozen=True, slots=True)
class CandidateDependenceCount:
    key: str
    game_count: int

    def __post_init__(self) -> None:
        _text(self.key, "dependence count key", maximum=256)
        _bounded_int(self.game_count, "dependence game_count", minimum=1, maximum=MAX_PARTITION_GAMES * 2)

    def _unchecked_mapping(self) -> dict[str, object]:
        return {"game_count": self.game_count, "key": self.key}


@dataclass(frozen=True, slots=True)
class CandidatePairDependenceCount:
    unordered_pair_id: str
    players: tuple[str, str]
    game_count: int

    def __post_init__(self) -> None:
        _identifier(self.unordered_pair_id, "unordered_pair_id")
        if type(self.players) is not tuple or len(self.players) != 2:
            raise CandidatePartitionError("pair players must be an exact pair")
        first, second = (_player(item, "pair player") for item in self.players)
        if (first, second) != tuple(sorted((first, second))) or first == second:
            raise CandidatePartitionError("pair players must be distinct and canonical")
        _bounded_int(self.game_count, "pair game_count", minimum=1, maximum=MAX_PARTITION_GAMES)

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "game_count": self.game_count,
            "players": list(self.players),
            "unordered_pair_id": self.unordered_pair_id,
        }


def _scope_members(
    receipt: RetrospectiveCandidatePartitionReceipt, scope: str
) -> tuple[CandidatePartitionMember, ...]:
    if scope == "development-members":
        return receipt.development_members
    if scope == "holdout-members":
        return receipt.holdout_members
    return tuple(sorted(
        (*receipt.development_members, *receipt.holdout_members),
        key=lambda item: (item.event_start_utc, item.source_game_id),
    ))


def _ppm(numerator: int, denominator: int) -> int:
    return 0 if denominator == 0 else numerator * 1_000_000 // denominator


@dataclass(frozen=True, slots=True)
class CandidateDependenceAuditReceipt:
    policy: ChessDyadicDependencePolicy
    source_game_ids: tuple[str, ...]
    player_game_counts: tuple[CandidateDependenceCount, ...]
    pair_game_counts: tuple[CandidatePairDependenceCount, ...]
    event_day_game_counts: tuple[CandidateDependenceCount, ...]
    normalized_control_game_counts: tuple[CandidateDependenceCount, ...]
    largest_player_game_count: int
    largest_pair_game_count: int
    player_game_hhi_numerator: int
    player_game_hhi_denominator: int
    pair_game_hhi_numerator: int
    pair_game_hhi_denominator: int
    blockers: tuple[str, ...]
    contract_version: str = CANDIDATE_DEPENDENCE_AUDIT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_DEPENDENCE_AUDIT_VERSION:
            raise CandidatePartitionError("dependence audit contract version is unsupported")
        if not isinstance(self.policy, ChessDyadicDependencePolicy):
            raise CandidatePartitionError("dependence audit policy must be typed")
        if type(self.source_game_ids) is not tuple or len(self.source_game_ids) > MAX_PARTITION_GAMES:
            raise CandidatePartitionError("source_game_ids must be a bounded immutable tuple")
        observed_game_ids = tuple(
            _identifier(item, "source_game_ids item") for item in self.source_game_ids
        )
        if len(set(observed_game_ids)) != len(observed_game_ids):
            raise CandidatePartitionError("source_game_ids must be unique")
        for name, item_type in (
            ("player_game_counts", CandidateDependenceCount),
            ("pair_game_counts", CandidatePairDependenceCount),
            ("event_day_game_counts", CandidateDependenceCount),
            ("normalized_control_game_counts", CandidateDependenceCount),
        ):
            values = _typed_tuple(getattr(self, name), name, item_type, maximum=MAX_PARTITION_GAMES * 2)
            keys = tuple(
                item.unordered_pair_id if isinstance(item, CandidatePairDependenceCount) else item.key
                for item in values
            )
            if keys != tuple(sorted(set(keys))):
                raise CandidatePartitionError(f"{name} is not canonical")
            for item in values:
                item.__post_init__()
        if any(_DAY_RE.fullmatch(item.key) is None for item in self.event_day_game_counts):
            raise CandidatePartitionError("event-day count key is malformed")
        n = len(self.source_game_ids)
        for name, maximum in (
            ("largest_player_game_count", n),
            ("largest_pair_game_count", n),
            ("player_game_hhi_numerator", (2 * n) ** 2),
            ("player_game_hhi_denominator", (2 * n) ** 2),
            ("pair_game_hhi_numerator", n**2),
            ("pair_game_hhi_denominator", n**2),
        ):
            _bounded_int(getattr(self, name), name, minimum=0, maximum=max(0, maximum))
        if n == 0:
            if any(
                (
                    self.player_game_counts,
                    self.pair_game_counts,
                    self.event_day_game_counts,
                    self.normalized_control_game_counts,
                )
            ):
                raise CandidatePartitionError("empty dependence audit has nonempty counts")
        elif (
            sum(item.game_count for item in self.player_game_counts) != 2 * n
            or sum(item.game_count for item in self.pair_game_counts) != n
            or sum(item.game_count for item in self.event_day_game_counts) != n
            or sum(item.game_count for item in self.normalized_control_game_counts) != n
            or self.player_game_hhi_denominator != (2 * n) ** 2
            or self.pair_game_hhi_denominator != n**2
        ):
            raise CandidatePartitionError("dependence audit counts are inconsistent")
        _canonical_text_tuple(self.blockers, "blockers", maximum=64)

    def _unchecked_content_mapping(
        self,
        *,
        policy_content: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        record_content_mapping_materialization()
        game_count = len(self.source_game_ids)
        if policy_content is None:
            policy_content = self.policy._unchecked_content_mapping()
        return {
            "blockers": list(self.blockers),
            "claim_boundary": {
                "effective_sample_size_reason": "statistic-and-dependence-estimator-not-executed",
                "effective_sample_size_status": "not_estimated",
                "fit_unlock": False,
                "independence_claim": False,
                "power_claim": False,
                "raw_n_is_effective_n": False,
            },
            "contract_version": self.contract_version,
            "event_day_game_counts": [item._unchecked_mapping() for item in self.event_day_game_counts],
            "game_count": game_count,
            "largest_pair_game_count": self.largest_pair_game_count,
            "largest_pair_game_share_ppm": _ppm(self.largest_pair_game_count, game_count),
            "largest_player_exposure_share_ppm": _ppm(self.largest_player_game_count, 2 * game_count),
            "largest_player_game_count": self.largest_player_game_count,
            "largest_player_game_share_ppm": _ppm(self.largest_player_game_count, game_count),
            "normalized_control_game_counts": [
                item._unchecked_mapping()
                for item in self.normalized_control_game_counts
            ],
            "pair_game_counts": [item._unchecked_mapping() for item in self.pair_game_counts],
            "pair_game_hhi": {
                "denominator": self.pair_game_hhi_denominator,
                "numerator": self.pair_game_hhi_numerator,
            },
            "player_game_counts": [item._unchecked_mapping() for item in self.player_game_counts],
            "player_game_hhi": {
                "denominator": self.player_game_hhi_denominator,
                "numerator": self.player_game_hhi_numerator,
            },
            "policy_id": semantic_id(
                CHESS_DYADIC_DEPENDENCE_POLICY_VERSION,
                policy_content,
            ),
            "source_game_ids": list(self.source_game_ids),
        }

    @property
    def audit_id(self) -> str:
        validate_candidate_dependence_audit(self)
        return semantic_id(CANDIDATE_DEPENDENCE_AUDIT_VERSION, self._unchecked_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_dependence_audit(self)
        content = self._unchecked_content_mapping()
        return _identified_mapping(
            CANDIDATE_DEPENDENCE_AUDIT_VERSION,
            "audit_id",
            content,
        )


@runtime_operation("dependence_rebuild", "dependence_rebuilds")
def _build_candidate_dependence_audit_from_validated_policy(
    policy: ChessDyadicDependencePolicy,
) -> CandidateDependenceAuditReceipt:
    members = _scope_members(policy.partition, policy.membership_scope)
    player_counts: dict[str, int] = {}
    pair_counts: dict[str, tuple[tuple[str, str], int]] = {}
    day_counts: dict[str, int] = {}
    control_counts: dict[str, int] = {}
    for member in members:
        for player in (member.white_player_id, member.black_player_id):
            player_counts[player] = player_counts.get(player, 0) + 1
        pair_players = tuple(sorted((member.white_player_id, member.black_player_id)))
        old = pair_counts.get(member.unordered_pair_id)
        if old is not None and old[0] != pair_players:
            raise CandidatePartitionError("replayed pair identity has conflicting players")
        pair_counts[member.unordered_pair_id] = (pair_players, 1 if old is None else old[1] + 1)
        day = member.event_start_utc.date().isoformat()
        day_counts[day] = day_counts.get(day, 0) + 1
        control_counts[member.normalized_control_id] = control_counts.get(member.normalized_control_id, 0) + 1
    player_rows = tuple(
        CandidateDependenceCount(key=key, game_count=value)
        for key, value in sorted(player_counts.items())
    )
    pair_rows = tuple(
        CandidatePairDependenceCount(unordered_pair_id=key, players=value[0], game_count=value[1])
        for key, value in sorted(pair_counts.items())
    )
    day_rows = tuple(
        CandidateDependenceCount(key=key, game_count=value)
        for key, value in sorted(day_counts.items())
    )
    control_rows = tuple(
        CandidateDependenceCount(key=key, game_count=value)
        for key, value in sorted(control_counts.items())
    )
    n = len(members)
    largest_player = max(player_counts.values(), default=0)
    largest_pair = max((value[1] for value in pair_counts.values()), default=0)
    blockers = [
        "effective_sample_size_not_estimated",
        "independence_not_assumed",
    ]
    if len(player_counts) < policy.minimum_distinct_players:
        blockers.append("minimum_distinct_players_not_met")
    if len(pair_counts) < policy.minimum_distinct_pairs:
        blockers.append("minimum_distinct_pairs_not_met")
    if len(day_counts) < policy.minimum_event_days:
        blockers.append("minimum_event_days_not_met")
    if _ppm(largest_player, n) > policy.max_player_game_share_ppm:
        blockers.append("max_player_game_share_exceeded")
    if _ppm(largest_pair, n) > policy.max_pair_game_share_ppm:
        blockers.append("max_pair_game_share_exceeded")
    source_entries = {
        entry.source_game_id: entry for entry in policy.partition.policy.source_inventory.entries
    }
    if n and not any(source_entries[item.source_game_id].tiers.operational_eligible for item in members):
        blockers.append("operational_evidence_unavailable")
    return CandidateDependenceAuditReceipt(
        policy=policy,
        source_game_ids=tuple(item.source_game_id for item in members),
        player_game_counts=player_rows,
        pair_game_counts=pair_rows,
        event_day_game_counts=day_rows,
        normalized_control_game_counts=control_rows,
        largest_player_game_count=largest_player,
        largest_pair_game_count=largest_pair,
        player_game_hhi_numerator=sum(value * value for value in player_counts.values()),
        player_game_hhi_denominator=(2 * n) ** 2,
        pair_game_hhi_numerator=sum(value[1] * value[1] for value in pair_counts.values()),
        pair_game_hhi_denominator=n**2,
        blockers=tuple(sorted(blockers)),
    )


def build_candidate_dependence_audit(
    policy: ChessDyadicDependencePolicy,
) -> CandidateDependenceAuditReceipt:
    """Recompute crossed exposure counts without consulting outcomes or features."""

    validate_chess_dyadic_dependence_policy(policy)
    return _build_candidate_dependence_audit_from_validated_policy(policy)


@runtime_operation("validate", "validate_calls")
def validate_candidate_dependence_audit(value: CandidateDependenceAuditReceipt) -> None:
    try:
        if not isinstance(value, CandidateDependenceAuditReceipt):
            raise CandidatePartitionError("dependence audit must be typed")
        value.__post_init__()
        validate_chess_dyadic_dependence_policy(value.policy)
        rebuilt = _build_candidate_dependence_audit_from_validated_policy(
            value.policy
        )
        if value != rebuilt:
            raise CandidatePartitionError(
                "dependence audit differs from complete source-replayed membership"
            )
        _strict_json(value._unchecked_content_mapping(), "dependence audit")
    except CandidatePartitionError:
        raise
    except (AttributeError, CandidateInventoryError, TypeError, ValueError, OverflowError) as exc:
        raise CandidatePartitionError("dependence audit cannot authenticate its source") from exc


def _outcome_blind_policy_mapping(policy: CandidatePartitionPolicy) -> dict[str, object]:
    """Return only fixed chronology choices, never source or outcome receipts."""

    return {
        "allowed_normalized_control_ids": list(
            policy.allowed_normalized_control_ids
        ),
        "allowed_rules": list(policy.allowed_rules),
        "bounds": _identified_mapping(
            "candidate-partition-bounds-v1",
            "bounds_id",
            policy.bounds.to_mapping(),
        ),
        "contract_version": policy.contract_version,
        "development_end_utc": utc_text(policy.development_end_utc),
        "development_start_utc": utc_text(policy.development_start_utc),
        "embargo_seconds": policy.embargo_seconds,
        "entry_selector": "retrospective-eligible-only-v1",
        "estimand_id": "future-games-observed-player-universe-v1",
        "holdout_end_utc": utc_text(policy.holdout_end_utc),
        "holdout_start_utc": utc_text(policy.holdout_start_utc),
        "label_availability_rule": (
            "retrospective-label-strictly-before-development-end-v1"
        ),
        "membership_clock": "event-start-utc-v1",
    }


@dataclass(frozen=True, slots=True)
class CandidatePartitionDecision:
    """An outcome-blind membership commitment derived from a replayed receipt.

    This deliberately excludes inventory, entry, fact, lineage, and audit IDs.
    It can therefore remain stable when results change while the neutral game
    universe and chronology choices remain identical.  The full receipt and
    planning artifact still bind source-sensitive provenance separately.
    """

    partition: RetrospectiveCandidatePartitionReceipt = field(repr=False, compare=False)
    development_source_game_ids: tuple[str, ...]
    embargo_source_game_ids: tuple[str, ...]
    holdout_source_game_ids: tuple[str, ...]
    exclusions: tuple[tuple[str, str], ...]
    contract_version: str = CANDIDATE_PARTITION_DECISION_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_PARTITION_DECISION_VERSION:
            raise CandidatePartitionError("partition decision contract version is unsupported")
        if not isinstance(self.partition, RetrospectiveCandidatePartitionReceipt):
            raise CandidatePartitionError("partition decision receipt must be typed")
        groups = (
            ("development_source_game_ids", self.development_source_game_ids),
            ("embargo_source_game_ids", self.embargo_source_game_ids),
            ("holdout_source_game_ids", self.holdout_source_game_ids),
        )
        all_ids: list[str] = []
        for name, value in groups:
            if type(value) is not tuple or len(value) > self.partition.policy.bounds.max_games:
                raise CandidatePartitionError(f"{name} must be a bounded immutable tuple")
            ids = tuple(_identifier(item, f"{name} item") for item in value)
            if len(set(ids)) != len(ids):
                raise CandidatePartitionError(f"{name} must be unique")
            all_ids.extend(ids)
        if type(self.exclusions) is not tuple or len(self.exclusions) > self.partition.policy.bounds.max_games:
            raise CandidatePartitionError("decision exclusions must be a bounded immutable tuple")
        exclusion_ids: list[str] = []
        allowed_reasons = {
            "after-holdout-window",
            "before-development-window",
            "development-label-not-strictly-available",
            "not-retrospective-eligible",
            "normalized-control-not-allowed",
            "rule-not-allowed",
        }
        for item in self.exclusions:
            if type(item) is not tuple or len(item) != 2:
                raise CandidatePartitionError("decision exclusion must be an exact pair")
            source_game_id = _identifier(item[0], "decision exclusion source_game_id")
            if item[1] not in allowed_reasons:
                raise CandidatePartitionError("decision exclusion reason is unsupported")
            exclusion_ids.append(source_game_id)
        if len(set(exclusion_ids)) != len(exclusion_ids):
            raise CandidatePartitionError("decision exclusions must be unique")
        all_ids.extend(exclusion_ids)
        if len(set(all_ids)) != len(all_ids):
            raise CandidatePartitionError("partition decision repeats a source game")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        record_content_mapping_materialization()
        return {
            "claim_boundary": {
                "outcomes_used_for_membership": False,
                "source_sensitive_provenance_bound": False,
            },
            "contract_version": self.contract_version,
            "development_source_game_ids": list(self.development_source_game_ids),
            "embargo_source_game_ids": list(self.embargo_source_game_ids),
            "exclusions": [
                {"reason": reason, "source_game_id": source_game_id}
                for source_game_id, reason in self.exclusions
            ],
            "holdout_source_game_ids": list(self.holdout_source_game_ids),
            "policy": _outcome_blind_policy_mapping(self.partition.policy),
        }

    @property
    def decision_id(self) -> str:
        validate_candidate_partition_decision(self)
        return semantic_id(CANDIDATE_PARTITION_DECISION_VERSION, self._unchecked_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_partition_decision(self)
        content = self._unchecked_content_mapping()
        return _identified_mapping(
            CANDIDATE_PARTITION_DECISION_VERSION,
            "decision_id",
            content,
        )


def _build_candidate_partition_decision_from_validated_partition(
    partition: RetrospectiveCandidatePartitionReceipt,
) -> CandidatePartitionDecision:
    return CandidatePartitionDecision(
        partition=partition,
        development_source_game_ids=tuple(
            item.source_game_id for item in partition.development_members
        ),
        embargo_source_game_ids=tuple(
            item.source_game_id for item in partition.embargo_members
        ),
        holdout_source_game_ids=tuple(
            item.source_game_id for item in partition.holdout_members
        ),
        exclusions=tuple(
            (item.member.source_game_id, item.reason) for item in partition.exclusions
        ),
    )


def build_candidate_partition_decision(
    partition: RetrospectiveCandidatePartitionReceipt,
) -> CandidatePartitionDecision:
    """Build the neutral membership decision from one complete source replay."""

    validate_retrospective_candidate_partition_receipt(partition)
    return _build_candidate_partition_decision_from_validated_partition(partition)


@runtime_operation("validate", "validate_calls")
def validate_candidate_partition_decision(value: CandidatePartitionDecision) -> None:
    try:
        if not isinstance(value, CandidatePartitionDecision):
            raise CandidatePartitionError("partition decision must be typed")
        value.__post_init__()
        validate_retrospective_candidate_partition_receipt(value.partition)
        if value != _build_candidate_partition_decision_from_validated_partition(
            value.partition
        ):
            raise CandidatePartitionError(
                "partition decision differs from complete outcome-blind source replay"
            )
        _strict_json(value._unchecked_content_mapping(), "partition decision")
    except CandidatePartitionError:
        raise
    except (AttributeError, CandidateInventoryError, TypeError, ValueError, OverflowError) as exc:
        raise CandidatePartitionError("partition decision cannot authenticate its source") from exc


def _validate_dependence_audit_against_validated_partition(
    value: CandidateDependenceAuditReceipt,
    partition: RetrospectiveCandidatePartitionReceipt,
) -> None:
    """Validate an audit while reusing only this call's exact partition replay."""

    if not isinstance(value, CandidateDependenceAuditReceipt):
        raise CandidatePartitionError("dependence audit must be typed")
    if value.policy.partition is not partition:
        validate_candidate_dependence_audit(value)
        if value.policy.partition != partition:
            raise CandidatePartitionError(
                "dependence audit is bound to a different partition receipt"
            )
        return
    value.__post_init__()
    value.policy.__post_init__()
    rebuilt = _build_candidate_dependence_audit_from_validated_policy(value.policy)
    if value != rebuilt:
        raise CandidatePartitionError(
            "dependence audit differs from complete source-replayed membership"
        )
    _strict_json(value._unchecked_content_mapping(), "dependence audit")


def _validate_decision_against_validated_partition(
    value: CandidatePartitionDecision,
    partition: RetrospectiveCandidatePartitionReceipt,
) -> None:
    """Validate a decision while reusing only this call's exact partition replay."""

    if not isinstance(value, CandidatePartitionDecision):
        raise CandidatePartitionError("partition decision must be typed")
    if value.partition is not partition:
        validate_candidate_partition_decision(value)
        if value.partition != partition:
            raise CandidatePartitionError(
                "partition decision is bound to a different partition receipt"
            )
        return
    value.__post_init__()
    rebuilt = _build_candidate_partition_decision_from_validated_partition(partition)
    if value != rebuilt:
        raise CandidatePartitionError(
            "partition decision differs from complete outcome-blind source replay"
        )
    _strict_json(value._unchecked_content_mapping(), "partition decision")


@dataclass(frozen=True, slots=True)
class CandidatePartitionPlanningArtifact:
    """One canonical source-bound partition and dependence planning artifact."""

    partition: RetrospectiveCandidatePartitionReceipt
    dependence_audit: CandidateDependenceAuditReceipt
    decision: CandidatePartitionDecision
    contract_version: str = CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION:
            raise CandidatePartitionError("partition planning artifact contract version is unsupported")
        if not isinstance(self.partition, RetrospectiveCandidatePartitionReceipt):
            raise CandidatePartitionError("planning artifact partition must be typed")
        if not isinstance(self.dependence_audit, CandidateDependenceAuditReceipt):
            raise CandidatePartitionError("planning artifact dependence audit must be typed")
        if not isinstance(self.decision, CandidatePartitionDecision):
            raise CandidatePartitionError("planning artifact decision must be typed")

    @property
    def bounds(self) -> CandidatePartitionBounds:
        return self.partition.policy.bounds

    def _unchecked_content_mapping(
        self,
        *,
        source_inventory_id: str | None = None,
    ) -> dict[str, object]:
        record_content_mapping_materialization()
        decision = self.decision._unchecked_content_mapping()
        partition = self.partition._unchecked_content_mapping(
            source_inventory_id=source_inventory_id
        )
        dependence_policy = self.dependence_audit.policy._unchecked_content_mapping(
            partition_content=partition
        )
        dependence_audit = self.dependence_audit._unchecked_content_mapping(
            policy_content=dependence_policy
        )
        return {
            "claim_boundary": {
                "fit_unlock": False,
                "outcomes_used_for_membership": False,
                "planning_only": True,
                "training_rows_constructed": False,
            },
            "contract_version": self.contract_version,
            "decision": decision,
            "decision_id": semantic_id(
                CANDIDATE_PARTITION_DECISION_VERSION,
                decision,
            ),
            "dependence_audit": dependence_audit,
            "dependence_audit_id": semantic_id(
                CANDIDATE_DEPENDENCE_AUDIT_VERSION,
                dependence_audit,
            ),
            "partition": partition,
            "partition_receipt_id": semantic_id(
                CANDIDATE_PARTITION_RECEIPT_VERSION,
                partition,
            ),
        }

    @property
    def artifact_id(self) -> str:
        validate_candidate_partition_planning_artifact(self)
        return semantic_id(
            CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION,
            self._unchecked_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_partition_planning_artifact(self)
        content = self._unchecked_content_mapping()
        return _identified_mapping(
            CANDIDATE_PARTITION_PLANNING_ARTIFACT_VERSION,
            "artifact_id",
            content,
        )


def build_candidate_partition_planning_artifact(
    partition: RetrospectiveCandidatePartitionReceipt,
    dependence_audit: CandidateDependenceAuditReceipt,
) -> CandidatePartitionPlanningArtifact:
    """Combine full provenance receipts with their separate neutral decision."""

    validate_retrospective_candidate_partition_receipt(partition)
    _validate_dependence_audit_against_validated_partition(
        dependence_audit,
        partition,
    )
    return CandidatePartitionPlanningArtifact(
        partition=partition,
        dependence_audit=dependence_audit,
        decision=_build_candidate_partition_decision_from_validated_partition(
            partition
        ),
    )


@runtime_operation("validate", "validate_calls")
def validate_candidate_partition_planning_artifact(
    value: CandidatePartitionPlanningArtifact,
) -> None:
    try:
        if not isinstance(value, CandidatePartitionPlanningArtifact):
            raise CandidatePartitionError("partition planning artifact must be typed")
        value.__post_init__()
        validate_retrospective_candidate_partition_receipt(value.partition)
        _validate_dependence_audit_against_validated_partition(
            value.dependence_audit,
            value.partition,
        )
        _validate_decision_against_validated_partition(
            value.decision,
            value.partition,
        )
        rebuilt = CandidatePartitionPlanningArtifact(
            partition=value.partition,
            dependence_audit=value.dependence_audit,
            decision=_build_candidate_partition_decision_from_validated_partition(
                value.partition
            ),
        )
        if value != rebuilt:
            raise CandidatePartitionError(
                "partition planning artifact differs from complete source replay"
            )
        _strict_json(value._unchecked_content_mapping(), "partition planning artifact")
    except CandidatePartitionError:
        raise
    except (AttributeError, CandidateInventoryError, TypeError, ValueError, OverflowError) as exc:
        raise CandidatePartitionError("partition planning artifact cannot authenticate its source") from exc


@runtime_operation("render", "render_calls")
def render_retrospective_candidate_partition_bytes(
    value: RetrospectiveCandidatePartitionReceipt,
) -> bytes:
    mapping = value.to_mapping()
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > value.policy.bounds.max_artifact_bytes:
        raise CandidatePartitionError("partition artifact exceeds its byte bound")
    return raw


@runtime_operation("render", "render_calls")
def render_candidate_dependence_audit_bytes(value: CandidateDependenceAuditReceipt) -> bytes:
    mapping = value.to_mapping()
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > value.policy.partition.policy.bounds.max_artifact_bytes:
        raise CandidatePartitionError("dependence artifact exceeds its byte bound")
    return raw


@runtime_operation("render", "render_calls")
def render_candidate_partition_planning_artifact_bytes(
    value: CandidatePartitionPlanningArtifact,
) -> bytes:
    """Render the combined canonical provenance artifact with one trailing LF."""

    mapping = value.to_mapping()
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > value.bounds.max_artifact_bytes:
        raise CandidatePartitionError("partition planning artifact exceeds its byte bound")
    return raw


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CandidatePartitionError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise CandidatePartitionError(f"non-finite JSON value is forbidden: {value}")


def _json_depth(value: object, depth: int = 0) -> int:
    if depth > MAX_PARTITION_JSON_DEPTH:
        raise CandidatePartitionError("partition JSON exceeds its depth bound")
    if isinstance(value, Mapping):
        return max((_json_depth(item, depth + 1) for item in value.values()), default=depth)
    if isinstance(value, list):
        return max((_json_depth(item, depth + 1) for item in value), default=depth)
    return depth


def _bounded_json_payload(
    value: object,
    *,
    max_games: int,
    max_text_bytes: int,
    depth: int = 0,
) -> None:
    if depth > MAX_PARTITION_JSON_DEPTH:
        raise CandidatePartitionError("partition JSON exceeds its depth bound")
    if value is None or type(value) in {bool, int}:
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > max_text_bytes:
            raise CandidatePartitionError("partition JSON contains oversized text")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CandidatePartitionError("partition JSON contains non-finite number")
        return
    if isinstance(value, Mapping):
        if len(value) > max(32, max_games * 8):
            raise CandidatePartitionError("partition JSON contains oversized mapping")
        for key, item in value.items():
            if not isinstance(key, str) or len(key.encode("utf-8")) > max_text_bytes:
                raise CandidatePartitionError("partition JSON contains oversized key")
            _bounded_json_payload(
                item,
                max_games=max_games,
                max_text_bytes=max_text_bytes,
                depth=depth + 1,
            )
        return
    if isinstance(value, list):
        if len(value) > max_games * 8:
            raise CandidatePartitionError("partition JSON contains oversized collection")
        for item in value:
            _bounded_json_payload(
                item,
                max_games=max_games,
                max_text_bytes=max_text_bytes,
                depth=depth + 1,
            )
        return
    raise CandidatePartitionError("partition JSON contains a non-JSON value")


def _validate_bytes(
    raw: bytes,
    *,
    label: str,
    max_artifact_bytes: int,
    max_games: int,
    max_text_bytes: int,
) -> None:
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= max_artifact_bytes:
        raise CandidatePartitionError(f"{label} bytes exceed their bound")
    if not raw.endswith(b"\n"):
        raise CandidatePartitionError(f"{label} requires one trailing LF")
    try:
        parsed = json.loads(raw, object_pairs_hook=_strict_object, parse_constant=_reject_constant)
    except CandidatePartitionError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise CandidatePartitionError(f"{label} is not strict JSON") from exc
    _bounded_json_payload(
        parsed,
        max_games=max_games,
        max_text_bytes=max_text_bytes,
    )


@runtime_operation("validate", "validate_calls")
def validate_retrospective_candidate_partition_bytes(
    raw: bytes, *, replayed: RetrospectiveCandidatePartitionReceipt
) -> RetrospectiveCandidatePartitionReceipt:
    if not isinstance(replayed, RetrospectiveCandidatePartitionReceipt):
        raise CandidatePartitionError("partition source replay must be typed")
    try:
        bounds = replayed.policy.bounds
        bounds.__post_init__()
    except (AttributeError, TypeError, ValueError) as exc:
        raise CandidatePartitionError("partition source replay has invalid preflight bounds") from exc
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= bounds.max_artifact_bytes:
        raise CandidatePartitionError("partition artifact bytes exceed their bound")
    _validate_bytes(
        raw,
        label="partition artifact",
        max_artifact_bytes=bounds.max_artifact_bytes,
        max_games=bounds.max_games,
        max_text_bytes=bounds.max_text_bytes,
    )
    if raw != render_retrospective_candidate_partition_bytes(replayed):
        raise CandidatePartitionError("partition artifact differs from canonical source replay")
    return replayed


@runtime_operation("validate", "validate_calls")
def validate_candidate_dependence_audit_bytes(
    raw: bytes, *, replayed: CandidateDependenceAuditReceipt
) -> CandidateDependenceAuditReceipt:
    if not isinstance(replayed, CandidateDependenceAuditReceipt):
        raise CandidatePartitionError("dependence source replay must be typed")
    try:
        bounds = replayed.policy.partition.policy.bounds
        bounds.__post_init__()
    except (AttributeError, TypeError, ValueError) as exc:
        raise CandidatePartitionError("dependence source replay has invalid preflight bounds") from exc
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= bounds.max_artifact_bytes:
        raise CandidatePartitionError("dependence artifact bytes exceed their bound")
    _validate_bytes(
        raw,
        label="dependence artifact",
        max_artifact_bytes=bounds.max_artifact_bytes,
        max_games=bounds.max_games,
        max_text_bytes=bounds.max_text_bytes,
    )
    if raw != render_candidate_dependence_audit_bytes(replayed):
        raise CandidatePartitionError("dependence artifact differs from canonical source replay")
    return replayed


@runtime_operation("validate", "validate_calls")
def validate_candidate_partition_planning_artifact_bytes(
    raw: bytes,
    *,
    replayed: CandidatePartitionPlanningArtifact,
) -> CandidatePartitionPlanningArtifact:
    if not isinstance(replayed, CandidatePartitionPlanningArtifact):
        raise CandidatePartitionError("partition planning source replay must be typed")
    try:
        bounds = replayed.bounds
        bounds.__post_init__()
    except (AttributeError, TypeError, ValueError) as exc:
        raise CandidatePartitionError(
            "partition planning source replay has invalid preflight bounds"
        ) from exc
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= bounds.max_artifact_bytes:
        raise CandidatePartitionError("partition planning artifact bytes exceed their bound")
    _validate_bytes(
        raw,
        label="partition planning artifact",
        max_artifact_bytes=bounds.max_artifact_bytes,
        max_games=bounds.max_games,
        max_text_bytes=bounds.max_text_bytes,
    )
    if raw != render_candidate_partition_planning_artifact_bytes(replayed):
        raise CandidatePartitionError(
            "partition planning artifact differs from canonical source replay"
        )
    return replayed


@dataclass(frozen=True, slots=True)
class _PartitionPlanningWriteOutcome:
    """Immediate private writer result; it is not a durable public side-effect claim."""

    path: Path
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
            or not self.path.name
        ):
            raise CandidatePartitionError("partition planning write path must be canonical")
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise CandidatePartitionError("partition planning write sha256 is malformed")
        _bounded_int(
            self.byte_count,
            "partition planning write byte_count",
            minimum=1,
            maximum=MAX_PARTITION_ARTIFACT_BYTES,
        )


def _open_partition_direct_parent(path: Path) -> int:
    """Pin every parent component without accepting a symlink or rebind."""

    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
        or not path.name
    ):
        raise CandidatePartitionError("partition planning path must be canonical and direct")
    try:
        expected = os.lstat(path.parent)
    except OSError as exc:
        raise CandidatePartitionError("partition planning parent is unavailable") from exc
    if stat.S_ISLNK(expected.st_mode) or not stat.S_ISDIR(expected.st_mode):
        raise CandidatePartitionError("partition planning parent must be a direct directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(path.anchor, flags)
        for component in path.parent.parts[1:]:
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
        ):
            raise CandidatePartitionError("partition planning parent was rebound while opening")
        return descriptor
    except CandidatePartitionError:
        if descriptor is not None:
            os.close(descriptor)
        raise
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise CandidatePartitionError("partition planning parent cannot be opened directly") from exc


def _partition_binding_matches(
    path: Path,
    parent_fd: int,
    metadata: os.stat_result,
) -> bool:
    """Rewalk pathname to prove it still names the directly read inode."""

    try:
        rebound_fd = _open_partition_direct_parent(path)
    except CandidatePartitionError:
        return False
    try:
        if (os.fstat(parent_fd).st_dev, os.fstat(parent_fd).st_ino) != (
            os.fstat(rebound_fd).st_dev,
            os.fstat(rebound_fd).st_ino,
        ):
            return False
        current = os.stat(path.name, dir_fd=rebound_fd, follow_symlinks=False)
        return (
            stat.S_ISREG(current.st_mode)
            and stat.S_IMODE(current.st_mode) == 0o600
            and (
                current.st_dev,
                current.st_ino,
                current.st_mode,
                current.st_size,
                current.st_mtime_ns,
                current.st_ctime_ns,
            )
            == (
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_mode,
                metadata.st_size,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
            )
        )
    except OSError:
        return False
    finally:
        os.close(rebound_fd)


def _read_partition_direct_at(
    parent_fd: int,
    path: Path,
    *,
    maximum: int,
) -> tuple[bytes, os.stat_result]:
    descriptor = os.open(
        path.name,
        os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or stat.S_IMODE(before.st_mode) != 0o600:
            raise CandidatePartitionError("partition planning file must be direct mode 0600")
        if not 1 <= before.st_size <= maximum:
            raise CandidatePartitionError("partition planning file size is outside its bound")
        chunks = bytearray()
        while len(chunks) <= maximum:
            piece = os.read(descriptor, min(64 * 1024, maximum + 1 - len(chunks)))
            if not piece:
                break
            chunks.extend(piece)
        after = os.fstat(descriptor)
        if (
            len(chunks) != before.st_size
            or (
                before.st_dev,
                before.st_ino,
                before.st_mode,
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
            )
            != (
                after.st_dev,
                after.st_ino,
                after.st_mode,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            )
            or not _partition_binding_matches(path, parent_fd, after)
        ):
            raise CandidatePartitionError("partition planning file changed during direct read")
        return bytes(chunks), after
    finally:
        os.close(descriptor)


def validate_candidate_partition_planning_artifact_file_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int = MAX_PARTITION_ARTIFACT_BYTES,
) -> bytes:
    """Verify bytes, direct-path binding, and mode only; no semantic claim."""

    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise CandidatePartitionError("partition planning receipt sha256 is malformed")
    _bounded_int(
        expected_byte_count,
        "partition planning receipt byte_count",
        minimum=1,
        maximum=MAX_PARTITION_ARTIFACT_BYTES,
    )
    _bounded_int(
        maximum,
        "partition planning receipt maximum",
        minimum=1,
        maximum=MAX_PARTITION_ARTIFACT_BYTES,
    )
    if expected_byte_count > maximum:
        raise CandidatePartitionError("partition planning receipt byte_count exceeds maximum")
    parent_fd: int | None = None
    try:
        parent_fd = _open_partition_direct_parent(path)
        raw, metadata = _read_partition_direct_at(parent_fd, path, maximum=maximum)
        if (
            len(raw) != expected_byte_count
            or hashlib.sha256(raw).hexdigest() != expected_sha256
            or not _partition_binding_matches(path, parent_fd, metadata)
        ):
            raise CandidatePartitionError("partition planning file differs from its receipt")
        return raw
    except CandidatePartitionError:
        raise
    except OSError as exc:
        raise CandidatePartitionError(
            "partition planning receipt path is not a verified direct file"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def _unlink_partition_if_inode(parent_fd: int, name: str, metadata: os.stat_result) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == (metadata.st_dev, metadata.st_ino):
        os.unlink(name, dir_fd=parent_fd)


def write_candidate_partition_planning_artifact(
    path: Path,
    value: CandidatePartitionPlanningArtifact,
) -> _PartitionPlanningWriteOutcome:
    """Crash-safely create or exact-reuse one direct canonical planning file."""

    if not isinstance(value, CandidatePartitionPlanningArtifact):
        raise CandidatePartitionError("partition planning publication value must be typed")
    raw = render_candidate_partition_planning_artifact_bytes(value)
    digest = hashlib.sha256(raw).hexdigest()
    parent_fd = _open_partition_direct_parent(path)
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned: os.stat_result | None = None
    try:
        try:
            existing, existing_metadata = _read_partition_direct_at(
                parent_fd, path, maximum=value.bounds.max_artifact_bytes
            )
        except FileNotFoundError:
            existing = None
            existing_metadata = None
        if existing is not None:
            if existing != raw:
                raise CandidatePartitionError("partition planning publication path has conflicting bytes")
            validate_candidate_partition_planning_artifact_bytes(existing, replayed=value)
            if existing_metadata is None or not _partition_binding_matches(
                path, parent_fd, existing_metadata
            ):
                raise CandidatePartitionError("partition planning exact reuse lost pathname binding")
            return _PartitionPlanningWriteOutcome(path, digest, len(raw))

        descriptor: int | None = None
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        if descriptor is None or stage_name is None:
            raise CandidatePartitionError("unable to allocate partition planning staging name")
        try:
            stage_metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise CandidatePartitionError("partition planning staging inode is invalid")
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidatePartitionError("partition planning staging write made no progress")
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
                raise CandidatePartitionError("partition planning staging inode is invalid")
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
            published_owned = stage_metadata
        except FileExistsError:
            pass
        if stage_metadata is None:
            raise CandidatePartitionError("partition planning staging state was lost")
        _unlink_partition_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, metadata = _read_partition_direct_at(
            parent_fd, path, maximum=value.bounds.max_artifact_bytes
        )
        if published != raw:
            raise CandidatePartitionError("partition planning publication has conflicting bytes")
        validate_candidate_partition_planning_artifact_bytes(published, replayed=value)
        if not _partition_binding_matches(path, parent_fd, metadata):
            raise CandidatePartitionError("partition planning publication lost pathname binding")
        outcome = _PartitionPlanningWriteOutcome(path, digest, len(raw))
        published_owned = None
        return outcome
    except CandidatePartitionError:
        raise
    except OSError as exc:
        raise CandidatePartitionError("partition planning publication failed") from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_partition_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned is not None:
            _unlink_partition_if_inode(parent_fd, path.name, published_owned)
            os.fsync(parent_fd)
        os.close(parent_fd)
