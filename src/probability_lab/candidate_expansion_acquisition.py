"""Permission-gated fixed-month acquisition for candidate corpus expansion.

The outcome-blind expansion plan already decides which player-months matter.
This module only turns those fixed units into serial Chess.com JSON/PGN source
requests under an explicit permission.  It never asks for ``latest``, chooses a
correction implicitly, starts an engine, constructs rows, fits, or scores.

Durable checkpoints prove that one exact bundle is currently replayable for a
planned player-month.  They do not prove which process performed the network
request, and they are not automatically converted into a cohort source intent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile
from typing import Callable, Final, Mapping, Protocol

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion import (
    CandidateExpansionError,
    CandidateExpansionPlan,
    validate_candidate_expansion_plan,
)
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingError,
    CandidateExpansionSourceBindingPlan,
    CandidateExpansionSourceBindingPolicy,
    CandidateExpansionSourceBindingUnit,
    build_candidate_expansion_source_binding_plan,
    validate_candidate_expansion_source_binding_plan,
)
from probability_lab.chesscom import ChessComRequest
from probability_lab.chesscom_inventory import TrustedChessComMonthBundle
from probability_lab.chesscom_variant_quarantine import (
    ChessComMonthlyJsonStandardSubset,
    ChessComMonthlyPgnStandardSubset,
)
from probability_lab.domain import DomainValidationError


CANDIDATE_EXPANSION_ACQUISITION_POLICY_VERSION: Final = (
    "chess-candidate-expansion-acquisition-policy-v1"
)
CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION: Final = (
    "chess-candidate-expansion-acquisition-plan-v1"
)
CANDIDATE_EXPANSION_ACQUISITION_ARTIFACT_VERSION: Final = (
    "chess-candidate-expansion-acquisition-artifact-v1"
)
CANDIDATE_EXPANSION_ACQUISITION_CHECKPOINT_VERSION: Final = (
    "chess-candidate-expansion-acquisition-checkpoint-v1"
)
CANDIDATE_EXPANSION_ACQUISITION_RESULT_VERSION: Final = (
    "chess-candidate-expansion-acquisition-result-v1"
)
MAX_ACQUISITION_UNITS: Final = 32
MAX_ACQUISITION_REQUESTS: Final = 64
MAX_ACQUISITION_CHECKPOINT_BYTES: Final = 256 * 1024
MAX_ACQUISITION_POLICY_BYTES: Final = 256 * 1024
MAX_ACQUISITION_SOURCE_STORE_BYTES: Final = 256 * 1024 * 1024
MAX_ACQUISITION_TEXT_BYTES: Final = 4096
MAX_ACQUISITION_JSON_DEPTH: Final = 24
_MONTH_RE = re.compile(r"^[0-9]{4}-(0[1-9]|1[0-2])$")
_BUNDLE_RE = re.compile(r"^chesscom-month-bundle-v2:[0-9a-f]{64}$")
_IDENTITY_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")
_DirectoryAuthority = tuple[int, int, int, int, int]


class CandidateExpansionAcquisitionError(DomainValidationError):
    """A fixed-month acquisition plan, checkpoint, or result is unsafe."""


class _Collector(Protocol):
    store: object
    clock: Callable[[], object]

    def collect(self, request_contract: ChessComRequest) -> object:
        ...


CollectorFactory = Callable[[str, Path], _Collector]


def _text(value: object, field_name: str, *, maximum: int = 4096) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise CandidateExpansionAcquisitionError(
            f"{field_name} must be bounded canonical text"
        )
    return value


def _player(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=128)
    try:
        canonical = ChessComRequest.archives(text).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise CandidateExpansionAcquisitionError(
            f"{field_name} is not a canonical Chess.com handle"
        ) from exc
    if canonical != text:
        raise CandidateExpansionAcquisitionError(
            f"{field_name} is not a canonical Chess.com handle"
        )
    return text


def _month(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=7)
    if _MONTH_RE.fullmatch(text) is None:
        raise CandidateExpansionAcquisitionError(f"{field_name} must be YYYY-MM")
    return text


def _identity(value: object, field_name: str) -> str:
    text = _text(value, field_name)
    if _IDENTITY_RE.fullmatch(text) is None:
        raise CandidateExpansionAcquisitionError(f"{field_name} is malformed")
    return text


def _bundle_id(value: object, field_name: str) -> str:
    text = _text(value, field_name)
    if _BUNDLE_RE.fullmatch(text) is None:
        raise CandidateExpansionAcquisitionError(f"{field_name} is malformed")
    return text


def _bounded_int(
    value: object,
    field_name: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise CandidateExpansionAcquisitionError(
            f"{field_name} must be an integer from {minimum} through {maximum}"
        )
    return value


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionBounds:
    max_units: int = 14
    max_total_requests: int = 28
    max_checkpoint_bytes: int = MAX_ACQUISITION_CHECKPOINT_BYTES
    max_source_store_bytes: int = 64 * 1024 * 1024
    max_json_depth: int = MAX_ACQUISITION_JSON_DEPTH
    max_text_bytes: int = MAX_ACQUISITION_TEXT_BYTES

    def __post_init__(self) -> None:
        _bounded_int(
            self.max_units,
            "acquisition max_units",
            minimum=1,
            maximum=MAX_ACQUISITION_UNITS,
        )
        _bounded_int(
            self.max_total_requests,
            "acquisition max_total_requests",
            minimum=2,
            maximum=MAX_ACQUISITION_REQUESTS,
        )
        if self.max_total_requests < self.max_units * 2:
            raise CandidateExpansionAcquisitionError(
                "acquisition request bound cannot cover two formats per unit"
            )
        _bounded_int(
            self.max_checkpoint_bytes,
            "acquisition max_checkpoint_bytes",
            minimum=1024,
            maximum=MAX_ACQUISITION_CHECKPOINT_BYTES,
        )
        _bounded_int(
            self.max_source_store_bytes,
            "acquisition max_source_store_bytes",
            minimum=1024 * 1024,
            maximum=MAX_ACQUISITION_SOURCE_STORE_BYTES,
        )
        _bounded_int(
            self.max_json_depth,
            "acquisition max_json_depth",
            minimum=4,
            maximum=MAX_ACQUISITION_JSON_DEPTH,
        )
        _bounded_int(
            self.max_text_bytes,
            "acquisition max_text_bytes",
            minimum=64,
            maximum=MAX_ACQUISITION_TEXT_BYTES,
        )

    def to_mapping(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "max_checkpoint_bytes": self.max_checkpoint_bytes,
            "max_json_depth": self.max_json_depth,
            "max_source_store_bytes": self.max_source_store_bytes,
            "max_text_bytes": self.max_text_bytes,
            "max_total_requests": self.max_total_requests,
            "max_units": self.max_units,
        }


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionPolicy:
    contract_version: str = CANDIDATE_EXPANSION_ACQUISITION_POLICY_VERSION
    source_contract: str = "chesscom-standard-subset-fixed-month-v1"
    request_formats: tuple[str, ...] = ("json", "pgn")
    request_order: str = "player-month-canonical-json-then-pgn-serial"
    bounds: CandidateExpansionAcquisitionBounds = (
        CandidateExpansionAcquisitionBounds()
    )

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_EXPANSION_ACQUISITION_POLICY_VERSION:
            raise CandidateExpansionAcquisitionError(
                "acquisition policy version is unsupported"
            )
        if self.source_contract != "chesscom-standard-subset-fixed-month-v1":
            raise CandidateExpansionAcquisitionError(
                "acquisition source contract is unsupported"
            )
        if self.request_formats != ("json", "pgn"):
            raise CandidateExpansionAcquisitionError(
                "acquisition formats must remain exact JSON then PGN"
            )
        if self.request_order != "player-month-canonical-json-then-pgn-serial":
            raise CandidateExpansionAcquisitionError(
                "acquisition request order is unsupported"
            )
        if not isinstance(self.bounds, CandidateExpansionAcquisitionBounds):
            raise CandidateExpansionAcquisitionError(
                "acquisition policy bounds must be typed"
            )
        self.bounds.__post_init__()

    def _content_mapping(self) -> dict[str, object]:
        return {
            "bounds": self.bounds.to_mapping(),
            "contract_version": self.contract_version,
            "request_formats": list(self.request_formats),
            "request_order": self.request_order,
            "source_contract": self.source_contract,
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            CANDIDATE_EXPANSION_ACQUISITION_POLICY_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY: Final = (
    CandidateExpansionAcquisitionPolicy()
)


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionPermissions:
    allow_source_writes: bool = False
    allow_network: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_source_writes) is not bool or type(self.allow_network) is not bool:
            raise CandidateExpansionAcquisitionError(
                "acquisition permissions must be booleans"
            )
        if self.allow_network and not self.allow_source_writes:
            raise CandidateExpansionAcquisitionError(
                "network permission requires source-write permission"
            )

    def to_mapping(self) -> dict[str, bool]:
        self.__post_init__()
        return {
            "allow_network": self.allow_network,
            "allow_source_writes": self.allow_source_writes,
        }


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionCheckpoint:
    acquisition_plan_id: str
    source_unit_id: str
    player_id: str
    month: str
    bundle: TrustedChessComMonthBundle

    def __post_init__(self) -> None:
        _identity(self.acquisition_plan_id, "checkpoint acquisition_plan_id")
        _identity(self.source_unit_id, "checkpoint source_unit_id")
        _player(self.player_id, "checkpoint player_id")
        _month(self.month, "checkpoint month")
        if not isinstance(self.bundle, TrustedChessComMonthBundle):
            raise CandidateExpansionAcquisitionError(
                "checkpoint bundle must be typed"
            )
        self.bundle.__post_init__()
        year, number = int(self.month[:4]), int(self.month[-2:])
        if (
            self.bundle.username != self.player_id
            or self.bundle.year != year
            or self.bundle.month != number
        ):
            raise CandidateExpansionAcquisitionError(
                "checkpoint bundle belongs to another player-month"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "acquisition_plan_id": self.acquisition_plan_id,
            "bundle": self.bundle.to_mapping(),
            "contract_version": CANDIDATE_EXPANSION_ACQUISITION_CHECKPOINT_VERSION,
            "month": self.month,
            "player_id": self.player_id,
            "source_unit_id": self.source_unit_id,
        }

    @property
    def _unchecked_checkpoint_id(self) -> str:
        return semantic_id(
            CANDIDATE_EXPANSION_ACQUISITION_CHECKPOINT_VERSION,
            self._content_mapping(),
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "checkpoint_id": self._unchecked_checkpoint_id,
            **self._content_mapping(),
        }

    @property
    def checkpoint_id(self) -> str:
        raise CandidateExpansionAcquisitionError(
            "detached checkpoint identity requires complete plan replay"
        )

    def to_mapping(self) -> dict[str, object]:
        raise CandidateExpansionAcquisitionError(
            "detached checkpoint mapping requires complete plan replay"
        )


_ACTIONS: Final = {
    "checkpoint_verified",
    "collect_fixed_month",
    "freeze_available_bundle",
    "freeze_selected_bundle",
    "blocked_store_unbound",
    "blocked_ambiguous_corrections",
    "blocked_existing_store_collection_requires_absent_destination",
}


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionAction:
    source_unit_id: str
    player_id: str
    month: str
    action: str
    candidate_bundle_ids: tuple[str, ...]
    checkpoint: CandidateExpansionAcquisitionCheckpoint | None
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        _identity(self.source_unit_id, "acquisition action source_unit_id")
        _player(self.player_id, "acquisition action player_id")
        _month(self.month, "acquisition action month")
        if self.action not in _ACTIONS:
            raise CandidateExpansionAcquisitionError(
                "acquisition action is unsupported"
            )
        if (
            not isinstance(self.candidate_bundle_ids, tuple)
            or self.candidate_bundle_ids
            != tuple(sorted(set(self.candidate_bundle_ids)))
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition candidate bundle IDs are not canonical"
            )
        for bundle_id in self.candidate_bundle_ids:
            _bundle_id(bundle_id, "acquisition candidate bundle ID")
        if (
            not isinstance(self.blockers, tuple)
            or self.blockers != tuple(sorted(set(self.blockers)))
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition blockers are not canonical"
            )
        for blocker in self.blockers:
            _text(blocker, "acquisition blocker", maximum=256)
        if self.checkpoint is not None:
            if not isinstance(
                self.checkpoint, CandidateExpansionAcquisitionCheckpoint
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition checkpoint must be typed"
                )
            self.checkpoint.__post_init__()
            if (
                self.checkpoint.source_unit_id != self.source_unit_id
                or self.checkpoint.player_id != self.player_id
                or self.checkpoint.month != self.month
                or self.checkpoint.bundle.bundle_id
                not in self.candidate_bundle_ids
                or self.action != "checkpoint_verified"
                or self.blockers
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition checkpoint disagrees with its action"
                )
        elif self.action == "checkpoint_verified":
            raise CandidateExpansionAcquisitionError(
                "verified checkpoint action has no checkpoint"
            )
        if self.action.startswith("blocked_") and not self.blockers:
            raise CandidateExpansionAcquisitionError(
                "blocked acquisition action needs a reason"
            )
        if not self.action.startswith("blocked_") and self.blockers:
            raise CandidateExpansionAcquisitionError(
                "actionable acquisition unit cannot carry blockers"
            )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "action": self.action,
            "blockers": list(self.blockers),
            "candidate_bundle_ids": list(self.candidate_bundle_ids),
            "checkpoint": (
                self.checkpoint._unchecked_mapping()
                if self.checkpoint is not None
                else None
            ),
            "month": self.month,
            "player_id": self.player_id,
            "source_unit_id": self.source_unit_id,
        }

    def to_mapping(self) -> dict[str, object]:
        raise CandidateExpansionAcquisitionError(
            "detached acquisition action requires complete plan replay"
        )


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionPlan:
    source_plan: CandidateExpansionPlan
    binding_policy: CandidateExpansionSourceBindingPolicy
    policy: CandidateExpansionAcquisitionPolicy
    binding_plan: CandidateExpansionSourceBindingPlan
    actions: tuple[CandidateExpansionAcquisitionAction, ...]
    _operator_store_bindings: tuple[tuple[str, Path], ...] = field(
        repr=False,
        compare=False,
    )
    _operator_store_parent_identities: tuple[
        tuple[str, _DirectoryAuthority], ...
    ] = field(
        repr=False,
        compare=False,
    )
    _checkpoint_directory: Path = field(repr=False, compare=False)
    _checkpoint_directory_identity: _DirectoryAuthority = field(
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.source_plan, CandidateExpansionPlan):
            raise CandidateExpansionAcquisitionError(
                "acquisition source plan must be typed"
            )
        if not isinstance(
            self.binding_policy, CandidateExpansionSourceBindingPolicy
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition binding policy must be typed"
            )
        self.binding_policy.__post_init__()
        if not isinstance(self.policy, CandidateExpansionAcquisitionPolicy):
            raise CandidateExpansionAcquisitionError(
                "acquisition policy must be typed"
            )
        self.policy.__post_init__()
        if not isinstance(self.binding_plan, CandidateExpansionSourceBindingPlan):
            raise CandidateExpansionAcquisitionError(
                "acquisition binding plan must be typed"
            )
        if self.binding_plan.source_plan is not self.source_plan:
            raise CandidateExpansionAcquisitionError(
                "acquisition binding plan is not attached to its source plan"
            )
        if self.binding_plan.policy != self.binding_policy:
            raise CandidateExpansionAcquisitionError(
                "acquisition binding policy differs from its plan"
            )
        if (
            not isinstance(self.actions, tuple)
            or not 1 <= len(self.actions) <= self.policy.bounds.max_units
            or any(
                not isinstance(item, CandidateExpansionAcquisitionAction)
                for item in self.actions
            )
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition actions exceed their typed bound"
            )
        for action in self.actions:
            action.__post_init__()
        keys = tuple((item.player_id, item.month) for item in self.actions)
        if keys != tuple(sorted(keys)) or len(set(keys)) != len(keys):
            raise CandidateExpansionAcquisitionError(
                "acquisition actions are not canonical and unique"
            )
        if not isinstance(self._operator_store_bindings, tuple):
            raise CandidateExpansionAcquisitionError(
                "acquisition operator bindings must be an immutable tuple"
            )
        binding_keys = tuple(item[0] for item in self._operator_store_bindings)
        if binding_keys != tuple(sorted(set(binding_keys))) or any(
            not isinstance(path, Path)
            for _, path in self._operator_store_bindings
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition operator bindings are malformed"
            )
        _, checkpoint_identity = _validate_checkpoint_directory(
            self._checkpoint_directory
        )
        if checkpoint_identity != self._checkpoint_directory_identity:
            raise CandidateExpansionAcquisitionError(
                "acquisition checkpoint directory identity changed"
            )
        parent_identities = tuple(
            (player, _validate_store_destination(path))
            for player, path in self._operator_store_bindings
        )
        if parent_identities != self._operator_store_parent_identities:
            raise CandidateExpansionAcquisitionError(
                "acquisition store destination parent identity changed"
            )

    def _decision_mapping_from_source_plan_id(
        self,
        source_expansion_plan_id: str,
    ) -> dict[str, object]:
        _identity(
            source_expansion_plan_id,
            "acquisition source expansion plan ID",
        )
        return {
            "binding_policy_id": self.binding_policy.policy_id,
            "policy_id": self.policy.policy_id,
            "selected_units": [
                {
                    "month": item.month,
                    "player_id": item.player_id,
                }
                for item in self.actions
            ],
            "source_expansion_plan_id": source_expansion_plan_id,
        }

    def _decision_mapping(self) -> dict[str, object]:
        return self._decision_mapping_from_source_plan_id(
            self.source_plan._unchecked_plan_id
        )

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(
            CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION,
            self._decision_mapping(),
        )

    def _content_mapping_from_validated_source_ids(
        self,
        *,
        binding_artifact_id: str,
        source_expansion_plan_id: str,
    ) -> dict[str, object]:
        _identity(binding_artifact_id, "acquisition binding artifact ID")
        return {
            "actions": [item._unchecked_mapping() for item in self.actions],
            "binding_artifact_id": binding_artifact_id,
            "claim_boundary": {
                "automatic_bundle_selection": False,
                "cohort_source_intent_emitted": False,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "historical_network_execution_claimed": False,
                "latest_month_request_used": False,
                "source_store_writes_claimed": False,
            },
            **self._decision_mapping_from_source_plan_id(
                source_expansion_plan_id
            ),
        }

    def _content_mapping(self) -> dict[str, object]:
        return self._content_mapping_from_validated_source_ids(
            binding_artifact_id=self.binding_plan._unchecked_artifact_id,
            source_expansion_plan_id=self.source_plan._unchecked_plan_id,
        )

    @property
    def _unchecked_artifact_id(self) -> str:
        return semantic_id(
            CANDIDATE_EXPANSION_ACQUISITION_ARTIFACT_VERSION,
            self._content_mapping(),
        )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "artifact_id": self._unchecked_artifact_id,
            "plan_id": self._unchecked_plan_id,
            "policy": self.policy.to_mapping(),
            **self._content_mapping(),
        }

    @property
    def plan_id(self) -> str:
        validate_candidate_expansion_acquisition_plan(self)
        return self._unchecked_plan_id

    @property
    def artifact_id(self) -> str:
        validate_candidate_expansion_acquisition_plan(self)
        return self._unchecked_artifact_id

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_expansion_acquisition_plan(self)
        return self._unchecked_mapping()


@dataclass(frozen=True, slots=True)
class CandidateExpansionAcquisitionResult:
    plan: CandidateExpansionAcquisitionPlan
    permissions: CandidateExpansionAcquisitionPermissions

    def __post_init__(self) -> None:
        if not isinstance(self.plan, CandidateExpansionAcquisitionPlan):
            raise CandidateExpansionAcquisitionError(
                "acquisition result plan must be typed"
            )
        if not isinstance(self.permissions, CandidateExpansionAcquisitionPermissions):
            raise CandidateExpansionAcquisitionError(
                "acquisition result permissions must be typed"
            )
        self.permissions.__post_init__()
        validate_candidate_expansion_acquisition_plan(self.plan)

    def _validate_public(self) -> None:
        try:
            self.__post_init__()
        except CandidateExpansionAcquisitionError:
            raise
        except Exception as exc:
            raise CandidateExpansionAcquisitionError(
                "acquisition result is structurally forged"
            ) from exc

    @property
    def _unchecked_mode(self) -> str:
        if not self.permissions.allow_source_writes:
            return "dry-run-read-only"
        if all(item.action == "checkpoint_verified" for item in self.plan.actions):
            return "source-checkpoints-verified-after-explicit-request"
        return "source-checkpoint-progress-blocked-after-explicit-request"

    def _unchecked_mapping(self) -> dict[str, object]:
        selection_candidates = [
            {
                "bundle_id": action.checkpoint.bundle.bundle_id,
                "month": action.month,
                "player_id": action.player_id,
                "status": "review-and-freeze-exact-selection",
            }
            for action in self.plan.actions
            if action.checkpoint is not None
        ]
        return {
            "claim_boundary": {
                "automatic_bundle_selection": False,
                "cohort_automation_executed": False,
                "cohort_source_intent_emitted": False,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "historical_network_execution_claimed": False,
                "source_and_checkpoint_presence_replayed": True,
                "source_store_write_history_claimed": False,
            },
            "mode": self._unchecked_mode,
            "manifest_id": self.plan.source_plan.source_inventory.manifest_id,
            "permissions_requested": self.permissions.to_mapping(),
            "plan": self.plan._unchecked_mapping(),
            "selection_candidates": selection_candidates,
            "source_trust": {
                "external_manifest_store_origin_authenticated": False,
                "retained_candidate_expansion_binding_and_checkpoint_replay_validated": True,
            },
        }

    @property
    def _unchecked_result_id(self) -> str:
        return semantic_id(
            CANDIDATE_EXPANSION_ACQUISITION_RESULT_VERSION,
            self._unchecked_mapping(),
        )

    @property
    def result_id(self) -> str:
        self._validate_public()
        return self._unchecked_result_id

    @property
    def mode(self) -> str:
        self._validate_public()
        return self._unchecked_mode

    def to_mapping(self) -> dict[str, object]:
        self._validate_public()
        return {"result_id": self._unchecked_result_id, **self._unchecked_mapping()}


def _normalize_operator_bindings(
    source_plan: CandidateExpansionPlan,
    value: Mapping[str, Path] | None,
) -> tuple[
    tuple[tuple[str, Path], ...],
    tuple[tuple[str, _DirectoryAuthority], ...],
]:
    if value is None:
        return (), ()
    if not isinstance(value, Mapping):
        raise CandidateExpansionAcquisitionError(
            "acquisition operator store bindings must be a mapping"
        )
    selected_players = {
        item.player_id
        for item in source_plan.ranked_units
        if item.selection_status == "selected"
    }
    rows: list[tuple[str, Path]] = []
    parent_identities: list[tuple[str, _DirectoryAuthority]] = []
    for raw_player, raw_path in value.items():
        player = _player(raw_player, "acquisition operator player")
        if player not in selected_players:
            raise CandidateExpansionAcquisitionError(
                "acquisition operator binding is outside selected units"
            )
        if not isinstance(raw_path, Path) or not raw_path.is_absolute():
            raise CandidateExpansionAcquisitionError(
                "acquisition operator store path must be absolute"
            )
        try:
            path = raw_path.resolve(strict=False)
        except OSError as exc:
            raise CandidateExpansionAcquisitionError(
                "acquisition operator store destination cannot be canonicalized"
            ) from exc
        if path != raw_path:
            raise CandidateExpansionAcquisitionError(
                "acquisition operator store path must be canonical"
            )
        parent_identity = _validate_store_destination(path)
        rows.append((player, path))
        parent_identities.append((player, parent_identity))
    rows.sort(key=lambda item: item[0])
    if len({item[0] for item in rows}) != len(rows):
        raise CandidateExpansionAcquisitionError(
            "acquisition operator bindings repeat a player"
        )
    parent_identities.sort(key=lambda item: item[0])
    return tuple(rows), tuple(parent_identities)


def _directory_authority(metadata: os.stat_result) -> _DirectoryAuthority:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_uid,
        stat.S_IFMT(metadata.st_mode),
        stat.S_IMODE(metadata.st_mode),
    )


def _validate_store_destination(path: Path) -> _DirectoryAuthority:
    parent = path.parent
    current = Path(parent.anchor)
    for component in parent.parts[1:]:
        current = current / component
        try:
            metadata = os.lstat(current)
        except OSError as exc:
            raise CandidateExpansionAcquisitionError(
                "acquisition store destination parent is unavailable"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise CandidateExpansionAcquisitionError(
                "acquisition store destination parent must be direct"
            )
    parent_metadata = os.stat(parent, follow_symlinks=False)
    if (
        parent_metadata.st_uid != os.geteuid()
        or stat.S_IMODE(parent_metadata.st_mode) & 0o022
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition store destination parent must be operator-owned and "
            "not group/other writable"
        )
    parent_identity = _directory_authority(parent_metadata)
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return parent_identity
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition store destination cannot be inspected"
        ) from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise CandidateExpansionAcquisitionError(
            "acquisition store destination must be absent or a direct file"
        )
    return parent_identity


def _existing_store_bindings(
    bindings: tuple[tuple[str, Path], ...],
) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for player, path in bindings:
        try:
            metadata = os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise CandidateExpansionAcquisitionError(
                "acquisition store destination cannot be inspected"
            ) from exc
        if metadata.st_size == 0:
            continue
        output[player] = path
    return output


def _store_destination_state(path: Path) -> str:
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return "absent"
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition store destination cannot be inspected"
        ) from exc
    return "empty" if metadata.st_size == 0 else "existing"


def _validate_checkpoint_directory(
    path: object,
) -> tuple[Path, _DirectoryAuthority]:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint directory must be absolute"
        )
    try:
        canonical = path.resolve(strict=True)
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint directory is unavailable"
        ) from exc
    if canonical != path:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint directory must be canonical"
        )
    current = Path(path.anchor)
    try:
        root_metadata = os.lstat(current)
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint root cannot be inspected"
        ) from exc
    if not stat.S_ISDIR(root_metadata.st_mode):
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint root is not a directory"
        )
    for component in path.parts[1:]:
        current = current / component
        try:
            metadata = os.lstat(current)
        except OSError as exc:
            raise CandidateExpansionAcquisitionError(
                "acquisition checkpoint directory cannot be inspected"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise CandidateExpansionAcquisitionError(
                "acquisition checkpoint path must contain direct directories"
            )
    metadata = os.stat(path, follow_symlinks=False)
    if metadata.st_uid != os.geteuid():
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint directory must be operator-owned"
        )
    if stat.S_IMODE(metadata.st_mode) & 0o077:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint directory must not permit group/other access"
        )
    return path, _directory_authority(metadata)


def _checkpoint_path(
    directory: Path,
    *,
    acquisition_plan_id: str,
    source_unit_id: str,
) -> Path:
    digest = hashlib.sha256(
        f"{acquisition_plan_id}\0{source_unit_id}".encode("utf-8")
    ).hexdigest()
    return directory / f"candidate-expansion-acquisition-{digest}.json"


def _plan_decision_id(
    source_plan: CandidateExpansionPlan,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    policy: CandidateExpansionAcquisitionPolicy,
    *,
    source_expansion_plan_id: str | None = None,
) -> str:
    selected = tuple(
        sorted(
            (
                (item.player_id, item.month)
                for item in source_plan.ranked_units
                if item.selection_status == "selected"
            )
        )
    )
    return semantic_id(
        CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION,
        {
            "binding_policy_id": binding_policy.policy_id,
            "policy_id": policy.policy_id,
            "selected_units": [
                {
                    "month": month,
                    "player_id": player,
                }
                for player, month in selected
            ],
            "source_expansion_plan_id": (
                source_plan._unchecked_plan_id
                if source_expansion_plan_id is None
                else _identity(
                    source_expansion_plan_id,
                    "acquisition source expansion plan ID",
                )
            ),
        },
    )


def _checkpoint_from_bundle(
    unit: CandidateExpansionSourceBindingUnit,
    *,
    acquisition_plan_id: str,
    bundle: TrustedChessComMonthBundle,
) -> CandidateExpansionAcquisitionCheckpoint:
    return CandidateExpansionAcquisitionCheckpoint(
        acquisition_plan_id=acquisition_plan_id,
        source_unit_id=unit.source_unit_id,
        player_id=unit.player_id,
        month=unit.month,
        bundle=bundle,
    )


def _checkpoint_raw(
    checkpoint: CandidateExpansionAcquisitionCheckpoint,
) -> bytes:
    checkpoint.__post_init__()
    raw = (canonical_json(checkpoint._unchecked_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_ACQUISITION_CHECKPOINT_BYTES:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint exceeds its hard byte bound"
        )
    return raw


def _reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise CandidateExpansionAcquisitionError(
                "acquisition JSON repeats an object key"
            )
        output[key] = value
    return output


def _reject_constant(value: str) -> object:
    raise CandidateExpansionAcquisitionError(
        f"acquisition JSON contains non-finite {value}"
    )


def _reject_float(value: str) -> object:
    raise CandidateExpansionAcquisitionError(
        f"acquisition JSON contains unsupported number {value}"
    )


def _validate_json_tree(
    value: object,
    *,
    bounds: CandidateExpansionAcquisitionBounds,
    depth: int = 0,
) -> None:
    if depth > bounds.max_json_depth:
        raise CandidateExpansionAcquisitionError(
            "acquisition JSON exceeds its depth bound"
        )
    if value is None or isinstance(value, bool) or isinstance(value, int):
        if isinstance(value, int) and not isinstance(value, bool):
            if len(str(abs(value))) > 18:
                raise CandidateExpansionAcquisitionError(
                    "acquisition JSON integer exceeds its digit bound"
                )
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > bounds.max_text_bytes or "\x00" in value:
            raise CandidateExpansionAcquisitionError(
                "acquisition JSON text exceeds its bound"
            )
        return
    if isinstance(value, list):
        if len(value) > bounds.max_units * 64:
            raise CandidateExpansionAcquisitionError(
                "acquisition JSON collection exceeds its bound"
            )
        for item in value:
            _validate_json_tree(item, bounds=bounds, depth=depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 64:
            raise CandidateExpansionAcquisitionError(
                "acquisition JSON object exceeds its bound"
            )
        for key, item in value.items():
            _validate_json_tree(key, bounds=bounds, depth=depth + 1)
            _validate_json_tree(item, bounds=bounds, depth=depth + 1)
        return
    raise CandidateExpansionAcquisitionError(
        "acquisition JSON contains an unsupported value"
    )


def _bundle_from_mapping(
    value: object,
    *,
    candidates: tuple[TrustedChessComMonthBundle, ...],
) -> TrustedChessComMonthBundle:
    if not isinstance(value, dict):
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint bundle must be an object"
        )
    bundle_id = _bundle_id(value.get("bundle_id"), "checkpoint bundle_id")
    matches = tuple(item for item in candidates if item.bundle_id == bundle_id)
    if len(matches) != 1 or matches[0].to_mapping() != value:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint bundle differs from current source replay"
        )
    return matches[0]


def _read_checkpoint(
    path: Path,
    *,
    acquisition_plan_id: str,
    unit: CandidateExpansionSourceBindingUnit,
    bounds: CandidateExpansionAcquisitionBounds,
) -> CandidateExpansionAcquisitionCheckpoint:
    raw, initial_metadata = _read_direct_file(
        path, maximum=bounds.max_checkpoint_bytes
    )
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint requires exactly one trailing LF"
        )
    try:
        parsed = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except CandidateExpansionAcquisitionError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint is not strict JSON"
        ) from exc
    _validate_json_tree(parsed, bounds=bounds)
    if not isinstance(parsed, dict) or set(parsed) != {
        "acquisition_plan_id",
        "bundle",
        "checkpoint_id",
        "contract_version",
        "month",
        "player_id",
        "source_unit_id",
    }:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint has an unexpected shape"
        )
    if parsed["contract_version"] != CANDIDATE_EXPANSION_ACQUISITION_CHECKPOINT_VERSION:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint version is unsupported"
        )
    checkpoint = CandidateExpansionAcquisitionCheckpoint(
        acquisition_plan_id=_identity(
            parsed["acquisition_plan_id"], "checkpoint acquisition_plan_id"
        ),
        source_unit_id=_identity(
            parsed["source_unit_id"], "checkpoint source_unit_id"
        ),
        player_id=_player(parsed["player_id"], "checkpoint player_id"),
        month=_month(parsed["month"], "checkpoint month"),
        bundle=_bundle_from_mapping(
            parsed["bundle"], candidates=unit.candidate_bundles
        ),
    )
    if (
        checkpoint.acquisition_plan_id != acquisition_plan_id
        or checkpoint.source_unit_id != unit.source_unit_id
        or checkpoint.player_id != unit.player_id
        or checkpoint.month != unit.month
        or parsed["checkpoint_id"] != checkpoint._unchecked_checkpoint_id
        or raw != _checkpoint_raw(checkpoint)
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint conflicts with its planned unit"
        )
    if (
        unit.selected_bundle_id is not None
        and checkpoint.bundle.bundle_id != unit.selected_bundle_id
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint conflicts with exact bundle selection"
        )
    final_raw, final_metadata = _read_direct_file(
        path, maximum=bounds.max_checkpoint_bytes
    )
    if (
        final_raw != raw
        or _file_metadata_identity(final_metadata)
        != _file_metadata_identity(initial_metadata)
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint changed after semantic replay"
        )
    return checkpoint


def _action_from_binding(
    unit: CandidateExpansionSourceBindingUnit,
    *,
    acquisition_plan_id: str,
    checkpoint_directory: Path,
    bounds: CandidateExpansionAcquisitionBounds,
    destination_state: str | None,
) -> CandidateExpansionAcquisitionAction:
    bundle_ids = tuple(item.bundle_id for item in unit.candidate_bundles)
    path = _checkpoint_path(
        checkpoint_directory,
        acquisition_plan_id=acquisition_plan_id,
        source_unit_id=unit.source_unit_id,
    )
    try:
        os.lstat(path)
    except FileNotFoundError:
        checkpoint = None
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint path cannot be inspected"
        ) from exc
    else:
        checkpoint = _read_checkpoint(
            path,
            acquisition_plan_id=acquisition_plan_id,
            unit=unit,
            bounds=bounds,
        )
    if checkpoint is not None:
        return CandidateExpansionAcquisitionAction(
            source_unit_id=unit.source_unit_id,
            player_id=unit.player_id,
            month=unit.month,
            action="checkpoint_verified",
            candidate_bundle_ids=bundle_ids,
            checkpoint=checkpoint,
            blockers=(),
        )
    if (
        unit.local_resolution_status == "store_unbound"
        and destination_state == "absent"
    ):
        action, blockers = "collect_fixed_month", ()
    elif (
        unit.local_resolution_status in {
            "store_unbound",
            "no_exact_local_bundle",
        }
        and destination_state in {"empty", "existing"}
    ):
        action, blockers = (
            "blocked_existing_store_collection_requires_absent_destination",
            ("live_collection_requires_absent_dedicated_store_destination",),
        )
    elif unit.local_resolution_status == "store_unbound":
        action, blockers = "blocked_store_unbound", (
            "operator_store_binding_required",
        )
    elif unit.local_resolution_status == "no_exact_local_bundle":
        raise CandidateExpansionAcquisitionError(
            "bound missing bundle has no existing store destination"
        )
    elif unit.local_resolution_status == "exact_bundle_available_unselected":
        action, blockers = "freeze_available_bundle", ()
    elif unit.local_resolution_status == "multiple_exact_bundles_ambiguous":
        action, blockers = "blocked_ambiguous_corrections", (
            "exact_bundle_selection_required",
        )
    elif unit.local_resolution_status == "exact_bundle_selected":
        action, blockers = "freeze_selected_bundle", ()
    else:
        raise CandidateExpansionAcquisitionError(
            "selected bundle replay failed before acquisition planning"
        )
    return CandidateExpansionAcquisitionAction(
        source_unit_id=unit.source_unit_id,
        player_id=unit.player_id,
        month=unit.month,
        action=action,
        candidate_bundle_ids=bundle_ids,
        checkpoint=None,
        blockers=blockers,
    )


def _derive_candidate_expansion_acquisition_plan_from_validated_sources(
    source_plan: CandidateExpansionPlan,
    binding_plan: CandidateExpansionSourceBindingPlan,
    *,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    policy: CandidateExpansionAcquisitionPolicy,
    bindings: tuple[tuple[str, Path], ...],
    store_parent_identities: tuple[tuple[str, _DirectoryAuthority], ...],
    checkpoint_directory: Path,
    source_expansion_plan_id: str | None = None,
) -> CandidateExpansionAcquisitionPlan:
    if not isinstance(source_plan, CandidateExpansionPlan):
        raise CandidateExpansionAcquisitionError(
            "acquisition source plan must be typed"
        )
    if not isinstance(binding_policy, CandidateExpansionSourceBindingPolicy):
        raise CandidateExpansionAcquisitionError(
            "acquisition binding policy must be typed"
        )
    if not isinstance(policy, CandidateExpansionAcquisitionPolicy):
        raise CandidateExpansionAcquisitionError(
            "acquisition policy must be typed"
        )
    if not isinstance(binding_plan, CandidateExpansionSourceBindingPlan):
        raise CandidateExpansionAcquisitionError(
            "acquisition binding plan must be typed"
        )
    binding_policy.__post_init__()
    policy.__post_init__()
    try:
        binding_plan.__post_init__()
    except CandidateExpansionSourceBindingError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition binding witness is structurally forged"
        ) from exc
    if (
        binding_plan.source_plan is not source_plan
        or binding_plan.policy != binding_policy
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition binding witness is detached from its validated source"
        )
    expected_existing = _existing_store_bindings(bindings)
    retained_existing = {
        item.player_id: item.path
        for item in binding_plan._operator_store_bindings
    }
    if retained_existing != expected_existing:
        raise CandidateExpansionAcquisitionError(
            "acquisition binding witness differs from its operator stores"
        )
    if len(binding_plan.units) > policy.bounds.max_units:
        raise CandidateExpansionAcquisitionError(
            "acquisition units exceed policy preflight"
        )
    if len(binding_plan.units) * 2 > policy.bounds.max_total_requests:
        raise CandidateExpansionAcquisitionError(
            "acquisition requests exceed policy preflight"
        )
    directory, checkpoint_directory_identity = _validate_checkpoint_directory(
        checkpoint_directory
    )
    destination_states = {
        player: _store_destination_state(path)
        for player, path in bindings
    }
    acquisition_plan_id = _plan_decision_id(
        source_plan,
        binding_policy,
        policy,
        source_expansion_plan_id=source_expansion_plan_id,
    )
    actions = tuple(
        _action_from_binding(
            unit,
            acquisition_plan_id=acquisition_plan_id,
            checkpoint_directory=directory,
            bounds=policy.bounds,
            destination_state=destination_states.get(unit.player_id),
        )
        for unit in binding_plan.units
    )
    plan = CandidateExpansionAcquisitionPlan(
        source_plan=source_plan,
        binding_policy=binding_policy,
        policy=policy,
        binding_plan=binding_plan,
        actions=actions,
        _operator_store_bindings=bindings,
        _operator_store_parent_identities=store_parent_identities,
        _checkpoint_directory=directory,
        _checkpoint_directory_identity=checkpoint_directory_identity,
    )
    compared_plan_id = semantic_id(
        CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION,
        (
            plan._decision_mapping()
            if source_expansion_plan_id is None
            else plan._decision_mapping_from_source_plan_id(
                source_expansion_plan_id
            )
        ),
    )
    if compared_plan_id != acquisition_plan_id:
        raise CandidateExpansionAcquisitionError(
            "acquisition decision identity is inconsistent"
        )
    return plan


def _build_candidate_expansion_acquisition_plan_from_validated_sources(
    source_plan: CandidateExpansionPlan,
    binding_plan: CandidateExpansionSourceBindingPlan,
    *,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    policy: CandidateExpansionAcquisitionPolicy,
    operator_store_bindings: Mapping[str, Path] | None,
    checkpoint_directory: Path,
    source_expansion_plan_id: str | None = None,
) -> CandidateExpansionAcquisitionPlan:
    """Derive readiness from fresh lexical expansion/binding witnesses.

    This private seam intentionally skips their expensive public source replay.
    It still validates local destination authority and checkpoint bytes, and it
    requires the exact attached binding object produced for ``source_plan``.
    """

    bindings, store_parent_identities = _normalize_operator_bindings(
        source_plan, operator_store_bindings
    )
    return _derive_candidate_expansion_acquisition_plan_from_validated_sources(
        source_plan,
        binding_plan,
        binding_policy=binding_policy,
        policy=policy,
        bindings=bindings,
        store_parent_identities=store_parent_identities,
        checkpoint_directory=checkpoint_directory,
        source_expansion_plan_id=source_expansion_plan_id,
    )


def _build_candidate_expansion_acquisition_plan(
    source_plan: CandidateExpansionPlan,
    *,
    binding_policy: CandidateExpansionSourceBindingPolicy,
    policy: CandidateExpansionAcquisitionPolicy,
    operator_store_bindings: Mapping[str, Path] | None,
    checkpoint_directory: Path,
) -> CandidateExpansionAcquisitionPlan:
    if not isinstance(source_plan, CandidateExpansionPlan):
        raise CandidateExpansionAcquisitionError(
            "acquisition source plan must be typed"
        )
    if not isinstance(binding_policy, CandidateExpansionSourceBindingPolicy):
        raise CandidateExpansionAcquisitionError(
            "acquisition binding policy must be typed"
        )
    if not isinstance(policy, CandidateExpansionAcquisitionPolicy):
        raise CandidateExpansionAcquisitionError(
            "acquisition policy must be typed"
        )
    policy.__post_init__()
    try:
        validate_candidate_expansion_plan(source_plan)
        bindings, store_parent_identities = _normalize_operator_bindings(
            source_plan, operator_store_bindings
        )
        binding_plan = build_candidate_expansion_source_binding_plan(
            source_plan,
            policy=binding_policy,
            operator_store_bindings=_existing_store_bindings(bindings),
        )
    except (CandidateExpansionError, CandidateExpansionSourceBindingError) as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition source/binding replay failed"
        ) from exc
    return _derive_candidate_expansion_acquisition_plan_from_validated_sources(
        source_plan,
        binding_plan,
        binding_policy=binding_policy,
        policy=policy,
        bindings=bindings,
        store_parent_identities=store_parent_identities,
        checkpoint_directory=checkpoint_directory,
    )


def plan_candidate_expansion_acquisition(
    source_plan: CandidateExpansionPlan,
    *,
    binding_policy: CandidateExpansionSourceBindingPolicy = (
        CandidateExpansionSourceBindingPolicy()
    ),
    policy: CandidateExpansionAcquisitionPolicy = (
        DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY
    ),
    operator_store_bindings: Mapping[str, Path] | None = None,
    checkpoint_directory: Path,
) -> CandidateExpansionAcquisitionPlan:
    """Build a zero-write, zero-network fixed-month acquisition plan."""

    try:
        return _build_candidate_expansion_acquisition_plan(
            source_plan,
            binding_policy=binding_policy,
            policy=policy,
            operator_store_bindings=operator_store_bindings,
            checkpoint_directory=checkpoint_directory,
        )
    except CandidateExpansionAcquisitionError:
        raise
    except Exception as exc:
        raise CandidateExpansionAcquisitionError(
            "candidate expansion acquisition plan is structurally forged"
        ) from exc


def validate_candidate_expansion_acquisition_plan(
    value: CandidateExpansionAcquisitionPlan,
) -> CandidateExpansionAcquisitionPlan:
    if not isinstance(value, CandidateExpansionAcquisitionPlan):
        raise CandidateExpansionAcquisitionError(
            "acquisition plan must be typed"
        )
    try:
        value.__post_init__()
        rebuilt = _build_candidate_expansion_acquisition_plan(
            value.source_plan,
            binding_policy=value.binding_policy,
            policy=value.policy,
            operator_store_bindings=dict(value._operator_store_bindings),
            checkpoint_directory=value._checkpoint_directory,
        )
    except CandidateExpansionAcquisitionError:
        raise
    except Exception as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition plan source replay failed"
        ) from exc
    if rebuilt._unchecked_mapping() != value._unchecked_mapping():
        raise CandidateExpansionAcquisitionError(
            "acquisition plan differs from complete source/checkpoint replay"
        )
    return value


def _open_direct_parent(path: Path) -> tuple[int, _DirectoryAuthority]:
    if not isinstance(path, Path) or not path.is_absolute():
        raise CandidateExpansionAcquisitionError(
            "acquisition path must be absolute"
        )
    if Path(os.path.normpath(str(path))) != path:
        raise CandidateExpansionAcquisitionError(
            "acquisition path must be lexically normalized"
        )
    parts = path.parent.parts
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(path.anchor, flags)
    try:
        for component in parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise CandidateExpansionAcquisitionError(
                "acquisition parent must be a direct directory"
            )
        return descriptor, _directory_authority(metadata)
    except Exception:
        os.close(descriptor)
        raise


def _binding_matches(
    path: Path,
    parent_fd: int,
    parent_identity: _DirectoryAuthority,
    metadata: os.stat_result,
) -> bool:
    reopened_fd: int | None = None
    try:
        reopened_fd, reopened_identity = _open_direct_parent(path)
        if reopened_identity != parent_identity:
            return False
        current_fd_parent = os.fstat(parent_fd)
        if _directory_authority(current_fd_parent) != parent_identity:
            return False
        by_path = os.lstat(path)
        by_parent = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
    except (CandidateExpansionAcquisitionError, OSError):
        return False
    finally:
        if reopened_fd is not None:
            os.close(reopened_fd)
    expected = (
        metadata.st_dev,
        metadata.st_ino,
        stat.S_IFMT(metadata.st_mode),
        stat.S_IMODE(metadata.st_mode),
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )
    for current in (by_path, by_parent):
        if (
            current.st_dev,
            current.st_ino,
            stat.S_IFMT(current.st_mode),
            stat.S_IMODE(current.st_mode),
            current.st_size,
            current.st_mtime_ns,
            current.st_ctime_ns,
        ) != expected:
            return False
    return True


def _read_direct_at(
    parent_fd: int,
    path: Path,
    *,
    maximum: int,
) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path.name, flags, dir_fd=parent_fd)
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or stat.S_IMODE(before.st_mode) != 0o600
            or not 1 <= before.st_size <= maximum
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition file must be direct mode-0600 bounded bytes"
            )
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
        fields = (
            "st_dev",
            "st_ino",
            "st_mode",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
        if (
            len(raw) != before.st_size
            or len(raw) > maximum
            or any(getattr(before, name) != getattr(after, name) for name in fields)
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition file changed while being read"
            )
        return raw, after
    finally:
        os.close(descriptor)


def _read_direct_file(
    path: Path,
    *,
    maximum: int,
) -> tuple[bytes, os.stat_result]:
    parent_fd: int | None = None
    try:
        parent_fd, parent_identity = _open_direct_parent(path)
        raw, metadata = _read_direct_at(parent_fd, path, maximum=maximum)
        if not _binding_matches(path, parent_fd, parent_identity, metadata):
            raise CandidateExpansionAcquisitionError(
                "acquisition file lost its final pathname binding"
            )
        return raw, metadata
    except CandidateExpansionAcquisitionError:
        raise
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition file cannot be opened directly"
        ) from exc
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def _file_metadata_identity(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _unlink_if_inode(
    parent_fd: int,
    name: str,
    metadata: os.stat_result,
) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) == (metadata.st_dev, metadata.st_ino):
        os.unlink(name, dir_fd=parent_fd)


class _CheckpointWriteStatus(str, Enum):
    CREATED = "created"
    REUSED = "reused"


@dataclass(frozen=True, slots=True)
class _CheckpointWriteOutcome:
    status: _CheckpointWriteStatus
    path: Path
    checkpoint_id: str


def _write_checkpoint(
    path: Path,
    checkpoint: CandidateExpansionAcquisitionCheckpoint,
    *,
    maximum: int,
    expected_parent_identity: _DirectoryAuthority,
) -> _CheckpointWriteOutcome:
    raw = _checkpoint_raw(checkpoint)
    if len(raw) > maximum:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint exceeds policy byte bound"
        )
    parent_fd, parent_identity = _open_direct_parent(path)
    if parent_identity != expected_parent_identity:
        os.close(parent_fd)
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint parent changed before publication"
        )
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned_metadata: os.stat_result | None = None
    try:
        try:
            existing, existing_metadata = _read_direct_at(
                parent_fd, path, maximum=maximum
            )
        except FileNotFoundError:
            existing = None
            existing_metadata = None
        if existing is not None:
            if existing != raw or existing_metadata is None:
                raise CandidateExpansionAcquisitionError(
                    "acquisition checkpoint path has conflicting bytes"
                )
            if not _binding_matches(
                path, parent_fd, parent_identity, existing_metadata
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition checkpoint reuse lost its pathname binding"
                )
            return _CheckpointWriteOutcome(
                status=_CheckpointWriteStatus.REUSED,
                path=path,
                checkpoint_id=checkpoint._unchecked_checkpoint_id,
            )

        descriptor: int | None = None
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        if descriptor is None or stage_name is None:
            raise CandidateExpansionAcquisitionError(
                "unable to allocate acquisition checkpoint staging name"
            )
        try:
            try:
                stage_metadata = os.fstat(descriptor)
            except OSError:
                try:
                    stage_metadata = os.stat(
                        stage_name,
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                finally:
                    raise
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition checkpoint staging inode is invalid"
                )
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidateExpansionAcquisitionError(
                        "acquisition checkpoint staging write made no progress"
                    )
                offset += written
            os.fsync(descriptor)
            complete = os.fstat(descriptor)
            if (
                complete.st_size != len(raw)
                or (complete.st_dev, complete.st_ino)
                != (stage_metadata.st_dev, stage_metadata.st_ino)
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition checkpoint staging inode changed"
                )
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
        assert stage_metadata is not None
        _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, published_metadata = _read_direct_at(
            parent_fd, path, maximum=maximum
        )
        if published != raw:
            raise CandidateExpansionAcquisitionError(
                "acquisition checkpoint publication has conflicting bytes"
            )
        if not _binding_matches(
            path, parent_fd, parent_identity, published_metadata
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition checkpoint publication lost its pathname binding"
            )
        result = _CheckpointWriteOutcome(
            status=(
                _CheckpointWriteStatus.CREATED
                if created
                else _CheckpointWriteStatus.REUSED
            ),
            path=path,
            checkpoint_id=checkpoint._unchecked_checkpoint_id,
        )
        published_owned_metadata = None
        return result
    except CandidateExpansionAcquisitionError:
        raise
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition checkpoint publication failed"
        ) from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned_metadata is not None:
            _unlink_if_inode(parent_fd, path.name, published_owned_metadata)
            os.fsync(parent_fd)
        os.close(parent_fd)


def _publish_source_store(
    path: Path,
    raw: bytes,
    *,
    maximum: int,
    expected_parent_identity: _DirectoryAuthority,
) -> None:
    if not 1 <= len(raw) <= maximum:
        raise CandidateExpansionAcquisitionError(
            "staged acquisition source store exceeds its byte bound"
        )
    parent_fd, parent_identity = _open_direct_parent(path)
    if parent_identity != expected_parent_identity:
        os.close(parent_fd)
        raise CandidateExpansionAcquisitionError(
            "acquisition store parent changed before publication"
        )
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned_metadata: os.stat_result | None = None
    try:
        try:
            os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise CandidateExpansionAcquisitionError(
                "live acquisition source destination must remain absent"
            )
        descriptor: int | None = None
        for _ in range(32):
            candidate = f".{path.name}.{secrets.token_hex(16)}.source.tmp"
            try:
                descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_fd,
                )
            except FileExistsError:
                continue
            stage_name = candidate
            break
        if descriptor is None or stage_name is None:
            raise CandidateExpansionAcquisitionError(
                "unable to allocate acquisition source staging name"
            )
        try:
            try:
                stage_metadata = os.fstat(descriptor)
            except OSError:
                try:
                    stage_metadata = os.stat(
                        stage_name,
                        dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                finally:
                    raise
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition source staging inode is invalid"
                )
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidateExpansionAcquisitionError(
                        "acquisition source staging write made no progress"
                    )
                offset += written
            os.fsync(descriptor)
            complete = os.fstat(descriptor)
            if (
                complete.st_size != len(raw)
                or (complete.st_dev, complete.st_ino)
                != (stage_metadata.st_dev, stage_metadata.st_ino)
            ):
                raise CandidateExpansionAcquisitionError(
                    "acquisition source staging inode changed"
                )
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
            published_owned_metadata = stage_metadata
        except FileExistsError as exc:
            raise CandidateExpansionAcquisitionError(
                "live acquisition source destination appeared concurrently"
            ) from exc
        assert stage_metadata is not None
        _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, published_metadata = _read_direct_at(
            parent_fd,
            path,
            maximum=maximum,
        )
        if published != raw or not _binding_matches(
            path,
            parent_fd,
            expected_parent_identity,
            published_metadata,
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition source publication lost exact binding"
            )
        published_owned_metadata = None
    except CandidateExpansionAcquisitionError:
        raise
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition source publication failed"
        ) from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned_metadata is not None:
            _unlink_if_inode(parent_fd, path.name, published_owned_metadata)
            os.fsync(parent_fd)
        os.close(parent_fd)


def _open_staged_directory_at(
    parent_fd: int,
    name: str,
) -> tuple[int, os.stat_result]:
    descriptor = os.open(
        name,
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence directory is unsafe"
            )
        os.fchmod(descriptor, 0o700)
        metadata = os.fstat(descriptor)
        by_parent = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if _file_metadata_identity(by_parent) != _file_metadata_identity(metadata):
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence directory lost its binding"
            )
        return descriptor, metadata
    except Exception:
        os.close(descriptor)
        raise


def _bounded_directory_names(
    descriptor: int,
    *,
    maximum: int,
    field_name: str,
) -> tuple[str, ...]:
    names: list[str] = []
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        with os.scandir(descriptor) as entries:
            for entry in entries:
                names.append(entry.name)
                if len(names) > maximum:
                    raise CandidateExpansionAcquisitionError(
                        f"{field_name} exceeds its entry bound"
                    )
    except CandidateExpansionAcquisitionError:
        raise
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            f"{field_name} cannot be enumerated safely"
        ) from exc
    return tuple(sorted(names))


def _read_staged_evidence_member_at(
    parent_fd: int,
    name: str,
    *,
    maximum: int,
) -> bytes:
    descriptor = os.open(
        name,
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or stat.S_IMODE(before.st_mode) != 0o600
            or not 1 <= before.st_size <= maximum
        ):
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence member is unsafe"
            )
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
        by_parent = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            len(raw) != before.st_size
            or len(raw) > maximum
            or _file_metadata_identity(after) != _file_metadata_identity(before)
            or _file_metadata_identity(by_parent) != _file_metadata_identity(after)
        ):
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence member changed while read"
            )
        return raw
    finally:
        os.close(descriptor)


def _staged_evidence_members(
    store_path: Path,
    *,
    maximum: int,
) -> tuple[tuple[tuple[str, ...], bytes], ...]:
    root = Path(f"{store_path}.evidence")
    parent_fd, _ = _open_direct_parent(root)
    root_fd: int | None = None
    raw_fd: int | None = None
    sha_fd: int | None = None
    prefix_fds: dict[str, tuple[int, os.stat_result]] = {}
    try:
        root_fd, root_metadata = _open_staged_directory_at(parent_fd, root.name)
        if set(
            _bounded_directory_names(
                root_fd,
                maximum=1,
                field_name="staged acquisition evidence root",
            )
        ) != {"raw"}:
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence root has unexpected entries"
            )
        raw_fd, raw_metadata = _open_staged_directory_at(root_fd, "raw")
        if set(
            _bounded_directory_names(
                raw_fd,
                maximum=1,
                field_name="staged acquisition evidence raw directory",
            )
        ) != {"sha256"}:
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence raw directory is malformed"
            )
        sha_fd, sha_metadata = _open_staged_directory_at(raw_fd, "sha256")
        prefixes = _bounded_directory_names(
            sha_fd,
            maximum=2,
            field_name="staged acquisition evidence hash directory",
        )
        if not 1 <= len(prefixes) <= 2 or any(
            re.fullmatch(r"[0-9a-f]{2}", prefix) is None
            for prefix in prefixes
        ):
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence hash prefixes are malformed"
            )
        filenames_by_prefix: dict[str, tuple[str, ...]] = {}
        for prefix in prefixes:
            prefix_fd, prefix_metadata = _open_staged_directory_at(
                sha_fd,
                prefix,
            )
            prefix_fds[prefix] = (prefix_fd, prefix_metadata)
            filenames = _bounded_directory_names(
                prefix_fd,
                maximum=2,
                field_name="staged acquisition evidence prefix",
            )
            if not filenames:
                raise CandidateExpansionAcquisitionError(
                    "staged acquisition evidence prefix is empty"
                )
            filenames_by_prefix[prefix] = filenames
        if sum(len(items) for items in filenames_by_prefix.values()) > 2:
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence exceeds its member bound"
            )
        output: list[tuple[tuple[str, ...], bytes]] = []
        total = 0
        for prefix in prefixes:
            prefix_fd, _ = prefix_fds[prefix]
            for filename in filenames_by_prefix[prefix]:
                if (
                    re.fullmatch(r"[0-9a-f]{64}\.bin", filename) is None
                    or filename[:2] != prefix
                ):
                    raise CandidateExpansionAcquisitionError(
                        "staged acquisition evidence member name is malformed"
                    )
                raw = _read_staged_evidence_member_at(
                    prefix_fd,
                    filename,
                    maximum=maximum - total,
                )
                if hashlib.sha256(raw).hexdigest() != filename[:-4]:
                    raise CandidateExpansionAcquisitionError(
                        "staged acquisition evidence member hash disagrees"
                    )
                total += len(raw)
                output.append((("raw", "sha256", prefix, filename), raw))
        if not 1 <= len(output) <= 2 or total > maximum:
            raise CandidateExpansionAcquisitionError(
                "staged acquisition evidence exceeds its collection bound"
            )
        for prefix, (descriptor, metadata) in prefix_fds.items():
            current = os.stat(prefix, dir_fd=sha_fd, follow_symlinks=False)
            if _file_metadata_identity(current) != _file_metadata_identity(metadata):
                raise CandidateExpansionAcquisitionError(
                    "staged acquisition evidence prefix changed during replay"
                )
        for parent, name, metadata in (
            (raw_fd, "sha256", sha_metadata),
            (root_fd, "raw", raw_metadata),
            (parent_fd, root.name, root_metadata),
        ):
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if _file_metadata_identity(current) != _file_metadata_identity(metadata):
                raise CandidateExpansionAcquisitionError(
                    "staged acquisition evidence tree changed during replay"
                )
        return tuple(output)
    except CandidateExpansionAcquisitionError:
        raise
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "staged acquisition evidence replay failed"
        ) from exc
    finally:
        for descriptor, _ in prefix_fds.values():
            os.close(descriptor)
        if sha_fd is not None:
            os.close(sha_fd)
        if raw_fd is not None:
            os.close(raw_fd)
        if root_fd is not None:
            os.close(root_fd)
        os.close(parent_fd)


def _open_or_create_private_directory_at(
    parent_fd: int,
    name: str,
) -> int:
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    descriptor = os.open(
        name,
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    metadata = os.fstat(descriptor)
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or stat.S_IMODE(metadata.st_mode) != 0o700
    ):
        os.close(descriptor)
        raise CandidateExpansionAcquisitionError(
            "acquisition evidence destination directory is unsafe"
        )
    return descriptor


def _write_or_reuse_evidence_member(
    parent_fd: int,
    name: str,
    raw: bytes,
) -> None:
    descriptor: int | None = None
    metadata: os.stat_result | None = None
    created = False
    try:
        try:
            descriptor = os.open(
                name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=parent_fd,
            )
            created = True
        except FileExistsError:
            existing, _ = _read_direct_at(
                parent_fd,
                Path(name),
                maximum=len(raw),
            )
            if existing != raw:
                raise CandidateExpansionAcquisitionError(
                    "acquisition evidence destination conflicts"
                )
            return
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_size != 0
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition evidence staging file is unsafe"
            )
        view = memoryview(raw)
        offset = 0
        while offset < len(raw):
            written = os.write(descriptor, view[offset:])
            if written <= 0:
                raise CandidateExpansionAcquisitionError(
                    "acquisition evidence write made no progress"
                )
            offset += written
        os.fsync(descriptor)
        complete = os.fstat(descriptor)
        if (
            complete.st_size != len(raw)
            or (complete.st_dev, complete.st_ino)
            != (metadata.st_dev, metadata.st_ino)
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition evidence file changed while writing"
            )
    except CandidateExpansionAcquisitionError:
        if created and metadata is not None:
            _unlink_if_inode(parent_fd, name, metadata)
        raise
    except OSError as exc:
        if created and metadata is not None:
            _unlink_if_inode(parent_fd, name, metadata)
        raise CandidateExpansionAcquisitionError(
            "acquisition evidence publication failed"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _publish_evidence_tree(
    store_path: Path,
    members: tuple[tuple[tuple[str, ...], bytes], ...],
    *,
    expected_parent_identity: _DirectoryAuthority,
) -> None:
    parent_fd, parent_identity = _open_direct_parent(store_path)
    if parent_identity != expected_parent_identity:
        os.close(parent_fd)
        raise CandidateExpansionAcquisitionError(
            "acquisition store parent changed before evidence publication"
        )
    evidence_name = f"{store_path.name}.evidence"
    root_fd: int | None = None
    raw_fd: int | None = None
    sha_fd: int | None = None
    prefix_fds: dict[str, int] = {}
    try:
        root_fd = _open_or_create_private_directory_at(parent_fd, evidence_name)
        raw_fd = _open_or_create_private_directory_at(root_fd, "raw")
        sha_fd = _open_or_create_private_directory_at(raw_fd, "sha256")
        expected_by_prefix: dict[str, set[str]] = {}
        for parts, raw in members:
            prefix, filename = parts[2], parts[3]
            prefix_fd = prefix_fds.get(prefix)
            if prefix_fd is None:
                prefix_fd = _open_or_create_private_directory_at(sha_fd, prefix)
                prefix_fds[prefix] = prefix_fd
            _write_or_reuse_evidence_member(prefix_fd, filename, raw)
            expected_by_prefix.setdefault(prefix, set()).add(filename)
        if set(
            _bounded_directory_names(
                root_fd,
                maximum=1,
                field_name="acquisition evidence destination root",
            )
        ) != {"raw"}:
            raise CandidateExpansionAcquisitionError(
                "acquisition evidence root contains unexpected entries"
            )
        if set(
            _bounded_directory_names(
                raw_fd,
                maximum=1,
                field_name="acquisition evidence destination raw directory",
            )
        ) != {"sha256"}:
            raise CandidateExpansionAcquisitionError(
                "acquisition evidence raw directory contains unexpected entries"
            )
        if set(
            _bounded_directory_names(
                sha_fd,
                maximum=2,
                field_name="acquisition evidence destination hash directory",
            )
        ) != set(expected_by_prefix):
            raise CandidateExpansionAcquisitionError(
                "acquisition evidence hash prefixes disagree"
            )
        for prefix, descriptor in prefix_fds.items():
            if set(
                _bounded_directory_names(
                    descriptor,
                    maximum=2,
                    field_name="acquisition evidence destination prefix",
                )
            ) != expected_by_prefix[prefix]:
                raise CandidateExpansionAcquisitionError(
                    "acquisition evidence hash members disagree"
                )
            os.fsync(descriptor)
        os.fsync(sha_fd)
        os.fsync(raw_fd)
        os.fsync(root_fd)
        os.fsync(parent_fd)
        if not _binding_matches(
            store_path.parent / evidence_name,
            parent_fd,
            expected_parent_identity,
            os.fstat(root_fd),
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition evidence tree lost its pathname binding"
            )
    except CandidateExpansionAcquisitionError:
        raise
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition evidence tree publication failed"
        ) from exc
    finally:
        for descriptor in prefix_fds.values():
            os.close(descriptor)
        if sha_fd is not None:
            os.close(sha_fd)
        if raw_fd is not None:
            os.close(raw_fd)
        if root_fd is not None:
            os.close(root_fd)
        os.close(parent_fd)


def _store_guard(path: Path) -> tuple[int, int]:
    for suffix in ("-wal", "-shm", "-journal"):
        try:
            sidecar = os.lstat(Path(f"{path}{suffix}"))
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise CandidateExpansionAcquisitionError(
                "acquisition source sidecar cannot be inspected"
            ) from exc
        if stat.S_ISREG(sidecar.st_mode) or stat.S_ISLNK(sidecar.st_mode):
            raise CandidateExpansionAcquisitionError(
                "acquisition source store has an active or unsafe sidecar"
            )
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition source store cannot be inspected"
        ) from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise CandidateExpansionAcquisitionError(
            "acquisition source store must be a direct regular file"
        )
    return metadata.st_dev, metadata.st_ino


def _require_collector(
    factory: CollectorFactory | None,
    *,
    player_id: str,
    store_path: Path,
) -> _Collector:
    if factory is None:
        raise CandidateExpansionAcquisitionError(
            "live fixed-month acquisition requires a collector factory"
        )
    try:
        collector = factory(player_id, store_path)
        collect = collector.collect
        collector_store = collector.store
        collector_clock = collector.clock
        database_path = collector_store.database_path
    except (AttributeError, TypeError) as exc:
        raise CandidateExpansionAcquisitionError(
            "collector factory returned an invalid fixed-month collector"
        ) from exc
    if (
        not callable(collect)
        or not callable(collector_clock)
        or not isinstance(database_path, Path)
        or database_path.resolve(strict=True) != store_path
    ):
        raise CandidateExpansionAcquisitionError(
            "collector is not bound to the exact operator store"
        )
    return collector


def _collect_unit(
    action: CandidateExpansionAcquisitionAction,
    *,
    store_path: Path,
    expected_parent_identity: _DirectoryAuthority,
    maximum_store_bytes: int,
    collector_factory: CollectorFactory | None,
) -> str:
    parent_fd, parent_identity = _open_direct_parent(store_path)
    if parent_identity != expected_parent_identity:
        os.close(parent_fd)
        raise CandidateExpansionAcquisitionError(
            "acquisition store parent changed before collection"
        )
    try:
        try:
            os.stat(store_path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise CandidateExpansionAcquisitionError(
                "live acquisition requires an absent dedicated source store"
            )
    finally:
        os.close(parent_fd)

    with tempfile.TemporaryDirectory(
        prefix="probability-lab-fixed-month-"
    ) as temporary_text:
        temporary_root = Path(temporary_text).resolve(strict=True)
        temporary_root.chmod(0o700)
        temporary_metadata = os.lstat(temporary_root)
        if (
            stat.S_ISLNK(temporary_metadata.st_mode)
            or not stat.S_ISDIR(temporary_metadata.st_mode)
            or temporary_metadata.st_uid != os.geteuid()
            or stat.S_IMODE(temporary_metadata.st_mode) != 0o700
        ):
            raise CandidateExpansionAcquisitionError(
                "private acquisition staging directory is unsafe"
            )
        staging_store = temporary_root / "fixed-month.sqlite3"
        collector = _require_collector(
            collector_factory,
            player_id=action.player_id,
            store_path=staging_store,
        )
        staging_fd = os.open(
            staging_store,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
        )
        year, month = int(action.month[:4]), int(action.month[-2:])
        try:
            staging_metadata = os.fstat(staging_fd)
            if not stat.S_ISREG(staging_metadata.st_mode):
                raise CandidateExpansionAcquisitionError(
                    "collector staging store must be a direct regular file"
                )
            os.fchmod(staging_fd, 0o600)
        finally:
            os.close(staging_fd)
        try:
            json_result = collector.collect(
                ChessComRequest.month_json(action.player_id, year, month)
            )
            pgn_result = collector.collect(
                ChessComRequest.month_pgn(action.player_id, year, month)
            )
            if not isinstance(
                json_result.parsed, ChessComMonthlyJsonStandardSubset
            ) or not isinstance(
                pgn_result.parsed, ChessComMonthlyPgnStandardSubset
            ):
                raise CandidateExpansionAcquisitionError(
                    "collector returned a non-standard-subset monthly response"
                )
            bundle_id = collector.store.record_month_bundle(
                json_result,
                pgn_result,
                assessed_at_utc=collector.clock(),
            )
        except CandidateExpansionAcquisitionError:
            raise
        except Exception as exc:
            raise CandidateExpansionAcquisitionError(
                f"fixed-month collection failed for {action.player_id} "
                f"{action.month}"
            ) from exc
        _store_guard(staging_store)
        evidence_members = _staged_evidence_members(
            staging_store,
            maximum=maximum_store_bytes,
        )
        raw, _ = _read_direct_file(
            staging_store,
            maximum=maximum_store_bytes,
        )
        if len(raw) + sum(len(item[1]) for item in evidence_members) > maximum_store_bytes:
            raise CandidateExpansionAcquisitionError(
                "staged acquisition source package exceeds its byte bound"
            )
        _publish_evidence_tree(
            store_path,
            evidence_members,
            expected_parent_identity=expected_parent_identity,
        )
        _publish_source_store(
            store_path,
            raw,
            maximum=maximum_store_bytes,
            expected_parent_identity=expected_parent_identity,
        )
        return _bundle_id(bundle_id, "collector bundle_id")


def _bundle_for_checkpoint(
    action: CandidateExpansionAcquisitionAction,
    unit: CandidateExpansionSourceBindingUnit,
    *,
    collected_bundle_id: str | None = None,
) -> TrustedChessComMonthBundle:
    if collected_bundle_id is not None:
        matches = tuple(
            item
            for item in unit.candidate_bundles
            if item.bundle_id == collected_bundle_id
        )
    elif unit.selected_bundle_id is not None:
        matches = tuple(
            item
            for item in unit.candidate_bundles
            if item.bundle_id == unit.selected_bundle_id
        )
    else:
        matches = unit.candidate_bundles
    if len(matches) != 1:
        raise CandidateExpansionAcquisitionError(
            f"exact checkpoint bundle remains ambiguous for {action.player_id} {action.month}"
        )
    return matches[0]


def execute_candidate_expansion_acquisition(
    source_plan: CandidateExpansionPlan,
    *,
    checkpoint_directory: Path,
    binding_policy: CandidateExpansionSourceBindingPolicy = (
        CandidateExpansionSourceBindingPolicy()
    ),
    policy: CandidateExpansionAcquisitionPolicy = (
        DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY
    ),
    operator_store_bindings: Mapping[str, Path] | None = None,
    permissions: CandidateExpansionAcquisitionPermissions = (
        CandidateExpansionAcquisitionPermissions()
    ),
    collector_factory: CollectorFactory | None = None,
) -> CandidateExpansionAcquisitionResult:
    """Collect only fixed missing months under explicit, serial permission."""

    if not isinstance(permissions, CandidateExpansionAcquisitionPermissions):
        raise CandidateExpansionAcquisitionError(
            "acquisition permissions must be typed"
        )
    permissions.__post_init__()
    initial = plan_candidate_expansion_acquisition(
        source_plan,
        binding_policy=binding_policy,
        policy=policy,
        operator_store_bindings=operator_store_bindings,
        checkpoint_directory=checkpoint_directory,
    )
    if not permissions.allow_source_writes:
        return CandidateExpansionAcquisitionResult(
            plan=initial,
            permissions=permissions,
        )
    bindings = dict(initial._operator_store_bindings)
    store_parent_identities = dict(
        initial._operator_store_parent_identities
    )
    collected: dict[tuple[str, str], str] = {}
    for action in initial.actions:
        if action.action == "collect_fixed_month":
            if not permissions.allow_network:
                continue
            store_path = bindings.get(action.player_id)
            if store_path is None:
                raise CandidateExpansionAcquisitionError(
                    "collectible unit lost its operator store binding"
                )
            collected[(action.player_id, action.month)] = _collect_unit(
                action,
                store_path=store_path,
                expected_parent_identity=store_parent_identities[
                    action.player_id
                ],
                maximum_store_bytes=policy.bounds.max_source_store_bytes,
                collector_factory=collector_factory,
            )

    refreshed = plan_candidate_expansion_acquisition(
        source_plan,
        binding_policy=binding_policy,
        policy=policy,
        operator_store_bindings=operator_store_bindings,
        checkpoint_directory=checkpoint_directory,
    )
    if (
        refreshed._checkpoint_directory_identity
        != initial._checkpoint_directory_identity
        or refreshed._operator_store_parent_identities
        != initial._operator_store_parent_identities
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition destination authority changed during execution"
        )
    unit_by_key = {
        (unit.player_id, unit.month): unit
        for unit in refreshed.binding_plan.units
    }
    for action in refreshed.actions:
        if action.action not in {
            "freeze_available_bundle",
            "freeze_selected_bundle",
        }:
            continue
        unit = unit_by_key[(action.player_id, action.month)]
        bundle = _bundle_for_checkpoint(
            action,
            unit,
            collected_bundle_id=collected.get((action.player_id, action.month)),
        )
        checkpoint = _checkpoint_from_bundle(
            unit,
            acquisition_plan_id=refreshed._unchecked_plan_id,
            bundle=bundle,
        )
        path = _checkpoint_path(
            refreshed._checkpoint_directory,
            acquisition_plan_id=refreshed._unchecked_plan_id,
            source_unit_id=action.source_unit_id,
        )
        _write_checkpoint(
            path,
            checkpoint,
            maximum=policy.bounds.max_checkpoint_bytes,
            expected_parent_identity=refreshed._checkpoint_directory_identity,
        )
    final = plan_candidate_expansion_acquisition(
        source_plan,
        binding_policy=binding_policy,
        policy=policy,
        operator_store_bindings=operator_store_bindings,
        checkpoint_directory=checkpoint_directory,
    )
    if (
        final._checkpoint_directory_identity
        != initial._checkpoint_directory_identity
        or final._operator_store_parent_identities
        != initial._operator_store_parent_identities
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition destination authority changed before final replay"
        )
    return CandidateExpansionAcquisitionResult(
        plan=final,
        permissions=permissions,
    )


def parse_candidate_expansion_acquisition_policy(
    value: object,
) -> CandidateExpansionAcquisitionPolicy:
    if not isinstance(value, dict) or set(value) != {
        "bounds",
        "contract_version",
        "request_formats",
        "request_order",
        "source_contract",
    }:
        raise CandidateExpansionAcquisitionError(
            "acquisition policy must contain exactly its frozen fields"
        )
    raw_bounds = value["bounds"]
    if not isinstance(raw_bounds, dict) or set(raw_bounds) != {
        "max_checkpoint_bytes",
        "max_json_depth",
        "max_source_store_bytes",
        "max_text_bytes",
        "max_total_requests",
        "max_units",
    }:
        raise CandidateExpansionAcquisitionError(
            "acquisition policy bounds have an unexpected shape"
        )
    formats = value["request_formats"]
    if not isinstance(formats, list):
        raise CandidateExpansionAcquisitionError(
            "acquisition request_formats must be a list"
        )
    try:
        return CandidateExpansionAcquisitionPolicy(
            contract_version=value["contract_version"],  # type: ignore[arg-type]
            source_contract=value["source_contract"],  # type: ignore[arg-type]
            request_formats=tuple(formats),  # type: ignore[arg-type]
            request_order=value["request_order"],  # type: ignore[arg-type]
            bounds=CandidateExpansionAcquisitionBounds(**raw_bounds),
        )
    except (TypeError, ValueError) as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition policy fields are invalid"
        ) from exc


def render_candidate_expansion_acquisition_policy_bytes(
    value: CandidateExpansionAcquisitionPolicy,
) -> bytes:
    if not isinstance(value, CandidateExpansionAcquisitionPolicy):
        raise CandidateExpansionAcquisitionError(
            "acquisition policy must be typed"
        )
    value.__post_init__()
    raw = (canonical_json(value._content_mapping()) + "\n").encode("utf-8")
    if len(raw) > MAX_ACQUISITION_POLICY_BYTES:
        raise CandidateExpansionAcquisitionError(
            "acquisition policy exceeds its byte bound"
        )
    return raw


def load_candidate_expansion_acquisition_policy(
    path: Path,
) -> CandidateExpansionAcquisitionPolicy:
    raw, initial_metadata = _read_direct_file(
        path, maximum=MAX_ACQUISITION_POLICY_BYTES
    )
    try:
        parsed = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except CandidateExpansionAcquisitionError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition policy is not strict JSON"
        ) from exc
    _validate_json_tree(
        parsed,
        bounds=CandidateExpansionAcquisitionBounds(),
    )
    policy = parse_candidate_expansion_acquisition_policy(parsed)
    if raw != render_candidate_expansion_acquisition_policy_bytes(policy):
        raise CandidateExpansionAcquisitionError(
            "acquisition policy is not canonical JSON plus LF"
        )
    final_raw, final_metadata = _read_direct_file(
        path, maximum=MAX_ACQUISITION_POLICY_BYTES
    )
    if (
        final_raw != raw
        or _file_metadata_identity(final_metadata)
        != _file_metadata_identity(initial_metadata)
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition policy changed after semantic validation"
        )
    return policy


def load_candidate_expansion_store_destinations(
    path: Path,
) -> dict[str, Path]:
    """Load private player-to-store destinations; absent final files are valid."""

    raw, initial_metadata = _read_direct_file(
        path, maximum=MAX_ACQUISITION_POLICY_BYTES
    )
    try:
        parsed = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_pairs,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except CandidateExpansionAcquisitionError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CandidateExpansionAcquisitionError(
            "acquisition store destinations are not strict JSON"
        ) from exc
    _validate_json_tree(parsed, bounds=CandidateExpansionAcquisitionBounds())
    if not isinstance(parsed, dict) or not 1 <= len(parsed) <= MAX_ACQUISITION_UNITS:
        raise CandidateExpansionAcquisitionError(
            "acquisition store destinations must be a bounded object"
        )
    output: dict[str, Path] = {}
    for raw_player, raw_path in parsed.items():
        player = _player(raw_player, "acquisition store destination player")
        if not isinstance(raw_path, str):
            raise CandidateExpansionAcquisitionError(
                "acquisition store destination path must be text"
            )
        destination = Path(raw_path)
        if (
            not destination.is_absolute()
            or destination.resolve(strict=False) != destination
        ):
            raise CandidateExpansionAcquisitionError(
                "acquisition store destination path must be absolute and canonical"
            )
        _validate_store_destination(destination)
        output[player] = destination
    expected = (canonical_json({key: str(value) for key, value in sorted(output.items())}) + "\n").encode("utf-8")
    if raw != expected:
        raise CandidateExpansionAcquisitionError(
            "acquisition store destinations are not canonical JSON plus LF"
        )
    final_raw, final_metadata = _read_direct_file(
        path, maximum=MAX_ACQUISITION_POLICY_BYTES
    )
    if (
        final_raw != raw
        or _file_metadata_identity(final_metadata)
        != _file_metadata_identity(initial_metadata)
    ):
        raise CandidateExpansionAcquisitionError(
            "acquisition store destinations changed after validation"
        )
    return output


__all__ = [
    "CANDIDATE_EXPANSION_ACQUISITION_ARTIFACT_VERSION",
    "CANDIDATE_EXPANSION_ACQUISITION_CHECKPOINT_VERSION",
    "CANDIDATE_EXPANSION_ACQUISITION_PLAN_VERSION",
    "CANDIDATE_EXPANSION_ACQUISITION_POLICY_VERSION",
    "CANDIDATE_EXPANSION_ACQUISITION_RESULT_VERSION",
    "CandidateExpansionAcquisitionAction",
    "CandidateExpansionAcquisitionBounds",
    "CandidateExpansionAcquisitionCheckpoint",
    "CandidateExpansionAcquisitionError",
    "CandidateExpansionAcquisitionPermissions",
    "CandidateExpansionAcquisitionPlan",
    "CandidateExpansionAcquisitionPolicy",
    "CandidateExpansionAcquisitionResult",
    "CollectorFactory",
    "DEFAULT_CANDIDATE_EXPANSION_ACQUISITION_POLICY",
    "execute_candidate_expansion_acquisition",
    "load_candidate_expansion_acquisition_policy",
    "load_candidate_expansion_store_destinations",
    "parse_candidate_expansion_acquisition_policy",
    "plan_candidate_expansion_acquisition",
    "render_candidate_expansion_acquisition_policy_bytes",
    "validate_candidate_expansion_acquisition_plan",
]
