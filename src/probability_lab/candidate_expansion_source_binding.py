"""Read-only exact-bundle binding for a candidate-expansion plan.

This is deliberately a planning boundary.  It can inspect already-frozen,
operator-supplied source stores, but cannot collect an archive, choose a
revision implicitly, start analysis, or construct model data.  Local store
locators are retained only in a private replay handle and never enter the
portable plan/result mappings or their content-addressed identities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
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
from probability_lab.candidate_expansion import (
    CANDIDATE_EXPANSION_ARTIFACT_VERSION,
    CANDIDATE_EXPANSION_PLAN_VERSION,
    CandidateExpansionError,
    CandidateExpansionPlan,
    CandidateExpansionUnit,
    validate_candidate_expansion_plan,
)
from probability_lab.chesscom import ChessComRequest
from probability_lab.chesscom_inventory import (
    ChessComInventoryError,
    TrustedChessComBundleInventory,
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.cohort_resolution import (
    CohortSourceIntent,
    CohortSourcePlayerIntent,
)
from probability_lab.domain import DomainValidationError


CANDIDATE_EXPANSION_SOURCE_BINDING_POLICY_VERSION: Final = (
    "chess-candidate-expansion-source-binding-policy-v1"
)
CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION: Final = (
    "chess-candidate-expansion-source-binding-plan-v1"
)
CANDIDATE_EXPANSION_SOURCE_BINDING_ARTIFACT_VERSION: Final = (
    "chess-candidate-expansion-source-binding-artifact-v1"
)
CANDIDATE_EXPANSION_SOURCE_BINDING_RESULT_VERSION: Final = (
    "chess-candidate-expansion-source-binding-result-v1"
)
MAX_SOURCE_BINDING_UNITS: Final = 32
MAX_SOURCE_BINDING_BUNDLES_PER_UNIT: Final = 64
MAX_SOURCE_BINDING_BYTES: Final = 4 * 1024 * 1024
MAX_SOURCE_BINDING_JSON_DEPTH: Final = 32
MAX_SOURCE_BINDING_COLLECTION_ITEMS: Final = 64_000
MAX_SOURCE_BINDING_TEXT_BYTES: Final = 4_096
MAX_SOURCE_BINDING_POLICY_BYTES: Final = 256 * 1024
MAX_SOURCE_BINDING_OPERATOR_BINDINGS_BYTES: Final = 256 * 1024
_MONTH_RE = re.compile(r"^[0-9]{4}-(0[1-9]|1[0-2])$")
_BUNDLE_RE = re.compile(r"^chesscom-month-bundle-v2:[0-9a-f]{64}$")


class CandidateExpansionSourceBindingError(DomainValidationError):
    """A local source-binding audit is unsafe, ambiguous, or forged."""


class SourceBindingWriteStatus(str, Enum):
    """Immediate writer outcome only; never a durable public claim."""

    CREATED = "created"
    REUSED = "reused"


def _text(value: object, field_name: str, *, maximum: int = 4096) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise CandidateExpansionSourceBindingError(
            f"{field_name} must be bounded canonical text"
        )
    return value


def _player(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=128)
    try:
        canonical = ChessComRequest.archives(text).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise CandidateExpansionSourceBindingError(
            f"{field_name} is not a canonical Chess.com player ID"
        ) from exc
    if canonical != text:
        raise CandidateExpansionSourceBindingError(
            f"{field_name} is not a canonical Chess.com player ID"
        )
    return text


def _month(value: object, field_name: str) -> str:
    text = _text(value, field_name, maximum=7)
    if _MONTH_RE.fullmatch(text) is None:
        raise CandidateExpansionSourceBindingError(f"{field_name} must be YYYY-MM")
    return text


def _bundle_id(value: object, field_name: str) -> str:
    text = _text(value, field_name)
    if _BUNDLE_RE.fullmatch(text) is None:
        raise CandidateExpansionSourceBindingError(f"{field_name} is malformed")
    return text


def _canonical_tuple(
    value: object, field_name: str, *, maximum: int, validator=_text
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise CandidateExpansionSourceBindingError(f"{field_name} must be bounded tuple")
    result = tuple(validator(item, f"{field_name} item") for item in value)
    if result != tuple(sorted(set(result))):
        raise CandidateExpansionSourceBindingError(
            f"{field_name} must be sorted and unique"
        )
    return result


def _month_parts(month: str) -> tuple[int, int]:
    return int(month[:4]), int(month[-2:])


def _identified_mapping(
    prefix: str,
    id_key: str,
    content: Mapping[str, object],
) -> dict[str, object]:
    """Attach a semantic ID to one already-materialized mapping."""

    return {id_key: semantic_id(prefix, content), **content}


@dataclass(frozen=True, slots=True)
class CandidateExpansionSourceBindingBounds:
    """Work and artifact limits, frozen rather than accepted as CLI switches."""

    max_units: int = MAX_SOURCE_BINDING_UNITS
    max_candidate_bundles_per_unit: int = MAX_SOURCE_BINDING_BUNDLES_PER_UNIT
    max_artifact_bytes: int = MAX_SOURCE_BINDING_BYTES
    max_json_depth: int = MAX_SOURCE_BINDING_JSON_DEPTH
    max_collection_items: int = MAX_SOURCE_BINDING_COLLECTION_ITEMS
    max_text_bytes: int = MAX_SOURCE_BINDING_TEXT_BYTES

    def __post_init__(self) -> None:
        for name, value, minimum, maximum in (
            ("max_units", self.max_units, 1, MAX_SOURCE_BINDING_UNITS),
            (
                "max_candidate_bundles_per_unit",
                self.max_candidate_bundles_per_unit,
                1,
                MAX_SOURCE_BINDING_BUNDLES_PER_UNIT,
            ),
            ("max_artifact_bytes", self.max_artifact_bytes, 1024, MAX_SOURCE_BINDING_BYTES),
            ("max_json_depth", self.max_json_depth, 8, MAX_SOURCE_BINDING_JSON_DEPTH),
            (
                "max_collection_items",
                self.max_collection_items,
                32,
                MAX_SOURCE_BINDING_COLLECTION_ITEMS,
            ),
            ("max_text_bytes", self.max_text_bytes, 128, MAX_SOURCE_BINDING_TEXT_BYTES),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise CandidateExpansionSourceBindingError(
                    f"{name} is outside its strict bound"
                )

    @property
    def bounds_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-source-binding-bounds-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "max_artifact_bytes": self.max_artifact_bytes,
            "max_candidate_bundles_per_unit": self.max_candidate_bundles_per_unit,
            "max_collection_items": self.max_collection_items,
            "max_json_depth": self.max_json_depth,
            "max_text_bytes": self.max_text_bytes,
            "max_units": self.max_units,
        }


@dataclass(frozen=True, slots=True)
class ExactBundleSelection:
    """An explicit operator selection; no implicit correction preference exists."""

    player_id: str
    month: str
    bundle_id: str

    def __post_init__(self) -> None:
        _player(self.player_id, "selection player_id")
        _month(self.month, "selection month")
        _bundle_id(self.bundle_id, "selection bundle_id")

    def to_mapping(self) -> dict[str, str]:
        self.__post_init__()
        return {
            "bundle_id": self.bundle_id,
            "month": self.month,
            "player_id": self.player_id,
        }


@dataclass(frozen=True, slots=True)
class CandidateExpansionSourceBindingPolicy:
    """Content-addressed exact-source binding policy for selected plan units."""

    bounds: CandidateExpansionSourceBindingBounds = CandidateExpansionSourceBindingBounds()
    exact_bundle_selections: tuple[ExactBundleSelection, ...] = ()
    contract_version: str = CANDIDATE_EXPANSION_SOURCE_BINDING_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_EXPANSION_SOURCE_BINDING_POLICY_VERSION:
            raise CandidateExpansionSourceBindingError("binding policy version is unsupported")
        if not isinstance(self.bounds, CandidateExpansionSourceBindingBounds):
            raise CandidateExpansionSourceBindingError("binding policy bounds must be typed")
        self.bounds.__post_init__()
        if type(self.exact_bundle_selections) is not tuple or len(self.exact_bundle_selections) > self.bounds.max_units:
            raise CandidateExpansionSourceBindingError("exact bundle selections exceed bounds")
        if not all(isinstance(item, ExactBundleSelection) for item in self.exact_bundle_selections):
            raise CandidateExpansionSourceBindingError("exact bundle selections must be typed")
        for item in self.exact_bundle_selections:
            item.__post_init__()
        keys = tuple((item.player_id, item.month) for item in self.exact_bundle_selections)
        if keys != tuple(sorted(set(keys))):
            raise CandidateExpansionSourceBindingError(
                "exact bundle selections must be canonical and unique per player-month"
            )

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return self._unchecked_policy_id

    @property
    def _unchecked_policy_id(self) -> str:
        return semantic_id(
            CANDIDATE_EXPANSION_SOURCE_BINDING_POLICY_VERSION,
            self._content_mapping(),
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "bounds": _identified_mapping(
                "candidate-expansion-source-binding-bounds-v1",
                "bounds_id",
                self.bounds.to_mapping(),
            ),
            "contract_version": self.contract_version,
            "exact_bundle_selections": [item.to_mapping() for item in self.exact_bundle_selections],
            "month_selection_policy": "explicit-exact-bundle-required",
            "resolution_mode": "existing-local-bundles-only",
            "store_locator_identity_policy": "operator-local-excluded-from-portable-id",
        }

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return _identified_mapping(
            CANDIDATE_EXPANSION_SOURCE_BINDING_POLICY_VERSION,
            "policy_id",
            content,
        )


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CandidateExpansionSourceBindingError(
                f"duplicate JSON key is forbidden: {key}"
            )
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise CandidateExpansionSourceBindingError(
        f"non-finite JSON value is forbidden: {value}"
    )


def _parse_exact_object(
    value: object,
    *,
    allowed: set[str],
    field_name: str,
) -> dict[str, object]:
    if type(value) is not dict or set(value) != allowed:
        raise CandidateExpansionSourceBindingError(
            f"{field_name} must contain exactly {sorted(allowed)}"
        )
    return value


def parse_candidate_expansion_source_binding_policy(
    value: object,
) -> CandidateExpansionSourceBindingPolicy:
    """Parse a strict, portable source-binding policy object.

    This accepts only the policy's constructor content (never its derived
    ``policy_id``), so the resulting identity is always recomputed locally.
    """

    raw = _parse_exact_object(
        value,
        allowed=set(CandidateExpansionSourceBindingPolicy().__dataclass_fields__),
        field_name="binding policy",
    )
    raw_bounds = _parse_exact_object(
        raw["bounds"],
        allowed=set(CandidateExpansionSourceBindingBounds().__dataclass_fields__),
        field_name="binding policy bounds",
    )
    raw_selections = raw["exact_bundle_selections"]
    if not isinstance(raw_selections, list):
        raise CandidateExpansionSourceBindingError(
            "binding policy exact_bundle_selections must be a JSON list"
        )
    selection_fields = set(ExactBundleSelection.__dataclass_fields__)
    selections = tuple(
        ExactBundleSelection(
            **_parse_exact_object(
                item,
                allowed=selection_fields,
                field_name="binding policy exact bundle selection",
            )
        )
        for item in raw_selections
    )
    try:
        return CandidateExpansionSourceBindingPolicy(
            bounds=CandidateExpansionSourceBindingBounds(**raw_bounds),
            exact_bundle_selections=selections,
            contract_version=raw["contract_version"],
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise CandidateExpansionSourceBindingError(
            "binding policy has invalid field types"
        ) from exc


def _candidate_expansion_source_binding_policy_input_mapping(
    value: CandidateExpansionSourceBindingPolicy,
) -> dict[str, object]:
    value.__post_init__()
    return {
        "bounds": value.bounds.to_mapping(),
        "contract_version": value.contract_version,
        "exact_bundle_selections": [
            item.to_mapping() for item in value.exact_bundle_selections
        ],
    }


def render_candidate_expansion_source_binding_policy_bytes(
    value: CandidateExpansionSourceBindingPolicy,
) -> bytes:
    """Render the exact canonical local policy input contract."""

    if not isinstance(value, CandidateExpansionSourceBindingPolicy):
        raise CandidateExpansionSourceBindingError("binding policy must be typed")
    return (
        canonical_json(_candidate_expansion_source_binding_policy_input_mapping(value))
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class _OperatorStoreBinding:
    """Private replay handle; deliberately absent from public mapping and IDs."""

    player_id: str
    path: Path

    def __post_init__(self) -> None:
        _player(self.player_id, "operator store binding player_id")
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise CandidateExpansionSourceBindingError("operator store path must be absolute")
        try:
            metadata = os.lstat(self.path)
        except OSError as exc:
            raise CandidateExpansionSourceBindingError(
                "operator store path cannot be inspected"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise CandidateExpansionSourceBindingError(
                "operator store path must be a direct regular file"
            )
        try:
            canonical = self.path.resolve(strict=True)
        except OSError as exc:
            raise CandidateExpansionSourceBindingError(
                "operator store path cannot be canonicalized"
            ) from exc
        object.__setattr__(self, "path", canonical)


@dataclass(frozen=True, slots=True)
class CandidateExpansionSourceBindingUnit:
    source_unit_id: str
    player_id: str
    month: str
    justification_source_game_ids: tuple[str, ...]
    justification_acquisition_lineage_ids: tuple[str, ...]
    known_overlap_target_game_ids: tuple[str, ...]
    strictly_prior_target_game_ids: tuple[str, ...]
    local_resolution_status: str
    candidate_bundles: tuple[TrustedChessComMonthBundle, ...]
    selected_bundle_id: str | None
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.source_unit_id, "binding source_unit_id")
        _player(self.player_id, "binding player_id")
        _month(self.month, "binding month")
        for name in (
            "justification_source_game_ids",
            "justification_acquisition_lineage_ids",
            "known_overlap_target_game_ids",
            "strictly_prior_target_game_ids",
            "blockers",
        ):
            _canonical_tuple(getattr(self, name), f"binding {name}", maximum=2000)
        if not self.justification_source_game_ids or not self.justification_acquisition_lineage_ids:
            raise CandidateExpansionSourceBindingError("binding unit needs retained justification")
        if type(self.candidate_bundles) is not tuple or len(self.candidate_bundles) > MAX_SOURCE_BINDING_BUNDLES_PER_UNIT:
            raise CandidateExpansionSourceBindingError("binding candidate bundles exceed bounds")
        if not all(isinstance(item, TrustedChessComMonthBundle) for item in self.candidate_bundles):
            raise CandidateExpansionSourceBindingError("binding candidate bundles must be typed")
        for item in self.candidate_bundles:
            item.__post_init__()
            year, number = _month_parts(self.month)
            if item.username != self.player_id or item.year != year or item.month != number:
                raise CandidateExpansionSourceBindingError("binding bundle is outside its player-month")
        bundle_ids = tuple(item.bundle_id for item in self.candidate_bundles)
        if bundle_ids != tuple(sorted(bundle_ids)) or len(set(bundle_ids)) != len(bundle_ids):
            raise CandidateExpansionSourceBindingError("binding bundles must be canonical")
        allowed = {
            "store_unbound",
            "no_exact_local_bundle",
            "exact_bundle_available_unselected",
            "multiple_exact_bundles_ambiguous",
            "exact_bundle_selected",
            "selected_bundle_replay_failed",
        }
        if self.local_resolution_status not in allowed:
            raise CandidateExpansionSourceBindingError("binding local resolution status is unsupported")
        if self.selected_bundle_id is not None:
            _bundle_id(self.selected_bundle_id, "binding selected_bundle_id")
        if self.local_resolution_status == "exact_bundle_selected":
            if self.selected_bundle_id not in bundle_ids:
                raise CandidateExpansionSourceBindingError("selected exact bundle is unavailable")
            if self.blockers:
                raise CandidateExpansionSourceBindingError("selected exact bundle cannot have blockers")
        elif self.selected_bundle_id is not None:
            raise CandidateExpansionSourceBindingError("unselected binding status names a bundle")
        if self.local_resolution_status == "store_unbound" and self.candidate_bundles:
            raise CandidateExpansionSourceBindingError("unbound store cannot yield bundles")
        if self.local_resolution_status == "no_exact_local_bundle" and self.candidate_bundles:
            raise CandidateExpansionSourceBindingError("empty bundle status conflicts")
        if self.local_resolution_status == "exact_bundle_available_unselected" and len(bundle_ids) != 1:
            raise CandidateExpansionSourceBindingError("single-bundle status conflicts")
        if self.local_resolution_status == "multiple_exact_bundles_ambiguous" and len(bundle_ids) < 2:
            raise CandidateExpansionSourceBindingError("ambiguity status conflicts")

    @property
    def _unchecked_unit_id(self) -> str:
        self.__post_init__()
        return semantic_id("candidate-expansion-source-binding-unit-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "candidate_bundles": [item.to_mapping() for item in self.candidate_bundles],
            "justification_acquisition_lineage_ids": list(self.justification_acquisition_lineage_ids),
            "justification_source_game_ids": list(self.justification_source_game_ids),
            "known_overlap_target_game_ids": list(self.known_overlap_target_game_ids),
            "local_resolution_status": self.local_resolution_status,
            "month": self.month,
            "player_id": self.player_id,
            "selected_bundle_id": self.selected_bundle_id,
            "source_unit_id": self.source_unit_id,
            "strictly_prior_target_game_ids": list(self.strictly_prior_target_game_ids),
        }

    def _decision_mapping(self) -> dict[str, object]:
        """Outcome-blind selection/audit identity, excluding derived lineages."""

        return {
            "candidate_bundle_ids": [item.bundle_id for item in self.candidate_bundles],
            "known_overlap_target_game_ids": list(self.known_overlap_target_game_ids),
            "local_resolution_status": self.local_resolution_status,
            "month": self.month,
            "player_id": self.player_id,
            "selected_bundle_id": self.selected_bundle_id,
            "strictly_prior_target_game_ids": list(self.strictly_prior_target_game_ids),
        }

    def _unchecked_to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        content = self._content_mapping()
        return _identified_mapping(
            "candidate-expansion-source-binding-unit-v1",
            "binding_unit_id",
            content,
        )

    def _decision_mapping_from_content(
        self,
        content: Mapping[str, object],
    ) -> dict[str, object]:
        candidate_bundles = content.get("candidate_bundles")
        if not isinstance(candidate_bundles, list) or any(
            not isinstance(item, Mapping) or "bundle_id" not in item
            for item in candidate_bundles
        ):
            raise CandidateExpansionSourceBindingError(
                "internal binding-unit content projection is invalid"
            )
        return {
            "candidate_bundle_ids": [item["bundle_id"] for item in candidate_bundles],
            "known_overlap_target_game_ids": content[
                "known_overlap_target_game_ids"
            ],
            "local_resolution_status": content["local_resolution_status"],
            "month": content["month"],
            "player_id": content["player_id"],
            "selected_bundle_id": content["selected_bundle_id"],
            "strictly_prior_target_game_ids": content[
                "strictly_prior_target_game_ids"
            ],
        }

    @property
    def unit_id(self) -> str:
        """Binding-unit identity is meaningful only within a replayed plan."""

        raise CandidateExpansionSourceBindingError(
            "binding unit identity requires complete plan source replay"
        )

    def to_mapping(self) -> dict[str, object]:
        """A detached nested DTO cannot emit an authenticated public claim."""

        raise CandidateExpansionSourceBindingError(
            "binding unit mapping requires complete plan source replay"
        )


def _source_unit_receipt(unit: CandidateExpansionUnit) -> tuple[
    tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]
]:
    return (
        tuple(item.source_game_id for item in unit.justifications),
        tuple(sorted({lineage for item in unit.justifications for lineage in item.acquisition_lineage_ids})),
        unit.known_reciprocal_overlap_opportunity_source_game_ids,
        unit.strictly_prior_target_game_ids,
    )


def _unit_from_audit(
    unit: CandidateExpansionUnit,
    *,
    policy: CandidateExpansionSourceBindingPolicy,
    binding: _OperatorStoreBinding | None,
) -> CandidateExpansionSourceBindingUnit:
    source_ids, lineage_ids, overlap_ids, prior_ids = _source_unit_receipt(unit)
    selected = {
        (item.player_id, item.month): item.bundle_id
        for item in policy.exact_bundle_selections
    }.get((unit.player_id, unit.month))
    if binding is None:
        return CandidateExpansionSourceBindingUnit(
            source_unit_id=unit.unit_id,
            player_id=unit.player_id,
            month=unit.month,
            justification_source_game_ids=source_ids,
            justification_acquisition_lineage_ids=lineage_ids,
            known_overlap_target_game_ids=overlap_ids,
            strictly_prior_target_game_ids=prior_ids,
            local_resolution_status="store_unbound",
            candidate_bundles=(),
            selected_bundle_id=None,
            blockers=("operator_store_binding_required",),
        )
    year, month = _month_parts(unit.month)
    try:
        inventory = read_trusted_chesscom_bundle_inventory(
            binding.path,
            username=unit.player_id,
            year=year,
            month=month,
            max_bundles=policy.bounds.max_candidate_bundles_per_unit,
        )
    except (ChessComInventoryError, DomainValidationError, OSError, TypeError) as exc:
        raise CandidateExpansionSourceBindingError(
            f"trusted local bundle audit failed for {unit.player_id} {unit.month}"
        ) from exc
    if not isinstance(inventory, TrustedChessComBundleInventory) or inventory.truncated:
        raise CandidateExpansionSourceBindingError(
            f"trusted local bundle audit is incomplete for {unit.player_id} {unit.month}"
        )
    bundles = tuple(sorted(inventory.bundles, key=lambda item: item.bundle_id))
    if selected is not None and selected in {item.bundle_id for item in bundles}:
        status, selected_id, blockers = "exact_bundle_selected", selected, ()
    elif selected is not None:
        status, selected_id, blockers = (
            "selected_bundle_replay_failed",
            None,
            ("selected_exact_bundle_unavailable_after_read_only_replay",),
        )
    elif not bundles:
        status, selected_id, blockers = (
            "no_exact_local_bundle",
            None,
            ("collection_required_not_authorized",),
        )
    elif len(bundles) == 1:
        status, selected_id, blockers = (
            "exact_bundle_available_unselected",
            None,
            ("explicit_exact_bundle_selection_required",),
        )
    else:
        status, selected_id, blockers = (
            "multiple_exact_bundles_ambiguous",
            None,
            ("correction_or_revision_requires_explicit_exact_bundle_selection",),
        )
    return CandidateExpansionSourceBindingUnit(
        source_unit_id=unit.unit_id,
        player_id=unit.player_id,
        month=unit.month,
        justification_source_game_ids=source_ids,
        justification_acquisition_lineage_ids=lineage_ids,
        known_overlap_target_game_ids=overlap_ids,
        strictly_prior_target_game_ids=prior_ids,
        local_resolution_status=status,
        candidate_bundles=bundles,
        selected_bundle_id=selected_id,
        blockers=blockers,
    )


@dataclass(frozen=True, slots=True)
class CandidateExpansionSourceBindingPlan:
    """Portable audit plus private local replay handles.

    ``_operator_store_bindings`` is intentionally excluded from equality,
    repr, mappings, and IDs.  It is nevertheless mandatory for revalidating a
    claimed local audit before any public mapping or exact-intent conversion.
    """

    source_plan: CandidateExpansionPlan = field(repr=False, compare=False)
    policy: CandidateExpansionSourceBindingPolicy
    units: tuple[CandidateExpansionSourceBindingUnit, ...]
    _operator_store_bindings: tuple[_OperatorStoreBinding, ...] = field(
        repr=False, compare=False, default=()
    )
    contract_version: str = CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION:
            raise CandidateExpansionSourceBindingError("binding plan version is unsupported")
        if not isinstance(self.source_plan, CandidateExpansionPlan):
            raise CandidateExpansionSourceBindingError("binding source plan must be typed")
        if not isinstance(self.policy, CandidateExpansionSourceBindingPolicy):
            raise CandidateExpansionSourceBindingError("binding policy must be typed")
        self.policy.__post_init__()
        if type(self.units) is not tuple or len(self.units) > self.policy.bounds.max_units:
            raise CandidateExpansionSourceBindingError("binding units exceed bounds")
        if not all(isinstance(item, CandidateExpansionSourceBindingUnit) for item in self.units):
            raise CandidateExpansionSourceBindingError("binding units must be typed")
        for item in self.units:
            item.__post_init__()
        keys = tuple((item.player_id, item.month) for item in self.units)
        if keys != tuple(sorted(set(keys))):
            raise CandidateExpansionSourceBindingError("binding units must be canonical")
        selected = tuple(
            sorted(
                (item.player_id, item.month)
                for item in self.source_plan.ranked_units
                if item.selection_status == "selected"
            )
        )
        if keys != selected:
            raise CandidateExpansionSourceBindingError(
                "binding units must exactly cover selected expansion player-months"
            )
        if type(self._operator_store_bindings) is not tuple:
            raise CandidateExpansionSourceBindingError("operator store bindings must be tuple")
        if not all(isinstance(item, _OperatorStoreBinding) for item in self._operator_store_bindings):
            raise CandidateExpansionSourceBindingError("operator store bindings must be typed")
        for item in self._operator_store_bindings:
            item.__post_init__()
        binding_players = tuple(item.player_id for item in self._operator_store_bindings)
        if binding_players != tuple(sorted(set(binding_players))):
            raise CandidateExpansionSourceBindingError("operator store bindings must be canonical")
        if not set(binding_players) <= {item.player_id for item in self.units}:
            raise CandidateExpansionSourceBindingError("operator binding is outside selected plan")

    @property
    def plan_id(self) -> str:
        validate_candidate_expansion_source_binding_plan(self)
        return self._unchecked_plan_id

    @property
    def _unchecked_plan_id(self) -> str:
        return semantic_id(CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION, self._decision_mapping())

    @property
    def artifact_id(self) -> str:
        validate_candidate_expansion_source_binding_plan(self)
        return self._unchecked_artifact_id

    @property
    def _unchecked_artifact_id(self) -> str:
        return semantic_id(
            CANDIDATE_EXPANSION_SOURCE_BINDING_ARTIFACT_VERSION,
            self._content_mapping(),
        )

    def _decision_header_mapping(
        self,
        *,
        source_expansion_plan_id: str | None = None,
    ) -> dict[str, object]:
        policy = self.policy.to_mapping()
        return {
            "claim_boundary": {
                "acquisition_executed": False,
                "automatic_collection": False,
                "exact_source_intent_emitted": False,
                "live_latest_months_emitted": False,
                "network_requests": 0,
                "source_store_writes": 0,
            },
            "contract_version": self.contract_version,
            "policy": policy,
            "policy_id": policy["policy_id"],
            "source_expansion_plan_receipt": {
                "plan_id": (
                    self.source_plan._unchecked_plan_id
                    if source_expansion_plan_id is None
                    else source_expansion_plan_id
                ),
                "selection_identity_scope": "outcome-blind-expansion-plan-id-only",
            },
        }

    def _decision_mapping(self) -> dict[str, object]:
        return {
            **self._decision_header_mapping(),
            "units": [item._decision_mapping() for item in self.units],
        }

    def _content_mapping(
        self,
        *,
        source_expansion_content: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        record_content_mapping_materialization()
        if source_expansion_content is None:
            source_expansion_content = self.source_plan._content_mapping()
        source_expansion_decision = self.source_plan._decision_mapping_from_content(
            source_expansion_content
        )
        source_expansion_plan_id = semantic_id(
            CANDIDATE_EXPANSION_PLAN_VERSION,
            source_expansion_decision,
        )
        source_inventory_receipt = source_expansion_content.get(
            "source_inventory_receipt"
        )
        if not isinstance(source_inventory_receipt, Mapping):
            raise CandidateExpansionSourceBindingError(
                "internal source expansion receipt projection is invalid"
            )
        return {
            **self._decision_header_mapping(
                source_expansion_plan_id=source_expansion_plan_id
            ),
            "source_expansion_artifact_receipt": {
                "artifact_id": semantic_id(
                    CANDIDATE_EXPANSION_ARTIFACT_VERSION,
                    source_expansion_content,
                ),
                "source_inventory_id": source_inventory_receipt[
                    "declared_inventory_id"
                ],
            },
            "units": [item._unchecked_to_mapping() for item in self.units],
        }

    def _decision_mapping_from_content(
        self,
        content: Mapping[str, object],
    ) -> dict[str, object]:
        units = content.get("units")
        if (
            not isinstance(units, list)
            or len(units) != len(self.units)
            or any(not isinstance(item, Mapping) for item in units)
        ):
            raise CandidateExpansionSourceBindingError(
                "internal binding-plan content projection is invalid"
            )
        return {
            "claim_boundary": content["claim_boundary"],
            "contract_version": content["contract_version"],
            "policy": content["policy"],
            "policy_id": content["policy_id"],
            "source_expansion_plan_receipt": content[
                "source_expansion_plan_receipt"
            ],
            "units": [
                unit._decision_mapping_from_content(raw)
                for unit, raw in zip(self.units, units, strict=True)
            ],
        }

    def _unchecked_to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        decision = self._decision_mapping_from_content(content)
        return {
            "artifact_id": semantic_id(
                CANDIDATE_EXPANSION_SOURCE_BINDING_ARTIFACT_VERSION,
                content,
            ),
            "plan_id": semantic_id(
                CANDIDATE_EXPANSION_SOURCE_BINDING_PLAN_VERSION,
                decision,
            ),
            **content,
        }

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_expansion_source_binding_plan(self)
        return self._unchecked_to_mapping()


@dataclass(frozen=True, slots=True)
class CandidateExpansionSourceBindingResult:
    """Public planning result; it deliberately does not imply source execution."""

    plan: CandidateExpansionSourceBindingPlan

    def __post_init__(self) -> None:
        if not isinstance(self.plan, CandidateExpansionSourceBindingPlan):
            raise CandidateExpansionSourceBindingError("binding result plan must be typed")

    @property
    def result_id(self) -> str:
        validate_candidate_expansion_source_binding_result(self)
        return semantic_id(
            CANDIDATE_EXPANSION_SOURCE_BINDING_RESULT_VERSION,
            self._content_mapping(),
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "acquisition_executed": False,
                "exact_cohort_source_intent_emitted": False,
                "network_requests": 0,
            },
            "contract_version": CANDIDATE_EXPANSION_SOURCE_BINDING_RESULT_VERSION,
            "source_binding_plan": self.plan._unchecked_to_mapping(),
        }

    def to_mapping(self) -> dict[str, object]:
        validate_candidate_expansion_source_binding_result(self)
        content = self._content_mapping()
        return _identified_mapping(
            CANDIDATE_EXPANSION_SOURCE_BINDING_RESULT_VERSION,
            "result_id",
            content,
        )


def _normalize_operator_bindings(
    source_plan: CandidateExpansionPlan,
    operator_store_bindings: Mapping[str, Path] | None,
) -> tuple[_OperatorStoreBinding, ...]:
    if operator_store_bindings is None:
        return ()
    if not isinstance(operator_store_bindings, Mapping):
        raise CandidateExpansionSourceBindingError("operator store bindings must be mapping")
    selected_players = {
        item.player_id
        for item in source_plan.ranked_units
        if item.selection_status == "selected"
    }
    normalized: list[_OperatorStoreBinding] = []
    for player_id, path in operator_store_bindings.items():
        player = _player(player_id, "operator store binding player")
        if player not in selected_players:
            raise CandidateExpansionSourceBindingError("operator binding is outside selected plan")
        normalized.append(_OperatorStoreBinding(player, path))
    normalized.sort(key=lambda item: item.player_id)
    if len({item.player_id for item in normalized}) != len(normalized):
        raise CandidateExpansionSourceBindingError("operator store bindings repeat player")
    return tuple(normalized)


@runtime_operation("binding_rebuild", "binding_rebuilds")
def _derive_candidate_expansion_source_binding_plan_from_validated_source(
    source_plan: CandidateExpansionPlan,
    *,
    policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path] | None,
) -> CandidateExpansionSourceBindingPlan:
    selected = tuple(
        sorted(
            (item for item in source_plan.ranked_units if item.selection_status == "selected"),
            key=lambda item: (item.player_id, item.month),
        )
    )
    if len(selected) > policy.bounds.max_units:
        raise CandidateExpansionSourceBindingError("selected expansion units exceed binding preflight")
    selected_keys = {(item.player_id, item.month) for item in selected}
    if any((item.player_id, item.month) not in selected_keys for item in policy.exact_bundle_selections):
        raise CandidateExpansionSourceBindingError("exact selection is outside selected expansion plan")
    bindings = _normalize_operator_bindings(source_plan, operator_store_bindings)
    by_player = {item.player_id: item for item in bindings}
    units = tuple(
        _unit_from_audit(item, policy=policy, binding=by_player.get(item.player_id))
        for item in selected
    )
    return CandidateExpansionSourceBindingPlan(
        source_plan=source_plan,
        policy=policy,
        units=units,
        _operator_store_bindings=bindings,
    )


def _build_candidate_expansion_source_binding_plan_from_validated_source(
    source_plan: CandidateExpansionPlan,
    *,
    policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    operator_store_bindings: Mapping[str, Path] | None = None,
) -> CandidateExpansionSourceBindingPlan:
    """Audit a fresh private expansion witness without replaying its inventory."""

    if not isinstance(source_plan, CandidateExpansionPlan):
        raise CandidateExpansionSourceBindingError("binding source plan must be typed")
    if not isinstance(policy, CandidateExpansionSourceBindingPolicy):
        raise CandidateExpansionSourceBindingError("binding policy must be typed")
    policy.__post_init__()
    return _derive_candidate_expansion_source_binding_plan_from_validated_source(
        source_plan,
        policy=policy,
        operator_store_bindings=operator_store_bindings,
    )


def _build_candidate_expansion_source_binding_plan(
    source_plan: CandidateExpansionPlan,
    *,
    policy: CandidateExpansionSourceBindingPolicy,
    operator_store_bindings: Mapping[str, Path] | None,
) -> CandidateExpansionSourceBindingPlan:
    if not isinstance(source_plan, CandidateExpansionPlan):
        raise CandidateExpansionSourceBindingError("binding source plan must be typed")
    if not isinstance(policy, CandidateExpansionSourceBindingPolicy):
        raise CandidateExpansionSourceBindingError("binding policy must be typed")
    policy.__post_init__()
    try:
        validate_candidate_expansion_plan(source_plan)
    except CandidateExpansionError as exc:
        raise CandidateExpansionSourceBindingError(
            "binding source plan failed complete replay"
        ) from exc
    return _derive_candidate_expansion_source_binding_plan_from_validated_source(
        source_plan,
        policy=policy,
        operator_store_bindings=operator_store_bindings,
    )


def build_candidate_expansion_source_binding_plan(
    source_plan: CandidateExpansionPlan,
    *,
    policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    operator_store_bindings: Mapping[str, Path] | None = None,
) -> CandidateExpansionSourceBindingPlan:
    """Audit selected player-months; performs read-only local inventory reads only."""

    try:
        return _build_candidate_expansion_source_binding_plan(
            source_plan,
            policy=policy,
            operator_store_bindings=operator_store_bindings,
        )
    except CandidateExpansionSourceBindingError:
        raise
    except Exception as exc:
        raise CandidateExpansionSourceBindingError(
            "candidate expansion source binding is structurally forged"
        ) from exc


@runtime_operation("validate", "validate_calls")
def validate_candidate_expansion_source_binding_plan(
    value: CandidateExpansionSourceBindingPlan,
) -> None:
    if not isinstance(value, CandidateExpansionSourceBindingPlan):
        raise CandidateExpansionSourceBindingError("binding plan must be typed")
    try:
        value.__post_init__()
        bindings = {item.player_id: item.path for item in value._operator_store_bindings}
        rebuilt = _build_candidate_expansion_source_binding_plan(
            value.source_plan,
            policy=value.policy,
            operator_store_bindings=bindings,
        )
        mapping = value._unchecked_to_mapping()
        if mapping != rebuilt._unchecked_to_mapping():
            raise CandidateExpansionSourceBindingError(
                "binding plan differs from complete source and local-store replay"
            )
        _validate_input_json_tree(mapping, bounds=value.policy.bounds)
        _validate_input_shape_bounds(mapping, bounds=value.policy.bounds)
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
        if len(raw) > value.policy.bounds.max_artifact_bytes:
            raise CandidateExpansionSourceBindingError("binding plan artifact exceeds byte bound")
    except CandidateExpansionSourceBindingError:
        raise
    except Exception as exc:
        raise CandidateExpansionSourceBindingError(
            "binding plan is structurally forged"
        ) from exc


def validate_candidate_expansion_source_binding_result(
    value: CandidateExpansionSourceBindingResult,
) -> None:
    if not isinstance(value, CandidateExpansionSourceBindingResult):
        raise CandidateExpansionSourceBindingError("binding result must be typed")
    try:
        value.__post_init__()
        validate_candidate_expansion_source_binding_plan(value.plan)
    except CandidateExpansionSourceBindingError:
        raise
    except Exception as exc:
        raise CandidateExpansionSourceBindingError(
            "binding result is structurally forged"
        ) from exc


def build_candidate_expansion_source_binding(
    source_plan: CandidateExpansionPlan,
    *,
    policy: CandidateExpansionSourceBindingPolicy = CandidateExpansionSourceBindingPolicy(),
    operator_store_bindings: Mapping[str, Path] | None = None,
) -> CandidateExpansionSourceBindingResult:
    return CandidateExpansionSourceBindingResult(
        build_candidate_expansion_source_binding_plan(
            source_plan,
            policy=policy,
            operator_store_bindings=operator_store_bindings,
        )
    )


@runtime_operation("render", "render_calls")
def render_candidate_expansion_source_binding_plan_bytes(
    value: CandidateExpansionSourceBindingPlan,
) -> bytes:
    validate_candidate_expansion_source_binding_plan(value)
    return (canonical_json(value._unchecked_to_mapping()) + "\n").encode("utf-8")


@dataclass(frozen=True, slots=True)
class _SourceBindingPlanWriteOutcome:
    """Immediate process-local write outcome; deliberately not serializable."""

    status: SourceBindingWriteStatus
    path: Path
    plan_artifact_id: str
    sha256: str
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.status, SourceBindingWriteStatus):
            raise CandidateExpansionSourceBindingError("binding write status must be typed")
        if (
            not isinstance(self.path, Path)
            or not self.path.is_absolute()
            or self.path != self.path.resolve(strict=False)
        ):
            raise CandidateExpansionSourceBindingError("binding write path must be canonical")
        _text(self.plan_artifact_id, "binding write artifact ID")
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise CandidateExpansionSourceBindingError("binding write sha256 is malformed")
        if (
            isinstance(self.byte_count, bool)
            or not isinstance(self.byte_count, int)
            or not 1 <= self.byte_count <= MAX_SOURCE_BINDING_BYTES
        ):
            raise CandidateExpansionSourceBindingError("binding write byte_count is invalid")


def _open_direct_parent(path: Path) -> int:
    if (
        not isinstance(path, Path)
        or not path.is_absolute()
        or path != path.resolve(strict=False)
    ):
        raise CandidateExpansionSourceBindingError(
            "binding publication path must be canonical"
        )
    try:
        expected = os.lstat(path.parent)
    except OSError as exc:
        raise CandidateExpansionSourceBindingError(
            "binding publication parent is unavailable"
        ) from exc
    if stat.S_ISLNK(expected.st_mode) or not stat.S_ISDIR(expected.st_mode):
        raise CandidateExpansionSourceBindingError(
            "binding publication parent must be a direct directory"
        )
    parts = path.parent.parts
    if not parts or parts[0] != os.sep:
        raise CandidateExpansionSourceBindingError(
            "binding publication parent must be absolute"
        )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    descriptor = os.open(os.sep, flags)
    try:
        for component in parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
        ):
            raise CandidateExpansionSourceBindingError(
                "binding publication parent was rebound while opening"
            )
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
        rebound_fd = _open_direct_parent(path)
    except (CandidateExpansionSourceBindingError, OSError):
        return False
    try:
        pinned_parent = os.fstat(parent_fd)
        rebound_parent = os.fstat(rebound_fd)
        if (pinned_parent.st_dev, pinned_parent.st_ino) != (
            rebound_parent.st_dev,
            rebound_parent.st_ino,
        ):
            return False
        path_metadata = os.lstat(path)
        parent_metadata = os.stat(name, dir_fd=rebound_fd, follow_symlinks=False)
    except OSError:
        return False
    finally:
        os.close(rebound_fd)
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
            raise CandidateExpansionSourceBindingError(
                "binding file must be direct mode 0600"
            )
        chunks = bytearray()
        while len(chunks) <= maximum:
            piece = os.read(descriptor, min(1024 * 1024, maximum + 1 - len(chunks)))
            if not piece:
                break
            chunks.extend(piece)
        if len(chunks) > maximum:
            raise CandidateExpansionSourceBindingError("binding file exceeds its bound")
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
            raise CandidateExpansionSourceBindingError(
                "binding file changed during direct read"
            )
        return bytes(chunks), after
    finally:
        os.close(descriptor)


def _read_direct_binding_json(
    path: Path,
    *,
    maximum: int,
    label: str,
) -> tuple[dict[str, object], bytes, int, os.stat_result]:
    parent_fd: int | None = None
    try:
        try:
            parent_fd = _open_direct_parent(path)
            raw, metadata = _read_direct_at(parent_fd, path, maximum)
        except OSError as exc:
            raise CandidateExpansionSourceBindingError(
                f"{label} cannot be opened directly"
            ) from exc
        if not raw:
            raise CandidateExpansionSourceBindingError(f"{label} must not be empty")
        try:
            parsed = json.loads(
                raw,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except CandidateExpansionSourceBindingError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise CandidateExpansionSourceBindingError(
                f"{label} is not strict JSON"
            ) from exc
        # Hard, trusted parser bounds apply before any user-supplied policy is
        # materialized or any local source store is inspected.
        _validate_input_json_tree(
            parsed,
            bounds=CandidateExpansionSourceBindingBounds(),
        )
        if not isinstance(parsed, dict):
            raise CandidateExpansionSourceBindingError(f"{label} root must be an object")
        return parsed, raw, parent_fd, metadata
    except Exception:
        if parent_fd is not None:
            os.close(parent_fd)
            parent_fd = None
        raise


def load_candidate_expansion_source_binding_policy(
    path: Path,
) -> CandidateExpansionSourceBindingPolicy:
    """Load one direct mode-0600, strict source-binding policy file."""

    parent_fd: int | None = None
    try:
        parsed, raw, parent_fd, metadata = _read_direct_binding_json(
            path,
            maximum=MAX_SOURCE_BINDING_POLICY_BYTES,
            label="binding policy",
        )
        policy = parse_candidate_expansion_source_binding_policy(parsed)
        if raw != render_candidate_expansion_source_binding_policy_bytes(policy):
            raise CandidateExpansionSourceBindingError(
                "binding policy bytes are not canonical with one trailing LF"
            )
        if parent_fd is None or not _binding_matches(path, parent_fd, path.name, metadata):
            raise CandidateExpansionSourceBindingError(
                "binding policy lost its final pathname binding"
            )
        return policy
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def load_candidate_expansion_operator_store_bindings(
    path: Path,
) -> dict[str, Path]:
    """Load a local-only, direct mode-0600 player-to-store binding map.

    This input has no semantic identity and is never retained in public
    mappings.  Each resolved path is checked immediately as a direct regular
    store file; later plan replay checks it again before emitting claims.
    """

    parent_fd: int | None = None
    try:
        parsed, raw, parent_fd, metadata = _read_direct_binding_json(
            path,
            maximum=MAX_SOURCE_BINDING_OPERATOR_BINDINGS_BYTES,
            label="operator store bindings",
        )
        if len(parsed) > MAX_SOURCE_BINDING_UNITS:
            raise CandidateExpansionSourceBindingError(
                "operator store bindings exceed their unit bound"
            )
        normalized: list[_OperatorStoreBinding] = []
        for player_id, raw_path in parsed.items():
            player = _player(player_id, "operator store binding player")
            if not isinstance(raw_path, str):
                raise CandidateExpansionSourceBindingError(
                    "operator store binding path must be text"
                )
            candidate = Path(raw_path)
            if (
                not candidate.is_absolute()
                or candidate != candidate.resolve(strict=False)
            ):
                raise CandidateExpansionSourceBindingError(
                    "operator store binding path must be absolute and canonical"
                )
            normalized.append(_OperatorStoreBinding(player, candidate))
        normalized.sort(key=lambda item: item.player_id)
        if len({item.player_id for item in normalized}) != len(normalized):
            raise CandidateExpansionSourceBindingError(
                "operator store bindings repeat player"
            )
        canonical_bindings = {
            item.player_id: str(item.path) for item in normalized
        }
        if raw != (canonical_json(canonical_bindings) + "\n").encode("utf-8"):
            raise CandidateExpansionSourceBindingError(
                "operator store binding bytes are not canonical with one trailing LF"
            )
        if parent_fd is None or not _binding_matches(path, parent_fd, path.name, metadata):
            raise CandidateExpansionSourceBindingError(
                "operator store bindings lost its final pathname binding"
            )
        return {item.player_id: item.path for item in normalized}
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def validate_candidate_expansion_source_binding_plan_file_receipt(
    path: Path,
    *,
    expected_sha256: str,
    expected_byte_count: int,
    maximum: int = MAX_SOURCE_BINDING_BYTES,
) -> bytes:
    """Revalidate bytes/path binding only; it does not imply plan semantics."""

    if not isinstance(path, Path):
        raise CandidateExpansionSourceBindingError("binding receipt path must be typed")
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise CandidateExpansionSourceBindingError("binding receipt sha256 is malformed")
    if (
        isinstance(expected_byte_count, bool)
        or not isinstance(expected_byte_count, int)
        or isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or not 1 <= expected_byte_count <= maximum <= MAX_SOURCE_BINDING_BYTES
    ):
        raise CandidateExpansionSourceBindingError("binding receipt bounds are invalid")
    parent_fd: int | None = None
    try:
        parent_fd = _open_direct_parent(path)
        raw, metadata = _read_direct_at(parent_fd, path, maximum)
        if len(raw) != expected_byte_count or hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise CandidateExpansionSourceBindingError(
                "binding publication differs from its file receipt"
            )
        if not _binding_matches(path, parent_fd, path.name, metadata):
            raise CandidateExpansionSourceBindingError(
                "binding receipt lost its final pathname binding"
            )
        return raw
    except CandidateExpansionSourceBindingError:
        raise
    except OSError as exc:
        raise CandidateExpansionSourceBindingError(
            "binding receipt path is not a verified direct file"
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


def _revalidate_final_exact_binding(
    parent_fd: int,
    path: Path,
    *,
    expected_raw: bytes,
    initial_metadata: os.stat_result,
    maximum: int,
) -> os.stat_result:
    """Refresh mutable metadata after replay while retaining inode identity."""

    final_raw, final_metadata = _read_direct_at(parent_fd, path, maximum)
    if final_raw != expected_raw:
        raise CandidateExpansionSourceBindingError(
            "binding publication has conflicting bytes"
        )
    if (final_metadata.st_dev, final_metadata.st_ino) != (
        initial_metadata.st_dev,
        initial_metadata.st_ino,
    ):
        raise CandidateExpansionSourceBindingError(
            "binding publication replaced its verified inode"
        )
    if not _binding_matches(path, parent_fd, path.name, final_metadata):
        raise CandidateExpansionSourceBindingError(
            "binding publication lost its final pathname binding"
        )
    return final_metadata


def write_candidate_expansion_source_binding_plan(
    path: Path,
    value: CandidateExpansionSourceBindingPlan,
) -> _SourceBindingPlanWriteOutcome:
    """Crash-safely create or exactly reuse one direct mode-0600 binding plan."""

    raw = render_candidate_expansion_source_binding_plan_bytes(value)
    digest = hashlib.sha256(raw).hexdigest()
    try:
        parent_fd = _open_direct_parent(path)
    except OSError as exc:
        raise CandidateExpansionSourceBindingError(
            "binding publication parent is unavailable"
        ) from exc
    stage_name: str | None = None
    stage_metadata: os.stat_result | None = None
    published_owned_metadata: os.stat_result | None = None
    try:
        try:
            existing, existing_metadata = _read_direct_at(
                parent_fd, path, value.policy.bounds.max_artifact_bytes
            )
        except FileNotFoundError:
            existing = None
            existing_metadata = None
        if existing is not None:
            if existing != raw:
                raise CandidateExpansionSourceBindingError(
                    "binding publication path has conflicting bytes"
                )
            validate_candidate_expansion_source_binding_plan_bytes(existing, replayed=value)
            if existing_metadata is None:
                raise CandidateExpansionSourceBindingError(
                    "binding exact reuse lost its initial inode receipt"
                )
            _revalidate_final_exact_binding(
                parent_fd,
                path,
                expected_raw=raw,
                initial_metadata=existing_metadata,
                maximum=value.policy.bounds.max_artifact_bytes,
            )
            return _SourceBindingPlanWriteOutcome(
                status=SourceBindingWriteStatus.REUSED,
                path=path,
                plan_artifact_id=value._unchecked_artifact_id,
                sha256=digest,
                byte_count=len(raw),
            )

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
        else:
            raise CandidateExpansionSourceBindingError(
                "unable to allocate binding staging name"
            )
        try:
            try:
                stage_metadata = os.fstat(descriptor)
            except OSError:
                stage_metadata = os.stat(
                    stage_name, dir_fd=parent_fd, follow_symlinks=False
                )
                raise
            if (
                not stat.S_ISREG(stage_metadata.st_mode)
                or stat.S_IMODE(stage_metadata.st_mode) != 0o600
                or stage_metadata.st_size != 0
            ):
                raise CandidateExpansionSourceBindingError(
                    "binding staging inode is invalid"
                )
            view = memoryview(raw)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, view[offset:])
                if written <= 0:
                    raise CandidateExpansionSourceBindingError(
                        "binding staging write made no progress"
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
                raise CandidateExpansionSourceBindingError(
                    "binding staging inode is invalid"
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
        if stage_name is None or stage_metadata is None:
            raise CandidateExpansionSourceBindingError("binding staging state was lost")
        _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        stage_name = None
        os.fsync(parent_fd)
        published, published_metadata = _read_direct_at(
            parent_fd, path, value.policy.bounds.max_artifact_bytes
        )
        if published != raw:
            raise CandidateExpansionSourceBindingError(
                "binding publication has conflicting bytes"
            )
        validate_candidate_expansion_source_binding_plan_bytes(published, replayed=value)
        _revalidate_final_exact_binding(
            parent_fd,
            path,
            expected_raw=raw,
            initial_metadata=published_metadata,
            maximum=value.policy.bounds.max_artifact_bytes,
        )
        result = _SourceBindingPlanWriteOutcome(
            status=(
                SourceBindingWriteStatus.CREATED
                if created
                else SourceBindingWriteStatus.REUSED
            ),
            path=path,
            plan_artifact_id=value._unchecked_artifact_id,
            sha256=digest,
            byte_count=len(raw),
        )
        published_owned_metadata = None
        return result
    except CandidateExpansionSourceBindingError:
        raise
    except OSError as exc:
        raise CandidateExpansionSourceBindingError("binding publication failed") from exc
    finally:
        if stage_name is not None and stage_metadata is not None:
            _unlink_if_inode(parent_fd, stage_name, stage_metadata)
        if published_owned_metadata is not None:
            _unlink_if_inode(parent_fd, path.name, published_owned_metadata)
            os.fsync(parent_fd)
        os.close(parent_fd)


def _admit_replay_bounds(
    replayed: CandidateExpansionSourceBindingPlan,
) -> CandidateExpansionSourceBindingBounds:
    """Admit only the typed, non-I/O policy/bounds shell for raw preflight."""

    if not isinstance(replayed, CandidateExpansionSourceBindingPlan):
        raise CandidateExpansionSourceBindingError("binding source replay must be a typed plan")
    try:
        policy = replayed.policy
        if not isinstance(policy, CandidateExpansionSourceBindingPolicy):
            raise CandidateExpansionSourceBindingError(
                "binding replay policy must be typed"
            )
        policy.__post_init__()
        if not isinstance(policy.bounds, CandidateExpansionSourceBindingBounds):
            raise CandidateExpansionSourceBindingError(
                "binding replay bounds must be typed"
            )
        policy.bounds.__post_init__()
        return policy.bounds
    except CandidateExpansionSourceBindingError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise CandidateExpansionSourceBindingError(
            "binding replay bounds are structurally forged"
        ) from exc


def _validate_input_json_tree(
    value: object,
    *,
    bounds: CandidateExpansionSourceBindingBounds,
    depth: int = 0,
) -> None:
    if depth > bounds.max_json_depth:
        raise CandidateExpansionSourceBindingError("binding plan JSON exceeds depth bound")
    if value is None or type(value) in {bool, int}:
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > bounds.max_text_bytes or "\x00" in value:
            raise CandidateExpansionSourceBindingError(
                "binding plan JSON text exceeds policy bound"
            )
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CandidateExpansionSourceBindingError(
                "binding plan JSON contains non-finite number"
            )
        return
    if isinstance(value, dict):
        if len(value) > bounds.max_collection_items:
            raise CandidateExpansionSourceBindingError(
                "binding plan JSON mapping exceeds policy bound"
            )
        for key, item in value.items():
            if (
                not isinstance(key, str)
                or not key
                or len(key.encode("utf-8")) > min(256, bounds.max_text_bytes)
                or "\x00" in key
            ):
                raise CandidateExpansionSourceBindingError(
                    "binding plan JSON key exceeds policy bound"
                )
            _validate_input_json_tree(item, bounds=bounds, depth=depth + 1)
        return
    if isinstance(value, list):
        if len(value) > bounds.max_collection_items:
            raise CandidateExpansionSourceBindingError(
                "binding plan JSON collection exceeds policy bound"
            )
        for item in value:
            _validate_input_json_tree(item, bounds=bounds, depth=depth + 1)
        return
    raise CandidateExpansionSourceBindingError(
        "binding plan JSON contains an unsupported value"
    )


def _validate_input_shape_bounds(
    parsed: dict[str, object],
    *,
    bounds: CandidateExpansionSourceBindingBounds,
) -> None:
    units = parsed.get("units")
    if isinstance(units, list):
        if len(units) > bounds.max_units:
            raise CandidateExpansionSourceBindingError(
                "binding plan units exceed replayed policy bound"
            )
        for unit in units:
            if isinstance(unit, dict):
                bundles = unit.get("candidate_bundles")
                if (
                    isinstance(bundles, list)
                    and len(bundles) > bounds.max_candidate_bundles_per_unit
                ):
                    raise CandidateExpansionSourceBindingError(
                        "binding plan candidate bundles exceed replayed policy bound"
                    )
    policy = parsed.get("policy")
    if isinstance(policy, dict):
        selections = policy.get("exact_bundle_selections")
        if isinstance(selections, list) and len(selections) > bounds.max_units:
            raise CandidateExpansionSourceBindingError(
                "binding plan selections exceed replayed policy bound"
            )


@runtime_operation("validate", "validate_calls")
def validate_candidate_expansion_source_binding_plan_bytes(
    raw: bytes, *, replayed: CandidateExpansionSourceBindingPlan
) -> CandidateExpansionSourceBindingPlan:
    bounds = _admit_replay_bounds(replayed)
    if type(raw) is not bytes or not 1 <= len(raw) <= bounds.max_artifact_bytes:
        raise CandidateExpansionSourceBindingError("binding plan bytes exceed policy bound")
    if not raw.endswith(b"\n"):
        raise CandidateExpansionSourceBindingError("binding plan bytes require one trailing LF")

    def reject_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise CandidateExpansionSourceBindingError(
                    f"duplicate JSON key is forbidden: {key}"
                )
            result[key] = item
        return result

    def reject_constant(value: str) -> object:
        raise CandidateExpansionSourceBindingError(
            f"non-finite JSON value is forbidden: {value}"
        )

    try:
        parsed = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=reject_pairs,
            parse_constant=reject_constant,
        )
    except CandidateExpansionSourceBindingError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CandidateExpansionSourceBindingError("binding plan bytes are not strict JSON") from exc
    _validate_input_json_tree(parsed, bounds=bounds)
    if not isinstance(parsed, dict):
        raise CandidateExpansionSourceBindingError("binding plan root must be an object")
    _validate_input_shape_bounds(parsed, bounds=bounds)

    # Only a bounded, strict raw artifact earns the expensive source/store
    # replay and canonical byte comparison.
    expected = render_candidate_expansion_source_binding_plan_bytes(replayed)
    if raw != expected:
        raise CandidateExpansionSourceBindingError("binding plan bytes differ from source replay")
    return replayed


def build_exact_cohort_source_intent(
    value: CandidateExpansionSourceBindingPlan,
    *,
    operator_store_bindings: Mapping[str, Path],
) -> CohortSourceIntent:
    """Convert only fully selected/replayed bundles to an exact resolver intent.

    This function intentionally rejects every unresolved unit and never creates
    a ``live_latest_months`` intent for a historical player-month.
    """

    validate_candidate_expansion_source_binding_plan(value)
    rebuilt = build_candidate_expansion_source_binding_plan(
        value.source_plan,
        policy=value.policy,
        operator_store_bindings=operator_store_bindings,
    )
    if rebuilt._unchecked_to_mapping() != value._unchecked_to_mapping():
        raise CandidateExpansionSourceBindingError(
            "operator stores do not replay the retained binding audit"
        )
    if any(item.local_resolution_status != "exact_bundle_selected" for item in rebuilt.units):
        raise CandidateExpansionSourceBindingError(
            "every selected player-month needs one replayed exact bundle"
        )
    grouped: dict[str, list[str]] = {}
    for item in rebuilt.units:
        assert item.selected_bundle_id is not None
        grouped.setdefault(item.player_id, []).append(item.selected_bundle_id)
    players = tuple(
        CohortSourcePlayerIntent(
            username=player_id,
            store_locator=str(operator_store_bindings[player_id]),
            bundle_ids=tuple(sorted(bundle_ids)),
        )
        for player_id, bundle_ids in sorted(grouped.items())
    )
    return CohortSourceIntent(players)
