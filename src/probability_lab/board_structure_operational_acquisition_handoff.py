"""Portable dry-run acquisition handoff for BoardStructure expansion units.

The operational expansion planner selects exact Chess.com player-months that
could establish baselines for *future* targets.  This module turns that fixed
selection into a serial JSON-then-PGN request schedule for a Linux worker.  It
does not bind local paths, contact Chess.com, write checkpoints, select a
source revision, run analysis, or repair historical availability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Final

from probability_lab.board_structure_operational_expansion import (
    BoardStructureOperationalExpansionPlan,
    BoardStructureOperationalExpansionPolicy,
    DEFAULT_OPERATIONAL_EXPANSION_POLICY,
    OperationalExpansionUnit,
    build_board_structure_operational_expansion_from_file,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import ChessComRequest
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text


OPERATIONAL_ACQUISITION_HANDOFF_POLICY_VERSION: Final = (
    "chess-board-structure-operational-acquisition-handoff-policy-v1"
)
OPERATIONAL_ACQUISITION_HANDOFF_REQUEST_VERSION: Final = (
    "chess-board-structure-operational-acquisition-handoff-request-v1"
)
OPERATIONAL_ACQUISITION_HANDOFF_UNIT_VERSION: Final = (
    "chess-board-structure-operational-acquisition-handoff-unit-v1"
)
OPERATIONAL_ACQUISITION_HANDOFF_VERSION: Final = (
    "chess-board-structure-operational-acquisition-handoff-v1"
)
OPERATIONAL_ACQUISITION_CHECKPOINT_KEY_VERSION: Final = (
    "chess-board-structure-operational-acquisition-checkpoint-key-v1"
)
OPERATIONAL_SOURCE_STORE_BINDING_KEY_VERSION: Final = (
    "chess-board-structure-operational-source-store-binding-key-v1"
)

_MONTH_RE = re.compile(r"^[0-9]{4}-(0[1-9]|1[0-2])$")
_SELECTION_STATUSES = frozenset({"selected", "not-selected-cap"})


class BoardStructureOperationalAcquisitionHandoffError(DomainValidationError):
    """The dry-run handoff or its source expansion plan is inconsistent."""


def _exact_text(value: object, label: str, *, maximum: int = 4096) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > maximum
    ):
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} is invalid"
        )
    return value


def _exact_int(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} is invalid"
        )
    return value


def _canonical_text_tuple(
    value: object,
    label: str,
    *,
    allow_empty: bool = False,
    maximum: int = 10_000,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} is invalid"
        )
    normalized = tuple(_exact_text(item, label) for item in value)
    if normalized != tuple(sorted(set(normalized))):
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} is not canonical"
        )
    if not allow_empty and not normalized:
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} must be nonempty"
        )
    return normalized


def _month_parts(value: object, label: str) -> tuple[str, int, int]:
    month = _exact_text(value, label, maximum=7)
    if _MONTH_RE.fullmatch(month) is None:
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} must be YYYY-MM"
        )
    return month, int(month[:4]), int(month[5:])


def _canonical_player(value: object, label: str) -> str:
    player = _exact_text(value, label, maximum=128)
    try:
        canonical = ChessComRequest.archives(player).canonical_username
    except (DomainValidationError, TypeError) as exc:
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} is not a Chess.com handle"
        ) from exc
    if player != canonical:
        raise BoardStructureOperationalAcquisitionHandoffError(
            f"{label} is not canonical"
        )
    return player


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionHandoffPolicy:
    maximum_unit_count: int = 32
    request_formats: tuple[str, ...] = ("json", "pgn")
    requests_per_unit: int = 2
    request_order: str = "selected-rank-order-json-then-pgn-serial-v1"
    execution_mode: str = "dry-run-only-v1"
    contract_version: str = OPERATIONAL_ACQUISITION_HANDOFF_POLICY_VERSION

    def __post_init__(self) -> None:
        _exact_int(self.maximum_unit_count, "maximum unit count", 1, 32)
        if type(self.request_formats) is not tuple or self.request_formats != (
            "json",
            "pgn",
        ):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "request formats must be exact JSON then PGN"
            )
        if type(self.requests_per_unit) is not int or self.requests_per_unit != 2:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "requests per unit must remain two"
            )
        for value, expected, label in (
            (
                self.request_order,
                "selected-rank-order-json-then-pgn-serial-v1",
                "request order",
            ),
            (self.execution_mode, "dry-run-only-v1", "execution mode"),
            (
                self.contract_version,
                OPERATIONAL_ACQUISITION_HANDOFF_POLICY_VERSION,
                "policy version",
            ),
        ):
            if type(value) is not str or value != expected:
                raise BoardStructureOperationalAcquisitionHandoffError(
                    f"{label} is unsupported"
                )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "execution_mode": self.execution_mode,
            "maximum_unit_count": self.maximum_unit_count,
            "request_formats": list(self.request_formats),
            "request_order": self.request_order,
            "requests_per_unit": self.requests_per_unit,
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_OPERATIONAL_ACQUISITION_HANDOFF_POLICY: Final = (
    BoardStructureOperationalAcquisitionHandoffPolicy()
)


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionRequest:
    global_sequence: int
    unit_sequence: int
    format_sequence: int
    player_id: str
    month: str
    response_kind: str
    request_id: str
    canonical_url: str
    accept: str
    execution_status: str = "dry-run-not-executed"
    contract_version: str = OPERATIONAL_ACQUISITION_HANDOFF_REQUEST_VERSION

    def __post_init__(self) -> None:
        _exact_int(self.unit_sequence, "request unit sequence", 1, 32)
        _exact_int(self.format_sequence, "request format sequence", 1, 2)
        _exact_int(self.global_sequence, "request global sequence", 1, 64)
        if self.global_sequence != (self.unit_sequence - 1) * 2 + self.format_sequence:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "request sequence is not serial"
            )
        player = _canonical_player(self.player_id, "request player ID")
        month, year, month_number = _month_parts(self.month, "request month")
        expected = (
            ChessComRequest.month_json(player, year, month_number)
            if self.format_sequence == 1
            else ChessComRequest.month_pgn(player, year, month_number)
        )
        for value, expected_value, label in (
            (self.response_kind, expected.kind.value, "response kind"),
            (self.request_id, expected.request_id, "request ID"),
            (self.canonical_url, expected.canonical_url, "canonical URL"),
            (self.accept, expected.accept, "request accept"),
            (self.month, month, "request month"),
            (self.execution_status, "dry-run-not-executed", "execution status"),
            (
                self.contract_version,
                OPERATIONAL_ACQUISITION_HANDOFF_REQUEST_VERSION,
                "request version",
            ),
        ):
            if type(value) is not str or value != expected_value:
                raise BoardStructureOperationalAcquisitionHandoffError(
                    f"{label} differs from the fixed request"
                )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "accept": self.accept,
            "canonical_url": self.canonical_url,
            "contract_version": self.contract_version,
            "execution_status": self.execution_status,
            "format_sequence": self.format_sequence,
            "global_sequence": self.global_sequence,
            "month": self.month,
            "player_id": self.player_id,
            "request_id": self.request_id,
            "response_kind": self.response_kind,
            "unit_sequence": self.unit_sequence,
        }

    @property
    def handoff_request_id(self) -> str:
        self.__post_init__()
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "handoff_request_id": self.handoff_request_id,
            **self._content_mapping(),
        }


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionUnit:
    unit_sequence: int
    source_unit: OperationalExpansionUnit
    requests: tuple[BoardStructureOperationalAcquisitionRequest, ...]
    checkpoint_key: str
    store_binding_key: str
    store_binding_status: str = "operator-binding-required"
    checkpoint_status: str = "not-started"
    source_revision_status: str = "exact-bundle-selection-required"
    projected_archive_yield: str = "unknown-not-estimated"
    future_target_eligibility_status: str = (
        "unknown-until-exact-retrieval-and-analysis-completion"
    )
    contract_version: str = OPERATIONAL_ACQUISITION_HANDOFF_UNIT_VERSION

    def __post_init__(self) -> None:
        _exact_int(self.unit_sequence, "handoff unit sequence", 1, 32)
        if type(self.source_unit) is not OperationalExpansionUnit:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "source expansion unit type is invalid"
            )
        _validate_source_unit(self.source_unit)
        if self.source_unit.selection_status != "selected":
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff unit was not selected"
            )
        if type(self.requests) is not tuple or len(self.requests) != 2:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff unit requires two requests"
            )
        for request in self.requests:
            if type(request) is not BoardStructureOperationalAcquisitionRequest:
                raise BoardStructureOperationalAcquisitionHandoffError(
                    "handoff request type is invalid"
                )
            request.__post_init__()
        if tuple(item.format_sequence for item in self.requests) != (1, 2):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff requests are not JSON then PGN"
            )
        if any(
            request.unit_sequence != self.unit_sequence
            or request.player_id != self.source_unit.player_id
            or request.month != self.source_unit.month
            for request in self.requests
        ):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff requests belong to another unit"
            )
        _exact_text(self.checkpoint_key, "checkpoint key")
        _exact_text(self.store_binding_key, "store binding key")
        for value, expected, label in (
            (
                self.store_binding_status,
                "operator-binding-required",
                "store binding status",
            ),
            (self.checkpoint_status, "not-started", "checkpoint status"),
            (
                self.source_revision_status,
                "exact-bundle-selection-required",
                "source revision status",
            ),
            (
                self.projected_archive_yield,
                "unknown-not-estimated",
                "archive yield",
            ),
            (
                self.future_target_eligibility_status,
                "unknown-until-exact-retrieval-and-analysis-completion",
                "future target eligibility",
            ),
            (
                self.contract_version,
                OPERATIONAL_ACQUISITION_HANDOFF_UNIT_VERSION,
                "handoff unit version",
            ),
        ):
            if type(value) is not str or value != expected:
                raise BoardStructureOperationalAcquisitionHandoffError(
                    f"{label} is unsupported"
                )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "checkpoint_key": self.checkpoint_key,
            "checkpoint_status": self.checkpoint_status,
            "contract_version": self.contract_version,
            "future_target_clock_requirement": (
                "strictly-after-exact-bundle-retrieval-and-analysis-completion-v1"
            ),
            "future_target_eligibility_status": (
                self.future_target_eligibility_status
            ),
            "projected_archive_yield": self.projected_archive_yield,
            "requests": [item.to_mapping() for item in self.requests],
            "source_revision_status": self.source_revision_status,
            "source_unit": self.source_unit.to_mapping(),
            "store_binding_key": self.store_binding_key,
            "store_binding_status": self.store_binding_status,
            "unit_sequence": self.unit_sequence,
        }

    @property
    def handoff_unit_id(self) -> str:
        self.__post_init__()
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"handoff_unit_id": self.handoff_unit_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionCoverage:
    selected_player_month_count: int
    scheduled_request_count: int
    unbound_store_count: int
    not_started_checkpoint_count: int
    selected_deficit_player_game_opportunity_count: int
    selected_known_overlap_game_opportunity_count: int
    supporting_lineage_receipt_count: int
    supporting_bundle_receipt_count: int
    historical_operational_repair_count: int

    def __post_init__(self) -> None:
        for value, label, maximum in (
            (self.selected_player_month_count, "selected unit count", 32),
            (self.scheduled_request_count, "scheduled request count", 64),
            (self.unbound_store_count, "unbound store count", 32),
            (self.not_started_checkpoint_count, "checkpoint count", 32),
            (
                self.selected_deficit_player_game_opportunity_count,
                "deficit opportunity count",
                100_000,
            ),
            (
                self.selected_known_overlap_game_opportunity_count,
                "overlap opportunity count",
                100_000,
            ),
            (
                self.supporting_lineage_receipt_count,
                "supporting lineage count",
                100_000,
            ),
            (
                self.supporting_bundle_receipt_count,
                "supporting bundle count",
                10_000,
            ),
        ):
            _exact_int(value, label, 0, maximum)
        if (
            type(self.historical_operational_repair_count) is not int
            or self.historical_operational_repair_count != 0
        ):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "historical operational repair count must remain zero"
            )

    def to_mapping(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "historical_operational_repair_count": (
                self.historical_operational_repair_count
            ),
            "not_started_checkpoint_count": self.not_started_checkpoint_count,
            "scheduled_request_count": self.scheduled_request_count,
            "selected_deficit_player_game_opportunity_count": (
                self.selected_deficit_player_game_opportunity_count
            ),
            "selected_known_overlap_game_opportunity_count": (
                self.selected_known_overlap_game_opportunity_count
            ),
            "selected_player_month_count": self.selected_player_month_count,
            "supporting_bundle_receipt_count": self.supporting_bundle_receipt_count,
            "supporting_lineage_receipt_count": self.supporting_lineage_receipt_count,
            "unbound_store_count": self.unbound_store_count,
        }


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalAcquisitionHandoff:
    policy: BoardStructureOperationalAcquisitionHandoffPolicy
    source_expansion_plan_id: str
    source_plan_v2_id: str
    units: tuple[BoardStructureOperationalAcquisitionUnit, ...]
    coverage: BoardStructureOperationalAcquisitionCoverage
    contract_version: str = OPERATIONAL_ACQUISITION_HANDOFF_VERSION

    def __post_init__(self) -> None:
        if type(self.policy) is not BoardStructureOperationalAcquisitionHandoffPolicy:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff policy type is invalid"
            )
        self.policy.__post_init__()
        _exact_text(self.source_expansion_plan_id, "source expansion plan ID")
        _exact_text(self.source_plan_v2_id, "source plan V2 ID")
        if (
            type(self.units) is not tuple
            or not 1 <= len(self.units) <= self.policy.maximum_unit_count
        ):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff units exceed their bound"
            )
        for unit in self.units:
            if type(unit) is not BoardStructureOperationalAcquisitionUnit:
                raise BoardStructureOperationalAcquisitionHandoffError(
                    "handoff unit type is invalid"
                )
            unit.__post_init__()
            expected_checkpoint_key = semantic_id(
                OPERATIONAL_ACQUISITION_CHECKPOINT_KEY_VERSION,
                {
                    "source_expansion_plan_id": self.source_expansion_plan_id,
                    "source_unit_id": unit.source_unit.unit_id,
                },
            )
            expected_store_binding_key = semantic_id(
                OPERATIONAL_SOURCE_STORE_BINDING_KEY_VERSION,
                {"player_id": unit.source_unit.player_id},
            )
            if (
                unit.checkpoint_key != expected_checkpoint_key
                or unit.store_binding_key != expected_store_binding_key
            ):
                raise BoardStructureOperationalAcquisitionHandoffError(
                    "handoff unit keys differ from their source authority"
                )
        if tuple(item.unit_sequence for item in self.units) != tuple(
            range(1, len(self.units) + 1)
        ):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff unit sequence is not contiguous"
            )
        keys = tuple((item.source_unit.player_id, item.source_unit.month) for item in self.units)
        if len(keys) != len(set(keys)):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff repeats a player-month"
            )
        ranks = tuple(item.source_unit.rank for item in self.units)
        if ranks != tuple(sorted(ranks)):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff units are not in source rank order"
            )
        global_sequences = tuple(
            request.global_sequence for unit in self.units for request in unit.requests
        )
        if global_sequences != tuple(range(1, len(self.units) * 2 + 1)):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff request sequence is not contiguous"
            )
        if type(self.coverage) is not BoardStructureOperationalAcquisitionCoverage:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff coverage type is invalid"
            )
        self.coverage.__post_init__()
        expected = _coverage(self.units)
        if self.coverage != expected:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff coverage does not conserve its units"
            )
        if type(self.contract_version) is not str or self.contract_version != (
            OPERATIONAL_ACQUISITION_HANDOFF_VERSION
        ):
            raise BoardStructureOperationalAcquisitionHandoffError(
                "handoff version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "acquisition_or_analysis_executed": False,
                "archive_yield_or_bundle_revision_confirmed": False,
                "checkpoint_or_source_store_created": False,
                "effective_sample_size_model_probability_or_score": False,
                "engine_network_or_source_write_authorized": False,
                "future_target_cutoff_invented": False,
                "handoff_id_or_mapping_authenticates_source_replay": False,
                "historical_operational_repair_possible": False,
                "linux_store_or_checkpoint_path_bound": False,
                "outcome_opening_rating_engine_or_feature_values_used": False,
                "real_person_or_fide_identity_inferred": False,
            },
            "contract_version": self.contract_version,
            "coverage": self.coverage.to_mapping(),
            "execution_target": (
                "linux-worker-after-explicit-binding-and-authorization-v1"
            ),
            "policy": self.policy.to_mapping(),
            "source_expansion_plan_id": self.source_expansion_plan_id,
            "source_plan_v2_id": self.source_plan_v2_id,
            "units": [item.to_mapping() for item in self.units],
        }

    @property
    def handoff_id(self) -> str:
        self.__post_init__()
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"handoff_id": self.handoff_id, **self._content_mapping()}


def _validate_source_unit(unit: OperationalExpansionUnit) -> None:
    _exact_int(unit.rank, "source unit rank", 1, 10_000)
    _canonical_player(unit.player_id, "source unit player ID")
    _month_parts(unit.month, "source unit month")
    if type(unit.selection_status) is not str or unit.selection_status not in (
        _SELECTION_STATUSES
    ):
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source unit selection status is invalid"
        )
    for value, label in (
        (unit.target_structural_player_game_ids, "target structural IDs"),
        (unit.known_overlap_source_game_ids, "known overlap game IDs"),
        (unit.known_opponent_ids, "known opponent IDs"),
        (unit.known_unordered_pair_ids, "known unordered pair IDs"),
        (unit.supporting_lineage_receipt_ids, "supporting lineage IDs"),
        (unit.supporting_bundle_receipt_ids, "supporting bundle IDs"),
    ):
        _canonical_text_tuple(value, label)
    target_count = len(unit.target_structural_player_game_ids)
    for value, label in (
        (unit.player_not_seen_target_count, "not-seen target count"),
        (unit.no_operational_history_target_count, "no-history target count"),
        (
            unit.incomplete_operational_window_target_count,
            "incomplete-window target count",
        ),
    ):
        _exact_int(value, label, 0, target_count)
    try:
        utc_text(unit.earliest_target_event_start_utc)
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source unit earliest target clock is invalid"
        ) from exc


def _validate_expansion_plan(plan: BoardStructureOperationalExpansionPlan) -> None:
    if type(plan) is not BoardStructureOperationalExpansionPlan:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion plan type is invalid"
        )
    if type(plan.policy) is not BoardStructureOperationalExpansionPolicy:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion policy type is invalid"
        )
    plan.policy.__post_init__()
    _exact_text(plan.source_plan_v2_id, "source plan V2 ID")
    if type(plan.ranked_units) is not tuple or not plan.ranked_units:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion units are invalid"
        )
    for unit in plan.ranked_units:
        if type(unit) is not OperationalExpansionUnit:
            raise BoardStructureOperationalAcquisitionHandoffError(
                "source expansion unit type is invalid"
            )
        _validate_source_unit(unit)
    if tuple(item.rank for item in plan.ranked_units) != tuple(
        range(1, len(plan.ranked_units) + 1)
    ):
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion ranks are not contiguous"
        )
    selected = tuple(
        item for item in plan.ranked_units if item.selection_status == "selected"
    )
    if not selected or plan.ranked_units[: len(selected)] != selected:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion selection is not a prefix"
        )
    if len(selected) != plan.coverage.selected_player_month_count:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion selected count is inconsistent"
        )
    keys = tuple((item.player_id, item.month) for item in plan.ranked_units)
    if len(keys) != len(set(keys)):
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion repeats a player-month"
        )
    frozen_keys = {(item.player_id, item.month) for item in plan.frozen_baselines}
    if frozen_keys & set(keys):
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion includes an already-frozen player-month"
        )
    selected_structural_ids = {
        item_id
        for unit in selected
        for item_id in unit.target_structural_player_game_ids
    }
    selected_game_ids = {
        item_id
        for unit in selected
        for item_id in unit.known_overlap_source_game_ids
    }
    if (
        len(selected_structural_ids)
        != plan.coverage.selected_deficit_player_game_opportunity_count
        or len(selected_game_ids)
        != plan.coverage.selected_known_overlap_game_opportunity_count
        or plan.coverage.historical_operational_repair_count != 0
    ):
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source expansion opportunity coverage is inconsistent"
        )


def _request(
    unit_sequence: int,
    source_unit: OperationalExpansionUnit,
    format_sequence: int,
) -> BoardStructureOperationalAcquisitionRequest:
    _, year, month_number = _month_parts(source_unit.month, "source unit month")
    contract = (
        ChessComRequest.month_json(source_unit.player_id, year, month_number)
        if format_sequence == 1
        else ChessComRequest.month_pgn(source_unit.player_id, year, month_number)
    )
    return BoardStructureOperationalAcquisitionRequest(
        global_sequence=(unit_sequence - 1) * 2 + format_sequence,
        unit_sequence=unit_sequence,
        format_sequence=format_sequence,
        player_id=source_unit.player_id,
        month=source_unit.month,
        response_kind=contract.kind.value,
        request_id=contract.request_id,
        canonical_url=contract.canonical_url,
        accept=contract.accept,
    )


def _coverage(
    units: tuple[BoardStructureOperationalAcquisitionUnit, ...],
) -> BoardStructureOperationalAcquisitionCoverage:
    structural_ids = {
        item_id
        for unit in units
        for item_id in unit.source_unit.target_structural_player_game_ids
    }
    game_ids = {
        item_id
        for unit in units
        for item_id in unit.source_unit.known_overlap_source_game_ids
    }
    lineages = {
        item_id
        for unit in units
        for item_id in unit.source_unit.supporting_lineage_receipt_ids
    }
    bundles = {
        item_id
        for unit in units
        for item_id in unit.source_unit.supporting_bundle_receipt_ids
    }
    return BoardStructureOperationalAcquisitionCoverage(
        selected_player_month_count=len(units),
        scheduled_request_count=sum(len(item.requests) for item in units),
        unbound_store_count=sum(
            item.store_binding_status == "operator-binding-required" for item in units
        ),
        not_started_checkpoint_count=sum(
            item.checkpoint_status == "not-started" for item in units
        ),
        selected_deficit_player_game_opportunity_count=len(structural_ids),
        selected_known_overlap_game_opportunity_count=len(game_ids),
        supporting_lineage_receipt_count=len(lineages),
        supporting_bundle_receipt_count=len(bundles),
        historical_operational_repair_count=0,
    )


def plan_board_structure_operational_acquisition_handoff(
    source_expansion_plan: BoardStructureOperationalExpansionPlan,
    *,
    policy: BoardStructureOperationalAcquisitionHandoffPolicy = (
        DEFAULT_OPERATIONAL_ACQUISITION_HANDOFF_POLICY
    ),
) -> BoardStructureOperationalAcquisitionHandoff:
    """Create a portable zero-I/O request schedule from the fixed selection."""

    if type(policy) is not BoardStructureOperationalAcquisitionHandoffPolicy:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "handoff policy type is invalid"
        )
    policy.__post_init__()
    _validate_expansion_plan(source_expansion_plan)
    selected = tuple(
        item
        for item in source_expansion_plan.ranked_units
        if item.selection_status == "selected"
    )
    if len(selected) > policy.maximum_unit_count:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "selected expansion units exceed the handoff bound"
        )
    source_expansion_plan_id = source_expansion_plan.plan_id
    units = []
    for unit_sequence, source_unit in enumerate(selected, start=1):
        checkpoint_key = semantic_id(
            OPERATIONAL_ACQUISITION_CHECKPOINT_KEY_VERSION,
            {
                "source_expansion_plan_id": source_expansion_plan_id,
                "source_unit_id": source_unit.unit_id,
            },
        )
        store_binding_key = semantic_id(
            OPERATIONAL_SOURCE_STORE_BINDING_KEY_VERSION,
            {"player_id": source_unit.player_id},
        )
        units.append(
            BoardStructureOperationalAcquisitionUnit(
                unit_sequence=unit_sequence,
                source_unit=source_unit,
                requests=(
                    _request(unit_sequence, source_unit, 1),
                    _request(unit_sequence, source_unit, 2),
                ),
                checkpoint_key=checkpoint_key,
                store_binding_key=store_binding_key,
            )
        )
    result_units = tuple(units)
    return BoardStructureOperationalAcquisitionHandoff(
        policy=policy,
        source_expansion_plan_id=source_expansion_plan_id,
        source_plan_v2_id=source_expansion_plan.source_plan_v2_id,
        units=result_units,
        coverage=_coverage(result_units),
    )


def build_board_structure_operational_acquisition_handoff_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    expansion_policy: BoardStructureOperationalExpansionPolicy = (
        DEFAULT_OPERATIONAL_EXPANSION_POLICY
    ),
    policy: BoardStructureOperationalAcquisitionHandoffPolicy = (
        DEFAULT_OPERATIONAL_ACQUISITION_HANDOFF_POLICY
    ),
) -> BoardStructureOperationalAcquisitionHandoff:
    """Replay once, rebuild the expansion plan, and return a dry-run handoff."""

    if not isinstance(manifest_path, Path) or not manifest_path.is_absolute():
        raise BoardStructureOperationalAcquisitionHandoffError(
            "manifest path must be explicit and absolute"
        )
    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "source plan must be an exact V2 plan"
        )
    if type(expansion_policy) is not BoardStructureOperationalExpansionPolicy:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "expansion policy type is invalid"
        )
    try:
        expansion_plan = build_board_structure_operational_expansion_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=expansion_policy,
        )
        return plan_board_structure_operational_acquisition_handoff(
            expansion_plan,
            policy=policy,
        )
    except BoardStructureOperationalAcquisitionHandoffError:
        raise
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "operational acquisition handoff build failed"
        ) from exc


def render_board_structure_operational_acquisition_handoff_for_display(
    value: BoardStructureOperationalAcquisitionHandoff,
) -> str:
    if type(value) is not BoardStructureOperationalAcquisitionHandoff:
        raise BoardStructureOperationalAcquisitionHandoffError(
            "handoff value is invalid"
        )
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BoardStructureOperationalAcquisitionCoverage",
    "BoardStructureOperationalAcquisitionHandoff",
    "BoardStructureOperationalAcquisitionHandoffError",
    "BoardStructureOperationalAcquisitionHandoffPolicy",
    "BoardStructureOperationalAcquisitionRequest",
    "BoardStructureOperationalAcquisitionUnit",
    "DEFAULT_OPERATIONAL_ACQUISITION_HANDOFF_POLICY",
    "OPERATIONAL_ACQUISITION_HANDOFF_POLICY_VERSION",
    "OPERATIONAL_ACQUISITION_HANDOFF_REQUEST_VERSION",
    "OPERATIONAL_ACQUISITION_HANDOFF_UNIT_VERSION",
    "OPERATIONAL_ACQUISITION_HANDOFF_VERSION",
    "build_board_structure_operational_acquisition_handoff_from_file",
    "plan_board_structure_operational_acquisition_handoff",
    "render_board_structure_operational_acquisition_handoff_for_display",
]
