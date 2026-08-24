"""Pure descriptive projections over authenticated board-structure rows.

This module deliberately performs no source replay and exposes no renderer or
byte validator.  Its immutable DTOs and semantic identifiers are structural:
they make an in-memory projection reproducible, but they do not establish a
replay-backed public claim, history eligibility, feature qualification, style,
quality, prediction, or causality.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Final

from probability_lab import board_structure_exposure as board
from probability_lab.canonical import semantic_id
from probability_lab.domain import DomainValidationError, require_utc, utc_text
from probability_lab.pregame_ratings import chesscom_normalized_control_id


METRIC_DEFINITION_VERSION: Final = (
    "chess-board-structure-descriptive-metric-definition-v1"
)
METRIC_REGISTRY_VERSION: Final = (
    "chess-board-structure-descriptive-metric-registry-v1"
)
MEASUREMENT_VERSION: Final = "chess-board-structure-descriptive-measurement-v1"
PLAYER_GAME_VECTOR_VERSION: Final = (
    "chess-board-structure-descriptive-player-game-vector-v1"
)

PPM: Final = 1_000_000
MAX_TEXT_BYTES: Final = 1_024
MAX_IDENTIFIER_BYTES: Final = 256
MAX_MEASUREMENTS: Final = 39
MAX_DENOMINATOR: Final = board.MAX_PLAYER_DECISIONS
MAX_ABSOLUTE_MATERIAL_DELTA: Final = 103

MEASUREMENT_STATUSES: Final = ("observed", "not_applicable")
NOT_APPLICABLE_REASON: Final = "no_player_decisions_in_phase"
HISTORY_ELIGIBILITY_STATUS: Final = "not_evaluated"
HISTORY_ELIGIBILITY_REASON: Final = "target_game_and_forecast_clock_not_supplied"

_SHA_RE: Final = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")


class BoardStructureDescriptiveObservationsError(DomainValidationError):
    """A descriptive definition, measurement, or vector is invalid."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureDescriptiveObservationsError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\x00" in value
        or "\r" in value
        or "\n" in value
    ):
        raise BoardStructureDescriptiveObservationsError(
            f"{label} is not bounded canonical text"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BoardStructureDescriptiveObservationsError(
            f"{label} is not bounded canonical text"
        ) from exc
    if len(encoded) > maximum:
        raise BoardStructureDescriptiveObservationsError(
            f"{label} is not bounded canonical text"
        )
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=MAX_IDENTIFIER_BYTES)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureDescriptiveObservationsError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureDescriptiveObservationsError(f"{label} is malformed")
    return text


def _utc(value: object, label: str) -> datetime:
    if type(value) is not datetime:
        raise BoardStructureDescriptiveObservationsError(
            f"{label} must be exact datetime"
        )
    try:
        return require_utc(value, label)
    except DomainValidationError as exc:
        raise BoardStructureDescriptiveObservationsError(str(exc)) from exc


def _validate_exact(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureDescriptiveObservationsError(
            f"{label} must be exact {expected.__name__}"
        )
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureDescriptiveObservationsError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveObservationsError(
            f"{label} is structurally invalid"
        ) from exc
    return value


def _ratio_ppm(numerator: int, denominator: int) -> int:
    if denominator <= 0 or not 0 <= numerator <= denominator:
        raise BoardStructureDescriptiveObservationsError(
            "proportion numerator and denominator are invalid"
        )
    return (numerator * PPM + denominator // 2) // denominator


def _signed_mean_ppm(numerator: int, denominator: int) -> int:
    """Round a signed rational to integer ppm, with ties away from zero."""

    if denominator <= 0:
        raise BoardStructureDescriptiveObservationsError(
            "signed mean denominator must be positive"
        )
    magnitude = (abs(numerator) * PPM + denominator // 2) // denominator
    return -magnitude if numerator < 0 else magnitude


@dataclass(frozen=True, slots=True)
class _MetricSpec:
    metric_code: str
    source_receipt_kind: str
    source_metric_code: str
    phase: str
    category: str
    value_semantics: str
    opportunity_unit: str
    numerator_rule: str
    denominator_rule: str


def _build_metric_specs() -> tuple[_MetricSpec, ...]:
    specs: list[_MetricSpec] = []
    for source_metric_code in board.BINARY_METRIC_CODES:
        for phase in board.PHASE_CELLS:
            specs.append(
                _MetricSpec(
                    metric_code=f"binary.{source_metric_code}.{phase}.share",
                    source_receipt_kind="binary_decision_exposure",
                    source_metric_code=source_metric_code,
                    phase=phase,
                    category="present",
                    value_semantics="proportion_ppm",
                    opportunity_unit="focal_player_recorded_decision_start_position",
                    numerator_rule="upstream_exposed_count",
                    denominator_rule="upstream_opportunity_count",
                )
            )
    for state in board.MATERIAL_STATES:
        for phase in board.PHASE_CELLS:
            specs.append(
                _MetricSpec(
                    metric_code=f"material_relation.{state}.{phase}.share",
                    source_receipt_kind="material_decision_exposure",
                    source_metric_code=board.MATERIAL_METRIC_CODE,
                    phase=phase,
                    category=state,
                    value_semantics="proportion_ppm",
                    opportunity_unit="focal_player_recorded_decision_start_position",
                    numerator_rule=f"upstream_{state}_count",
                    denominator_rule="upstream_decision_count",
                )
            )
    for phase in board.PHASE_CELLS:
        specs.append(
            _MetricSpec(
                metric_code=f"material_delta_mean.{phase}",
                source_receipt_kind="material_decision_exposure",
                source_metric_code=board.MATERIAL_METRIC_CODE,
                phase=phase,
                category="signed_mean",
                value_semantics="signed_mean_material_points_ppm",
                opportunity_unit="focal_player_recorded_decision_start_position",
                numerator_rule="upstream_signed_delta_sum",
                denominator_rule="upstream_decision_count",
            )
        )
    for category in ("any", "kingside", "queenside"):
        specs.append(
            _MetricSpec(
                metric_code=f"focal_castling.{category}",
                source_receipt_kind="castling_completion_event",
                source_metric_code=board.CASTLING_METRIC_CODE,
                phase="all",
                category=category,
                value_semantics="proportion_ppm",
                opportunity_unit="complete_player_game",
                numerator_rule=f"focal_castling_{category}_indicator",
                denominator_rule="one_complete_player_game",
            )
        )
    output = tuple(specs)
    if len(output) != MAX_MEASUREMENTS or len({item.metric_code for item in output}) != len(output):
        raise RuntimeError("descriptive metric specification is not exactly 39 unique cells")
    return output


_METRIC_SPECS: Final = _build_metric_specs()
_METRIC_SPEC_BY_CODE: Final = {item.metric_code: item for item in _METRIC_SPECS}


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveMetricDefinitionV1:
    metric_code: str
    source_receipt_kind: str
    source_metric_code: str
    phase: str
    category: str
    value_semantics: str
    opportunity_unit: str
    numerator_rule: str
    denominator_rule: str
    maturity_status: str = "raw_descriptive"
    quality_orientation: str = "none"
    predictive_feature_eligible: bool = False
    uses_game_outcome: bool = False
    contract_version: str = METRIC_DEFINITION_VERSION

    def __post_init__(self) -> None:
        for value, label in (
            (self.metric_code, "descriptive metric code"),
            (self.source_receipt_kind, "source receipt kind"),
            (self.source_metric_code, "source metric code"),
            (self.phase, "descriptive phase"),
            (self.category, "descriptive category"),
            (self.value_semantics, "value semantics"),
            (self.opportunity_unit, "opportunity unit"),
            (self.numerator_rule, "numerator rule"),
            (self.denominator_rule, "denominator rule"),
        ):
            _text(value, label)
        expected = _METRIC_SPEC_BY_CODE.get(self.metric_code)
        if expected is None or (
            self.source_receipt_kind,
            self.source_metric_code,
            self.phase,
            self.category,
            self.value_semantics,
            self.opportunity_unit,
            self.numerator_rule,
            self.denominator_rule,
        ) != (
            expected.source_receipt_kind,
            expected.source_metric_code,
            expected.phase,
            expected.category,
            expected.value_semantics,
            expected.opportunity_unit,
            expected.numerator_rule,
            expected.denominator_rule,
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive metric definition differs from the frozen registry"
            )
        if (
            type(self.maturity_status) is not str
            or self.maturity_status != "raw_descriptive"
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive metric maturity must be raw_descriptive"
            )
        if (
            type(self.quality_orientation) is not str
            or self.quality_orientation != "none"
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive metric quality orientation must be none"
            )
        if type(self.predictive_feature_eligible) is not bool or self.predictive_feature_eligible:
            raise BoardStructureDescriptiveObservationsError(
                "raw descriptive metrics are not predictive features"
            )
        if type(self.uses_game_outcome) is not bool or self.uses_game_outcome:
            raise BoardStructureDescriptiveObservationsError(
                "raw descriptive metrics cannot use game outcomes"
            )
        if type(self.contract_version) is not str or self.contract_version != METRIC_DEFINITION_VERSION:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive metric definition version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "category": self.category,
            "contract_version": self.contract_version,
            "denominator_rule": self.denominator_rule,
            "maturity_status": self.maturity_status,
            "metric_code": self.metric_code,
            "numerator_rule": self.numerator_rule,
            "opportunity_unit": self.opportunity_unit,
            "phase": self.phase,
            "predictive_feature_eligible": self.predictive_feature_eligible,
            "quality_orientation": self.quality_orientation,
            "source_metric_code": self.source_metric_code,
            "source_receipt_kind": self.source_receipt_kind,
            "uses_game_outcome": self.uses_game_outcome,
            "value_semantics": self.value_semantics,
        }

    @property
    def definition_id(self) -> str:
        _validate_exact(
            self,
            BoardStructureDescriptiveMetricDefinitionV1,
            "descriptive metric definition",
        )
        return semantic_id(METRIC_DEFINITION_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_exact(
            self,
            BoardStructureDescriptiveMetricDefinitionV1,
            "descriptive metric definition",
        )
        return {"definition_id": self.definition_id, **self._content_mapping()}


def _definition(spec: _MetricSpec) -> BoardStructureDescriptiveMetricDefinitionV1:
    return BoardStructureDescriptiveMetricDefinitionV1(
        metric_code=spec.metric_code,
        source_receipt_kind=spec.source_receipt_kind,
        source_metric_code=spec.source_metric_code,
        phase=spec.phase,
        category=spec.category,
        value_semantics=spec.value_semantics,
        opportunity_unit=spec.opportunity_unit,
        numerator_rule=spec.numerator_rule,
        denominator_rule=spec.denominator_rule,
    )


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveMetricRegistryV1:
    definitions: tuple[BoardStructureDescriptiveMetricDefinitionV1, ...]
    contract_version: str = METRIC_REGISTRY_VERSION

    def __post_init__(self) -> None:
        if type(self.definitions) is not tuple or len(self.definitions) != MAX_MEASUREMENTS:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive registry must contain exactly 39 definitions"
            )
        for definition in self.definitions:
            _validate_exact(
                definition,
                BoardStructureDescriptiveMetricDefinitionV1,
                "descriptive metric definition",
            )
        if tuple(item.metric_code for item in self.definitions) != tuple(
            item.metric_code for item in _METRIC_SPECS
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive registry is not in frozen canonical order"
            )
        if type(self.contract_version) is not str or self.contract_version != METRIC_REGISTRY_VERSION:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive metric registry version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "definitions": [item.to_mapping() for item in self.definitions],
        }

    @property
    def registry_id(self) -> str:
        _validate_exact(
            self,
            BoardStructureDescriptiveMetricRegistryV1,
            "descriptive metric registry",
        )
        return semantic_id(METRIC_REGISTRY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_exact(
            self,
            BoardStructureDescriptiveMetricRegistryV1,
            "descriptive metric registry",
        )
        return {"registry_id": self.registry_id, **self._content_mapping()}


DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1: Final = (
    BoardStructureDescriptiveMetricRegistryV1(
        definitions=tuple(_definition(spec) for spec in _METRIC_SPECS)
    )
)
_DEFINITION_BY_CODE: Final = {
    item.metric_code: item
    for item in DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
}


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveMeasurementV1:
    metric_code: str
    definition_id: str
    upstream_receipt_id: str
    status: str
    reason_code: str | None
    numerator: int | None
    denominator: int
    value_ppm: int | None
    contract_version: str = MEASUREMENT_VERSION

    def __post_init__(self) -> None:
        _text(self.metric_code, "measurement metric code")
        definition = _DEFINITION_BY_CODE.get(self.metric_code)
        if definition is None:
            raise BoardStructureDescriptiveObservationsError(
                "measurement metric is not in the frozen registry"
            )
        _identifier(
            self.definition_id,
            "measurement definition ID",
            prefix=METRIC_DEFINITION_VERSION,
        )
        if self.definition_id != definition.definition_id:
            raise BoardStructureDescriptiveObservationsError(
                "measurement definition ID differs from its metric"
            )
        receipt_prefix = {
            "binary_decision_exposure": board.BINARY_EXPOSURE_VERSION,
            "material_decision_exposure": board.MATERIAL_EXPOSURE_VERSION,
            "castling_completion_event": board.CASTLING_EVENT_VERSION,
        }[definition.source_receipt_kind]
        _identifier(
            self.upstream_receipt_id,
            "upstream board receipt ID",
            prefix=receipt_prefix,
        )
        if type(self.status) is not str or self.status not in MEASUREMENT_STATUSES:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive measurement status is unsupported"
            )
        if self.reason_code is not None:
            _text(self.reason_code, "measurement reason code")
        denominator = _integer(
            self.denominator,
            "measurement denominator",
            minimum=0,
            maximum=MAX_DENOMINATOR,
        )
        if self.status == "not_applicable":
            if (
                definition.opportunity_unit == "complete_player_game"
                or self.reason_code != NOT_APPLICABLE_REASON
                or denominator != 0
                or self.numerator is not None
                or self.value_ppm is not None
            ):
                raise BoardStructureDescriptiveObservationsError(
                    "not-applicable descriptive measurement is malformed"
                )
        else:
            if self.reason_code is not None or denominator < 1:
                raise BoardStructureDescriptiveObservationsError(
                    "observed descriptive measurement is malformed"
                )
            if definition.opportunity_unit == "complete_player_game" and denominator != 1:
                raise BoardStructureDescriptiveObservationsError(
                    "complete-game descriptive denominator must equal one"
                )
            if definition.value_semantics == "proportion_ppm":
                numerator = _integer(
                    self.numerator,
                    "measurement numerator",
                    minimum=0,
                    maximum=denominator,
                )
                expected_value = _ratio_ppm(numerator, denominator)
            else:
                numerator = _integer(
                    self.numerator,
                    "signed measurement numerator",
                    minimum=-MAX_ABSOLUTE_MATERIAL_DELTA * denominator,
                    maximum=MAX_ABSOLUTE_MATERIAL_DELTA * denominator,
                )
                expected_value = _signed_mean_ppm(numerator, denominator)
            if type(self.value_ppm) is not int or self.value_ppm != expected_value:
                raise BoardStructureDescriptiveObservationsError(
                    "descriptive measurement ppm is not the exact integer projection"
                )
        if type(self.contract_version) is not str or self.contract_version != MEASUREMENT_VERSION:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive measurement version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "definition_id": self.definition_id,
            "denominator": self.denominator,
            "metric_code": self.metric_code,
            "numerator": self.numerator,
            "reason_code": self.reason_code,
            "status": self.status,
            "upstream_receipt_id": self.upstream_receipt_id,
            "value_ppm": self.value_ppm,
        }

    @property
    def measurement_id(self) -> str:
        _validate_exact(
            self,
            BoardStructureDescriptiveMeasurementV1,
            "descriptive measurement",
        )
        return semantic_id(MEASUREMENT_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_exact(
            self,
            BoardStructureDescriptiveMeasurementV1,
            "descriptive measurement",
        )
        return {"measurement_id": self.measurement_id, **self._content_mapping()}


def _zero_if_missing(value: int | None) -> int:
    return 0 if value is None else value


def _validate_measurement_conservation(
    measurements: tuple[BoardStructureDescriptiveMeasurementV1, ...],
) -> None:
    """Recheck the cross-cell arithmetic carried by the structural vector."""

    by_code = {item.metric_code: item for item in measurements}
    binary_receipt_ids: list[str] = []
    for source_metric_code in board.BINARY_METRIC_CODES:
        cells = {
            phase: by_code[f"binary.{source_metric_code}.{phase}.share"]
            for phase in board.PHASE_CELLS
        }
        binary_receipt_ids.extend(
            cells[phase].upstream_receipt_id for phase in board.PHASE_CELLS
        )
        if cells["all"].denominator != sum(
            cells[phase].denominator for phase in board.PHASE_CELLS[1:]
        ) or _zero_if_missing(cells["all"].numerator) != sum(
            _zero_if_missing(cells[phase].numerator)
            for phase in board.PHASE_CELLS[1:]
        ):
            raise BoardStructureDescriptiveObservationsError(
                "binary descriptive phase cells do not conserve all"
            )
    if len(set(binary_receipt_ids)) != len(binary_receipt_ids):
        raise BoardStructureDescriptiveObservationsError(
            "binary descriptive cells alias upstream receipts"
        )

    for phase in board.PHASE_CELLS:
        material_reference = by_code[f"material_delta_mean.{phase}"]
        binary_phase_cells = tuple(
            by_code[f"binary.{source_metric_code}.{phase}.share"]
            for source_metric_code in board.BINARY_METRIC_CODES
        )
        if any(
            item.denominator != material_reference.denominator
            or item.status != material_reference.status
            or item.reason_code != material_reference.reason_code
            for item in binary_phase_cells
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive phase opportunity universes disagree"
            )

    material_cells: dict[
        str, dict[str, BoardStructureDescriptiveMeasurementV1]
    ] = {}
    for phase in board.PHASE_CELLS:
        state_cells = {
            state: by_code[f"material_relation.{state}.{phase}.share"]
            for state in board.MATERIAL_STATES
        }
        mean = by_code[f"material_delta_mean.{phase}"]
        material_cells[phase] = state_cells
        first = state_cells[board.MATERIAL_STATES[0]]
        if any(
            item.denominator != first.denominator
            or item.status != first.status
            or item.reason_code != first.reason_code
            or item.upstream_receipt_id != first.upstream_receipt_id
            for item in (*state_cells.values(), mean)
        ) or mean.denominator != first.denominator:
            raise BoardStructureDescriptiveObservationsError(
                "material descriptive cells disagree within a phase"
            )
        if first.denominator > 0 and sum(
            _zero_if_missing(item.numerator) for item in state_cells.values()
        ) != first.denominator:
            raise BoardStructureDescriptiveObservationsError(
                "material descriptive states do not conserve phase decisions"
            )
        if first.denominator > 0:
            ahead = _zero_if_missing(state_cells["ahead"].numerator)
            behind = _zero_if_missing(state_cells["behind"].numerator)
            signed_sum = mean.numerator
            if (
                signed_sum is None
                or signed_sum < ahead - MAX_ABSOLUTE_MATERIAL_DELTA * behind
                or signed_sum > MAX_ABSOLUTE_MATERIAL_DELTA * ahead - behind
            ):
                raise BoardStructureDescriptiveObservationsError(
                    "signed material sum is impossible for its state counts"
                )

    if len(
        {
            by_code[f"material_delta_mean.{phase}"].upstream_receipt_id
            for phase in board.PHASE_CELLS
        }
    ) != len(board.PHASE_CELLS):
        raise BoardStructureDescriptiveObservationsError(
            "material descriptive phases alias upstream receipts"
        )

    all_reference = by_code["material_delta_mean.all"]
    if all_reference.status != "observed" or all_reference.denominator < 1:
        raise BoardStructureDescriptiveObservationsError(
            "whole-game descriptive decision opportunity is missing"
        )

    all_states = material_cells["all"]
    for state in board.MATERIAL_STATES:
        if all_states[state].denominator != sum(
            material_cells[phase][state].denominator
            for phase in board.PHASE_CELLS[1:]
        ) or _zero_if_missing(all_states[state].numerator) != sum(
            _zero_if_missing(material_cells[phase][state].numerator)
            for phase in board.PHASE_CELLS[1:]
        ):
            raise BoardStructureDescriptiveObservationsError(
                "material descriptive phase states do not conserve all"
            )
    all_mean = by_code["material_delta_mean.all"]
    if all_mean.denominator != sum(
        by_code[f"material_delta_mean.{phase}"].denominator
        for phase in board.PHASE_CELLS[1:]
    ) or _zero_if_missing(all_mean.numerator) != sum(
        _zero_if_missing(by_code[f"material_delta_mean.{phase}"].numerator)
        for phase in board.PHASE_CELLS[1:]
    ):
        raise BoardStructureDescriptiveObservationsError(
            "signed material descriptive phases do not conserve all"
        )

    castling = {
        category: by_code[f"focal_castling.{category}"]
        for category in ("any", "kingside", "queenside")
    }
    if (
        len({item.upstream_receipt_id for item in castling.values()}) != 1
        or castling["any"].numerator
        != _zero_if_missing(castling["kingside"].numerator)
        + _zero_if_missing(castling["queenside"].numerator)
    ):
        raise BoardStructureDescriptiveObservationsError(
            "focal castling descriptive indicators are inconsistent"
        )


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptivePlayerGameVectorV1:
    metric_registry_id: str
    structural_player_game_id: str
    source_game_id: str
    player_id: str
    opponent_id: str
    player_color: str
    player_manifest_tracked: bool
    opponent_manifest_tracked: bool
    unordered_pair_id: str
    utc_day: str
    normalized_control_id: str
    event_start_utc: datetime
    retrospective_available_after_utc: datetime
    source_available_at_utc: datetime
    history_eligibility_status: str
    history_eligibility_reason_code: str
    measurements: tuple[BoardStructureDescriptiveMeasurementV1, ...]
    contract_version: str = PLAYER_GAME_VECTOR_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.metric_registry_id,
            "descriptive registry ID",
            prefix=METRIC_REGISTRY_VERSION,
        )
        if self.metric_registry_id != DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id:
            raise BoardStructureDescriptiveObservationsError(
                "player-game vector does not use the frozen descriptive registry"
            )
        _identifier(
            self.structural_player_game_id,
            "upstream structural player-game ID",
            prefix=board.PLAYER_GAME_BOARD_STRUCTURE_VERSION,
        )
        for value, label in (
            (self.source_game_id, "source game ID"),
            (self.player_id, "player ID"),
            (self.opponent_id, "opponent ID"),
            (self.normalized_control_id, "normalized control ID"),
        ):
            _identifier(value, label)
        if (
            self.player_id == self.opponent_id
            or type(self.player_color) is not str
            or self.player_color not in {"white", "black"}
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive player-game orientation is invalid"
            )
        if (
            type(self.player_manifest_tracked) is not bool
            or type(self.opponent_manifest_tracked) is not bool
            or not (self.player_manifest_tracked or self.opponent_manifest_tracked)
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive manifest tracking flags are invalid"
            )
        _identifier(
            self.unordered_pair_id,
            "unordered pair ID",
            prefix="chess-unordered-player-pair-v1",
        )
        expected_pair_id = semantic_id(
            "chess-unordered-player-pair-v1",
            {"players": sorted((self.player_id, self.opponent_id))},
        )
        if self.unordered_pair_id != expected_pair_id:
            raise BoardStructureDescriptiveObservationsError(
                "unordered pair ID differs from player orientation"
            )
        if type(self.utc_day) is not str:
            raise BoardStructureDescriptiveObservationsError("UTC day is malformed")
        try:
            parsed_day = datetime.strptime(self.utc_day, "%Y-%m-%d").date()
        except (TypeError, ValueError):
            raise BoardStructureDescriptiveObservationsError("UTC day is malformed") from None
        event_start = _utc(self.event_start_utc, "descriptive event start")
        retrospective = _utc(
            self.retrospective_available_after_utc,
            "descriptive retrospective availability",
        )
        source_available = _utc(
            self.source_available_at_utc,
            "descriptive source availability",
        )
        if (
            self.utc_day != event_start.date().isoformat()
            or parsed_day != event_start.date()
            or retrospective <= event_start
            or source_available < retrospective
        ):
            raise BoardStructureDescriptiveObservationsError(
                "descriptive player-game clocks are inconsistent"
            )
        expected_control = chesscom_normalized_control_id(
            time_class="blitz", time_control="180"
        )
        if self.normalized_control_id != expected_control:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive vector differs from exact rated 3+0 control"
            )
        if (
            type(self.history_eligibility_status) is not str
            or self.history_eligibility_status != HISTORY_ELIGIBILITY_STATUS
        ):
            raise BoardStructureDescriptiveObservationsError(
                "history eligibility must remain not_evaluated"
            )
        if (
            type(self.history_eligibility_reason_code) is not str
            or self.history_eligibility_reason_code != HISTORY_ELIGIBILITY_REASON
        ):
            raise BoardStructureDescriptiveObservationsError(
                "history eligibility uses an unsupported reason"
            )
        if type(self.measurements) is not tuple or len(self.measurements) != MAX_MEASUREMENTS:
            raise BoardStructureDescriptiveObservationsError(
                "player-game vector must contain exactly 39 measurements"
            )
        for measurement in self.measurements:
            _validate_exact(
                measurement,
                BoardStructureDescriptiveMeasurementV1,
                "descriptive measurement",
            )
        if tuple(item.metric_code for item in self.measurements) != tuple(
            item.metric_code
            for item in DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions
        ):
            raise BoardStructureDescriptiveObservationsError(
                "player-game measurements are not in registry order"
            )
        if len({item.measurement_id for item in self.measurements}) != len(self.measurements):
            raise BoardStructureDescriptiveObservationsError(
                "player-game measurements are not unique"
            )
        _validate_measurement_conservation(self.measurements)
        if type(self.contract_version) is not str or self.contract_version != PLAYER_GAME_VECTOR_VERSION:
            raise BoardStructureDescriptiveObservationsError(
                "descriptive player-game vector version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "event_start_utc": utc_text(self.event_start_utc),
            "history_eligibility_reason_code": self.history_eligibility_reason_code,
            "history_eligibility_status": self.history_eligibility_status,
            "measurements": [item.to_mapping() for item in self.measurements],
            "metric_registry_id": self.metric_registry_id,
            "normalized_control_id": self.normalized_control_id,
            "opponent_id": self.opponent_id,
            "opponent_manifest_tracked": self.opponent_manifest_tracked,
            "player_color": self.player_color,
            "player_id": self.player_id,
            "player_manifest_tracked": self.player_manifest_tracked,
            "retrospective_available_after_utc": utc_text(
                self.retrospective_available_after_utc
            ),
            "source_available_at_utc": utc_text(self.source_available_at_utc),
            "source_game_id": self.source_game_id,
            "structural_player_game_id": self.structural_player_game_id,
            "unordered_pair_id": self.unordered_pair_id,
            "utc_day": self.utc_day,
        }

    @property
    def vector_id(self) -> str:
        _validate_exact(
            self,
            BoardStructureDescriptivePlayerGameVectorV1,
            "descriptive player-game vector",
        )
        return semantic_id(PLAYER_GAME_VECTOR_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_exact(
            self,
            BoardStructureDescriptivePlayerGameVectorV1,
            "descriptive player-game vector",
        )
        return {"vector_id": self.vector_id, **self._content_mapping()}


def _measurement(
    metric_code: str,
    upstream_receipt_id: str,
    *,
    numerator: int | None,
    denominator: int,
    reason_code: str | None,
) -> BoardStructureDescriptiveMeasurementV1:
    definition = _DEFINITION_BY_CODE[metric_code]
    if denominator == 0:
        status = "not_applicable"
        value_ppm = None
        numerator = None
        reason_code = NOT_APPLICABLE_REASON
    else:
        status = "observed"
        reason_code = None
        if numerator is None:
            raise BoardStructureDescriptiveObservationsError(
                "observed projection is missing a numerator"
            )
        value_ppm = (
            _signed_mean_ppm(numerator, denominator)
            if definition.value_semantics == "signed_mean_material_points_ppm"
            else _ratio_ppm(numerator, denominator)
        )
    return BoardStructureDescriptiveMeasurementV1(
        metric_code=metric_code,
        definition_id=definition.definition_id,
        upstream_receipt_id=upstream_receipt_id,
        status=status,
        reason_code=reason_code,
        numerator=numerator,
        denominator=denominator,
        value_ppm=value_ppm,
    )


def project_board_structure_player_game_descriptive_v1(
    player_game: board.PlayerGameBoardStructureEvidence,
) -> BoardStructureDescriptivePlayerGameVectorV1:
    """Project one exact structural row into 39 raw descriptive measurements.

    Construction validates the complete upstream row but does not replay its
    sources.  The result therefore remains a structural in-memory projection.
    """

    if type(player_game) is not board.PlayerGameBoardStructureEvidence:
        raise BoardStructureDescriptiveObservationsError(
            "player_game must be exact PlayerGameBoardStructureEvidence"
        )
    try:
        player_game.__post_init__()
        structural_player_game_id = player_game._structural_id
    except board.BoardStructureExposureError as exc:
        raise BoardStructureDescriptiveObservationsError(
            "upstream player-game board structure is invalid"
        ) from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveObservationsError(
            "upstream player-game board structure is structurally invalid"
        ) from exc

    measurements: list[BoardStructureDescriptiveMeasurementV1] = []
    binary_by_cell = {
        (receipt.metric_code, receipt.phase): receipt
        for receipt in player_game.binary_exposures
    }
    for source_metric_code in board.BINARY_METRIC_CODES:
        for phase in board.PHASE_CELLS:
            receipt = binary_by_cell[(source_metric_code, phase)]
            measurements.append(
                _measurement(
                    f"binary.{source_metric_code}.{phase}.share",
                    receipt.receipt_id,
                    numerator=receipt.exposed_count,
                    denominator=receipt.opportunity_count,
                    reason_code=receipt.reason_code,
                )
            )

    material_by_phase = {
        receipt.phase: receipt for receipt in player_game.material_exposures
    }
    for state in board.MATERIAL_STATES:
        for phase in board.PHASE_CELLS:
            receipt = material_by_phase[phase]
            measurements.append(
                _measurement(
                    f"material_relation.{state}.{phase}.share",
                    receipt.receipt_id,
                    numerator=getattr(receipt, f"{state}_count"),
                    denominator=receipt.decision_count,
                    reason_code=receipt.reason_code,
                )
            )
    for phase in board.PHASE_CELLS:
        receipt = material_by_phase[phase]
        measurements.append(
            _measurement(
                f"material_delta_mean.{phase}",
                receipt.receipt_id,
                numerator=receipt.signed_delta_sum,
                denominator=receipt.decision_count,
                reason_code=receipt.reason_code,
            )
        )

    castling = player_game.castling_event
    castling_numerators = {
        "any": int(castling.focal_player_event != "not_castled"),
        "kingside": int(castling.focal_player_event == "kingside"),
        "queenside": int(castling.focal_player_event == "queenside"),
    }
    for category in ("any", "kingside", "queenside"):
        measurements.append(
            _measurement(
                f"focal_castling.{category}",
                castling.receipt_id,
                numerator=castling_numerators[category],
                denominator=1,
                reason_code=None,
            )
        )

    return BoardStructureDescriptivePlayerGameVectorV1(
        metric_registry_id=(
            DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ),
        structural_player_game_id=structural_player_game_id,
        source_game_id=player_game.source_game_id,
        player_id=player_game.player_id,
        opponent_id=player_game.opponent_id,
        player_color=player_game.player_color,
        player_manifest_tracked=player_game.player_manifest_tracked,
        opponent_manifest_tracked=player_game.opponent_manifest_tracked,
        unordered_pair_id=player_game.unordered_pair_id,
        utc_day=player_game.utc_day,
        normalized_control_id=player_game.normalized_control_id,
        event_start_utc=player_game.event_start_utc,
        retrospective_available_after_utc=(
            player_game.retrospective_available_after_utc
        ),
        source_available_at_utc=player_game.source_available_at_utc,
        history_eligibility_status=HISTORY_ELIGIBILITY_STATUS,
        history_eligibility_reason_code=HISTORY_ELIGIBILITY_REASON,
        measurements=tuple(measurements),
    )


__all__ = [
    "BoardStructureDescriptiveMetricDefinitionV1",
    "BoardStructureDescriptiveMetricRegistryV1",
    "BoardStructureDescriptiveMeasurementV1",
    "BoardStructureDescriptiveObservationsError",
    "BoardStructureDescriptivePlayerGameVectorV1",
    "DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1",
    "project_board_structure_player_game_descriptive_v1",
]
