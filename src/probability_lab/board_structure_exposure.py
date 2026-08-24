"""Engine-free, outcome-blind board-structure exposure evidence.

The public artifact in this module is deliberately descriptive.  It replays
every exact paired source mainline, records mechanical board states at a
player's own decision starts, and aggregates adjacent-position transitions to
the player-game unit.  It does not invoke an engine, project outcomes or
ratings, classify style, fit a model, or emit a matchup score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Final, Mapping, Sequence

from probability_lab.canonical import _identified_canonical_json_bytes, canonical_json, semantic_id
from probability_lab.chess_classification import (
    CHESS_POSITION_CLASSIFIER_VERSION,
    CHESS_POSITION_ID_VERSION,
    CHESS_REPLAY_STATE_ID_VERSION,
    PositionFacts,
    SidePositionFacts,
    replay_uci_positions,
)
from probability_lab.chesscom_inventory import (
    MAX_CHESSCOM_INVENTORY_BUNDLES,
    ChessComInventoryError,
    TrustedChessComMonthBundle,
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.cohort import CohortManifest, CohortSource, load_cohort_manifest
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text
from probability_lab.performance import (
    PerformanceEvidenceError,
    ValidatedPerformanceGame,
    ValidatedPerformanceSourceBundle,
    read_validated_performance_source_bundle,
)
from probability_lab.pregame_ratings import chesscom_normalized_control_id


BOARD_STRUCTURE_POLICY_VERSION: Final = "chess-board-structure-exposure-policy-v1"
BOARD_STRUCTURE_METRIC_DEFINITION_VERSION: Final = "chess-board-structure-metric-definition-v1"
BOARD_STRUCTURE_METRIC_REGISTRY_VERSION: Final = "chess-board-structure-metric-registry-v1"
SOURCE_BUNDLE_PROJECTION_VERSION: Final = "chess-board-structure-source-bundle-v1"
SOURCE_PROJECTION_VERSION: Final = "chess-board-structure-source-projection-v1"
SOURCE_LINEAGE_VERSION: Final = "chess-board-structure-source-lineage-v1"
SOURCE_NEUTRAL_FACTS_VERSION: Final = "chess-board-source-neutral-facts-v1"
BINARY_EXPOSURE_VERSION: Final = "chess-binary-decision-exposure-v1"
CONDITIONAL_TRANSITION_RATE_VERSION: Final = "chess-conditional-transition-rate-v1"
BINARY_TRANSITION_ACTOR_VERSION: Final = "chess-binary-transition-actor-v1"
BINARY_TRANSITION_VERSION: Final = "chess-binary-structure-transition-v1"
MATERIAL_EXPOSURE_VERSION: Final = "chess-material-decision-exposure-v1"
MATERIAL_TRANSITION_ACTOR_VERSION: Final = "chess-material-transition-actor-v1"
MATERIAL_TRANSITION_VERSION: Final = "chess-material-relation-transition-v1"
CASTLING_EVENT_VERSION: Final = "chess-castling-completion-event-v1"
PLAYER_GAME_BOARD_STRUCTURE_VERSION: Final = "chess-player-game-board-structure-v1"
BOARD_STRUCTURE_COVERAGE_VERSION: Final = "chess-board-structure-coverage-v1"
BOARD_STRUCTURE_EVIDENCE_VERSION: Final = "chess-board-structure-exposure-evidence-v1"

PHASE_CELLS: Final = ("all", "opening", "middlegame", "endgame")
ACTORS: Final = ("focal_player", "opponent")
MATERIAL_STATES: Final = ("ahead", "equal", "behind")
MATERIAL_MATRIX_CELLS: Final = tuple(
    f"{before}_{after}" for before in MATERIAL_STATES for after in MATERIAL_STATES
)
CASTLING_STATES: Final = ("kingside", "queenside", "not_castled")
CASTLING_JOINT_STATES: Final = (
    "same_wing",
    "opposite_wing",
    "one_or_both_not_castled",
)
BINARY_MATRIX_CELLS: Final = ("false_false", "false_true", "true_false", "true_true")
MEASUREMENT_STATUSES: Final = ("observed", "not_applicable")

BINARY_METRIC_CODES: Final = (
    "both_queens_absent",
    "own_passed_pawn_present",
    "own_isolated_pawn_present",
    "own_doubled_pawn_excess_present",
    "own_two_or_more_bishops_present",
)
MATERIAL_METRIC_CODE: Final = "mechanical_material_relation"
CASTLING_METRIC_CODE: Final = "castling_completion"

MAX_TEXT_BYTES: Final = 1_024
MAX_ARTIFACT_BYTES: Final = 32 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_SOURCE_BUNDLES: Final = 400
MAX_GAME_LINEAGES: Final = 800
MAX_UNIQUE_GAMES: Final = 400
MAX_PLAYER_GAMES: Final = 800
MAX_PLIES: Final = 280_000
MAX_POSITIONS: Final = 280_400
MAX_GAME_PLIES: Final = 700
MAX_GAME_POSITIONS: Final = 701
MAX_PLAYER_DECISIONS: Final = 350
MAX_LOGICAL_RECEIPTS: Final = 24_800
PPM: Final = 1_000_000

_SHA_RE: Final = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_EXCLUSION_REASONS: Final = (
    "unrated",
    "time_class_not_blitz",
    "time_control_not_exact_180",
    "unsupported_nonstandard_start_position",
)
_BLOCKERS: Final = (
    "dependence_not_estimated",
    "effective_sample_size_not_estimated",
    "feature_qualification_not_performed",
    "model_fitting_not_authorized",
    "prospective_holdout_not_consumed",
    "style_ontology_not_established",
)


class BoardStructureExposureError(DomainValidationError):
    """A source replay, structure receipt, or public artifact is invalid."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureExposureError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(value.encode("utf-8")) > maximum
    ):
        raise BoardStructureExposureError(f"{label} is not bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureExposureError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureExposureError(f"{label} is malformed")
    return text


def _sha(value: object, label: str) -> str:
    if type(value) is not str or _SHA_RE.fullmatch(value) is None:
        raise BoardStructureExposureError(f"{label} must be lowercase SHA-256")
    return value


def _aware(value: object, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise BoardStructureExposureError(f"{label} must be timezone-aware")
    return value


def _ratio_ppm(numerator: int, denominator: int) -> int:
    if denominator <= 0 or not 0 <= numerator <= denominator:
        raise BoardStructureExposureError("ratio counts are invalid")
    return (numerator * PPM + denominator // 2) // denominator


def _sha_mapping(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _validated_instance(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureExposureError(f"{label} must be exact {expected.__name__}")
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureExposureError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureExposureError(f"{label} is structurally invalid") from exc
    return value


def _canonical_pairs(
    values: object,
    label: str,
    *,
    keys: Sequence[str],
    maximum: int,
    total: int | None = None,
) -> tuple[tuple[str, int], ...]:
    if type(values) is not tuple or len(values) != len(keys):
        raise BoardStructureExposureError(f"{label} must cover the exact vocabulary")
    checked: list[tuple[str, int]] = []
    for item in values:
        if type(item) is not tuple or len(item) != 2:
            raise BoardStructureExposureError(f"{label} contains a malformed row")
        checked.append((item[0], _integer(item[1], label, minimum=0, maximum=maximum)))
    output = tuple(checked)
    if tuple(key for key, _ in output) != tuple(keys):
        raise BoardStructureExposureError(f"{label} is not canonically ordered")
    if total is not None and sum(count for _, count in output) != total:
        raise BoardStructureExposureError(f"{label} does not conserve its total")
    return output


_METRIC_SPECS: Final[dict[str, dict[str, object]]] = {
    "both_queens_absent": {
        "kind": "binary_state",
        "predicate_rule": "own-queens-equal-zero-and-opponent-queens-equal-zero-v1",
        "source_fields": ("own.queens", "opponent.queens"),
    },
    "own_passed_pawn_present": {
        "kind": "binary_state",
        "predicate_rule": "own-passed-pawns-at-least-one-v1",
        "source_fields": ("own.passed_pawns",),
    },
    "own_isolated_pawn_present": {
        "kind": "binary_state",
        "predicate_rule": "own-isolated-pawns-at-least-one-v1",
        "source_fields": ("own.isolated_pawns",),
    },
    "own_doubled_pawn_excess_present": {
        "kind": "binary_state",
        "predicate_rule": "own-doubled-pawn-excess-at-least-one-v1",
        "source_fields": ("own.doubled_pawn_excess",),
    },
    "own_two_or_more_bishops_present": {
        "kind": "binary_state",
        "predicate_rule": "own-bishops-at-least-two-v1",
        "source_fields": ("own.bishops",),
    },
    MATERIAL_METRIC_CODE: {
        "kind": "categorical_state",
        "predicate_rule": "sign-of-own-minus-opponent-fixed-material-points-v1",
        "source_fields": ("own.material_points", "opponent.material_points"),
    },
    CASTLING_METRIC_CODE: {
        "kind": "game_event",
        "predicate_rule": "first-legal-transition-to-castled-wing-state-v1",
        "source_fields": ("own.castling_status", "opponent.castling_status"),
    },
}


@dataclass(frozen=True, slots=True)
class BoardStructureMetricDefinition:
    metric_code: str
    kind: str
    predicate_rule: str
    source_fields: tuple[str, ...]
    exposure_unit: str
    phase_scope: tuple[str, ...]
    actor_scope: tuple[str, ...]
    claim_boundary: str
    contract_version: str = BOARD_STRUCTURE_METRIC_DEFINITION_VERSION

    def __post_init__(self) -> None:
        if self.metric_code not in _METRIC_SPECS:
            raise BoardStructureExposureError("board-structure metric is unsupported")
        spec = _METRIC_SPECS[self.metric_code]
        if (
            self.kind != spec["kind"]
            or self.predicate_rule != spec["predicate_rule"]
            or self.source_fields != spec["source_fields"]
        ):
            raise BoardStructureExposureError("metric definition differs from frozen predicate")
        expected_unit = {
            "binary_state": "focal-player-recorded-decision-start-position",
            "categorical_state": "focal-player-recorded-decision-start-position",
            "game_event": "complete-player-game",
        }[self.kind]
        if self.exposure_unit != expected_unit:
            raise BoardStructureExposureError("metric exposure unit is unsupported")
        expected_phases = PHASE_CELLS if self.kind != "game_event" else ("all",)
        expected_actors = ACTORS if self.kind != "game_event" else ()
        if self.phase_scope != expected_phases or self.actor_scope != expected_actors:
            raise BoardStructureExposureError("metric scope is unsupported")
        _text(self.claim_boundary, "metric claim boundary")
        if self.claim_boundary != "mechanical-description-only-no-style-quality-intent-or-causality-v1":
            raise BoardStructureExposureError("metric claim boundary is unsupported")
        if type(self.contract_version) is not str or self.contract_version != BOARD_STRUCTURE_METRIC_DEFINITION_VERSION:
            raise BoardStructureExposureError("metric definition version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "actor_scope": list(self.actor_scope),
            "claim_boundary": self.claim_boundary,
            "contract_version": self.contract_version,
            "exposure_unit": self.exposure_unit,
            "kind": self.kind,
            "metric_code": self.metric_code,
            "phase_scope": list(self.phase_scope),
            "predicate_rule": self.predicate_rule,
            "source_fields": list(self.source_fields),
        }

    @property
    def definition_id(self) -> str:
        self.__post_init__()
        return semantic_id(BOARD_STRUCTURE_METRIC_DEFINITION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"definition_id": self.definition_id, **self._content_mapping()}


def _metric_definition(metric_code: str) -> BoardStructureMetricDefinition:
    spec = _METRIC_SPECS[metric_code]
    kind = str(spec["kind"])
    return BoardStructureMetricDefinition(
        metric_code=metric_code,
        kind=kind,
        predicate_rule=str(spec["predicate_rule"]),
        source_fields=tuple(spec["source_fields"]),  # type: ignore[arg-type]
        exposure_unit=(
            "complete-player-game"
            if kind == "game_event"
            else "focal-player-recorded-decision-start-position"
        ),
        phase_scope=("all",) if kind == "game_event" else PHASE_CELLS,
        actor_scope=() if kind == "game_event" else ACTORS,
        claim_boundary="mechanical-description-only-no-style-quality-intent-or-causality-v1",
    )


@dataclass(frozen=True, slots=True)
class BoardStructureMetricRegistry:
    definitions: tuple[BoardStructureMetricDefinition, ...]
    contract_version: str = BOARD_STRUCTURE_METRIC_REGISTRY_VERSION

    def __post_init__(self) -> None:
        expected_codes = (*BINARY_METRIC_CODES, MATERIAL_METRIC_CODE, CASTLING_METRIC_CODE)
        if type(self.definitions) is not tuple or len(self.definitions) != len(expected_codes):
            raise BoardStructureExposureError("metric registry must contain exactly seven definitions")
        for definition in self.definitions:
            _validated_instance(definition, BoardStructureMetricDefinition, "metric definition")
        if tuple(item.metric_code for item in self.definitions) != expected_codes:
            raise BoardStructureExposureError("metric registry is not the frozen canonical registry")
        if type(self.contract_version) is not str or self.contract_version != BOARD_STRUCTURE_METRIC_REGISTRY_VERSION:
            raise BoardStructureExposureError("metric registry version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "definitions": [item._mapping() for item in self.definitions],
        }

    @property
    def registry_id(self) -> str:
        self.__post_init__()
        return semantic_id(BOARD_STRUCTURE_METRIC_REGISTRY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"registry_id": self.registry_id, **self._content_mapping()}


DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY = BoardStructureMetricRegistry(
    definitions=tuple(
        _metric_definition(code)
        for code in (*BINARY_METRIC_CODES, MATERIAL_METRIC_CODE, CASTLING_METRIC_CODE)
    )
)


@dataclass(frozen=True, slots=True)
class BoardStructureExposurePolicy:
    metric_registry_id: str = DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.registry_id
    rules: str = "chess"
    rated_required: bool = True
    time_class: str = "blitz"
    time_control: str = "180"
    normalized_control_id: str = chesscom_normalized_control_id(
        time_class="blitz", time_control="180"
    )
    start_position_scope: str = "standard-initial-position-only-v1"
    player_game_rule: str = "two-reciprocal-color-oriented-rows-per-admitted-game-v1"
    decision_exposure_rule: str = "pre-move-side-to-move-positions-excluding-terminal-v1"
    transition_rule: str = "every-adjacent-legal-ply-oriented-by-focal-or-opponent-v1"
    phase_rule: str = "existing-position-facts-phase-per-decision-position-v1"
    rate_rule: str = "integer-half-up-numerator-times-1000000-over-denominator-v1"
    duplicate_rule: str = "source-game-id-fail-on-source-neutral-or-integrity-disagreement-v1"
    source_clock_rule: str = "earliest-coherent-max-game-end-json-pgn-retrieval-v1"
    scaling_rule: str = "bounded-whole-input-fail-never-truncate-v1"
    maximum_source_bundles: int = MAX_SOURCE_BUNDLES
    maximum_game_lineages: int = MAX_GAME_LINEAGES
    maximum_unique_games: int = MAX_UNIQUE_GAMES
    maximum_player_games: int = MAX_PLAYER_GAMES
    maximum_plies: int = MAX_PLIES
    maximum_positions: int = MAX_POSITIONS
    maximum_artifact_bytes: int = MAX_ARTIFACT_BYTES
    contract_version: str = BOARD_STRUCTURE_POLICY_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.metric_registry_id,
            "metric registry ID",
            prefix=BOARD_STRUCTURE_METRIC_REGISTRY_VERSION,
        )
        fixed = {
            "metric_registry_id": DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.registry_id,
            "rules": "chess",
            "time_class": "blitz",
            "time_control": "180",
            "normalized_control_id": chesscom_normalized_control_id(
                time_class="blitz", time_control="180"
            ),
            "start_position_scope": "standard-initial-position-only-v1",
            "player_game_rule": "two-reciprocal-color-oriented-rows-per-admitted-game-v1",
            "decision_exposure_rule": "pre-move-side-to-move-positions-excluding-terminal-v1",
            "transition_rule": "every-adjacent-legal-ply-oriented-by-focal-or-opponent-v1",
            "phase_rule": "existing-position-facts-phase-per-decision-position-v1",
            "rate_rule": "integer-half-up-numerator-times-1000000-over-denominator-v1",
            "duplicate_rule": "source-game-id-fail-on-source-neutral-or-integrity-disagreement-v1",
            "source_clock_rule": "earliest-coherent-max-game-end-json-pgn-retrieval-v1",
            "scaling_rule": "bounded-whole-input-fail-never-truncate-v1",
        }
        for name, expected in fixed.items():
            value = getattr(self, name)
            if type(value) is not str or value != expected:
                raise BoardStructureExposureError(f"{name} is unsupported")
        if type(self.rated_required) is not bool or not self.rated_required:
            raise BoardStructureExposureError("v1 board structure requires rated games")
        for name, expected in (
            ("maximum_source_bundles", MAX_SOURCE_BUNDLES),
            ("maximum_game_lineages", MAX_GAME_LINEAGES),
            ("maximum_unique_games", MAX_UNIQUE_GAMES),
            ("maximum_player_games", MAX_PLAYER_GAMES),
            ("maximum_plies", MAX_PLIES),
            ("maximum_positions", MAX_POSITIONS),
            ("maximum_artifact_bytes", MAX_ARTIFACT_BYTES),
        ):
            value = getattr(self, name)
            if type(value) is not int or value != expected:
                raise BoardStructureExposureError(f"{name} is frozen for v1")
        if (
            type(self.contract_version) is not str
            or self.contract_version != BOARD_STRUCTURE_POLICY_VERSION
        ):
            raise BoardStructureExposureError("board-structure policy version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(BOARD_STRUCTURE_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY = BoardStructureExposurePolicy()


@dataclass(frozen=True, slots=True)
class SourceBundleProjection:
    cohort_player_id: str
    source_year: int
    source_month: int
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_content_sha256: str
    pgn_content_sha256: str
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    source_contract_id: str
    json_parser_version: str
    pgn_parser_version: str
    trust_contract_version: str
    assessor_version: str
    source_classifier_version: str
    source_replay_strategy: str
    source_scope: str
    admitted_standard_game_count: int
    adapter_exclusion_count: int
    quarantined_source_game_count: int
    contract_version: str = SOURCE_BUNDLE_PROJECTION_VERSION

    def __post_init__(self) -> None:
        _identifier(self.cohort_player_id, "cohort player ID")
        _integer(self.source_year, "source year", minimum=2007, maximum=9999)
        _integer(self.source_month, "source month", minimum=1, maximum=12)
        for value, label, prefix in (
            (self.source_bundle_id, "source bundle ID", "chesscom-month-bundle-v2"),
            (self.json_acquisition_id, "JSON acquisition ID", "source-observation-v2"),
            (self.pgn_acquisition_id, "PGN acquisition ID", "source-observation-v2"),
            (
                self.source_contract_id,
                "source contract ID",
                "chesscom-performance-bundle-contract-v1",
            ),
        ):
            _identifier(value, label, prefix=prefix)
        if self.json_acquisition_id == self.pgn_acquisition_id:
            raise BoardStructureExposureError("source acquisitions must differ")
        _sha(self.json_content_sha256, "JSON content SHA-256")
        _sha(self.pgn_content_sha256, "PGN content SHA-256")
        _aware(self.json_retrieved_at_utc, "JSON retrieval")
        _aware(self.pgn_retrieved_at_utc, "PGN retrieval")
        for value, label in (
            (self.json_parser_version, "JSON parser version"),
            (self.pgn_parser_version, "PGN parser version"),
            (self.trust_contract_version, "trust contract version"),
            (self.assessor_version, "assessor version"),
            (self.source_classifier_version, "source classifier version"),
            (self.source_replay_strategy, "source replay strategy"),
            (self.source_scope, "source scope"),
        ):
            _text(value, label)
        _integer(
            self.admitted_standard_game_count,
            "admitted standard game count",
            minimum=1,
            maximum=10_000,
        )
        _integer(
            self.adapter_exclusion_count,
            "adapter exclusion count",
            minimum=0,
            maximum=10_000,
        )
        _integer(
            self.quarantined_source_game_count,
            "quarantined source game count",
            minimum=0,
            maximum=10_000,
        )
        if type(self.contract_version) is not str or self.contract_version != SOURCE_BUNDLE_PROJECTION_VERSION:
            raise BoardStructureExposureError("source bundle projection version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "adapter_exclusion_count": self.adapter_exclusion_count,
            "admitted_standard_game_count": self.admitted_standard_game_count,
            "assessor_version": self.assessor_version,
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "json_acquisition_id": self.json_acquisition_id,
            "json_content_sha256": self.json_content_sha256,
            "json_parser_version": self.json_parser_version,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_content_sha256": self.pgn_content_sha256,
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "quarantined_source_game_count": self.quarantined_source_game_count,
            "source_bundle_id": self.source_bundle_id,
            "source_classifier_version": self.source_classifier_version,
            "source_contract_id": self.source_contract_id,
            "source_month": self.source_month,
            "source_replay_strategy": self.source_replay_strategy,
            "source_scope": self.source_scope,
            "source_year": self.source_year,
            "trust_contract_version": self.trust_contract_version,
        }

    @property
    def bundle_projection_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_BUNDLE_PROJECTION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"bundle_projection_id": self.bundle_projection_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class SourceProjection:
    cohort_key: str
    tracked_player_ids: tuple[str, ...]
    bundles: tuple[SourceBundleProjection, ...]
    contract_version: str = SOURCE_PROJECTION_VERSION

    def __post_init__(self) -> None:
        _text(self.cohort_key, "cohort key", maximum=128)
        if type(self.tracked_player_ids) is not tuple or not self.tracked_player_ids:
            raise BoardStructureExposureError("source projection requires tracked players")
        for player_id in self.tracked_player_ids:
            _identifier(player_id, "tracked player ID")
        if self.tracked_player_ids != tuple(sorted(set(self.tracked_player_ids))):
            raise BoardStructureExposureError("tracked player IDs must be canonical and unique")
        if type(self.bundles) is not tuple or not 1 <= len(self.bundles) <= MAX_SOURCE_BUNDLES:
            raise BoardStructureExposureError("source projection bundle count is outside bound")
        for bundle in self.bundles:
            _validated_instance(bundle, SourceBundleProjection, "source bundle projection")
        expected = tuple(
            sorted(
                self.bundles,
                key=lambda item: (
                    item.cohort_player_id,
                    item.source_year,
                    item.source_month,
                    item.source_bundle_id,
                ),
            )
        )
        if self.bundles != expected or len({item.bundle_projection_id for item in self.bundles}) != len(self.bundles):
            raise BoardStructureExposureError("source bundles must be canonical and unique")
        if set(self.tracked_player_ids) != {item.cohort_player_id for item in self.bundles}:
            raise BoardStructureExposureError("tracked player projection differs from source bundles")
        if type(self.contract_version) is not str or self.contract_version != SOURCE_PROJECTION_VERSION:
            raise BoardStructureExposureError("source projection version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "bundles": [item._mapping() for item in self.bundles],
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "tracked_player_ids": list(self.tracked_player_ids),
        }

    @property
    def source_projection_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_PROJECTION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"source_projection_id": self.source_projection_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class SourceLineage:
    cohort_player_id: str
    bundle_projection_id: str
    source_game_id: str
    source_neutral_facts_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_retrieved_at_utc: datetime
    pgn_retrieved_at_utc: datetime
    game_end_utc: datetime
    source_available_at_utc: datetime
    contract_version: str = SOURCE_LINEAGE_VERSION

    def __post_init__(self) -> None:
        _identifier(self.cohort_player_id, "lineage cohort player ID")
        _identifier(
            self.bundle_projection_id,
            "bundle projection ID",
            prefix=SOURCE_BUNDLE_PROJECTION_VERSION,
        )
        _identifier(self.source_game_id, "lineage source game ID")
        _identifier(
            self.source_neutral_facts_id,
            "source-neutral facts ID",
            prefix=SOURCE_NEUTRAL_FACTS_VERSION,
        )
        _identifier(self.json_acquisition_id, "lineage JSON acquisition", prefix="source-observation-v2")
        _identifier(self.pgn_acquisition_id, "lineage PGN acquisition", prefix="source-observation-v2")
        for value, label in (
            (self.json_retrieved_at_utc, "lineage JSON retrieval"),
            (self.pgn_retrieved_at_utc, "lineage PGN retrieval"),
            (self.game_end_utc, "lineage game end"),
            (self.source_available_at_utc, "lineage source availability"),
        ):
            _aware(value, label)
        if self.source_available_at_utc != max(
            self.json_retrieved_at_utc,
            self.pgn_retrieved_at_utc,
            self.game_end_utc,
        ):
            raise BoardStructureExposureError(
                "lineage source availability must be max of paired retrieval clocks"
            )
        if type(self.contract_version) is not str or self.contract_version != SOURCE_LINEAGE_VERSION:
            raise BoardStructureExposureError("source lineage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "bundle_projection_id": self.bundle_projection_id,
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "json_acquisition_id": self.json_acquisition_id,
            "json_retrieved_at_utc": utc_text(self.json_retrieved_at_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_retrieved_at_utc": utc_text(self.pgn_retrieved_at_utc),
            "source_available_at_utc": utc_text(self.source_available_at_utc),
            "source_game_id": self.source_game_id,
            "source_neutral_facts_id": self.source_neutral_facts_id,
        }

    @property
    def lineage_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_LINEAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"lineage_id": self.lineage_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BinaryDecisionExposure:
    metric_code: str
    phase: str
    status: str
    reason_code: str | None
    opportunity_count: int
    exposed_count: int | None
    exposure_ppm: int | None
    contract_version: str = BINARY_EXPOSURE_VERSION

    def __post_init__(self) -> None:
        if self.metric_code not in BINARY_METRIC_CODES or self.phase not in PHASE_CELLS:
            raise BoardStructureExposureError("binary exposure metric or phase is unsupported")
        if self.status not in MEASUREMENT_STATUSES:
            raise BoardStructureExposureError("binary exposure status is unsupported")
        _integer(
            self.opportunity_count,
            "binary exposure opportunity count",
            minimum=0,
            maximum=MAX_PLAYER_DECISIONS,
        )
        if self.status == "observed":
            if self.reason_code is not None or self.opportunity_count < 1:
                raise BoardStructureExposureError("observed binary exposure has invalid status fields")
            count = _integer(
                self.exposed_count,
                "binary exposed count",
                minimum=0,
                maximum=self.opportunity_count,
            )
            if self.exposure_ppm != _ratio_ppm(count, self.opportunity_count):
                raise BoardStructureExposureError("binary exposure ppm is not exact")
        elif (
            self.reason_code != "no_player_decisions_in_phase"
            or self.opportunity_count != 0
            or self.exposed_count is not None
            or self.exposure_ppm is not None
        ):
            raise BoardStructureExposureError("not-applicable binary exposure is malformed")
        if type(self.contract_version) is not str or self.contract_version != BINARY_EXPOSURE_VERSION:
            raise BoardStructureExposureError("binary exposure version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "exposed_count": self.exposed_count,
            "exposure_ppm": self.exposure_ppm,
            "metric_code": self.metric_code,
            "opportunity_count": self.opportunity_count,
            "phase": self.phase,
            "reason_code": self.reason_code,
            "status": self.status,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(BINARY_EXPOSURE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class ConditionalTransitionRate:
    kind: str
    status: str
    reason_code: str | None
    opportunity_count: int
    event_count: int | None
    event_ppm: int | None
    contract_version: str = CONDITIONAL_TRANSITION_RATE_VERSION

    def __post_init__(self) -> None:
        if self.kind not in {"entry", "exit"} or self.status not in MEASUREMENT_STATUSES:
            raise BoardStructureExposureError("conditional transition kind or status is unsupported")
        _integer(
            self.opportunity_count,
            "conditional transition opportunity count",
            minimum=0,
            maximum=MAX_PLAYER_DECISIONS,
        )
        if self.status == "observed":
            if self.reason_code is not None or self.opportunity_count < 1:
                raise BoardStructureExposureError("observed conditional transition is malformed")
            events = _integer(
                self.event_count,
                "conditional transition event count",
                minimum=0,
                maximum=self.opportunity_count,
            )
            if self.event_ppm != _ratio_ppm(events, self.opportunity_count):
                raise BoardStructureExposureError("conditional transition ppm is not exact")
        else:
            allowed = {
                "entry": {"no_actor_move_transitions", "no_unexposed_origin_transitions"},
                "exit": {"no_actor_move_transitions", "no_exposed_origin_transitions"},
            }[self.kind]
            if (
                self.reason_code not in allowed
                or self.opportunity_count != 0
                or self.event_count is not None
                or self.event_ppm is not None
            ):
                raise BoardStructureExposureError("not-applicable conditional transition is malformed")
        if type(self.contract_version) is not str or self.contract_version != CONDITIONAL_TRANSITION_RATE_VERSION:
            raise BoardStructureExposureError("conditional transition version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "event_count": self.event_count,
            "event_ppm": self.event_ppm,
            "kind": self.kind,
            "opportunity_count": self.opportunity_count,
            "reason_code": self.reason_code,
            "status": self.status,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(CONDITIONAL_TRANSITION_RATE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BinaryTransitionActor:
    actor: str
    transition_count: int
    matrix_counts: tuple[tuple[str, int], ...]
    entry: ConditionalTransitionRate
    exit: ConditionalTransitionRate
    contract_version: str = BINARY_TRANSITION_ACTOR_VERSION

    def __post_init__(self) -> None:
        if self.actor not in ACTORS:
            raise BoardStructureExposureError("binary transition actor is unsupported")
        _integer(
            self.transition_count,
            "binary actor transition count",
            minimum=0,
            maximum=MAX_PLAYER_DECISIONS,
        )
        counts = dict(
            _canonical_pairs(
                self.matrix_counts,
                "binary transition matrix",
                keys=BINARY_MATRIX_CELLS,
                maximum=self.transition_count,
                total=self.transition_count,
            )
        )
        _validated_instance(self.entry, ConditionalTransitionRate, "entry transition rate")
        _validated_instance(self.exit, ConditionalTransitionRate, "exit transition rate")
        if self.entry.kind != "entry" or self.exit.kind != "exit":
            raise BoardStructureExposureError("binary actor rates use the wrong kind")
        entry_denominator = counts["false_false"] + counts["false_true"]
        exit_denominator = counts["true_false"] + counts["true_true"]
        if self.entry.opportunity_count != entry_denominator or self.exit.opportunity_count != exit_denominator:
            raise BoardStructureExposureError("binary actor conditional denominators are not exact")
        if self.transition_count == 0:
            if self.entry.reason_code != "no_actor_move_transitions" or self.exit.reason_code != "no_actor_move_transitions":
                raise BoardStructureExposureError("empty actor transitions use the wrong reasons")
        else:
            if entry_denominator == 0 and self.entry.reason_code != "no_unexposed_origin_transitions":
                raise BoardStructureExposureError("entry zero denominator uses the wrong reason")
            if exit_denominator == 0 and self.exit.reason_code != "no_exposed_origin_transitions":
                raise BoardStructureExposureError("exit zero denominator uses the wrong reason")
        if self.entry.status == "observed" and self.entry.event_count != counts["false_true"]:
            raise BoardStructureExposureError("entry events differ from transition matrix")
        if self.exit.status == "observed" and self.exit.event_count != counts["true_false"]:
            raise BoardStructureExposureError("exit events differ from transition matrix")
        if type(self.contract_version) is not str or self.contract_version != BINARY_TRANSITION_ACTOR_VERSION:
            raise BoardStructureExposureError("binary transition actor version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "actor": self.actor,
            "contract_version": self.contract_version,
            "entry": self.entry._mapping(),
            "exit": self.exit._mapping(),
            "matrix_counts": [[key, count] for key, count in self.matrix_counts],
            "transition_count": self.transition_count,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(BINARY_TRANSITION_ACTOR_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BinaryStructureTransition:
    metric_code: str
    actors: tuple[BinaryTransitionActor, ...]
    contract_version: str = BINARY_TRANSITION_VERSION

    def __post_init__(self) -> None:
        if self.metric_code not in BINARY_METRIC_CODES:
            raise BoardStructureExposureError("binary transition metric is unsupported")
        if type(self.actors) is not tuple or len(self.actors) != 2:
            raise BoardStructureExposureError("binary transition requires two actor rows")
        for actor in self.actors:
            _validated_instance(actor, BinaryTransitionActor, "binary transition actor")
        if tuple(item.actor for item in self.actors) != ACTORS:
            raise BoardStructureExposureError("binary transition actors are not canonical")
        if type(self.contract_version) is not str or self.contract_version != BINARY_TRANSITION_VERSION:
            raise BoardStructureExposureError("binary transition version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "actors": [item._mapping() for item in self.actors],
            "contract_version": self.contract_version,
            "metric_code": self.metric_code,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(BINARY_TRANSITION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class MaterialDecisionExposure:
    phase: str
    status: str
    reason_code: str | None
    decision_count: int
    ahead_count: int | None
    equal_count: int | None
    behind_count: int | None
    signed_delta_sum: int | None
    minimum_delta: int | None
    maximum_delta: int | None
    contract_version: str = MATERIAL_EXPOSURE_VERSION

    def __post_init__(self) -> None:
        if self.phase not in PHASE_CELLS or self.status not in MEASUREMENT_STATUSES:
            raise BoardStructureExposureError("material exposure phase or status is unsupported")
        _integer(
            self.decision_count,
            "material decision count",
            minimum=0,
            maximum=MAX_PLAYER_DECISIONS,
        )
        optional = (
            self.ahead_count,
            self.equal_count,
            self.behind_count,
            self.signed_delta_sum,
            self.minimum_delta,
            self.maximum_delta,
        )
        if self.status == "observed":
            if self.reason_code is not None or self.decision_count < 1:
                raise BoardStructureExposureError("observed material exposure is malformed")
            ahead = _integer(self.ahead_count, "material ahead count", minimum=0, maximum=self.decision_count)
            equal = _integer(self.equal_count, "material equal count", minimum=0, maximum=self.decision_count)
            behind = _integer(self.behind_count, "material behind count", minimum=0, maximum=self.decision_count)
            if ahead + equal + behind != self.decision_count:
                raise BoardStructureExposureError("material state counts do not conserve decisions")
            _integer(
                self.signed_delta_sum,
                "material signed delta sum",
                minimum=-103 * self.decision_count,
                maximum=103 * self.decision_count,
            )
            minimum = _integer(self.minimum_delta, "material minimum delta", minimum=-103, maximum=103)
            maximum = _integer(self.maximum_delta, "material maximum delta", minimum=-103, maximum=103)
            if minimum > maximum:
                raise BoardStructureExposureError("material delta extrema are reversed")
        elif (
            self.reason_code != "no_player_decisions_in_phase"
            or self.decision_count != 0
            or any(value is not None for value in optional)
        ):
            raise BoardStructureExposureError("not-applicable material exposure is malformed")
        if type(self.contract_version) is not str or self.contract_version != MATERIAL_EXPOSURE_VERSION:
            raise BoardStructureExposureError("material exposure version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "ahead_count": self.ahead_count,
            "behind_count": self.behind_count,
            "contract_version": self.contract_version,
            "decision_count": self.decision_count,
            "equal_count": self.equal_count,
            "maximum_delta": self.maximum_delta,
            "minimum_delta": self.minimum_delta,
            "phase": self.phase,
            "reason_code": self.reason_code,
            "signed_delta_sum": self.signed_delta_sum,
            "status": self.status,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(MATERIAL_EXPOSURE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class MaterialTransitionActor:
    actor: str
    transition_count: int
    matrix_counts: tuple[tuple[str, int], ...]
    contract_version: str = MATERIAL_TRANSITION_ACTOR_VERSION

    def __post_init__(self) -> None:
        if self.actor not in ACTORS:
            raise BoardStructureExposureError("material transition actor is unsupported")
        _integer(
            self.transition_count,
            "material transition count",
            minimum=0,
            maximum=MAX_PLAYER_DECISIONS,
        )
        _canonical_pairs(
            self.matrix_counts,
            "material transition matrix",
            keys=MATERIAL_MATRIX_CELLS,
            maximum=self.transition_count,
            total=self.transition_count,
        )
        if type(self.contract_version) is not str or self.contract_version != MATERIAL_TRANSITION_ACTOR_VERSION:
            raise BoardStructureExposureError("material transition actor version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "actor": self.actor,
            "contract_version": self.contract_version,
            "matrix_counts": [[key, count] for key, count in self.matrix_counts],
            "transition_count": self.transition_count,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(MATERIAL_TRANSITION_ACTOR_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class MaterialRelationTransition:
    actors: tuple[MaterialTransitionActor, ...]
    contract_version: str = MATERIAL_TRANSITION_VERSION

    def __post_init__(self) -> None:
        if type(self.actors) is not tuple or len(self.actors) != 2:
            raise BoardStructureExposureError("material transition requires two actor rows")
        for actor in self.actors:
            _validated_instance(actor, MaterialTransitionActor, "material transition actor")
        if tuple(item.actor for item in self.actors) != ACTORS:
            raise BoardStructureExposureError("material transition actors are not canonical")
        if type(self.contract_version) is not str or self.contract_version != MATERIAL_TRANSITION_VERSION:
            raise BoardStructureExposureError("material transition version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "actors": [item._mapping() for item in self.actors],
            "contract_version": self.contract_version,
            "metric_code": MATERIAL_METRIC_CODE,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(MATERIAL_TRANSITION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CastlingCompletionEvent:
    focal_player_event: str
    opponent_event: str
    joint_category: str
    contract_version: str = CASTLING_EVENT_VERSION

    def __post_init__(self) -> None:
        if self.focal_player_event not in CASTLING_STATES or self.opponent_event not in CASTLING_STATES:
            raise BoardStructureExposureError("castling completion state is unsupported")
        if self.joint_category not in CASTLING_JOINT_STATES:
            raise BoardStructureExposureError("castling joint category is unsupported")
        if "not_castled" in {self.focal_player_event, self.opponent_event}:
            expected = "one_or_both_not_castled"
        elif self.focal_player_event == self.opponent_event:
            expected = "same_wing"
        else:
            expected = "opposite_wing"
        if self.joint_category != expected:
            raise BoardStructureExposureError("castling joint category is not exact")
        if type(self.contract_version) is not str or self.contract_version != CASTLING_EVENT_VERSION:
            raise BoardStructureExposureError("castling event version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "focal_player_event": self.focal_player_event,
            "joint_category": self.joint_category,
            "metric_code": CASTLING_METRIC_CODE,
            "opponent_event": self.opponent_event,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(CASTLING_EVENT_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"receipt_id": self.receipt_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class PlayerGameBoardStructureEvidence:
    source_game_id: str
    source_neutral_facts_id: str
    source_lineages: tuple[SourceLineage, ...]
    operational_source_lineage_id: str
    unordered_pair_id: str
    utc_day: str
    player_manifest_tracked: bool
    opponent_manifest_tracked: bool
    player_id: str
    opponent_id: str
    player_color: str
    event_start_utc: datetime
    game_end_utc: datetime
    retrospective_available_after_utc: datetime
    source_available_at_utc: datetime
    rules: str
    rated: bool
    time_class: str
    time_control: str
    normalized_control_id: str
    classifier_version: str
    position_id_version: str
    replay_state_id_version: str
    phase_rule_ids: tuple[str, ...]
    ply_count: int
    source_position_count: int
    player_move_count: int
    opponent_move_count: int
    uci_mainline_sha256: str
    position_sequence_sha256: str
    binary_exposures: tuple[BinaryDecisionExposure, ...]
    binary_transitions: tuple[BinaryStructureTransition, ...]
    material_exposures: tuple[MaterialDecisionExposure, ...]
    material_transition: MaterialRelationTransition
    castling_event: CastlingCompletionEvent
    contract_version: str = PLAYER_GAME_BOARD_STRUCTURE_VERSION

    def __post_init__(self) -> None:
        _identifier(self.source_game_id, "player-game source game ID")
        _identifier(
            self.source_neutral_facts_id,
            "player-game source-neutral facts ID",
            prefix=SOURCE_NEUTRAL_FACTS_VERSION,
        )
        if type(self.source_lineages) is not tuple or not self.source_lineages:
            raise BoardStructureExposureError("player-game requires source lineages")
        for lineage in self.source_lineages:
            _validated_instance(lineage, SourceLineage, "player-game source lineage")
        expected_lineages = tuple(sorted(self.source_lineages, key=lambda item: item.lineage_id))
        if self.source_lineages != expected_lineages or len({item.lineage_id for item in self.source_lineages}) != len(self.source_lineages):
            raise BoardStructureExposureError("player-game source lineages are not canonical and unique")
        if any(
            item.source_game_id != self.source_game_id
            or item.source_neutral_facts_id != self.source_neutral_facts_id
            or item.game_end_utc != self.game_end_utc
            for item in self.source_lineages
        ):
            raise BoardStructureExposureError("player-game lineages disagree with game facts")
        chosen = min(self.source_lineages, key=lambda item: (item.source_available_at_utc, item.lineage_id))
        if self.operational_source_lineage_id != chosen.lineage_id or self.source_available_at_utc != chosen.source_available_at_utc:
            raise BoardStructureExposureError("player-game operational source lineage is not earliest coherent")
        _identifier(
            self.unordered_pair_id,
            "unordered pair ID",
            prefix="chess-unordered-player-pair-v1",
        )
        try:
            parsed_day = datetime.strptime(self.utc_day, "%Y-%m-%d").date()
        except (TypeError, ValueError):
            raise BoardStructureExposureError("UTC day is malformed") from None
        for player, label in ((self.player_id, "player ID"), (self.opponent_id, "opponent ID")):
            _identifier(player, label)
        if self.player_id == self.opponent_id or self.player_color not in {"white", "black"}:
            raise BoardStructureExposureError("player-game orientation is invalid")
        expected_pair_id = semantic_id(
            "chess-unordered-player-pair-v1",
            {"players": sorted((self.player_id, self.opponent_id))},
        )
        if self.unordered_pair_id != expected_pair_id:
            raise BoardStructureExposureError("unordered pair ID differs from player orientation")
        if type(self.player_manifest_tracked) is not bool or type(self.opponent_manifest_tracked) is not bool:
            raise BoardStructureExposureError("manifest tracking flags must be booleans")
        if not self.player_manifest_tracked and not self.opponent_manifest_tracked:
            raise BoardStructureExposureError("player-game cannot be untracked on both sides")
        for value, label in (
            (self.event_start_utc, "event start"),
            (self.game_end_utc, "game end"),
            (self.retrospective_available_after_utc, "retrospective availability"),
            (self.source_available_at_utc, "source availability"),
        ):
            _aware(value, label)
        if not self.event_start_utc < self.game_end_utc or self.retrospective_available_after_utc != self.game_end_utc:
            raise BoardStructureExposureError("player-game retrospective chronology is invalid")
        if self.source_available_at_utc < self.game_end_utc or parsed_day != self.event_start_utc.date():
            raise BoardStructureExposureError("player-game source clock or UTC day is invalid")
        if (
            self.rules != "chess"
            or type(self.rated) is not bool
            or not self.rated
            or self.time_class != "blitz"
            or self.time_control != "180"
            or self.normalized_control_id
            != chesscom_normalized_control_id(time_class="blitz", time_control="180")
        ):
            raise BoardStructureExposureError("player-game differs from exact rated 3+0 population")
        if (
            self.classifier_version != CHESS_POSITION_CLASSIFIER_VERSION
            or self.position_id_version != CHESS_POSITION_ID_VERSION
            or self.replay_state_id_version != CHESS_REPLAY_STATE_ID_VERSION
        ):
            raise BoardStructureExposureError("player-game classifier identities are unsupported")
        if type(self.phase_rule_ids) is not tuple or not self.phase_rule_ids:
            raise BoardStructureExposureError("player-game phase rules are missing")
        for rule in self.phase_rule_ids:
            _text(rule, "phase rule")
        if self.phase_rule_ids != tuple(sorted(set(self.phase_rule_ids))):
            raise BoardStructureExposureError("phase rules must be canonical and unique")
        _integer(self.ply_count, "ply count", minimum=2, maximum=MAX_GAME_PLIES)
        _integer(self.source_position_count, "source position count", minimum=3, maximum=MAX_GAME_POSITIONS)
        _integer(self.player_move_count, "player move count", minimum=1, maximum=MAX_PLAYER_DECISIONS)
        _integer(self.opponent_move_count, "opponent move count", minimum=1, maximum=MAX_PLAYER_DECISIONS)
        if (
            self.source_position_count != self.ply_count + 1
            or self.player_move_count + self.opponent_move_count != self.ply_count
        ):
            raise BoardStructureExposureError("player-game move and position counts do not conserve")
        _sha(self.uci_mainline_sha256, "UCI mainline SHA-256")
        _sha(self.position_sequence_sha256, "position sequence SHA-256")
        if type(self.binary_exposures) is not tuple or len(self.binary_exposures) != len(BINARY_METRIC_CODES) * len(PHASE_CELLS):
            raise BoardStructureExposureError("player-game binary exposure cells are incomplete")
        for receipt in self.binary_exposures:
            _validated_instance(receipt, BinaryDecisionExposure, "binary exposure")
        expected_cells = tuple((metric, phase) for metric in BINARY_METRIC_CODES for phase in PHASE_CELLS)
        if tuple((item.metric_code, item.phase) for item in self.binary_exposures) != expected_cells:
            raise BoardStructureExposureError("binary exposure cells are not canonical")
        for metric in BINARY_METRIC_CODES:
            cells = {item.phase: item for item in self.binary_exposures if item.metric_code == metric}
            if cells["all"].opportunity_count != self.player_move_count:
                raise BoardStructureExposureError("all binary exposure denominator differs from player moves")
            if cells["all"].opportunity_count != sum(cells[phase].opportunity_count for phase in PHASE_CELLS[1:]):
                raise BoardStructureExposureError("binary phase opportunities do not conserve all")
            if cells["all"].exposed_count != sum(
                0 if cells[phase].exposed_count is None else cells[phase].exposed_count
                for phase in PHASE_CELLS[1:]
            ):
                raise BoardStructureExposureError("binary phase exposures do not conserve all")
        if type(self.binary_transitions) is not tuple or len(self.binary_transitions) != len(BINARY_METRIC_CODES):
            raise BoardStructureExposureError("player-game binary transitions are incomplete")
        for receipt in self.binary_transitions:
            _validated_instance(receipt, BinaryStructureTransition, "binary transition")
        if tuple(item.metric_code for item in self.binary_transitions) != BINARY_METRIC_CODES:
            raise BoardStructureExposureError("binary transitions are not canonical")
        for receipt in self.binary_transitions:
            if tuple(item.transition_count for item in receipt.actors) != (self.player_move_count, self.opponent_move_count):
                raise BoardStructureExposureError("binary transition actor totals differ from moves")
        if type(self.material_exposures) is not tuple or len(self.material_exposures) != len(PHASE_CELLS):
            raise BoardStructureExposureError("material exposure cells are incomplete")
        for receipt in self.material_exposures:
            _validated_instance(receipt, MaterialDecisionExposure, "material exposure")
        if tuple(item.phase for item in self.material_exposures) != PHASE_CELLS:
            raise BoardStructureExposureError("material exposure cells are not canonical")
        material = {item.phase: item for item in self.material_exposures}
        if material["all"].decision_count != self.player_move_count or material["all"].decision_count != sum(material[p].decision_count for p in PHASE_CELLS[1:]):
            raise BoardStructureExposureError("material phase decision counts do not conserve")
        for name in ("ahead_count", "equal_count", "behind_count", "signed_delta_sum"):
            if getattr(material["all"], name) != sum(
                0 if getattr(material[p], name) is None else getattr(material[p], name)
                for p in PHASE_CELLS[1:]
            ):
                raise BoardStructureExposureError("material phase values do not conserve all")
        _validated_instance(self.material_transition, MaterialRelationTransition, "material transition")
        if tuple(item.transition_count for item in self.material_transition.actors) != (self.player_move_count, self.opponent_move_count):
            raise BoardStructureExposureError("material transition totals differ from moves")
        _validated_instance(self.castling_event, CastlingCompletionEvent, "castling completion event")
        if type(self.contract_version) is not str or self.contract_version != PLAYER_GAME_BOARD_STRUCTURE_VERSION:
            raise BoardStructureExposureError("player-game board structure version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "binary_exposures": [item._mapping() for item in self.binary_exposures],
            "binary_transitions": [item._mapping() for item in self.binary_transitions],
            "castling_event": self.castling_event._mapping(),
            "classifier_version": self.classifier_version,
            "contract_version": self.contract_version,
            "event_start_utc": utc_text(self.event_start_utc),
            "game_end_utc": utc_text(self.game_end_utc),
            "material_exposures": [item._mapping() for item in self.material_exposures],
            "material_transition": self.material_transition._mapping(),
            "normalized_control_id": self.normalized_control_id,
            "operational_source_lineage_id": self.operational_source_lineage_id,
            "opponent_id": self.opponent_id,
            "opponent_manifest_tracked": self.opponent_manifest_tracked,
            "opponent_move_count": self.opponent_move_count,
            "phase_rule_ids": list(self.phase_rule_ids),
            "player_color": self.player_color,
            "player_id": self.player_id,
            "player_manifest_tracked": self.player_manifest_tracked,
            "player_move_count": self.player_move_count,
            "ply_count": self.ply_count,
            "position_id_version": self.position_id_version,
            "position_sequence_sha256": self.position_sequence_sha256,
            "rated": self.rated,
            "replay_state_id_version": self.replay_state_id_version,
            "retrospective_available_after_utc": utc_text(self.retrospective_available_after_utc),
            "rules": self.rules,
            "source_available_at_utc": utc_text(self.source_available_at_utc),
            "source_game_id": self.source_game_id,
            "source_lineages": [item._mapping() for item in self.source_lineages],
            "source_neutral_facts_id": self.source_neutral_facts_id,
            "source_position_count": self.source_position_count,
            "time_class": self.time_class,
            "time_control": self.time_control,
            "uci_mainline_sha256": self.uci_mainline_sha256,
            "unordered_pair_id": self.unordered_pair_id,
            "utc_day": self.utc_day,
        }

    @property
    def _structural_id(self) -> str:
        self.__post_init__()
        return semantic_id(PLAYER_GAME_BOARD_STRUCTURE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"structural_player_game_id": self._structural_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureCoverage:
    source_bundle_count: int
    source_game_lineage_count: int
    source_unique_game_count: int
    source_replayable_game_count: int
    source_adapter_exclusion_count: int
    admitted_game_count: int
    population_excluded_game_count: int
    exclusion_reason_counts: tuple[tuple[str, int], ...]
    player_game_count: int
    no_decision_player_game_count: int
    manifest_tracked_player_game_count: int
    opponent_only_player_game_count: int
    dual_tracked_game_count: int
    player_count: int
    pair_count: int
    utc_day_count: int
    total_ply_count: int
    total_position_count: int
    binary_exposure_cell_count: int
    binary_transition_receipt_count: int
    material_exposure_cell_count: int
    material_transition_receipt_count: int
    castling_event_count: int
    largest_player_game_count: int
    largest_player_game_share_ppm: int
    largest_pair_game_count: int
    largest_pair_game_share_ppm: int
    contract_version: str = BOARD_STRUCTURE_COVERAGE_VERSION

    def __post_init__(self) -> None:
        for name, maximum in (
            ("source_bundle_count", MAX_SOURCE_BUNDLES),
            ("source_game_lineage_count", MAX_GAME_LINEAGES),
            ("source_unique_game_count", MAX_UNIQUE_GAMES),
            ("source_replayable_game_count", MAX_UNIQUE_GAMES),
            ("source_adapter_exclusion_count", MAX_UNIQUE_GAMES),
            ("admitted_game_count", MAX_UNIQUE_GAMES),
            ("population_excluded_game_count", MAX_UNIQUE_GAMES),
            ("player_game_count", MAX_PLAYER_GAMES),
            ("no_decision_player_game_count", MAX_PLAYER_GAMES),
            ("manifest_tracked_player_game_count", MAX_PLAYER_GAMES),
            ("opponent_only_player_game_count", MAX_PLAYER_GAMES),
            ("dual_tracked_game_count", MAX_UNIQUE_GAMES),
            ("player_count", MAX_PLAYER_GAMES),
            ("pair_count", MAX_UNIQUE_GAMES),
            ("utc_day_count", MAX_UNIQUE_GAMES),
            ("total_ply_count", MAX_PLIES),
            ("total_position_count", MAX_POSITIONS),
            ("binary_exposure_cell_count", MAX_LOGICAL_RECEIPTS),
            ("binary_transition_receipt_count", MAX_LOGICAL_RECEIPTS),
            ("material_exposure_cell_count", MAX_LOGICAL_RECEIPTS),
            ("material_transition_receipt_count", MAX_LOGICAL_RECEIPTS),
            ("castling_event_count", MAX_LOGICAL_RECEIPTS),
            ("largest_player_game_count", MAX_UNIQUE_GAMES),
            ("largest_player_game_share_ppm", PPM),
            ("largest_pair_game_count", MAX_UNIQUE_GAMES),
            ("largest_pair_game_share_ppm", PPM),
        ):
            minimum = 1 if name in {
                "source_bundle_count",
                "source_game_lineage_count",
                "source_unique_game_count",
                "source_replayable_game_count",
                "admitted_game_count",
                "player_game_count",
                "manifest_tracked_player_game_count",
                "player_count",
                "pair_count",
                "utc_day_count",
                "total_ply_count",
                "total_position_count",
                "binary_exposure_cell_count",
                "binary_transition_receipt_count",
                "material_exposure_cell_count",
                "material_transition_receipt_count",
                "castling_event_count",
                "largest_player_game_count",
                "largest_player_game_share_ppm",
                "largest_pair_game_count",
                "largest_pair_game_share_ppm",
            } else 0
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        _canonical_pairs(
            self.exclusion_reason_counts,
            "board-structure exclusion counts",
            keys=_EXCLUSION_REASONS,
            maximum=MAX_UNIQUE_GAMES,
            total=self.population_excluded_game_count + self.source_adapter_exclusion_count,
        )
        if self.source_unique_game_count != self.source_replayable_game_count + self.source_adapter_exclusion_count:
            raise BoardStructureExposureError("source unique games do not conserve adapter exclusions")
        if self.source_replayable_game_count != self.admitted_game_count + self.population_excluded_game_count:
            raise BoardStructureExposureError("replayable games do not conserve population exclusions")
        if self.player_game_count != 2 * self.admitted_game_count:
            raise BoardStructureExposureError("player-game coverage is not reciprocal")
        if (
            self.manifest_tracked_player_game_count
            != self.admitted_game_count + self.dual_tracked_game_count
            or self.opponent_only_player_game_count
            != self.admitted_game_count - self.dual_tracked_game_count
            or self.manifest_tracked_player_game_count + self.opponent_only_player_game_count
            != self.player_game_count
        ):
            raise BoardStructureExposureError("manifest tracking coverage is not conserved")
        expected_counts = {
            "binary_exposure_cell_count": self.player_game_count * len(BINARY_METRIC_CODES) * len(PHASE_CELLS),
            "binary_transition_receipt_count": self.player_game_count * len(BINARY_METRIC_CODES),
            "material_exposure_cell_count": self.player_game_count * len(PHASE_CELLS),
            "material_transition_receipt_count": self.player_game_count,
            "castling_event_count": self.player_game_count,
        }
        for name, expected in expected_counts.items():
            if getattr(self, name) != expected:
                raise BoardStructureExposureError(f"{name} is not exact")
        if self.largest_player_game_count > self.admitted_game_count or self.largest_pair_game_count > self.admitted_game_count:
            raise BoardStructureExposureError("coverage concentration count exceeds games")
        if self.largest_player_game_share_ppm != _ratio_ppm(self.largest_player_game_count, self.admitted_game_count):
            raise BoardStructureExposureError("largest player share is not exact")
        if self.largest_pair_game_share_ppm != _ratio_ppm(self.largest_pair_game_count, self.admitted_game_count):
            raise BoardStructureExposureError("largest pair share is not exact")
        if type(self.contract_version) is not str or self.contract_version != BOARD_STRUCTURE_COVERAGE_VERSION:
            raise BoardStructureExposureError("board-structure coverage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "admitted_game_count": self.admitted_game_count,
            "binary_exposure_cell_count": self.binary_exposure_cell_count,
            "binary_transition_receipt_count": self.binary_transition_receipt_count,
            "castling_event_count": self.castling_event_count,
            "contract_version": self.contract_version,
            "dual_tracked_game_count": self.dual_tracked_game_count,
            "exclusion_reason_counts": [[key, count] for key, count in self.exclusion_reason_counts],
            "largest_pair_game_count": self.largest_pair_game_count,
            "largest_pair_game_share_ppm": self.largest_pair_game_share_ppm,
            "largest_player_game_count": self.largest_player_game_count,
            "largest_player_game_share_ppm": self.largest_player_game_share_ppm,
            "manifest_tracked_player_game_count": self.manifest_tracked_player_game_count,
            "material_exposure_cell_count": self.material_exposure_cell_count,
            "material_transition_receipt_count": self.material_transition_receipt_count,
            "opponent_only_player_game_count": self.opponent_only_player_game_count,
            "no_decision_player_game_count": self.no_decision_player_game_count,
            "pair_count": self.pair_count,
            "player_count": self.player_count,
            "player_game_count": self.player_game_count,
            "population_excluded_game_count": self.population_excluded_game_count,
            "source_adapter_exclusion_count": self.source_adapter_exclusion_count,
            "source_bundle_count": self.source_bundle_count,
            "source_game_lineage_count": self.source_game_lineage_count,
            "source_replayable_game_count": self.source_replayable_game_count,
            "source_unique_game_count": self.source_unique_game_count,
            "total_ply_count": self.total_ply_count,
            "total_position_count": self.total_position_count,
            "utc_day_count": self.utc_day_count,
        }

    @property
    def coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(BOARD_STRUCTURE_COVERAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self.coverage_id, **self._content_mapping()}


def _claim_boundary(policy: BoardStructureExposurePolicy) -> dict[str, object]:
    return {
        "artifact_kind": "authenticated-engine-free-player-game-board-structure-exposure",
        "blockers": list(_BLOCKERS),
        "calibration_rows_constructed": False,
        "coefficients_fitted": False,
        "database_writes": 0,
        "decision_positions_or_transitions_claimed_independent": False,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "game_outcomes_projected": False,
        "holdout_consumed": False,
        "matchup_scores_emitted": False,
        "nested_content_ids_are_structural_not_replay_validated_public_claims": True,
        "network_requests": 0,
        "opening_labels_or_frequencies_projected": False,
        "postgame_ratings_projected": False,
        "probabilities_emitted": False,
        "psychological_causal_quality_or_intent_labels_emitted": False,
        "raw_source_ids_are_opaque_integrity_commitments": True,
        "silent_truncation_authorized": False,
        "source_replay_is_complete_within_frozen_bounds": True,
        "style_classification_emitted": False,
        "maximum_source_bundles": policy.maximum_source_bundles,
        "maximum_game_lineages": policy.maximum_game_lineages,
        "maximum_unique_games": policy.maximum_unique_games,
        "maximum_player_games": policy.maximum_player_games,
    }


@dataclass(frozen=True, slots=True)
class BoardStructureExposureEvidence:
    policy: BoardStructureExposurePolicy
    metric_registry: BoardStructureMetricRegistry
    source_projection: SourceProjection
    player_games: tuple[PlayerGameBoardStructureEvidence, ...]
    coverage: BoardStructureCoverage
    manifest_path: Path = field(repr=False, compare=False)
    contract_version: str = BOARD_STRUCTURE_EVIDENCE_VERSION

    def __post_init__(self) -> None:
        _validated_instance(self.policy, BoardStructureExposurePolicy, "board-structure policy")
        _validated_instance(self.metric_registry, BoardStructureMetricRegistry, "metric registry")
        if self.policy.metric_registry_id != self.metric_registry.registry_id:
            raise BoardStructureExposureError("policy and metric registry identities differ")
        _validated_instance(self.source_projection, SourceProjection, "source projection")
        bundles_by_id = {
            item.bundle_projection_id: item for item in self.source_projection.bundles
        }
        if (
            not isinstance(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
            or self.manifest_path != self.manifest_path.resolve(strict=False)
        ):
            raise BoardStructureExposureError("manifest path must be canonical absolute")
        if type(self.player_games) is not tuple or not self.player_games:
            raise BoardStructureExposureError("board-structure evidence requires player-games")
        for item in self.player_games:
            _validated_instance(item, PlayerGameBoardStructureEvidence, "player-game board structure")
            for lineage in item.source_lineages:
                bundle = bundles_by_id.get(lineage.bundle_projection_id)
                if (
                    bundle is None
                    or bundle.cohort_player_id != lineage.cohort_player_id
                    or bundle.json_acquisition_id != lineage.json_acquisition_id
                    or bundle.pgn_acquisition_id != lineage.pgn_acquisition_id
                    or bundle.json_retrieved_at_utc != lineage.json_retrieved_at_utc
                    or bundle.pgn_retrieved_at_utc != lineage.pgn_retrieved_at_utc
                ):
                    raise BoardStructureExposureError(
                        "player-game lineage differs from source projection"
                    )
        expected = tuple(
            sorted(
                self.player_games,
                key=lambda item: (item.event_start_utc, item.source_game_id, item.player_color),
            )
        )
        if self.player_games != expected or len({(item.source_game_id, item.player_color) for item in self.player_games}) != len(self.player_games):
            raise BoardStructureExposureError("player-games are not canonical and unique")
        by_game: dict[str, list[PlayerGameBoardStructureEvidence]] = {}
        for item in self.player_games:
            by_game.setdefault(item.source_game_id, []).append(item)
        for rows in by_game.values():
            if len(rows) != 2 or tuple(item.player_color for item in rows) != ("black", "white"):
                raise BoardStructureExposureError("every admitted game requires reciprocal color rows")
            black, white = rows
            if (
                black.player_id != white.opponent_id
                or white.player_id != black.opponent_id
                or black.unordered_pair_id != white.unordered_pair_id
                or black.source_neutral_facts_id != white.source_neutral_facts_id
                or black.source_lineages != white.source_lineages
                or black.source_available_at_utc != white.source_available_at_utc
                or black.operational_source_lineage_id != white.operational_source_lineage_id
                or black.player_manifest_tracked != white.opponent_manifest_tracked
                or black.opponent_manifest_tracked != white.player_manifest_tracked
                or black.castling_event.focal_player_event != white.castling_event.opponent_event
                or black.castling_event.opponent_event != white.castling_event.focal_player_event
                or black.castling_event.joint_category != white.castling_event.joint_category
            ):
                raise BoardStructureExposureError("reciprocal player-game rows disagree")
        _validated_instance(self.coverage, BoardStructureCoverage, "board-structure coverage")
        if (
            self.coverage.player_game_count != len(self.player_games)
            or self.coverage.admitted_game_count != len(by_game)
            or self.coverage.source_bundle_count != len(self.source_projection.bundles)
        ):
            raise BoardStructureExposureError("coverage differs from evidence content")
        if type(self.contract_version) is not str or self.contract_version != BOARD_STRUCTURE_EVIDENCE_VERSION:
            raise BoardStructureExposureError("board-structure evidence version is unsupported")
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_EVIDENCE_VERSION,
            "evidence_id",
            self._unchecked_content_mapping(),
        )
        if len(raw) > self.policy.maximum_artifact_bytes:
            raise BoardStructureExposureError("board-structure artifact exceeds byte bound")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": _claim_boundary(self.policy),
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "metric_registry": self.metric_registry.to_mapping(),
            "player_games": [item._mapping() for item in self.player_games],
            "policy": self.policy.to_mapping(),
            "source_projection": self.source_projection._mapping(),
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_board_structure_exposure_from_file(
                self.manifest_path,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_bytes = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_EVIDENCE_VERSION,
                "evidence_id",
                current,
            )
            _, rebuilt_bytes = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_EVIDENCE_VERSION,
                "evidence_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_bytes != rebuilt_bytes:
                raise BoardStructureExposureError(
                    "board-structure artifact differs from complete source replay"
                )
            return current
        except BoardStructureExposureError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise BoardStructureExposureError("board-structure evidence is structurally invalid") from exc

    @property
    def evidence_id(self) -> str:
        return semantic_id(BOARD_STRUCTURE_EVIDENCE_VERSION, self._validated_content_mapping())

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {"evidence_id": semantic_id(BOARD_STRUCTURE_EVIDENCE_VERSION, content), **content}


@dataclass(frozen=True, slots=True)
class _ReplayGameGroup:
    game: ValidatedPerformanceGame
    source_neutral_mapping: Mapping[str, object]
    integrity_mapping: Mapping[str, object]
    source_neutral_facts_id: str
    lineages: tuple[SourceLineage, ...]


def _source_neutral_mapping(game: ValidatedPerformanceGame) -> dict[str, object]:
    return {
        "canonical_game_url": game.canonical_game_url,
        "end_time_utc": utc_text(game.end_time_utc),
        "moves": list(game.uci_game.moves),
        "rated": game.rated,
        "rules": game.rules,
        "source_game_id": game.source_game_id,
        "start_time_source": game.start_time_source,
        "start_time_utc": utc_text(game.start_time_utc),
        "time_class": game.time_class,
        "time_control": game.time_control,
        "white_player_id": game.white_username.casefold(),
        "black_player_id": game.black_username.casefold(),
    }


def _source_integrity_mapping(game: ValidatedPerformanceGame) -> dict[str, object]:
    return {
        **_source_neutral_mapping(game),
        "black_rating_postgame_observed": game.black_rating_postgame_observed,
        "result": game.result,
        "white_rating_postgame_observed": game.white_rating_postgame_observed,
    }


def _bundle_projection(
    source: CohortSource,
    bundle: ValidatedPerformanceSourceBundle,
    trusted: TrustedChessComMonthBundle,
    *,
    player_id: str,
) -> SourceBundleProjection:
    json_retrieved = parse_utc_text(source.json_retrieved_at_utc, "manifest JSON retrieval")
    pgn_retrieved = parse_utc_text(source.pgn_retrieved_at_utc, "manifest PGN retrieval")
    if (
        trusted.username != player_id
        or trusted.year != source.year
        or trusted.month != source.month
        or trusted.bundle_id != source.bundle_id
        or trusted.json_acquisition_id != source.json_acquisition_id
        or trusted.pgn_acquisition_id != source.pgn_acquisition_id
        or trusted.json_content_hash != source.json_content_hash
        or trusted.pgn_content_hash != source.pgn_content_hash
        or trusted.json_retrieved_at_utc != json_retrieved
        or trusted.pgn_retrieved_at_utc != pgn_retrieved
        or trusted.game_count != source.game_count
        or trusted.json_parser_version != bundle.contract.json_parser_version
        or trusted.pgn_parser_version != bundle.contract.pgn_parser_version
        or trusted.trust_contract_version != bundle.contract.trust_contract_version
        or trusted.assessor_version != bundle.contract.assessor_version
        or (trusted.quarantined_source_game_count or 0)
        != bundle.quarantined_source_game_count
        or (trusted.json_quarantined_game_count or 0)
        != bundle.json_quarantined_game_count
        or (trusted.pgn_quarantined_game_count or 0)
        != bundle.pgn_quarantined_game_count
        or (
            trusted.json_raw_game_count
            if trusted.json_raw_game_count is not None
            else bundle.json_raw_game_count
        )
        != bundle.json_raw_game_count
        or (
            trusted.pgn_raw_game_count
            if trusted.pgn_raw_game_count is not None
            else bundle.pgn_raw_game_count
        )
        != bundle.pgn_raw_game_count
    ):
        raise BoardStructureExposureError(
            "manifest or validated replay differs from trusted source inventory"
        )
    if (
        bundle.username != player_id
        or bundle.year != source.year
        or bundle.month != source.month
        or bundle.bundle_id != source.bundle_id
        or bundle.json_acquisition_id != source.json_acquisition_id
        or bundle.pgn_acquisition_id != source.pgn_acquisition_id
        or bundle.admitted_standard_game_count != source.game_count
    ):
        raise BoardStructureExposureError("source bundle differs from exact manifest declaration")
    if any(
        game.json_source_retrieved_at_utc != json_retrieved
        or game.pgn_source_retrieved_at_utc != pgn_retrieved
        or game.json_parser_version != bundle.contract.json_parser_version
        or game.pgn_parser_version != bundle.contract.pgn_parser_version
        for game in bundle.games
    ):
        raise BoardStructureExposureError("source game differs from manifest clocks or parser contract")
    if bundle.quarantined_source_game_count != 0:
        raise BoardStructureExposureError(
            "source bundle contains quarantined games; complete v1 construction refuses"
        )
    contract = bundle.contract
    return SourceBundleProjection(
        cohort_player_id=player_id,
        source_year=source.year,
        source_month=source.month,
        source_bundle_id=source.bundle_id,
        json_acquisition_id=source.json_acquisition_id,
        pgn_acquisition_id=source.pgn_acquisition_id,
        json_content_sha256=source.json_content_hash,
        pgn_content_sha256=source.pgn_content_hash,
        json_retrieved_at_utc=json_retrieved,
        pgn_retrieved_at_utc=pgn_retrieved,
        source_contract_id=contract.contract_id,
        json_parser_version=contract.json_parser_version,
        pgn_parser_version=contract.pgn_parser_version,
        trust_contract_version=contract.trust_contract_version,
        assessor_version=contract.assessor_version,
        source_classifier_version=trusted.source_classifier_version,
        source_replay_strategy=contract.source_replay_strategy,
        source_scope=contract.source_scope,
        admitted_standard_game_count=bundle.admitted_standard_game_count,
        adapter_exclusion_count=len(bundle.exclusions),
        quarantined_source_game_count=bundle.quarantined_source_game_count,
    )


def _load_source_replay(
    manifest: CohortManifest,
    *,
    policy: BoardStructureExposurePolicy,
) -> tuple[
    SourceProjection,
    tuple[_ReplayGameGroup, ...],
    int,
    int,
]:
    source_rows = tuple(
        (player.username, player.store_path, source)
        for player in manifest.players
        for source in player.sources
    )
    if len(source_rows) > policy.maximum_source_bundles:
        raise BoardStructureExposureError("source bundle count exceeds policy; input was not truncated")
    declared_lineages = sum(source.game_count for _, _, source in source_rows)
    if declared_lineages > policy.maximum_game_lineages:
        raise BoardStructureExposureError("source game lineage count exceeds policy; input was not truncated")
    bundle_projections: list[SourceBundleProjection] = []
    groups: dict[str, tuple[ValidatedPerformanceGame, Mapping[str, object], Mapping[str, object], str, list[SourceLineage]]] = {}
    exclusions: dict[str, tuple[object, ...]] = {}
    for player_id, store_path, source in source_rows:
        try:
            trusted_inventory = read_trusted_chesscom_bundle_inventory(
                store_path,
                username=player_id,
                year=source.year,
                month=source.month,
                max_bundles=MAX_CHESSCOM_INVENTORY_BUNDLES,
            )
            if trusted_inventory.truncated:
                raise BoardStructureExposureError(
                    "trusted source inventory is truncated; exact bundle selection refused"
                )
            trusted_matches = tuple(
                item for item in trusted_inventory.bundles
                if item.bundle_id == source.bundle_id
            )
            if len(trusted_matches) != 1:
                raise BoardStructureExposureError(
                    "manifest bundle does not resolve once in trusted source inventory"
                )
            bundle = read_validated_performance_source_bundle(
                store_path,
                username=player_id,
                bundle_id=source.bundle_id,
            )
        except BoardStructureExposureError:
            raise
        except (
            ChessComInventoryError,
            PerformanceEvidenceError,
            DomainValidationError,
            OSError,
        ) as exc:
            raise BoardStructureExposureError("exact paired source bundle replay failed") from exc
        projection = _bundle_projection(
            source,
            bundle,
            trusted_matches[0],
            player_id=player_id,
        )
        bundle_projections.append(projection)
        for excluded in bundle.exclusions:
            projection_row = (
                excluded.canonical_game_url,
                excluded.start_time_utc,
                excluded.end_time_utc,
                excluded.reason_code,
            )
            if excluded.source_game_id in groups:
                raise BoardStructureExposureError("source game is both replayable and adapter-excluded")
            previous = exclusions.get(excluded.source_game_id)
            if previous is not None and previous != projection_row:
                raise BoardStructureExposureError("duplicate adapter exclusion disagrees across lineages")
            exclusions[excluded.source_game_id] = projection_row
        for game in bundle.games:
            if game.source_game_id in exclusions:
                raise BoardStructureExposureError("source game is both adapter-excluded and replayable")
            neutral = _source_neutral_mapping(game)
            integrity = _source_integrity_mapping(game)
            neutral_id = semantic_id(SOURCE_NEUTRAL_FACTS_VERSION, neutral)
            lineage = SourceLineage(
                cohort_player_id=player_id,
                bundle_projection_id=projection.bundle_projection_id,
                source_game_id=game.source_game_id,
                source_neutral_facts_id=neutral_id,
                json_acquisition_id=game.json_acquisition_id,
                pgn_acquisition_id=game.pgn_acquisition_id,
                json_retrieved_at_utc=game.json_source_retrieved_at_utc,
                pgn_retrieved_at_utc=game.pgn_source_retrieved_at_utc,
                game_end_utc=game.end_time_utc,
                source_available_at_utc=max(
                    game.end_time_utc,
                    game.json_source_retrieved_at_utc,
                    game.pgn_source_retrieved_at_utc,
                ),
            )
            previous = groups.get(game.source_game_id)
            if previous is None:
                groups[game.source_game_id] = (game, neutral, integrity, neutral_id, [lineage])
            else:
                _, prior_neutral, prior_integrity, prior_id, prior_lineages = previous
                if neutral != prior_neutral or integrity != prior_integrity or neutral_id != prior_id:
                    raise BoardStructureExposureError(
                        "duplicate source game disagrees on source-neutral or integrity facts"
                    )
                if lineage.lineage_id in {item.lineage_id for item in prior_lineages}:
                    raise BoardStructureExposureError("source replay duplicates a game lineage")
                prior_lineages.append(lineage)
    if len(groups) + len(exclusions) > policy.maximum_unique_games:
        raise BoardStructureExposureError("unique source games exceed policy; input was not truncated")
    if not groups:
        raise BoardStructureExposureError("source replay yields no standard initial-position games")
    replay_groups = tuple(
        _ReplayGameGroup(
            game=value[0],
            source_neutral_mapping=value[1],
            integrity_mapping=value[2],
            source_neutral_facts_id=value[3],
            lineages=tuple(sorted(value[4], key=lambda item: item.lineage_id)),
        )
        for _, value in sorted(
            groups.items(),
            key=lambda item: (
                item[1][0].start_time_utc,
                item[0],
            ),
        )
    )
    source_projection = SourceProjection(
        cohort_key=manifest.cohort_key,
        tracked_player_ids=tuple(player.username for player in manifest.players),
        bundles=tuple(
            sorted(
                bundle_projections,
                key=lambda item: (
                    item.cohort_player_id,
                    item.source_year,
                    item.source_month,
                    item.source_bundle_id,
                ),
            )
        ),
    )
    return source_projection, replay_groups, len(exclusions), declared_lineages


def _population_exclusion(
    game: ValidatedPerformanceGame,
    policy: BoardStructureExposurePolicy,
) -> str | None:
    if game.rules != policy.rules:
        raise BoardStructureExposureError("validated source unexpectedly contains nonstandard rules")
    if not game.rated:
        return "unrated"
    if game.time_class != policy.time_class:
        return "time_class_not_blitz"
    if game.time_control != policy.time_control:
        return "time_control_not_exact_180"
    return None


def _sides(position: PositionFacts, color: str) -> tuple[SidePositionFacts, SidePositionFacts]:
    return (position.white, position.black) if color == "white" else (position.black, position.white)


def _binary_state(position: PositionFacts, *, color: str, metric_code: str) -> bool:
    own, opponent = _sides(position, color)
    if metric_code == "both_queens_absent":
        return own.queens == 0 and opponent.queens == 0
    if metric_code == "own_passed_pawn_present":
        return own.passed_pawns >= 1
    if metric_code == "own_isolated_pawn_present":
        return own.isolated_pawns >= 1
    if metric_code == "own_doubled_pawn_excess_present":
        return own.doubled_pawn_excess >= 1
    if metric_code == "own_two_or_more_bishops_present":
        return own.bishops >= 2
    raise BoardStructureExposureError("binary state metric is unsupported")


def _material_delta(position: PositionFacts, *, color: str) -> int:
    own, opponent = _sides(position, color)
    return own.material_points - opponent.material_points


def _material_state(position: PositionFacts, *, color: str) -> str:
    delta = _material_delta(position, color=color)
    return "ahead" if delta > 0 else "behind" if delta < 0 else "equal"


def _binary_exposure_receipt(
    metric_code: str,
    phase: str,
    positions: Sequence[PositionFacts],
    *,
    color: str,
) -> BinaryDecisionExposure:
    selected = tuple(
        position for position in positions
        if phase == "all" or position.phase == phase
    )
    if not selected:
        return BinaryDecisionExposure(
            metric_code=metric_code,
            phase=phase,
            status="not_applicable",
            reason_code="no_player_decisions_in_phase",
            opportunity_count=0,
            exposed_count=None,
            exposure_ppm=None,
        )
    exposed = sum(_binary_state(position, color=color, metric_code=metric_code) for position in selected)
    return BinaryDecisionExposure(
        metric_code=metric_code,
        phase=phase,
        status="observed",
        reason_code=None,
        opportunity_count=len(selected),
        exposed_count=exposed,
        exposure_ppm=_ratio_ppm(exposed, len(selected)),
    )


def _conditional_rate(
    kind: str,
    *,
    transition_count: int,
    opportunity_count: int,
    event_count: int,
) -> ConditionalTransitionRate:
    if opportunity_count > 0:
        return ConditionalTransitionRate(
            kind=kind,
            status="observed",
            reason_code=None,
            opportunity_count=opportunity_count,
            event_count=event_count,
            event_ppm=_ratio_ppm(event_count, opportunity_count),
        )
    reason = (
        "no_actor_move_transitions"
        if transition_count == 0
        else "no_unexposed_origin_transitions"
        if kind == "entry"
        else "no_exposed_origin_transitions"
    )
    return ConditionalTransitionRate(
        kind=kind,
        status="not_applicable",
        reason_code=reason,
        opportunity_count=0,
        event_count=None,
        event_ppm=None,
    )


def _binary_transition_actor(
    metric_code: str,
    actor: str,
    transitions: Sequence[tuple[PositionFacts, PositionFacts, str]],
    *,
    color: str,
) -> BinaryTransitionActor:
    actor_color = color if actor == "focal_player" else "black" if color == "white" else "white"
    counts = {key: 0 for key in BINARY_MATRIX_CELLS}
    for before, after, mover in transitions:
        if mover != actor_color:
            continue
        before_state = _binary_state(before, color=color, metric_code=metric_code)
        after_state = _binary_state(after, color=color, metric_code=metric_code)
        counts[f"{'true' if before_state else 'false'}_{'true' if after_state else 'false'}"] += 1
    total = sum(counts.values())
    entry_denominator = counts["false_false"] + counts["false_true"]
    exit_denominator = counts["true_false"] + counts["true_true"]
    return BinaryTransitionActor(
        actor=actor,
        transition_count=total,
        matrix_counts=tuple((key, counts[key]) for key in BINARY_MATRIX_CELLS),
        entry=_conditional_rate(
            "entry",
            transition_count=total,
            opportunity_count=entry_denominator,
            event_count=counts["false_true"],
        ),
        exit=_conditional_rate(
            "exit",
            transition_count=total,
            opportunity_count=exit_denominator,
            event_count=counts["true_false"],
        ),
    )


def _material_exposure_receipt(
    phase: str,
    positions: Sequence[PositionFacts],
    *,
    color: str,
) -> MaterialDecisionExposure:
    selected = tuple(
        position for position in positions
        if phase == "all" or position.phase == phase
    )
    if not selected:
        return MaterialDecisionExposure(
            phase=phase,
            status="not_applicable",
            reason_code="no_player_decisions_in_phase",
            decision_count=0,
            ahead_count=None,
            equal_count=None,
            behind_count=None,
            signed_delta_sum=None,
            minimum_delta=None,
            maximum_delta=None,
        )
    deltas = tuple(_material_delta(position, color=color) for position in selected)
    return MaterialDecisionExposure(
        phase=phase,
        status="observed",
        reason_code=None,
        decision_count=len(selected),
        ahead_count=sum(value > 0 for value in deltas),
        equal_count=sum(value == 0 for value in deltas),
        behind_count=sum(value < 0 for value in deltas),
        signed_delta_sum=sum(deltas),
        minimum_delta=min(deltas),
        maximum_delta=max(deltas),
    )


def _material_transition_actor(
    actor: str,
    transitions: Sequence[tuple[PositionFacts, PositionFacts, str]],
    *,
    color: str,
) -> MaterialTransitionActor:
    actor_color = color if actor == "focal_player" else "black" if color == "white" else "white"
    counts = {key: 0 for key in MATERIAL_MATRIX_CELLS}
    for before, after, mover in transitions:
        if mover == actor_color:
            counts[f"{_material_state(before, color=color)}_{_material_state(after, color=color)}"] += 1
    total = sum(counts.values())
    return MaterialTransitionActor(
        actor=actor,
        transition_count=total,
        matrix_counts=tuple((key, counts[key]) for key in MATERIAL_MATRIX_CELLS),
    )


def _castling_state(
    color: str,
    transitions: Sequence[tuple[PositionFacts, PositionFacts, str]],
) -> str:
    events: list[str] = []
    for before, after, mover in transitions:
        if mover != color:
            continue
        before_side, _ = _sides(before, color)
        after_side, _ = _sides(after, color)
        if before_side.castling_status != after_side.castling_status and after_side.castling_status in {
            "castled_kingside",
            "castled_queenside",
        }:
            events.append("kingside" if after_side.castling_status == "castled_kingside" else "queenside")
    if len(events) > 1:
        raise BoardStructureExposureError("legal replay contains multiple castling completions")
    return events[0] if events else "not_castled"


def _side_fact_mapping(value: SidePositionFacts) -> dict[str, object]:
    return {name: getattr(value, name) for name in value.__dataclass_fields__}


def _position_sequence_sha256(positions: Sequence[PositionFacts]) -> str:
    return _sha_mapping(
        [
            {
                "black": _side_fact_mapping(position.black),
                "phase": position.phase,
                "phase_rule": position.phase_rule,
                "position_id": position.position_id,
                "position_index": position.position_index,
                "replay_state_id": position.replay_state_id,
                "side_to_move": position.side_to_move,
                "white": _side_fact_mapping(position.white),
            }
            for position in positions
        ]
    )


def _derive_player_game(
    group: _ReplayGameGroup,
    positions: tuple[PositionFacts, ...],
    *,
    color: str,
    tracked_players: set[str],
    policy: BoardStructureExposurePolicy,
) -> PlayerGameBoardStructureEvidence:
    game = group.game
    player_id = (game.white_username if color == "white" else game.black_username).casefold()
    opponent_id = (game.black_username if color == "white" else game.white_username).casefold()
    decision_positions = tuple(
        position for position in positions[:-1] if position.side_to_move == color
    )
    transitions = tuple(
        (positions[index], positions[index + 1], positions[index].side_to_move)
        for index in range(len(positions) - 1)
    )
    binary_exposures = tuple(
        _binary_exposure_receipt(metric, phase, decision_positions, color=color)
        for metric in BINARY_METRIC_CODES
        for phase in PHASE_CELLS
    )
    binary_transitions = tuple(
        BinaryStructureTransition(
            metric_code=metric,
            actors=tuple(
                _binary_transition_actor(metric, actor, transitions, color=color)
                for actor in ACTORS
            ),
        )
        for metric in BINARY_METRIC_CODES
    )
    material_exposures = tuple(
        _material_exposure_receipt(phase, decision_positions, color=color)
        for phase in PHASE_CELLS
    )
    material_transition = MaterialRelationTransition(
        actors=tuple(
            _material_transition_actor(actor, transitions, color=color)
            for actor in ACTORS
        )
    )
    focal_castling = _castling_state(color, transitions)
    opponent_color = "black" if color == "white" else "white"
    opponent_castling = _castling_state(opponent_color, transitions)
    joint = (
        "one_or_both_not_castled"
        if "not_castled" in {focal_castling, opponent_castling}
        else "same_wing"
        if focal_castling == opponent_castling
        else "opposite_wing"
    )
    chosen = min(group.lineages, key=lambda item: (item.source_available_at_utc, item.lineage_id))
    return PlayerGameBoardStructureEvidence(
        source_game_id=game.source_game_id,
        source_neutral_facts_id=group.source_neutral_facts_id,
        source_lineages=group.lineages,
        operational_source_lineage_id=chosen.lineage_id,
        unordered_pair_id=semantic_id(
            "chess-unordered-player-pair-v1",
            {"players": sorted((player_id, opponent_id))},
        ),
        utc_day=game.start_time_utc.date().isoformat(),
        player_manifest_tracked=player_id in tracked_players,
        opponent_manifest_tracked=opponent_id in tracked_players,
        player_id=player_id,
        opponent_id=opponent_id,
        player_color=color,
        event_start_utc=game.start_time_utc,
        game_end_utc=game.end_time_utc,
        retrospective_available_after_utc=game.end_time_utc,
        source_available_at_utc=chosen.source_available_at_utc,
        rules=game.rules,
        rated=game.rated,
        time_class=game.time_class,
        time_control=game.time_control,
        normalized_control_id=policy.normalized_control_id,
        classifier_version=CHESS_POSITION_CLASSIFIER_VERSION,
        position_id_version=CHESS_POSITION_ID_VERSION,
        replay_state_id_version=CHESS_REPLAY_STATE_ID_VERSION,
        phase_rule_ids=tuple(sorted({position.phase_rule for position in positions})),
        ply_count=len(game.uci_game.moves),
        source_position_count=len(positions),
        player_move_count=sum(mover == color for _, _, mover in transitions),
        opponent_move_count=sum(mover != color for _, _, mover in transitions),
        uci_mainline_sha256=_sha_mapping(list(game.uci_game.moves)),
        position_sequence_sha256=_position_sequence_sha256(positions),
        binary_exposures=binary_exposures,
        binary_transitions=binary_transitions,
        material_exposures=material_exposures,
        material_transition=material_transition,
        castling_event=CastlingCompletionEvent(
            focal_player_event=focal_castling,
            opponent_event=opponent_castling,
            joint_category=joint,
        ),
    )


def _coverage(
    source_projection: SourceProjection,
    replay_groups: tuple[_ReplayGameGroup, ...],
    *,
    source_adapter_exclusion_count: int,
    source_game_lineage_count: int,
    admitted_groups: tuple[_ReplayGameGroup, ...],
    player_games: tuple[PlayerGameBoardStructureEvidence, ...],
    exclusion_counts: Mapping[str, int],
) -> BoardStructureCoverage:
    player_counts: dict[str, int] = {}
    for item in player_games:
        player_counts[item.player_id] = player_counts.get(item.player_id, 0) + 1
    first_rows = tuple(item for item in player_games if item.player_color == "black")
    pair_counts: dict[str, int] = {}
    for item in first_rows:
        pair_counts[item.unordered_pair_id] = pair_counts.get(item.unordered_pair_id, 0) + 1
    tracked = sum(item.player_manifest_tracked for item in player_games)
    dual = sum(
        row.player_manifest_tracked and row.opponent_manifest_tracked
        for row in first_rows
    )
    admitted_count = len(admitted_groups)
    return BoardStructureCoverage(
        source_bundle_count=len(source_projection.bundles),
        source_game_lineage_count=source_game_lineage_count,
        source_unique_game_count=len(replay_groups) + source_adapter_exclusion_count,
        source_replayable_game_count=len(replay_groups),
        source_adapter_exclusion_count=source_adapter_exclusion_count,
        admitted_game_count=admitted_count,
        population_excluded_game_count=len(replay_groups) - admitted_count,
        exclusion_reason_counts=tuple(
            (reason, exclusion_counts.get(reason, 0)) for reason in _EXCLUSION_REASONS
        ),
        player_game_count=len(player_games),
        no_decision_player_game_count=sum(item.player_move_count == 0 for item in player_games),
        manifest_tracked_player_game_count=tracked,
        opponent_only_player_game_count=len(player_games) - tracked,
        dual_tracked_game_count=dual,
        player_count=len(player_counts),
        pair_count=len(pair_counts),
        utc_day_count=len({item.utc_day for item in first_rows}),
        total_ply_count=sum(group.game.uci_game.moves.__len__() for group in admitted_groups),
        total_position_count=sum(len(group.game.uci_game.moves) + 1 for group in admitted_groups),
        binary_exposure_cell_count=len(player_games) * len(BINARY_METRIC_CODES) * len(PHASE_CELLS),
        binary_transition_receipt_count=len(player_games) * len(BINARY_METRIC_CODES),
        material_exposure_cell_count=len(player_games) * len(PHASE_CELLS),
        material_transition_receipt_count=len(player_games),
        castling_event_count=len(player_games),
        largest_player_game_count=max(player_counts.values()),
        largest_player_game_share_ppm=_ratio_ppm(max(player_counts.values()), admitted_count),
        largest_pair_game_count=max(pair_counts.values()),
        largest_pair_game_share_ppm=_ratio_ppm(max(pair_counts.values()), admitted_count),
    )


def _build_board_structure_exposure_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureExposurePolicy,
) -> BoardStructureExposureEvidence:
    if type(policy) is not BoardStructureExposurePolicy:
        raise BoardStructureExposureError("board-structure builder requires exact typed policy")
    policy.__post_init__()
    if (
        not isinstance(manifest_path, Path)
        or not manifest_path.is_absolute()
        or manifest_path != manifest_path.resolve(strict=False)
    ):
        raise BoardStructureExposureError("manifest path must be canonical absolute")
    try:
        manifest = load_cohort_manifest(manifest_path)
    except (DomainValidationError, OSError) as exc:
        raise BoardStructureExposureError("cohort manifest replay failed") from exc
    try:
        source_projection, replay_groups, adapter_exclusion_count, lineage_count = _load_source_replay(
            manifest,
            policy=policy,
        )
    except BoardStructureExposureError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureExposureError("source replay is structurally invalid") from exc
    source_plies = sum(len(group.game.uci_game.moves) for group in replay_groups)
    source_positions = source_plies + len(replay_groups)
    if source_plies > policy.maximum_plies or source_positions > policy.maximum_positions:
        raise BoardStructureExposureError("source replay positions exceed policy; input was not truncated")
    exclusion_counts = {reason: 0 for reason in _EXCLUSION_REASONS}
    exclusion_counts["unsupported_nonstandard_start_position"] = adapter_exclusion_count
    admitted: list[_ReplayGameGroup] = []
    player_games: list[PlayerGameBoardStructureEvidence] = []
    tracked_players = set(source_projection.tracked_player_ids)
    for group in replay_groups:
        reason = _population_exclusion(group.game, policy)
        if reason is not None:
            exclusion_counts[reason] += 1
            continue
        try:
            positions = replay_uci_positions(
                group.game.uci_game.moves,
                match_id=group.game.source_game_id,
            )
        except DomainValidationError as exc:
            raise BoardStructureExposureError("legal UCI board replay failed") from exc
        for color in ("black", "white"):
            player_games.append(
                _derive_player_game(
                    group,
                    positions,
                    color=color,
                    tracked_players=tracked_players,
                    policy=policy,
                )
            )
        admitted.append(group)
    if not admitted:
        raise BoardStructureExposureError("exact rated 3+0 population admits no games")
    output = tuple(
        sorted(
            player_games,
            key=lambda item: (item.event_start_utc, item.source_game_id, item.player_color),
        )
    )
    if len(output) > policy.maximum_player_games:
        raise BoardStructureExposureError("player-game count exceeds policy; input was not truncated")
    admitted_tuple = tuple(admitted)
    coverage = _coverage(
        source_projection,
        replay_groups,
        source_adapter_exclusion_count=adapter_exclusion_count,
        source_game_lineage_count=lineage_count,
        admitted_groups=admitted_tuple,
        player_games=output,
        exclusion_counts=exclusion_counts,
    )
    return BoardStructureExposureEvidence(
        policy=policy,
        metric_registry=DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
        source_projection=source_projection,
        player_games=output,
        coverage=coverage,
        manifest_path=manifest_path,
    )


def build_board_structure_exposure_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureExposurePolicy = DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
) -> BoardStructureExposureEvidence:
    """Build bounded engine-free player-game board-structure evidence without writes."""

    return _build_board_structure_exposure_from_file(manifest_path, policy=policy)


def render_board_structure_exposure_bytes(value: BoardStructureExposureEvidence) -> bytes:
    """Fresh-replay and canonically render one root public evidence artifact."""

    if type(value) is not BoardStructureExposureEvidence:
        raise BoardStructureExposureError("board-structure render requires exact typed evidence")
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_EVIDENCE_VERSION,
            "evidence_id",
            content,
        )
    except (TypeError, ValueError) as exc:
        raise BoardStructureExposureError("board-structure evidence cannot be canonically rendered") from exc
    if not 1 <= len(raw) <= value.policy.maximum_artifact_bytes:
        raise BoardStructureExposureError("board-structure artifact exceeds output byte bound")
    return raw


def _json_depth_preflight(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise BoardStructureExposureError("board-structure JSON exceeds depth bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureExposureError("board-structure bytes are not valid JSON")
    if depth != 0 or in_string:
        raise BoardStructureExposureError("board-structure bytes are not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureExposureError(f"board-structure JSON duplicates key: {key}")
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise BoardStructureExposureError("board-structure JSON integer exceeds digit bound")
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureExposureError("board-structure JSON floats are unsupported")


def _reject_constant(value: str) -> object:
    raise BoardStructureExposureError(f"board-structure JSON constant is unsupported: {value}")


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureExposureError(f"{label} has an unsupported schema")
    return value


def _parse_policy(value: object) -> BoardStructureExposurePolicy:
    mapping = _exact_mapping(
        value,
        {"policy_id", *BoardStructureExposurePolicy.__dataclass_fields__},
        "board-structure policy",
    )
    try:
        policy = BoardStructureExposurePolicy(
            **{
                name: mapping[name]
                for name in BoardStructureExposurePolicy.__dataclass_fields__
            }
        )
    except (TypeError, ValueError) as exc:
        raise BoardStructureExposureError("board-structure policy is invalid") from exc
    if policy.to_mapping() != mapping:
        raise BoardStructureExposureError("board-structure policy identity is invalid")
    return policy


def validate_board_structure_exposure_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
) -> BoardStructureExposureEvidence:
    """Validate canonical bytes through a fresh complete manifest/source replay."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_ARTIFACT_BYTES:
        raise BoardStructureExposureError("board-structure bytes are missing or excessive")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureExposureError("board-structure bytes must be UTF-8") from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except BoardStructureExposureError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureExposureError("board-structure bytes are not valid bounded JSON") from None
    root = _exact_mapping(
        payload,
        {
            "claim_boundary",
            "contract_version",
            "coverage",
            "evidence_id",
            "metric_registry",
            "player_games",
            "policy",
            "source_projection",
        },
        "board-structure root",
    )
    policy = _parse_policy(root["policy"])
    if len(raw) > policy.maximum_artifact_bytes:
        raise BoardStructureExposureError("board-structure bytes exceed policy bound")
    if (
        type(root["contract_version"]) is not str
        or root["contract_version"] != BOARD_STRUCTURE_EVIDENCE_VERSION
    ):
        raise BoardStructureExposureError("board-structure root version is unsupported")
    _identifier(root["evidence_id"], "board-structure evidence ID", prefix=BOARD_STRUCTURE_EVIDENCE_VERSION)
    if root["metric_registry"] != DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.to_mapping():
        raise BoardStructureExposureError("board-structure bytes contain an unsupported metric registry")
    if root["claim_boundary"] != _claim_boundary(policy):
        raise BoardStructureExposureError("board-structure claim boundary is invalid")
    player_games = root["player_games"]
    if (
        not isinstance(player_games, list)
        or not 2 <= len(player_games) <= policy.maximum_player_games
        or any(type(item) is not dict for item in player_games)
    ):
        raise BoardStructureExposureError("board-structure player-games are not bounded objects")
    if type(root["coverage"]) is not dict or type(root["source_projection"]) is not dict:
        raise BoardStructureExposureError("board-structure nested roots must be objects")
    content_without_id = {key: value for key, value in root.items() if key != "evidence_id"}
    if root["evidence_id"] != semantic_id(BOARD_STRUCTURE_EVIDENCE_VERSION, content_without_id):
        raise BoardStructureExposureError("board-structure evidence identity is invalid")
    rebuilt = _build_board_structure_exposure_from_file(manifest_path, policy=policy)
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "evidence_id": semantic_id(BOARD_STRUCTURE_EVIDENCE_VERSION, content),
        **content,
    }
    if root != expected:
        raise BoardStructureExposureError(
            "board-structure bytes differ from complete manifest/source replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_EVIDENCE_VERSION,
        "evidence_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureExposureError("board-structure bytes are not canonical")
    return rebuilt


__all__ = [
    "ACTORS",
    "BINARY_METRIC_CODES",
    "BOARD_STRUCTURE_EVIDENCE_VERSION",
    "BOARD_STRUCTURE_POLICY_VERSION",
    "BoardStructureCoverage",
    "BoardStructureExposureError",
    "BoardStructureExposureEvidence",
    "BoardStructureExposurePolicy",
    "BoardStructureMetricDefinition",
    "BoardStructureMetricRegistry",
    "BinaryDecisionExposure",
    "BinaryStructureTransition",
    "BinaryTransitionActor",
    "CASTLING_METRIC_CODE",
    "CastlingCompletionEvent",
    "ConditionalTransitionRate",
    "DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY",
    "DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY",
    "MATERIAL_METRIC_CODE",
    "MaterialDecisionExposure",
    "MaterialRelationTransition",
    "MaterialTransitionActor",
    "PHASE_CELLS",
    "PlayerGameBoardStructureEvidence",
    "SourceBundleProjection",
    "SourceLineage",
    "SourceProjection",
    "build_board_structure_exposure_from_file",
    "render_board_structure_exposure_bytes",
    "validate_board_structure_exposure_bytes",
]
