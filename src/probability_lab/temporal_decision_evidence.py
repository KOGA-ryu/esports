"""Replay-safe, descriptive temporal-decision evidence for standard chess.

This module joins the existing source-neutral clock replay with mechanical board
facts.  It deliberately stops before player-relative normalization, episode
interpretation, engine-quality joins, forecasting, or psychological labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Final

from probability_lab.canonical import _identified_canonical_json_bytes, semantic_id
from probability_lab.chess_classification import (
    MAX_STANDARD_LEGAL_MOVES,
    legal_uci_moves,
    replay_uci_positions,
)
from probability_lab.clock_evidence import (
    CLOCK_EVIDENCE_CONTRACT_VERSION,
    MAX_CLOCK_BATCH_PLIES,
    MAX_CLOCK_GAMES,
    MAX_CLOCK_SOURCE_BYTES,
    ClockEvidenceBatch,
    ClockEvidenceError,
    ClockEvidencePolicy,
    build_clock_evidence_batch,
)
from probability_lab.domain import DomainValidationError


TEMPORAL_FEATURE_DEFINITION_VERSION: Final = "chess-temporal-feature-definition-v1"
TEMPORAL_FEATURE_REGISTRY_VERSION: Final = "chess-temporal-feature-registry-v1"
TEMPORAL_DECISION_POLICY_VERSION: Final = "chess-temporal-decision-policy-v1"
TEMPORAL_DECISION_OBSERVATION_VERSION: Final = (
    "chess-temporal-decision-observation-v1"
)
TEMPORAL_GAME_EVIDENCE_VERSION: Final = "chess-temporal-game-evidence-v1"
TEMPORAL_EVIDENCE_COVERAGE_VERSION: Final = "chess-temporal-evidence-coverage-v1"
TEMPORAL_DECISION_EVIDENCE_VERSION: Final = "chess-temporal-decision-evidence-v1"

MAX_TEMPORAL_TEXT_BYTES: Final = 1_024
MAX_TEMPORAL_OUTPUT_BYTES: Final = 128 * 1024 * 1024
MAX_TEMPORAL_JSON_DEPTH: Final = 32
MAX_TEMPORAL_JSON_INTEGER_DIGITS: Final = 19
MAX_CLOCK_MILLISECONDS: Final = 7 * 24 * 60 * 60 * 1_000
PPM: Final = 1_000_000

_ELAPSED_STATUSES: Final = frozenset(
    {
        "observed_emt",
        "derived_clock_difference",
        "derived_clock_difference_rounded_zero",
        "missing_clock_annotation",
        "missing_prior_clock",
        "missing_time_control",
        "missing_time_control_stage",
        "not_applicable_untimed",
        "unsupported_hourglass",
        "clock_increase_unreconciled",
    }
)


class TemporalDecisionEvidenceError(DomainValidationError):
    """Temporal evidence, policy, source replay, or canonical bytes are invalid."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise TemporalDecisionEvidenceError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _optional_integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
    maximum: int = MAX_CLOCK_MILLISECONDS,
) -> int | None:
    if value is None:
        return None
    return _integer(value, label, minimum=minimum, maximum=maximum)


def _text(value: object, label: str, *, maximum: int = MAX_TEMPORAL_TEXT_BYTES) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(value.encode("utf-8")) > maximum
    ):
        raise TemporalDecisionEvidenceError(f"{label} is not bounded canonical text")
    return value


def _semantic_identifier(value: object, label: str, prefix: str) -> str:
    text = _text(value, label)
    if not text.startswith(prefix + ":") or len(text) != len(prefix) + 65:
        raise TemporalDecisionEvidenceError(f"{label} is malformed")
    digest = text.rsplit(":", 1)[1]
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise TemporalDecisionEvidenceError(f"{label} is malformed")
    return text


def _validate_instance(value: object, expected_type: type, label: str) -> None:
    if type(value) is not expected_type:
        raise TemporalDecisionEvidenceError(f"{label} must be exact typed")
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except TemporalDecisionEvidenceError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError):
        raise TemporalDecisionEvidenceError(f"{label} is structurally invalid") from None


def _canonical_count_pairs(
    value: object,
    label: str,
    *,
    total: int,
) -> tuple[tuple[str, int], ...]:
    if type(value) is not tuple or not value:
        raise TemporalDecisionEvidenceError(f"{label} must be a non-empty tuple")
    output: list[tuple[str, int]] = []
    for item in value:
        if type(item) is not tuple or len(item) != 2:
            raise TemporalDecisionEvidenceError(f"{label} contains a malformed pair")
        key = _text(item[0], f"{label} key")
        count = _integer(item[1], f"{label} count", minimum=0, maximum=total)
        output.append((key, count))
    result = tuple(output)
    if result != tuple(sorted(result)) or len({key for key, _ in result}) != len(result):
        raise TemporalDecisionEvidenceError(f"{label} must be canonical and unique")
    if sum(count for _, count in result) != total:
        raise TemporalDecisionEvidenceError(f"{label} does not partition its total")
    return result


@dataclass(frozen=True, slots=True)
class TemporalFeatureDefinition:
    feature_name: str
    value_kind: str
    unit: str
    opportunity_rule: str
    availability_clock: str
    missingness_rule: str
    claim_scope: str
    maturity_status: str = "raw-evidence"
    uses_game_outcome: bool = False
    psychological_interpretation_authorized: bool = False
    contract_version: str = TEMPORAL_FEATURE_DEFINITION_VERSION

    def __post_init__(self) -> None:
        _text(self.feature_name, "temporal feature name")
        if self.value_kind not in {
            "categorical",
            "nullable-integer-count",
            "nullable-integer-milliseconds",
        }:
            raise TemporalDecisionEvidenceError("temporal feature value kind is unsupported")
        if self.unit not in {"category", "count", "milliseconds"}:
            raise TemporalDecisionEvidenceError("temporal feature unit is unsupported")
        for value, label in (
            (self.opportunity_rule, "temporal opportunity rule"),
            (self.availability_clock, "temporal availability clock"),
            (self.missingness_rule, "temporal missingness rule"),
            (self.claim_scope, "temporal claim scope"),
        ):
            _text(value, label)
        if self.maturity_status != "raw-evidence":
            raise TemporalDecisionEvidenceError("temporal feature maturity is unsupported")
        if type(self.uses_game_outcome) is not bool or self.uses_game_outcome:
            raise TemporalDecisionEvidenceError("raw temporal features must be outcome-blind")
        if (
            type(self.psychological_interpretation_authorized) is not bool
            or self.psychological_interpretation_authorized
        ):
            raise TemporalDecisionEvidenceError(
                "raw temporal features cannot authorize psychological interpretation"
            )
        if self.contract_version != TEMPORAL_FEATURE_DEFINITION_VERSION:
            raise TemporalDecisionEvidenceError("temporal feature version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "availability_clock": self.availability_clock,
            "claim_scope": self.claim_scope,
            "contract_version": self.contract_version,
            "feature_name": self.feature_name,
            "maturity_status": self.maturity_status,
            "missingness_rule": self.missingness_rule,
            "opportunity_rule": self.opportunity_rule,
            "psychological_interpretation_authorized": (
                self.psychological_interpretation_authorized
            ),
            "unit": self.unit,
            "uses_game_outcome": self.uses_game_outcome,
            "value_kind": self.value_kind,
        }

    @property
    def definition_id(self) -> str:
        _validate_instance(self, TemporalFeatureDefinition, "temporal feature definition")
        return semantic_id(TEMPORAL_FEATURE_DEFINITION_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, TemporalFeatureDefinition, "temporal feature definition")
        return {"definition_id": self.definition_id, **self._content_mapping()}


def _raw_definition(
    feature_name: str,
    value_kind: str,
    unit: str,
    availability_clock: str,
    missingness_rule: str,
    claim_scope: str,
) -> TemporalFeatureDefinition:
    return TemporalFeatureDefinition(
        feature_name=feature_name,
        value_kind=value_kind,
        unit=unit,
        opportunity_rule="one-recorded-legal-mainline-decision-v1",
        availability_clock=availability_clock,
        missingness_rule=missingness_rule,
        claim_scope=claim_scope,
    )


@dataclass(frozen=True, slots=True)
class TemporalFeatureRegistry:
    definitions: tuple[TemporalFeatureDefinition, ...]
    contract_version: str = TEMPORAL_FEATURE_REGISTRY_VERSION

    def __post_init__(self) -> None:
        if type(self.definitions) is not tuple or not 1 <= len(self.definitions) <= 32:
            raise TemporalDecisionEvidenceError(
                "temporal feature registry must be a bounded tuple"
            )
        for item in self.definitions:
            _validate_instance(item, TemporalFeatureDefinition, "temporal feature definition")
        names = tuple(item.feature_name for item in self.definitions)
        if names != tuple(sorted(set(names))):
            raise TemporalDecisionEvidenceError(
                "temporal feature definitions must be canonical and unique"
            )
        if self.contract_version != TEMPORAL_FEATURE_REGISTRY_VERSION:
            raise TemporalDecisionEvidenceError("temporal feature registry is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "coefficients_retained": False,
                "descriptive_raw_evidence_only": True,
                "game_outcomes_used": False,
                "psychological_interpretation_authorized": False,
            },
            "contract_version": self.contract_version,
            "definitions": [item.to_mapping() for item in self.definitions],
        }

    @property
    def registry_id(self) -> str:
        _validate_instance(self, TemporalFeatureRegistry, "temporal feature registry")
        return semantic_id(TEMPORAL_FEATURE_REGISTRY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, TemporalFeatureRegistry, "temporal feature registry")
        return {"registry_id": self.registry_id, **self._content_mapping()}


DEFAULT_TEMPORAL_FEATURE_REGISTRY = TemporalFeatureRegistry(
    definitions=tuple(
        sorted(
            (
                _raw_definition(
                    "clock_remaining_after_move_ms",
                    "nullable-integer-milliseconds",
                    "milliseconds",
                    "retained-pgn-clock-annotation-v1",
                    "null-with-clock-annotation-status-v1",
                    "server-accounted-clock-not-cognitive-time-v1",
                ),
                _raw_definition(
                    "decision_start_clock_ms",
                    "nullable-integer-milliseconds",
                    "milliseconds",
                    "retained-pgn-clock-and-time-control-v1",
                    "null-with-previous-clock-source-v1",
                    "server-accounted-decision-start-clock-v1",
                ),
                _raw_definition(
                    "elapsed_move_ms",
                    "nullable-integer-milliseconds",
                    "milliseconds",
                    "retained-pgn-clock-or-emt-annotation-v1",
                    "null-with-typed-elapsed-status-v1",
                    "server-accounted-elapsed-not-cognitive-time-v1",
                ),
                _raw_definition(
                    "evidence_availability_status",
                    "categorical",
                    "category",
                    "source-acquisition-clock-required-v1",
                    "typed-not-bound-v1",
                    "source-neutral-raw-evidence-v1",
                ),
                _raw_definition(
                    "forcedness_status",
                    "categorical",
                    "category",
                    "legal-position-before-recorded-move-v1",
                    "fail-closed-on-illegal-replay-v1",
                    "mechanical-standard-chess-v1",
                ),
                _raw_definition(
                    "legal_move_count",
                    "nullable-integer-count",
                    "count",
                    "legal-position-before-recorded-move-v1",
                    "fail-closed-on-illegal-replay-v1",
                    "mechanical-standard-chess-v1",
                ),
                _raw_definition(
                    "move_quality_availability",
                    "categorical",
                    "category",
                    "separate-move-evidence-join-required-v1",
                    "typed-not-joined-v1",
                    "no-engine-quality-claim-v1",
                ),
                _raw_definition(
                    "position_phase",
                    "categorical",
                    "category",
                    "legal-position-before-recorded-move-v1",
                    "fail-closed-on-illegal-replay-v1",
                    "mechanical-board-phase-v1",
                ),
            ),
            key=lambda item: item.feature_name,
        )
    )
)


@dataclass(frozen=True, slots=True)
class TemporalDecisionPolicy:
    feature_registry_id: str
    maximum_games: int = MAX_CLOCK_GAMES
    maximum_total_plies: int = MAX_CLOCK_BATCH_PLIES
    decision_position_rule: str = "position-before-recorded-mainline-move-v1"
    forcedness_rule: str = "exactly-one-legal-standard-move-v1"
    replay_cache_rule: str = "exact-replay-state-id-v1"
    clock_semantics: str = "server-accounted-not-cognitive-time-v1"
    source_availability_rule: str = "typed-not-bound-until-source-adapter-v1"
    move_quality_rule: str = "typed-not-joined-until-evidence-adapter-v1"
    player_identity_rule: str = "exact-source-label-no-real-person-inference-v1"
    result_use_rule: str = "outcome-blind-derivation-v1"
    interpretation_rule: str = "psychological-labels-forbidden-v1"
    contract_version: str = TEMPORAL_DECISION_POLICY_VERSION

    def __post_init__(self) -> None:
        _semantic_identifier(
            self.feature_registry_id,
            "temporal feature registry ID",
            TEMPORAL_FEATURE_REGISTRY_VERSION,
        )
        _integer(self.maximum_games, "temporal maximum games", minimum=1, maximum=MAX_CLOCK_GAMES)
        _integer(
            self.maximum_total_plies,
            "temporal maximum total plies",
            minimum=2,
            maximum=MAX_CLOCK_BATCH_PLIES,
        )
        fixed = {
            "decision_position_rule": "position-before-recorded-mainline-move-v1",
            "forcedness_rule": "exactly-one-legal-standard-move-v1",
            "replay_cache_rule": "exact-replay-state-id-v1",
            "clock_semantics": "server-accounted-not-cognitive-time-v1",
            "source_availability_rule": "typed-not-bound-until-source-adapter-v1",
            "move_quality_rule": "typed-not-joined-until-evidence-adapter-v1",
            "player_identity_rule": "exact-source-label-no-real-person-inference-v1",
            "result_use_rule": "outcome-blind-derivation-v1",
            "interpretation_rule": "psychological-labels-forbidden-v1",
        }
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise TemporalDecisionEvidenceError(f"{name} is unsupported")
        if self.contract_version != TEMPORAL_DECISION_POLICY_VERSION:
            raise TemporalDecisionEvidenceError("temporal decision policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }

    @property
    def policy_id(self) -> str:
        _validate_instance(self, TemporalDecisionPolicy, "temporal decision policy")
        return semantic_id(TEMPORAL_DECISION_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        _validate_instance(self, TemporalDecisionPolicy, "temporal decision policy")
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_TEMPORAL_DECISION_POLICY = TemporalDecisionPolicy(
    feature_registry_id=DEFAULT_TEMPORAL_FEATURE_REGISTRY.registry_id
)


@dataclass(frozen=True, slots=True)
class TemporalDecisionObservation:
    source_game_id: str
    source_clock_move_id: str
    source_clock_evidence_id: str
    ply: int
    move_number: int
    player_color: str
    player_source_name: str
    opponent_source_name: str
    played_move_uci: str
    played_move_san: str
    decision_position_id: str
    decision_replay_state_id: str
    position_phase: str
    position_phase_rule: str
    legal_move_count: int
    forcedness_status: str
    decision_start_clock_ms: int | None
    clock_remaining_after_move_ms: int | None
    clock_resolution_ms: int | None
    elapsed_move_ms: int | None
    elapsed_status: str
    explicit_elapsed_resolution_ms: int | None
    previous_clock_source: str
    increment_ms: int
    stage_addition_ms: int
    clock_consistency: str
    source_availability_status: str = "not-bound"
    move_quality_availability: str = "not-joined"
    clock_semantics: str = "server-accounted-not-cognitive-time"
    contract_version: str = TEMPORAL_DECISION_OBSERVATION_VERSION

    def __post_init__(self) -> None:
        _text(self.source_game_id, "temporal source game ID")
        _semantic_identifier(
            self.source_clock_move_id,
            "source clock move ID",
            "chess-move-clock-evidence-v1",
        )
        _semantic_identifier(
            self.source_clock_evidence_id,
            "source clock evidence ID",
            "chess-game-clock-evidence-v1",
        )
        _integer(self.ply, "temporal ply", minimum=1, maximum=700)
        _integer(self.move_number, "temporal move number", minimum=1, maximum=350)
        if self.move_number != (self.ply + 1) // 2:
            raise TemporalDecisionEvidenceError("temporal move number disagrees with ply")
        expected_color = "white" if self.ply % 2 else "black"
        if self.player_color != expected_color:
            raise TemporalDecisionEvidenceError("temporal player color disagrees with ply")
        _text(self.player_source_name, "temporal player source name")
        _text(self.opponent_source_name, "temporal opponent source name")
        if self.player_source_name.casefold() == self.opponent_source_name.casefold():
            raise TemporalDecisionEvidenceError("temporal source player names must differ")
        _text(self.played_move_uci, "temporal played UCI")
        _text(self.played_move_san, "temporal played SAN")
        _semantic_identifier(
            self.decision_position_id,
            "temporal decision position ID",
            "standard-position-epd-v1",
        )
        _semantic_identifier(
            self.decision_replay_state_id,
            "temporal decision replay state ID",
            "standard-replay-state-v1",
        )
        if self.position_phase not in {"opening", "middlegame", "endgame"}:
            raise TemporalDecisionEvidenceError("temporal phase is unsupported")
        _text(self.position_phase_rule, "temporal phase rule")
        _integer(
            self.legal_move_count,
            "temporal legal move count",
            minimum=1,
            maximum=MAX_STANDARD_LEGAL_MOVES,
        )
        expected_forcedness = (
            "forced-single-legal-move" if self.legal_move_count == 1 else "nonforced"
        )
        if self.forcedness_status != expected_forcedness:
            raise TemporalDecisionEvidenceError("temporal forcedness contradicts legal moves")
        for value, label in (
            (self.decision_start_clock_ms, "decision start clock"),
            (self.clock_remaining_after_move_ms, "clock remaining after move"),
            (self.clock_resolution_ms, "clock resolution"),
            (self.elapsed_move_ms, "elapsed move"),
            (self.explicit_elapsed_resolution_ms, "explicit elapsed resolution"),
        ):
            _optional_integer(value, label)
        if self.elapsed_status not in _ELAPSED_STATUSES:
            raise TemporalDecisionEvidenceError("temporal elapsed status is unsupported")
        observed = self.elapsed_status in {
            "observed_emt",
            "derived_clock_difference",
            "derived_clock_difference_rounded_zero",
        }
        if observed != (self.elapsed_move_ms is not None):
            raise TemporalDecisionEvidenceError("temporal elapsed status contradicts value")
        if self.previous_clock_source not in {
            "time_control_initial",
            "previous_observation",
            "unavailable",
        }:
            raise TemporalDecisionEvidenceError("temporal previous clock source is unsupported")
        if (self.decision_start_clock_ms is None) != (
            self.previous_clock_source == "unavailable"
        ):
            raise TemporalDecisionEvidenceError("temporal decision start clock is inconsistent")
        _integer(self.increment_ms, "temporal increment", minimum=0, maximum=MAX_CLOCK_MILLISECONDS)
        _integer(
            self.stage_addition_ms,
            "temporal stage addition",
            minimum=0,
            maximum=MAX_CLOCK_MILLISECONDS,
        )
        if self.clock_consistency not in {
            "not_applicable",
            "not_comparable",
            "consistent_within_resolution",
            "different_server_semantics",
        }:
            raise TemporalDecisionEvidenceError("temporal clock consistency is unsupported")
        if self.source_availability_status != "not-bound":
            raise TemporalDecisionEvidenceError("source availability must remain not-bound")
        if self.move_quality_availability != "not-joined":
            raise TemporalDecisionEvidenceError("move quality must remain not-joined")
        if self.clock_semantics != "server-accounted-not-cognitive-time":
            raise TemporalDecisionEvidenceError("temporal clock semantics are unsupported")
        if self.contract_version != TEMPORAL_DECISION_OBSERVATION_VERSION:
            raise TemporalDecisionEvidenceError("temporal observation version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }

    @property
    def observation_id(self) -> str:
        _validate_instance(self, TemporalDecisionObservation, "temporal observation")
        return semantic_id(TEMPORAL_DECISION_OBSERVATION_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"observation_id": self.observation_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class TemporalGameEvidence:
    source_game_id: str
    source_clock_evidence_id: str
    game_number: int
    white_source_name: str
    black_source_name: str
    time_control_id: str
    time_control_kind: str
    claimed_game_url: str | None
    claimed_game_url_trust_state: str
    observations: tuple[TemporalDecisionObservation, ...]
    contract_version: str = TEMPORAL_GAME_EVIDENCE_VERSION

    def __post_init__(self) -> None:
        _text(self.source_game_id, "temporal game source ID")
        _semantic_identifier(
            self.source_clock_evidence_id,
            "temporal game clock evidence ID",
            "chess-game-clock-evidence-v1",
        )
        _integer(self.game_number, "temporal game number", minimum=1, maximum=MAX_CLOCK_GAMES)
        _text(self.white_source_name, "temporal white source name")
        _text(self.black_source_name, "temporal black source name")
        if self.white_source_name.casefold() == self.black_source_name.casefold():
            raise TemporalDecisionEvidenceError("temporal game source names must differ")
        _semantic_identifier(self.time_control_id, "temporal time control ID", "chess-time-control-v1")
        if self.time_control_kind not in {
            "staged",
            "unknown",
            "untimed",
            "hourglass",
            "missing",
        }:
            raise TemporalDecisionEvidenceError("temporal time-control kind is unsupported")
        if self.claimed_game_url is None:
            if self.claimed_game_url_trust_state != "not-present":
                raise TemporalDecisionEvidenceError(
                    "missing temporal game URL must remain explicitly absent"
                )
        else:
            _text(self.claimed_game_url, "temporal claimed game URL")
            if re.fullmatch(
                r"https://www\.chess\.com/game/(?:live|daily)/[1-9][0-9]*",
                self.claimed_game_url,
            ) is None:
                raise TemporalDecisionEvidenceError(
                    "temporal claimed game URL is not canonical Chess.com form"
                )
            if self.claimed_game_url_trust_state != "untrusted-pgn-header":
                raise TemporalDecisionEvidenceError(
                    "temporal claimed game URL must remain explicitly untrusted"
                )
        if type(self.observations) is not tuple or not 2 <= len(self.observations) <= 700:
            raise TemporalDecisionEvidenceError("temporal game observations are incomplete")
        for item in self.observations:
            _validate_instance(item, TemporalDecisionObservation, "temporal observation")
        if tuple(item.ply for item in self.observations) != tuple(
            range(1, len(self.observations) + 1)
        ):
            raise TemporalDecisionEvidenceError("temporal game observations are not contiguous")
        if any(
            item.source_game_id != self.source_game_id
            or item.source_clock_evidence_id != self.source_clock_evidence_id
            or item.player_source_name
            != (self.white_source_name if item.player_color == "white" else self.black_source_name)
            or item.opponent_source_name
            != (self.black_source_name if item.player_color == "white" else self.white_source_name)
            for item in self.observations
        ):
            raise TemporalDecisionEvidenceError("temporal observations cross game identity")
        if self.contract_version != TEMPORAL_GAME_EVIDENCE_VERSION:
            raise TemporalDecisionEvidenceError("temporal game version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "black_source_name": self.black_source_name,
            "claimed_game_url": self.claimed_game_url,
            "claimed_game_url_trust_state": self.claimed_game_url_trust_state,
            "contract_version": self.contract_version,
            "game_number": self.game_number,
            "observations": [item._mapping() for item in self.observations],
            "source_clock_evidence_id": self.source_clock_evidence_id,
            "source_game_id": self.source_game_id,
            "time_control_id": self.time_control_id,
            "time_control_kind": self.time_control_kind,
            "white_source_name": self.white_source_name,
        }

    @property
    def game_evidence_id(self) -> str:
        _validate_instance(self, TemporalGameEvidence, "temporal game evidence")
        return semantic_id(TEMPORAL_GAME_EVIDENCE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"game_evidence_id": self.game_evidence_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class TemporalEvidenceCoverage:
    source_game_count: int
    source_player_label_count: int
    claimed_game_url_count: int
    missing_claimed_game_url_count: int
    decision_count: int
    complete_clock_triplet_count: int
    elapsed_observed_count: int
    elapsed_missing_count: int
    explicit_elapsed_count: int
    derived_elapsed_count: int
    decision_start_clock_observed_count: int
    clock_after_move_observed_count: int
    unique_replay_state_count: int
    replay_state_cache_hit_count: int
    source_availability_bound_count: int
    move_quality_joined_count: int
    largest_player_decision_count: int
    largest_player_decision_share_ppm: int
    player_decision_hhi_ppm: int
    elapsed_status_counts: tuple[tuple[str, int], ...]
    forcedness_counts: tuple[tuple[str, int], ...]
    phase_counts: tuple[tuple[str, int], ...]
    blockers: tuple[str, ...]
    contract_version: str = TEMPORAL_EVIDENCE_COVERAGE_VERSION

    def __post_init__(self) -> None:
        _integer(self.source_game_count, "temporal source game count", minimum=1, maximum=MAX_CLOCK_GAMES)
        _integer(
            self.source_player_label_count,
            "temporal source player label count",
            minimum=2,
            maximum=MAX_CLOCK_GAMES * 2,
        )
        for name in ("claimed_game_url_count", "missing_claimed_game_url_count"):
            _integer(
                getattr(self, name),
                name,
                minimum=0,
                maximum=self.source_game_count,
            )
        if self.claimed_game_url_count + self.missing_claimed_game_url_count != self.source_game_count:
            raise TemporalDecisionEvidenceError(
                "temporal claimed URL counts do not partition source games"
            )
        _integer(self.decision_count, "temporal decision count", minimum=2, maximum=MAX_CLOCK_BATCH_PLIES)
        for name in (
            "complete_clock_triplet_count",
            "elapsed_observed_count",
            "elapsed_missing_count",
            "explicit_elapsed_count",
            "derived_elapsed_count",
            "decision_start_clock_observed_count",
            "clock_after_move_observed_count",
            "unique_replay_state_count",
            "replay_state_cache_hit_count",
            "source_availability_bound_count",
            "move_quality_joined_count",
            "largest_player_decision_count",
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=self.decision_count)
        if self.elapsed_observed_count + self.elapsed_missing_count != self.decision_count:
            raise TemporalDecisionEvidenceError("temporal elapsed counts do not partition decisions")
        if self.explicit_elapsed_count + self.derived_elapsed_count != self.elapsed_observed_count:
            raise TemporalDecisionEvidenceError("temporal observed elapsed kinds do not partition observations")
        if self.unique_replay_state_count + self.replay_state_cache_hit_count != self.decision_count:
            raise TemporalDecisionEvidenceError("temporal replay cache counts do not partition decisions")
        if self.source_availability_bound_count != 0 or self.move_quality_joined_count != 0:
            raise TemporalDecisionEvidenceError("v1 temporal coverage cannot claim unavailable joins")
        for name in (
            "largest_player_decision_share_ppm",
            "player_decision_hhi_ppm",
        ):
            _integer(getattr(self, name), name, minimum=0, maximum=PPM)
        _canonical_count_pairs(
            self.elapsed_status_counts,
            "temporal elapsed status counts",
            total=self.decision_count,
        )
        forced = _canonical_count_pairs(
            self.forcedness_counts,
            "temporal forcedness counts",
            total=self.decision_count,
        )
        if tuple(key for key, _ in forced) != ("forced-single-legal-move", "nonforced"):
            raise TemporalDecisionEvidenceError("temporal forcedness coverage is incomplete")
        phases = _canonical_count_pairs(
            self.phase_counts,
            "temporal phase counts",
            total=self.decision_count,
        )
        if tuple(key for key, _ in phases) != ("endgame", "middlegame", "opening"):
            raise TemporalDecisionEvidenceError("temporal phase coverage is incomplete")
        required_blockers = tuple(
            sorted(
                {
                    "data_sufficiency_not_assessed",
                    "effective_sample_size_not_estimated",
                    "game_url_source_authentication_not_bound",
                    "move_quality_not_joined",
                    "player_relative_time_model_not_fitted",
                    "real_person_identity_not_bound",
                    "source_acquisition_clock_not_bound",
                }
            )
        )
        if self.blockers != required_blockers:
            raise TemporalDecisionEvidenceError("temporal coverage blockers are not canonical")
        if self.contract_version != TEMPORAL_EVIDENCE_COVERAGE_VERSION:
            raise TemporalDecisionEvidenceError("temporal coverage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            **{
                name: getattr(self, name)
                for name in self.__dataclass_fields__
                if name not in {"elapsed_status_counts", "forcedness_counts", "phase_counts"}
            },
            "elapsed_status_counts": [list(item) for item in self.elapsed_status_counts],
            "forcedness_counts": [list(item) for item in self.forcedness_counts],
            "phase_counts": [list(item) for item in self.phase_counts],
            "raw_n_is_effective_n": False,
            "readiness_status": "raw-evidence-only",
        }

    @property
    def coverage_id(self) -> str:
        _validate_instance(self, TemporalEvidenceCoverage, "temporal evidence coverage")
        return semantic_id(TEMPORAL_EVIDENCE_COVERAGE_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self.coverage_id, **self._content_mapping()}


def _source_clock_receipt(clock_mapping: dict[str, object]) -> dict[str, object]:
    return {
        "clock_batch_id": clock_mapping["batch_id"],
        "clock_contract_version": clock_mapping["contract_version"],
        "clock_policy": clock_mapping["policy"],
        "game_offset": clock_mapping["game_offset"],
        "response_game_count": clock_mapping["response_game_count"],
        "selected_game_count": clock_mapping["selected_game_count"],
        "source_byte_count": clock_mapping["source_byte_count"],
        "source_content_sha256": clock_mapping["source_content_sha256"],
        "source_id": clock_mapping["source_id"],
    }


def _coverage(games: tuple[TemporalGameEvidence, ...], *, cache_misses: int) -> TemporalEvidenceCoverage:
    observations = tuple(item for game in games for item in game.observations)
    total = len(observations)
    player_counts: dict[str, int] = {}
    elapsed_counts: dict[str, int] = {status: 0 for status in sorted(_ELAPSED_STATUSES)}
    forced_counts = {"forced-single-legal-move": 0, "nonforced": 0}
    phase_counts = {"opening": 0, "middlegame": 0, "endgame": 0}
    for item in observations:
        player_counts[item.player_source_name] = player_counts.get(item.player_source_name, 0) + 1
        elapsed_counts[item.elapsed_status] += 1
        forced_counts[item.forcedness_status] += 1
        phase_counts[item.position_phase] += 1
    largest_player = max(player_counts.values(), default=0)
    blockers = tuple(
        sorted(
            {
                "data_sufficiency_not_assessed",
                "effective_sample_size_not_estimated",
                "game_url_source_authentication_not_bound",
                "move_quality_not_joined",
                "player_relative_time_model_not_fitted",
                "real_person_identity_not_bound",
                "source_acquisition_clock_not_bound",
            }
        )
    )
    return TemporalEvidenceCoverage(
        source_game_count=len(games),
        source_player_label_count=len(player_counts),
        claimed_game_url_count=sum(game.claimed_game_url is not None for game in games),
        missing_claimed_game_url_count=sum(game.claimed_game_url is None for game in games),
        decision_count=total,
        complete_clock_triplet_count=sum(
            item.decision_start_clock_ms is not None
            and item.clock_remaining_after_move_ms is not None
            and item.elapsed_move_ms is not None
            for item in observations
        ),
        elapsed_observed_count=sum(item.elapsed_move_ms is not None for item in observations),
        elapsed_missing_count=sum(item.elapsed_move_ms is None for item in observations),
        explicit_elapsed_count=sum(item.elapsed_status == "observed_emt" for item in observations),
        derived_elapsed_count=sum(
            item.elapsed_status in {
                "derived_clock_difference",
                "derived_clock_difference_rounded_zero",
            }
            for item in observations
        ),
        decision_start_clock_observed_count=sum(
            item.decision_start_clock_ms is not None for item in observations
        ),
        clock_after_move_observed_count=sum(
            item.clock_remaining_after_move_ms is not None for item in observations
        ),
        unique_replay_state_count=cache_misses,
        replay_state_cache_hit_count=total - cache_misses,
        source_availability_bound_count=0,
        move_quality_joined_count=0,
        largest_player_decision_count=largest_player,
        largest_player_decision_share_ppm=largest_player * PPM // total,
        player_decision_hhi_ppm=(
            sum(count * count for count in player_counts.values()) * PPM // (total * total)
        ),
        elapsed_status_counts=tuple(sorted(elapsed_counts.items())),
        forcedness_counts=tuple(sorted(forced_counts.items())),
        phase_counts=tuple(sorted(phase_counts.items())),
        blockers=blockers,
    )


def _derive_components(
    source_clock_batch: ClockEvidenceBatch,
    registry: TemporalFeatureRegistry,
    policy: TemporalDecisionPolicy,
) -> tuple[dict[str, object], tuple[TemporalGameEvidence, ...], TemporalEvidenceCoverage]:
    if type(source_clock_batch) is not ClockEvidenceBatch:
        raise TemporalDecisionEvidenceError("temporal source clock batch must be exact typed")
    _validate_instance(registry, TemporalFeatureRegistry, "temporal feature registry")
    _validate_instance(policy, TemporalDecisionPolicy, "temporal decision policy")
    if registry != DEFAULT_TEMPORAL_FEATURE_REGISTRY:
        raise TemporalDecisionEvidenceError(
            "temporal v1 requires the exact supported feature registry"
        )
    if policy.feature_registry_id != registry.registry_id:
        raise TemporalDecisionEvidenceError("temporal policy and registry identity disagree")
    try:
        clock_mapping = source_clock_batch.to_mapping()
    except ClockEvidenceError as exc:
        raise TemporalDecisionEvidenceError(f"clock source replay failed: {exc}") from exc
    if source_clock_batch.selected_game_count > policy.maximum_games:
        raise TemporalDecisionEvidenceError("temporal source games exceed policy bound")
    total_plies = sum(len(item.moves) for item in source_clock_batch.games)
    if total_plies > policy.maximum_total_plies:
        raise TemporalDecisionEvidenceError("temporal source plies exceed policy bound")

    legal_count_cache: dict[str, int] = {}
    link_claims = {
        item.tactical_match_id: item.claimed_url
        for item in source_clock_batch._source_link_claims
    }
    games: list[TemporalGameEvidence] = []
    for game in source_clock_batch.games:
        moves_uci = tuple(item.uci for item in game.moves)
        try:
            positions = replay_uci_positions(moves_uci, match_id=game.source_game_id)
        except DomainValidationError as exc:
            raise TemporalDecisionEvidenceError(
                "temporal game differs from legal source replay"
            ) from exc
        if len(positions) != len(game.moves) + 1:
            raise TemporalDecisionEvidenceError("temporal legal replay is incomplete")
        observations: list[TemporalDecisionObservation] = []
        game_clock_id = game._clock_evidence_id
        for move, position in zip(game.moves, positions[:-1], strict=True):
            if (
                position.position_index != move.ply - 1
                or position.side_to_move != move.mover
                or position.phase != move.phase
                or position.phase_rule != move.phase_rule
            ):
                raise TemporalDecisionEvidenceError(
                    "temporal clock and mechanical position facts disagree"
                )
            legal_count = legal_count_cache.get(position.replay_state_id)
            if legal_count is None:
                legal_count = len(legal_uci_moves(position))
                legal_count_cache[position.replay_state_id] = legal_count
            if legal_count < 1:
                raise TemporalDecisionEvidenceError(
                    "temporal recorded move starts from a terminal position"
                )
            player = game.white_name if move.mover == "white" else game.black_name
            opponent = game.black_name if move.mover == "white" else game.white_name
            observations.append(
                TemporalDecisionObservation(
                    source_game_id=game.source_game_id,
                    source_clock_move_id=move._move_clock_evidence_id,
                    source_clock_evidence_id=game_clock_id,
                    ply=move.ply,
                    move_number=move.move_number,
                    player_color=move.mover,
                    player_source_name=player,
                    opponent_source_name=opponent,
                    played_move_uci=move.uci,
                    played_move_san=move.san,
                    decision_position_id=position.position_id,
                    decision_replay_state_id=position.replay_state_id,
                    position_phase=position.phase,
                    position_phase_rule=position.phase_rule,
                    legal_move_count=legal_count,
                    forcedness_status=(
                        "forced-single-legal-move" if legal_count == 1 else "nonforced"
                    ),
                    decision_start_clock_ms=move.previous_clock_remaining_ms,
                    clock_remaining_after_move_ms=move.clock_remaining_ms,
                    clock_resolution_ms=move.clock_resolution_ms,
                    elapsed_move_ms=move.elapsed_move_ms,
                    elapsed_status=move.elapsed_status,
                    explicit_elapsed_resolution_ms=move.explicit_elapsed_resolution_ms,
                    previous_clock_source=move.previous_clock_source,
                    increment_ms=move.increment_ms,
                    stage_addition_ms=move.stage_addition_ms,
                    clock_consistency=move.clock_consistency,
                )
            )
        games.append(
            TemporalGameEvidence(
                source_game_id=game.source_game_id,
                source_clock_evidence_id=game_clock_id,
                game_number=game.game_number,
                white_source_name=game.white_name,
                black_source_name=game.black_name,
                time_control_id=game.time_control.time_control_id,
                time_control_kind=game.time_control.kind,
                claimed_game_url=link_claims.get(game.source_game_id),
                claimed_game_url_trust_state=(
                    "untrusted-pgn-header"
                    if game.source_game_id in link_claims
                    else "not-present"
                ),
                observations=tuple(observations),
            )
        )
    game_tuple = tuple(games)
    return _source_clock_receipt(clock_mapping), game_tuple, _coverage(
        game_tuple,
        cache_misses=len(legal_count_cache),
    )


@dataclass(frozen=True, slots=True)
class TemporalDecisionEvidenceSet:
    source_clock_batch: ClockEvidenceBatch = field(repr=False)
    feature_registry: TemporalFeatureRegistry
    policy: TemporalDecisionPolicy
    games: tuple[TemporalGameEvidence, ...]
    coverage: TemporalEvidenceCoverage
    contract_version: str = TEMPORAL_DECISION_EVIDENCE_VERSION

    def __post_init__(self) -> None:
        if type(self.source_clock_batch) is not ClockEvidenceBatch:
            raise TemporalDecisionEvidenceError("temporal source clock batch must be exact typed")
        _validate_instance(self.feature_registry, TemporalFeatureRegistry, "temporal feature registry")
        _validate_instance(self.policy, TemporalDecisionPolicy, "temporal decision policy")
        if self.policy.feature_registry_id != self.feature_registry.registry_id:
            raise TemporalDecisionEvidenceError("temporal policy and registry identity disagree")
        if type(self.games) is not tuple or not self.games:
            raise TemporalDecisionEvidenceError("temporal games must be a non-empty tuple")
        for item in self.games:
            _validate_instance(item, TemporalGameEvidence, "temporal game evidence")
        if tuple(item.game_number for item in self.games) != tuple(
            range(
                self.source_clock_batch.game_offset + 1,
                self.source_clock_batch.game_offset + len(self.games) + 1,
            )
        ):
            raise TemporalDecisionEvidenceError("temporal games are not in source order")
        if len({item.source_game_id for item in self.games}) != len(self.games):
            raise TemporalDecisionEvidenceError("temporal games duplicate source identity")
        _validate_instance(self.coverage, TemporalEvidenceCoverage, "temporal evidence coverage")
        if self.coverage.source_game_count != len(self.games) or (
            self.coverage.decision_count != sum(len(item.observations) for item in self.games)
        ):
            raise TemporalDecisionEvidenceError("temporal coverage disagrees with games")
        if self.contract_version != TEMPORAL_DECISION_EVIDENCE_VERSION:
            raise TemporalDecisionEvidenceError("temporal evidence version is unsupported")

    def _unchecked_content_mapping(self, source_receipt: dict[str, object]) -> dict[str, object]:
        return {
            "claim_boundary": {
                "artifact_kind": "descriptive-raw-temporal-evidence",
                "clock_semantics": "server-accounted-not-cognitive-time",
                "coefficients_retained": False,
                "database_writes": 0,
                "effective_sample_size_estimated": False,
                "engine_processes_started": 0,
                "game_outcomes_retained": False,
                "game_url_authority": "untrusted-pgn-header-only",
                "move_quality_joined": False,
                "network_requests": 0,
                "official_source_origin_authenticated": False,
                "player_real_person_identity_inferred": False,
                "production_forecast_eligible": False,
                "psychological_labels_retained": False,
                "source_acquisition_clock_bound": False,
            },
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "feature_registry": self.feature_registry.to_mapping(),
            "games": [item._mapping() for item in self.games],
            "policy": self.policy.to_mapping(),
            "source_clock_receipt": source_receipt,
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            receipt, expected_games, expected_coverage = _derive_components(
                self.source_clock_batch,
                self.feature_registry,
                self.policy,
            )
            if self.games != expected_games or self.coverage != expected_coverage:
                raise TemporalDecisionEvidenceError(
                    "temporal evidence differs from complete retained-source replay"
                )
            return self._unchecked_content_mapping(receipt)
        except TemporalDecisionEvidenceError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            raise TemporalDecisionEvidenceError(
                "temporal evidence object is structurally invalid"
            ) from None

    @property
    def evidence_id(self) -> str:
        return semantic_id(
            TEMPORAL_DECISION_EVIDENCE_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "evidence_id": semantic_id(TEMPORAL_DECISION_EVIDENCE_VERSION, content),
            **content,
        }


def build_temporal_decision_evidence(
    source_clock_batch: ClockEvidenceBatch,
    *,
    feature_registry: TemporalFeatureRegistry = DEFAULT_TEMPORAL_FEATURE_REGISTRY,
    policy: TemporalDecisionPolicy = DEFAULT_TEMPORAL_DECISION_POLICY,
) -> TemporalDecisionEvidenceSet:
    """Build raw temporal evidence without an engine, network, model, or result use."""

    _, games, coverage = _derive_components(source_clock_batch, feature_registry, policy)
    return TemporalDecisionEvidenceSet(
        source_clock_batch=source_clock_batch,
        feature_registry=feature_registry,
        policy=policy,
        games=games,
        coverage=coverage,
    )


def build_temporal_decision_evidence_from_pgn(
    raw_content: bytes,
    *,
    source_id: str | None = None,
    clock_policy: ClockEvidencePolicy | None = None,
    feature_registry: TemporalFeatureRegistry = DEFAULT_TEMPORAL_FEATURE_REGISTRY,
    policy: TemporalDecisionPolicy = DEFAULT_TEMPORAL_DECISION_POLICY,
    max_games: int = 20,
    game_offset: int = 0,
) -> TemporalDecisionEvidenceSet:
    """Replay exact PGN bytes through clock evidence and the temporal boundary."""

    resolved_clock_policy = ClockEvidencePolicy() if clock_policy is None else clock_policy
    try:
        batch = build_clock_evidence_batch(
            raw_content,
            source_id=source_id,
            policy=resolved_clock_policy,
            max_games=max_games,
            game_offset=game_offset,
        )
    except ClockEvidenceError as exc:
        raise TemporalDecisionEvidenceError(f"clock source replay failed: {exc}") from exc
    return build_temporal_decision_evidence(
        batch,
        feature_registry=feature_registry,
        policy=policy,
    )


def render_temporal_decision_evidence_bytes(
    value: TemporalDecisionEvidenceSet,
) -> bytes:
    if type(value) is not TemporalDecisionEvidenceSet:
        raise TemporalDecisionEvidenceError("temporal render requires exact typed evidence")
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            TEMPORAL_DECISION_EVIDENCE_VERSION,
            "evidence_id",
            content,
        )
    except (TypeError, ValueError) as exc:
        raise TemporalDecisionEvidenceError("temporal evidence cannot be canonically rendered") from exc
    if not 1 <= len(raw) <= MAX_TEMPORAL_OUTPUT_BYTES:
        raise TemporalDecisionEvidenceError("temporal evidence exceeds its output byte bound")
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
            if depth > MAX_TEMPORAL_JSON_DEPTH:
                raise TemporalDecisionEvidenceError("temporal JSON exceeds its depth bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise TemporalDecisionEvidenceError("temporal bytes are not valid JSON")
    if depth != 0 or in_string:
        raise TemporalDecisionEvidenceError("temporal bytes are not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise TemporalDecisionEvidenceError(f"temporal JSON duplicates key: {key}")
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_TEMPORAL_JSON_INTEGER_DIGITS:
        raise TemporalDecisionEvidenceError("temporal JSON integer exceeds its digit bound")
    return int(value)


def _reject_float(value: str) -> float:
    raise TemporalDecisionEvidenceError("temporal JSON floats are unsupported")


def _reject_constant(value: str) -> object:
    raise TemporalDecisionEvidenceError(f"temporal JSON constant is unsupported: {value}")


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise TemporalDecisionEvidenceError(f"{label} has an unsupported schema")
    return value


def _parse_feature_definition(value: object) -> TemporalFeatureDefinition:
    mapping = _exact_mapping(
        value,
        {
            "availability_clock",
            "claim_scope",
            "contract_version",
            "definition_id",
            "feature_name",
            "maturity_status",
            "missingness_rule",
            "opportunity_rule",
            "psychological_interpretation_authorized",
            "unit",
            "uses_game_outcome",
            "value_kind",
        },
        "temporal feature definition",
    )
    try:
        parsed = TemporalFeatureDefinition(
            feature_name=mapping["feature_name"],
            value_kind=mapping["value_kind"],
            unit=mapping["unit"],
            opportunity_rule=mapping["opportunity_rule"],
            availability_clock=mapping["availability_clock"],
            missingness_rule=mapping["missingness_rule"],
            claim_scope=mapping["claim_scope"],
            maturity_status=mapping["maturity_status"],
            uses_game_outcome=mapping["uses_game_outcome"],
            psychological_interpretation_authorized=mapping[
                "psychological_interpretation_authorized"
            ],
            contract_version=mapping["contract_version"],
        )
    except (TypeError, ValueError):
        raise TemporalDecisionEvidenceError("temporal feature definition is invalid") from None
    if parsed.to_mapping() != mapping:
        raise TemporalDecisionEvidenceError("temporal feature definition identity is invalid")
    return parsed


def _parse_registry(value: object) -> TemporalFeatureRegistry:
    mapping = _exact_mapping(
        value,
        {"claim_boundary", "contract_version", "definitions", "registry_id"},
        "temporal feature registry",
    )
    definitions = mapping["definitions"]
    if not isinstance(definitions, list) or not 1 <= len(definitions) <= 32:
        raise TemporalDecisionEvidenceError(
            "temporal feature definitions must be a bounded list"
        )
    try:
        parsed = TemporalFeatureRegistry(
            definitions=tuple(_parse_feature_definition(item) for item in definitions),
            contract_version=mapping["contract_version"],
        )
    except (TypeError, ValueError):
        raise TemporalDecisionEvidenceError("temporal feature registry is invalid") from None
    if parsed.to_mapping() != mapping:
        raise TemporalDecisionEvidenceError("temporal feature registry identity is invalid")
    return parsed


def _parse_policy(value: object) -> TemporalDecisionPolicy:
    keys = {"policy_id", *TemporalDecisionPolicy.__dataclass_fields__}
    mapping = _exact_mapping(value, keys, "temporal decision policy")
    try:
        parsed = TemporalDecisionPolicy(
            **{
                name: mapping[name]
                for name in TemporalDecisionPolicy.__dataclass_fields__
            }
        )
    except (TypeError, ValueError):
        raise TemporalDecisionEvidenceError("temporal decision policy is invalid") from None
    if parsed.to_mapping() != mapping:
        raise TemporalDecisionEvidenceError("temporal decision policy identity is invalid")
    return parsed


def _parse_clock_policy(value: object) -> ClockEvidencePolicy:
    mapping = _exact_mapping(
        value,
        {
            "contract_version",
            "longest_move_count",
            "policy_id",
            "policy_version",
            "pressure_thresholds_ms",
        },
        "temporal source clock policy",
    )
    thresholds = mapping["pressure_thresholds_ms"]
    if not isinstance(thresholds, list):
        raise TemporalDecisionEvidenceError("temporal clock thresholds must be a list")
    try:
        parsed = ClockEvidencePolicy(
            pressure_thresholds_ms=tuple(thresholds),
            longest_move_count=mapping["longest_move_count"],
            contract_version=mapping["contract_version"],
            policy_version=mapping["policy_version"],
        )
        if parsed._mapping() != mapping:
            raise TemporalDecisionEvidenceError("temporal clock policy identity is invalid")
        return parsed
    except ClockEvidenceError as exc:
        raise TemporalDecisionEvidenceError(f"temporal clock policy is invalid: {exc}") from exc


def validate_temporal_decision_evidence_bytes(
    raw: bytes,
    *,
    source_raw_content: bytes,
) -> TemporalDecisionEvidenceSet:
    """Validate canonical temporal bytes through complete retained-PGN replay."""

    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_TEMPORAL_OUTPUT_BYTES:
        raise TemporalDecisionEvidenceError("temporal evidence bytes are missing or excessive")
    if not isinstance(source_raw_content, bytes) or not 1 <= len(
        source_raw_content
    ) <= MAX_CLOCK_SOURCE_BYTES:
        raise TemporalDecisionEvidenceError("temporal source PGN bytes are missing or excessive")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TemporalDecisionEvidenceError("temporal evidence bytes must be UTF-8") from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except TemporalDecisionEvidenceError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise TemporalDecisionEvidenceError("temporal bytes are not valid bounded JSON") from None
    root = _exact_mapping(
        payload,
        {
            "claim_boundary",
            "contract_version",
            "coverage",
            "evidence_id",
            "feature_registry",
            "games",
            "policy",
            "source_clock_receipt",
        },
        "temporal evidence root",
    )
    if root["contract_version"] != TEMPORAL_DECISION_EVIDENCE_VERSION:
        raise TemporalDecisionEvidenceError("temporal evidence contract is unsupported")
    _semantic_identifier(
        root["evidence_id"],
        "temporal evidence ID",
        TEMPORAL_DECISION_EVIDENCE_VERSION,
    )
    source = _exact_mapping(
        root["source_clock_receipt"],
        {
            "clock_batch_id",
            "clock_contract_version",
            "clock_policy",
            "game_offset",
            "response_game_count",
            "selected_game_count",
            "source_byte_count",
            "source_content_sha256",
            "source_id",
        },
        "temporal source clock receipt",
    )
    if source["clock_contract_version"] != CLOCK_EVIDENCE_CONTRACT_VERSION:
        raise TemporalDecisionEvidenceError("temporal source clock contract is unsupported")
    _semantic_identifier(
        source["clock_batch_id"],
        "temporal source clock batch ID",
        CLOCK_EVIDENCE_CONTRACT_VERSION,
    )
    _text(source["source_id"], "temporal source ID")
    source_byte_count = _integer(
        source["source_byte_count"],
        "temporal source byte count",
        minimum=1,
        maximum=MAX_CLOCK_SOURCE_BYTES,
    )
    source_sha256 = _text(
        source["source_content_sha256"],
        "temporal source SHA-256",
        maximum=64,
    )
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise TemporalDecisionEvidenceError("temporal source SHA-256 is malformed")
    if source_byte_count != len(source_raw_content):
        raise TemporalDecisionEvidenceError(
            "temporal source byte count differs before replay"
        )
    if hashlib.sha256(source_raw_content).hexdigest() != source_sha256:
        raise TemporalDecisionEvidenceError(
            "temporal source SHA-256 differs before replay"
        )
    response_game_count = _integer(
        source["response_game_count"],
        "temporal response game count",
        minimum=1,
        maximum=MAX_CLOCK_GAMES,
    )
    game_offset = _integer(
        source["game_offset"],
        "temporal game offset",
        minimum=0,
        maximum=MAX_CLOCK_GAMES - 1,
    )
    selected_game_count = _integer(
        source["selected_game_count"],
        "temporal selected game count",
        minimum=1,
        maximum=MAX_CLOCK_GAMES,
    )
    if game_offset + selected_game_count > response_game_count:
        raise TemporalDecisionEvidenceError(
            "temporal selected games exceed the source response"
        )
    registry = _parse_registry(root["feature_registry"])
    policy = _parse_policy(root["policy"])
    clock_policy = _parse_clock_policy(source["clock_policy"])
    if selected_game_count > policy.maximum_games:
        raise TemporalDecisionEvidenceError(
            "temporal published games exceed the policy bound before replay"
        )
    published_games = root["games"]
    if not isinstance(published_games, list) or len(published_games) != selected_game_count:
        raise TemporalDecisionEvidenceError(
            "temporal published games contradict the source receipt before replay"
        )
    published_ply_count = 0
    for game in published_games:
        if not isinstance(game, dict) or not isinstance(game.get("observations"), list):
            raise TemporalDecisionEvidenceError(
                "temporal published games are malformed before replay"
            )
        published_ply_count += len(game["observations"])
        if published_ply_count > policy.maximum_total_plies:
            raise TemporalDecisionEvidenceError(
                "temporal published plies exceed the policy bound before replay"
            )
    coverage = root["coverage"]
    if not isinstance(coverage, dict):
        raise TemporalDecisionEvidenceError(
            "temporal published coverage is malformed before replay"
        )
    if coverage.get("source_game_count") != selected_game_count or (
        coverage.get("decision_count") != published_ply_count
    ):
        raise TemporalDecisionEvidenceError(
            "temporal published coverage contradicts games before replay"
        )
    try:
        batch = build_clock_evidence_batch(
            source_raw_content,
            source_id=source["source_id"],
            policy=clock_policy,
            max_games=selected_game_count,
            game_offset=game_offset,
        )
    except (ClockEvidenceError, TypeError, ValueError) as exc:
        raise TemporalDecisionEvidenceError(f"temporal source replay failed: {exc}") from exc
    rebuilt = build_temporal_decision_evidence(
        batch,
        feature_registry=registry,
        policy=policy,
    )
    expected = render_temporal_decision_evidence_bytes(rebuilt)
    if raw != expected:
        raise TemporalDecisionEvidenceError(
            "temporal bytes differ from canonical retained-source replay"
        )
    return rebuilt


__all__ = [
    "DEFAULT_TEMPORAL_DECISION_POLICY",
    "DEFAULT_TEMPORAL_FEATURE_REGISTRY",
    "MAX_TEMPORAL_OUTPUT_BYTES",
    "TEMPORAL_DECISION_EVIDENCE_VERSION",
    "TEMPORAL_DECISION_POLICY_VERSION",
    "TEMPORAL_FEATURE_REGISTRY_VERSION",
    "TemporalDecisionEvidenceError",
    "TemporalDecisionEvidenceSet",
    "TemporalDecisionObservation",
    "TemporalDecisionPolicy",
    "TemporalEvidenceCoverage",
    "TemporalFeatureDefinition",
    "TemporalFeatureRegistry",
    "TemporalGameEvidence",
    "build_temporal_decision_evidence",
    "build_temporal_decision_evidence_from_pgn",
    "render_temporal_decision_evidence_bytes",
    "validate_temporal_decision_evidence_bytes",
]
