"""Outcome-blind interpretation of replay-bound selective engine evidence.

This is deliberately a pure, deterministic adapter.  It starts no engine,
reads no game result, and writes no artifact.  Its claims are limited to one
recorded engine contract and the paired root searches retained in an
``EngineDeepEvidenceSet``.  Coverage is selected-candidate coverage, never
whole-game error coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import re
from typing import Final

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.engine_deep_execution import (
    EngineDeepEvidenceSet,
    EngineDeepExecutionError,
    EngineDeepLineObservation,
    validate_engine_deep_evidence_set,
)
from probability_lab.engine_episode_plan import (
    EngineDeepRequest,
    EngineEpisodePlanError,
    EngineSwingEvent,
)
from probability_lab.move_vocabulary import (
    DEFAULT_MOVE_VOCABULARY,
    MoveSeverity,
    MoveVocabularyParameters,
    MoveVocabularyError,
    classify_severity,
)


ENGINE_DEEP_INTERPRETATION_POLICY_VERSION: Final = (
    "chess-engine-deep-interpretation-policy-v1"
)
ENGINE_DEEP_DECISION_ASSESSMENT_VERSION: Final = (
    "chess-engine-deep-decision-assessment-v1"
)
ENGINE_DEEP_EPISODE_OCCURRENCE_VERSION: Final = (
    "chess-engine-deep-episode-occurrence-v1"
)
ENGINE_DEEP_INTERPRETATION_COVERAGE_VERSION: Final = (
    "chess-engine-deep-interpretation-coverage-v1"
)
ENGINE_DEEP_INTERPRETATION_VERSION: Final = "chess-engine-deep-interpretation-v1"
MAX_ENGINE_DEEP_INTERPRETATIONS: Final = 512
MAX_ENGINE_DEEP_INTERPRETATION_OCCURRENCES: Final = 1_024
MAX_ENGINE_DEEP_INTERPRETATION_BYTES: Final = 16 * 1024 * 1024
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")
_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_PAIR_STABILITY_RULE = "exact-score-mate-wdl-v1"
_MATE_INTERPRETATION_RULE = "mover-relative-categorical-v1"


class EngineDeepInterpretationError(DomainValidationError):
    """The paired evidence or its deterministic interpretation is invalid."""


class EngineDecisionStatus(str, Enum):
    PLAYED_MOVE_MATCHES_BEST = "played_move_matches_best"
    CONFIRMED_MISSED_OPPORTUNITY = "confirmed_missed_opportunity"
    CONFIRMED_SEVERE_ERROR = "confirmed_severe_error"
    BELOW_CONFIRMATION_THRESHOLD = "below_confirmation_threshold"
    AMBIGUOUS_ENGINE_INSTABILITY = "ambiguous_engine_instability"
    INCOMPLETE_DEEP_EVIDENCE = "incomplete_deep_evidence"
    CATEGORICAL_MATE_COMPARISON = "categorical_mate_comparison"


def _strict_int(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EngineDeepInterpretationError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise EngineDeepInterpretationError(f"{label} is malformed")
    return value


def _move(value: object, label: str) -> str:
    if not isinstance(value, str) or not _MOVE_RE.fullmatch(value):
        raise EngineDeepInterpretationError(f"{label} is malformed")
    return value


def _typed_revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except (
        EngineDeepInterpretationError,
        EngineDeepExecutionError,
        EngineEpisodePlanError,
        MoveVocabularyError,
    ):
        raise
    except (AttributeError, TypeError, ValueError):
        raise EngineDeepInterpretationError(f"{label} is structurally invalid") from None


def _expectation_millionths(line: EngineDeepLineObservation, mover: str) -> int:
    wins, draws, losses = line.wdl_white
    return (2 * (wins if mover == "white" else losses) + draws) * 500


def _centipawns_for_mover(
    line: EngineDeepLineObservation, mover: str
) -> int | None:
    if line.centipawns_white is None:
        return None
    return line.centipawns_white if mover == "white" else -line.centipawns_white


def _mate_for_mover(
    line: EngineDeepLineObservation, mover: str
) -> int | None:
    if line.mate_for_white is None:
        return None
    return line.mate_for_white if mover == "white" else -line.mate_for_white


def _same_score(left: EngineDeepLineObservation, right: EngineDeepLineObservation) -> bool:
    return (
        left.score_kind == right.score_kind
        and left.centipawns_white == right.centipawns_white
        and left.mate_for_white == right.mate_for_white
        and left.wdl_white == right.wdl_white
    )


@dataclass(frozen=True, slots=True)
class EngineDeepInterpretationPolicy:
    """Frozen confirmation vocabulary; it does not change engine evidence."""

    vocabulary: MoveVocabularyParameters = DEFAULT_MOVE_VOCABULARY
    duplicate_line_stability_rule: str = _PAIR_STABILITY_RULE
    mate_interpretation_rule: str = _MATE_INTERPRETATION_RULE
    contract_version: str = ENGINE_DEEP_INTERPRETATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if type(self.vocabulary) is not MoveVocabularyParameters:
            raise EngineDeepInterpretationError("interpretation vocabulary is not typed")
        _typed_revalidate(self.vocabulary, "interpretation vocabulary")
        if self.duplicate_line_stability_rule != _PAIR_STABILITY_RULE:
            raise EngineDeepInterpretationError(
                "interpretation duplicate-line stability rule is unsupported"
            )
        if self.mate_interpretation_rule != _MATE_INTERPRETATION_RULE:
            raise EngineDeepInterpretationError(
                "interpretation mate rule is unsupported"
            )
        if self.contract_version != ENGINE_DEEP_INTERPRETATION_POLICY_VERSION:
            raise EngineDeepInterpretationError("interpretation policy version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "duplicate_line_stability_rule": self.duplicate_line_stability_rule,
            "mate_interpretation_rule": self.mate_interpretation_rule,
            "vocabulary": {
                "vocabulary_id": self.vocabulary.vocabulary_id,
                **self.vocabulary.identity_payload(),
            },
        }

    @property
    def policy_id(self) -> str:
        _typed_revalidate(self, "interpretation policy")
        return semantic_id(ENGINE_DEEP_INTERPRETATION_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY = EngineDeepInterpretationPolicy()

_MATE_COMPARISONS = frozenset(
    {
        "none",
        "incomplete",
        "played_root_matches_best_mate",
        "same_root_mate_disagreement",
        "best_forces_mate_played_not_forced_mate",
        "played_allows_forced_mate_against_mover",
        "forced_mate_reversed_against_mover",
        "retained_forced_mate_equal_distance",
        "retained_forced_mate_slower",
        "retained_forced_mate_faster_than_best",
        "forced_mate_against_mover_equal_distance",
        "forced_mate_against_mover_sooner",
        "forced_mate_against_mover_delayed_beyond_best",
        "played_escapes_best_forced_mate_against_mover",
        "played_finds_forced_mate_absent_from_best",
    }
)
_AMBIGUOUS_MATE_COMPARISONS = frozenset(
    {
        "same_root_mate_disagreement",
        "retained_forced_mate_faster_than_best",
        "forced_mate_against_mover_delayed_beyond_best",
        "played_escapes_best_forced_mate_against_mover",
        "played_finds_forced_mate_absent_from_best",
    }
)
_SEVERE_MATE_COMPARISONS = frozenset(
    {
        "best_forces_mate_played_not_forced_mate",
        "played_allows_forced_mate_against_mover",
        "forced_mate_reversed_against_mover",
        "forced_mate_against_mover_sooner",
    }
)


@dataclass(frozen=True, slots=True)
class EngineDeepDecisionAssessment:
    assessment_id: str
    policy_id: str
    priority_rank: int
    swing_event_id: str
    transition_id: str
    root_node_id: str
    root_observation_id: str
    root_fen: str
    ply: int
    phase: str
    played_move_uci: str
    screen_best_move_uci: str
    mover: str
    episode_ids: tuple[str, ...]
    alternative_request_id: str
    played_request_id: str
    alternative_observation_ids: tuple[str, ...]
    played_observation_id: str | None
    best_move_uci: str | None
    status: EngineDecisionStatus
    severity: MoveSeverity | None
    best_expectation_millionths: int | None
    played_expectation_millionths: int | None
    signed_expectation_delta_millionths: int | None
    wdl_loss_millionths: int | None
    best_centipawns_mover: int | None
    played_centipawns_mover: int | None
    centipawn_loss: int | None
    centipawn_comparison_status: str
    best_mate_for_mover: int | None
    played_mate_for_mover: int | None
    mate_comparison: str
    pair_stability: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.assessment_id, "assessment_id"),
            (self.policy_id, "assessment policy_id"),
            (self.swing_event_id, "assessment swing_event_id"),
            (self.transition_id, "assessment transition_id"),
            (self.root_node_id, "assessment root_node_id"),
            (self.root_observation_id, "assessment root_observation_id"),
            (self.alternative_request_id, "alternative request_id"),
            (self.played_request_id, "played request_id"),
        ):
            _identifier(value, label)
        _strict_int(self.priority_rank, "assessment priority rank", 1, 512)
        _strict_int(self.ply, "assessment ply", 1, 700)
        if (
            not isinstance(self.root_fen, str)
            or not self.root_fen
            or len(self.root_fen.encode("utf-8")) > 256
            or any(character in self.root_fen for character in "\r\n\x00")
        ):
            raise EngineDeepInterpretationError("assessment root FEN is invalid")
        fields = self.root_fen.split()
        if len(fields) != 6 or fields[1] not in {"w", "b"}:
            raise EngineDeepInterpretationError("assessment root FEN metadata is invalid")
        try:
            root_ply = (int(fields[5]) - 1) * 2 + int(fields[1] == "b")
        except ValueError:
            raise EngineDeepInterpretationError(
                "assessment root FEN fullmove is invalid"
            ) from None
        if root_ply + 1 != self.ply:
            raise EngineDeepInterpretationError(
                "assessment ply disagrees with its root FEN"
            )
        if self.phase not in {"opening", "middlegame", "endgame"}:
            raise EngineDeepInterpretationError("assessment phase is invalid")
        _move(self.played_move_uci, "assessment played move")
        _move(self.screen_best_move_uci, "assessment screen best move")
        expected_mover = "white" if fields[1] == "w" else "black"
        if self.mover != expected_mover:
            raise EngineDeepInterpretationError(
                "assessment mover disagrees with its root FEN"
            )
        if (
            type(self.episode_ids) is not tuple
            or not self.episode_ids
            or tuple(sorted(set(self.episode_ids))) != self.episode_ids
        ):
            raise EngineDeepInterpretationError(
                "assessment episode IDs are not canonical"
            )
        for episode_id in self.episode_ids:
            _identifier(episode_id, "assessment episode_id")
        if (
            type(self.alternative_observation_ids) is not tuple
            or len(set(self.alternative_observation_ids))
            != len(self.alternative_observation_ids)
        ):
            raise EngineDeepInterpretationError(
                "assessment alternative observation IDs are invalid"
            )
        for observation_id in self.alternative_observation_ids:
            _identifier(observation_id, "alternative observation_id")
        if not isinstance(self.status, EngineDecisionStatus):
            raise EngineDeepInterpretationError("assessment status is invalid")
        if self.played_observation_id is not None:
            _identifier(self.played_observation_id, "played observation_id")
        if self.best_move_uci is not None:
            _move(self.best_move_uci, "assessment best move")
        if bool(self.alternative_observation_ids) != (self.best_move_uci is not None):
            raise EngineDeepInterpretationError(
                "assessment best move disagrees with alternative evidence"
            )
        if self.severity is not None and not isinstance(self.severity, MoveSeverity):
            raise EngineDeepInterpretationError("assessment severity is invalid")
        for value, label in (
            (self.best_expectation_millionths, "best expectation"),
            (self.played_expectation_millionths, "played expectation"),
            (self.wdl_loss_millionths, "WDL loss"),
        ):
            if value is not None:
                _strict_int(value, label, 0, 1_000_000)
        if self.signed_expectation_delta_millionths is not None:
            _strict_int(
                self.signed_expectation_delta_millionths,
                "signed expectation delta",
                -1_000_000,
                1_000_000,
            )
        expectation_values = (
            self.best_expectation_millionths,
            self.played_expectation_millionths,
            self.signed_expectation_delta_millionths,
        )
        if any(value is None for value in expectation_values) and any(
            value is not None for value in expectation_values
        ):
            raise EngineDeepInterpretationError(
                "assessment expectation comparison is partial"
            )
        if self.signed_expectation_delta_millionths is not None and (
            self.signed_expectation_delta_millionths
            != self.best_expectation_millionths
            - self.played_expectation_millionths  # type: ignore[operator]
        ):
            raise EngineDeepInterpretationError(
                "assessment signed expectation delta is inconsistent"
            )
        if self.wdl_loss_millionths is not None and (
            self.signed_expectation_delta_millionths is None
            or self.signed_expectation_delta_millionths < 0
            or self.wdl_loss_millionths
            != self.signed_expectation_delta_millionths
        ):
            raise EngineDeepInterpretationError("assessment WDL loss is inconsistent")
        for value, label in (
            (self.best_centipawns_mover, "best mover centipawns"),
            (self.played_centipawns_mover, "played mover centipawns"),
        ):
            if value is not None:
                _strict_int(value, label, -100_000, 100_000)
        if self.centipawn_loss is not None:
            _strict_int(self.centipawn_loss, "centipawn loss", 0, 200_000)
        cp_values = (self.best_centipawns_mover, self.played_centipawns_mover)
        if any(value is None for value in cp_values) and any(
            value is not None for value in cp_values
        ):
            raise EngineDeepInterpretationError(
                "assessment centipawn comparison is partial"
            )
        if self.centipawn_loss is not None and (
            self.best_centipawns_mover is None
            or self.played_centipawns_mover is None
            or self.centipawn_loss
            != self.best_centipawns_mover - self.played_centipawns_mover
        ):
            raise EngineDeepInterpretationError(
                "assessment centipawn loss is inconsistent"
            )
        if self.centipawn_comparison_status not in {
            "available",
            "incomplete",
            "non_centipawn",
            "ambiguous_pair",
        }:
            raise EngineDeepInterpretationError(
                "assessment centipawn comparison status is invalid"
            )
        if (self.centipawn_comparison_status == "available") != (
            self.centipawn_loss is not None
        ):
            raise EngineDeepInterpretationError(
                "assessment centipawn availability is inconsistent"
            )
        for value, label in (
            (self.best_mate_for_mover, "best mate for mover"),
            (self.played_mate_for_mover, "played mate for mover"),
        ):
            if value is not None and (
                type(value) is not int or value == 0 or abs(value) > 10**9
            ):
                raise EngineDeepInterpretationError(f"{label} is invalid")
        if self.mate_comparison not in _MATE_COMPARISONS:
            raise EngineDeepInterpretationError("assessment mate comparison is invalid")
        if self.pair_stability not in {
            "incomplete",
            "played_move_absent_from_multipv",
            "exact_duplicate_match",
            "exact_duplicate_mismatch",
        }:
            raise EngineDeepInterpretationError(
                "assessment pair stability is invalid"
            )
        if self.status in {
            EngineDecisionStatus.AMBIGUOUS_ENGINE_INSTABILITY,
            EngineDecisionStatus.INCOMPLETE_DEEP_EVIDENCE,
        } and (
            self.severity is not None
            or self.wdl_loss_millionths is not None
            or self.centipawn_loss is not None
        ):
            raise EngineDeepInterpretationError(
                "non-confirmed assessment publishes a loss or severity"
            )
        if self.assessment_id != semantic_id(
            ENGINE_DEEP_DECISION_ASSESSMENT_VERSION, self._content_mapping()
        ):
            raise EngineDeepInterpretationError("assessment identity is inconsistent")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "alternative_observation_ids": list(self.alternative_observation_ids),
            "alternative_request_id": self.alternative_request_id,
            "best_centipawns_mover": self.best_centipawns_mover,
            "best_expectation_millionths": self.best_expectation_millionths,
            "best_mate_for_mover": self.best_mate_for_mover,
            "best_move_uci": self.best_move_uci,
            "best_observation_id": (
                self.alternative_observation_ids[0]
                if self.alternative_observation_ids
                else None
            ),
            "centipawn_comparison_status": self.centipawn_comparison_status,
            "centipawn_loss": self.centipawn_loss,
            "episode_ids": list(self.episode_ids),
            "mate_comparison": self.mate_comparison,
            "mover": self.mover,
            "pair_stability": self.pair_stability,
            "phase": self.phase,
            "played_centipawns_mover": self.played_centipawns_mover,
            "played_expectation_millionths": self.played_expectation_millionths,
            "played_mate_for_mover": self.played_mate_for_mover,
            "played_move_uci": self.played_move_uci,
            "played_observation_id": self.played_observation_id,
            "played_request_id": self.played_request_id,
            "ply": self.ply,
            "policy_id": self.policy_id,
            "priority_rank": self.priority_rank,
            "root_fen": self.root_fen,
            "root_node_id": self.root_node_id,
            "root_observation_id": self.root_observation_id,
            "screen_best_move_uci": self.screen_best_move_uci,
            "severity": None if self.severity is None else self.severity.value,
            "signed_expectation_delta_millionths": (
                self.signed_expectation_delta_millionths
            ),
            "status": self.status.value,
            "swing_event_id": self.swing_event_id,
            "transition_id": self.transition_id,
            "wdl_loss_millionths": self.wdl_loss_millionths,
        }

    def _mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "decision assessment")
        return {"assessment_id": self.assessment_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class EngineDeepEpisodeOccurrence:
    occurrence_id: str
    assessment_id: str
    episode_id: str
    game_id: str
    swing_event_id: str
    transition_id: str
    ply: int
    phase: str
    mover: str
    played_move_uci: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.occurrence_id, "occurrence_id"),
            (self.assessment_id, "occurrence assessment_id"),
            (self.episode_id, "occurrence episode_id"),
            (self.swing_event_id, "occurrence swing_event_id"),
            (self.transition_id, "occurrence transition_id"),
        ):
            _identifier(value, label)
        if not isinstance(self.game_id, str) or not self.game_id or len(self.game_id.encode("utf-8")) > 512 or any(item in self.game_id for item in "\r\n\x00"):
            raise EngineDeepInterpretationError("occurrence game_id is invalid")
        _strict_int(self.ply, "occurrence ply", 1, 700)
        if self.phase not in {"opening", "middlegame", "endgame"}:
            raise EngineDeepInterpretationError("occurrence phase is invalid")
        if self.mover not in {"white", "black"}:
            raise EngineDeepInterpretationError("occurrence mover is invalid")
        _move(self.played_move_uci, "occurrence played move")
        if self.occurrence_id != semantic_id(ENGINE_DEEP_EPISODE_OCCURRENCE_VERSION, self._content_mapping()):
            raise EngineDeepInterpretationError("occurrence identity is inconsistent")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "assessment_id": self.assessment_id,
            "episode_id": self.episode_id,
            "game_id": self.game_id,
            "mover": self.mover,
            "phase": self.phase,
            "played_move_uci": self.played_move_uci,
            "ply": self.ply,
            "swing_event_id": self.swing_event_id,
            "transition_id": self.transition_id,
        }

    def _mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "episode occurrence")
        return {"occurrence_id": self.occurrence_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class EngineDeepInterpretationCoverage:
    planned_transition_count: int
    assessed_transition_count: int
    incomplete_transition_count: int
    ambiguous_transition_count: int
    matched_best_transition_count: int
    below_threshold_transition_count: int
    confirmed_missed_opportunity_transition_count: int
    confirmed_severe_transition_count: int
    categorical_mate_transition_count: int
    categorical_mate_severe_count: int
    occurrence_count: int

    def __post_init__(self) -> None:
        for value, label in (
            (self.planned_transition_count, "planned transitions"),
            (self.assessed_transition_count, "assessed transitions"),
            (self.incomplete_transition_count, "incomplete transitions"),
            (self.ambiguous_transition_count, "ambiguous transitions"),
            (self.matched_best_transition_count, "matched-best transitions"),
            (self.below_threshold_transition_count, "below-threshold transitions"),
            (
                self.confirmed_missed_opportunity_transition_count,
                "confirmed missed opportunities",
            ),
            (self.confirmed_severe_transition_count, "confirmed severe errors"),
            (self.categorical_mate_transition_count, "categorical mate comparisons"),
            (self.categorical_mate_severe_count, "severe mate comparisons"),
            (self.occurrence_count, "occurrences"),
        ):
            _strict_int(value, label, 0, MAX_ENGINE_DEEP_INTERPRETATION_OCCURRENCES)
        if self.assessed_transition_count != self.planned_transition_count:
            raise EngineDeepInterpretationError("coverage does not assess every planned transition")
        exhaustive = (
            self.incomplete_transition_count
            + self.ambiguous_transition_count
            + self.matched_best_transition_count
            + self.below_threshold_transition_count
            + self.confirmed_missed_opportunity_transition_count
            + self.confirmed_severe_transition_count
            + self.categorical_mate_transition_count
        )
        if exhaustive != self.assessed_transition_count:
            raise EngineDeepInterpretationError(
                "coverage status buckets do not conserve transitions"
            )
        if self.categorical_mate_severe_count > self.categorical_mate_transition_count:
            raise EngineDeepInterpretationError(
                "severe mate coverage exceeds categorical mate coverage"
            )

    def _mapping(self) -> dict[str, object]:
        return {
            "ambiguous_transition_count": self.ambiguous_transition_count,
            "assessed_transition_count": self.assessed_transition_count,
            "below_threshold_transition_count": self.below_threshold_transition_count,
            "categorical_mate_severe_count": self.categorical_mate_severe_count,
            "categorical_mate_transition_count": self.categorical_mate_transition_count,
            "confirmed_missed_opportunity_transition_count": (
                self.confirmed_missed_opportunity_transition_count
            ),
            "confirmed_severe_transition_count": self.confirmed_severe_transition_count,
            "contract_version": ENGINE_DEEP_INTERPRETATION_COVERAGE_VERSION,
            "incomplete_transition_count": self.incomplete_transition_count,
            "matched_best_transition_count": self.matched_best_transition_count,
            "occurrence_count": self.occurrence_count,
            "planned_transition_count": self.planned_transition_count,
        }


def _validate_request_pair(
    alternative: EngineDeepRequest,
    played: EngineDeepRequest,
) -> None:
    if alternative.request_kind != "root_multipv_alternatives":
        raise EngineDeepInterpretationError("alternative request kind is invalid")
    if played.request_kind != "root_played_move":
        raise EngineDeepInterpretationError("played request kind is invalid")
    for name in (
        "policy_id",
        "priority_rank",
        "swing_event_id",
        "transition_id",
        "episode_ids",
        "root_node_id",
        "root_observation_id",
        "root_fen",
        "played_move_uci",
        "screen_best_move_uci",
        "node_limit",
    ):
        if getattr(alternative, name) != getattr(played, name):
            raise EngineDeepInterpretationError(
                f"paired deep requests disagree on {name}"
            )


def _pair_stability(
    played_move_uci: str,
    alternative_lines: tuple[EngineDeepLineObservation, ...],
    played_line: EngineDeepLineObservation,
) -> str:
    duplicate = next(
        (
            line
            for line in alternative_lines
            if line.root_move_uci == played_move_uci
        ),
        None,
    )
    if duplicate is None:
        return "played_move_absent_from_multipv"
    return (
        "exact_duplicate_match"
        if _same_score(duplicate, played_line)
        else "exact_duplicate_mismatch"
    )


def _mate_category(
    *,
    best_move_uci: str,
    played_move_uci: str,
    best_mate: int | None,
    played_mate: int | None,
    pair_stability: str,
) -> str:
    if pair_stability == "exact_duplicate_mismatch" and (
        best_move_uci == played_move_uci
    ):
        return "same_root_mate_disagreement"
    if best_move_uci == played_move_uci:
        return "played_root_matches_best_mate"
    if best_mate is None:
        if played_mate is None:  # pragma: no cover - caller invokes only for mate
            return "none"
        return (
            "played_finds_forced_mate_absent_from_best"
            if played_mate > 0
            else "played_allows_forced_mate_against_mover"
        )
    if played_mate is None:
        return (
            "best_forces_mate_played_not_forced_mate"
            if best_mate > 0
            else "played_escapes_best_forced_mate_against_mover"
        )
    if best_mate > 0 and played_mate < 0:
        return "forced_mate_reversed_against_mover"
    if best_mate < 0 and played_mate > 0:
        return "played_finds_forced_mate_absent_from_best"
    best_distance = abs(best_mate)
    played_distance = abs(played_mate)
    if best_mate > 0:
        if played_distance == best_distance:
            return "retained_forced_mate_equal_distance"
        if played_distance > best_distance:
            return "retained_forced_mate_slower"
        return "retained_forced_mate_faster_than_best"
    if played_distance == best_distance:
        return "forced_mate_against_mover_equal_distance"
    if played_distance < best_distance:
        return "forced_mate_against_mover_sooner"
    return "forced_mate_against_mover_delayed_beyond_best"


def _assessment_content(values: dict[str, object]) -> dict[str, object]:
    severity = values["severity"]
    alternative_ids = values["alternative_observation_ids"]
    return {
        "alternative_observation_ids": list(alternative_ids),
        "alternative_request_id": values["alternative_request_id"],
        "best_centipawns_mover": values["best_centipawns_mover"],
        "best_expectation_millionths": values["best_expectation_millionths"],
        "best_mate_for_mover": values["best_mate_for_mover"],
        "best_move_uci": values["best_move_uci"],
        "best_observation_id": alternative_ids[0] if alternative_ids else None,
        "centipawn_comparison_status": values["centipawn_comparison_status"],
        "centipawn_loss": values["centipawn_loss"],
        "episode_ids": list(values["episode_ids"]),
        "mate_comparison": values["mate_comparison"],
        "mover": values["mover"],
        "pair_stability": values["pair_stability"],
        "phase": values["phase"],
        "played_centipawns_mover": values["played_centipawns_mover"],
        "played_expectation_millionths": values["played_expectation_millionths"],
        "played_mate_for_mover": values["played_mate_for_mover"],
        "played_move_uci": values["played_move_uci"],
        "played_observation_id": values["played_observation_id"],
        "played_request_id": values["played_request_id"],
        "ply": values["ply"],
        "policy_id": values["policy_id"],
        "priority_rank": values["priority_rank"],
        "root_fen": values["root_fen"],
        "root_node_id": values["root_node_id"],
        "root_observation_id": values["root_observation_id"],
        "screen_best_move_uci": values["screen_best_move_uci"],
        "severity": None if severity is None else severity.value,
        "signed_expectation_delta_millionths": values[
            "signed_expectation_delta_millionths"
        ],
        "status": values["status"].value,
        "swing_event_id": values["swing_event_id"],
        "transition_id": values["transition_id"],
        "wdl_loss_millionths": values["wdl_loss_millionths"],
    }


def _assessment_from_pair(
    policy: EngineDeepInterpretationPolicy,
    alternative: EngineDeepRequest,
    played: EngineDeepRequest,
    alt_lines: tuple[EngineDeepLineObservation, ...],
    played_lines: tuple[EngineDeepLineObservation, ...],
    swing: EngineSwingEvent,
) -> EngineDeepDecisionAssessment:
    _validate_request_pair(alternative, played)
    best = alt_lines[0] if alt_lines else None
    played_line = played_lines[0] if played_lines else None
    values: dict[str, object] = {
        "policy_id": policy.policy_id,
        "priority_rank": alternative.priority_rank,
        "swing_event_id": swing.swing_event_id,
        "transition_id": alternative.transition_id,
        "root_node_id": alternative.root_node_id,
        "root_observation_id": alternative.root_observation_id,
        "root_fen": alternative.root_fen,
        "ply": swing.ply,
        "phase": swing.phase,
        "played_move_uci": alternative.played_move_uci,
        "screen_best_move_uci": alternative.screen_best_move_uci,
        "mover": swing.mover,
        "episode_ids": alternative.episode_ids,
        "alternative_request_id": alternative.request_id,
        "played_request_id": played.request_id,
        "alternative_observation_ids": tuple(
            line.observation_id for line in alt_lines
        ),
        "played_observation_id": (
            None if played_line is None else played_line.observation_id
        ),
        "best_move_uci": None if best is None else best.root_move_uci,
        "status": EngineDecisionStatus.INCOMPLETE_DEEP_EVIDENCE,
        "severity": None,
        "best_expectation_millionths": None,
        "played_expectation_millionths": None,
        "signed_expectation_delta_millionths": None,
        "wdl_loss_millionths": None,
        "best_centipawns_mover": None,
        "played_centipawns_mover": None,
        "centipawn_loss": None,
        "centipawn_comparison_status": "incomplete",
        "best_mate_for_mover": None,
        "played_mate_for_mover": None,
        "mate_comparison": "incomplete",
        "pair_stability": "incomplete",
    }
    complete = (
        len(alt_lines) == alternative.multi_pv
        and len(played_lines) == 1
        and best is not None
        and played_line is not None
    )
    if complete:
        pair_stability = _pair_stability(
            alternative.played_move_uci,
            alt_lines,
            played_line,
        )
        values["pair_stability"] = pair_stability
        best_mate = _mate_for_mover(best, swing.mover)
        played_mate = _mate_for_mover(played_line, swing.mover)
        values["best_mate_for_mover"] = best_mate
        values["played_mate_for_mover"] = played_mate
        if best_mate is not None or played_mate is not None:
            mate_comparison = _mate_category(
                best_move_uci=best.root_move_uci,
                played_move_uci=alternative.played_move_uci,
                best_mate=best_mate,
                played_mate=played_mate,
                pair_stability=pair_stability,
            )
            values["mate_comparison"] = mate_comparison
            values["centipawn_comparison_status"] = "non_centipawn"
            if (
                pair_stability == "exact_duplicate_mismatch"
                or mate_comparison in _AMBIGUOUS_MATE_COMPARISONS
            ):
                values["status"] = (
                    EngineDecisionStatus.AMBIGUOUS_ENGINE_INSTABILITY
                )
            elif best.root_move_uci == alternative.played_move_uci:
                values["status"] = EngineDecisionStatus.PLAYED_MOVE_MATCHES_BEST
                values["severity"] = MoveSeverity.NONE
            else:
                values["status"] = (
                    EngineDecisionStatus.CATEGORICAL_MATE_COMPARISON
                )
                if mate_comparison in _SEVERE_MATE_COMPARISONS:
                    values["severity"] = MoveSeverity.SEVERE
        else:
            values["mate_comparison"] = "none"
            best_expected = _expectation_millionths(best, swing.mover)
            played_expected = _expectation_millionths(played_line, swing.mover)
            signed_delta = best_expected - played_expected
            best_cp = _centipawns_for_mover(best, swing.mover)
            played_cp = _centipawns_for_mover(played_line, swing.mover)
            if best_cp is None or played_cp is None:  # pragma: no cover
                raise EngineDeepInterpretationError(
                    "centipawn pair omitted centipawn values"
                )
            signed_cp = best_cp - played_cp
            values.update(
                {
                    "best_expectation_millionths": best_expected,
                    "played_expectation_millionths": played_expected,
                    "signed_expectation_delta_millionths": signed_delta,
                    "best_centipawns_mover": best_cp,
                    "played_centipawns_mover": played_cp,
                }
            )
            unstable = (
                pair_stability == "exact_duplicate_mismatch"
                or signed_delta < 0
                or signed_cp < 0
            )
            if unstable:
                values["status"] = (
                    EngineDecisionStatus.AMBIGUOUS_ENGINE_INSTABILITY
                )
                values["centipawn_comparison_status"] = "ambiguous_pair"
            else:
                severity = classify_severity(signed_delta, policy.vocabulary)
                values.update(
                    {
                        "severity": severity,
                        "wdl_loss_millionths": signed_delta,
                        "centipawn_loss": signed_cp,
                        "centipawn_comparison_status": "available",
                    }
                )
                if best.root_move_uci == alternative.played_move_uci:
                    values["status"] = (
                        EngineDecisionStatus.PLAYED_MOVE_MATCHES_BEST
                    )
                elif severity is MoveSeverity.SEVERE:
                    values["status"] = EngineDecisionStatus.CONFIRMED_SEVERE_ERROR
                elif severity is not MoveSeverity.NONE:
                    values["status"] = (
                        EngineDecisionStatus.CONFIRMED_MISSED_OPPORTUNITY
                    )
                else:
                    values["status"] = (
                        EngineDecisionStatus.BELOW_CONFIRMATION_THRESHOLD
                    )
    content = _assessment_content(values)
    return EngineDeepDecisionAssessment(
        assessment_id=semantic_id(
            ENGINE_DEEP_DECISION_ASSESSMENT_VERSION,
            content,
        ),
        **values,  # type: ignore[arg-type]
    )


def _coverage_from_assessments(
    assessments: tuple[EngineDeepDecisionAssessment, ...],
    occurrence_count: int,
) -> EngineDeepInterpretationCoverage:
    def count(status: EngineDecisionStatus) -> int:
        return sum(item.status is status for item in assessments)

    return EngineDeepInterpretationCoverage(
        planned_transition_count=len(assessments),
        assessed_transition_count=len(assessments),
        incomplete_transition_count=count(
            EngineDecisionStatus.INCOMPLETE_DEEP_EVIDENCE
        ),
        ambiguous_transition_count=count(
            EngineDecisionStatus.AMBIGUOUS_ENGINE_INSTABILITY
        ),
        matched_best_transition_count=count(
            EngineDecisionStatus.PLAYED_MOVE_MATCHES_BEST
        ),
        below_threshold_transition_count=count(
            EngineDecisionStatus.BELOW_CONFIRMATION_THRESHOLD
        ),
        confirmed_missed_opportunity_transition_count=count(
            EngineDecisionStatus.CONFIRMED_MISSED_OPPORTUNITY
        ),
        confirmed_severe_transition_count=count(
            EngineDecisionStatus.CONFIRMED_SEVERE_ERROR
        ),
        categorical_mate_transition_count=count(
            EngineDecisionStatus.CATEGORICAL_MATE_COMPARISON
        ),
        categorical_mate_severe_count=sum(
            item.status is EngineDecisionStatus.CATEGORICAL_MATE_COMPARISON
            and item.severity is MoveSeverity.SEVERE
            for item in assessments
        ),
        occurrence_count=occurrence_count,
    )


@dataclass(frozen=True, slots=True)
class EngineDeepInterpretation:
    evidence_set_id: str
    plan_id: str
    policy: EngineDeepInterpretationPolicy
    assessments: tuple[EngineDeepDecisionAssessment, ...]
    occurrences: tuple[EngineDeepEpisodeOccurrence, ...]
    coverage: EngineDeepInterpretationCoverage
    _evidence_set: EngineDeepEvidenceSet = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        _identifier(self.evidence_set_id, "interpretation evidence_set_id")
        _identifier(self.plan_id, "interpretation plan_id")
        if type(self.policy) is not EngineDeepInterpretationPolicy or type(self._evidence_set) is not EngineDeepEvidenceSet:
            raise EngineDeepInterpretationError("interpretation retained source is not typed")
        _typed_revalidate(self.policy, "interpretation policy")
        if type(self.assessments) is not tuple or not self.assessments or len(self.assessments) > MAX_ENGINE_DEEP_INTERPRETATIONS or any(type(item) is not EngineDeepDecisionAssessment for item in self.assessments):
            raise EngineDeepInterpretationError("interpretation assessments are invalid")
        assessment_keys = tuple(
            (item.priority_rank, item.transition_id) for item in self.assessments
        )
        if assessment_keys != tuple(sorted(assessment_keys)) or len({item.transition_id for item in self.assessments}) != len(self.assessments):
            raise EngineDeepInterpretationError("interpretation assessments are not canonical")
        for item in self.assessments:
            _typed_revalidate(item, "interpretation assessment")
        if type(self.occurrences) is not tuple or len(self.occurrences) > MAX_ENGINE_DEEP_INTERPRETATION_OCCURRENCES or any(type(item) is not EngineDeepEpisodeOccurrence for item in self.occurrences):
            raise EngineDeepInterpretationError("interpretation occurrences are invalid")
        occurrence_keys = tuple(
            (item.game_id, item.ply, item.episode_id, item.transition_id)
            for item in self.occurrences
        )
        if occurrence_keys != tuple(sorted(occurrence_keys)) or len(
            {item.occurrence_id for item in self.occurrences}
        ) != len(self.occurrences):
            raise EngineDeepInterpretationError("interpretation occurrences are not canonical")
        for item in self.occurrences:
            _typed_revalidate(item, "interpretation occurrence")
        if type(self.coverage) is not EngineDeepInterpretationCoverage:
            raise EngineDeepInterpretationError("interpretation coverage is not typed")
        self.coverage.__post_init__()
        if self.coverage != _coverage_from_assessments(
            self.assessments, len(self.occurrences)
        ):
            raise EngineDeepInterpretationError("interpretation coverage does not conserve assessments")

    def _content_mapping_unchecked(self) -> dict[str, object]:
        return {
            "assessments": [item._mapping() for item in self.assessments],
            "claim_boundary": {
                "complete_game_error_coverage_claimed": False,
                "engine_claim_is_contract_bounded": True,
                "engine_origin_independently_authenticated": False,
                "objective_truth_claimed": False,
                "outcomes_used": False,
                "persistence_performed": False,
                "puzzle_ready_claimed": False,
                "selected_candidate_coverage_only": True,
                "source_evidence_replayed": True,
                "store_presence_claimed": False,
            },
            "contract_version": ENGINE_DEEP_INTERPRETATION_VERSION,
            "coverage": self.coverage._mapping(),
            "evidence": self._evidence_set._mapping_unchecked(),
            "line_catalog": [
                line._mapping() for line in self._evidence_set.observations
            ],
            "occurrences": [item._mapping() for item in self.occurrences],
            "plan_id": self.plan_id,
            "policy": self.policy.to_mapping(),
        }

    def _interpretation_id_unchecked(self) -> str:
        return semantic_id(ENGINE_DEEP_INTERPRETATION_VERSION, self._content_mapping_unchecked())

    @property
    def interpretation_id(self) -> str:
        validate_engine_deep_interpretation(self)
        return self._interpretation_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_deep_interpretation(self)
        mapping, _raw = _bounded_mapping_unchecked(self)
        return mapping

    def resolve_line(self, observation_id: str) -> EngineDeepLineObservation:
        """Resolve one retained legal line after complete interpretation replay."""

        validate_engine_deep_interpretation(self)
        _identifier(observation_id, "resolved observation_id")
        for line in self._evidence_set.observations:
            if line.observation_id == observation_id:
                return line
        raise EngineDeepInterpretationError(
            "resolved observation_id is not retained by this interpretation"
        )


def _derive_after_replay(
    evidence_set: EngineDeepEvidenceSet,
    policy: EngineDeepInterpretationPolicy,
) -> EngineDeepInterpretation:
    plan = evidence_set.episode_plan
    request_by_transition: dict[str, dict[str, EngineDeepRequest]] = {}
    for request in plan.deep_requests:
        group = request_by_transition.setdefault(request.transition_id, {})
        if request.request_kind in group:
            raise EngineDeepInterpretationError(
                "deep plan repeats one request kind for a transition"
            )
        group[request.request_kind] = request
    if (
        not request_by_transition
        or len(request_by_transition) > MAX_ENGINE_DEEP_INTERPRETATIONS
    ):
        raise EngineDeepInterpretationError(
            "deep plan transition count is empty or exceeds the bound"
        )
    observations: dict[str, list[EngineDeepLineObservation]] = {
        request.request_id: [] for request in plan.deep_requests
    }
    for line in evidence_set.observations:
        observations[line.request_id].append(line)
    swing_by_id = {item.swing_event_id: item for item in plan.swings}
    assessments_list: list[EngineDeepDecisionAssessment] = []
    for requests in request_by_transition.values():
        if set(requests) != {
            "root_multipv_alternatives",
            "root_played_move",
        }:
            raise EngineDeepInterpretationError(
                "deep plan does not contain one complete request pair"
            )
        alternative = requests["root_multipv_alternatives"]
        played = requests["root_played_move"]
        _validate_request_pair(alternative, played)
        swing = swing_by_id.get(alternative.swing_event_id)
        if (
            swing is None
            or swing.transition_id != alternative.transition_id
            or swing.parent_node_id != alternative.root_node_id
            or swing.before_observation_id != alternative.root_observation_id
            or swing.played_move_uci != alternative.played_move_uci
            or swing.screen_best_move_uci != alternative.screen_best_move_uci
        ):
            raise EngineDeepInterpretationError(
                "deep request pair has foreign swing lineage"
            )
        assessments_list.append(
            _assessment_from_pair(
                policy,
                alternative,
                played,
                tuple(observations[alternative.request_id]),
                tuple(observations[played.request_id]),
                swing,
            )
        )
    assessments = tuple(
        sorted(
            assessments_list,
            key=lambda item: (item.priority_rank, item.transition_id),
        )
    )
    episode_by_id = {item.episode_id: item for item in plan.episodes}
    selected_episode_ids = set(plan.selected_episode_ids)
    occurrences: list[EngineDeepEpisodeOccurrence] = []
    for assessment in assessments:
        for episode_id in assessment.episode_ids:
            episode = episode_by_id.get(episode_id)
            if (
                episode is None
                or episode_id not in selected_episode_ids
                or episode.representative_transition_id
                != assessment.transition_id
            ):
                raise EngineDeepInterpretationError(
                    "deep request has foreign selected-episode lineage"
                )
            content = {
                "assessment_id": assessment.assessment_id,
                "episode_id": episode_id,
                "game_id": episode.game_id,
                "mover": assessment.mover,
                "phase": assessment.phase,
                "played_move_uci": assessment.played_move_uci,
                "ply": assessment.ply,
                "swing_event_id": assessment.swing_event_id,
                "transition_id": assessment.transition_id,
            }
            occurrences.append(
                EngineDeepEpisodeOccurrence(
                    occurrence_id=semantic_id(
                        ENGINE_DEEP_EPISODE_OCCURRENCE_VERSION,
                        content,
                    ),
                    assessment_id=assessment.assessment_id,
                    episode_id=episode_id,
                    game_id=episode.game_id,
                    swing_event_id=assessment.swing_event_id,
                    transition_id=assessment.transition_id,
                    ply=assessment.ply,
                    phase=assessment.phase,
                    mover=assessment.mover,
                    played_move_uci=assessment.played_move_uci,
                )
            )
    ordered_occurrences = tuple(
        sorted(
            occurrences,
            key=lambda item: (
                item.game_id,
                item.ply,
                item.episode_id,
                item.transition_id,
            ),
        )
    )
    if {item.transition_id for item in ordered_occurrences} != {
        item.transition_id for item in assessments
    }:
        raise EngineDeepInterpretationError(
            "deep interpretation contains an assessment without an occurrence"
        )
    return EngineDeepInterpretation(
        evidence_set_id=evidence_set._evidence_set_id_unchecked(),
        plan_id=plan._plan_id_unchecked(),
        policy=policy,
        assessments=assessments,
        occurrences=ordered_occurrences,
        coverage=_coverage_from_assessments(
            assessments, len(ordered_occurrences)
        ),
        _evidence_set=evidence_set,
    )


def build_engine_deep_interpretation(evidence_set: EngineDeepEvidenceSet, *, policy: EngineDeepInterpretationPolicy = DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY) -> EngineDeepInterpretation:
    """Interpret retained evidence without running an engine or using outcomes."""
    if type(policy) is not EngineDeepInterpretationPolicy:
        raise EngineDeepInterpretationError("policy must be EngineDeepInterpretationPolicy")
    _typed_revalidate(policy, "interpretation policy")
    validate_engine_deep_evidence_set(evidence_set)
    return _derive_after_replay(evidence_set, policy)


def validate_engine_deep_interpretation(value: EngineDeepInterpretation) -> None:
    if type(value) is not EngineDeepInterpretation:
        raise EngineDeepInterpretationError("interpretation must be EngineDeepInterpretation")
    try:
        value.__post_init__()
        validate_engine_deep_evidence_set(value._evidence_set)
        expected = _derive_after_replay(value._evidence_set, value.policy)
    except (EngineDeepInterpretationError, EngineDeepExecutionError, EngineEpisodePlanError, MoveVocabularyError):
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineDeepInterpretationError("interpretation is structurally forged") from None
    for name in ("evidence_set_id", "plan_id", "assessments", "occurrences", "coverage"):
        if getattr(value, name) != getattr(expected, name):
            raise EngineDeepInterpretationError(f"interpretation {name} disagrees with complete source replay")


def _bounded_mapping_unchecked(value: EngineDeepInterpretation) -> tuple[dict[str, object], bytes]:
    try:
        content = value._content_mapping_unchecked()
        mapping = {"interpretation_id": semantic_id(ENGINE_DEEP_INTERPRETATION_VERSION, content), **content}
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
    except (AttributeError, TypeError, ValueError, UnicodeError) as exc:
        raise EngineDeepInterpretationError("interpretation cannot be canonically emitted") from exc
    if len(raw) > MAX_ENGINE_DEEP_INTERPRETATION_BYTES:
        raise EngineDeepInterpretationError("canonical interpretation exceeds its byte bound")
    return mapping, raw


def render_engine_deep_interpretation_bytes(value: EngineDeepInterpretation) -> bytes:
    validate_engine_deep_interpretation(value)
    _mapping, raw = _bounded_mapping_unchecked(value)
    return raw


def validate_engine_deep_interpretation_bytes(raw: bytes, *, evidence_set: EngineDeepEvidenceSet, policy: EngineDeepInterpretationPolicy = DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY) -> EngineDeepInterpretation:
    if type(raw) is not bytes or not raw or len(raw) > MAX_ENGINE_DEEP_INTERPRETATION_BYTES:
        raise EngineDeepInterpretationError("interpretation bytes are empty or oversized")
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError, ValueError):
        raise EngineDeepInterpretationError("interpretation JSON is malformed") from None
    value = build_engine_deep_interpretation(evidence_set, policy=policy)
    expected = render_engine_deep_interpretation_bytes(value)
    if not isinstance(parsed, dict) or raw != expected:
        raise EngineDeepInterpretationError("interpretation bytes disagree with complete source replay")
    return value


__all__ = [
    "DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY", "ENGINE_DEEP_INTERPRETATION_VERSION",
    "MAX_ENGINE_DEEP_INTERPRETATION_BYTES", "EngineDecisionStatus",
    "EngineDeepDecisionAssessment", "EngineDeepEpisodeOccurrence",
    "EngineDeepInterpretation", "EngineDeepInterpretationCoverage",
    "EngineDeepInterpretationError", "EngineDeepInterpretationPolicy",
    "build_engine_deep_interpretation", "render_engine_deep_interpretation_bytes",
    "validate_engine_deep_interpretation", "validate_engine_deep_interpretation_bytes",
]
