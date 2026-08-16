"""Facts-first annotated chess replay with temporary engine-line branches.

The canonical mainline is immutable.  An engine line is presentation-only,
must legally replay from the exact pre-move checkpoint, and records an exact
return to the player's actual move.  All prose is deterministic and cites the
structured facts that support it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Iterable

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chess_notation import (
    CHESS_NOTATION_VERSION,
    MechanicalMotif,
    NotationMove,
    replay_uci_notation,
)
from probability_lab.classification_evidence import GameClassificationEvidence
from probability_lab.domain import DomainValidationError, require_nonempty, utc_text
from probability_lab.move_vocabulary import (
    MOVE_VOCABULARY_CONTRACT_VERSION,
    MoveGameEvidence,
    MoveLabel,
    MoveSeverity,
)
from probability_lab.performance import PerformanceEngineContract


ANNOTATED_REPLAY_CONTRACT_VERSION = "annotated-game-replay-v1"
ANNOTATED_REPLAY_TEMPLATE_VERSION = "deterministic-chess-explanations-v1"
MAX_REPLAY_PV_BYTES = 4 * 1024
MAX_REPLAY_PV_PLIES = 64
MAX_REPLAY_VARIATIONS = 64
MAX_REPLAY_FACTS_PER_MOVE = 32
MAX_REPLAY_TEXT_PER_MOVE = 1024
MAX_REPLAY_TOTAL_TEXT = 1024 * 1024
MAX_REPLAY_OUTPUT_BYTES = 4 * 1024 * 1024
_UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_.:-]{0,95}$", re.ASCII)
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_SEVERITY_RANK = {
    MoveSeverity.NONE: 0,
    MoveSeverity.INACCURACY: 1,
    MoveSeverity.MISTAKE: 2,
    MoveSeverity.SEVERE: 3,
}


class AnnotatedReplayError(DomainValidationError):
    """Replay input, branch, rendering, or output violated the contract."""


def _strict_int(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise AnnotatedReplayError(
            f"{name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _bounded_text(value: str, name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > maximum:
        raise AnnotatedReplayError(f"{name} is missing or exceeds {maximum} bytes")
    if "\x00" in value:
        raise AnnotatedReplayError(f"{name} contains a null byte")
    return value


def _pairs(values: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    output = tuple(values)
    if len(output) > 32:
        raise AnnotatedReplayError("fact details exceed the hard field bound")
    for key, value in output:
        if not _TOKEN_RE.fullmatch(key):
            raise AnnotatedReplayError("fact detail key is malformed")
        if not isinstance(value, str) or len(value.encode("utf-8")) > 512 or "\x00" in value:
            raise AnnotatedReplayError("fact detail value is invalid or excessive")
    if tuple(sorted(output)) != output or len({key for key, _ in output}) != len(output):
        raise AnnotatedReplayError("fact detail fields must be sorted and unique")
    return output


def _percentage_points(millionths: int) -> str:
    whole, remainder = divmod(millionths, 10_000)
    if not remainder:
        return f"{whole}%"
    fraction = f"{remainder:04d}".rstrip("0")
    return f"{whole}.{fraction}%"


@dataclass(frozen=True, slots=True)
class AnnotatedReplayPolicy:
    minimum_variation_severity: MoveSeverity = MoveSeverity.MISTAKE
    displayed_variation_plies: int = 8
    maximum_variations: int = 16
    contract_version: str = ANNOTATED_REPLAY_CONTRACT_VERSION
    template_version: str = ANNOTATED_REPLAY_TEMPLATE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.minimum_variation_severity, MoveSeverity):
            raise AnnotatedReplayError("minimum variation severity is invalid")
        _strict_int(
            self.displayed_variation_plies,
            "displayed_variation_plies",
            2,
            MAX_REPLAY_PV_PLIES,
        )
        _strict_int(
            self.maximum_variations,
            "maximum_variations",
            1,
            MAX_REPLAY_VARIATIONS,
        )
        if self.contract_version != ANNOTATED_REPLAY_CONTRACT_VERSION:
            raise AnnotatedReplayError("annotated replay contract is unsupported")
        if self.template_version != ANNOTATED_REPLAY_TEMPLATE_VERSION:
            raise AnnotatedReplayError("annotated replay templates are unsupported")

    @property
    def policy_id(self) -> str:
        return semantic_id(
            "annotated-replay-policy-v1",
            {
                "contract_version": self.contract_version,
                "displayed_variation_plies": self.displayed_variation_plies,
                "maximum_variations": self.maximum_variations,
                "minimum_variation_severity": self.minimum_variation_severity.value,
                "template_version": self.template_version,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "displayed_variation_plies": self.displayed_variation_plies,
            "maximum_variations": self.maximum_variations,
            "minimum_variation_severity": self.minimum_variation_severity.value,
            "policy_id": self.policy_id,
            "template_version": self.template_version,
        }


DEFAULT_ANNOTATED_REPLAY_POLICY = AnnotatedReplayPolicy()


@dataclass(frozen=True, slots=True)
class ReplayFact:
    authority: str
    kind: str
    status: str
    summary: str
    details: tuple[tuple[str, str], ...]
    supporting_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.authority not in {
            "source",
            "mechanical_board",
            "mechanical_geometry",
            "opening_corpus",
            "engine_reported",
            "threshold_derived",
            "unknown",
        }:
            raise AnnotatedReplayError("replay fact authority is unsupported")
        if not _TOKEN_RE.fullmatch(self.kind):
            raise AnnotatedReplayError("replay fact kind is malformed")
        if self.status not in {"observed", "available", "unavailable", "not_applicable"}:
            raise AnnotatedReplayError("replay fact status is unsupported")
        _bounded_text(self.summary, "replay fact summary", 1024)
        if not isinstance(self.details, tuple) or _pairs(self.details) != self.details:
            raise AnnotatedReplayError("replay fact details are not canonical")
        if not isinstance(self.supporting_ids, tuple) or len(self.supporting_ids) > 32:
            raise AnnotatedReplayError("replay fact supporting IDs are invalid")
        if tuple(sorted(set(self.supporting_ids))) != self.supporting_ids:
            raise AnnotatedReplayError("replay fact supporting IDs must be sorted and unique")
        for value in self.supporting_ids:
            _bounded_text(value, "supporting ID", 256)

    @property
    def fact_id(self) -> str:
        return semantic_id(
            "annotated-replay-fact-v1",
            {
                "authority": self.authority,
                "details": [list(item) for item in self.details],
                "kind": self.kind,
                "status": self.status,
                "summary": self.summary,
                "supporting_ids": list(self.supporting_ids),
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "authority": self.authority,
            "details": {key: value for key, value in self.details},
            "fact_id": self.fact_id,
            "kind": self.kind,
            "status": self.status,
            "summary": self.summary,
            "supporting_ids": list(self.supporting_ids),
        }


@dataclass(frozen=True, slots=True)
class NarrationLine:
    template_id: str
    text: str
    supporting_fact_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.template_id not in {
            "absolute_pin-v1",
            "engine-reported-alternative-v1",
            "geometric_fork-v1",
            "literal-move-v1",
            "threshold-loss-v1",
        }:
            raise AnnotatedReplayError("narration template ID is unsupported")
        _bounded_text(self.text, "narration text", MAX_REPLAY_TEXT_PER_MOVE)
        if (
            not isinstance(self.supporting_fact_ids, tuple)
            or not self.supporting_fact_ids
            or tuple(sorted(set(self.supporting_fact_ids))) != self.supporting_fact_ids
        ):
            raise AnnotatedReplayError(
                "narration supporting fact IDs must be a sorted non-empty tuple"
            )

    @property
    def narration_id(self) -> str:
        return semantic_id(
            "annotated-replay-narration-v1",
            {
                "supporting_fact_ids": list(self.supporting_fact_ids),
                "template_id": self.template_id,
                "text": self.text,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "narration_id": self.narration_id,
            "supporting_fact_ids": list(self.supporting_fact_ids),
            "template_id": self.template_id,
            "text": self.text,
        }


@dataclass(frozen=True, slots=True)
class VariationStep:
    variation_context_id: str
    local_ply: int
    uci: str
    san: str
    notation_id: str
    before_fen: str
    after_fen: str
    before_position_id: str
    after_position_id: str
    before_replay_state_id: str
    after_replay_state_id: str
    mechanical_fact_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _strict_int(self.local_ply, "variation local ply", 1, MAX_REPLAY_PV_PLIES)
        if not _UCI_RE.fullmatch(self.uci):
            raise AnnotatedReplayError("variation UCI is malformed")
        _bounded_text(self.san, "variation SAN", 32)
        for value, name in (
            (self.variation_context_id, "variation context ID"),
            (self.notation_id, "variation notation ID"),
            (self.before_fen, "variation before FEN"),
            (self.after_fen, "variation after FEN"),
            (self.before_position_id, "variation before position ID"),
            (self.after_position_id, "variation after position ID"),
            (self.before_replay_state_id, "variation before replay ID"),
            (self.after_replay_state_id, "variation after replay ID"),
        ):
            _bounded_text(value, name, 256)
        if tuple(sorted(set(self.mechanical_fact_ids))) != self.mechanical_fact_ids:
            raise AnnotatedReplayError("variation mechanical fact IDs are not canonical")

    @property
    def step_id(self) -> str:
        return semantic_id(
            "annotated-replay-variation-step-v1",
            {
                "after_fen": self.after_fen,
                "after_position_id": self.after_position_id,
                "after_replay_state_id": self.after_replay_state_id,
                "before_fen": self.before_fen,
                "before_position_id": self.before_position_id,
                "before_replay_state_id": self.before_replay_state_id,
                "local_ply": self.local_ply,
                "mechanical_fact_ids": list(self.mechanical_fact_ids),
                "notation_id": self.notation_id,
                "san": self.san,
                "uci": self.uci,
                "variation_context_id": self.variation_context_id,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "after_fen": self.after_fen,
            "after_position_id": self.after_position_id,
            "after_replay_state_id": self.after_replay_state_id,
            "before_fen": self.before_fen,
            "before_position_id": self.before_position_id,
            "before_replay_state_id": self.before_replay_state_id,
            "local_ply": self.local_ply,
            "mechanical_fact_ids": list(self.mechanical_fact_ids),
            "notation_id": self.notation_id,
            "san": self.san,
            "step_id": self.step_id,
            "uci": self.uci,
            "variation_context_id": self.variation_context_id,
        }


@dataclass(frozen=True, slots=True)
class EnginePreferredVariation:
    variation_context_id: str
    source_game_id: str
    source_run_id: str
    engine_config_id: str
    anchor_ply: int
    checkpoint_fen: str
    checkpoint_position_id: str
    checkpoint_replay_state_id: str
    reported_best_move_uci: str
    reported_pv_sha256: str
    reported_pv_move_count: int
    root_position_fact_id: str
    displayed_steps: tuple[VariationStep, ...]
    root_score_kind: str
    root_centipawns_white: int | None
    root_mate_for_white: int | None
    root_wdl_white: tuple[int, int, int]
    root_depth: int
    root_selective_depth: int
    root_nodes: int
    restore_played_uci: str
    restore_after_fen: str
    restore_after_position_id: str
    restore_after_replay_state_id: str
    presentation_label: str = "engine line, not played"

    def __post_init__(self) -> None:
        for value, name in (
            (self.variation_context_id, "variation context ID"),
            (self.source_game_id, "variation source game"),
            (self.source_run_id, "variation source run"),
            (self.engine_config_id, "variation engine config"),
            (self.checkpoint_fen, "variation checkpoint FEN"),
            (self.checkpoint_position_id, "variation checkpoint position"),
            (self.checkpoint_replay_state_id, "variation checkpoint replay state"),
            (self.restore_after_fen, "variation restore FEN"),
            (self.restore_after_position_id, "variation restore position"),
            (self.restore_after_replay_state_id, "variation restore replay state"),
            (self.root_position_fact_id, "variation root position fact ID"),
        ):
            _bounded_text(value, name, 256)
        _strict_int(self.anchor_ply, "variation anchor ply", 1, 700)
        if not _UCI_RE.fullmatch(self.reported_best_move_uci) or not _UCI_RE.fullmatch(
            self.restore_played_uci
        ):
            raise AnnotatedReplayError("variation root or restore UCI is malformed")
        if not _SHA_RE.fullmatch(self.reported_pv_sha256):
            raise AnnotatedReplayError("variation reported PV identity is not SHA-256")
        _strict_int(
            self.reported_pv_move_count,
            "reported PV move count",
            2,
            MAX_REPLAY_PV_PLIES,
        )
        if (
            not isinstance(self.displayed_steps, tuple)
            or not 2 <= len(self.displayed_steps) <= self.reported_pv_move_count
            or tuple(item.local_ply for item in self.displayed_steps)
            != tuple(range(1, len(self.displayed_steps) + 1))
        ):
            raise AnnotatedReplayError("variation displayed steps are incomplete")
        if self.displayed_steps[0].uci != self.reported_best_move_uci:
            raise AnnotatedReplayError("variation first move differs from reported best move")
        if any(
            item.variation_context_id != self.variation_context_id
            for item in self.displayed_steps
        ):
            raise AnnotatedReplayError("variation steps cross different contexts")
        if self.displayed_steps[0].before_fen != self.checkpoint_fen or (
            self.displayed_steps[0].before_replay_state_id
            != self.checkpoint_replay_state_id
        ):
            raise AnnotatedReplayError("variation does not begin at its exact checkpoint")
        for previous, current in zip(
            self.displayed_steps, self.displayed_steps[1:], strict=False
        ):
            if (
                previous.after_fen != current.before_fen
                or previous.after_position_id != current.before_position_id
                or previous.after_replay_state_id
                != current.before_replay_state_id
            ):
                raise AnnotatedReplayError("variation steps are not a continuous line")
        if self.root_score_kind not in {"cp", "mate"}:
            raise AnnotatedReplayError("variation root score kind is unsupported")
        if self.root_score_kind == "cp" and not (
            self.root_centipawns_white is not None and self.root_mate_for_white is None
        ):
            raise AnnotatedReplayError("variation centipawn root is inconsistent")
        if self.root_score_kind == "mate" and not (
            self.root_centipawns_white is None and self.root_mate_for_white not in {None, 0}
        ):
            raise AnnotatedReplayError("variation mate root is inconsistent")
        if self.root_centipawns_white is not None:
            _strict_int(
                self.root_centipawns_white,
                "variation root centipawns",
                -(2**63),
                2**63 - 1,
            )
        if self.root_mate_for_white is not None:
            _strict_int(
                self.root_mate_for_white,
                "variation root mate",
                -(2**63),
                2**63 - 1,
            )
            if self.root_mate_for_white == 0:
                raise AnnotatedReplayError("variation root mate cannot be zero")
        if (
            not isinstance(self.root_wdl_white, tuple)
            or len(self.root_wdl_white) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= 1000
                for value in self.root_wdl_white
            )
            or sum(self.root_wdl_white) != 1000
        ):
            raise AnnotatedReplayError("variation root WDL is invalid")
        for value, name in (
            (self.root_depth, "variation root depth"),
            (self.root_selective_depth, "variation root selective depth"),
            (self.root_nodes, "variation root nodes"),
        ):
            _strict_int(value, name, 1, 2**63 - 1)
        if self.presentation_label != "engine line, not played":
            raise AnnotatedReplayError("variation presentation label overclaims evidence")

    @property
    def variation_id(self) -> str:
        return semantic_id(
            "engine-preferred-variation-v1",
            {
                "anchor_ply": self.anchor_ply,
                "checkpoint_fen": self.checkpoint_fen,
                "checkpoint_position_id": self.checkpoint_position_id,
                "checkpoint_replay_state_id": self.checkpoint_replay_state_id,
                "engine_config_id": self.engine_config_id,
                "presentation_label": self.presentation_label,
                "reported_best_move_uci": self.reported_best_move_uci,
                "reported_pv_move_count": self.reported_pv_move_count,
                "reported_pv_sha256": self.reported_pv_sha256,
                "root_position_fact_id": self.root_position_fact_id,
                "restore_after_fen": self.restore_after_fen,
                "restore_after_position_id": self.restore_after_position_id,
                "restore_after_replay_state_id": self.restore_after_replay_state_id,
                "restore_played_uci": self.restore_played_uci,
                "root_centipawns_white": self.root_centipawns_white,
                "root_depth": self.root_depth,
                "root_mate_for_white": self.root_mate_for_white,
                "root_nodes": self.root_nodes,
                "root_score_kind": self.root_score_kind,
                "root_selective_depth": self.root_selective_depth,
                "root_wdl_white": list(self.root_wdl_white),
                "source_game_id": self.source_game_id,
                "source_run_id": self.source_run_id,
                "step_ids": [item.step_id for item in self.displayed_steps],
                "variation_context_id": self.variation_context_id,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "anchor_ply": self.anchor_ply,
            "checkpoint_fen": self.checkpoint_fen,
            "checkpoint_position_id": self.checkpoint_position_id,
            "checkpoint_replay_state_id": self.checkpoint_replay_state_id,
            "displayed_steps": [item.identity_payload() for item in self.displayed_steps],
            "engine_config_id": self.engine_config_id,
            "presentation_label": self.presentation_label,
            "reported_best_move_uci": self.reported_best_move_uci,
            "reported_pv_move_count": self.reported_pv_move_count,
            "reported_pv_sha256": self.reported_pv_sha256,
            "root_position_fact_id": self.root_position_fact_id,
            "restore_after_fen": self.restore_after_fen,
            "restore_after_position_id": self.restore_after_position_id,
            "restore_after_replay_state_id": self.restore_after_replay_state_id,
            "restore_played_uci": self.restore_played_uci,
            "root_centipawns_white": self.root_centipawns_white,
            "root_depth": self.root_depth,
            "root_mate_for_white": self.root_mate_for_white,
            "root_nodes": self.root_nodes,
            "root_score_kind": self.root_score_kind,
            "root_selective_depth": self.root_selective_depth,
            "root_wdl_white": list(self.root_wdl_white),
            "source_game_id": self.source_game_id,
            "source_run_id": self.source_run_id,
            "variation_id": self.variation_id,
            "variation_context_id": self.variation_context_id,
        }


@dataclass(frozen=True, slots=True)
class AnnotatedMove:
    ply: int
    notation: NotationMove
    move_fact_id: str
    label_id: str
    severity: MoveSeverity
    expected_before_millionths: int
    expected_after_millionths: int
    wdl_loss_millionths: int
    centipawn_loss: int | None
    missed_winning_advantage: bool
    missed_forced_mate: bool
    facts: tuple[ReplayFact, ...]
    narration: tuple[NarrationLine, ...]
    alternative_status: str
    alternative_unavailable_reason: str | None
    engine_preferred_alternative: EnginePreferredVariation | None

    def __post_init__(self) -> None:
        _strict_int(self.ply, "annotated move ply", 1, 700)
        if not isinstance(self.notation, NotationMove) or self.notation.ply != self.ply:
            raise AnnotatedReplayError("annotated move notation is misaligned")
        for value, name in ((self.move_fact_id, "move fact ID"), (self.label_id, "label ID")):
            _bounded_text(value, name, 256)
        if not isinstance(self.severity, MoveSeverity):
            raise AnnotatedReplayError("annotated move severity is invalid")
        for value, name in (
            (self.expected_before_millionths, "expected before"),
            (self.expected_after_millionths, "expected after"),
            (self.wdl_loss_millionths, "WDL loss"),
        ):
            _strict_int(value, name, 0, 1_000_000)
        if self.wdl_loss_millionths != max(
            0, self.expected_before_millionths - self.expected_after_millionths
        ):
            raise AnnotatedReplayError("annotated WDL loss is inconsistent")
        if self.centipawn_loss is not None:
            _strict_int(self.centipawn_loss, "centipawn loss", 0, 2**63 - 1)
        if not isinstance(self.missed_winning_advantage, bool) or not isinstance(
            self.missed_forced_mate, bool
        ):
            raise AnnotatedReplayError("annotated missed-opportunity facts are invalid")
        if (
            not isinstance(self.facts, tuple)
            or not 2 <= len(self.facts) <= MAX_REPLAY_FACTS_PER_MOVE
            or tuple(sorted(self.facts, key=lambda item: item.fact_id)) != self.facts
            or len({item.fact_id for item in self.facts}) != len(self.facts)
        ):
            raise AnnotatedReplayError("annotated move facts are not canonical")
        fact_ids = {item.fact_id for item in self.facts}
        if not isinstance(self.narration, tuple) or not self.narration or any(
            not set(item.supporting_fact_ids) <= fact_ids for item in self.narration
        ):
            raise AnnotatedReplayError("narration cites facts outside its move")
        expected_kinds = {
            "absolute_pin-v1": "absolute_pin",
            "engine-reported-alternative-v1": "engine_preferred_alternative",
            "geometric_fork-v1": "geometric_fork",
            "literal-move-v1": "literal_move",
            "threshold-loss-v1": "move_loss",
        }
        fact_by_id = {item.fact_id: item for item in self.facts}
        for line in self.narration:
            if len(line.supporting_fact_ids) != 1:
                raise AnnotatedReplayError(
                    "deterministic narration must cite exactly one fact"
                )
            fact = fact_by_id[line.supporting_fact_ids[0]]
            if (
                fact.kind != expected_kinds[line.template_id]
                or line.text != fact.summary
            ):
                raise AnnotatedReplayError(
                    "narration text or template differs from its exact fact"
                )
        if sum(len(item.text.encode("utf-8")) for item in self.narration) > MAX_REPLAY_TEXT_PER_MOVE:
            raise AnnotatedReplayError("annotated move narration exceeds its cap")
        statuses = {
            "available",
            "not_eligible",
            "played_reported_best",
            "variation_limit_reached",
            "unavailable",
        }
        if self.alternative_status not in statuses:
            raise AnnotatedReplayError("alternative status is unsupported")
        if self.alternative_status == "available":
            if self.engine_preferred_alternative is None or (
                self.alternative_unavailable_reason is not None
            ):
                raise AnnotatedReplayError("available alternative is inconsistent")
            alternative = self.engine_preferred_alternative
            if (
                alternative.source_game_id != self.notation.match_id
                or alternative.anchor_ply != self.ply
                or alternative.checkpoint_fen != self.notation.before_fen
                or alternative.checkpoint_position_id
                != self.notation.before_position_id
                or alternative.checkpoint_replay_state_id
                != self.notation.before_replay_state_id
                or alternative.restore_played_uci != self.notation.uci
                or alternative.restore_after_fen != self.notation.after_fen
                or alternative.restore_after_position_id
                != self.notation.after_position_id
                or alternative.restore_after_replay_state_id
                != self.notation.after_replay_state_id
            ):
                raise AnnotatedReplayError(
                    "engine alternative does not restore its exact mainline move"
                )
        else:
            if self.engine_preferred_alternative is not None:
                raise AnnotatedReplayError("unavailable alternative carries a branch")
            if self.alternative_status == "unavailable" and not self.alternative_unavailable_reason:
                raise AnnotatedReplayError("unavailable alternative requires a reason")
        _validate_annotated_move_facts(self)

    @property
    def annotation_id(self) -> str:
        return semantic_id(
            "annotated-move-v1",
            {
                "alternative_status": self.alternative_status,
                "alternative_unavailable_reason": self.alternative_unavailable_reason,
                "centipawn_loss": self.centipawn_loss,
                "expected_after_millionths": self.expected_after_millionths,
                "expected_before_millionths": self.expected_before_millionths,
                "fact_ids": [item.fact_id for item in self.facts],
                "label_id": self.label_id,
                "missed_forced_mate": self.missed_forced_mate,
                "missed_winning_advantage": self.missed_winning_advantage,
                "move_fact_id": self.move_fact_id,
                "narration_ids": [item.narration_id for item in self.narration],
                "notation_id": self.notation.notation_id,
                "ply": self.ply,
                "severity": self.severity.value,
                "variation_id": (
                    self.engine_preferred_alternative.variation_id
                    if self.engine_preferred_alternative
                    else None
                ),
                "wdl_loss_millionths": self.wdl_loss_millionths,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "alternative_status": self.alternative_status,
            "alternative_unavailable_reason": self.alternative_unavailable_reason,
            "annotation_id": self.annotation_id,
            "centipawn_loss": self.centipawn_loss,
            "engine_preferred_alternative": (
                self.engine_preferred_alternative.identity_payload()
                if self.engine_preferred_alternative
                else None
            ),
            "expected_after_millionths": self.expected_after_millionths,
            "expected_before_millionths": self.expected_before_millionths,
            "facts": [item.identity_payload() for item in self.facts],
            "label_id": self.label_id,
            "missed_forced_mate": self.missed_forced_mate,
            "missed_winning_advantage": self.missed_winning_advantage,
            "move_fact_id": self.move_fact_id,
            "narration": [item.identity_payload() for item in self.narration],
            "notation": self.notation.identity_payload(),
            "ply": self.ply,
            "severity": self.severity.value,
            "wdl_loss_millionths": self.wdl_loss_millionths,
        }


@dataclass(frozen=True, slots=True)
class AnnotatedGameReplay:
    source_run_id: str
    source_engine_config_id: str
    source_engine_name: str
    source_engine_author: str
    source_engine_binary_sha256: str
    source_engine_node_limit: int
    source_bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    source_game_id: str
    source_game_fingerprint: str
    white_username: str
    black_username: str
    result: str
    move_evidence_id: str
    classification_evidence_id: str
    move_vocabulary_id: str
    opening_corpus_id: str
    opening_classification_id: str
    opening_status: str
    opening_eco: str | None
    opening_name: str | None
    policy: AnnotatedReplayPolicy
    moves: tuple[AnnotatedMove, ...]

    def __post_init__(self) -> None:
        for value, name in (
            (self.source_run_id, "source_run_id"),
            (self.source_engine_config_id, "source_engine_config_id"),
            (self.source_engine_name, "source_engine_name"),
            (self.source_engine_author, "source_engine_author"),
            (self.source_engine_binary_sha256, "source_engine_binary_sha256"),
            (self.source_bundle_id, "source_bundle_id"),
            (self.json_acquisition_id, "json_acquisition_id"),
            (self.pgn_acquisition_id, "pgn_acquisition_id"),
            (self.source_game_id, "source_game_id"),
            (self.source_game_fingerprint, "source_game_fingerprint"),
            (self.white_username, "white_username"),
            (self.black_username, "black_username"),
            (self.move_evidence_id, "move_evidence_id"),
            (self.classification_evidence_id, "classification_evidence_id"),
            (self.move_vocabulary_id, "move_vocabulary_id"),
            (self.opening_corpus_id, "opening_corpus_id"),
            (self.opening_classification_id, "opening_classification_id"),
        ):
            _bounded_text(value, name, 256)
        if not _SHA_RE.fullmatch(self.source_engine_binary_sha256):
            raise AnnotatedReplayError("engine binary identity is not SHA-256")
        _strict_int(self.source_engine_node_limit, "engine node limit", 1_000, 1_000_000)
        if self.result not in {"1-0", "0-1", "1/2-1/2"}:
            raise AnnotatedReplayError("annotated game result is unresolved")
        if self.white_username.casefold() == self.black_username.casefold():
            raise AnnotatedReplayError("annotated game players must differ")
        if self.opening_status not in {"classified", "ambiguous", "unknown"}:
            raise AnnotatedReplayError("opening status is unsupported")
        if self.opening_status == "classified":
            if not self.opening_eco or not self.opening_name:
                raise AnnotatedReplayError("classified opening is missing its label")
        elif self.opening_eco is not None or self.opening_name is not None:
            raise AnnotatedReplayError("non-classified opening chose a label")
        if not isinstance(self.policy, AnnotatedReplayPolicy):
            raise AnnotatedReplayError("annotated replay policy is invalid")
        if (
            not isinstance(self.moves, tuple)
            or not 2 <= len(self.moves) <= 700
            or tuple(item.ply for item in self.moves) != tuple(range(1, len(self.moves) + 1))
        ):
            raise AnnotatedReplayError("annotated replay mainline is incomplete")
        if any(item.notation.match_id != self.source_game_id for item in self.moves):
            raise AnnotatedReplayError("annotated move belongs to another game")
        for previous, current in zip(self.moves, self.moves[1:], strict=False):
            if (
                previous.notation.after_fen != current.notation.before_fen
                or previous.notation.after_position_id
                != current.notation.before_position_id
                or previous.notation.after_replay_state_id
                != current.notation.before_replay_state_id
            ):
                raise AnnotatedReplayError("annotated mainline positions are disconnected")
        for item in self.moves:
            alternative = item.engine_preferred_alternative
            if alternative is not None and (
                alternative.source_run_id != self.source_run_id
                or alternative.source_game_id != self.source_game_id
                or alternative.engine_config_id != self.source_engine_config_id
            ):
                raise AnnotatedReplayError(
                    "annotated variation crosses source or engine lineage"
                )
        _validate_annotated_replay_legal(self)
        if sum(
            len(line.text.encode("utf-8"))
            for item in self.moves
            for line in item.narration
        ) > MAX_REPLAY_TOTAL_TEXT:
            raise AnnotatedReplayError("annotated replay narration exceeds its total cap")
        if sum(item.engine_preferred_alternative is not None for item in self.moves) > (
            self.policy.maximum_variations
        ):
            raise AnnotatedReplayError("annotated replay exceeds its variation policy")

    @property
    def replay_id(self) -> str:
        return semantic_id(
            "annotated-game-replay-v1",
            {
                "annotation_ids": [item.annotation_id for item in self.moves],
                "black_username": self.black_username,
                "classification_evidence_id": self.classification_evidence_id,
                "json_acquisition_id": self.json_acquisition_id,
                "move_evidence_id": self.move_evidence_id,
                "move_vocabulary_id": self.move_vocabulary_id,
                "opening_corpus_id": self.opening_corpus_id,
                "opening_eco": self.opening_eco,
                "opening_classification_id": self.opening_classification_id,
                "opening_name": self.opening_name,
                "opening_status": self.opening_status,
                "pgn_acquisition_id": self.pgn_acquisition_id,
                "policy_id": self.policy.policy_id,
                "result": self.result,
                "source_bundle_id": self.source_bundle_id,
                "source_engine_author": self.source_engine_author,
                "source_engine_binary_sha256": self.source_engine_binary_sha256,
                "source_engine_config_id": self.source_engine_config_id,
                "source_engine_name": self.source_engine_name,
                "source_engine_node_limit": self.source_engine_node_limit,
                "source_game_fingerprint": self.source_game_fingerprint,
                "source_game_id": self.source_game_id,
                "source_run_id": self.source_run_id,
                "white_username": self.white_username,
            },
        )

    def identity_payload(self) -> dict[str, object]:
        return {
            "black_username": self.black_username,
            "classification_evidence_id": self.classification_evidence_id,
            "contract_version": ANNOTATED_REPLAY_CONTRACT_VERSION,
            "json_acquisition_id": self.json_acquisition_id,
            "move_evidence_id": self.move_evidence_id,
            "move_vocabulary_id": self.move_vocabulary_id,
            "moves": [item.identity_payload() for item in self.moves],
            "opening": {
                "classification_id": self.opening_classification_id,
                "corpus_id": self.opening_corpus_id,
                "eco": self.opening_eco,
                "name": self.opening_name,
                "status": self.opening_status,
            },
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "policy": self.policy.identity_payload(),
            "replay_id": self.replay_id,
            "result": self.result,
            "source_bundle_id": self.source_bundle_id,
            "source_engine": {
                "author": self.source_engine_author,
                "binary_sha256": self.source_engine_binary_sha256,
                "config_id": self.source_engine_config_id,
                "name": self.source_engine_name,
                "node_limit": self.source_engine_node_limit,
            },
            "source_game_fingerprint": self.source_game_fingerprint,
            "source_game_id": self.source_game_id,
            "source_run_id": self.source_run_id,
            "white_username": self.white_username,
        }


def _fact(
    authority: str,
    kind: str,
    summary: str,
    *,
    details: Iterable[tuple[str, str]],
    supporting_ids: Iterable[str],
    status: str = "observed",
) -> ReplayFact:
    return ReplayFact(
        authority=authority,
        kind=kind,
        status=status,
        summary=summary,
        details=_pairs(sorted(tuple(details))),
        supporting_ids=tuple(sorted(set(supporting_ids))),
    )


def _sequence(notation: NotationMove) -> str:
    return f"{notation.move_number}{'.' if notation.mover == 'white' else '...'}{notation.san}"


def _literal_fact(notation: NotationMove) -> ReplayFact:
    text = (
        f"{_sequence(notation)} moves the {notation.piece} from "
        f"{notation.origin} to {notation.target}."
    )
    if notation.capture:
        text = text[:-1] + f", capturing a {notation.captured_piece}."
    if notation.castling:
        text += f" This is {notation.castling} castling."
    if notation.promotion_piece:
        text += f" The pawn promotes to a {notation.promotion_piece}."
    if notation.checkmate:
        text += " The resulting position is checkmate."
    elif notation.check:
        text += " The move gives check."
    return _fact(
        "mechanical_board",
        "literal_move",
        text,
        details=(
            ("capture", str(notation.capture).lower()),
            ("mover", notation.mover),
            ("origin", notation.origin),
            ("piece", notation.piece),
            ("san", notation.san),
            ("target", notation.target),
            ("uci", notation.uci),
        ),
        supporting_ids=(notation.notation_id,),
    )


def _motif_fact(notation: NotationMove, motif: MechanicalMotif) -> ReplayFact:
    targets = ", ".join(f"{item.piece} on {item.square}" for item in motif.targets)
    if motif.kind == "geometric_fork":
        summary = (
            f"{_sequence(notation)} creates fork geometry: the {motif.attacker_piece} "
            f"on {motif.attacker_square} attacks {targets}. This describes board "
            "geometry, not whether the tactic is sound."
        )
    else:
        summary = (
            f"{_sequence(notation)} creates absolute-pin geometry from the "
            f"{motif.attacker_piece} on {motif.attacker_square} through {targets}. "
            "This describes the exact ray, not strategic intent."
        )
    return _fact(
        "mechanical_geometry",
        motif.kind,
        summary,
        details=(
            ("attacker_piece", motif.attacker_piece),
            ("attacker_square", motif.attacker_square),
            ("target_count", str(len(motif.targets))),
        ),
        supporting_ids=(motif.motif_id, notation.notation_id),
    )


def _move_loss_fact(
    notation: NotationMove,
    *,
    expected_before_millionths: int,
    expected_after_millionths: int,
    wdl_loss_millionths: int,
    severity: MoveSeverity,
    move_fact_id: str,
    label_id: str,
) -> ReplayFact:
    summary = (
        f"Under the recorded fixed-node engine evidence, {_sequence(notation)} "
        f"changes the mover's expected score from "
        f"{_percentage_points(expected_before_millionths)} to "
        f"{_percentage_points(expected_after_millionths)}. The recorded loss is "
        f"{_percentage_points(wdl_loss_millionths)}, labelled "
        f"{severity.value} by the pinned threshold vocabulary."
    )
    return _fact(
        "threshold_derived",
        "move_loss",
        summary,
        details=(
            ("expected_after_millionths", str(expected_after_millionths)),
            ("expected_before_millionths", str(expected_before_millionths)),
            ("severity", severity.value),
            ("wdl_loss_millionths", str(wdl_loss_millionths)),
        ),
        supporting_ids=(move_fact_id, label_id),
    )


def _engine_fact(notation: NotationMove, raw, label: MoveLabel) -> ReplayFact:
    return _move_loss_fact(
        notation,
        expected_before_millionths=raw.expected_before_millionths,
        expected_after_millionths=raw.expected_after_millionths,
        wdl_loss_millionths=raw.wdl_loss_millionths,
        severity=label.severity,
        move_fact_id=raw.move_fact_id,
        label_id=label.label_id,
    )


def _alternative_fact(
    notation: NotationMove, alternative: EnginePreferredVariation
) -> ReplayFact:
    return _fact(
        "engine_reported",
        "engine_preferred_alternative",
        (
            f"At {_sequence(notation)}, the recorded fixed-node engine reported "
            f"{alternative.displayed_steps[0].san} as its best move. The "
            "legally replayed temporary line was not played in the game; after "
            f"display, return to the recorded move {notation.san}."
        ),
        details=(
            ("displayed_pv_plies", str(len(alternative.displayed_steps))),
            ("reported_best_move_uci", alternative.reported_best_move_uci),
            ("reported_pv_plies", str(alternative.reported_pv_move_count)),
            ("restore_played_uci", alternative.restore_played_uci),
        ),
        supporting_ids=(
            alternative.variation_id,
            alternative.root_position_fact_id,
        ),
        status="available",
    )


def _opening_fact(notation: NotationMove, path) -> ReplayFact:
    labels = ", ".join(f"{eco} {name}" for eco, name in path.labels)
    status = "observed" if len(path.labels) == 1 else "unavailable"
    summary = (
        f"After {_sequence(notation)}, the exact-position opening corpus records "
        f"{labels}."
        if len(path.labels) == 1
        else f"After {_sequence(notation)}, the exact-position corpus has conflicting labels: {labels}."
    )
    return _fact(
        "opening_corpus",
        "exact_opening_position",
        summary,
        details=(
            ("label_count", str(len(path.labels))),
            ("labels", labels),
            ("position_id", path.position_id),
            ("sequence", _sequence(notation)),
        ),
        supporting_ids=path.record_ids,
        status=status,
    )


def _validate_annotated_move_facts(item: AnnotatedMove) -> None:
    expected = {
        _literal_fact(item.notation),
        _move_loss_fact(
            item.notation,
            expected_before_millionths=item.expected_before_millionths,
            expected_after_millionths=item.expected_after_millionths,
            wdl_loss_millionths=item.wdl_loss_millionths,
            severity=item.severity,
            move_fact_id=item.move_fact_id,
            label_id=item.label_id,
        ),
        *(_motif_fact(item.notation, motif) for motif in item.notation.motifs),
    }
    if item.engine_preferred_alternative is not None:
        expected.add(
            _alternative_fact(item.notation, item.engine_preferred_alternative)
        )
    actual_non_opening = {
        fact for fact in item.facts if fact.kind != "exact_opening_position"
    }
    if actual_non_opening != expected:
        raise AnnotatedReplayError(
            "annotated move facts differ from deterministic templates"
        )
    opening_facts = tuple(
        fact for fact in item.facts if fact.kind == "exact_opening_position"
    )
    if len(opening_facts) > 1:
        raise AnnotatedReplayError("annotated move has duplicate opening facts")
    if opening_facts:
        fact = opening_facts[0]
        details = dict(fact.details)
        if set(details) != {"label_count", "labels", "position_id", "sequence"}:
            raise AnnotatedReplayError("opening fact details are incomplete")
        try:
            label_count = int(details["label_count"])
        except (TypeError, ValueError):
            raise AnnotatedReplayError("opening fact label count is invalid") from None
        if (
            fact.authority != "opening_corpus"
            or not fact.supporting_ids
            or not 1 <= label_count <= 256
            or details["sequence"] != _sequence(item.notation)
            or details["position_id"] != item.notation.after_position_id
            or not details["labels"]
            or any(
                not re.fullmatch(r"opening-record-v1:[0-9a-f]{64}", record_id)
                for record_id in fact.supporting_ids
            )
        ):
            raise AnnotatedReplayError("opening fact is not exact-position evidence")
        expected_status = "observed" if label_count == 1 else "unavailable"
        expected_summary = (
            f"After {details['sequence']}, the exact-position opening corpus records "
            f"{details['labels']}."
            if label_count == 1
            else (
                f"After {details['sequence']}, the exact-position corpus has "
                f"conflicting labels: {details['labels']}."
            )
        )
        if fact.status != expected_status or fact.summary != expected_summary:
            raise AnnotatedReplayError("opening fact prose is not deterministic")

    expected_templates = ["literal-move-v1"]
    if item.severity is not MoveSeverity.NONE:
        expected_templates.append("threshold-loss-v1")
    expected_templates.extend(
        f"{motif.kind}-v1"
        for motif in sorted(item.notation.motifs, key=lambda value: value.motif_id)
    )
    if item.engine_preferred_alternative is not None:
        expected_templates.append("engine-reported-alternative-v1")
    if tuple(line.template_id for line in item.narration) != tuple(expected_templates):
        raise AnnotatedReplayError(
            "annotated move narration differs from deterministic template order"
        )


def _variation_mechanical_fact_ids(notation: NotationMove) -> tuple[str, ...]:
    return tuple(sorted({notation.notation_id, *(item.motif_id for item in notation.motifs)}))


def _variation_step(
    notation: NotationMove,
    *,
    variation_context_id: str,
    local_ply: int,
) -> VariationStep:
    return VariationStep(
        variation_context_id=variation_context_id,
        local_ply=local_ply,
        uci=notation.uci,
        san=notation.san,
        notation_id=notation.notation_id,
        before_fen=notation.before_fen,
        after_fen=notation.after_fen,
        before_position_id=notation.before_position_id,
        after_position_id=notation.after_position_id,
        before_replay_state_id=notation.before_replay_state_id,
        after_replay_state_id=notation.after_replay_state_id,
        mechanical_fact_ids=_variation_mechanical_fact_ids(notation),
    )


def _validate_annotated_replay_legal(replay: AnnotatedGameReplay) -> None:
    mainline_uci = tuple(item.notation.uci for item in replay.moves)
    expected_fens = (
        replay.moves[0].notation.before_fen,
        *(item.notation.after_fen for item in replay.moves),
    )
    try:
        legal_mainline = replay_uci_notation(
            mainline_uci,
            match_id=replay.source_game_id,
            expected_fens=expected_fens,
        )
    except DomainValidationError as exc:
        raise AnnotatedReplayError(
            "annotated replay mainline is not an exact legal replay"
        ) from exc
    if legal_mainline != tuple(item.notation for item in replay.moves):
        raise AnnotatedReplayError(
            "annotated replay notation differs from deterministic legal replay"
        )
    for item in replay.moves:
        alternative = item.engine_preferred_alternative
        if alternative is None:
            continue
        prefix = mainline_uci[: item.ply - 1]
        displayed_uci = tuple(step.uci for step in alternative.displayed_steps)
        try:
            combined = replay_uci_notation(
                (*prefix, *displayed_uci),
                match_id=replay.source_game_id,
            )
        except DomainValidationError as exc:
            raise AnnotatedReplayError(
                "annotated engine variation is not a legal replay"
            ) from exc
        branch = combined[len(prefix) :]
        expected_steps = tuple(
            _variation_step(
                notation,
                variation_context_id=alternative.variation_context_id,
                local_ply=local_ply,
            )
            for local_ply, notation in enumerate(branch, start=1)
        )
        if expected_steps != alternative.displayed_steps:
            raise AnnotatedReplayError(
                "annotated engine variation differs from deterministic legal replay"
            )


def _build_variation(
    *,
    move_evidence: MoveGameEvidence,
    notation: NotationMove,
    mainline_uci: tuple[str, ...],
    engine_contract: PerformanceEngineContract,
    policy: AnnotatedReplayPolicy,
) -> tuple[EnginePreferredVariation | None, str | None]:
    before = move_evidence.positions[notation.ply - 1]
    best = before.best_move_uci
    if best is None:
        return None, "reported_best_move_unavailable"
    if best == notation.uci:
        return None, "played_reported_best"
    raw_pv = before.pv_uci
    if raw_pv is None or raw_pv == "":
        return None, "reported_pv_empty"
    if not isinstance(raw_pv, str):
        return None, "reported_pv_is_not_text"
    if len(raw_pv.encode("utf-8")) > MAX_REPLAY_PV_BYTES:
        return None, "reported_pv_exceeds_byte_bound"
    tokens = tuple(raw_pv.split())
    if not 2 <= len(tokens) <= MAX_REPLAY_PV_PLIES:
        return None, "reported_pv_exceeds_ply_bound_or_is_too_short"
    if any(not _UCI_RE.fullmatch(item) for item in tokens):
        return None, "reported_pv_contains_invalid_uci"
    if tokens[0] != best:
        return None, "reported_pv_root_differs_from_reported_best"
    variation_context_id = semantic_id(
        "engine-preferred-variation-context-v1",
        {
            "anchor_ply": notation.ply,
            "checkpoint_replay_state_id": notation.before_replay_state_id,
            "engine_config_id": engine_contract.config_id,
            "reported_best_move_uci": best,
            "reported_pv_moves": list(tokens),
            "source_game_id": move_evidence.source_game_id,
            "source_run_id": move_evidence.source_run_id,
        },
    )
    prefix = mainline_uci[: notation.ply - 1]
    if len(prefix) + len(tokens) > 700:
        return None, "reported_pv_exceeds_standard_replay_bound"
    try:
        combined = replay_uci_notation(
            (*prefix, *tokens),
            match_id=move_evidence.source_game_id,
        )
    except DomainValidationError:
        return None, "reported_pv_failed_legal_replay"
    branch = combined[len(prefix) :]
    if not branch or (
        branch[0].before_fen != notation.before_fen
        or branch[0].before_replay_state_id != notation.before_replay_state_id
        or branch[0].before_position_id != notation.before_position_id
    ):
        return None, "reported_pv_checkpoint_mismatch"
    displayed = branch[: policy.displayed_variation_plies]
    steps = tuple(
        _variation_step(
            item,
            variation_context_id=variation_context_id,
            local_ply=index,
        )
        for index, item in enumerate(displayed, start=1)
    )
    return (
        EnginePreferredVariation(
            variation_context_id=variation_context_id,
            source_game_id=move_evidence.source_game_id,
            source_run_id=move_evidence.source_run_id,
            engine_config_id=engine_contract.config_id,
            anchor_ply=notation.ply,
            checkpoint_fen=notation.before_fen,
            checkpoint_position_id=notation.before_position_id,
            checkpoint_replay_state_id=notation.before_replay_state_id,
            reported_best_move_uci=best,
            reported_pv_sha256=hashlib.sha256(raw_pv.encode("utf-8")).hexdigest(),
            reported_pv_move_count=len(tokens),
            root_position_fact_id=before.position_fact_id,
            displayed_steps=steps,
            root_score_kind=before.score_kind,
            root_centipawns_white=before.centipawns_white,
            root_mate_for_white=before.mate_for_white,
            root_wdl_white=before.wdl_white,
            root_depth=before.depth,
            root_selective_depth=before.selective_depth,
            root_nodes=before.nodes,
            restore_played_uci=notation.uci,
            restore_after_fen=notation.after_fen,
            restore_after_position_id=notation.after_position_id,
            restore_after_replay_state_id=notation.after_replay_state_id,
        ),
        None,
    )


def _validate_inputs(
    move: MoveGameEvidence,
    classified: GameClassificationEvidence,
    engine: PerformanceEngineContract,
) -> None:
    if not isinstance(move, MoveGameEvidence):
        raise AnnotatedReplayError("move evidence must be MoveGameEvidence")
    if not isinstance(classified, GameClassificationEvidence):
        raise AnnotatedReplayError(
            "classification evidence must be GameClassificationEvidence"
        )
    if not isinstance(engine, PerformanceEngineContract):
        raise AnnotatedReplayError("engine contract must be PerformanceEngineContract")
    left = (
        move.source_run_id,
        move.source_engine_config_id,
        move.source_bundle_id,
        move.json_acquisition_id,
        move.pgn_acquisition_id,
        move.json_parser_version,
        move.pgn_parser_version,
        move.source_game_id,
        move.source_game_fingerprint,
        move.white_username,
        move.black_username,
        move.result,
        move.game_end_utc,
        move.json_source_retrieved_at_utc,
        move.pgn_source_retrieved_at_utc,
    )
    right = (
        classified.source_run_id,
        classified.source_engine_config_id,
        classified.source_bundle_id,
        classified.json_acquisition_id,
        classified.pgn_acquisition_id,
        classified.json_parser_version,
        classified.pgn_parser_version,
        classified.source_game_id,
        classified.source_game_fingerprint,
        classified.white_username,
        classified.black_username,
        classified.result,
        classified.game_end_utc,
        classified.json_source_retrieved_at_utc,
        classified.pgn_source_retrieved_at_utc,
    )
    if left != right:
        raise AnnotatedReplayError("move and classification evidence cross different lineages")
    if engine.config_id != move.source_engine_config_id:
        raise AnnotatedReplayError("engine contract differs from evidence configuration")
    if tuple(item.played_move_uci for item in move.moves) != classified.moves:
        raise AnnotatedReplayError("move and classification mainlines differ")
    if tuple(item.fen for item in move.positions) != tuple(
        item.fen for item in classified.positions
    ):
        raise AnnotatedReplayError("move and classification FEN streams differ")
    if len(move.labels) != len(move.moves) or tuple(
        item.ply for item in move.labels
    ) != tuple(range(1, len(move.moves) + 1)):
        raise AnnotatedReplayError("move labels do not exactly cover the mainline")


def build_annotated_game_replay(
    move_evidence: MoveGameEvidence,
    classification_evidence: GameClassificationEvidence,
    *,
    engine_contract: PerformanceEngineContract,
    policy: AnnotatedReplayPolicy = DEFAULT_ANNOTATED_REPLAY_POLICY,
) -> AnnotatedGameReplay:
    """Build one deterministic replay without database, engine, network, or LLM work."""

    _validate_inputs(move_evidence, classification_evidence, engine_contract)
    if not isinstance(policy, AnnotatedReplayPolicy):
        raise AnnotatedReplayError("policy must be AnnotatedReplayPolicy")
    mainline = tuple(item.played_move_uci for item in move_evidence.moves)
    try:
        notation = replay_uci_notation(
            mainline,
            match_id=move_evidence.source_game_id,
            expected_fens=tuple(item.fen for item in move_evidence.positions),
        )
    except DomainValidationError as exc:
        raise AnnotatedReplayError("mainline notation replay failed") from exc
    paths = {
        item.game_position_index: item
        for item in classification_evidence.opening.path_matches
    }
    variations = 0
    annotated: list[AnnotatedMove] = []
    for note, raw, label in zip(
        notation, move_evidence.moves, move_evidence.labels, strict=True
    ):
        facts = [_literal_fact(note), _engine_fact(note, raw, label)]
        facts.extend(_motif_fact(note, item) for item in note.motifs)
        path = paths.get(note.ply)
        if path is not None:
            facts.append(_opening_fact(note, path))
        facts_tuple = tuple(sorted(facts, key=lambda item: item.fact_id))
        narration = [
            NarrationLine(
                template_id="literal-move-v1",
                text=next(item.summary for item in facts_tuple if item.kind == "literal_move"),
                supporting_fact_ids=tuple(
                    sorted(item.fact_id for item in facts_tuple if item.kind == "literal_move")
                ),
            )
        ]
        if label.severity is not MoveSeverity.NONE:
            narration.append(
                NarrationLine(
                    template_id="threshold-loss-v1",
                    text=next(item.summary for item in facts_tuple if item.kind == "move_loss"),
                    supporting_fact_ids=tuple(
                        sorted(item.fact_id for item in facts_tuple if item.kind == "move_loss")
                    ),
                )
            )
        for motif in sorted(note.motifs, key=lambda item: item.motif_id):
            fact = next(item for item in facts_tuple if motif.motif_id in item.supporting_ids)
            narration.append(
                NarrationLine(
                    template_id=f"{motif.kind}-v1",
                    text=fact.summary,
                    supporting_fact_ids=(fact.fact_id,),
                )
            )
        eligible = _SEVERITY_RANK[label.severity] >= _SEVERITY_RANK[
            policy.minimum_variation_severity
        ]
        alternative: EnginePreferredVariation | None = None
        reason: str | None = None
        if not eligible:
            status = "not_eligible"
        elif variations >= policy.maximum_variations:
            status = "variation_limit_reached"
        else:
            alternative, reason = _build_variation(
                move_evidence=move_evidence,
                notation=note,
                mainline_uci=mainline,
                engine_contract=engine_contract,
                policy=policy,
            )
            if alternative is not None:
                variations += 1
                status = "available"
                engine_fact = _alternative_fact(note, alternative)
                facts_tuple = tuple(sorted((*facts_tuple, engine_fact), key=lambda item: item.fact_id))
                narration.append(
                    NarrationLine(
                        template_id="engine-reported-alternative-v1",
                        text=engine_fact.summary,
                        supporting_fact_ids=(engine_fact.fact_id,),
                    )
                )
            elif reason == "played_reported_best":
                status = "played_reported_best"
                reason = None
            else:
                status = "unavailable"
        annotated.append(
            AnnotatedMove(
                ply=note.ply,
                notation=note,
                move_fact_id=raw.move_fact_id,
                label_id=label.label_id,
                severity=label.severity,
                expected_before_millionths=raw.expected_before_millionths,
                expected_after_millionths=raw.expected_after_millionths,
                wdl_loss_millionths=raw.wdl_loss_millionths,
                centipawn_loss=raw.centipawn_loss,
                missed_winning_advantage=raw.missed_winning_advantage,
                missed_forced_mate=raw.missed_forced_mate,
                facts=facts_tuple,
                narration=tuple(narration),
                alternative_status=status,
                alternative_unavailable_reason=reason,
                engine_preferred_alternative=alternative,
            )
        )
    opening = classification_evidence.opening
    return AnnotatedGameReplay(
        source_run_id=move_evidence.source_run_id,
        source_engine_config_id=move_evidence.source_engine_config_id,
        source_engine_name=engine_contract.engine_name,
        source_engine_author=engine_contract.engine_author,
        source_engine_binary_sha256=engine_contract.engine_binary_sha256,
        source_engine_node_limit=engine_contract.node_limit,
        source_bundle_id=move_evidence.source_bundle_id,
        json_acquisition_id=move_evidence.json_acquisition_id,
        pgn_acquisition_id=move_evidence.pgn_acquisition_id,
        source_game_id=move_evidence.source_game_id,
        source_game_fingerprint=move_evidence.source_game_fingerprint,
        white_username=move_evidence.white_username,
        black_username=move_evidence.black_username,
        result=move_evidence.result,
        move_evidence_id=move_evidence.evidence_id,
        classification_evidence_id=classification_evidence.evidence_id,
        move_vocabulary_id=move_evidence.parameters.vocabulary_id,
        opening_corpus_id=classification_evidence.corpus.corpus_id,
        opening_classification_id=opening.classification_id,
        opening_status=opening.status,
        opening_eco=opening.eco,
        opening_name=opening.name,
        policy=policy,
        moves=tuple(annotated),
    )


def render_annotated_game_replay_json(
    replay: AnnotatedGameReplay,
    *,
    maximum_bytes: int = MAX_REPLAY_OUTPUT_BYTES,
) -> bytes:
    if not isinstance(replay, AnnotatedGameReplay):
        raise AnnotatedReplayError("replay must be AnnotatedGameReplay")
    _strict_int(maximum_bytes, "maximum_bytes", 1, MAX_REPLAY_OUTPUT_BYTES)
    encoded = (canonical_json(replay.identity_payload()) + "\n").encode("utf-8")
    if len(encoded) > maximum_bytes:
        raise AnnotatedReplayError("serialized annotated replay exceeds its output cap")
    return encoded


def write_annotated_game_replay(
    output_path: Path,
    replay: AnnotatedGameReplay,
) -> tuple[int, str]:
    """Atomically create one mode-0600 replay artifact without overwriting."""

    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise AnnotatedReplayError("annotated replay output path must be absolute")
    parent = output_path.parent
    try:
        parent_status = parent.lstat()
    except FileNotFoundError:
        raise AnnotatedReplayError("annotated replay output directory does not exist") from None
    if stat.S_ISLNK(parent_status.st_mode) or not stat.S_ISDIR(parent_status.st_mode):
        raise AnnotatedReplayError("annotated replay output directory must be direct")
    try:
        output_path.lstat()
    except FileNotFoundError:
        pass
    else:
        raise AnnotatedReplayError("annotated replay output already exists")
    encoded = render_annotated_game_replay_json(replay)
    descriptor, name = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        try:
            os.link(temporary, output_path)
        except FileExistsError:
            raise AnnotatedReplayError("annotated replay output already exists") from None
        directory = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return len(encoded), hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ANNOTATED_REPLAY_CONTRACT_VERSION",
    "ANNOTATED_REPLAY_TEMPLATE_VERSION",
    "AnnotatedGameReplay",
    "AnnotatedMove",
    "AnnotatedReplayError",
    "AnnotatedReplayPolicy",
    "DEFAULT_ANNOTATED_REPLAY_POLICY",
    "EnginePreferredVariation",
    "NarrationLine",
    "ReplayFact",
    "VariationStep",
    "build_annotated_game_replay",
    "render_annotated_game_replay_json",
    "write_annotated_game_replay",
]
