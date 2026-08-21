"""Source-neutral, outcome-blind chess clock evidence from exact PGN bytes.

The public artifact describes server-accounted clock observations.  It does not
claim to measure private cognitive thinking time, authenticate an organizer or
player identity, or evaluate any chess position.  Exact source-origin binding
belongs in a source adapter; this module content-addresses and fully replays the
retained PGN bytes it was given.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from typing import Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.domain import DomainValidationError
from probability_lab.tactical_pgn import (
    MAX_TACTICAL_PGN_BYTES,
    MAX_TACTICAL_PGN_GAMES,
    TacticalPgnError,
    TacticalPgnLinkClaim,
    parse_tactical_pgn,
    tactical_pgn_mainline_san_tokens,
)


CLOCK_EVIDENCE_CONTRACT_VERSION = "chess-clock-evidence-v1"
CLOCK_EVIDENCE_POLICY_VERSION = "chess-clock-evidence-policy-v1"
CLOCK_PGN_PARSER_VERSION = "strict-pgn-clock-comments-v1"
MAX_CLOCK_SOURCE_BYTES = MAX_TACTICAL_PGN_BYTES
MAX_CLOCK_GAMES = MAX_TACTICAL_PGN_GAMES
MAX_CLOCK_PLIES = 700
MAX_CLOCK_BATCH_PLIES = 50_000
MAX_TIME_CONTROL_STAGES = 16
MAX_TIME_CONTROL_SECONDS = 7 * 24 * 60 * 60
MAX_TIME_CONTROL_MOVES = 1_000
MAX_CLOCK_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_JSON_DEPTH = 32
MAX_SOURCE_ID_BYTES = 512

_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"\\])*)"\]\s*$')
_MOVE_NUMBER_RE = re.compile(r"^[0-9]+\.(?:\.\.)?")
_NAG_RE = re.compile(r"^\$[0-9]+$")
_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
_CLOCK_DIRECTIVE_RE = re.compile(r"\[%(clk|emt)\s+([^\]]+)\]")
_CLOCK_TEXT_RE = re.compile(
    r"^(?P<hours>[0-9]{1,3}):(?P<minutes>[0-5][0-9]):"
    r"(?P<seconds>[0-5][0-9])(?:\.(?P<fraction>[0-9]{1,3}))?$"
)
_TIME_COMPONENT_RE = re.compile(
    r"^(?:(?P<moves>[1-9][0-9]{0,3})/)?"
    r"(?P<seconds>0|[1-9][0-9]{0,6})"
    r"(?:\+(?P<increment>0|[1-9][0-9]{0,5}))?$"
)
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class ClockEvidenceError(DomainValidationError):
    """Clock source, reconstruction, DTO, or canonical bytes are invalid."""


def _strict_int(value: int, name: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise ClockEvidenceError(
            f"{name} must be an integer from {minimum} to {maximum}"
        )
    return value


def _bounded_text(value: str, name: str, maximum: int) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > maximum
        or "\x00" in value
    ):
        raise ClockEvidenceError(f"{name} is missing, contains NUL, or exceeds its bound")
    return value


def _portable_source_id(value: str) -> str:
    source_id = _bounded_text(value, "clock source ID", MAX_SOURCE_ID_BYTES)
    if source_id != source_id.strip() or any(
        character in "\r\n" for character in source_id
    ):
        raise ClockEvidenceError("clock source ID is not canonical text")
    if Path(source_id).is_absolute() or PureWindowsPath(source_id).is_absolute():
        raise ClockEvidenceError("clock source ID must not publish an absolute path")
    return source_id


def _revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except ClockEvidenceError:
        raise
    except (AttributeError, TypeError, ValueError):
        raise ClockEvidenceError(f"{label} is structurally invalid") from None


def _unescape_tag(value: str, *, line_number: int) -> str:
    output: list[str] = []
    index = 0
    while index < len(value):
        if value[index] != "\\":
            output.append(value[index])
            index += 1
            continue
        if index + 1 >= len(value) or value[index + 1] not in {'"', "\\"}:
            raise ClockEvidenceError(
                f"line {line_number}: unsupported PGN tag escape"
            )
        output.append(value[index + 1])
        index += 2
    return "".join(output)


@dataclass(frozen=True, slots=True)
class ClockEvidencePolicy:
    """Explicit descriptive thresholds; none are model or causal thresholds."""

    pressure_thresholds_ms: tuple[int, ...] = (
        1_000,
        5_000,
        10_000,
        30_000,
        60_000,
    )
    longest_move_count: int = 5
    contract_version: str = CLOCK_EVIDENCE_CONTRACT_VERSION
    policy_version: str = CLOCK_EVIDENCE_POLICY_VERSION

    def __post_init__(self) -> None:
        if (
            not isinstance(self.pressure_thresholds_ms, tuple)
            or not self.pressure_thresholds_ms
            or len(self.pressure_thresholds_ms) > 16
            or tuple(sorted(set(self.pressure_thresholds_ms)))
            != self.pressure_thresholds_ms
        ):
            raise ClockEvidenceError(
                "pressure thresholds must be a sorted unique non-empty tuple"
            )
        for threshold in self.pressure_thresholds_ms:
            _strict_int(threshold, "pressure threshold", 1, 24 * 60 * 60 * 1_000)
        _strict_int(self.longest_move_count, "longest_move_count", 1, 32)
        if self.contract_version != CLOCK_EVIDENCE_CONTRACT_VERSION:
            raise ClockEvidenceError("clock evidence contract is unsupported")
        if self.policy_version != CLOCK_EVIDENCE_POLICY_VERSION:
            raise ClockEvidenceError("clock evidence policy is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "longest_move_count": self.longest_move_count,
            "policy_version": self.policy_version,
            "pressure_thresholds_ms": list(self.pressure_thresholds_ms),
        }

    @property
    def policy_id(self) -> str:
        _revalidate(self, "clock evidence policy")
        return semantic_id(CLOCK_EVIDENCE_POLICY_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_CLOCK_EVIDENCE_POLICY = ClockEvidencePolicy()


@dataclass(frozen=True, slots=True)
class TimeControlStage:
    stage_index: int
    moves_per_side: int | None
    base_ms: int
    increment_ms: int
    mode: str

    def __post_init__(self) -> None:
        _strict_int(self.stage_index, "time-control stage index", 1, MAX_TIME_CONTROL_STAGES)
        if self.moves_per_side is not None:
            _strict_int(
                self.moves_per_side,
                "time-control stage moves",
                1,
                MAX_TIME_CONTROL_MOVES,
            )
        _strict_int(
            self.base_ms,
            "time-control base milliseconds",
            1,
            MAX_TIME_CONTROL_SECONDS * 1_000,
        )
        _strict_int(
            self.increment_ms,
            "time-control increment milliseconds",
            0,
            MAX_TIME_CONTROL_SECONDS * 1_000,
        )
        if self.mode not in {
            "sudden_death",
            "moves_per_period",
            "increment",
            "moves_per_period_increment",
            "hourglass",
        }:
            raise ClockEvidenceError("time-control stage mode is unsupported")
        if self.mode == "hourglass":
            if self.moves_per_side is not None or self.increment_ms != 0:
                raise ClockEvidenceError(
                    "hourglass stage cannot carry moves or increment"
                )
            return
        expected = (
            "moves_per_period_increment"
            if self.moves_per_side is not None and self.increment_ms
            else "moves_per_period"
            if self.moves_per_side is not None
            else "increment"
            if self.increment_ms
            else "sudden_death"
        )
        if self.mode != expected:
            raise ClockEvidenceError("time-control stage mode disagrees with its fields")

    def _mapping(self) -> dict[str, object]:
        _revalidate(self, "time-control stage")
        return {
            "base_ms": self.base_ms,
            "increment_ms": self.increment_ms,
            "mode": self.mode,
            "moves_per_side": self.moves_per_side,
            "stage_index": self.stage_index,
        }


@dataclass(frozen=True, slots=True)
class ParsedTimeControl:
    raw: str | None
    kind: str
    stages: tuple[TimeControlStage, ...]

    def __post_init__(self) -> None:
        if self.kind not in {
            "staged",
            "unknown",
            "untimed",
            "hourglass",
            "missing",
        }:
            raise ClockEvidenceError("time-control kind is unsupported")
        if self.kind == "missing":
            if self.raw is not None:
                raise ClockEvidenceError("missing time control cannot retain raw text")
        else:
            _bounded_text(self.raw, "raw TimeControl", 256)
        if not isinstance(self.stages, tuple) or len(self.stages) > MAX_TIME_CONTROL_STAGES:
            raise ClockEvidenceError("time-control stages are not a bounded tuple")
        if any(type(item) is not TimeControlStage for item in self.stages):
            raise ClockEvidenceError("time-control stage is not typed")
        for item in self.stages:
            _revalidate(item, "time-control stage")
        if tuple(item.stage_index for item in self.stages) != tuple(
            range(1, len(self.stages) + 1)
        ):
            raise ClockEvidenceError("time-control stage indexes are not contiguous")
        if self.kind in {"unknown", "untimed", "missing"} and self.stages:
            raise ClockEvidenceError(
                "unknown, untimed, or missing control cannot contain stages"
            )
        if self.kind == "hourglass" and (
            len(self.stages) != 1 or self.stages[0].mode != "hourglass"
        ):
            raise ClockEvidenceError("hourglass control must contain one hourglass stage")
        if self.kind == "staged" and (
            not self.stages or any(item.mode == "hourglass" for item in self.stages)
        ):
            raise ClockEvidenceError("staged time control has invalid stages")
        for stage in self.stages[:-1]:
            if stage.moves_per_side is None:
                raise ClockEvidenceError(
                    "every non-final time-control stage requires a move boundary"
                )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "parser_version": CLOCK_PGN_PARSER_VERSION,
            "raw": self.raw,
            "stages": [item._mapping() for item in self.stages],
        }

    @property
    def time_control_id(self) -> str:
        _revalidate(self, "parsed time control")
        if self.kind == "missing":
            return semantic_id("chess-time-control-v1", self._content_mapping())
        assert self.raw is not None
        replayed = parse_pgn_time_control(self.raw)
        if (replayed.kind, replayed.stages) != (self.kind, self.stages):
            raise ClockEvidenceError(
                "time-control fields differ from the retained raw grammar"
            )
        return semantic_id("chess-time-control-v1", self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"time_control_id": self.time_control_id, **self._content_mapping()}


def parse_pgn_time_control(value: str) -> ParsedTimeControl:
    """Parse the PGN TimeControl grammar needed by online and FIDE games."""

    raw = _bounded_text(value, "TimeControl", 256)
    if raw != raw.strip():
        raise ClockEvidenceError("TimeControl must not contain surrounding whitespace")
    if raw == "?":
        return ParsedTimeControl(raw=raw, kind="unknown", stages=())
    if raw == "-":
        return ParsedTimeControl(raw=raw, kind="untimed", stages=())
    if raw.startswith("*"):
        seconds = raw[1:]
        if not re.fullmatch(r"0|[1-9][0-9]{0,6}", seconds):
            raise ClockEvidenceError("hourglass TimeControl is malformed")
        seconds_value = int(seconds)
        _strict_int(seconds_value, "hourglass seconds", 1, MAX_TIME_CONTROL_SECONDS)
        return ParsedTimeControl(
            raw=raw,
            kind="hourglass",
            stages=(TimeControlStage(1, None, seconds_value * 1_000, 0, "hourglass"),),
        )

    components = raw.split(":")
    if not 1 <= len(components) <= MAX_TIME_CONTROL_STAGES or any(
        not item for item in components
    ):
        raise ClockEvidenceError("TimeControl has an invalid number of stages")
    stages: list[TimeControlStage] = []
    for index, component in enumerate(components, start=1):
        match = _TIME_COMPONENT_RE.fullmatch(component)
        if match is None:
            raise ClockEvidenceError(
                f"TimeControl stage {index} is malformed or unsupported"
            )
        moves = int(match.group("moves")) if match.group("moves") else None
        seconds = int(match.group("seconds"))
        increment = int(match.group("increment") or "0")
        if moves is not None:
            _strict_int(moves, "time-control moves", 1, MAX_TIME_CONTROL_MOVES)
        _strict_int(seconds, "time-control seconds", 1, MAX_TIME_CONTROL_SECONDS)
        _strict_int(increment, "time-control increment", 0, MAX_TIME_CONTROL_SECONDS)
        mode = (
            "moves_per_period_increment"
            if moves is not None and increment
            else "moves_per_period"
            if moves is not None
            else "increment"
            if increment
            else "sudden_death"
        )
        stages.append(
            TimeControlStage(index, moves, seconds * 1_000, increment * 1_000, mode)
        )
    return ParsedTimeControl(raw=raw, kind="staged", stages=tuple(stages))


@dataclass(slots=True)
class _AnnotatedSanMove:
    san: str
    clock_text: str | None = None
    elapsed_text: str | None = None


def _normalize_movetext_token(raw: str) -> tuple[str | None, str]:
    token = re.sub(r"\$[0-9]+", "", raw)
    number_seen = False
    while True:
        without_number = _MOVE_NUMBER_RE.sub("", token, count=1)
        if without_number == token:
            break
        token = without_number
        number_seen = True
    token = re.sub(r"[!?]+$", "", token)
    if not token or token in {"...", "e.p.", "ep"} or _NAG_RE.fullmatch(token):
        return None, "move_number" if number_seen else "other"
    if token in _RESULTS:
        return token, "result"
    return token, "move"


def _parse_clock_text(value: str, *, directive: str) -> tuple[int, int]:
    if not isinstance(value, str) or value != value.strip():
        raise ClockEvidenceError(f"%{directive} value is not canonical text")
    match = _CLOCK_TEXT_RE.fullmatch(value)
    if match is None:
        raise ClockEvidenceError(f"%{directive} value is not H:MM:SS[.fff]")
    fraction = match.group("fraction")
    fraction_ms = int((fraction or "").ljust(3, "0") or "0")
    milliseconds = (
        int(match.group("hours")) * 60 * 60 * 1_000
        + int(match.group("minutes")) * 60 * 1_000
        + int(match.group("seconds")) * 1_000
        + fraction_ms
    )
    if milliseconds > MAX_TIME_CONTROL_SECONDS * 1_000:
        raise ClockEvidenceError(f"%{directive} value exceeds the clock bound")
    resolution = 1_000 if fraction is None else 10 ** (3 - len(fraction))
    return milliseconds, resolution


def _attach_comment(
    comment: str,
    *,
    moves: list[_AnnotatedSanMove],
    can_attach: bool,
) -> None:
    directives = list(_CLOCK_DIRECTIVE_RE.finditer(comment))
    for kind in ("clk", "emt"):
        if comment.count(f"[%{kind}") != sum(
            match.group(1) == kind for match in directives
        ):
            raise ClockEvidenceError(f"mainline comment contains malformed %{kind}")
    if not directives:
        return
    if not can_attach or not moves:
        raise ClockEvidenceError("clock directive is not attached to a mainline move")
    current = moves[-1]
    for match in directives:
        kind, raw_value = match.group(1), match.group(2)
        _parse_clock_text(raw_value, directive=kind)
        if kind == "clk":
            if current.clock_text is not None:
                raise ClockEvidenceError("mainline move contains duplicate %clk directives")
            current.clock_text = raw_value
        else:
            if current.elapsed_text is not None:
                raise ClockEvidenceError("mainline move contains duplicate %emt directives")
            current.elapsed_text = raw_value


def _scan_mainline_clock_annotations(movetext: str) -> tuple[_AnnotatedSanMove, ...]:
    moves: list[_AnnotatedSanMove] = []
    token: list[str] = []
    variation_depth = 0
    result_seen = False
    can_attach = False
    index = 0

    def flush() -> None:
        nonlocal result_seen, can_attach
        if not token or variation_depth:
            token.clear()
            return
        normalized, kind = _normalize_movetext_token("".join(token))
        token.clear()
        if kind == "move_number":
            can_attach = False
            return
        if normalized is None:
            return
        if kind == "result":
            if result_seen:
                raise ClockEvidenceError("PGN mainline contains duplicate results")
            result_seen = True
            can_attach = False
            return
        if result_seen:
            raise ClockEvidenceError("PGN mainline contains a move after its result")
        moves.append(_AnnotatedSanMove(normalized))
        can_attach = True

    while index < len(movetext):
        character = movetext[index]
        if character == "{":
            flush()
            close = movetext.find("}", index + 1)
            if close < 0:
                raise ClockEvidenceError("PGN contains an unterminated brace comment")
            comment = movetext[index + 1 : close]
            if "{" in comment:
                raise ClockEvidenceError("nested PGN brace comments are unsupported")
            if variation_depth == 0:
                _attach_comment(comment, moves=moves, can_attach=can_attach)
            index = close + 1
            continue
        if character == "}":
            raise ClockEvidenceError("PGN contains an unmatched brace close")
        if character == ";":
            flush()
            close = index + 1
            while close < len(movetext) and movetext[close] not in "\r\n":
                close += 1
            if variation_depth == 0:
                _attach_comment(
                    movetext[index + 1 : close],
                    moves=moves,
                    can_attach=can_attach,
                )
            index = close
            continue
        if character == "(":
            flush()
            variation_depth += 1
            index += 1
            continue
        if character == ")":
            flush()
            if variation_depth == 0:
                raise ClockEvidenceError("PGN contains an unmatched variation close")
            variation_depth -= 1
            index += 1
            continue
        if variation_depth:
            index += 1
            continue
        if character.isspace():
            flush()
        else:
            token.append(character)
        index += 1
    flush()
    if variation_depth:
        raise ClockEvidenceError("PGN contains an unterminated variation")
    if not result_seen:
        raise ClockEvidenceError("PGN mainline contains no terminal result")
    return tuple(moves)


def _clock_records(text: str) -> list[tuple[Mapping[str, str], str]]:
    records: list[tuple[Mapping[str, str], str]] = []
    headers: dict[str, str] = {}
    movetext: list[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        match = _TAG_RE.fullmatch(stripped) if stripped.startswith("[") else None
        if match is not None:
            tag = match.group(1)
            if tag == "Event" and "Event" in headers:
                if not movetext:
                    raise ClockEvidenceError(
                        f"line {line_number}: previous PGN game has no movetext"
                    )
                records.append((dict(sorted(headers.items())), "\n".join(movetext)))
                if len(records) > MAX_CLOCK_GAMES:
                    raise ClockEvidenceError("PGN exceeded the hard game bound")
                headers = {}
                movetext = []
            elif movetext:
                raise ClockEvidenceError(
                    f"line {line_number}: new game must begin with an Event tag"
                )
            if tag in headers:
                raise ClockEvidenceError(f"line {line_number}: duplicate {tag} tag")
            headers[tag] = _unescape_tag(match.group(2), line_number=line_number)
            continue
        if stripped.startswith("["):
            raise ClockEvidenceError(f"line {line_number}: malformed PGN tag")
        if stripped:
            if not headers:
                raise ClockEvidenceError(
                    f"line {line_number}: movetext appeared before PGN headers"
                )
            movetext.append(raw_line)
    if headers:
        if not movetext:
            raise ClockEvidenceError("final PGN game has no movetext")
        records.append((dict(sorted(headers.items())), "\n".join(movetext)))
    if not records:
        raise ClockEvidenceError("PGN contains no games")
    if len(records) > MAX_CLOCK_GAMES:
        raise ClockEvidenceError("PGN exceeded the hard game bound")
    return records


def _stage_for_move(
    time_control: ParsedTimeControl, side_move_number: int
) -> tuple[TimeControlStage | None, int]:
    if time_control.kind != "staged":
        return (time_control.stages[0], 0) if time_control.kind == "hourglass" else (None, 0)
    boundary = 0
    for stage in time_control.stages:
        if stage.moves_per_side is None or side_move_number <= boundary + stage.moves_per_side:
            addition = 0
            if (
                stage.moves_per_side is not None
                and side_move_number == boundary + stage.moves_per_side
                and stage.stage_index < len(time_control.stages)
            ):
                addition = time_control.stages[stage.stage_index].base_ms
            return stage, addition
        boundary += stage.moves_per_side
    return None, 0


@dataclass(frozen=True, slots=True)
class MoveClockEvidence:
    source_game_id: str
    ply: int
    move_number: int
    mover: str
    uci: str
    san: str
    phase: str
    phase_rule: str
    time_control_stage: int | None
    raw_clock_text: str | None
    clock_remaining_ms: int | None
    clock_resolution_ms: int | None
    raw_elapsed_text: str | None
    explicit_elapsed_ms: int | None
    explicit_elapsed_resolution_ms: int | None
    previous_clock_remaining_ms: int | None
    previous_clock_source: str
    increment_ms: int
    stage_addition_ms: int
    clock_derived_elapsed_ms: int | None
    elapsed_move_ms: int | None
    elapsed_status: str
    clock_consistency: str
    pressure_thresholds_met_ms: tuple[int, ...]

    def __post_init__(self) -> None:
        _bounded_text(self.source_game_id, "source game ID", 256)
        _strict_int(self.ply, "clock move ply", 1, MAX_CLOCK_PLIES)
        _strict_int(self.move_number, "clock move number", 1, 350)
        if self.move_number != (self.ply + 1) // 2:
            raise ClockEvidenceError("clock move number disagrees with ply")
        expected_mover = "white" if self.ply % 2 else "black"
        if self.mover != expected_mover:
            raise ClockEvidenceError("clock mover disagrees with ply")
        if not re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", self.uci):
            raise ClockEvidenceError("clock move UCI is malformed")
        _bounded_text(self.san, "clock move SAN", 32)
        if self.phase not in {"opening", "middlegame", "endgame"}:
            raise ClockEvidenceError("clock move phase is unsupported")
        _bounded_text(self.phase_rule, "clock move phase rule", 128)
        if self.time_control_stage is not None:
            _strict_int(
                self.time_control_stage,
                "clock move stage",
                1,
                MAX_TIME_CONTROL_STAGES,
            )
        optional_pairs = (
            (self.clock_remaining_ms, "clock remaining"),
            (self.clock_resolution_ms, "clock resolution"),
            (self.explicit_elapsed_ms, "explicit elapsed"),
            (self.explicit_elapsed_resolution_ms, "explicit elapsed resolution"),
            (self.previous_clock_remaining_ms, "previous clock"),
            (self.clock_derived_elapsed_ms, "clock-derived elapsed"),
            (self.elapsed_move_ms, "elapsed move"),
        )
        for value, name in optional_pairs:
            if value is not None:
                _strict_int(value, name, 0, MAX_TIME_CONTROL_SECONDS * 1_000)
        if (self.raw_clock_text is None) != (self.clock_remaining_ms is None) or (
            self.clock_remaining_ms is None
        ) != (self.clock_resolution_ms is None):
            raise ClockEvidenceError("%clk raw and parsed fields are inconsistent")
        if (self.raw_elapsed_text is None) != (self.explicit_elapsed_ms is None) or (
            self.explicit_elapsed_ms is None
        ) != (self.explicit_elapsed_resolution_ms is None):
            raise ClockEvidenceError("%emt raw and parsed fields are inconsistent")
        if self.raw_clock_text is not None:
            parsed = _parse_clock_text(self.raw_clock_text, directive="clk")
            if parsed != (self.clock_remaining_ms, self.clock_resolution_ms):
                raise ClockEvidenceError("parsed %clk fields disagree with raw text")
        if self.raw_elapsed_text is not None:
            parsed = _parse_clock_text(self.raw_elapsed_text, directive="emt")
            if parsed != (
                self.explicit_elapsed_ms,
                self.explicit_elapsed_resolution_ms,
            ):
                raise ClockEvidenceError("parsed %emt fields disagree with raw text")
        if self.previous_clock_source not in {
            "time_control_initial",
            "previous_observation",
            "unavailable",
        }:
            raise ClockEvidenceError("previous clock source is unsupported")
        if (self.previous_clock_remaining_ms is None) != (
            self.previous_clock_source == "unavailable"
        ):
            raise ClockEvidenceError("previous clock source is inconsistent")
        for value, name in (
            (self.increment_ms, "clock increment"),
            (self.stage_addition_ms, "clock stage addition"),
        ):
            _strict_int(value, name, 0, MAX_TIME_CONTROL_SECONDS * 1_000)
        statuses = {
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
        if self.elapsed_status not in statuses:
            raise ClockEvidenceError("elapsed status is unsupported")
        if (self.elapsed_move_ms is None) == (
            self.elapsed_status
            in {
                "observed_emt",
                "derived_clock_difference",
                "derived_clock_difference_rounded_zero",
            }
        ):
            raise ClockEvidenceError("elapsed status disagrees with elapsed value")
        if self.explicit_elapsed_ms is not None and (
            self.elapsed_status != "observed_emt"
            or self.elapsed_move_ms != self.explicit_elapsed_ms
        ):
            raise ClockEvidenceError("explicit elapsed observation was not retained")
        if self.clock_consistency not in {
            "not_applicable",
            "not_comparable",
            "consistent_within_resolution",
            "different_server_semantics",
        }:
            raise ClockEvidenceError("clock consistency status is unsupported")
        if (
            not isinstance(self.pressure_thresholds_met_ms, tuple)
            or tuple(sorted(set(self.pressure_thresholds_met_ms)))
            != self.pressure_thresholds_met_ms
        ):
            raise ClockEvidenceError("pressure thresholds met are not canonical")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "clock_consistency": self.clock_consistency,
            "clock_derived_elapsed_ms": self.clock_derived_elapsed_ms,
            "clock_remaining_ms": self.clock_remaining_ms,
            "clock_resolution_ms": self.clock_resolution_ms,
            "elapsed_move_ms": self.elapsed_move_ms,
            "elapsed_status": self.elapsed_status,
            "explicit_elapsed_ms": self.explicit_elapsed_ms,
            "explicit_elapsed_resolution_ms": self.explicit_elapsed_resolution_ms,
            "increment_ms": self.increment_ms,
            "move_number": self.move_number,
            "mover": self.mover,
            "phase": self.phase,
            "phase_rule": self.phase_rule,
            "ply": self.ply,
            "pressure_thresholds_met_ms": list(self.pressure_thresholds_met_ms),
            "previous_clock_remaining_ms": self.previous_clock_remaining_ms,
            "previous_clock_source": self.previous_clock_source,
            "raw_clock_text": self.raw_clock_text,
            "raw_elapsed_text": self.raw_elapsed_text,
            "san": self.san,
            "source_game_id": self.source_game_id,
            "stage_addition_ms": self.stage_addition_ms,
            "time_control_stage": self.time_control_stage,
            "uci": self.uci,
        }

    @property
    def _move_clock_evidence_id(self) -> str:
        _revalidate(self, "move clock evidence")
        return semantic_id("chess-move-clock-evidence-v1", self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {
            "move_clock_evidence_id": self._move_clock_evidence_id,
            **self._content_mapping(),
        }


@dataclass(frozen=True, slots=True)
class PlayerClockSummary:
    player_color: str
    move_count: int
    clock_observed_move_count: int
    pressure_evaluable_move_count: int
    elapsed_observed_move_count: int
    explicit_emt_move_count: int
    observed_elapsed_sum_ms: int | None
    p50_observed_elapsed_ms: int | None
    p90_observed_elapsed_ms: int | None
    first_observed_clock_ms: int | None
    final_observed_clock_ms: int | None
    longest_observed_moves: tuple[tuple[int, int], ...]
    pressure_counts: tuple[tuple[int, int], ...]
    complete_clock_coverage: bool
    complete_elapsed_coverage: bool

    def __post_init__(self) -> None:
        if self.player_color not in {"white", "black"}:
            raise ClockEvidenceError("player clock summary color is unsupported")
        _strict_int(self.move_count, "player move count", 1, 350)
        for value, name in (
            (self.clock_observed_move_count, "clock observed move count"),
            (self.pressure_evaluable_move_count, "pressure evaluable move count"),
            (self.elapsed_observed_move_count, "elapsed observed move count"),
            (self.explicit_emt_move_count, "explicit EMT move count"),
        ):
            _strict_int(value, name, 0, self.move_count)
        if self.explicit_emt_move_count > self.elapsed_observed_move_count:
            raise ClockEvidenceError("explicit EMT count exceeds elapsed coverage")
        for value, name in (
            (self.observed_elapsed_sum_ms, "observed elapsed sum"),
            (self.p50_observed_elapsed_ms, "observed elapsed p50"),
            (self.p90_observed_elapsed_ms, "observed elapsed p90"),
            (self.first_observed_clock_ms, "first observed clock"),
            (self.final_observed_clock_ms, "final observed clock"),
        ):
            if value is not None:
                _strict_int(value, name, 0, MAX_TIME_CONTROL_SECONDS * 1_000 * 350)
        elapsed_absent = self.elapsed_observed_move_count == 0
        if elapsed_absent != (
            self.observed_elapsed_sum_ms is None
            and self.p50_observed_elapsed_ms is None
            and self.p90_observed_elapsed_ms is None
        ):
            raise ClockEvidenceError("elapsed summary nullability is inconsistent")
        clock_absent = self.clock_observed_move_count == 0
        if clock_absent != (
            self.first_observed_clock_ms is None and self.final_observed_clock_ms is None
        ):
            raise ClockEvidenceError("clock summary nullability is inconsistent")
        if (
            not isinstance(self.longest_observed_moves, tuple)
            or len(self.longest_observed_moves) > 32
            or any(
                not isinstance(item, tuple)
                or len(item) != 2
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or isinstance(item[1], bool)
                or not isinstance(item[1], int)
                for item in self.longest_observed_moves
            )
            or tuple(sorted(self.longest_observed_moves, key=lambda item: (-item[1], item[0])))
            != self.longest_observed_moves
        ):
            raise ClockEvidenceError("longest observed moves are not canonical")
        if len({ply for ply, _ in self.longest_observed_moves}) != len(
            self.longest_observed_moves
        ):
            raise ClockEvidenceError("longest observed moves repeat a ply")
        if (
            not isinstance(self.pressure_counts, tuple)
            or len(self.pressure_counts) > 16
            or tuple(sorted(self.pressure_counts)) != self.pressure_counts
            or len({threshold for threshold, _ in self.pressure_counts})
            != len(self.pressure_counts)
        ):
            raise ClockEvidenceError("pressure counts are not canonical")
        for threshold, count in self.pressure_counts:
            _strict_int(threshold, "pressure count threshold", 1, 24 * 60 * 60 * 1_000)
            _strict_int(count, "pressure count", 0, self.pressure_evaluable_move_count)
        if type(self.complete_clock_coverage) is not bool or type(
            self.complete_elapsed_coverage
        ) is not bool:
            raise ClockEvidenceError("clock coverage flags must be boolean")
        if self.complete_clock_coverage != (
            self.clock_observed_move_count == self.move_count
        ) or self.complete_elapsed_coverage != (
            self.elapsed_observed_move_count == self.move_count
        ):
            raise ClockEvidenceError("clock coverage flags disagree with counts")

    def _mapping(self) -> dict[str, object]:
        _revalidate(self, "player clock summary")
        return {
            "clock_observed_move_count": self.clock_observed_move_count,
            "complete_clock_coverage": self.complete_clock_coverage,
            "complete_elapsed_coverage": self.complete_elapsed_coverage,
            "elapsed_observed_move_count": self.elapsed_observed_move_count,
            "explicit_emt_move_count": self.explicit_emt_move_count,
            "final_observed_clock_ms": self.final_observed_clock_ms,
            "first_observed_clock_ms": self.first_observed_clock_ms,
            "longest_observed_moves": [
                {"elapsed_ms": elapsed, "ply": ply}
                for ply, elapsed in self.longest_observed_moves
            ],
            "move_count": self.move_count,
            "observed_elapsed_sum_ms": self.observed_elapsed_sum_ms,
            "p50_observed_elapsed_ms": self.p50_observed_elapsed_ms,
            "p90_observed_elapsed_ms": self.p90_observed_elapsed_ms,
            "player_color": self.player_color,
            "pressure_evaluable_move_count": self.pressure_evaluable_move_count,
            "pressure_counts": [
                {"move_count": count, "threshold_ms": threshold}
                for threshold, count in self.pressure_counts
            ],
        }


@dataclass(frozen=True, slots=True)
class GameClockEvidence:
    source_game_id: str
    game_number: int
    white_name: str
    black_name: str
    time_control: ParsedTimeControl
    moves: tuple[MoveClockEvidence, ...]
    player_summaries: tuple[PlayerClockSummary, ...]

    def __post_init__(self) -> None:
        _bounded_text(self.source_game_id, "source game ID", 256)
        _strict_int(self.game_number, "game number", 1, MAX_CLOCK_GAMES)
        _bounded_text(self.white_name, "white name", 512)
        _bounded_text(self.black_name, "black name", 512)
        if self.white_name.casefold() == self.black_name.casefold():
            raise ClockEvidenceError("clock game players must differ")
        if type(self.time_control) is not ParsedTimeControl:
            raise ClockEvidenceError("clock game time control is not typed")
        _revalidate(self.time_control, "clock game time control")
        if not isinstance(self.moves, tuple) or not 2 <= len(
            self.moves
        ) <= MAX_CLOCK_PLIES or any(
            type(item) is not MoveClockEvidence for item in self.moves
        ):
            raise ClockEvidenceError("clock game moves are incomplete or cross-bound")
        for item in self.moves:
            _revalidate(item, "clock game move")
        if tuple(item.ply for item in self.moves) != tuple(
            range(1, len(self.moves) + 1)
        ) or any(item.source_game_id != self.source_game_id for item in self.moves):
            raise ClockEvidenceError("clock game moves are incomplete or cross-bound")
        if (
            not isinstance(self.player_summaries, tuple)
            or any(
                type(item) is not PlayerClockSummary
                for item in self.player_summaries
            )
        ):
            raise ClockEvidenceError("clock player summaries are not canonical")
        for item in self.player_summaries:
            _revalidate(item, "clock player summary")
        if tuple(item.player_color for item in self.player_summaries) != (
            "white",
            "black",
        ):
            raise ClockEvidenceError("clock player summaries are not canonical")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "black_name": self.black_name,
            "game_number": self.game_number,
            "moves": [item._mapping() for item in self.moves],
            "player_summaries": [item._mapping() for item in self.player_summaries],
            "source_game_id": self.source_game_id,
            "time_control": self.time_control._mapping(),
            "white_name": self.white_name,
        }

    @property
    def _clock_evidence_id(self) -> str:
        _revalidate(self, "game clock evidence")
        return semantic_id("chess-game-clock-evidence-v1", self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {
            "clock_evidence_id": self._clock_evidence_id,
            **self._content_mapping(),
        }


@dataclass(frozen=True, slots=True)
class _ClockGameHeaderClaim:
    source_game_id: str
    game_number: int
    result: str
    termination: str | None
    trust_state: str = "untrusted_pgn_header"

    def __post_init__(self) -> None:
        _bounded_text(self.source_game_id, "clock header source game ID", 256)
        _strict_int(self.game_number, "clock header game number", 1, MAX_CLOCK_GAMES)
        if self.result not in _RESULTS:
            raise ClockEvidenceError("clock header result claim is unsupported")
        if self.termination is not None:
            _bounded_text(self.termination, "clock Termination claim", 512)
            if self.termination != self.termination.strip():
                raise ClockEvidenceError(
                    "clock Termination claim contains surrounding whitespace"
                )
        if self.trust_state != "untrusted_pgn_header":
            raise ClockEvidenceError("clock header claim trust state is invalid")


def _nearest_rank(values: list[int], percentile: int) -> int:
    if not values:
        raise ClockEvidenceError("nearest-rank percentile requires observations")
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered) / 100))
    return ordered[rank - 1]


def _player_summary(
    moves: tuple[MoveClockEvidence, ...],
    *,
    color: str,
    policy: ClockEvidencePolicy,
) -> PlayerClockSummary:
    selected = [item for item in moves if item.mover == color]
    clocks = [
        item.clock_remaining_ms
        for item in selected
        if item.clock_remaining_ms is not None
    ]
    elapsed = [
        (item.ply, item.elapsed_move_ms)
        for item in selected
        if item.elapsed_move_ms is not None
    ]
    elapsed_values = [value for _, value in elapsed]
    longest = tuple(
        sorted(elapsed, key=lambda item: (-item[1], item[0]))[
            : policy.longest_move_count
        ]
    )
    pressure = tuple(
        (
            threshold,
            sum(
                item.previous_clock_remaining_ms is not None
                and item.previous_clock_remaining_ms <= threshold
                for item in selected
            ),
        )
        for threshold in policy.pressure_thresholds_ms
    )
    return PlayerClockSummary(
        player_color=color,
        move_count=len(selected),
        clock_observed_move_count=len(clocks),
        pressure_evaluable_move_count=sum(
            item.previous_clock_remaining_ms is not None for item in selected
        ),
        elapsed_observed_move_count=len(elapsed),
        explicit_emt_move_count=sum(
            item.explicit_elapsed_ms is not None for item in selected
        ),
        observed_elapsed_sum_ms=sum(elapsed_values) if elapsed_values else None,
        p50_observed_elapsed_ms=(
            _nearest_rank(elapsed_values, 50) if elapsed_values else None
        ),
        p90_observed_elapsed_ms=(
            _nearest_rank(elapsed_values, 90) if elapsed_values else None
        ),
        first_observed_clock_ms=clocks[0] if clocks else None,
        final_observed_clock_ms=clocks[-1] if clocks else None,
        longest_observed_moves=longest,
        pressure_counts=pressure,
        complete_clock_coverage=len(clocks) == len(selected),
        complete_elapsed_coverage=len(elapsed) == len(selected),
    )


def _build_game(
    *,
    game_number: int,
    headers: Mapping[str, str],
    movetext: str,
    uci_game,
    policy: ClockEvidencePolicy,
) -> GameClockEvidence:
    for tag in ("White", "Black", "Result"):
        if not headers.get(tag, "").strip():
            raise ClockEvidenceError(f"game {game_number}: missing required {tag} tag")
    time_control = (
        parse_pgn_time_control(headers["TimeControl"])
        if "TimeControl" in headers
        else ParsedTimeControl(raw=None, kind="missing", stages=())
    )
    annotated = _scan_mainline_clock_annotations(movetext)
    try:
        strict_san = tactical_pgn_mainline_san_tokens(
            movetext,
            game_number=game_number,
            header_result=headers["Result"].strip(),
        )
    except TacticalPgnError as exc:
        raise ClockEvidenceError(
            f"game {game_number}: clock-bearing mainline is invalid: {exc}"
        ) from exc
    if tuple(item.san for item in annotated) != strict_san or len(strict_san) != len(
        uci_game.moves
    ):
        raise ClockEvidenceError(
            f"game {game_number}: clock-bearing mainline differs from canonical replay"
        )
    positions = replay_uci_positions(uci_game.moves, match_id=uci_game.match_id)

    previous_clock: dict[str, int | None] = {"white": None, "black": None}
    previous_resolution: dict[str, int | None] = {"white": None, "black": None}
    side_move_counts = {"white": 0, "black": 0}
    output: list[MoveClockEvidence] = []
    for index, (annotation, uci) in enumerate(
        zip(annotated, uci_game.moves, strict=True), start=1
    ):
        mover = "white" if index % 2 else "black"
        side_move_counts[mover] += 1
        stage, stage_addition = _stage_for_move(
            time_control, side_move_counts[mover]
        )
        clock_value = clock_resolution = None
        if annotation.clock_text is not None:
            clock_value, clock_resolution = _parse_clock_text(
                annotation.clock_text, directive="clk"
            )
        explicit = explicit_resolution = None
        if annotation.elapsed_text is not None:
            explicit, explicit_resolution = _parse_clock_text(
                annotation.elapsed_text, directive="emt"
            )

        previous = previous_clock[mover]
        previous_source = "previous_observation"
        previous_precision = previous_resolution[mover]
        if side_move_counts[mover] == 1 and time_control.kind in {
            "staged",
            "hourglass",
        }:
            previous = time_control.stages[0].base_ms
            previous_precision = 1
            previous_source = "time_control_initial"
        elif previous is None:
            previous_source = "unavailable"

        derived = None
        derived_status = None
        if time_control.kind == "untimed":
            derived_status = "not_applicable_untimed"
        elif time_control.kind in {"unknown", "missing"}:
            derived_status = "missing_time_control"
        elif time_control.kind == "hourglass":
            derived_status = "unsupported_hourglass"
        elif stage is None:
            derived_status = "missing_time_control_stage"
        elif clock_value is None:
            derived_status = "missing_clock_annotation"
        elif previous is None:
            derived_status = "missing_prior_clock"
        else:
            assert stage is not None and clock_resolution is not None
            raw_elapsed = (
                previous + stage.increment_ms + stage_addition - clock_value
            )
            tolerance = max(clock_resolution, previous_precision or 1)
            if raw_elapsed < -tolerance:
                derived_status = "clock_increase_unreconciled"
            elif raw_elapsed < 0:
                derived = 0
                derived_status = "derived_clock_difference_rounded_zero"
            else:
                derived = raw_elapsed
                derived_status = "derived_clock_difference"

        if explicit is not None:
            elapsed = explicit
            elapsed_status = "observed_emt"
        else:
            elapsed = derived
            elapsed_status = derived_status
        assert elapsed_status is not None

        if explicit is None or clock_value is None:
            consistency = "not_applicable"
        elif derived is None:
            consistency = "not_comparable"
        else:
            tolerance = max(
                explicit_resolution or 1,
                clock_resolution or 1,
                previous_precision or 1,
            )
            consistency = (
                "consistent_within_resolution"
                if abs(explicit - derived) <= tolerance
                else "different_server_semantics"
            )
        pressure = (
            tuple(
                threshold
                for threshold in policy.pressure_thresholds_ms
                if previous is not None and previous <= threshold
            )
            if previous is not None
            else ()
        )
        output.append(
            MoveClockEvidence(
                source_game_id=uci_game.match_id,
                ply=index,
                move_number=(index + 1) // 2,
                mover=mover,
                uci=uci,
                san=annotation.san,
                phase=positions[index - 1].phase,
                phase_rule=positions[index - 1].phase_rule,
                time_control_stage=stage.stage_index if stage is not None else None,
                raw_clock_text=annotation.clock_text,
                clock_remaining_ms=clock_value,
                clock_resolution_ms=clock_resolution,
                raw_elapsed_text=annotation.elapsed_text,
                explicit_elapsed_ms=explicit,
                explicit_elapsed_resolution_ms=explicit_resolution,
                previous_clock_remaining_ms=previous,
                previous_clock_source=previous_source,
                increment_ms=stage.increment_ms if stage is not None else 0,
                stage_addition_ms=stage_addition,
                clock_derived_elapsed_ms=derived,
                elapsed_move_ms=elapsed,
                elapsed_status=elapsed_status,
                clock_consistency=consistency,
                pressure_thresholds_met_ms=pressure,
            )
        )
        previous_clock[mover] = clock_value
        previous_resolution[mover] = clock_resolution

    moves = tuple(output)
    return GameClockEvidence(
        source_game_id=uci_game.match_id,
        game_number=game_number,
        white_name=headers["White"].strip(),
        black_name=headers["Black"].strip(),
        time_control=time_control,
        moves=moves,
        player_summaries=tuple(
            _player_summary(moves, color=color, policy=policy)
            for color in ("white", "black")
        ),
    )


@dataclass(frozen=True, slots=True)
class ClockEvidenceBatch:
    source_id: str
    source_content_sha256: str
    source_byte_count: int
    response_game_count: int
    game_offset: int
    selected_game_count: int
    policy: ClockEvidencePolicy
    games: tuple[GameClockEvidence, ...]
    raw_source_content: bytes = field(repr=False, compare=False)
    _source_link_claims: tuple[TacticalPgnLinkClaim, ...] = field(
        repr=False,
        compare=False,
    )
    _source_game_header_claims: tuple[_ClockGameHeaderClaim, ...] = field(
        repr=False,
        compare=False,
    )
    parser_version: str = CLOCK_PGN_PARSER_VERSION
    contract_version: str = CLOCK_EVIDENCE_CONTRACT_VERSION

    def __post_init__(self) -> None:
        _portable_source_id(self.source_id)
        if not _SHA_RE.fullmatch(self.source_content_sha256):
            raise ClockEvidenceError("clock source SHA-256 is malformed")
        _strict_int(
            self.source_byte_count,
            "clock source byte count",
            1,
            MAX_CLOCK_SOURCE_BYTES,
        )
        _strict_int(
            self.response_game_count,
            "clock response game count",
            1,
            MAX_CLOCK_GAMES,
        )
        _strict_int(
            self.game_offset,
            "clock game offset",
            0,
            MAX_CLOCK_GAMES - 1,
        )
        _strict_int(
            self.selected_game_count,
            "clock selected game count",
            1,
            MAX_CLOCK_GAMES,
        )
        if self.game_offset + self.selected_game_count > self.response_game_count:
            raise ClockEvidenceError("selected clock games exceed the source response")
        if type(self.policy) is not ClockEvidencePolicy:
            raise ClockEvidenceError("clock batch policy is not typed")
        _revalidate(self.policy, "clock batch policy")
        if not isinstance(self.games, tuple) or len(
            self.games
        ) != self.selected_game_count or any(
            type(item) is not GameClockEvidence for item in self.games
        ):
            raise ClockEvidenceError("clock batch games are incomplete or duplicated")
        for item in self.games:
            _revalidate(item, "clock batch game")
        if tuple(item.game_number for item in self.games) != tuple(
            range(
                self.game_offset + 1,
                self.game_offset + self.selected_game_count + 1,
            )
        ) or len({item.source_game_id for item in self.games}) != len(self.games):
            raise ClockEvidenceError("clock batch games are incomplete or duplicated")
        if sum(len(item.moves) for item in self.games) > MAX_CLOCK_BATCH_PLIES:
            raise ClockEvidenceError("clock batch exceeds the total-ply bound")
        if not isinstance(self.raw_source_content, bytes):
            raise ClockEvidenceError("clock batch raw source must be exact bytes")
        if not isinstance(self._source_link_claims, tuple) or any(
            type(item) is not TacticalPgnLinkClaim
            for item in self._source_link_claims
        ):
            raise ClockEvidenceError("clock source link claims are not typed")
        if not isinstance(self._source_game_header_claims, tuple) or any(
            type(item) is not _ClockGameHeaderClaim
            for item in self._source_game_header_claims
        ):
            raise ClockEvidenceError("clock source game header claims are not typed")
        for item in self._source_game_header_claims:
            _revalidate(item, "clock source game header claim")
        if tuple(
            (item.game_number, item.source_game_id)
            for item in self._source_game_header_claims
        ) != tuple((item.game_number, item.source_game_id) for item in self.games):
            raise ClockEvidenceError(
                "clock source game header claims do not exactly cover selected games"
            )
        if self.parser_version != CLOCK_PGN_PARSER_VERSION:
            raise ClockEvidenceError("clock PGN parser version is unsupported")
        if self.contract_version != CLOCK_EVIDENCE_CONTRACT_VERSION:
            raise ClockEvidenceError("clock evidence contract version is unsupported")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "clock_semantics": "server_accounted_not_cognitive_time",
                "database_writes": 0,
                "engine_processes_started": 0,
                "official_source_origin_authenticated": False,
                "outcomes_used": False,
                "pressure_basis": "decision_start_clock",
                "source_network_requests": 0,
            },
            "contract_version": self.contract_version,
            "game_offset": self.game_offset,
            "games": [item._mapping() for item in self.games],
            "parser_version": self.parser_version,
            "policy": self.policy._mapping(),
            "response_game_count": self.response_game_count,
            "selected_game_count": self.selected_game_count,
            "source_byte_count": self.source_byte_count,
            "source_content_sha256": self.source_content_sha256,
            "source_id": self.source_id,
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            if len(self.raw_source_content) != self.source_byte_count or (
                hashlib.sha256(self.raw_source_content).hexdigest()
                != self.source_content_sha256
            ):
                raise ClockEvidenceError("retained clock source bytes changed")
            rebuilt = _build_clock_evidence_batch(
                self.raw_source_content,
                source_id=self.source_id,
                policy=self.policy,
                max_games=self.selected_game_count,
                game_offset=self.game_offset,
            )
            current = self._unchecked_content_mapping()
            if rebuilt._unchecked_content_mapping() != current:
                raise ClockEvidenceError(
                    "clock evidence differs from complete retained-source replay"
                )
            if rebuilt._source_link_claims != self._source_link_claims:
                raise ClockEvidenceError(
                    "clock link claims differ from complete retained-source replay"
                )
            if (
                rebuilt._source_game_header_claims
                != self._source_game_header_claims
            ):
                raise ClockEvidenceError(
                    "clock game header claims differ from complete retained-source replay"
                )
            return current
        except ClockEvidenceError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ClockEvidenceError("clock evidence object is structurally invalid") from None

    @property
    def batch_id(self) -> str:
        return semantic_id(
            CLOCK_EVIDENCE_CONTRACT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "batch_id": semantic_id(CLOCK_EVIDENCE_CONTRACT_VERSION, content),
            **content,
        }


def _build_clock_evidence_batch(
    raw_content: bytes,
    *,
    source_id: str,
    policy: ClockEvidencePolicy,
    max_games: int,
    game_offset: int,
) -> ClockEvidenceBatch:
    if not isinstance(raw_content, bytes) or not raw_content:
        raise ClockEvidenceError("clock PGN source must be non-empty exact bytes")
    if len(raw_content) > MAX_CLOCK_SOURCE_BYTES:
        raise ClockEvidenceError("clock PGN source exceeds the hard byte bound")
    _strict_int(max_games, "clock max_games", 1, MAX_CLOCK_GAMES)
    _strict_int(game_offset, "clock game_offset", 0, MAX_CLOCK_GAMES - 1)
    if type(policy) is not ClockEvidencePolicy:
        raise ClockEvidenceError("clock evidence policy is not typed")
    _revalidate(policy, "clock evidence policy")
    try:
        text = raw_content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ClockEvidenceError("clock PGN source must be UTF-8") from exc
    records = _clock_records(text)
    if game_offset >= len(records):
        raise ClockEvidenceError("clock game_offset is beyond the available games")
    try:
        tactical = parse_tactical_pgn(
            raw_content,
            source_id=source_id,
            resolved_path=f"clock-source:{hashlib.sha256(raw_content).hexdigest()}",
            max_games=max_games,
            game_offset=game_offset,
        )
    except TacticalPgnError as exc:
        raise ClockEvidenceError(f"clock PGN mainline is invalid: {exc}") from exc
    selected = records[game_offset : game_offset + max_games]
    if len(selected) != len(tactical.games):
        raise ClockEvidenceError("clock record selection differs from legal replay")
    if sum(len(item.moves) for item in tactical.games) > MAX_CLOCK_BATCH_PLIES:
        raise ClockEvidenceError("clock batch exceeds the total-ply bound")
    games = tuple(
        _build_game(
            game_number=game_offset + index,
            headers=headers,
            movetext=movetext,
            uci_game=uci_game,
            policy=policy,
        )
        for index, ((headers, movetext), uci_game) in enumerate(
            zip(selected, tactical.games, strict=True), start=1
        )
    )
    return ClockEvidenceBatch(
        source_id=source_id,
        source_content_sha256=hashlib.sha256(raw_content).hexdigest(),
        source_byte_count=len(raw_content),
        response_game_count=len(records),
        game_offset=game_offset,
        selected_game_count=len(games),
        policy=policy,
        games=games,
        raw_source_content=raw_content,
        _source_link_claims=tactical.link_claims,
        _source_game_header_claims=tuple(
            _ClockGameHeaderClaim(
                source_game_id=game.source_game_id,
                game_number=game.game_number,
                result=headers["Result"].strip(),
                termination=(
                    headers["Termination"].strip()
                    if headers.get("Termination", "").strip()
                    else None
                ),
            )
            for (headers, _), game in zip(selected, games, strict=True)
        ),
    )


def build_clock_evidence_batch(
    raw_content: bytes,
    *,
    source_id: str | None = None,
    policy: ClockEvidencePolicy = DEFAULT_CLOCK_EVIDENCE_POLICY,
    max_games: int = 20,
    game_offset: int = 0,
) -> ClockEvidenceBatch:
    """Replay bounded exact PGN bytes into canonical clock evidence."""

    if not isinstance(raw_content, bytes) or not raw_content:
        raise ClockEvidenceError("clock PGN source must be non-empty exact bytes")
    if len(raw_content) > MAX_CLOCK_SOURCE_BYTES:
        raise ClockEvidenceError("clock PGN source exceeds the hard byte bound")
    digest = hashlib.sha256(raw_content).hexdigest()
    resolved_source_id = (
        semantic_id("pgn-clock-source-v1", {"source_content_sha256": digest})
        if source_id is None
        else source_id
    )
    _portable_source_id(resolved_source_id)
    return _build_clock_evidence_batch(
        raw_content,
        source_id=resolved_source_id,
        policy=policy,
        max_games=max_games,
        game_offset=game_offset,
    )


def load_clock_evidence_batch(
    path: Path,
    *,
    source_id: str | None = None,
    policy: ClockEvidencePolicy = DEFAULT_CLOCK_EVIDENCE_POLICY,
    max_games: int = 20,
    game_offset: int = 0,
) -> ClockEvidenceBatch:
    """Read one direct regular PGN without retaining its local path."""

    if not isinstance(path, Path):
        raise ClockEvidenceError("clock PGN path must be a Path")
    if not hasattr(os, "O_NOFOLLOW"):
        raise ClockEvidenceError("platform cannot guarantee direct PGN reads")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise ClockEvidenceError(f"clock PGN path is not a direct readable file: {path}") from None
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or not (
            1 <= metadata.st_size <= MAX_CLOCK_SOURCE_BYTES
        ):
            raise ClockEvidenceError("clock PGN must be a bounded regular file")
        chunks: list[bytes] = []
        remaining = metadata.st_size
        while remaining:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                raise ClockEvidenceError("clock PGN changed during its direct read")
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(descriptor, 1):
            raise ClockEvidenceError("clock PGN grew during its direct read")
        raw_content = b"".join(chunks)
    finally:
        os.close(descriptor)
    return build_clock_evidence_batch(
        raw_content,
        source_id=source_id,
        policy=policy,
        max_games=max_games,
        game_offset=game_offset,
    )


def render_clock_evidence_batch(
    batch: ClockEvidenceBatch,
    *,
    maximum_bytes: int = MAX_CLOCK_OUTPUT_BYTES,
) -> bytes:
    if type(batch) is not ClockEvidenceBatch:
        raise ClockEvidenceError("clock render requires ClockEvidenceBatch")
    _strict_int(maximum_bytes, "clock render maximum bytes", 1, MAX_CLOCK_OUTPUT_BYTES)
    raw = (canonical_json(batch.to_mapping()) + "\n").encode("utf-8")
    if len(raw) > maximum_bytes:
        raise ClockEvidenceError("clock evidence render exceeds the output byte bound")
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
                raise ClockEvidenceError("clock evidence JSON exceeds the nesting bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise ClockEvidenceError("clock evidence bytes are not valid JSON")
    if depth != 0 or in_string:
        raise ClockEvidenceError("clock evidence bytes are not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ClockEvidenceError(f"clock evidence JSON duplicates key: {key}")
        output[key] = value
    return output


def validate_clock_evidence_bytes(
    raw: bytes,
    *,
    source_raw_content: bytes,
) -> ClockEvidenceBatch:
    """Validate canonical bytes by fully replaying the separately retained PGN."""

    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_CLOCK_OUTPUT_BYTES:
        raise ClockEvidenceError("clock evidence bytes are missing or excessive")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ClockEvidenceError("clock evidence bytes must be UTF-8") from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(text, object_pairs_hook=_unique_object)
    except ClockEvidenceError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise ClockEvidenceError("clock evidence bytes are not valid bounded JSON") from None
    if not isinstance(payload, dict):
        raise ClockEvidenceError("clock evidence root must be an object")
    policy_value = payload.get("policy")
    if not isinstance(policy_value, dict):
        raise ClockEvidenceError("clock evidence policy mapping is missing")
    thresholds = policy_value.get("pressure_thresholds_ms")
    if not isinstance(thresholds, list):
        raise ClockEvidenceError("clock evidence pressure thresholds are missing")
    try:
        policy = ClockEvidencePolicy(
            pressure_thresholds_ms=tuple(thresholds),
            longest_move_count=policy_value.get("longest_move_count"),
            contract_version=policy_value.get("contract_version"),
            policy_version=policy_value.get("policy_version"),
        )
        source_id = payload["source_id"]
        game_offset = payload["game_offset"]
        selected_game_count = payload["selected_game_count"]
        if not isinstance(source_id, str):
            raise ClockEvidenceError("clock evidence source ID must be text")
        rebuilt = build_clock_evidence_batch(
            source_raw_content,
            source_id=source_id,
            policy=policy,
            max_games=selected_game_count,
            game_offset=game_offset,
        )
    except ClockEvidenceError:
        raise
    except (KeyError, TypeError, ValueError):
        raise ClockEvidenceError("clock evidence mapping is structurally invalid") from None
    expected = render_clock_evidence_batch(rebuilt)
    if raw != expected:
        raise ClockEvidenceError(
            "clock evidence bytes differ from canonical retained-source replay"
        )
    return rebuilt


__all__ = [
    "CLOCK_EVIDENCE_CONTRACT_VERSION",
    "CLOCK_EVIDENCE_POLICY_VERSION",
    "CLOCK_PGN_PARSER_VERSION",
    "DEFAULT_CLOCK_EVIDENCE_POLICY",
    "MAX_CLOCK_GAMES",
    "MAX_CLOCK_BATCH_PLIES",
    "MAX_CLOCK_OUTPUT_BYTES",
    "MAX_CLOCK_PLIES",
    "MAX_CLOCK_SOURCE_BYTES",
    "ClockEvidenceBatch",
    "ClockEvidenceError",
    "ClockEvidencePolicy",
    "GameClockEvidence",
    "MoveClockEvidence",
    "ParsedTimeControl",
    "PlayerClockSummary",
    "TimeControlStage",
    "build_clock_evidence_batch",
    "load_clock_evidence_batch",
    "parse_pgn_time_control",
    "render_clock_evidence_batch",
    "validate_clock_evidence_bytes",
]
