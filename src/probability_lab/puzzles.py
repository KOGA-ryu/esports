"""Versioned, engine-agnostic puzzle and solve-attempt interchange records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType
from typing import Any, BinaryIO, Iterable, Iterator, Mapping, TextIO
from urllib.parse import urlsplit

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import (
    DomainValidationError,
    parse_utc_text,
    require_nonempty,
    require_utc,
    utc_text,
)


PUZZLE_SCHEMA = "esports-probability-lab/puzzle-candidate/v1"
ATTEMPT_SCHEMA = "esports-probability-lab/puzzle-attempt/v1"
PUZZLE_RECORD_TYPE = "puzzle_candidate"
ATTEMPT_RECORD_TYPE = "puzzle_attempt"
MAX_JSONL_LINE_BYTES = 1024 * 1024
MAX_JSONL_TOTAL_BYTES = 64 * 1024 * 1024
MAX_JSONL_RECORDS = 100_000
_TEXT_READ_CHARS = 64 * 1024

_SHA256 = re.compile(r"[0-9a-f]{64}")
_UCI_MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?")
_FEATURE_KEY = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_FORBIDDEN_DIFFICULTY_LABELS = {
    "difficulty",
    "human_difficulty",
    "human_rating",
    "rating",
    "solve_probability",
}
class PuzzleStatus(str, Enum):
    CANDIDATE = "candidate"
    ENGINE_VALIDATED = "engine_validated"


class AttemptOutcome(str, Enum):
    SOLVED = "solved"
    FAILED = "failed"


def _strict_keys(
    value: Mapping[str, Any],
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    field_name: str,
) -> None:
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing:
        raise DomainValidationError(
            f"{field_name} is missing fields: {', '.join(sorted(missing))}"
        )
    if extra:
        raise DomainValidationError(
            f"{field_name} has unsupported fields: {', '.join(sorted(extra))}"
        )


def _mapping(value: object, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DomainValidationError(f"{field_name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise DomainValidationError(f"{field_name} keys must be strings")
    return value


def _string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise DomainValidationError(f"{field_name} must be a string")
    return require_nonempty(value, field_name)


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _string(value, field_name)


def _integer(value: object, field_name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DomainValidationError(
            f"{field_name} must be an integer greater than or equal to {minimum}"
        )
    return value


def _sha256(value: object, field_name: str) -> str:
    clean = _string(value, field_name).lower()
    if _SHA256.fullmatch(clean) is None:
        raise DomainValidationError(f"{field_name} must be a lowercase SHA-256 digest")
    return clean


def _freeze_text_mapping(
    value: Mapping[str, str], field_name: str
) -> Mapping[str, str]:
    frozen: dict[str, str] = {}
    for key, item in value.items():
        clean_key = require_nonempty(key, f"{field_name} key")
        if not isinstance(item, str):
            raise DomainValidationError(f"{field_name}[{clean_key!r}] must be a string")
        frozen[clean_key] = item
    return MappingProxyType(dict(sorted(frozen.items())))


def _text_mapping_from_json(value: object, field_name: str) -> Mapping[str, str]:
    raw = _mapping(value, field_name)
    return _freeze_text_mapping(raw, field_name)  # type: ignore[arg-type]


def _normalized_fen(value: str) -> tuple[str, str]:
    fen = " ".join(require_nonempty(value, "fen").split())
    fields = fen.split(" ")
    if len(fields) != 6:
        raise DomainValidationError("fen must contain exactly six fields")
    rows = fields[0].split("/")
    if len(rows) != 8:
        raise DomainValidationError("fen board must contain eight ranks")
    for row in rows:
        squares = 0
        previous_was_digit = False
        for symbol in row:
            if symbol.isdigit():
                if previous_was_digit or symbol not in "12345678":
                    raise DomainValidationError("fen contains an invalid empty-square run")
                squares += int(symbol)
                previous_was_digit = True
            elif symbol in "prnbqkPRNBQK":
                squares += 1
                previous_was_digit = False
            else:
                raise DomainValidationError("fen contains an invalid piece symbol")
        if squares != 8:
            raise DomainValidationError("each fen rank must describe eight squares")
    if fields[1] not in {"w", "b"}:
        raise DomainValidationError("fen active color must be w or b")
    if fields[2] != "-" and (
        any(symbol not in "KQkq" for symbol in fields[2])
        or len(set(fields[2])) != len(fields[2])
    ):
        raise DomainValidationError("fen castling rights are invalid")
    if fields[3] != "-" and re.fullmatch(r"[a-h][36]", fields[3]) is None:
        raise DomainValidationError("fen en-passant square is invalid")
    try:
        halfmove = int(fields[4])
        fullmove = int(fields[5])
    except ValueError as exc:
        raise DomainValidationError("fen move counters must be integers") from exc
    if halfmove < 0 or fullmove < 1:
        raise DomainValidationError("fen move counters are outside their valid range")
    if fields[2] != "-":
        fields[2] = "".join(symbol for symbol in "KQkq" if symbol in fields[2])
    fields[4] = str(halfmove)
    fields[5] = str(fullmove)
    fen = " ".join(fields)
    return fen, "white" if fields[1] == "w" else "black"


def _uci_line(value: Iterable[str], field_name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise DomainValidationError(f"{field_name} must be an array of UCI moves")
    moves: list[str] = []
    for index, move in enumerate(value):
        clean = _string(move, f"{field_name}[{index}]").lower()
        if _UCI_MOVE.fullmatch(clean) is None or clean[:2] == clean[2:4]:
            raise DomainValidationError(f"{field_name}[{index}] is not a valid UCI move")
        moves.append(clean)
    if not moves:
        raise DomainValidationError(f"{field_name} cannot be empty")
    return tuple(moves)


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    evidence_type: str
    reference_id: str
    details: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evidence_type",
            require_nonempty(self.evidence_type, "evidence_type"),
        )
        object.__setattr__(
            self,
            "reference_id",
            require_nonempty(self.reference_id, "reference_id"),
        )
        object.__setattr__(
            self,
            "details",
            _freeze_text_mapping(self.details, "evidence details"),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "details": dict(self.details),
            "evidence_type": self.evidence_type,
            "reference_id": self.reference_id,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> EvidenceReference:
        _strict_keys(
            value,
            required=frozenset({"details", "evidence_type", "reference_id"}),
            field_name="evidence reference",
        )
        return cls(
            evidence_type=_string(value["evidence_type"], "evidence_type"),
            reference_id=_string(value["reference_id"], "reference_id"),
            details=_text_mapping_from_json(value["details"], "evidence details"),
        )


def _evidence_tuple(
    value: Iterable[EvidenceReference], field_name: str
) -> tuple[EvidenceReference, ...]:
    if isinstance(value, (str, bytes)):
        raise DomainValidationError(f"{field_name} must be an array")
    items = tuple(value)
    if any(not isinstance(item, EvidenceReference) for item in items):
        raise DomainValidationError(f"{field_name} must contain evidence references")
    by_json = {canonical_json(item.to_mapping()): item for item in items}
    return tuple(by_json[key] for key in sorted(by_json))


def _evidence_from_json(value: object, field_name: str) -> tuple[EvidenceReference, ...]:
    if not isinstance(value, list):
        raise DomainValidationError(f"{field_name} must be an array")
    return _evidence_tuple(
        (EvidenceReference.from_mapping(_mapping(item, field_name)) for item in value),
        field_name,
    )


@dataclass(frozen=True, slots=True)
class SourceGameProvenance:
    provider: str
    game_id: str
    source_ply: int
    acquisition_id: str
    acquisition_sha256: str
    acquired_at_utc: datetime
    game_played_at_utc: datetime | None = None
    source_url: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", require_nonempty(self.provider, "provider"))
        object.__setattr__(self, "game_id", require_nonempty(self.game_id, "game_id"))
        _integer(self.source_ply, "source_ply")
        object.__setattr__(
            self,
            "acquisition_id",
            require_nonempty(self.acquisition_id, "acquisition_id"),
        )
        object.__setattr__(
            self,
            "acquisition_sha256",
            _sha256(self.acquisition_sha256, "acquisition_sha256"),
        )
        require_utc(self.acquired_at_utc, "acquired_at_utc")
        if self.game_played_at_utc is not None:
            require_utc(self.game_played_at_utc, "game_played_at_utc")
        if self.source_url is not None:
            clean_url = require_nonempty(self.source_url, "source_url")
            parts = urlsplit(clean_url)
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise DomainValidationError("source_url must be an absolute HTTP(S) URL")
            if (
                parts.username is not None
                or parts.password is not None
                or "?" in clean_url
                or "#" in clean_url
            ):
                raise DomainValidationError(
                    "source_url must be query-free and cannot contain user "
                    "information or a fragment"
                )
            object.__setattr__(self, "source_url", clean_url)
        object.__setattr__(
            self,
            "metadata",
            _freeze_text_mapping(self.metadata, "source metadata"),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "acquired_at_utc": utc_text(self.acquired_at_utc),
            "acquisition_id": self.acquisition_id,
            "acquisition_sha256": self.acquisition_sha256,
            "game_id": self.game_id,
            "game_played_at_utc": (
                utc_text(self.game_played_at_utc)
                if self.game_played_at_utc is not None
                else None
            ),
            "metadata": dict(self.metadata),
            "provider": self.provider,
            "source_ply": self.source_ply,
            "source_url": self.source_url,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SourceGameProvenance:
        _strict_keys(
            value,
            required=frozenset(
                {
                    "acquired_at_utc",
                    "acquisition_id",
                    "acquisition_sha256",
                    "game_id",
                    "game_played_at_utc",
                    "metadata",
                    "provider",
                    "source_ply",
                    "source_url",
                }
            ),
            field_name="source_game",
        )
        played = value["game_played_at_utc"]
        return cls(
            provider=_string(value["provider"], "source_game.provider"),
            game_id=_string(value["game_id"], "source_game.game_id"),
            source_ply=_integer(value["source_ply"], "source_game.source_ply"),
            acquisition_id=_string(
                value["acquisition_id"], "source_game.acquisition_id"
            ),
            acquisition_sha256=_sha256(
                value["acquisition_sha256"], "source_game.acquisition_sha256"
            ),
            acquired_at_utc=parse_utc_text(
                _string(value["acquired_at_utc"], "source_game.acquired_at_utc"),
                "source_game.acquired_at_utc",
            ),
            game_played_at_utc=(
                parse_utc_text(
                    _string(played, "source_game.game_played_at_utc"),
                    "source_game.game_played_at_utc",
                )
                if played is not None
                else None
            ),
            source_url=_optional_string(value["source_url"], "source_game.source_url"),
            metadata=_text_mapping_from_json(
                value["metadata"], "source_game.metadata"
            ),
        )


@dataclass(frozen=True, slots=True)
class EngineEvidence:
    run_id: str
    engine_name: str
    engine_binary_sha256: str
    adapter_version: str
    source_position_index: int
    analysis_parameters: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("run_id", "engine_name", "adapter_version"):
            object.__setattr__(
                self, field_name, require_nonempty(getattr(self, field_name), field_name)
            )
        object.__setattr__(
            self,
            "engine_binary_sha256",
            _sha256(self.engine_binary_sha256, "engine_binary_sha256"),
        )
        _integer(self.source_position_index, "source_position_index")
        object.__setattr__(
            self,
            "analysis_parameters",
            _freeze_text_mapping(self.analysis_parameters, "analysis_parameters"),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "adapter_version": self.adapter_version,
            "analysis_parameters": dict(self.analysis_parameters),
            "engine_binary_sha256": self.engine_binary_sha256,
            "engine_name": self.engine_name,
            "run_id": self.run_id,
            "source_position_index": self.source_position_index,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> EngineEvidence:
        _strict_keys(
            value,
            required=frozenset(
                {
                    "adapter_version",
                    "analysis_parameters",
                    "engine_binary_sha256",
                    "engine_name",
                    "run_id",
                    "source_position_index",
                }
            ),
            field_name="engine_evidence",
        )
        return cls(
            run_id=_string(value["run_id"], "engine_evidence.run_id"),
            engine_name=_string(value["engine_name"], "engine_evidence.engine_name"),
            engine_binary_sha256=_sha256(
                value["engine_binary_sha256"], "engine_evidence.engine_binary_sha256"
            ),
            adapter_version=_string(
                value["adapter_version"], "engine_evidence.adapter_version"
            ),
            source_position_index=_integer(
                value["source_position_index"],
                "engine_evidence.source_position_index",
            ),
            analysis_parameters=_text_mapping_from_json(
                value["analysis_parameters"], "engine_evidence.analysis_parameters"
            ),
        )


def _difficulty_features(
    value: Mapping[str, float], solution_plies: int
) -> Mapping[str, float]:
    features: dict[str, float] = {}
    for key, raw in value.items():
        clean_key = require_nonempty(key, "difficulty feature key")
        if _FEATURE_KEY.fullmatch(clean_key) is None:
            raise DomainValidationError(
                f"difficulty feature key {clean_key!r} is not portable"
            )
        if clean_key in _FORBIDDEN_DIFFICULTY_LABELS:
            raise DomainValidationError(
                f"{clean_key} is a human label, not an observed difficulty feature"
            )
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise DomainValidationError(
                f"difficulty_features[{clean_key!r}] must be a JSON number"
            )
        try:
            number = float(raw)
        except (OverflowError, TypeError, ValueError) as exc:
            raise DomainValidationError(
                f"difficulty_features[{clean_key!r}] must be a finite JSON number"
            ) from exc
        if not math.isfinite(number):
            raise DomainValidationError(
                f"difficulty_features[{clean_key!r}] must be finite"
            )
        features[clean_key] = number
    if "solution_plies" not in features:
        raise DomainValidationError("difficulty_features must include solution_plies")
    if features["solution_plies"] != solution_plies:
        raise DomainValidationError(
            "difficulty_features.solution_plies must equal the solution line length"
        )
    return MappingProxyType(dict(sorted(features.items())))


@dataclass(frozen=True, slots=True)
class PuzzleCandidate:
    status: PuzzleStatus
    source_game: SourceGameProvenance
    fen: str
    side_to_move: str
    solution_uci: tuple[str, ...]
    themes: tuple[str, ...]
    theme_evidence: Mapping[str, tuple[EvidenceReference, ...]]
    engine_evidence: EngineEvidence | None
    validation_evidence: tuple[EvidenceReference, ...]
    difficulty_features: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.status, PuzzleStatus):
            raise DomainValidationError("status must be a PuzzleStatus")
        if not isinstance(self.source_game, SourceGameProvenance):
            raise DomainValidationError("source_game must be SourceGameProvenance")
        fen, active_side = _normalized_fen(self.fen)
        object.__setattr__(self, "fen", fen)
        side = require_nonempty(self.side_to_move, "side_to_move").lower()
        if side not in {"white", "black"}:
            raise DomainValidationError("side_to_move must be white or black")
        if side != active_side:
            raise DomainValidationError("side_to_move disagrees with the FEN active color")
        object.__setattr__(self, "side_to_move", side)
        solution = _uci_line(self.solution_uci, "solution_uci")
        object.__setattr__(self, "solution_uci", solution)

        normalized_themes = tuple(
            sorted({require_nonempty(theme, "theme") for theme in self.themes})
        )
        object.__setattr__(self, "themes", normalized_themes)
        evidence: dict[str, tuple[EvidenceReference, ...]] = {}
        for theme, references in self.theme_evidence.items():
            clean_theme = require_nonempty(theme, "theme_evidence key")
            if clean_theme not in normalized_themes:
                raise DomainValidationError(
                    "theme_evidence keys must also appear in the themes array"
                )
            evidence[clean_theme] = _evidence_tuple(
                references, f"theme_evidence[{clean_theme!r}]"
            )
        object.__setattr__(
            self, "theme_evidence", MappingProxyType(dict(sorted(evidence.items())))
        )
        if self.engine_evidence is not None and not isinstance(
            self.engine_evidence, EngineEvidence
        ):
            raise DomainValidationError("engine_evidence must be EngineEvidence or null")
        validation = _evidence_tuple(self.validation_evidence, "validation_evidence")
        object.__setattr__(self, "validation_evidence", validation)
        if self.status is PuzzleStatus.CANDIDATE and validation:
            raise DomainValidationError(
                "candidate records cannot claim validation evidence"
            )
        if self.status is PuzzleStatus.ENGINE_VALIDATED:
            if self.engine_evidence is None:
                raise DomainValidationError(
                    "engine_validated records require engine_evidence"
                )
            if not validation:
                raise DomainValidationError(
                    "engine_validated records require validation_evidence"
                )
        object.__setattr__(
            self,
            "difficulty_features",
            _difficulty_features(self.difficulty_features, len(solution)),
        )

    @property
    def puzzle_id(self) -> str:
        # The fullmove counter affects PGN display numbering, not the legal
        # position or solution. The halfmove clock remains because it affects
        # whether a fifty-move draw can be claimed.
        identity_fen = " ".join(self.fen.split(" ")[:5])
        return semantic_id(
            "puzzle-v1",
            {"fen_without_fullmove": identity_fen, "solution_uci": list(self.solution_uci)},
        )

    @property
    def record_id(self) -> str:
        content = self._content_mapping()
        return semantic_id("puzzle-record-v1", content)

    def _content_mapping(self) -> dict[str, object]:
        return {
            "difficulty_features": dict(self.difficulty_features),
            "engine_evidence": (
                self.engine_evidence.to_mapping()
                if self.engine_evidence is not None
                else None
            ),
            "fen": self.fen,
            "puzzle_id": self.puzzle_id,
            "side_to_move": self.side_to_move,
            "solution_uci": list(self.solution_uci),
            "source_game": self.source_game.to_mapping(),
            "status": self.status.value,
            "theme_evidence": {
                theme: [reference.to_mapping() for reference in references]
                for theme, references in self.theme_evidence.items()
            },
            "themes": list(self.themes),
            "validation_evidence": [
                reference.to_mapping() for reference in self.validation_evidence
            ],
        }

    def to_mapping(self) -> dict[str, object]:
        return {
            **self._content_mapping(),
            "record_id": self.record_id,
            "record_type": PUZZLE_RECORD_TYPE,
            "schema": PUZZLE_SCHEMA,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PuzzleCandidate:
        required = frozenset(
            {
                "difficulty_features",
                "engine_evidence",
                "fen",
                "puzzle_id",
                "record_id",
                "record_type",
                "schema",
                "side_to_move",
                "solution_uci",
                "source_game",
                "status",
                "theme_evidence",
                "themes",
                "validation_evidence",
            }
        )
        _strict_keys(value, required=required, field_name="puzzle record")
        if value["schema"] != PUZZLE_SCHEMA:
            raise DomainValidationError("unsupported puzzle schema")
        if value["record_type"] != PUZZLE_RECORD_TYPE:
            raise DomainValidationError("record_type is not puzzle_candidate")
        try:
            status = PuzzleStatus(value["status"])
        except (TypeError, ValueError) as exc:
            raise DomainValidationError("unsupported puzzle status") from exc
        solution_raw = value["solution_uci"]
        themes_raw = value["themes"]
        validation_raw = value["validation_evidence"]
        if not isinstance(solution_raw, list) or not isinstance(themes_raw, list):
            raise DomainValidationError("solution_uci and themes must be arrays")
        if not isinstance(validation_raw, list):
            raise DomainValidationError("validation_evidence must be an array")
        raw_theme_evidence = _mapping(value["theme_evidence"], "theme_evidence")
        theme_evidence = {
            theme: _evidence_from_json(references, f"theme_evidence[{theme!r}]")
            for theme, references in raw_theme_evidence.items()
        }
        engine_raw = value["engine_evidence"]
        candidate = cls(
            status=status,
            source_game=SourceGameProvenance.from_mapping(
                _mapping(value["source_game"], "source_game")
            ),
            fen=_string(value["fen"], "fen"),
            side_to_move=_string(value["side_to_move"], "side_to_move"),
            solution_uci=tuple(solution_raw),
            themes=tuple(themes_raw),
            theme_evidence=theme_evidence,
            engine_evidence=(
                EngineEvidence.from_mapping(
                    _mapping(engine_raw, "engine_evidence")
                )
                if engine_raw is not None
                else None
            ),
            validation_evidence=_evidence_from_json(
                validation_raw, "validation_evidence"
            ),
            difficulty_features=_mapping(
                value["difficulty_features"], "difficulty_features"
            ),  # type: ignore[arg-type]
        )
        if value["puzzle_id"] != candidate.puzzle_id:
            raise DomainValidationError("puzzle_id does not match the canonical position")
        if value["record_id"] != candidate.record_id:
            raise DomainValidationError("record_id does not match the record content")
        return candidate


@dataclass(frozen=True, slots=True)
class PuzzleAttempt:
    puzzle_id: str
    puzzle_record_id: str
    solver_id: str
    session_id: str
    started_at_utc: datetime
    observed_at_utc: datetime
    outcome: AttemptOutcome
    duration_milliseconds: int | None = None
    wrong_move_count: int = 0
    hints_used: int = 0
    solution_revealed: bool = False
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in (
            "puzzle_id",
            "puzzle_record_id",
            "solver_id",
            "session_id",
        ):
            object.__setattr__(
                self, field_name, require_nonempty(getattr(self, field_name), field_name)
            )
        require_utc(self.started_at_utc, "started_at_utc")
        require_utc(self.observed_at_utc, "observed_at_utc")
        if self.observed_at_utc < self.started_at_utc:
            raise DomainValidationError("attempt outcome cannot precede its start")
        if not isinstance(self.outcome, AttemptOutcome):
            raise DomainValidationError("outcome must be AttemptOutcome")
        if self.duration_milliseconds is not None:
            _integer(
                self.duration_milliseconds,
                "duration_milliseconds",
                minimum=1,
            )
        _integer(self.wrong_move_count, "wrong_move_count")
        _integer(self.hints_used, "hints_used")
        if not isinstance(self.solution_revealed, bool):
            raise DomainValidationError("solution_revealed must be boolean")
        if self.solution_revealed and self.outcome is AttemptOutcome.SOLVED:
            raise DomainValidationError(
                "a revealed solution cannot be labelled as an unaided solve"
            )
        object.__setattr__(
            self, "metadata", _freeze_text_mapping(self.metadata, "attempt metadata")
        )

    @property
    def logical_attempt_id(self) -> str:
        return semantic_id(
            "puzzle-attempt-logical-v1",
            {
                "puzzle_id": self.puzzle_id,
                "session_id": self.session_id,
                "solver_id": self.solver_id,
                "started_at_utc": utc_text(self.started_at_utc),
            },
        )

    @property
    def attempt_id(self) -> str:
        return semantic_id("puzzle-attempt-v1", self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "duration_milliseconds": self.duration_milliseconds,
            "hints_used": self.hints_used,
            "logical_attempt_id": self.logical_attempt_id,
            "metadata": dict(self.metadata),
            "observed_at_utc": utc_text(self.observed_at_utc),
            "outcome": self.outcome.value,
            "puzzle_id": self.puzzle_id,
            "puzzle_record_id": self.puzzle_record_id,
            "session_id": self.session_id,
            "solution_revealed": self.solution_revealed,
            "solver_id": self.solver_id,
            "started_at_utc": utc_text(self.started_at_utc),
            "wrong_move_count": self.wrong_move_count,
        }

    def to_mapping(self) -> dict[str, object]:
        return {
            **self._content_mapping(),
            "attempt_id": self.attempt_id,
            "record_type": ATTEMPT_RECORD_TYPE,
            "schema": ATTEMPT_SCHEMA,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PuzzleAttempt:
        required = frozenset(
            {
                "attempt_id",
                "duration_milliseconds",
                "hints_used",
                "logical_attempt_id",
                "metadata",
                "observed_at_utc",
                "outcome",
                "puzzle_id",
                "puzzle_record_id",
                "record_type",
                "schema",
                "session_id",
                "solution_revealed",
                "solver_id",
                "started_at_utc",
                "wrong_move_count",
            }
        )
        _strict_keys(value, required=required, field_name="attempt record")
        if value["schema"] != ATTEMPT_SCHEMA:
            raise DomainValidationError("unsupported attempt schema")
        if value["record_type"] != ATTEMPT_RECORD_TYPE:
            raise DomainValidationError("record_type is not puzzle_attempt")
        try:
            outcome = AttemptOutcome(value["outcome"])
        except (TypeError, ValueError) as exc:
            raise DomainValidationError("unsupported attempt outcome") from exc
        duration = value["duration_milliseconds"]
        if duration is not None:
            duration = _integer(duration, "duration_milliseconds", minimum=1)
        if not isinstance(value["solution_revealed"], bool):
            raise DomainValidationError("solution_revealed must be boolean")
        attempt = cls(
            puzzle_id=_string(value["puzzle_id"], "puzzle_id"),
            puzzle_record_id=_string(
                value["puzzle_record_id"], "puzzle_record_id"
            ),
            solver_id=_string(value["solver_id"], "solver_id"),
            session_id=_string(value["session_id"], "session_id"),
            started_at_utc=parse_utc_text(
                _string(value["started_at_utc"], "started_at_utc"),
                "started_at_utc",
            ),
            observed_at_utc=parse_utc_text(
                _string(value["observed_at_utc"], "observed_at_utc"),
                "observed_at_utc",
            ),
            outcome=outcome,
            duration_milliseconds=duration,
            wrong_move_count=_integer(value["wrong_move_count"], "wrong_move_count"),
            hints_used=_integer(value["hints_used"], "hints_used"),
            solution_revealed=value["solution_revealed"],
            metadata=_text_mapping_from_json(value["metadata"], "attempt metadata"),
        )
        if value["logical_attempt_id"] != attempt.logical_attempt_id:
            raise DomainValidationError(
                "logical_attempt_id does not match solver/session/puzzle/start"
            )
        if value["attempt_id"] != attempt.attempt_id:
            raise DomainValidationError("attempt_id does not match the record content")
        return attempt


class _DuplicateJsonKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateJsonKeyError(key)
        value[key] = item
    return value


def _json_object(line: str, field_name: str) -> Mapping[str, Any]:
    try:
        value = json.loads(
            line,
            object_pairs_hook=_unique_json_object,
            parse_constant=lambda constant: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {constant}")
            ),
        )
    except _DuplicateJsonKeyError as exc:
        raise DomainValidationError(
            f"{field_name} contains duplicate JSON key {exc.key!r}"
        ) from exc
    except RecursionError as exc:
        raise DomainValidationError(
            f"{field_name} exceeds the safe JSON nesting depth"
        ) from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise DomainValidationError(f"{field_name} is not strict JSON") from exc
    return _mapping(value, field_name)


def _bounded_text_lines(stream: TextIO) -> Iterator[str]:
    pending = ""
    line_number = 1
    total_bytes = 0
    while True:
        chunk = stream.read(_TEXT_READ_CHARS)
        if not isinstance(chunk, str):
            raise DomainValidationError("JSONL text stream must return strings")
        if len(chunk) > _TEXT_READ_CHARS:
            raise DomainValidationError("JSONL text stream ignored its bounded read")
        if not chunk:
            if pending:
                if len(pending.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
                    raise DomainValidationError(
                        f"JSONL line {line_number} is too large"
                    )
                yield pending
            return
        try:
            chunk_bytes = len(chunk.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise DomainValidationError("JSONL text stream is not valid UTF-8") from exc
        total_bytes += chunk_bytes
        if total_bytes > MAX_JSONL_TOTAL_BYTES:
            raise DomainValidationError("JSONL aggregate byte limit exceeded")
        pending += chunk
        while True:
            newline = pending.find("\n")
            if newline < 0:
                break
            raw_line = pending[: newline + 1]
            pending = pending[newline + 1 :]
            if len(raw_line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
                raise DomainValidationError(f"JSONL line {line_number} is too large")
            yield raw_line
            line_number += 1
        if len(pending.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
            raise DomainValidationError(f"JSONL line {line_number} is too large")


def _bounded_binary_lines(stream: BinaryIO) -> Iterator[str]:
    line_number = 1
    total_bytes = 0
    while True:
        raw_line = stream.readline(MAX_JSONL_LINE_BYTES + 1)
        if not raw_line:
            return
        if len(raw_line) > MAX_JSONL_LINE_BYTES:
            raise DomainValidationError(f"JSONL line {line_number} is too large")
        total_bytes += len(raw_line)
        if total_bytes > MAX_JSONL_TOTAL_BYTES:
            raise DomainValidationError("JSONL aggregate byte limit exceeded")
        try:
            yield raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DomainValidationError(
                f"JSONL line {line_number} is not valid UTF-8"
            ) from exc
        line_number += 1


def unique_attempt_records(
    attempts: Iterable[PuzzleAttempt],
) -> tuple[PuzzleAttempt, ...]:
    """Deduplicate exact attempts and reject revisions of one logical attempt."""

    logical: dict[str, PuzzleAttempt] = {}
    for attempt in attempts:
        if not isinstance(attempt, PuzzleAttempt):
            raise DomainValidationError("attempts must be PuzzleAttempt values")
        existing = logical.get(attempt.logical_attempt_id)
        if existing is not None:
            if existing.attempt_id != attempt.attempt_id:
                raise DomainValidationError(
                    "conflicting records for one logical puzzle attempt"
                )
            if existing.to_mapping() != attempt.to_mapping():
                raise DomainValidationError("conflicting puzzle attempt identity")
            continue
        logical[attempt.logical_attempt_id] = attempt
    return tuple(sorted(logical.values(), key=lambda item: item.attempt_id))


def _load_jsonl_lines(
    lines: Iterable[str],
    *,
    expected_type: str,
    parser: Any,
) -> tuple[Any, ...]:
    records: list[Any] = []
    identities: set[str] = set()
    for line_number, raw_line in enumerate(lines, start=1):
        if line_number > MAX_JSONL_RECORDS:
            raise DomainValidationError("JSONL record limit exceeded")
        line = raw_line.strip()
        if not line:
            continue
        value = _json_object(line, f"JSONL line {line_number}")
        if value.get("record_type") != expected_type:
            raise DomainValidationError(
                f"JSONL line {line_number} has the wrong record_type"
            )
        record = parser(value)
        identity = record.record_id if expected_type == PUZZLE_RECORD_TYPE else record.attempt_id
        if identity not in identities:
            identities.add(identity)
            records.append(record)
    if expected_type == ATTEMPT_RECORD_TYPE:
        return unique_attempt_records(records)
    return tuple(records)


def _load_jsonl(
    stream: TextIO,
    *,
    expected_type: str,
    parser: Any,
) -> tuple[Any, ...]:
    return _load_jsonl_lines(
        _bounded_text_lines(stream), expected_type=expected_type, parser=parser
    )


def _load_binary_jsonl(
    stream: BinaryIO,
    *,
    expected_type: str,
    parser: Any,
) -> tuple[Any, ...]:
    return _load_jsonl_lines(
        _bounded_binary_lines(stream), expected_type=expected_type, parser=parser
    )


def load_puzzle_jsonl(stream: TextIO) -> tuple[PuzzleCandidate, ...]:
    """Load strict v1 puzzle records; exact duplicate records are idempotent."""

    return _load_jsonl(
        stream,
        expected_type=PUZZLE_RECORD_TYPE,
        parser=PuzzleCandidate.from_mapping,
    )


def load_attempt_jsonl(stream: TextIO) -> tuple[PuzzleAttempt, ...]:
    """Load strict v1 observed-attempt records; no missing outcome is invented."""

    return _load_jsonl(
        stream,
        expected_type=ATTEMPT_RECORD_TYPE,
        parser=PuzzleAttempt.from_mapping,
    )


def _dump_jsonl(records: Iterable[Any], stream: TextIO, identity_name: str) -> int:
    unique: dict[str, Any] = {}
    for record in records:
        identity = getattr(record, identity_name)
        mapping = record.to_mapping()
        existing = unique.get(identity)
        if existing is not None and existing.to_mapping() != mapping:
            raise DomainValidationError(f"conflicting record identity {identity}")
        unique[identity] = record
    for identity in sorted(unique):
        line = canonical_json(unique[identity].to_mapping()) + "\n"
        if len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
            raise DomainValidationError(f"record {identity} exceeds the JSONL line limit")
        stream.write(line)
    return len(unique)


def dump_puzzle_jsonl(records: Iterable[PuzzleCandidate], stream: TextIO) -> int:
    return _dump_jsonl(records, stream, "record_id")


def dump_attempt_jsonl(records: Iterable[PuzzleAttempt], stream: TextIO) -> int:
    return _dump_jsonl(unique_attempt_records(records), stream, "attempt_id")


def read_puzzle_jsonl(path: Path) -> tuple[PuzzleCandidate, ...]:
    with path.open("rb") as stream:
        return _load_binary_jsonl(
            stream,
            expected_type=PUZZLE_RECORD_TYPE,
            parser=PuzzleCandidate.from_mapping,
        )


def read_attempt_jsonl(path: Path) -> tuple[PuzzleAttempt, ...]:
    with path.open("rb") as stream:
        return _load_binary_jsonl(
            stream,
            expected_type=ATTEMPT_RECORD_TYPE,
            parser=PuzzleAttempt.from_mapping,
        )


def _write_jsonl_atomic(
    path: Path,
    records: Iterable[Any],
    dumper: Any,
) -> int:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            count = dumper(records, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        return count
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_puzzle_jsonl(path: Path, records: Iterable[PuzzleCandidate]) -> int:
    return _write_jsonl_atomic(path, records, dump_puzzle_jsonl)


def write_attempt_jsonl(path: Path, records: Iterable[PuzzleAttempt]) -> int:
    return _write_jsonl_atomic(path, records, dump_attempt_jsonl)
