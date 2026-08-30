from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping


SCHEMA_VERSION = "clean-chess-game-analysis-v4"
LEGACY_SCHEMA_V3 = "clean-chess-game-analysis-v3"
LEGACY_SCHEMA_V2 = "clean-chess-game-analysis-v2"
LEGACY_SCHEMA_VERSION = "clean-chess-game-analysis-v1"
SUPPORTED_SCHEMA_VERSIONS = {
    SCHEMA_VERSION,
    LEGACY_SCHEMA_V3,
    LEGACY_SCHEMA_V2,
    LEGACY_SCHEMA_VERSION,
}
SCREEN_TIMELINE_SCHEMA_VERSIONS = {SCHEMA_VERSION, LEGACY_SCHEMA_V3}
SCREEN_TIMELINE_VERSION = "one-evaluation-per-played-move-v1"


def _valid_eco(value: str) -> bool:
    return (
        len(value) == 3
        and value[0] in "ABCDE"
        and value[1:].isdigit()
    )


def _valid_calendar_date(value: str) -> bool:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return parsed.strftime("%Y-%m-%d") == value


def _valid_utc_timestamp(value: str) -> bool:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") == value


def _source_calendar_date(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parsed = datetime.strptime(value, "%Y.%m.%d")
    except ValueError:
        return None
    if parsed.strftime("%Y.%m.%d") != value:
        return None
    return parsed.strftime("%Y-%m-%d")


def _source_clock(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parsed = datetime.strptime(value, "%H:%M:%S")
    except ValueError:
        return None
    if parsed.strftime("%H:%M:%S") != value:
        return None
    return value


@dataclass(frozen=True, slots=True)
class EventTimeEvidence:
    status: str
    reason: str
    calendar_date: str | None
    event_start_utc: str | None
    date_header: str | None
    utc_date_header: str | None
    utc_time_header: str | None
    start_time_header: str | None

    def __post_init__(self) -> None:
        exact_reasons = {
            "utc-date-and-utc-time",
            "utc-date-and-start-time",
            "utc-date-and-agreeing-time-headers",
        }
        date_only_reasons = {
            "date-header-only",
            "utc-date-without-time",
            "utc-date-with-malformed-time",
            "utc-date-with-conflicting-time-headers",
        }
        unavailable_reasons = {
            "conflicting-date-headers",
            "malformed-date-header",
            "malformed-utc-date-header",
            "missing-date-header",
        }
        if self.status not in {"exact-utc", "date-only", "unavailable"}:
            raise ValueError("event time status is unsupported")
        for value in (
            self.date_header,
            self.utc_date_header,
            self.utc_time_header,
            self.start_time_header,
        ):
            if value is not None and (
                not isinstance(value, str) or not value or value != value.strip()
            ):
                raise ValueError("event time source headers must be trimmed strings")
        if self.status == "exact-utc":
            if (
                self.reason not in exact_reasons
                or self.calendar_date is None
                or self.event_start_utc is None
                or not _valid_calendar_date(self.calendar_date)
                or not _valid_utc_timestamp(self.event_start_utc)
                or self.event_start_utc[:10] != self.calendar_date
                or self.utc_date_header is None
            ):
                raise ValueError("exact event time evidence is inconsistent")
            if _source_calendar_date(self.utc_date_header) != self.calendar_date:
                raise ValueError("exact event date does not match UTCDate")
            if (
                _source_calendar_date(self.date_header) is not None
                and _source_calendar_date(self.date_header) != self.calendar_date
            ):
                raise ValueError("exact event date conflicts with Date")
            clock = self.event_start_utc[11:19]
            if self.reason == "utc-date-and-utc-time" and (
                _source_clock(self.utc_time_header) != clock
                or self.start_time_header is not None
            ):
                raise ValueError("exact event time does not match UTCTime")
            if self.reason == "utc-date-and-start-time" and (
                _source_clock(self.start_time_header) != clock
                or self.utc_time_header is not None
            ):
                raise ValueError("exact event time does not match StartTime")
            if self.reason == "utc-date-and-agreeing-time-headers" and (
                _source_clock(self.utc_time_header) != clock
                or _source_clock(self.start_time_header) != clock
            ):
                raise ValueError("exact event time headers do not agree")
        elif self.status == "date-only":
            if (
                self.reason not in date_only_reasons
                or self.calendar_date is None
                or not _valid_calendar_date(self.calendar_date)
                or self.event_start_utc is not None
            ):
                raise ValueError("date-only event time evidence is inconsistent")
            if self.reason == "date-header-only" and (
                _source_calendar_date(self.date_header) != self.calendar_date
                or self.utc_date_header is not None
            ):
                raise ValueError("date-only evidence does not match Date")
            if self.reason != "date-header-only" and (
                _source_calendar_date(self.utc_date_header) != self.calendar_date
            ):
                raise ValueError("date-only evidence does not match UTCDate")
            raw_times = tuple(
                value
                for value in (self.utc_time_header, self.start_time_header)
                if value is not None
            )
            if self.reason == "utc-date-without-time" and raw_times:
                raise ValueError("date-only evidence unexpectedly carries a time")
            if self.reason == "utc-date-with-conflicting-time-headers" and (
                len(raw_times) != 2 or len(set(raw_times)) == 1
            ):
                raise ValueError("date-only time headers are not conflicting")
            if self.reason == "utc-date-with-malformed-time" and (
                not raw_times
                or len(set(raw_times)) != 1
                or _source_clock(raw_times[0]) is not None
            ):
                raise ValueError("date-only time header is not malformed")
        elif (
            self.reason not in unavailable_reasons
            or self.calendar_date is not None
            or self.event_start_utc is not None
        ):
            raise ValueError("unavailable event time evidence is inconsistent")
        elif self.reason == "conflicting-date-headers" and (
            _source_calendar_date(self.date_header) is None
            or _source_calendar_date(self.utc_date_header) is None
            or _source_calendar_date(self.date_header)
            == _source_calendar_date(self.utc_date_header)
        ):
            raise ValueError("unavailable date headers are not conflicting")
        elif self.reason == "malformed-utc-date-header" and (
            self.utc_date_header is None
            or _source_calendar_date(self.utc_date_header) is not None
        ):
            raise ValueError("unavailable UTCDate is not malformed")
        elif self.reason == "malformed-date-header" and (
            self.utc_date_header is not None
            or self.date_header is None
            or _source_calendar_date(self.date_header) is not None
        ):
            raise ValueError("unavailable Date is not malformed")
        elif self.reason == "missing-date-header" and (
            self.utc_date_header is not None or self.date_header is not None
        ):
            raise ValueError("missing event date unexpectedly carries a header")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "calendar_date": self.calendar_date,
            "date_header": self.date_header,
            "event_start_utc": self.event_start_utc,
            "reason": self.reason,
            "start_time_header": self.start_time_header,
            "status": self.status,
            "utc_date_header": self.utc_date_header,
            "utc_time_header": self.utc_time_header,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EventTimeEvidence":
        return cls(
            status=str(value["status"]),
            reason=str(value["reason"]),
            calendar_date=(
                None
                if value.get("calendar_date") is None
                else str(value["calendar_date"])
            ),
            event_start_utc=(
                None
                if value.get("event_start_utc") is None
                else str(value["event_start_utc"])
            ),
            date_header=(
                None if value.get("date_header") is None else str(value["date_header"])
            ),
            utc_date_header=(
                None
                if value.get("utc_date_header") is None
                else str(value["utc_date_header"])
            ),
            utc_time_header=(
                None
                if value.get("utc_time_header") is None
                else str(value["utc_time_header"])
            ),
            start_time_header=(
                None
                if value.get("start_time_header") is None
                else str(value["start_time_header"])
            ),
        )


@dataclass(frozen=True, slots=True)
class OpeningResolution:
    status: str
    eco: str | None
    name: str | None
    matched_ply: int | None
    matched_epd: str | None
    candidate_labels: tuple[tuple[str, str], ...]
    corpus_version: str
    corpus_sha256: str
    header_status: str

    def __post_init__(self) -> None:
        if self.status not in {
            "resolved",
            "ambiguous",
            "unresolved",
            "unsupported-start-position",
        }:
            raise ValueError("opening resolution status is unsupported")
        if self.header_status not in {
            "absent",
            "matches",
            "compatible",
            "conflicts",
            "unverified",
        }:
            raise ValueError("opening header status is unsupported")
        if not self.corpus_version.strip():
            raise ValueError("opening corpus version is missing")
        if (
            len(self.corpus_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.corpus_sha256
            )
        ):
            raise ValueError("opening corpus SHA-256 is invalid")
        if tuple(sorted(set(self.candidate_labels))) != self.candidate_labels:
            raise ValueError("opening candidate labels must be sorted and unique")
        if any(not eco or not name for eco, name in self.candidate_labels):
            raise ValueError("opening candidate labels must be nonempty")
        if any(
            not _valid_eco(eco) or name != name.strip()
            for eco, name in self.candidate_labels
        ):
            raise ValueError("opening candidate label is malformed")
        if self.status == "resolved":
            if (
                self.eco is None
                or self.name is None
                or self.matched_ply is None
                or self.matched_epd is None
                or self.candidate_labels != ((self.eco, self.name),)
            ):
                raise ValueError("resolved opening fields disagree")
        elif self.status == "ambiguous":
            if (
                self.eco is not None
                or self.name is not None
                or self.matched_ply is None
                or self.matched_epd is None
                or len(self.candidate_labels) < 2
            ):
                raise ValueError("ambiguous opening fields disagree")
        elif any(
            value is not None
            for value in (self.eco, self.name, self.matched_ply, self.matched_epd)
        ) or self.candidate_labels:
            raise ValueError("unresolved opening must not carry a selected label")
        if self.matched_ply is not None and (
            isinstance(self.matched_ply, bool)
            or not isinstance(self.matched_ply, int)
            or self.matched_ply <= 0
        ):
            raise ValueError("opening match ply must be positive")
        if self.matched_epd is not None and len(self.matched_epd.split()) != 4:
            raise ValueError("opening match EPD is invalid")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "candidate_labels": [
                {"eco": eco, "name": name}
                for eco, name in self.candidate_labels
            ],
            "corpus_sha256": self.corpus_sha256,
            "corpus_version": self.corpus_version,
            "eco": self.eco,
            "header_status": self.header_status,
            "matched_epd": self.matched_epd,
            "matched_ply": self.matched_ply,
            "name": self.name,
            "status": self.status,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "OpeningResolution":
        labels = value.get("candidate_labels", ())
        if not isinstance(labels, list):
            raise ValueError("opening candidate labels must be a list")
        if any(not isinstance(item, Mapping) for item in labels):
            raise ValueError("opening candidate label must be an object")
        return cls(
            status=str(value["status"]),
            eco=None if value.get("eco") is None else str(value["eco"]),
            name=None if value.get("name") is None else str(value["name"]),
            matched_ply=(
                None if value.get("matched_ply") is None else int(value["matched_ply"])
            ),
            matched_epd=(
                None if value.get("matched_epd") is None else str(value["matched_epd"])
            ),
            candidate_labels=tuple(
                (str(item["eco"]), str(item["name"]))
                for item in labels
            ),
            corpus_version=str(value["corpus_version"]),
            corpus_sha256=str(value["corpus_sha256"]),
            header_status=str(value["header_status"]),
        )


@dataclass(frozen=True, slots=True)
class MoveAnalysis:
    ply: int
    move_number: int
    color: str
    san: str
    uci: str
    phase: str
    before_fen: str
    after_fen: str
    legal_move_count_before: int
    clock_remaining_ms: int | None
    think_time_ms: int | None
    material_delta_cp: int
    tags: tuple[str, ...] = ()

    def to_mapping(self) -> dict[str, Any]:
        return {
            "after_fen": self.after_fen,
            "before_fen": self.before_fen,
            "clock_remaining_ms": self.clock_remaining_ms,
            "color": self.color,
            "legal_move_count_before": self.legal_move_count_before,
            "material_delta_cp": self.material_delta_cp,
            "move_number": self.move_number,
            "phase": self.phase,
            "ply": self.ply,
            "san": self.san,
            "tags": list(self.tags),
            "think_time_ms": self.think_time_ms,
            "uci": self.uci,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MoveAnalysis":
        return cls(
            ply=int(value["ply"]),
            move_number=int(value["move_number"]),
            color=str(value["color"]),
            san=str(value["san"]),
            uci=str(value["uci"]),
            phase=str(value["phase"]),
            before_fen=str(value["before_fen"]),
            after_fen=str(value["after_fen"]),
            legal_move_count_before=int(value["legal_move_count_before"]),
            clock_remaining_ms=(
                None
                if value.get("clock_remaining_ms") is None
                else int(value["clock_remaining_ms"])
            ),
            think_time_ms=(
                None
                if value.get("think_time_ms") is None
                else int(value["think_time_ms"])
            ),
            material_delta_cp=int(value["material_delta_cp"]),
            tags=tuple(str(item) for item in value.get("tags", ())),
        )


@dataclass(frozen=True, slots=True)
class EngineLine:
    rank: int
    root_move_uci: str
    score_cp: int | None
    mate_in: int | None
    depth: int
    selective_depth: int
    nodes: int
    pv_uci: tuple[str, ...]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "mate_in": self.mate_in,
            "nodes": self.nodes,
            "pv_uci": list(self.pv_uci),
            "rank": self.rank,
            "root_move_uci": self.root_move_uci,
            "score_cp": self.score_cp,
            "selective_depth": self.selective_depth,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EngineLine":
        return cls(
            rank=int(value["rank"]),
            root_move_uci=str(value["root_move_uci"]),
            score_cp=None if value.get("score_cp") is None else int(value["score_cp"]),
            mate_in=None if value.get("mate_in") is None else int(value["mate_in"]),
            depth=int(value["depth"]),
            selective_depth=int(value["selective_depth"]),
            nodes=int(value["nodes"]),
            pv_uci=tuple(str(item) for item in value.get("pv_uci", ())),
        )


@dataclass(frozen=True, slots=True)
class EngineMoment:
    ply: int
    selection_reasons: tuple[str, ...]
    classification: str
    played_move_uci: str
    best_move_uci: str | None
    loss_cp: int | None
    best_score_cp: int | None
    best_mate_in: int | None
    played_score_cp: int | None
    played_mate_in: int | None
    lines: tuple[EngineLine, ...]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "best_mate_in": self.best_mate_in,
            "best_move_uci": self.best_move_uci,
            "best_score_cp": self.best_score_cp,
            "classification": self.classification,
            "lines": [line.to_mapping() for line in self.lines],
            "loss_cp": self.loss_cp,
            "played_mate_in": self.played_mate_in,
            "played_move_uci": self.played_move_uci,
            "played_score_cp": self.played_score_cp,
            "ply": self.ply,
            "selection_reasons": list(self.selection_reasons),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EngineMoment":
        return cls(
            ply=int(value["ply"]),
            selection_reasons=tuple(str(item) for item in value.get("selection_reasons", ())),
            classification=str(value["classification"]),
            played_move_uci=str(value["played_move_uci"]),
            best_move_uci=(
                None if value.get("best_move_uci") is None else str(value["best_move_uci"])
            ),
            loss_cp=None if value.get("loss_cp") is None else int(value["loss_cp"]),
            best_score_cp=(
                None if value.get("best_score_cp") is None else int(value["best_score_cp"])
            ),
            best_mate_in=(
                None if value.get("best_mate_in") is None else int(value["best_mate_in"])
            ),
            played_score_cp=(
                None
                if value.get("played_score_cp") is None
                else int(value["played_score_cp"])
            ),
            played_mate_in=(
                None
                if value.get("played_mate_in") is None
                else int(value["played_mate_in"])
            ),
            lines=tuple(EngineLine.from_mapping(item) for item in value.get("lines", ())),
        )


@dataclass(frozen=True, slots=True)
class MoveEvaluation:
    ply: int
    color: str
    played_move_uci: str
    best_move_uci: str | None
    score_before_cp: int | None
    mate_before: int | None
    score_after_cp: int | None
    mate_after: int | None
    loss_cp: int | None
    classification: str
    depth_before: int
    selective_depth_before: int
    nodes_before: int
    depth_after: int
    selective_depth_after: int
    nodes_after: int
    selection_reasons: tuple[str, ...]
    deep_analysis_retained: bool
    point_of_view: str = "mover"

    def __post_init__(self) -> None:
        if isinstance(self.ply, bool) or not isinstance(self.ply, int) or self.ply <= 0:
            raise ValueError("move evaluation ply must be positive")
        if self.color not in {"white", "black"}:
            raise ValueError("move evaluation color is unsupported")
        if not self.played_move_uci:
            raise ValueError("move evaluation played move is missing")
        if self.best_move_uci is not None and not self.best_move_uci:
            raise ValueError("move evaluation best move cannot be empty")
        if self.point_of_view != "mover":
            raise ValueError("move evaluation point of view must be the mover")
        if self.classification not in {
            "best-or-near-best",
            "good",
            "inaccuracy",
            "mistake",
            "blunder",
            "missed-mate",
            "mate-allowed",
        }:
            raise ValueError("move evaluation classification is unsupported")
        if self.loss_cp is not None and (
            isinstance(self.loss_cp, bool)
            or not isinstance(self.loss_cp, int)
            or self.loss_cp < 0
        ):
            raise ValueError("move evaluation loss must be nonnegative")
        for name, value in (
            ("score_before_cp", self.score_before_cp),
            ("mate_before", self.mate_before),
            ("score_after_cp", self.score_after_cp),
            ("mate_after", self.mate_after),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"move evaluation {name} must be an integer or null")
        if self.score_before_cp is not None and self.mate_before is not None:
            raise ValueError("before score and mate state are mutually exclusive")
        if self.score_after_cp is not None and self.mate_after is not None:
            raise ValueError("after score and mate state are mutually exclusive")
        for value in (
            self.depth_before,
            self.selective_depth_before,
            self.nodes_before,
            self.depth_after,
            self.selective_depth_after,
            self.nodes_after,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("move evaluation engine counts must be nonnegative")
        if tuple(sorted(set(self.selection_reasons))) != self.selection_reasons:
            raise ValueError("move evaluation reasons must be sorted and unique")
        if any(not isinstance(reason, str) or not reason for reason in self.selection_reasons):
            raise ValueError("move evaluation reasons must be nonempty strings")
        if not isinstance(self.deep_analysis_retained, bool):
            raise ValueError("move evaluation deep-analysis flag must be boolean")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "best_move_uci": self.best_move_uci,
            "classification": self.classification,
            "color": self.color,
            "deep_analysis_retained": self.deep_analysis_retained,
            "depth_after": self.depth_after,
            "depth_before": self.depth_before,
            "loss_cp": self.loss_cp,
            "mate_after": self.mate_after,
            "mate_before": self.mate_before,
            "nodes_after": self.nodes_after,
            "nodes_before": self.nodes_before,
            "played_move_uci": self.played_move_uci,
            "ply": self.ply,
            "point_of_view": self.point_of_view,
            "score_after_cp": self.score_after_cp,
            "score_before_cp": self.score_before_cp,
            "selection_reasons": list(self.selection_reasons),
            "selective_depth_after": self.selective_depth_after,
            "selective_depth_before": self.selective_depth_before,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MoveEvaluation":
        reasons = value.get("selection_reasons", ())
        if not isinstance(reasons, list):
            raise ValueError("move evaluation reasons must be a list")
        deep_retained = value.get("deep_analysis_retained")
        if not isinstance(deep_retained, bool):
            raise ValueError("move evaluation deep-analysis flag must be boolean")
        return cls(
            ply=int(value["ply"]),
            color=str(value["color"]),
            played_move_uci=str(value["played_move_uci"]),
            best_move_uci=(
                None if value.get("best_move_uci") is None else str(value["best_move_uci"])
            ),
            score_before_cp=(
                None if value.get("score_before_cp") is None else int(value["score_before_cp"])
            ),
            mate_before=(
                None if value.get("mate_before") is None else int(value["mate_before"])
            ),
            score_after_cp=(
                None if value.get("score_after_cp") is None else int(value["score_after_cp"])
            ),
            mate_after=(
                None if value.get("mate_after") is None else int(value["mate_after"])
            ),
            loss_cp=None if value.get("loss_cp") is None else int(value["loss_cp"]),
            classification=str(value["classification"]),
            depth_before=int(value["depth_before"]),
            selective_depth_before=int(value["selective_depth_before"]),
            nodes_before=int(value["nodes_before"]),
            depth_after=int(value["depth_after"]),
            selective_depth_after=int(value["selective_depth_after"]),
            nodes_after=int(value["nodes_after"]),
            selection_reasons=tuple(str(item) for item in reasons),
            deep_analysis_retained=deep_retained,
            point_of_view=str(value["point_of_view"]),
        )


@dataclass(frozen=True, slots=True)
class GameAnalysis:
    game_id: str
    source_pgn_sha256: str
    event: str
    site: str
    date: str
    round: str
    white: str
    black: str
    result: str
    time_control: str
    eco: str | None
    opening: str | None
    variation: str | None
    start_fen: str
    moves: tuple[MoveAnalysis, ...]
    opening_resolution: OpeningResolution | None = None
    event_time: EventTimeEvidence | None = None
    move_evaluations: tuple[MoveEvaluation, ...] = ()
    engine_moments: tuple[EngineMoment, ...] = ()
    engine: Mapping[str, Any] | None = field(default=None)
    schema: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError("unsupported analysis schema")
        if self.schema in SCREEN_TIMELINE_SCHEMA_VERSIONS and self.opening_resolution is None:
            raise ValueError("timeline analysis requires an opening resolution")
        if self.schema == SCHEMA_VERSION and self.event_time is None:
            raise ValueError("current analysis schema requires event time evidence")
        if self.schema != SCHEMA_VERSION and self.event_time is not None:
            raise ValueError("legacy analysis cannot carry v4 event time evidence")
        if self.schema not in SCREEN_TIMELINE_SCHEMA_VERSIONS and self.move_evaluations:
            raise ValueError("legacy analysis cannot carry the move timeline")
        if self.schema in SCREEN_TIMELINE_SCHEMA_VERSIONS:
            if self.engine is None and (self.move_evaluations or self.engine_moments):
                raise ValueError("mechanical-only analysis cannot carry engine evidence")
            if self.engine is not None:
                if self.engine.get("screen_timeline") != SCREEN_TIMELINE_VERSION:
                    raise ValueError("engine metadata does not identify the v3 timeline")
                if len(self.move_evaluations) != len(self.moves):
                    raise ValueError("engine analysis requires one evaluation per move")
                for expected_ply, (move, evaluation) in enumerate(
                    zip(self.moves, self.move_evaluations), start=1
                ):
                    if (
                        evaluation.ply != expected_ply
                        or move.ply != expected_ply
                        or evaluation.color != move.color
                        or evaluation.played_move_uci != move.uci
                    ):
                        raise ValueError("move evaluation does not match the played move")
                retained = {moment.ply for moment in self.engine_moments}
                if len(retained) != len(self.engine_moments):
                    raise ValueError("deep engine moments repeat a ply")
                if retained != {
                    row.ply for row in self.move_evaluations if row.deep_analysis_retained
                }:
                    raise ValueError("deep moment and move-evaluation coverage disagree")
                by_ply = {row.ply: row for row in self.move_evaluations}
                for moment in self.engine_moments:
                    row = by_ply.get(moment.ply)
                    if row is None or (
                        moment.played_move_uci != row.played_move_uci
                        or moment.selection_reasons != row.selection_reasons
                    ):
                        raise ValueError("deep moment does not match its move evaluation")

    @property
    def engine_timeline_complete(self) -> bool:
        return (
            self.schema in SCREEN_TIMELINE_SCHEMA_VERSIONS
            and self.engine is not None
            and len(self.move_evaluations) == len(self.moves)
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "black": self.black,
            "date": self.date,
            "eco": self.eco,
            "engine": None if self.engine is None else dict(self.engine),
            "engine_moments": [moment.to_mapping() for moment in self.engine_moments],
            "event": self.event,
            "event_time": (
                None if self.event_time is None else self.event_time.to_mapping()
            ),
            "game_id": self.game_id,
            "moves": [move.to_mapping() for move in self.moves],
            "move_evaluations": [
                evaluation.to_mapping() for evaluation in self.move_evaluations
            ],
            "opening": self.opening,
            "opening_resolution": (
                None
                if self.opening_resolution is None
                else self.opening_resolution.to_mapping()
            ),
            "result": self.result,
            "round": self.round,
            "schema": self.schema,
            "site": self.site,
            "source_pgn_sha256": self.source_pgn_sha256,
            "start_fen": self.start_fen,
            "time_control": self.time_control,
            "variation": self.variation,
            "white": self.white,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GameAnalysis":
        schema = value.get("schema")
        if schema not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError("unsupported analysis schema")
        if schema in SCREEN_TIMELINE_SCHEMA_VERSIONS and value.get("opening_resolution") is None:
            raise ValueError("timeline analysis requires an opening resolution")
        if schema == SCHEMA_VERSION and value.get("event_time") is None:
            raise ValueError("current analysis schema requires event time evidence")
        engine = value.get("engine")
        return cls(
            game_id=str(value["game_id"]),
            source_pgn_sha256=str(value["source_pgn_sha256"]),
            event=str(value.get("event", "")),
            site=str(value.get("site", "")),
            date=str(value.get("date", "")),
            round=str(value.get("round", "")),
            white=str(value["white"]),
            black=str(value["black"]),
            result=str(value["result"]),
            time_control=str(value.get("time_control", "")),
            eco=None if value.get("eco") is None else str(value["eco"]),
            opening=None if value.get("opening") is None else str(value["opening"]),
            variation=None if value.get("variation") is None else str(value["variation"]),
            opening_resolution=(
                None
                if value.get("opening_resolution") is None
                else OpeningResolution.from_mapping(value["opening_resolution"])
            ),
            event_time=(
                None
                if value.get("event_time") is None
                else EventTimeEvidence.from_mapping(value["event_time"])
            ),
            start_fen=str(value["start_fen"]),
            moves=tuple(MoveAnalysis.from_mapping(item) for item in value.get("moves", ())),
            move_evaluations=tuple(
                MoveEvaluation.from_mapping(item)
                for item in value.get("move_evaluations", ())
            ),
            engine_moments=tuple(
                EngineMoment.from_mapping(item) for item in value.get("engine_moments", ())
            ),
            engine=None if engine is None else dict(engine),
            schema=str(schema),
        )
