from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .models import GameAnalysis
from .statistics import summarize_corpus


SNAPSHOT_SCHEMA = "clean-chess-player-event-start-snapshot-v1"


def _canonical_cutoff(value: datetime) -> tuple[datetime, str]:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise TypeError("snapshot cutoff must be a timezone-aware datetime")
    normalized = value.astimezone(timezone.utc)
    if normalized.microsecond:
        text = normalized.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    else:
        text = normalized.strftime("%Y-%m-%dT%H:%M:%SZ")
    return normalized, text


def parse_cutoff_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("snapshot cutoff must be a trimmed ISO-8601 string")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        raise ValueError("snapshot cutoff is not valid ISO-8601") from None
    if parsed.tzinfo is None:
        raise ValueError("snapshot cutoff must include a UTC offset or Z")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class _SnapshotGameDecision:
    game_id: str
    admitted: bool
    decision_reason: str
    event_time_status: str
    event_time_reason: str
    calendar_date: str | None
    event_start_utc: str | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "calendar_date": self.calendar_date,
            "decision_reason": self.decision_reason,
            "event_start_utc": self.event_start_utc,
            "event_time_reason": self.event_time_reason,
            "event_time_status": self.event_time_status,
            "game_id": self.game_id,
        }


@dataclass(frozen=True, slots=True)
class PlayerEventStartSnapshot:
    player: str
    cutoff_utc: str
    input_game_count: int
    decisions: tuple[_SnapshotGameDecision, ...]
    player_summary: Mapping[str, Any] | None

    def __post_init__(self) -> None:
        if not self.player or self.player != self.player.strip().casefold():
            raise ValueError("snapshot player must be normalized and nonempty")
        parse_cutoff_utc(self.cutoff_utc)
        if self.input_game_count < len(self.decisions):
            raise ValueError("snapshot player-game count exceeds corpus input count")
        if len({decision.game_id for decision in self.decisions}) != len(
            self.decisions
        ):
            raise ValueError("snapshot decisions repeat a game ID")
        admitted = sum(decision.admitted for decision in self.decisions)
        if (self.player_summary is None) != (admitted == 0):
            raise ValueError("snapshot player summary and admitted games disagree")
        if self.player_summary is not None and (
            self.player_summary.get("player") != self.player
            or self.player_summary.get("games") != admitted
        ):
            raise ValueError("snapshot player summary does not match its decisions")

    @property
    def admitted_game_count(self) -> int:
        return sum(decision.admitted for decision in self.decisions)

    def to_mapping(self) -> dict[str, Any]:
        decision_counts = Counter(
            decision.decision_reason for decision in self.decisions
        )
        status_counts = Counter(
            decision.event_time_status for decision in self.decisions
        )
        admitted_dates = sorted(
            decision.calendar_date
            for decision in self.decisions
            if decision.admitted and decision.calendar_date is not None
        )
        if not self.decisions:
            status = "player-not-found"
        elif self.admitted_game_count == 0:
            status = "no-strictly-earlier-event-starts"
        else:
            status = "descriptive-event-start-snapshot-available"
        return {
            "admission_policy": {
                "cutoff_equality_excluded": True,
                "date_only_rule": "calendar-date-must-precede-cutoff-utc-date",
                "exact_utc_rule": "event-start-utc-must-precede-cutoff-utc",
                "same_day_date_only_excluded": True,
            },
            "claim_boundary": {
                "descriptive_only": True,
                "effective_sample_size_estimated": False,
                "game_completion_before_cutoff_proven": False,
                "game_outcomes_are_from_admitted_retrospective_games": True,
                "independence_assumed": False,
                "operational_or_pregame_evidence_claim": False,
                "prediction_or_causality_claim": False,
                "source_clock_is_game_start_not_game_end": True,
            },
            "coverage": {
                "admitted_calendar_date_range": {
                    "first": admitted_dates[0] if admitted_dates else None,
                    "last": admitted_dates[-1] if admitted_dates else None,
                },
                "admitted_date_only_game_count": sum(
                    decision.admitted
                    and decision.event_time_status == "date-only"
                    for decision in self.decisions
                ),
                "admitted_exact_utc_game_count": sum(
                    decision.admitted
                    and decision.event_time_status == "exact-utc"
                    for decision in self.decisions
                ),
                "admitted_game_count": self.admitted_game_count,
                "decision_reason_counts": dict(sorted(decision_counts.items())),
                "event_time_status_counts": dict(sorted(status_counts.items())),
                "excluded_game_count": len(self.decisions)
                - self.admitted_game_count,
                "input_game_count": self.input_game_count,
                "player_game_count": len(self.decisions),
                "unrelated_game_count": self.input_game_count
                - len(self.decisions),
            },
            "cutoff_utc": self.cutoff_utc,
            "decisions": [decision.to_mapping() for decision in self.decisions],
            "player": self.player,
            "player_summary": (
                None if self.player_summary is None else dict(self.player_summary)
            ),
            "schema": SNAPSHOT_SCHEMA,
            "status": status,
        }


def _decision(
    game: GameAnalysis,
    *,
    cutoff: datetime,
) -> _SnapshotGameDecision:
    evidence = game.event_time
    if evidence is None:
        return _SnapshotGameDecision(
            game_id=game.game_id,
            admitted=False,
            decision_reason="event-time-evidence-not-recorded",
            event_time_status="not-recorded",
            event_time_reason="legacy-analysis-schema",
            calendar_date=None,
            event_start_utc=None,
        )
    if evidence.status == "exact-utc":
        if evidence.event_start_utc is None:
            raise ValueError("exact event time is missing its timestamp")
        start = datetime.strptime(
            evidence.event_start_utc,
            "%Y-%m-%dT%H:%M:%SZ",
        ).replace(tzinfo=timezone.utc)
        admitted = start < cutoff
        reason = (
            "strictly-earlier-exact-event-start"
            if admitted
            else "exact-event-start-at-or-after-cutoff"
        )
    elif evidence.status == "date-only":
        if evidence.calendar_date is None:
            raise ValueError("date-only evidence is missing its calendar date")
        admitted = evidence.calendar_date < cutoff.date().isoformat()
        reason = (
            "strictly-earlier-calendar-date"
            if admitted
            else "date-only-not-provably-earlier"
        )
    else:
        admitted = False
        reason = "event-time-unavailable"
    return _SnapshotGameDecision(
        game_id=game.game_id,
        admitted=admitted,
        decision_reason=reason,
        event_time_status=evidence.status,
        event_time_reason=evidence.reason,
        calendar_date=evidence.calendar_date,
        event_start_utc=evidence.event_start_utc,
    )


def build_player_event_start_snapshot(
    analyses: Iterable[GameAnalysis],
    *,
    player: str,
    cutoff_utc: datetime,
) -> PlayerEventStartSnapshot:
    if not isinstance(player, str) or not player.strip():
        raise ValueError("snapshot player must be a nonempty string")
    normalized_player = player.strip().casefold()
    cutoff, cutoff_text = _canonical_cutoff(cutoff_utc)
    games = tuple(sorted(analyses, key=lambda game: game.game_id))
    if len({game.game_id for game in games}) != len(games):
        raise ValueError("snapshot corpus repeats a game ID")
    player_games = tuple(
        game
        for game in games
        if normalized_player
        in {game.white.casefold(), game.black.casefold()}
    )
    decisions = tuple(
        sorted(
            (_decision(game, cutoff=cutoff) for game in player_games),
            key=lambda decision: (
                decision.calendar_date or "9999-12-31",
                decision.event_start_utc or "",
                decision.game_id,
            ),
        )
    )
    admitted_ids = {
        decision.game_id for decision in decisions if decision.admitted
    }
    admitted_games = tuple(
        game for game in player_games if game.game_id in admitted_ids
    )
    player_summary: Mapping[str, Any] | None = None
    if admitted_games:
        summary = summarize_corpus(admitted_games)
        matches = [
            row for row in summary["players"] if row["player"] == normalized_player
        ]
        if len(matches) != 1:
            raise ValueError("snapshot summary did not resolve the requested player")
        player_summary = matches[0]
    return PlayerEventStartSnapshot(
        player=normalized_player,
        cutoff_utc=cutoff_text,
        input_game_count=len(games),
        decisions=decisions,
        player_summary=player_summary,
    )
