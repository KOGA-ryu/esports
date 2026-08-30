from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from .models import GameAnalysis
from .storage import AnalysisStore, IntakeFileRecord, StoredSourceAvailability


COVERAGE_SCHEMA = "clean-chess-analysis-coverage-v4"


@dataclass(frozen=True, slots=True)
class GameCoverage:
    game_id: str
    date: str
    white: str
    black: str
    result: str
    move_count: int
    source_binding_count: int
    mechanical_status: str
    engine_status: str
    result_status: str
    opening_status: str
    opening_header_status: str
    selected_engine_moment_count: int
    review_status: str
    event_time_status: str
    event_time_reason: str
    event_calendar_date: str | None
    event_start_utc: str | None
    analysis_recorded_at_utc: str
    completion_source_count: int
    source_end_time_utc: str | None
    source_observed_at_utc: str | None
    operational_available_at_utc: str | None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "black": self.black,
            "analysis_recorded_at_utc": self.analysis_recorded_at_utc,
            "completion_source_count": self.completion_source_count,
            "date": self.date,
            "engine_status": self.engine_status,
            "event_calendar_date": self.event_calendar_date,
            "event_start_utc": self.event_start_utc,
            "event_time_reason": self.event_time_reason,
            "event_time_status": self.event_time_status,
            "game_id": self.game_id,
            "mechanical_status": self.mechanical_status,
            "move_count": self.move_count,
            "opening_header_status": self.opening_header_status,
            "opening_status": self.opening_status,
            "result": self.result,
            "result_status": self.result_status,
            "review_status": self.review_status,
            "selected_engine_moment_count": self.selected_engine_moment_count,
            "operational_available_at_utc": self.operational_available_at_utc,
            "source_binding_count": self.source_binding_count,
            "source_end_time_utc": self.source_end_time_utc,
            "source_observed_at_utc": self.source_observed_at_utc,
            "white": self.white,
        }


@dataclass(frozen=True, slots=True)
class CorpusCoverageIndex:
    database: str
    games: tuple[GameCoverage, ...]
    intake_files: tuple[IntakeFileRecord, ...]
    intake_attempt_count: int

    def to_mapping(self) -> dict[str, Any]:
        review = Counter(game.review_status for game in self.games)
        engine = Counter(game.engine_status for game in self.games)
        results = Counter(game.result_status for game in self.games)
        openings = Counter(game.opening_status for game in self.games)
        opening_headers = Counter(game.opening_header_status for game in self.games)
        event_times = Counter(game.event_time_status for game in self.games)
        operational = Counter(
            "available" if game.operational_available_at_utc is not None else "unavailable"
            for game in self.games
        )
        intake = Counter(record.status for record in self.intake_files)
        intake_issues = [
            {
                "conflict_count": record.conflict_count,
                "engine_requested": record.engine_requested,
                "errors": list(record.errors),
                "failed_count": record.failed_count,
                "game_count": record.game_count,
                "path": str(record.source_path),
                "source_file_byte_count": record.source_file_byte_count,
                "source_file_sha256": record.source_file_sha256,
                "status": record.status,
            }
            for record in self.intake_files
            if record.status != "accepted"
        ]
        return {
            "claim_boundary": {
                "coverage_is_latest_recorded_intake_state": True,
                "engine_pending_means_no_selective_engine_metadata": True,
                "event_time_is_game_start_not_authenticated_completion": True,
                "operational_availability_is_maximum_of_end_observation_and_analysis_clocks": True,
                "provider_origin_cryptographically_authenticated": False,
                "source_observation_is_local_binding_time_not_inferred_retrieval_time": True,
                "no_selected_moment_does_not_mean_perfect_game": True,
                "predictive_or_quality_claim": False,
                "source_paths_are_operator_local": True,
                "timeline_refresh_preserves_legacy_engine_readability": True,
            },
            "database": self.database,
            "games": [game.to_mapping() for game in self.games],
            "intake": {
                "conflict_file_count": sum(
                    record.conflict_count > 0 for record in self.intake_files
                ),
                "file_status_counts": dict(sorted(intake.items())),
                "issues": intake_issues,
                "observed_file_count": len(self.intake_files),
                "recorded_attempt_count": self.intake_attempt_count,
            },
            "schema": COVERAGE_SCHEMA,
            "totals": {
                "engine_status_counts": dict(sorted(engine.items())),
                "completion_source_count": sum(
                    game.completion_source_count for game in self.games
                ),
                "event_time_status_counts": dict(sorted(event_times.items())),
                "games_without_source_binding": sum(
                    game.source_binding_count == 0 for game in self.games
                ),
                "games_with_completion_source": sum(
                    game.completion_source_count > 0 for game in self.games
                ),
                "source_binding_count": sum(
                    game.source_binding_count for game in self.games
                ),
                "opening_header_status_counts": dict(sorted(opening_headers.items())),
                "opening_status_counts": dict(sorted(openings.items())),
                "operational_availability_status_counts": dict(
                    sorted(operational.items())
                ),
                "result_status_counts": dict(sorted(results.items())),
                "review_status_counts": dict(sorted(review.items())),
                "selected_engine_moment_count": sum(
                    game.selected_engine_moment_count for game in self.games
                ),
                "stored_game_count": len(self.games),
            },
        }


def _mechanical_status(game: GameAnalysis) -> str:
    expected = tuple(range(1, len(game.moves) + 1))
    actual = tuple(move.ply for move in game.moves)
    return "complete" if game.moves and actual == expected else "incomplete"


def _game_coverage(
    game: GameAnalysis,
    source_binding_count: int,
    *,
    analysis_recorded_at_utc: str,
    availability: tuple[StoredSourceAvailability, ...],
) -> GameCoverage:
    mechanical_status = _mechanical_status(game)
    if game.engine_timeline_complete:
        engine_status = "selective-analysis-complete"
    elif game.engine is not None:
        engine_status = "timeline-refresh-required"
    else:
        engine_status = "pending"
    result_status = (
        "complete" if game.result in {"1-0", "0-1", "1/2-1/2"} else "incomplete"
    )
    if game.opening_resolution is None:
        opening_status = "not-resolved"
        opening_header_status = "not-compared"
    else:
        opening_status = game.opening_resolution.status
        opening_header_status = game.opening_resolution.header_status
    if mechanical_status != "complete":
        review_status = "analysis-incomplete"
    elif engine_status == "selective-analysis-complete":
        review_status = "selective-engine-analysis-available"
    elif engine_status == "timeline-refresh-required":
        review_status = "engine-timeline-refresh-required"
    else:
        review_status = "mechanical-analysis-only"
    if game.event_time is None:
        event_time_status = "not-recorded"
        event_time_reason = "legacy-analysis-schema"
        event_calendar_date = None
        event_start_utc = None
    else:
        event_time_status = game.event_time.status
        event_time_reason = game.event_time.reason
        event_calendar_date = game.event_time.calendar_date
        event_start_utc = game.event_time.event_start_utc
    if availability:
        selected = min(
            availability,
            key=lambda row: (
                max(
                    row.binding.source_end_time_utc,
                    row.observed_at_utc,
                    analysis_recorded_at_utc,
                ),
                row.binding.source_document_sha256,
                row.binding.source_game_ordinal,
            ),
        )
        source_end_time_utc = selected.binding.source_end_time_utc
        source_observed_at_utc = selected.observed_at_utc
        operational_available_at_utc = max(
            source_end_time_utc,
            source_observed_at_utc,
            analysis_recorded_at_utc,
        )
    else:
        source_end_time_utc = None
        source_observed_at_utc = None
        operational_available_at_utc = None
    return GameCoverage(
        game_id=game.game_id,
        date=game.date,
        white=game.white,
        black=game.black,
        result=game.result,
        move_count=len(game.moves),
        source_binding_count=source_binding_count,
        mechanical_status=mechanical_status,
        engine_status=engine_status,
        result_status=result_status,
        opening_status=opening_status,
        opening_header_status=opening_header_status,
        selected_engine_moment_count=len(game.engine_moments),
        review_status=review_status,
        event_time_status=event_time_status,
        event_time_reason=event_time_reason,
        event_calendar_date=event_calendar_date,
        event_start_utc=event_start_utc,
        analysis_recorded_at_utc=analysis_recorded_at_utc,
        completion_source_count=len(availability),
        source_end_time_utc=source_end_time_utc,
        source_observed_at_utc=source_observed_at_utc,
        operational_available_at_utc=operational_available_at_utc,
    )


def build_coverage_index(store: AnalysisStore) -> CorpusCoverageIndex:
    if not isinstance(store, AnalysisStore):
        raise TypeError("coverage store must be an AnalysisStore")
    analyses = tuple(store.analyses_with_recorded_at())
    source_counts = store.source_counts_by_game()
    availability_by_game: dict[str, list[StoredSourceAvailability]] = {}
    for row in store.source_availability_records():
        availability_by_game.setdefault(row.binding.game_id, []).append(row)
    games = tuple(
        _game_coverage(
            record.analysis,
            source_counts.get(record.analysis.game_id, 0),
            analysis_recorded_at_utc=record.recorded_at_utc,
            availability=tuple(
                availability_by_game.get(record.analysis.game_id, ())
            ),
        )
        for record in sorted(analyses, key=lambda item: item.analysis.game_id)
    )
    return CorpusCoverageIndex(
        database=str(store.path),
        games=games,
        intake_files=store.intake_files(),
        intake_attempt_count=store.intake_attempt_count(),
    )
