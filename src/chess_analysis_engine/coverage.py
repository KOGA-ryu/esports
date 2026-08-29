from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from .models import GameAnalysis
from .storage import AnalysisStore, IntakeFileRecord


COVERAGE_SCHEMA = "clean-chess-analysis-coverage-v2"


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

    def to_mapping(self) -> dict[str, Any]:
        return {
            "black": self.black,
            "date": self.date,
            "engine_status": self.engine_status,
            "game_id": self.game_id,
            "mechanical_status": self.mechanical_status,
            "move_count": self.move_count,
            "opening_header_status": self.opening_header_status,
            "opening_status": self.opening_status,
            "result": self.result,
            "result_status": self.result_status,
            "review_status": self.review_status,
            "selected_engine_moment_count": self.selected_engine_moment_count,
            "source_binding_count": self.source_binding_count,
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
                "games_without_source_binding": sum(
                    game.source_binding_count == 0 for game in self.games
                ),
                "source_binding_count": sum(
                    game.source_binding_count for game in self.games
                ),
                "opening_header_status_counts": dict(sorted(opening_headers.items())),
                "opening_status_counts": dict(sorted(openings.items())),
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


def _game_coverage(game: GameAnalysis, source_binding_count: int) -> GameCoverage:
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
    )


def build_coverage_index(store: AnalysisStore) -> CorpusCoverageIndex:
    if not isinstance(store, AnalysisStore):
        raise TypeError("coverage store must be an AnalysisStore")
    analyses = tuple(store.analyses())
    source_counts = store.source_counts_by_game()
    games = tuple(
        _game_coverage(game, source_counts.get(game.game_id, 0))
        for game in sorted(analyses, key=lambda item: item.game_id)
    )
    return CorpusCoverageIndex(
        database=str(store.path),
        games=games,
        intake_files=store.intake_files(),
        intake_attempt_count=store.intake_attempt_count(),
    )
