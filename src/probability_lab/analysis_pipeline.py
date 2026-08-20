"""Bounded orchestration for persisted chess analysis evidence."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path
import sqlite3
from typing import Callable, Mapping, Sequence

from probability_lab.classification_evidence import (
    ClassificationEvidenceStore,
    derive_game_classification_evidence,
)
from probability_lab.domain import require_nonempty
from probability_lab.move_evidence import MoveEvidenceStore
from probability_lab.move_vocabulary import (
    MoveVocabularyParameters,
    derive_move_game_evidence,
)
from probability_lab.opening_classification import OpeningBook
from probability_lab.performance_replay import (
    MAX_REPLAY_RUN_IDS,
    PerformanceReplayBounds,
    read_persisted_performance_runs,
)


PIPELINE_STATUS_VALUES = frozenset({"inserted", "existing", "error"})


class AnalysisPipelineError(ValueError):
    """Pipeline inputs or result invariants are invalid."""


@dataclass(frozen=True, slots=True)
class AnalysisLayerAudit:
    layer: str
    status: str
    evidence_id: str | None
    inserted_rows: tuple[tuple[str, int], ...]
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if self.layer not in {"move_vocabulary", "chess_classification"}:
            raise AnalysisPipelineError("analysis audit layer is unsupported")
        if self.status not in PIPELINE_STATUS_VALUES:
            raise AnalysisPipelineError("analysis audit status is unsupported")
        if tuple(sorted(self.inserted_rows)) != self.inserted_rows or any(
            not key or isinstance(value, bool) or not isinstance(value, int) or value < 0
            for key, value in self.inserted_rows
        ):
            raise AnalysisPipelineError("analysis audit row counts are invalid")
        if self.status == "error":
            if self.error_type is None or self.error_message is None:
                raise AnalysisPipelineError("error audit requires safe diagnostics")
        elif (
            self.evidence_id is None
            or self.error_type is not None
            or self.error_message is not None
        ):
            raise AnalysisPipelineError("successful audit metadata is inconsistent")
        if self.status == "existing" and any(value for _, value in self.inserted_rows):
            raise AnalysisPipelineError("existing audit cannot report inserted rows")

    @property
    def counts(self) -> Mapping[str, int]:
        return dict(self.inserted_rows)


@dataclass(frozen=True, slots=True)
class AnalysisGameAudit:
    source_run_id: str
    source_game_id: str
    status: str
    move_vocabulary: AnalysisLayerAudit
    chess_classification: AnalysisLayerAudit

    def __post_init__(self) -> None:
        require_nonempty(self.source_run_id, "source_run_id")
        require_nonempty(self.source_game_id, "source_game_id")
        if self.status not in PIPELINE_STATUS_VALUES:
            raise AnalysisPipelineError("game audit status is unsupported")
        expected = (
            "error"
            if "error"
            in {self.move_vocabulary.status, self.chess_classification.status}
            else "inserted"
            if "inserted"
            in {self.move_vocabulary.status, self.chess_classification.status}
            else "existing"
        )
        if self.status != expected:
            raise AnalysisPipelineError("game audit status differs from layer audits")


@dataclass(frozen=True, slots=True)
class AnalysisPipelineResult:
    requested_run_ids: tuple[str, ...]
    opening_corpus_id: str
    move_vocabulary_id: str
    games: tuple[AnalysisGameAudit, ...]

    def __post_init__(self) -> None:
        if not self.requested_run_ids or len(set(self.requested_run_ids)) != len(
            self.requested_run_ids
        ):
            raise AnalysisPipelineError("pipeline run IDs must be non-empty and unique")
        require_nonempty(self.opening_corpus_id, "opening_corpus_id")
        require_nonempty(self.move_vocabulary_id, "move_vocabulary_id")
        identities = tuple(
            (item.source_run_id, item.source_game_id) for item in self.games
        )
        if len(set(identities)) != len(identities):
            raise AnalysisPipelineError("pipeline audit repeats a game")
        if any(item.source_run_id not in self.requested_run_ids for item in self.games):
            raise AnalysisPipelineError("pipeline audit contains an unrequested run")

    @property
    def inserted_games(self) -> int:
        return sum(item.status == "inserted" for item in self.games)

    @property
    def existing_games(self) -> int:
        return sum(item.status == "existing" for item in self.games)

    @property
    def error_games(self) -> int:
        return sum(item.status == "error" for item in self.games)


def _safe_error(exc: Exception) -> tuple[str, str]:
    error_type = type(exc).__name__[:120] or "Exception"
    message = " ".join(str(exc).split())[:500]
    return error_type, message or "analysis layer failed"


def _error_audit(layer: str, exc: Exception, evidence_id: str | None) -> AnalysisLayerAudit:
    error_type, message = _safe_error(exc)
    return AnalysisLayerAudit(
        layer=layer,
        status="error",
        evidence_id=evidence_id,
        inserted_rows=(),
        error_type=error_type,
        error_message=message,
    )


def _success_audit(
    layer: str, evidence_id: str, counts: Mapping[str, int], identity_key: str
) -> AnalysisLayerAudit:
    normalized = tuple(sorted((str(key), int(value)) for key, value in counts.items()))
    status = "inserted" if int(counts.get(identity_key, 0)) else "existing"
    return AnalysisLayerAudit(
        layer=layer,
        status=status,
        evidence_id=evidence_id,
        inserted_rows=normalized,
    )


def _evidence_exists(
    database_path: Path, *, table: str, evidence_id: str
) -> bool:
    uri = database_path.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only = ON")
        return (
            connection.execute(
                f"SELECT 1 FROM {table} WHERE evidence_id = ? LIMIT 1",
                (evidence_id,),
            ).fetchone()
            is not None
        )


def run_analysis_pipeline(
    database_path: Path,
    *,
    run_ids: Sequence[str],
    opening_book: OpeningBook,
    move_vocabulary: MoveVocabularyParameters,
    clock: Callable[[], datetime],
    replay_bounds: PerformanceReplayBounds = PerformanceReplayBounds(),
) -> AnalysisPipelineResult:
    """Derive and record both post-game layers one persisted game at a time.

    A layer failure is retained in that game's audit and does not hide or undo
    the other layer.  Subsequent games continue, making partial progress
    explicit rather than claiming an all-or-nothing completion that SQLite did
    not provide across the two independently append-only stores.
    """

    if not isinstance(opening_book, OpeningBook):
        raise AnalysisPipelineError("opening_book must be an OpeningBook")
    if not isinstance(move_vocabulary, MoveVocabularyParameters):
        raise AnalysisPipelineError(
            "move_vocabulary must be MoveVocabularyParameters"
        )
    if not callable(clock):
        raise AnalysisPipelineError("clock must be callable")
    if isinstance(run_ids, (str, bytes)):
        raise AnalysisPipelineError("run_ids must be an iterable of exact IDs")
    try:
        requested = tuple(islice(iter(run_ids), MAX_REPLAY_RUN_IDS + 1))
    except TypeError as exc:
        raise AnalysisPipelineError("run_ids must be an iterable of exact IDs") from exc
    if not 1 <= len(requested) <= MAX_REPLAY_RUN_IDS:
        raise AnalysisPipelineError(
            f"run_ids must contain 1-{MAX_REPLAY_RUN_IDS} exact IDs"
        )

    # Validate exact selections and reconstruct them without mutation before
    # installing either additive evidence schema.
    persisted_runs = read_persisted_performance_runs(
        database_path, run_ids=requested, bounds=replay_bounds
    )
    move_store = MoveEvidenceStore(database_path)
    classification_store = ClassificationEvidenceStore(database_path)

    audits: list[AnalysisGameAudit] = []
    for persisted in persisted_runs:
        for analysis in persisted.games:
            source_game_id = analysis.game.source_game_id
            baseline_move = None
            move_present = False
            move_prepare_error: Exception | None = None
            try:
                baseline_move = derive_move_game_evidence(
                    analysis,
                    source_run_id=persisted.run_id,
                    engine_contract=persisted.engine,
                    derived_at_utc=persisted.recorded_at_utc,
                    vocabulary=move_vocabulary,
                )
                move_present = _evidence_exists(
                    database_path,
                    table="move_game_evidence_sets_v1",
                    evidence_id=baseline_move.evidence_id,
                )
            except Exception as exc:
                move_prepare_error = exc

            baseline_classification = None
            classification_present = False
            classification_prepare_error: Exception | None = None
            try:
                baseline_classification = derive_game_classification_evidence(
                    analysis,
                    source_run_id=persisted.run_id,
                    engine_contract=persisted.engine,
                    book=opening_book,
                    derived_at_utc=persisted.recorded_at_utc,
                )
                classification_present = _evidence_exists(
                    database_path,
                    table="game_classification_evidence_sets_v1",
                    evidence_id=baseline_classification.evidence_id,
                )
            except Exception as exc:
                classification_prepare_error = exc

            needs_clock = (
                move_prepare_error is None and not move_present
            ) or (
                classification_prepare_error is None
                and not classification_present
            )
            derived_at: datetime | None = None
            clock_error: Exception | None = None
            if needs_clock:
                try:
                    derived_at = clock()
                except Exception as exc:
                    clock_error = exc

            if move_prepare_error is not None:
                move_audit = _error_audit(
                    "move_vocabulary",
                    move_prepare_error,
                    baseline_move.evidence_id if baseline_move is not None else None,
                )
            else:
                assert baseline_move is not None
                move_evidence = baseline_move
                move_audit = None
                if not move_present:
                    if clock_error is not None:
                        move_audit = _error_audit(
                            "move_vocabulary",
                            clock_error,
                            baseline_move.evidence_id,
                        )
                    else:
                        try:
                            move_evidence = derive_move_game_evidence(
                                analysis,
                                source_run_id=persisted.run_id,
                                engine_contract=persisted.engine,
                                derived_at_utc=derived_at,
                                vocabulary=move_vocabulary,
                            )
                        except Exception as exc:
                            move_audit = _error_audit(
                                "move_vocabulary",
                                exc,
                                baseline_move.evidence_id,
                            )
                if move_audit is None:
                    try:
                        move_counts = move_store.record(move_evidence)
                        move_audit = _success_audit(
                            "move_vocabulary",
                            move_evidence.evidence_id,
                            move_counts,
                            "evidence_set",
                        )
                    except Exception as exc:
                        move_audit = _error_audit(
                            "move_vocabulary", exc, move_evidence.evidence_id
                        )

            if classification_prepare_error is not None:
                classification_audit = _error_audit(
                    "chess_classification",
                    classification_prepare_error,
                    (
                        baseline_classification.evidence_id
                        if baseline_classification is not None
                        else None
                    ),
                )
            else:
                assert baseline_classification is not None
                classification_evidence = baseline_classification
                classification_audit = None
                if not classification_present:
                    if clock_error is not None:
                        classification_audit = _error_audit(
                            "chess_classification",
                            clock_error,
                            baseline_classification.evidence_id,
                        )
                    else:
                        try:
                            classification_evidence = derive_game_classification_evidence(
                                analysis,
                                source_run_id=persisted.run_id,
                                engine_contract=persisted.engine,
                                book=opening_book,
                                derived_at_utc=derived_at,
                            )
                        except Exception as exc:
                            classification_audit = _error_audit(
                                "chess_classification",
                                exc,
                                baseline_classification.evidence_id,
                            )
                if classification_audit is None:
                    try:
                        classification_counts = classification_store.record(
                            classification_evidence,
                            source_analysis=analysis,
                            book=opening_book,
                        )
                        classification_audit = _success_audit(
                            "chess_classification",
                            classification_evidence.evidence_id,
                            classification_counts,
                            "evidence_set",
                        )
                    except Exception as exc:
                        classification_audit = _error_audit(
                            "chess_classification",
                            exc,
                            classification_evidence.evidence_id,
                        )

            status = (
                "error"
                if "error" in {move_audit.status, classification_audit.status}
                else "inserted"
                if "inserted"
                in {move_audit.status, classification_audit.status}
                else "existing"
            )
            audits.append(
                AnalysisGameAudit(
                    source_run_id=persisted.run_id,
                    source_game_id=source_game_id,
                    status=status,
                    move_vocabulary=move_audit,
                    chess_classification=classification_audit,
                )
            )
    return AnalysisPipelineResult(
        requested_run_ids=requested,
        opening_corpus_id=opening_book.corpus_id,
        move_vocabulary_id=move_vocabulary.vocabulary_id,
        games=tuple(audits),
    )


__all__ = [
    "AnalysisGameAudit",
    "AnalysisLayerAudit",
    "AnalysisPipelineError",
    "AnalysisPipelineResult",
    "PIPELINE_STATUS_VALUES",
    "run_analysis_pipeline",
]
