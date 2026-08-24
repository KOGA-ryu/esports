"""Bounded orchestration for persisted chess analysis evidence."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import islice
import os
from pathlib import Path
import re
import sqlite3
import stat
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from probability_lab.classification_evidence import (
    CLASSIFICATION_EVIDENCE_CONTRACT_VERSION,
    ClassificationEvidenceStore,
    GameClassificationEvidence,
    derive_game_classification_evidence,
)
from probability_lab.chess_classification import CHESS_POSITION_CLASSIFIER_VERSION
from probability_lab.domain import require_nonempty
from probability_lab.move_evidence import MoveEvidenceStore
from probability_lab.move_vocabulary import (
    MoveGameEvidence,
    MoveVocabularyParameters,
    derive_move_game_evidence,
)
from probability_lab.opening_classification import (
    OPENING_CLASSIFIER_VERSION,
    OpeningBook,
)
from probability_lab.performance_replay import (
    MAX_REPLAY_RUN_IDS,
    PerformanceReplayBounds,
    PersistedPerformanceRun,
    read_persisted_performance_runs,
)
from probability_lab.performance import PerformanceGameAnalysis


PIPELINE_STATUS_VALUES = frozenset({"inserted", "existing", "error"})
_MAX_EVIDENCE_ID_BYTES = 512
_MOVE_EVIDENCE_ID_RE = re.compile(r"^move-game-evidence-v1:[0-9a-f]{64}$")
_CLASSIFICATION_EVIDENCE_ID_RE = re.compile(
    r"^game-classification-evidence-v1:[0-9a-f]{64}$"
)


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


@dataclass(frozen=True, slots=True)
class _ExistingEvidenceIndex:
    """Bounded current-policy selectors, not complete evidence validation."""

    move_ids: Mapping[tuple[str, str], str]
    classification_ids: Mapping[tuple[str, str], str]


@dataclass(slots=True)
class _PreparedGameAnalysis:
    """One game's independently prepared layer inputs and eventual audits."""

    source_run_id: str
    source_analysis: PerformanceGameAnalysis
    move_evidence: MoveGameEvidence | None
    classification_evidence: GameClassificationEvidence | None
    move_audit: AnalysisLayerAudit | None
    classification_audit: AnalysisLayerAudit | None


def _regular_database_path(database_path: Path) -> tuple[Path, os.stat_result]:
    try:
        metadata = os.lstat(database_path)
    except (OSError, TypeError) as exc:
        raise AnalysisPipelineError("analysis database does not exist") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise AnalysisPipelineError(
            "analysis database path must be a direct regular file"
        )
    try:
        resolved = database_path.resolve(strict=True)
    except OSError as exc:
        raise AnalysisPipelineError(
            "analysis database path is not canonical"
        ) from exc
    return resolved, metadata


def _selector_index(
    rows: Sequence[sqlite3.Row],
    *,
    expected: frozenset[tuple[str, str]],
    layer: str,
    evidence_id_pattern: re.Pattern[str],
) -> Mapping[tuple[str, str], str]:
    if len(rows) > len(expected):
        raise AnalysisPipelineError(
            f"{layer} evidence selector exceeds selected game coverage"
        )
    resolved: dict[tuple[str, str], str] = {}
    for row in rows:
        try:
            source_run_id = str(row["source_run_id"])
            source_game_id = str(row["source_game_id"])
            evidence_id = str(row["evidence_id"])
            run_bytes = int(row["source_run_id_byte_count"])
            game_bytes = int(row["source_game_id_byte_count"])
            evidence_bytes = int(row["evidence_id_byte_count"])
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise AnalysisPipelineError(
                f"{layer} evidence selector row is malformed"
            ) from exc
        identity = (source_run_id, source_game_id)
        if (
            identity not in expected
            or identity in resolved
            or run_bytes != len(source_run_id.encode("utf-8"))
            or game_bytes != len(source_game_id.encode("utf-8"))
            or evidence_bytes != len(evidence_id.encode("utf-8"))
            or not 1 <= run_bytes <= _MAX_EVIDENCE_ID_BYTES
            or not 1 <= game_bytes <= _MAX_EVIDENCE_ID_BYTES
            or not 1 <= evidence_bytes <= _MAX_EVIDENCE_ID_BYTES
            or evidence_id_pattern.fullmatch(evidence_id) is None
        ):
            raise AnalysisPipelineError(
                f"{layer} evidence selector is contradictory"
            )
        resolved[identity] = evidence_id
    return MappingProxyType(dict(sorted(resolved.items())))


def _prefetch_existing_evidence_ids(
    database_path: Path,
    *,
    persisted_runs: Sequence[PersistedPerformanceRun],
    opening_book: OpeningBook,
    move_vocabulary: MoveVocabularyParameters,
) -> _ExistingEvidenceIndex:
    """Read both exact-policy root selectors in one bounded SQLite snapshot.

    Presence here is only a scheduling hint. The cohort executor performs its
    complete typed source replay before it can return a successful current work
    plan, while every missing layer still uses its transaction-owning store.
    """

    expected = frozenset(
        (persisted.run_id, analysis.game.source_game_id)
        for persisted in persisted_runs
        for analysis in persisted.games
    )
    requested_run_ids = tuple(persisted.run_id for persisted in persisted_runs)
    placeholders = ", ".join("?" for _ in requested_run_ids)
    limit = len(expected) + 1
    resolved_path, before = _regular_database_path(database_path)
    try:
        with closing(
            sqlite3.connect(resolved_path.as_uri() + "?mode=ro", uri=True)
        ) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            move_rows = connection.execute(
                "SELECT substr(source_run_id, 1, 513) AS source_run_id, "
                "length(CAST(source_run_id AS BLOB)) AS source_run_id_byte_count, "
                "substr(source_game_id, 1, 513) AS source_game_id, "
                "length(CAST(source_game_id AS BLOB)) AS source_game_id_byte_count, "
                "substr(evidence_id, 1, 513) AS evidence_id, "
                "length(CAST(evidence_id AS BLOB)) AS evidence_id_byte_count "
                "FROM move_game_evidence_sets_v1 WHERE vocabulary_id = ? "
                f"AND source_run_id IN ({placeholders}) "
                "ORDER BY source_run_id, source_game_id, evidence_id LIMIT ?",
                (move_vocabulary.vocabulary_id, *requested_run_ids, limit),
            ).fetchall()
            classification_rows = connection.execute(
                "SELECT substr(source_run_id, 1, 513) AS source_run_id, "
                "length(CAST(source_run_id AS BLOB)) AS source_run_id_byte_count, "
                "substr(source_game_id, 1, 513) AS source_game_id, "
                "length(CAST(source_game_id AS BLOB)) AS source_game_id_byte_count, "
                "substr(evidence_id, 1, 513) AS evidence_id, "
                "length(CAST(evidence_id AS BLOB)) AS evidence_id_byte_count "
                "FROM game_classification_evidence_sets_v1 "
                "WHERE contract_version = ? AND opening_corpus_id = ? "
                "AND position_classifier_version = ? "
                "AND opening_classifier_version = ? "
                f"AND source_run_id IN ({placeholders}) "
                "ORDER BY source_run_id, source_game_id, evidence_id LIMIT ?",
                (
                    CLASSIFICATION_EVIDENCE_CONTRACT_VERSION,
                    opening_book.corpus_id,
                    CHESS_POSITION_CLASSIFIER_VERSION,
                    OPENING_CLASSIFIER_VERSION,
                    *requested_run_ids,
                    limit,
                ),
            ).fetchall()
            connection.commit()
    except sqlite3.Error as exc:
        raise AnalysisPipelineError("existing evidence prefetch failed") from exc
    try:
        after = os.lstat(database_path)
    except OSError as exc:
        raise AnalysisPipelineError(
            "analysis database path changed during evidence prefetch"
        ) from exc
    if (
        stat.S_ISLNK(after.st_mode)
        or not stat.S_ISREG(after.st_mode)
        or (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_uid,
            before.st_gid,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        != (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_uid,
            after.st_gid,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
    ):
        raise AnalysisPipelineError(
            "analysis database path changed during evidence prefetch"
        )
    return _ExistingEvidenceIndex(
        move_ids=_selector_index(
            move_rows,
            expected=expected,
            layer="move-vocabulary",
            evidence_id_pattern=_MOVE_EVIDENCE_ID_RE,
        ),
        classification_ids=_selector_index(
            classification_rows,
            expected=expected,
            layer="classification",
            evidence_id_pattern=_CLASSIFICATION_EVIDENCE_ID_RE,
        ),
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
    not provide across the two independently append-only stores. An
    ``existing`` audit has been reconstructed from its exact performance source
    and passed through the established idempotent store validation.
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
    existing = _prefetch_existing_evidence_ids(
        database_path,
        persisted_runs=persisted_runs,
        opening_book=opening_book,
        move_vocabulary=move_vocabulary,
    )

    audits: list[AnalysisGameAudit] = []
    for persisted in persisted_runs:
        prepared: list[_PreparedGameAnalysis] = []
        for analysis in persisted.games:
            source_game_id = analysis.game.source_game_id
            identity = (persisted.run_id, source_game_id)
            existing_move_id = existing.move_ids.get(identity)
            existing_classification_id = existing.classification_ids.get(identity)

            baseline_move: MoveGameEvidence | None = None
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
                move_present = existing_move_id == baseline_move.evidence_id
            except Exception as exc:
                move_prepare_error = exc

            baseline_classification: GameClassificationEvidence | None = None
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
                classification_present = (
                    existing_classification_id
                    == baseline_classification.evidence_id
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

            move_evidence = baseline_move
            move_audit: AnalysisLayerAudit | None = None
            if move_prepare_error is not None:
                move_audit = _error_audit(
                    "move_vocabulary",
                    move_prepare_error,
                    baseline_move.evidence_id if baseline_move is not None else None,
                )
            elif baseline_move is not None and not move_present:
                if clock_error is not None:
                    move_audit = _error_audit(
                        "move_vocabulary",
                        clock_error,
                        baseline_move.evidence_id,
                    )
                else:
                    try:
                        move_evidence = replace(
                            baseline_move, derived_at_utc=derived_at
                        )
                    except Exception as exc:
                        move_audit = _error_audit(
                            "move_vocabulary",
                            exc,
                            baseline_move.evidence_id,
                        )

            classification_evidence = baseline_classification
            classification_audit: AnalysisLayerAudit | None = None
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
            elif baseline_classification is not None and not classification_present:
                if clock_error is not None:
                    classification_audit = _error_audit(
                        "chess_classification",
                        clock_error,
                        baseline_classification.evidence_id,
                    )
                else:
                    try:
                        classification_evidence = replace(
                            baseline_classification,
                            derived_at_utc=derived_at,
                        )
                    except Exception as exc:
                        classification_audit = _error_audit(
                            "chess_classification",
                            exc,
                            baseline_classification.evidence_id,
                        )

            prepared.append(
                _PreparedGameAnalysis(
                    source_run_id=persisted.run_id,
                    source_analysis=analysis,
                    move_evidence=move_evidence,
                    classification_evidence=classification_evidence,
                    move_audit=move_audit,
                    classification_audit=classification_audit,
                )
            )

        move_candidates = tuple(
            item for item in prepared
            if item.move_audit is None and item.move_evidence is not None
        )

        def record_move_candidates(recorder: MoveEvidenceStore) -> None:
            for item in move_candidates:
                evidence = item.move_evidence
                if evidence is None:
                    raise AnalysisPipelineError(
                        "prepared move evidence unexpectedly disappeared"
                    )
                try:
                    counts = recorder.record(evidence)
                    item.move_audit = _success_audit(
                        "move_vocabulary",
                        evidence.evidence_id,
                        counts,
                        "evidence_set",
                    )
                except Exception as exc:
                    item.move_audit = _error_audit(
                        "move_vocabulary", exc, evidence.evidence_id
                    )

        if move_candidates:
            if persisted.source_receipt is None:
                record_move_candidates(move_store)
            else:
                try:
                    with move_store._validated_run_batch(
                        tuple(
                            item.move_evidence
                            for item in move_candidates
                            if item.move_evidence is not None
                        )
                    ) as batch:
                        record_move_candidates(batch)
                except Exception as exc:
                    for item in move_candidates:
                        evidence = item.move_evidence
                        item.move_audit = _error_audit(
                            "move_vocabulary",
                            exc,
                            evidence.evidence_id if evidence is not None else None,
                        )

        classification_candidates = tuple(
            item
            for item in prepared
            if item.classification_audit is None
            and item.classification_evidence is not None
        )

        def record_classification_candidates(
            recorder: ClassificationEvidenceStore,
        ) -> None:
            for item in classification_candidates:
                evidence = item.classification_evidence
                if evidence is None:
                    raise AnalysisPipelineError(
                        "prepared classification evidence unexpectedly disappeared"
                    )
                try:
                    counts = recorder.record(
                        evidence,
                        source_analysis=item.source_analysis,
                        book=opening_book,
                    )
                    item.classification_audit = _success_audit(
                        "chess_classification",
                        evidence.evidence_id,
                        counts,
                        "evidence_set",
                    )
                except Exception as exc:
                    item.classification_audit = _error_audit(
                        "chess_classification", exc, evidence.evidence_id
                    )

        if classification_candidates:
            if persisted.source_receipt is None:
                record_classification_candidates(classification_store)
            else:
                try:
                    with classification_store._validated_run_batch(
                        tuple(
                            (
                                item.classification_evidence,
                                item.source_analysis,
                            )
                            for item in classification_candidates
                            if item.classification_evidence is not None
                        ),
                        book=opening_book,
                    ) as batch:
                        record_classification_candidates(batch)
                except Exception as exc:
                    for item in classification_candidates:
                        evidence = item.classification_evidence
                        item.classification_audit = _error_audit(
                            "chess_classification",
                            exc,
                            evidence.evidence_id if evidence is not None else None,
                        )

        for item in prepared:
            move_audit = item.move_audit
            classification_audit = item.classification_audit
            if move_audit is None or classification_audit is None:
                raise AnalysisPipelineError(
                    "prepared analysis did not produce both layer audits"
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
                    source_run_id=item.source_run_id,
                    source_game_id=item.source_analysis.game.source_game_id,
                    status=status,
                    move_vocabulary=move_audit,
                    chess_classification=classification_audit,
                )
            )

    try:
        final_persisted_runs = read_persisted_performance_runs(
            database_path, run_ids=requested, bounds=replay_bounds
        )
    except Exception as exc:
        raise AnalysisPipelineError(
            "performance sources changed during analysis persistence"
        ) from exc
    if final_persisted_runs != persisted_runs:
        raise AnalysisPipelineError(
            "performance sources changed during analysis persistence"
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
