"""Read-only run-level reconstruction of selective Report v2 games.

The coordinator shares the expensive outcome-blind engine lane across a bounded
PGN slice, then joins only already-selected tactical occurrences to exact
performance, clock, and opening-classification evidence.  It never starts an
engine, accesses the network, writes a database, or turns absent deep work into
an analytical claim.

Only the individually fail-closed reports are public.  Batch resolutions and
their coverage summary are private, immediate orchestration values: they are
useful to the CLI but cannot be serialized as a durable trust receipt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from probability_lab.classification_evidence import (
    _read_classification_evidence_after_performance_replay,
    resolve_classification_evidence_ids,
)
from probability_lab.clock_evidence import (
    ClockEvidenceBatch,
    ClockEvidencePolicy,
    DEFAULT_CLOCK_EVIDENCE_POLICY,
)
from probability_lab.domain import DomainValidationError
from probability_lab.engine_deep_interpretation import (
    DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY,
    EngineDeepInterpretationPolicy,
)
from probability_lab.engine_episode_plan import (
    DEFAULT_ENGINE_EPISODE_POLICY,
    EngineEpisodePolicy,
)
from probability_lab.engine_event_plan import (
    DEFAULT_ENGINE_EVENT_POLICY,
    EngineEventPolicy,
    EngineOpeningPrefixIndex,
)
from probability_lab.engine_screening import (
    DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY,
    EngineScreenExecutionPolicy,
)
from probability_lab.opening_classification import OpeningBook
from probability_lab.performance_replay import (
    PerformanceReplayBounds,
    PersistedPerformanceRun,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    is_supported_performance_run_id,
)
from probability_lab.selective_game_presentation import (
    _build_selective_game_presentation_context_after_replay,
    _prepare_selective_game_presentation_shared_replay,
)
from probability_lab.selective_game_report import (
    SelectiveGameAnalysisReport,
    _build_selective_game_analysis_report_with_shared_replay_bytes,
)
from probability_lab.selective_game_report_workflow import (
    SelectiveGameReportWorkflowError,
    _direct_regular_path,
    _resolve_selective_game_engine_lane,
)
from probability_lab.tactical_pgn import TacticalPgnBatch


SELECTIVE_ANALYSIS_BATCH_WORKFLOW_VERSION = (
    "chess-selective-analysis-batch-workflow-v2"
)
MAX_SELECTIVE_ANALYSIS_BATCH_GAMES = 200
MAX_SELECTIVE_ANALYSIS_BATCH_REPORTS = 100
MAX_SELECTIVE_ANALYSIS_BATCH_OCCURRENCES = 10_000
MAX_SELECTIVE_ANALYSIS_BATCH_RUNS = 16
_IDENTITY_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")


class SelectiveAnalysisBatchWorkflowError(DomainValidationError):
    """A bounded run-level report reconstruction cannot be proved exact."""


def _strict_int(value: object, label: str, lower: int, upper: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not lower <= value <= upper
    ):
        raise SelectiveAnalysisBatchWorkflowError(
            f"{label} must be an integer from {lower} to {upper}"
        )
    return value


@dataclass(frozen=True, slots=True)
class SelectiveAnalysisBatchBounds:
    """Explicit resource ceiling; exceeding it is an error, never truncation."""

    max_engine_games: int = 100
    max_reports: int = 100
    max_selected_occurrences: int = 10_000

    def __post_init__(self) -> None:
        _strict_int(
            self.max_engine_games,
            "batch max engine games",
            1,
            MAX_SELECTIVE_ANALYSIS_BATCH_GAMES,
        )
        _strict_int(
            self.max_reports,
            "batch max reports",
            1,
            MAX_SELECTIVE_ANALYSIS_BATCH_REPORTS,
        )
        _strict_int(
            self.max_selected_occurrences,
            "batch max selected occurrences",
            1,
            MAX_SELECTIVE_ANALYSIS_BATCH_OCCURRENCES,
        )


def _validate_batch_request_common(value: object) -> None:
    try:
        _direct_regular_path(
            value.performance_store_path, "performance store path"  # type: ignore[attr-defined]
        )
        _direct_regular_path(
            value.screen_store_path, "screen store path"  # type: ignore[attr-defined]
        )
        _direct_regular_path(
            value.deep_store_path, "deep store path"  # type: ignore[attr-defined]
        )
    except DomainValidationError as exc:
        raise SelectiveAnalysisBatchWorkflowError(
            "batch store path is not a canonical direct regular file"
        ) from exc
    for item, expected_type, label in (
        (value.opening_book, OpeningBook, "opening book"),  # type: ignore[attr-defined]
        (
            value.opening_index,  # type: ignore[attr-defined]
            EngineOpeningPrefixIndex,
            "opening prefix index",
        ),
        (
            value.engine_source_batch,  # type: ignore[attr-defined]
            TacticalPgnBatch,
            "engine source batch",
        ),
        (value.clock_batch, ClockEvidenceBatch, "clock batch"),  # type: ignore[attr-defined]
        (value.event_policy, EngineEventPolicy, "event policy"),  # type: ignore[attr-defined]
        (
            value.screen_execution_policy,  # type: ignore[attr-defined]
            EngineScreenExecutionPolicy,
            "screen execution policy",
        ),
        (
            value.episode_policy,  # type: ignore[attr-defined]
            EngineEpisodePolicy,
            "episode policy",
        ),
        (
            value.interpretation_policy,  # type: ignore[attr-defined]
            EngineDeepInterpretationPolicy,
            "interpretation policy",
        ),
        (value.clock_policy, ClockEvidencePolicy, "clock policy"),  # type: ignore[attr-defined]
        (
            value.replay_bounds,  # type: ignore[attr-defined]
            PerformanceReplayBounds,
            "replay bounds",
        ),
        (value.bounds, SelectiveAnalysisBatchBounds, "batch bounds"),  # type: ignore[attr-defined]
    ):
        if type(item) is not expected_type:
            raise SelectiveAnalysisBatchWorkflowError(f"{label} is not typed")
        try:
            item.__post_init__()
        except (AttributeError, TypeError, ValueError) as exc:
            raise SelectiveAnalysisBatchWorkflowError(
                f"{label} is structurally invalid"
            ) from exc
    if value.clock_batch.policy != value.clock_policy:  # type: ignore[attr-defined]
        raise SelectiveAnalysisBatchWorkflowError(
            "clock batch differs from the pinned clock policy"
        )
    if (
        value.engine_source_batch.selected_game_count  # type: ignore[attr-defined]
        > value.bounds.max_engine_games  # type: ignore[attr-defined]
    ):
        raise SelectiveAnalysisBatchWorkflowError(
            "engine source batch exceeds the explicit work bound"
        )


@dataclass(frozen=True, slots=True)
class SelectiveAnalysisBatchWorkflowRequest:
    """Structural retained-input pins for one bounded report batch.

    This request intentionally has no mapping or ID.  It is not evidence and
    cannot emit a validated claim by itself.
    """

    performance_store_path: Path
    screen_store_path: Path
    deep_store_path: Path
    performance_run_id: str
    screen_engine_contract_id: str
    deep_engine_contract_id: str
    opening_book: OpeningBook
    opening_index: EngineOpeningPrefixIndex
    engine_source_batch: TacticalPgnBatch
    clock_batch: ClockEvidenceBatch
    event_policy: EngineEventPolicy = DEFAULT_ENGINE_EVENT_POLICY
    screen_execution_policy: EngineScreenExecutionPolicy = (
        DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY
    )
    episode_policy: EngineEpisodePolicy = DEFAULT_ENGINE_EPISODE_POLICY
    interpretation_policy: EngineDeepInterpretationPolicy = (
        DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY
    )
    clock_policy: ClockEvidencePolicy = DEFAULT_CLOCK_EVIDENCE_POLICY
    replay_bounds: PerformanceReplayBounds = PerformanceReplayBounds()
    bounds: SelectiveAnalysisBatchBounds = SelectiveAnalysisBatchBounds()

    def __post_init__(self) -> None:
        _validate_batch_request_common(self)
        if not is_supported_performance_run_id(self.performance_run_id):
            raise SelectiveAnalysisBatchWorkflowError(
                "performance run ID is malformed"
            )
        for value, label in (
            (self.screen_engine_contract_id, "screen engine contract ID"),
            (self.deep_engine_contract_id, "deep engine contract ID"),
        ):
            if (
                not isinstance(value, str)
                or _IDENTITY_RE.fullmatch(value) is None
            ):
                raise SelectiveAnalysisBatchWorkflowError(f"{label} is malformed")


@dataclass(frozen=True, slots=True)
class SelectiveAnalysisMultiRunWorkflowRequest:
    """Structural exact pins for one engine lane and multiple performance runs."""

    performance_store_path: Path
    screen_store_path: Path
    deep_store_path: Path
    performance_run_ids: tuple[str, ...]
    screen_engine_contract_id: str
    deep_engine_contract_id: str
    opening_book: OpeningBook
    opening_index: EngineOpeningPrefixIndex
    engine_source_batch: TacticalPgnBatch
    clock_batch: ClockEvidenceBatch
    event_policy: EngineEventPolicy = DEFAULT_ENGINE_EVENT_POLICY
    screen_execution_policy: EngineScreenExecutionPolicy = (
        DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY
    )
    episode_policy: EngineEpisodePolicy = DEFAULT_ENGINE_EPISODE_POLICY
    interpretation_policy: EngineDeepInterpretationPolicy = (
        DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY
    )
    clock_policy: ClockEvidencePolicy = DEFAULT_CLOCK_EVIDENCE_POLICY
    replay_bounds: PerformanceReplayBounds = PerformanceReplayBounds()
    bounds: SelectiveAnalysisBatchBounds = SelectiveAnalysisBatchBounds()

    def __post_init__(self) -> None:
        _validate_batch_request_common(self)
        if (
            type(self.performance_run_ids) is not tuple
            or not 1 <= len(self.performance_run_ids) <= MAX_SELECTIVE_ANALYSIS_BATCH_RUNS
            or len(set(self.performance_run_ids)) != len(self.performance_run_ids)
            or any(
                not is_supported_performance_run_id(run_id)
                for run_id in self.performance_run_ids
            )
        ):
            raise SelectiveAnalysisBatchWorkflowError(
                "performance run IDs must be a bounded unique tuple of exact IDs"
            )
        for value, label in (
            (self.screen_engine_contract_id, "screen engine contract ID"),
            (self.deep_engine_contract_id, "deep engine contract ID"),
        ):
            if not isinstance(value, str) or _IDENTITY_RE.fullmatch(value) is None:
                raise SelectiveAnalysisBatchWorkflowError(f"{label} is malformed")


@dataclass(frozen=True, slots=True)
class _StoreIdentity:
    path: Path
    metadata: tuple[int, int, int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _ResolvedBatchReport:
    source_game_id: str
    engine_game_id: str
    performance_run_id: str
    start_time_utc: datetime
    selected_occurrence_count: int
    report: SelectiveGameAnalysisReport
    report_id: str
    canonical_report_bytes: bytes
    sha256: str


@dataclass(frozen=True, slots=True)
class _SelectiveAnalysisBatchResolution:
    reports: tuple[_ResolvedBatchReport, ...]
    clock_evidence_batch_id: str
    event_plan_id: str
    screen_work_plan_id: str
    screen_evidence_set_id: str
    episode_plan_id: str
    deep_evidence_set_id: str
    interpretation_id: str
    engine_game_count: int
    performance_game_count: int
    performance_run_game_counts: tuple[tuple[str, int], ...]
    selected_engine_game_count: int
    selected_occurrence_count: int
    exclusion_counts: tuple[tuple[str, int], ...]
    screen_request_count: int
    screen_observation_count: int
    screen_missing_request_count: int
    deep_request_count: int
    deep_completed_request_count: int
    deep_missing_request_count: int
    interpretation_status_counts: tuple[tuple[str, int], ...]

    def _immediate_audit_mapping(self) -> dict[str, object]:
        """Return a process-local summary, not a content-addressed receipt."""

        blockers = []
        if self.screen_missing_request_count:
            blockers.append("screening_incomplete")
        if self.deep_missing_request_count:
            blockers.append("deep_evidence_incomplete")
        return {
            "blockers": blockers,
            "claim_boundary": {
                "batch_receipt_is_durable_evidence": False,
                "database_writes": 0,
                "engine_processes_started": 0,
                "network_requests": 0,
                "outcomes_used_for_selection": False,
                "reports_are_postgame_descriptive_only": True,
                "unselected_games_are_complete_error_coverage": False,
            },
            "coverage": {
                "deep_completed_request_count": self.deep_completed_request_count,
                "deep_missing_request_count": self.deep_missing_request_count,
                "deep_request_count": self.deep_request_count,
                "engine_game_count": self.engine_game_count,
                "exclusion_counts": dict(self.exclusion_counts),
                "interpretation_status_counts": dict(
                    self.interpretation_status_counts
                ),
                "performance_game_count": self.performance_game_count,
                "performance_run_count": len(self.performance_run_game_counts),
                "performance_run_game_counts": dict(
                    self.performance_run_game_counts
                ),
                "report_count": len(self.reports),
                "screen_missing_request_count": self.screen_missing_request_count,
                "screen_observation_count": self.screen_observation_count,
                "screen_request_count": self.screen_request_count,
                "selected_engine_game_count": self.selected_engine_game_count,
                "selected_occurrence_count": self.selected_occurrence_count,
            },
            "reports": [
                {
                    "byte_count": len(item.canonical_report_bytes),
                    "engine_game_id": item.engine_game_id,
                    "performance_run_id": item.performance_run_id,
                    "report_id": item.report_id,
                    "selected_occurrence_count": item.selected_occurrence_count,
                    "sha256": item.sha256,
                    "source_game_id": item.source_game_id,
                    "start_time_utc": item.start_time_utc.isoformat().replace(
                        "+00:00", "Z"
                    ),
                }
                for item in self.reports
            ],
            "workflow_version": SELECTIVE_ANALYSIS_BATCH_WORKFLOW_VERSION,
        }


def _capture_store(path: Path) -> _StoreIdentity:
    try:
        metadata = os.lstat(path)
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise SelectiveAnalysisBatchWorkflowError(
            "batch source store is unavailable"
        ) from exc
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or resolved != path
    ):
        raise SelectiveAnalysisBatchWorkflowError(
            "batch source store must remain a direct single-link regular file"
        )
    for suffix in ("-wal", "-shm", "-journal"):
        if os.path.lexists(f"{path}{suffix}"):
            raise SelectiveAnalysisBatchWorkflowError(
                "batch source store has a mutable SQLite sidecar"
            )
    return _StoreIdentity(
        path=path,
        metadata=(
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_mode,
            metadata.st_nlink,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        ),
    )


def _capture_stores(request: object) -> tuple[_StoreIdentity, ...]:
    return tuple(
        _capture_store(path)
        for path in (
            request.performance_store_path,  # type: ignore[attr-defined]
            request.screen_store_path,  # type: ignore[attr-defined]
            request.deep_store_path,  # type: ignore[attr-defined]
        )
    )


def _unique_by(items: tuple[object, ...], key_name: str, label: str) -> dict[str, object]:
    output: dict[str, object] = {}
    for item in items:
        key = getattr(item, key_name)
        if not isinstance(key, str) or key in output:
            raise SelectiveAnalysisBatchWorkflowError(
                f"{label} is absent or ambiguous"
            )
        output[key] = item
    return output


def _status_counts(assessments: tuple[object, ...]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for assessment in assessments:
        status = getattr(getattr(assessment, "status"), "value")
        counts[status] = counts.get(status, 0) + 1
    return tuple(sorted(counts.items()))


def _validated_request_run_ids(request: object) -> tuple[str, ...]:
    if type(request) not in (
        SelectiveAnalysisBatchWorkflowRequest,
        SelectiveAnalysisMultiRunWorkflowRequest,
    ):
        raise SelectiveAnalysisBatchWorkflowError("batch request is not typed")
    try:
        request.__post_init__()
    except SelectiveAnalysisBatchWorkflowError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError) as exc:
        raise SelectiveAnalysisBatchWorkflowError(
            "batch request is structurally forged"
        ) from exc
    if type(request) is SelectiveAnalysisBatchWorkflowRequest:
        return (request.performance_run_id,)
    return tuple(sorted(request.performance_run_ids))


def _resolve_selective_analysis_workflow(
    request: object,
) -> _SelectiveAnalysisBatchResolution:
    performance_run_ids = _validated_request_run_ids(request)

    before = _capture_stores(request)
    try:
        # This complete lane is built before reading any performance result.
        lane = _resolve_selective_game_engine_lane(request)
        occurrences = lane.interpretation.occurrences
        if (
            len(occurrences)
            > request.bounds.max_selected_occurrences  # type: ignore[attr-defined]
        ):
            raise SelectiveAnalysisBatchWorkflowError(
                "selected occurrences exceed the explicit work bound"
            )
        selected_engine_ids = tuple(sorted({item.game_id for item in occurrences}))
        occurrence_counts = Counter(item.game_id for item in occurrences)

        runs = read_persisted_performance_runs(
            request.performance_store_path,  # type: ignore[attr-defined]
            run_ids=performance_run_ids,
            bounds=request.replay_bounds,  # type: ignore[attr-defined]
        )
        if tuple(item.run_id for item in runs) != performance_run_ids:
            raise SelectiveAnalysisBatchWorkflowError(
                "performance run pins did not resolve exactly once"
            )

        # Full shared-source replay occurs before any untrusted Link is joined.
        # This receipt is private and cannot be retained by a public report.
        shared_replay = _prepare_selective_game_presentation_shared_replay(
            clock_batch=request.clock_batch,  # type: ignore[attr-defined]
            interpretation=lane.interpretation,
            engine_source_batch=request.engine_source_batch,  # type: ignore[attr-defined]
        )
        engine_claim_by_id = _unique_by(
            lane.engine_batch.link_claims,
            "tactical_match_id",
            "engine Link identity",
        )
        engine_claim_by_url = _unique_by(
            lane.engine_batch.link_claims,
            "claimed_url",
            "engine Link URL",
        )
        del engine_claim_by_url  # uniqueness is the required fact
        clock_claim_by_url = _unique_by(
            request.clock_batch._source_link_claims,  # type: ignore[attr-defined]
            "claimed_url",
            "clock Link URL",
        )
        selected_urls = {
            engine_claim_by_id[engine_game_id].claimed_url
            for engine_game_id in selected_engine_ids
            if engine_game_id in engine_claim_by_id
        }
        performance_by_url: dict[str, tuple[PersistedPerformanceRun, object]] = {}
        for persisted in runs:
            for analysis in persisted.games:
                canonical_url = analysis.game.canonical_game_url
                if canonical_url not in selected_urls:
                    continue
                if canonical_url in performance_by_url:
                    raise SelectiveAnalysisBatchWorkflowError(
                        "performance game URL is absent or ambiguous across pinned runs"
                    )
                performance_by_url[canonical_url] = (persisted, analysis.game)

        exclusion_counts: dict[str, int] = {}

        def exclude(reason: str) -> None:
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1

        candidate_rows: list[
            tuple[datetime, str, str, PersistedPerformanceRun, object]
        ] = []
        for engine_game_id in selected_engine_ids:
            engine_claim = engine_claim_by_id.get(engine_game_id)
            if engine_claim is None:
                exclude("engine_link_missing")
                continue
            canonical_url = engine_claim.claimed_url
            performance_match = performance_by_url.get(canonical_url)
            if performance_match is None:
                exclude("performance_source_missing")
                continue
            if canonical_url not in clock_claim_by_url:
                exclude("clock_link_missing")
                continue
            persisted, performance_game = performance_match
            candidate_rows.append(
                (
                    performance_game.start_time_utc,
                    performance_game.source_game_id,
                    engine_game_id,
                    persisted,
                    performance_game,
                )
            )
        candidate_rows.sort(key=lambda item: (item[0], item[1]))
        if len(candidate_rows) > request.bounds.max_reports:  # type: ignore[attr-defined]
            raise SelectiveAnalysisBatchWorkflowError(
                "candidate reports exceed the explicit work bound"
            )

        source_ids_by_run: dict[str, list[str]] = {
            persisted.run_id: [] for persisted in runs
        }
        for _start, source_game_id, _engine_game_id, persisted, _game in candidate_rows:
            source_ids_by_run[persisted.run_id].append(source_game_id)
        classification_ids: dict[tuple[str, str], str] = {}
        for persisted in runs:
            source_game_ids = tuple(source_ids_by_run[persisted.run_id])
            if not source_game_ids:
                continue
            resolved_ids = resolve_classification_evidence_ids(
                request.performance_store_path,  # type: ignore[attr-defined]
                persisted.run_id,
                source_game_ids,
                book=request.opening_book,  # type: ignore[attr-defined]
            )
            if not set(resolved_ids).issubset(source_game_ids):
                raise SelectiveAnalysisBatchWorkflowError(
                    "classification resolver returned a foreign game"
                )
            for source_game_id, evidence_id in resolved_ids.items():
                classification_ids[(persisted.run_id, source_game_id)] = evidence_id

        reports: list[_ResolvedBatchReport] = []
        for (
            start_time_utc,
            source_game_id,
            engine_game_id,
            persisted,
            source_game,
        ) in candidate_rows:
            classification_id = classification_ids.get(
                (persisted.run_id, source_game_id)
            )
            if classification_id is None:
                exclude("classification_evidence_missing")
                continue
            classified = _read_classification_evidence_after_performance_replay(
                request.performance_store_path,  # type: ignore[attr-defined]
                classification_id,
                book=request.opening_book,  # type: ignore[attr-defined]
                current_run=persisted,
            )
            if not (
                classified.evidence_id == classification_id
                and classified.source_run_id == persisted.run_id
                and classified.source_engine_config_id == persisted.engine.config_id
                and classified.source_game_id == source_game_id
            ):
                raise SelectiveAnalysisBatchWorkflowError(
                    "classification evidence crosses the performance lineage"
                )
            if lane.event_plan.opening_corpus_id != classified.corpus.corpus_id:
                raise SelectiveAnalysisBatchWorkflowError(
                    "engine and classification opening corpora differ"
                )
            context = _build_selective_game_presentation_context_after_replay(
                source_game,
                classified,
                clock_batch=request.clock_batch,  # type: ignore[attr-defined]
                interpretation=lane.interpretation,
                engine_source_batch=request.engine_source_batch,  # type: ignore[attr-defined]
            )
            report, raw = (
                _build_selective_game_analysis_report_with_shared_replay_bytes(
                    context,
                    shared_replay,
                )
            )
            try:
                mapping = json.loads(raw)
                report_id = mapping["report_id"]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise SelectiveAnalysisBatchWorkflowError(
                    "same-call report bytes are structurally invalid"
                ) from exc
            if not isinstance(report_id, str):
                raise SelectiveAnalysisBatchWorkflowError(
                    "same-call report ID is structurally invalid"
                )
            for private_path in (
                request.performance_store_path,  # type: ignore[attr-defined]
                request.screen_store_path,  # type: ignore[attr-defined]
                request.deep_store_path,  # type: ignore[attr-defined]
            ):
                if str(private_path).encode("utf-8") in raw:
                    raise SelectiveAnalysisBatchWorkflowError(
                        "canonical report bytes expose a local store path"
                    )
            reports.append(
                _ResolvedBatchReport(
                    source_game_id=source_game_id,
                    engine_game_id=engine_game_id,
                    performance_run_id=persisted.run_id,
                    start_time_utc=start_time_utc,
                    selected_occurrence_count=occurrence_counts[engine_game_id],
                    report=report,
                    report_id=report_id,
                    canonical_report_bytes=raw,
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
        if len({item.report_id for item in reports}) != len(reports):
            raise SelectiveAnalysisBatchWorkflowError(
                "batch produced an ambiguous duplicate report identity"
            )
        return _SelectiveAnalysisBatchResolution(
            reports=tuple(reports),
            clock_evidence_batch_id=shared_replay.clock_batch_id,
            event_plan_id=lane.event_plan_id,
            screen_work_plan_id=lane.screen_work._work_plan_id_unchecked(),
            screen_evidence_set_id=(
                lane.screen_evidence._evidence_set_id_unchecked()
            ),
            episode_plan_id=lane.episode_plan._plan_id_unchecked(),
            deep_evidence_set_id=(
                lane.deep_evidence._evidence_set_id_unchecked()
            ),
            interpretation_id=(
                lane.interpretation._interpretation_id_unchecked()
            ),
            engine_game_count=len(lane.engine_batch.games),
            performance_game_count=sum(len(item.games) for item in runs),
            performance_run_game_counts=tuple(
                (item.run_id, len(item.games)) for item in runs
            ),
            selected_engine_game_count=len(selected_engine_ids),
            selected_occurrence_count=len(occurrences),
            exclusion_counts=tuple(sorted(exclusion_counts.items())),
            screen_request_count=len(lane.screen_work.requests),
            screen_observation_count=len(lane.screen_evidence.observations),
            screen_missing_request_count=len(lane.screen_evidence.missing_request_ids),
            deep_request_count=len(lane.episode_plan.deep_requests),
            deep_completed_request_count=len(lane.deep_evidence.completed_request_ids),
            deep_missing_request_count=len(lane.deep_evidence.missing_request_ids),
            interpretation_status_counts=_status_counts(
                lane.interpretation.assessments
            ),
        )
    except SelectiveAnalysisBatchWorkflowError:
        raise
    except (SelectiveGameReportWorkflowError, DomainValidationError) as exc:
        raise SelectiveAnalysisBatchWorkflowError(
            "batch retained-source replay failed"
        ) from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SelectiveAnalysisBatchWorkflowError(
            "batch retained inputs are structurally invalid"
        ) from exc
    finally:
        after = _capture_stores(request)
        if after != before:
            raise SelectiveAnalysisBatchWorkflowError(
                "batch source store changed or was rebound during replay"
            )


def _resolve_selective_analysis_batch_workflow(
    request: SelectiveAnalysisBatchWorkflowRequest,
) -> _SelectiveAnalysisBatchResolution:
    if type(request) is not SelectiveAnalysisBatchWorkflowRequest:
        raise SelectiveAnalysisBatchWorkflowError("batch request is not typed")
    return _resolve_selective_analysis_workflow(request)


def _resolve_selective_analysis_multi_run_workflow(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
) -> _SelectiveAnalysisBatchResolution:
    if type(request) is not SelectiveAnalysisMultiRunWorkflowRequest:
        raise SelectiveAnalysisBatchWorkflowError("multi-run request is not typed")
    return _resolve_selective_analysis_workflow(request)


def rebuild_selective_game_analysis_reports_from_batch_workflow(
    request: SelectiveAnalysisBatchWorkflowRequest,
) -> tuple[SelectiveGameAnalysisReport, ...]:
    """Return source-replayed reports in ``(start_time_utc, source_game_id)`` order."""

    return tuple(
        item.report
        for item in _resolve_selective_analysis_batch_workflow(request).reports
    )


def rebuild_selective_game_analysis_reports_from_multi_run_workflow(
    request: SelectiveAnalysisMultiRunWorkflowRequest,
) -> tuple[SelectiveGameAnalysisReport, ...]:
    """Return reports joined across exact runs after one shared engine replay."""

    return tuple(
        item.report
        for item in _resolve_selective_analysis_multi_run_workflow(request).reports
    )


__all__ = [
    "MAX_SELECTIVE_ANALYSIS_BATCH_GAMES",
    "MAX_SELECTIVE_ANALYSIS_BATCH_OCCURRENCES",
    "MAX_SELECTIVE_ANALYSIS_BATCH_RUNS",
    "SELECTIVE_ANALYSIS_BATCH_WORKFLOW_VERSION",
    "SelectiveAnalysisBatchBounds",
    "SelectiveAnalysisBatchWorkflowError",
    "SelectiveAnalysisBatchWorkflowRequest",
    "SelectiveAnalysisMultiRunWorkflowRequest",
    "rebuild_selective_game_analysis_reports_from_batch_workflow",
    "rebuild_selective_game_analysis_reports_from_multi_run_workflow",
]
