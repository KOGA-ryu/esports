"""Read-only reconstruction of one Selective Game Analysis Report v2.

This module is the deliberately narrow store-to-report seam for the selective
deep-engine pipeline.  Callers pin every identity which could otherwise be
ambiguous: one persisted performance run and game, one classification snapshot,
and one engine contract in each dedicated store.  The workflow then rebuilds
each intervening typed object from retained sources; it never accepts a saved
presentation or report JSON artifact as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from probability_lab.classification_evidence import read_classification_evidence
from probability_lab.clock_evidence import (
    ClockEvidenceBatch,
    ClockEvidencePolicy,
    DEFAULT_CLOCK_EVIDENCE_POLICY,
)
from probability_lab.domain import DomainValidationError
from probability_lab.engine_deep_interpretation import (
    DEFAULT_ENGINE_DEEP_INTERPRETATION_POLICY,
    EngineDeepInterpretationPolicy,
    _derive_after_replay as _derive_engine_deep_interpretation_after_replay,
)
from probability_lab.engine_deep_store import (
    _read_engine_deep_evidence_set_after_replay,
)
from probability_lab.engine_episode_plan import (
    DEFAULT_ENGINE_EPISODE_POLICY,
    EngineEpisodePolicy,
    _derive_engine_episode_plan_after_replay,
)
from probability_lab.engine_event_plan import (
    DEFAULT_ENGINE_EVENT_POLICY,
    EngineEventPolicy,
    EngineOpeningPrefixIndex,
    _build_engine_event_plan_mapping,
)
from probability_lab.engine_screen_store import (
    _read_engine_screen_evidence_set_after_replay,
)
from probability_lab.engine_screening import (
    DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY,
    EngineScreenExecutionPolicy,
    _derive_engine_screen_work_plan_after_replay,
)
from probability_lab.opening_classification import OpeningBook
from probability_lab.performance_replay import (
    PerformanceReplayBounds,
    PersistedPerformanceRun,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import is_supported_performance_run_id
from probability_lab.selective_game_presentation import (
    SelectiveGamePresentationContext,
    _build_selective_game_presentation_context_after_replay,
)
from probability_lab.selective_game_report import (
    SelectiveGameAnalysisReport,
    _build_selective_game_analysis_report_with_bytes,
)
from probability_lab.tactical_pgn import (
    TacticalPgnBatch,
    parse_tactical_pgn,
)


SELECTIVE_GAME_REPORT_WORKFLOW_VERSION = "chess-selective-game-report-workflow-v1"
MAX_SELECTIVE_WORKFLOW_TEXT_BYTES = 512

_IDENTITY_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")


class SelectiveGameReportWorkflowError(DomainValidationError):
    """A read-only selective report reconstruction cannot be proved exact."""


def _identity(value: object, label: str) -> str:
    if not isinstance(value, str) or _IDENTITY_RE.fullmatch(value) is None:
        raise SelectiveGameReportWorkflowError(f"{label} is malformed")
    return value


def _source_game_id(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > MAX_SELECTIVE_WORKFLOW_TEXT_BYTES
        or "\x00" in value
        or any(character in "\r\n" for character in value)
    ):
        raise SelectiveGameReportWorkflowError("source game ID is malformed")
    return value


def _direct_regular_path(value: object, label: str) -> Path:
    if not isinstance(value, Path) or not value.is_absolute():
        raise SelectiveGameReportWorkflowError(f"{label} must be an absolute Path")
    try:
        resolved = value.resolve(strict=True)
    except OSError as exc:
        raise SelectiveGameReportWorkflowError(f"{label} does not exist") from exc
    if resolved != value or not resolved.is_file() or resolved.is_symlink():
        raise SelectiveGameReportWorkflowError(
            f"{label} must be a canonical direct regular file"
        )
    return resolved


@dataclass(frozen=True, slots=True)
class SelectiveGameReportWorkflowRequest:
    """Exact retained-input pins for one source-replayed selective report."""

    performance_store_path: Path
    screen_store_path: Path
    deep_store_path: Path
    performance_run_id: str
    source_game_id: str
    classification_evidence_id: str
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

    def __post_init__(self) -> None:
        _direct_regular_path(self.performance_store_path, "performance store path")
        _direct_regular_path(self.screen_store_path, "screen store path")
        _direct_regular_path(self.deep_store_path, "deep store path")
        if not is_supported_performance_run_id(self.performance_run_id):
            raise SelectiveGameReportWorkflowError("performance run ID is malformed")
        _source_game_id(self.source_game_id)
        for value, label in (
            (self.classification_evidence_id, "classification evidence ID"),
            (self.screen_engine_contract_id, "screen engine contract ID"),
            (self.deep_engine_contract_id, "deep engine contract ID"),
        ):
            _identity(value, label)
        if type(self.opening_book) is not OpeningBook:
            raise SelectiveGameReportWorkflowError("opening book is not typed")
        if type(self.opening_index) is not EngineOpeningPrefixIndex:
            raise SelectiveGameReportWorkflowError("opening prefix index is not typed")
        if type(self.engine_source_batch) is not TacticalPgnBatch:
            raise SelectiveGameReportWorkflowError("engine source batch is not typed")
        if type(self.clock_batch) is not ClockEvidenceBatch:
            raise SelectiveGameReportWorkflowError("clock batch is not typed")
        for value, label in (
            (self.event_policy, "event policy"),
            (self.screen_execution_policy, "screen execution policy"),
            (self.episode_policy, "episode policy"),
            (self.interpretation_policy, "interpretation policy"),
            (self.clock_policy, "clock policy"),
            (self.replay_bounds, "performance replay bounds"),
        ):
            try:
                value.__post_init__()
            except (AttributeError, TypeError, ValueError) as exc:
                raise SelectiveGameReportWorkflowError(
                    f"{label} is structurally invalid"
                ) from exc


@dataclass(frozen=True, slots=True)
class _SelectiveGameReportWorkflowResolution:
    """Immediate private orchestration result; it emits no durable claims."""

    source_game_id: str
    performance_run_id: str
    presentation_context: SelectiveGamePresentationContext
    report: SelectiveGameAnalysisReport
    canonical_report_bytes: bytes

    def __post_init__(self) -> None:
        _source_game_id(self.source_game_id)
        if not is_supported_performance_run_id(self.performance_run_id):
            raise SelectiveGameReportWorkflowError("performance run ID is malformed")
        if type(self.presentation_context) is not SelectiveGamePresentationContext:
            raise SelectiveGameReportWorkflowError("presentation context is not typed")
        if type(self.report) is not SelectiveGameAnalysisReport:
            raise SelectiveGameReportWorkflowError("selective report is not typed")
        if self.report.presentation_context is not self.presentation_context:
            raise SelectiveGameReportWorkflowError(
                "selective report does not retain the resolved presentation context"
            )
        if (
            type(self.canonical_report_bytes) is not bytes
            or not self.canonical_report_bytes
        ):
            raise SelectiveGameReportWorkflowError(
                "same-call report bytes are structurally invalid"
            )


@dataclass(frozen=True, slots=True)
class _SelectiveGameEngineLaneResolution:
    """Private same-call engine-lane values shared by single and batch reports."""

    engine_batch: TacticalPgnBatch
    event_plan: object
    event_plan_id: str
    screen_work: object
    screen_evidence: object
    episode_plan: object
    deep_evidence: object
    interpretation: object


def _replay_source_game(
    request: SelectiveGameReportWorkflowRequest,
) -> tuple[PersistedPerformanceRun, object]:
    try:
        runs = read_persisted_performance_runs(
            request.performance_store_path,
            run_ids=(request.performance_run_id,),
            bounds=request.replay_bounds,
        )
    except DomainValidationError as exc:
        raise SelectiveGameReportWorkflowError(
            "performance run retained-source replay failed"
        ) from exc
    if len(runs) != 1 or runs[0].run_id != request.performance_run_id:
        raise SelectiveGameReportWorkflowError(
            "performance run pin did not resolve exactly once"
        )
    selected = tuple(
        item for item in runs[0].games if item.game.source_game_id == request.source_game_id
    )
    if len(selected) != 1:
        raise SelectiveGameReportWorkflowError(
            "performance run does not contain exactly one pinned source game"
        )
    return runs[0], selected[0].game


def _replay_engine_source_batch(
    request: SelectiveGameReportWorkflowRequest,
) -> TacticalPgnBatch:
    """Replay the complete outcome-blind engine PGN slice before source joins."""

    batch = request.engine_source_batch
    replayed = parse_tactical_pgn(
        batch.raw_content,
        source_id=batch.source_id,
        resolved_path=batch.resolved_path,
        max_games=batch.selected_game_count,
        game_offset=batch.game_offset,
    )
    if replayed != batch:
        raise SelectiveGameReportWorkflowError(
            "engine source batch differs from complete raw-PGN replay"
        )
    return replayed


def _resolve_selective_game_engine_lane(
    request: object,
) -> _SelectiveGameEngineLaneResolution:
    """Replay the shared outcome-blind engine lane exactly once in this call."""

    engine_batch = _replay_engine_source_batch(request)  # type: ignore[arg-type]
    event_plan, event_plan_mapping = _build_engine_event_plan_mapping(
        engine_batch.games,
        policy=request.event_policy,  # type: ignore[attr-defined]
        opening_index=request.opening_index,  # type: ignore[attr-defined]
    )
    event_plan_id = str(event_plan_mapping["plan_id"])
    screen_work = _derive_engine_screen_work_plan_after_replay(
        event_plan,
        event_plan_id,
        request.screen_execution_policy,  # type: ignore[attr-defined]
    )
    screen_evidence = _read_engine_screen_evidence_set_after_replay(
        request.screen_store_path,  # type: ignore[attr-defined]
        screen_work,
        engine_contract_id=request.screen_engine_contract_id,  # type: ignore[attr-defined]
    )
    episode_plan = _derive_engine_episode_plan_after_replay(
        screen_evidence,
        request.episode_policy,  # type: ignore[attr-defined]
    )
    deep_evidence = _read_engine_deep_evidence_set_after_replay(
        request.deep_store_path,  # type: ignore[attr-defined]
        episode_plan,
        engine_contract_id=request.deep_engine_contract_id,  # type: ignore[attr-defined]
    )
    interpretation = _derive_engine_deep_interpretation_after_replay(
        deep_evidence,
        request.interpretation_policy,  # type: ignore[attr-defined]
    )
    return _SelectiveGameEngineLaneResolution(
        engine_batch=engine_batch,
        event_plan=event_plan,
        event_plan_id=event_plan_id,
        screen_work=screen_work,
        screen_evidence=screen_evidence,
        episode_plan=episode_plan,
        deep_evidence=deep_evidence,
        interpretation=interpretation,
    )


def _resolve_selective_game_report_workflow(
    request: SelectiveGameReportWorkflowRequest,
) -> _SelectiveGameReportWorkflowResolution:
    """Rebuild one exact context and Report v2 from retained typed evidence.

    The full pinned engine-PGN slice is replayed into the event plan, then the
    exact runs in the dedicated screen and deep stores are read under caller
    pins.  The result contains no serialized presentation/report input.
    """

    if type(request) is not SelectiveGameReportWorkflowRequest:
        raise SelectiveGameReportWorkflowError("workflow request is not typed")
    request.__post_init__()
    try:
        # Selection is structurally outcome-blind: fully replay the engine lane
        # before touching performance outcomes, classifications, or clock facts.
        lane = _resolve_selective_game_engine_lane(request)
        event_plan = lane.event_plan
        interpretation = lane.interpretation

        persisted, source_game = _replay_source_game(request)
        classified = read_classification_evidence(
            request.performance_store_path,
            request.classification_evidence_id,
            book=request.opening_book,
        )
        if not (
            classified.source_run_id == persisted.run_id
            and classified.source_engine_config_id == persisted.engine.config_id
            and classified.source_game_id == source_game.source_game_id
        ):
            raise SelectiveGameReportWorkflowError(
                "classification evidence crosses the pinned performance lineage"
            )

        if event_plan.opening_corpus_id != classified.corpus.corpus_id:
            raise SelectiveGameReportWorkflowError(
                "engine event plan and classification use different opening corpora"
            )
        # Performance source bundles retain the PGN used to derive the engine
        # lineage, but they do not promise clock annotations or TimeControl.
        # A separately retained raw-replayed batch is therefore an explicit
        # typed input.  The presentation replay below proves its Link, players,
        # result, control, SAN/UCI, and all per-ply bindings against this source.
        context = _build_selective_game_presentation_context_after_replay(
            source_game,
            classified,
            clock_batch=request.clock_batch,
            interpretation=interpretation,
            engine_source_batch=request.engine_source_batch,
        )
        report, canonical_report_bytes = (
            _build_selective_game_analysis_report_with_bytes(context)
        )
        return _SelectiveGameReportWorkflowResolution(
            source_game_id=source_game.source_game_id,
            performance_run_id=persisted.run_id,
            presentation_context=context,
            report=report,
            canonical_report_bytes=canonical_report_bytes,
        )
    except SelectiveGameReportWorkflowError:
        raise
    except DomainValidationError as exc:
        raise SelectiveGameReportWorkflowError(
            "selective report retained-input replay failed"
        ) from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise SelectiveGameReportWorkflowError(
            "selective report workflow input is structurally invalid"
        ) from exc


def rebuild_selective_game_analysis_report_from_workflow(
    request: SelectiveGameReportWorkflowRequest,
) -> SelectiveGameAnalysisReport:
    """Return only the freshly reconstructed report for simple consumers."""

    return _resolve_selective_game_report_workflow(request).report


def _rebuild_selective_game_analysis_report_and_bytes_from_workflow(
    request: SelectiveGameReportWorkflowRequest,
) -> tuple[SelectiveGameAnalysisReport, bytes]:
    """Return one report and its immediate private source-replayed byte receipt."""

    resolved = _resolve_selective_game_report_workflow(request)
    return resolved.report, resolved.canonical_report_bytes


__all__ = [
    "MAX_SELECTIVE_WORKFLOW_TEXT_BYTES",
    "SELECTIVE_GAME_REPORT_WORKFLOW_VERSION",
    "SelectiveGameReportWorkflowError",
    "SelectiveGameReportWorkflowRequest",
    "rebuild_selective_game_analysis_report_from_workflow",
]
