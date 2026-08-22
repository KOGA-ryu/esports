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
    build_engine_deep_interpretation,
)
from probability_lab.engine_deep_store import read_engine_deep_evidence_set
from probability_lab.engine_episode_plan import (
    DEFAULT_ENGINE_EPISODE_POLICY,
    EngineEpisodePolicy,
    build_engine_episode_plan,
)
from probability_lab.engine_event_plan import (
    DEFAULT_ENGINE_EVENT_POLICY,
    EngineEventPolicy,
    EngineOpeningPrefixIndex,
    build_engine_event_plan,
)
from probability_lab.engine_screen_store import read_engine_screen_evidence_set
from probability_lab.engine_screening import (
    DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY,
    EngineScreenExecutionPolicy,
    build_engine_screen_work_plan,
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
    build_selective_game_presentation_context,
)
from probability_lab.selective_game_report import (
    SelectiveGameAnalysisReport,
    build_selective_game_analysis_report,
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


def _bind_engine_source_game(
    request: SelectiveGameReportWorkflowRequest,
    *,
    source_game: object,
    engine_batch: TacticalPgnBatch,
) -> None:
    """Bind post-selection engine and clock PGNs to one performance game."""

    canonical_url = source_game.canonical_game_url
    request.clock_batch.to_mapping()
    if request.clock_batch.policy != request.clock_policy:
        raise SelectiveGameReportWorkflowError(
            "clock batch differs from the pinned clock policy"
        )
    engine_claims = tuple(
        item for item in engine_batch.link_claims if item.claimed_url == canonical_url
    )
    clock_claims = tuple(
        item
        for item in request.clock_batch._source_link_claims
        if item.claimed_url == canonical_url
    )
    if len(engine_claims) != 1 or len(clock_claims) != 1:
        raise SelectiveGameReportWorkflowError(
            "engine and clock PGN must each contain one pinned Link claim"
        )
    engine_games = tuple(
        item
        for item in engine_batch.games
        if item.match_id == engine_claims[0].tactical_match_id
    )
    clock_batch = request.clock_batch
    clock_replay = parse_tactical_pgn(
        clock_batch.raw_source_content,
        source_id=clock_batch.source_id,
        resolved_path="replayed-clock-source-pgn",
        max_games=clock_batch.selected_game_count,
        game_offset=clock_batch.game_offset,
    )
    clock_games = tuple(
        item
        for item in clock_replay.games
        if item.match_id == clock_claims[0].tactical_match_id
    )
    clock_evidence_games = tuple(
        item
        for item in clock_batch.games
        if item.source_game_id == clock_claims[0].tactical_match_id
        and item.game_number == clock_claims[0].game_number
    )
    if (
        len(engine_games) != 1
        or len(clock_games) != 1
        or len(clock_evidence_games) != 1
    ):
        raise SelectiveGameReportWorkflowError(
            "engine or clock Link claim does not resolve exactly one selected game"
        )
    engine_game = engine_games[0]
    clock_game = clock_games[0]
    clock_evidence_game = clock_evidence_games[0]
    if not (
        engine_game.white_competitor_id == clock_game.white_competitor_id
        and engine_game.black_competitor_id == clock_game.black_competitor_id
        and engine_game.moves == clock_game.moves
        == tuple(item.uci for item in clock_evidence_game.moves)
        == source_game.uci_game.moves
        and clock_evidence_game.white_name.casefold()
        == source_game.white_username.casefold()
        and clock_evidence_game.black_name.casefold()
        == source_game.black_username.casefold()
    ):
        raise SelectiveGameReportWorkflowError(
            "engine, clock, and performance sources differ on pinned game identity"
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
        engine_batch = _replay_engine_source_batch(request)
        event_plan = build_engine_event_plan(
            engine_batch.games,
            policy=request.event_policy,
            opening_index=request.opening_index,
        )
        screen_work = build_engine_screen_work_plan(
            event_plan,
            execution_policy=request.screen_execution_policy,
        )
        screen_evidence = read_engine_screen_evidence_set(
            request.screen_store_path,
            screen_work,
            engine_contract_id=request.screen_engine_contract_id,
        )
        episode_plan = build_engine_episode_plan(
            screen_evidence,
            policy=request.episode_policy,
        )
        deep_evidence = read_engine_deep_evidence_set(
            request.deep_store_path,
            episode_plan,
            engine_contract_id=request.deep_engine_contract_id,
        )
        interpretation = build_engine_deep_interpretation(
            deep_evidence,
            policy=request.interpretation_policy,
        )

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

        _bind_engine_source_game(
            request, source_game=source_game, engine_batch=engine_batch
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
        context = build_selective_game_presentation_context(
            source_game,
            classified,
            clock_batch=request.clock_batch,
            interpretation=interpretation,
            engine_source_batch=request.engine_source_batch,
        )
        report = build_selective_game_analysis_report(context)
        return _SelectiveGameReportWorkflowResolution(
            source_game_id=source_game.source_game_id,
            performance_run_id=persisted.run_id,
            presentation_context=context,
            report=report,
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


__all__ = [
    "MAX_SELECTIVE_WORKFLOW_TEXT_BYTES",
    "SELECTIVE_GAME_REPORT_WORKFLOW_VERSION",
    "SelectiveGameReportWorkflowError",
    "SelectiveGameReportWorkflowRequest",
    "rebuild_selective_game_analysis_report_from_workflow",
]
