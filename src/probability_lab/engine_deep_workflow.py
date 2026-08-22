"""One-replay orchestration for resumable deep engine request execution.

Public DTO, renderer, and store APIs remain fail-closed.  This module is the
same-call composition seam: an external episode plan is replayed once, then
private helpers select, execute, and atomically resume one fixed batch.
"""

from __future__ import annotations

from pathlib import Path

from probability_lab.engine_deep_execution import (
    DEFAULT_ENGINE_DEEP_EXECUTION_POLICY,
    EngineDeepExecutionError,
    EngineDeepExecutionPolicy,
    StockfishDeepEvaluator,
    _bounded_result_mapping_unchecked,
    _derive_engine_deep_batch_after_replay,
    _execute_engine_deep_batch_after_replay,
)
from probability_lab.engine_deep_store import (
    _canonical_direct_path,
    _read_completed_engine_deep_request_ids_after_replay,
    _record_engine_deep_batch_after_replay,
    _run_id,
)
from probability_lab.engine_episode_plan import (
    EngineEpisodePlan,
    validate_engine_episode_plan,
)


def _preflight(
    episode_plan: EngineEpisodePlan,
    *,
    execution_policy: EngineDeepExecutionPolicy,
    batch_index: int,
    engine_path: Path,
    store_path: Path,
) -> None:
    if not isinstance(episode_plan, EngineEpisodePlan):
        raise EngineDeepExecutionError("episode_plan must be EngineEpisodePlan")
    if not isinstance(execution_policy, EngineDeepExecutionPolicy):
        raise EngineDeepExecutionError(
            "execution_policy must be EngineDeepExecutionPolicy"
        )
    execution_policy.__post_init__()
    if type(batch_index) is not int or batch_index < 0:
        raise EngineDeepExecutionError("deep batch_index is invalid")
    for value, label in (
        (engine_path, "engine_path"),
        (store_path, "store_path"),
    ):
        if not isinstance(value, Path) or not value.is_absolute():
            raise EngineDeepExecutionError(f"{label} must be an absolute Path")
    _canonical_direct_path(store_path)
    if not episode_plan.deep_requests:
        raise EngineDeepExecutionError("episode plan has no deep requests")
    batch_count = (
        len(episode_plan.deep_requests) + execution_policy.request_batch_size - 1
    ) // execution_policy.request_batch_size
    if batch_index >= batch_count:
        raise EngineDeepExecutionError("deep batch_index exceeds the plan")


def execute_stockfish_deep_batch_workflow(
    episode_plan: EngineEpisodePlan,
    *,
    batch_index: int,
    engine_path: Path,
    store_path: Path,
    execution_policy: EngineDeepExecutionPolicy = (
        DEFAULT_ENGINE_DEEP_EXECUTION_POLICY
    ),
) -> dict[str, object]:
    """Replay one episode plan once, evaluate one batch, and resume atomically."""

    _preflight(
        episode_plan,
        execution_policy=execution_policy,
        batch_index=batch_index,
        engine_path=engine_path,
        store_path=store_path,
    )
    validate_engine_episode_plan(episode_plan)
    return _execute_stockfish_deep_batch_workflow_after_episode_replay(
        episode_plan,
        batch_index=batch_index,
        engine_path=engine_path,
        store_path=store_path,
        execution_policy=execution_policy,
    )


def _execute_stockfish_deep_batch_workflow_after_episode_replay(
    episode_plan: EngineEpisodePlan,
    *,
    batch_index: int,
    engine_path: Path,
    store_path: Path,
    execution_policy: EngineDeepExecutionPolicy,
) -> dict[str, object]:
    """Compose a run whose episode plan was replayed earlier in this call."""

    _preflight(
        episode_plan,
        execution_policy=execution_policy,
        batch_index=batch_index,
        engine_path=engine_path,
        store_path=store_path,
    )
    result_mapping: dict[str, object] | None = None
    inserted_requests = 0
    reused_requests = 0
    inserted_lines = 0
    reused_lines = 0
    with StockfishDeepEvaluator._from_replayed_episode_plan(
        episode_plan, engine_path
    ) as evaluator:
        contract = evaluator.contract
        run_id = _run_id(episode_plan, contract)
        completed = _read_completed_engine_deep_request_ids_after_replay(
            store_path, episode_plan, contract
        )
        selected = _derive_engine_deep_batch_after_replay(
            episode_plan,
            batch_index=batch_index,
            completed_request_ids=completed,
            execution_policy=execution_policy,
        )
        if selected.pending_requests:
            result = _execute_engine_deep_batch_after_replay(selected, evaluator)
            result_mapping, _raw = _bounded_result_mapping_unchecked(result)
            (
                run_id,
                inserted_requests,
                reused_requests,
                inserted_lines,
                reused_lines,
            ) = _record_engine_deep_batch_after_replay(store_path, result)

    return {
        "deep_execution": {
            "batch": selected._mapping_unchecked(),
            "episode_plan_id": episode_plan._plan_id_unchecked(),
        },
        "engine_processes": 1,
        "result": result_mapping,
        "store": {
            "completed_before_count": len(completed),
            "inserted_line_count": inserted_lines,
            "inserted_request_count": inserted_requests,
            "path_published": False,
            "reused_line_count": reused_lines,
            "reused_request_count": reused_requests,
            "run_id": run_id,
        },
        "writes_performed": int(result_mapping is not None),
    }


__all__ = ["execute_stockfish_deep_batch_workflow"]
