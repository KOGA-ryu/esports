"""One-replay orchestration for resumable shallow engine screening.

Standalone DTO, store, and renderer APIs remain fail-closed and perform their
own complete source replay.  This module is the trusted same-call composition
boundary: it replays an externally supplied event plan once, then uses private
helpers while every derived value remains in the current call.
"""

from __future__ import annotations

from pathlib import Path

from probability_lab.engine_event_plan import EngineEventPlan
from probability_lab.engine_screen_store import (
    _read_completed_engine_screen_request_ids_after_replay,
    _record_engine_screen_batch_after_replay,
    _run_id,
)
from probability_lab.engine_screening import (
    DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY,
    EngineScreenExecutionPolicy,
    EngineScreeningError,
    StockfishScreenEvaluator,
    _bounded_result_mapping_unchecked,
    _derive_engine_screen_batch,
    _derive_engine_screen_work_plan_after_replay,
    _execute_engine_screen_batch_after_replay,
)


def _preflight(
    event_plan: EngineEventPlan,
    *,
    execution_policy: EngineScreenExecutionPolicy,
    batch_index: int,
    engine_path: Path,
    store_path: Path,
) -> None:
    if not isinstance(event_plan, EngineEventPlan):
        raise EngineScreeningError("event_plan must be EngineEventPlan")
    if not isinstance(execution_policy, EngineScreenExecutionPolicy):
        raise EngineScreeningError(
            "execution_policy must be EngineScreenExecutionPolicy"
        )
    execution_policy.__post_init__()
    if type(batch_index) is not int or batch_index < 0:
        raise EngineScreeningError("screen batch_index is invalid")
    for value, label in (
        (engine_path, "engine_path"),
        (store_path, "store_path"),
    ):
        if not isinstance(value, Path) or not value.is_absolute():
            raise EngineScreeningError(f"{label} must be an absolute Path")


def execute_stockfish_screen_batch_workflow(
    event_plan: EngineEventPlan,
    *,
    batch_index: int,
    engine_path: Path,
    store_path: Path,
    execution_policy: EngineScreenExecutionPolicy = (
        DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY
    ),
) -> dict[str, object]:
    """Replay one event plan once, evaluate one batch, and resume atomically."""

    _preflight(
        event_plan,
        execution_policy=execution_policy,
        batch_index=batch_index,
        engine_path=engine_path,
        store_path=store_path,
    )
    event_plan_id = event_plan.plan_id
    return _execute_stockfish_screen_batch_workflow_after_event_replay(
        event_plan,
        event_plan_id=event_plan_id,
        batch_index=batch_index,
        engine_path=engine_path,
        store_path=store_path,
        execution_policy=execution_policy,
    )


def _execute_stockfish_screen_batch_workflow_after_event_replay(
    event_plan: EngineEventPlan,
    *,
    event_plan_id: str,
    batch_index: int,
    engine_path: Path,
    store_path: Path,
    execution_policy: EngineScreenExecutionPolicy,
) -> dict[str, object]:
    """Compose a run whose event plan was replayed earlier in this call."""

    _preflight(
        event_plan,
        execution_policy=execution_policy,
        batch_index=batch_index,
        engine_path=engine_path,
        store_path=store_path,
    )
    work_plan = _derive_engine_screen_work_plan_after_replay(
        event_plan, event_plan_id, execution_policy
    )
    result_mapping: dict[str, object] | None = None
    inserted = 0
    reused = 0
    with StockfishScreenEvaluator._from_replayed_work_plan(
        work_plan, engine_path
    ) as evaluator:
        contract = evaluator.contract
        run_id = _run_id(work_plan, contract)
        completed = _read_completed_engine_screen_request_ids_after_replay(
            store_path, work_plan, contract
        )
        selected = _derive_engine_screen_batch(
            work_plan, batch_index, completed
        )
        if selected.pending_requests:
            result = _execute_engine_screen_batch_after_replay(selected, evaluator)
            result_mapping, _raw = _bounded_result_mapping_unchecked(result)
            run_id, inserted, reused = _record_engine_screen_batch_after_replay(
                store_path, result
            )

    return {
        "engine_processes": 1,
        "result": result_mapping,
        "screening": {
            "batch": selected._mapping_unchecked(),
            "work_plan": work_plan._mapping_unchecked(),
        },
        "store": {
            "completed_before_count": len(completed),
            "inserted_observation_count": inserted,
            "path_published": False,
            "reused_observation_count": reused,
            "run_id": run_id,
        },
        "writes_performed": int(result_mapping is not None),
    }


__all__ = ["execute_stockfish_screen_batch_workflow"]
