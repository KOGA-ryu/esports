"""Replay-bound, resumable-batch planning for shallow engine screening.

The module separates deterministic request selection from engine execution.
Building and selecting work starts no process and writes no file.  A typed
evaluator seam permits fake-engine tests now and a persisted Stockfish runner
in the following checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from itertools import islice
import math
from pathlib import Path
import re
from typing import Final, Iterable, Protocol, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.engine_event_plan import (
    MAX_ENGINE_PLAN_NODES,
    EngineEventPlan,
    EnginePrefixNode,
    validate_engine_event_plan,
)
from probability_lab.stockfish import (
    MATE_NUMERIC_CP,
    STOCKFISH_ADAPTER_VERSION,
    EngineIdentity,
    PositionEvaluation,
    StockfishConfig,
    StockfishProtocolError,
    StockfishRunner,
)


ENGINE_SCREEN_EXECUTION_POLICY_VERSION: Final = (
    "chess-engine-screen-execution-policy-v1"
)
ENGINE_SCREEN_REQUEST_VERSION: Final = "chess-engine-screen-request-v1"
ENGINE_SCREEN_WORK_PLAN_VERSION: Final = "chess-engine-screen-work-plan-v1"
ENGINE_SCREEN_BATCH_VERSION: Final = "chess-engine-screen-batch-v1"
ENGINE_SCREEN_SELECTION_VERSION: Final = "chess-engine-screen-selection-v1"
ENGINE_SCREEN_ENGINE_CONTRACT_VERSION: Final = (
    "chess-engine-screen-contract-v1"
)
ENGINE_SCREEN_OBSERVATION_VERSION: Final = "chess-engine-screen-observation-v1"
ENGINE_SCREEN_BATCH_RESULT_VERSION: Final = "chess-engine-screen-batch-result-v1"
ENGINE_SCREEN_EVIDENCE_SET_VERSION: Final = "chess-engine-screen-evidence-set-v1"

MAX_ENGINE_SCREEN_BATCH_SIZE: Final = 2_048
MAX_ENGINE_SCREEN_PV_PLIES: Final = 256
MAX_ENGINE_SCREEN_RESULT_BYTES: Final = 8 * 1024 * 1024
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")
_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_SCREEN_REASONS = frozenset(
    {"nonforced_decision_after", "nonforced_decision_before"}
)


class EngineScreeningError(DomainValidationError):
    """The screening policy, request selection, or result is invalid."""


def _strict_int(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EngineScreeningError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise EngineScreeningError(f"{label} is malformed")
    return value


def _text(value: object, label: str, maximum_bytes: int = 512) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > maximum_bytes
        or any(character in value for character in "\r\n\x00")
    ):
        raise EngineScreeningError(f"{label} is missing or exceeds its bound")
    return value


def _typed_revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except EngineScreeningError:
        raise
    except (AttributeError, TypeError, ValueError):
        raise EngineScreeningError(f"{label} is structurally invalid") from None


def _ordered_digest(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _validate_fen(fen: object, ply: int, side_to_move: str) -> str:
    if (
        not isinstance(fen, str)
        or not fen
        or len(fen.encode("utf-8")) > 256
        or any(character in fen for character in "\r\n\x00")
    ):
        raise EngineScreeningError("screen request FEN is malformed")
    fields = fen.split()
    if len(fields) != 6 or fields[1] not in {"w", "b"}:
        raise EngineScreeningError("screen request FEN is malformed")
    try:
        fullmove = int(fields[5])
    except ValueError:
        raise EngineScreeningError("screen request FEN fullmove is malformed") from None
    fen_ply = (fullmove - 1) * 2 + (0 if fields[1] == "w" else 1)
    expected_side = "white" if fields[1] == "w" else "black"
    if fullmove < 1 or fen_ply != ply or expected_side != side_to_move:
        raise EngineScreeningError("screen request FEN disagrees with ply or side")
    return fen


@dataclass(frozen=True, slots=True)
class EngineScreenExecutionPolicy:
    """Operational choices that may affect reproducibility or restart shape."""

    hash_mebibytes: int = 16
    timeout_milliseconds: int = 30_000
    request_batch_size: int = 256
    threads: int = 1
    clear_hash_between_requests: bool = True
    show_wdl: bool = True
    contract_version: str = ENGINE_SCREEN_EXECUTION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != ENGINE_SCREEN_EXECUTION_POLICY_VERSION:
            raise EngineScreeningError("screen execution policy version is unsupported")
        _strict_int(self.hash_mebibytes, "screen hash_mebibytes", 1, 1_024)
        _strict_int(
            self.timeout_milliseconds,
            "screen timeout_milliseconds",
            2_000,
            120_000,
        )
        _strict_int(
            self.request_batch_size,
            "screen request_batch_size",
            1,
            MAX_ENGINE_SCREEN_BATCH_SIZE,
        )
        if self.threads != 1:
            raise EngineScreeningError("screen execution requires exactly one thread")
        if self.clear_hash_between_requests is not True or self.show_wdl is not True:
            raise EngineScreeningError(
                "screen execution requires hash reset and UCI WDL for every request"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "clear_hash_between_requests": self.clear_hash_between_requests,
            "contract_version": self.contract_version,
            "hash_mebibytes": self.hash_mebibytes,
            "request_batch_size": self.request_batch_size,
            "show_wdl": self.show_wdl,
            "threads": self.threads,
            "timeout_milliseconds": self.timeout_milliseconds,
        }

    @property
    def policy_id(self) -> str:
        _typed_revalidate(self, "screen execution policy")
        return semantic_id(
            ENGINE_SCREEN_EXECUTION_POLICY_VERSION, self._content_mapping()
        )

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY = EngineScreenExecutionPolicy()


@dataclass(frozen=True, slots=True)
class EngineScreenRequest:
    request_id: str
    event_plan_id: str
    screening_set_id: str
    node_id: str
    node_receipt_id: str
    position_id: str
    replay_state_id: str
    fen: str
    side_to_move: str
    ply: int
    representative_game_id: str
    representative_game_contract_id: str
    screen_game_ids: tuple[str, ...]
    screen_reasons: tuple[str, ...]
    node_limit: int

    def __post_init__(self) -> None:
        for value, label in (
            (self.request_id, "screen request_id"),
            (self.event_plan_id, "screen event_plan_id"),
            (self.screening_set_id, "screen screening_set_id"),
            (self.node_id, "screen node_id"),
            (self.node_receipt_id, "screen node_receipt_id"),
            (self.position_id, "screen position_id"),
            (self.replay_state_id, "screen replay_state_id"),
            (self.representative_game_contract_id, "screen game_contract_id"),
        ):
            _identifier(value, label)
        _strict_int(self.ply, "screen request ply", 0, 700)
        _strict_int(self.node_limit, "screen request node_limit", 1_000, 1_000_000)
        if self.side_to_move not in {"white", "black"}:
            raise EngineScreeningError("screen request side_to_move is invalid")
        _validate_fen(self.fen, self.ply, self.side_to_move)
        _text(self.representative_game_id, "screen representative_game_id")
        if (
            type(self.screen_game_ids) is not tuple
            or not self.screen_game_ids
            or tuple(sorted(set(self.screen_game_ids))) != self.screen_game_ids
            or self.representative_game_id != self.screen_game_ids[0]
        ):
            raise EngineScreeningError("screen request game IDs are not canonical")
        for game_id in self.screen_game_ids:
            _text(game_id, "screen game_id")
        if (
            type(self.screen_reasons) is not tuple
            or not self.screen_reasons
            or tuple(sorted(set(self.screen_reasons))) != self.screen_reasons
            or any(reason not in _SCREEN_REASONS for reason in self.screen_reasons)
        ):
            raise EngineScreeningError("screen request reasons are not canonical")
        if self.request_id != semantic_id(
            ENGINE_SCREEN_REQUEST_VERSION, self._identity_mapping()
        ):
            raise EngineScreeningError("screen request identity is inconsistent")

    def _identity_mapping(self) -> dict[str, object]:
        return {
            "event_plan_id": self.event_plan_id,
            "fen": self.fen,
            "node_id": self.node_id,
            "node_limit": self.node_limit,
            "node_receipt_id": self.node_receipt_id,
            "ply": self.ply,
            "position_id": self.position_id,
            "replay_state_id": self.replay_state_id,
            "representative_game_contract_id": self.representative_game_contract_id,
            "representative_game_id": self.representative_game_id,
            "screen_game_ids": list(self.screen_game_ids),
            "screen_reasons": list(self.screen_reasons),
            "screening_set_id": self.screening_set_id,
            "side_to_move": self.side_to_move,
        }

    def _summary_mapping(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "ply": self.ply,
            "representative_game_id": self.representative_game_id,
            "request_id": self.request_id,
            "screen_game_count": len(self.screen_game_ids),
            "screen_reasons": list(self.screen_reasons),
        }


def _request_from_node(
    *,
    node: EnginePrefixNode,
    event_plan_id: str,
    screening_set_id: str,
    game_contract_ids: dict[str, str],
    node_limit: int,
) -> EngineScreenRequest:
    representative_game_id = node.screen_game_ids[0]
    node_receipt_id = node._content_receipt_id_unchecked()
    content = {
        "event_plan_id": event_plan_id,
        "fen": node.fen,
        "node_id": node.node_id,
        "node_limit": node_limit,
        "node_receipt_id": node_receipt_id,
        "ply": node.ply,
        "position_id": node.position_id,
        "replay_state_id": node.replay_state_id,
        "representative_game_contract_id": game_contract_ids[
            representative_game_id
        ],
        "representative_game_id": representative_game_id,
        "screen_game_ids": list(node.screen_game_ids),
        "screen_reasons": list(node.screen_reasons),
        "screening_set_id": screening_set_id,
        "side_to_move": node.side_to_move,
    }
    return EngineScreenRequest(
        request_id=semantic_id(ENGINE_SCREEN_REQUEST_VERSION, content),
        event_plan_id=event_plan_id,
        screening_set_id=screening_set_id,
        node_id=node.node_id,
        node_receipt_id=node_receipt_id,
        position_id=node.position_id,
        replay_state_id=node.replay_state_id,
        fen=node.fen,
        side_to_move=node.side_to_move,
        ply=node.ply,
        representative_game_id=representative_game_id,
        representative_game_contract_id=game_contract_ids[
            representative_game_id
        ],
        screen_game_ids=node.screen_game_ids,
        screen_reasons=node.screen_reasons,
        node_limit=node_limit,
    )


@dataclass(frozen=True, slots=True)
class EngineScreenWorkPlan:
    event_plan_id: str
    screening_set_id: str
    execution_policy: EngineScreenExecutionPolicy
    requests: tuple[EngineScreenRequest, ...]
    _event_plan: EngineEventPlan = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        _identifier(self.event_plan_id, "screen work event_plan_id")
        _identifier(self.screening_set_id, "screen work screening_set_id")
        if not isinstance(self.execution_policy, EngineScreenExecutionPolicy):
            raise EngineScreeningError("screen work execution policy is not typed")
        _typed_revalidate(self.execution_policy, "screen work execution policy")
        if (
            type(self.requests) is not tuple
            or not self.requests
            or len(self.requests) > MAX_ENGINE_PLAN_NODES
            or tuple(item.node_id for item in self.requests)
            != tuple(sorted(item.node_id for item in self.requests))
        ):
            raise EngineScreeningError("screen work requests are not canonical")
        if len({item.request_id for item in self.requests}) != len(self.requests):
            raise EngineScreeningError("screen work repeats request identities")
        if len({item.node_id for item in self.requests}) != len(self.requests):
            raise EngineScreeningError("screen work repeats node identities")
        for item in self.requests:
            if not isinstance(item, EngineScreenRequest):
                raise EngineScreeningError("screen work request is not typed")
            _typed_revalidate(item, "screen work request")
            if (
                item.event_plan_id != self.event_plan_id
                or item.screening_set_id != self.screening_set_id
            ):
                raise EngineScreeningError("screen work request has foreign lineage")
        if not isinstance(self._event_plan, EngineEventPlan):
            raise EngineScreeningError("screen work retained event plan is not typed")

    def _content_mapping_unchecked(self) -> dict[str, object]:
        request_ids = tuple(item.request_id for item in self.requests)
        return {
            "claim_boundary": {
                "construction_requires_event_plan_source_replay": True,
                "deep_analysis_performed": False,
                "engine_process_started": False,
                "engine_results_present": False,
                "event_plan_source_replayed": True,
                "network_accessed": False,
                "outcomes_used": False,
                "persistence_performed": False,
            },
            "contract_version": ENGINE_SCREEN_WORK_PLAN_VERSION,
            "event_plan_id": self.event_plan_id,
            "execution_policy": self.execution_policy.to_mapping(),
            "ordered_request_id_digest": _ordered_digest(request_ids),
            "request_count": len(self.requests),
            "screening_set_id": self.screening_set_id,
        }

    def _work_plan_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_SCREEN_WORK_PLAN_VERSION, self._content_mapping_unchecked()
        )

    def _mapping_unchecked(self) -> dict[str, object]:
        return {
            "work_plan_id": self._work_plan_id_unchecked(),
            **self._content_mapping_unchecked(),
        }

    @property
    def work_plan_id(self) -> str:
        validate_engine_screen_work_plan(self)
        return self._work_plan_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_screen_work_plan(self)
        return self._mapping_unchecked()


def _derive_engine_screen_work_plan(
    event_plan: EngineEventPlan,
    execution_policy: EngineScreenExecutionPolicy,
) -> EngineScreenWorkPlan:
    event_plan_id = event_plan.plan_id
    return _derive_engine_screen_work_plan_after_replay(
        event_plan, event_plan_id, execution_policy
    )


def _derive_engine_screen_work_plan_after_replay(
    event_plan: EngineEventPlan,
    event_plan_id: str,
    execution_policy: EngineScreenExecutionPolicy,
) -> EngineScreenWorkPlan:
    """Derive requests after the caller completed event-plan replay."""

    _identifier(event_plan_id, "screen event_plan_id")
    _typed_revalidate(execution_policy, "screen execution policy")
    contracts = {
        item.match_id: item.game_contract_id for item in event_plan.game_contracts
    }
    requests = tuple(
        sorted(
            (
                _request_from_node(
                    node=node,
                    event_plan_id=event_plan_id,
                    screening_set_id=event_plan.screening_set_id,
                    game_contract_ids=contracts,
                    node_limit=event_plan.policy.screen_search_nodes_per_position,
                )
                for node in event_plan.nodes
                if node.screen_status == "screen_required"
            ),
            key=lambda item: item.node_id,
        )
    )
    if len(requests) != event_plan.coverage.unique_screen_nodes:
        raise EngineScreeningError("screen request count disagrees with event coverage")
    return EngineScreenWorkPlan(
        event_plan_id=event_plan_id,
        screening_set_id=event_plan.screening_set_id,
        execution_policy=execution_policy,
        requests=requests,
        _event_plan=event_plan,
    )


def build_engine_screen_work_plan(
    event_plan: EngineEventPlan,
    *,
    execution_policy: EngineScreenExecutionPolicy = (
        DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY
    ),
) -> EngineScreenWorkPlan:
    """Source-replay one event plan into canonical unique-node requests."""

    if not isinstance(event_plan, EngineEventPlan):
        raise EngineScreeningError("event_plan must be EngineEventPlan")
    if not isinstance(execution_policy, EngineScreenExecutionPolicy):
        raise EngineScreeningError(
            "execution_policy must be EngineScreenExecutionPolicy"
        )
    return _derive_engine_screen_work_plan(event_plan, execution_policy)


def validate_engine_screen_work_plan(work_plan: EngineScreenWorkPlan) -> None:
    if not isinstance(work_plan, EngineScreenWorkPlan):
        raise EngineScreeningError("work_plan must be EngineScreenWorkPlan")
    try:
        work_plan.__post_init__()
        expected = _derive_engine_screen_work_plan(
            work_plan._event_plan, work_plan.execution_policy
        )
    except EngineScreeningError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineScreeningError("screen work plan is structurally forged") from None
    for name in ("event_plan_id", "screening_set_id", "requests"):
        if getattr(work_plan, name) != getattr(expected, name):
            raise EngineScreeningError(
                f"screen work {name} disagrees with complete event-plan replay"
            )


@dataclass(frozen=True, slots=True)
class EngineScreenBatch:
    work_plan: EngineScreenWorkPlan
    batch_index: int
    requests: tuple[EngineScreenRequest, ...]
    completed_request_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.work_plan, EngineScreenWorkPlan):
            raise EngineScreeningError("screen batch work plan is not typed")
        _strict_int(self.batch_index, "screen batch_index", 0, MAX_ENGINE_PLAN_NODES)
        if (
            type(self.requests) is not tuple
            or not self.requests
            or len(self.requests) > self.work_plan.execution_policy.request_batch_size
            or tuple(item.node_id for item in self.requests)
            != tuple(sorted(item.node_id for item in self.requests))
        ):
            raise EngineScreeningError("screen batch requests are not canonical")
        for item in self.requests:
            if not isinstance(item, EngineScreenRequest):
                raise EngineScreeningError("screen batch request is not typed")
            _typed_revalidate(item, "screen batch request")
        if (
            type(self.completed_request_ids) is not tuple
            or tuple(sorted(set(self.completed_request_ids)))
            != self.completed_request_ids
            or not set(self.completed_request_ids)
            <= {item.request_id for item in self.requests}
        ):
            raise EngineScreeningError("screen completed request IDs are not canonical")
        for request_id in self.completed_request_ids:
            _identifier(request_id, "screen completed request_id")

    @property
    def pending_requests(self) -> tuple[EngineScreenRequest, ...]:
        completed = set(self.completed_request_ids)
        return tuple(
            request for request in self.requests if request.request_id not in completed
        )

    def _batch_content_unchecked(self) -> dict[str, object]:
        return {
            "batch_index": self.batch_index,
            "full_request_count": len(self.requests),
            "ordered_full_request_id_digest": _ordered_digest(
                tuple(item.request_id for item in self.requests)
            ),
            "work_plan_id": self.work_plan._work_plan_id_unchecked(),
        }

    def _batch_id_unchecked(self) -> str:
        return semantic_id(ENGINE_SCREEN_BATCH_VERSION, self._batch_content_unchecked())

    def _selection_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_SCREEN_SELECTION_VERSION,
            {
                "batch_id": self._batch_id_unchecked(),
                "completed_request_ids": list(self.completed_request_ids),
                "ordered_pending_request_id_digest": _ordered_digest(
                    tuple(item.request_id for item in self.pending_requests)
                ),
            },
        )

    @property
    def batch_id(self) -> str:
        validate_engine_screen_batch(self)
        return self._batch_id_unchecked()

    @property
    def selection_id(self) -> str:
        validate_engine_screen_batch(self)
        return self._selection_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_screen_batch(self)
        return self._mapping_unchecked()

    def _mapping_unchecked(self) -> dict[str, object]:
        return {
            "batch_id": self._batch_id_unchecked(),
            "batch_index": self.batch_index,
            "completed_request_ids": list(self.completed_request_ids),
            "completed_request_count": len(self.completed_request_ids),
            "contract_version": ENGINE_SCREEN_BATCH_VERSION,
            "pending_request_count": len(self.pending_requests),
            "requests": [item._summary_mapping() for item in self.requests],
            "selection_id": self._selection_id_unchecked(),
            "work_plan_id": self.work_plan._work_plan_id_unchecked(),
        }


def _derive_engine_screen_batch(
    work_plan: EngineScreenWorkPlan,
    batch_index: int,
    completed_request_ids: Sequence[str],
) -> EngineScreenBatch:
    batch_size = work_plan.execution_policy.request_batch_size
    batch_count = math.ceil(len(work_plan.requests) / batch_size)
    _strict_int(batch_index, "screen batch_index", 0, max(0, batch_count - 1))
    if isinstance(completed_request_ids, (str, bytes)):
        raise EngineScreeningError("completed request IDs must be a sequence")
    try:
        raw_completed = tuple(completed_request_ids)
    except TypeError:
        raise EngineScreeningError(
            "completed request IDs must be a sequence"
        ) from None
    if len(raw_completed) > len(work_plan.requests):
        raise EngineScreeningError("completed request IDs exceed the work plan")
    completed = tuple(sorted(set(raw_completed)))
    if len(completed) != len(raw_completed):
        raise EngineScreeningError("completed request IDs contain duplicates")
    known = {item.request_id for item in work_plan.requests}
    if any(not isinstance(item, str) or item not in known for item in completed):
        raise EngineScreeningError("completed request IDs contain foreign work")
    start = batch_index * batch_size
    requests = work_plan.requests[start : start + batch_size]
    in_batch = {item.request_id for item in requests}
    return EngineScreenBatch(
        work_plan=work_plan,
        batch_index=batch_index,
        requests=requests,
        completed_request_ids=tuple(item for item in completed if item in in_batch),
    )


def select_engine_screen_batch(
    work_plan: EngineScreenWorkPlan,
    *,
    batch_index: int,
    completed_request_ids: Sequence[str] = (),
) -> EngineScreenBatch:
    validate_engine_screen_work_plan(work_plan)
    return _derive_engine_screen_batch(
        work_plan, batch_index, completed_request_ids
    )


def build_engine_screen_batch_plan(
    event_plan: EngineEventPlan,
    *,
    batch_index: int,
    completed_request_ids: Sequence[str] = (),
    execution_policy: EngineScreenExecutionPolicy = (
        DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY
    ),
) -> tuple[EngineScreenWorkPlan, EngineScreenBatch, dict[str, object]]:
    """Replay once and emit one same-call work/batch planning mapping."""

    if not isinstance(event_plan, EngineEventPlan):
        raise EngineScreeningError("event_plan must be EngineEventPlan")
    if not isinstance(execution_policy, EngineScreenExecutionPolicy):
        raise EngineScreeningError(
            "execution_policy must be EngineScreenExecutionPolicy"
        )
    event_plan_id = event_plan.plan_id
    return _build_engine_screen_batch_plan_after_replay(
        event_plan,
        event_plan_id=event_plan_id,
        batch_index=batch_index,
        completed_request_ids=completed_request_ids,
        execution_policy=execution_policy,
    )


def _build_engine_screen_batch_plan_after_replay(
    event_plan: EngineEventPlan,
    *,
    event_plan_id: str,
    batch_index: int,
    completed_request_ids: Sequence[str],
    execution_policy: EngineScreenExecutionPolicy,
) -> tuple[EngineScreenWorkPlan, EngineScreenBatch, dict[str, object]]:
    """Emit work/batch mappings after same-call event-plan replay."""

    work_plan = _derive_engine_screen_work_plan_after_replay(
        event_plan, event_plan_id, execution_policy
    )
    batch = _derive_engine_screen_batch(
        work_plan, batch_index, completed_request_ids
    )
    return (
        work_plan,
        batch,
        {
            "batch": batch._mapping_unchecked(),
            "work_plan": work_plan._mapping_unchecked(),
        },
    )


def validate_engine_screen_batch(batch: EngineScreenBatch) -> None:
    if not isinstance(batch, EngineScreenBatch):
        raise EngineScreeningError("batch must be EngineScreenBatch")
    try:
        batch.__post_init__()
        validate_engine_screen_work_plan(batch.work_plan)
        expected = _derive_engine_screen_batch(
            batch.work_plan, batch.batch_index, batch.completed_request_ids
        )
    except EngineScreeningError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineScreeningError("screen batch is structurally forged") from None
    if batch.requests != expected.requests:
        raise EngineScreeningError(
            "screen batch requests disagree with complete work-plan replay"
        )


@dataclass(frozen=True, slots=True)
class EngineScreenEngineContract:
    contract_id: str
    engine_name: str
    engine_author: str
    engine_binary_sha256: str
    node_limit: int
    hash_mebibytes: int
    timeout_milliseconds: int
    threads: int = 1
    adapter_version: str = STOCKFISH_ADAPTER_VERSION

    def __post_init__(self) -> None:
        _identifier(self.contract_id, "screen engine contract_id")
        _text(self.engine_name, "screen engine_name")
        _text(self.engine_author, "screen engine_author")
        if not re.fullmatch(r"[0-9a-f]{64}", self.engine_binary_sha256):
            raise EngineScreeningError("screen engine binary SHA-256 is malformed")
        _strict_int(self.node_limit, "screen engine node_limit", 1_000, 1_000_000)
        _strict_int(self.hash_mebibytes, "screen engine hash_mebibytes", 1, 1_024)
        _strict_int(
            self.timeout_milliseconds,
            "screen engine timeout_milliseconds",
            2_000,
            120_000,
        )
        if self.threads != 1 or self.adapter_version != STOCKFISH_ADAPTER_VERSION:
            raise EngineScreeningError("screen engine deterministic contract is invalid")
        if self.contract_id != semantic_id(
            ENGINE_SCREEN_ENGINE_CONTRACT_VERSION, self._content_mapping()
        ):
            raise EngineScreeningError("screen engine contract identity is inconsistent")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "adapter_version": self.adapter_version,
            "engine_author": self.engine_author,
            "engine_binary_sha256": self.engine_binary_sha256,
            "engine_name": self.engine_name,
            "hash_mebibytes": self.hash_mebibytes,
            "node_limit": self.node_limit,
            "show_wdl": True,
            "threads": self.threads,
            "timeout_milliseconds": self.timeout_milliseconds,
        }

    def to_mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "screen engine contract")
        return {"contract_id": self.contract_id, **self._content_mapping()}

    @classmethod
    def from_identity(
        cls,
        identity: EngineIdentity,
        *,
        node_limit: int,
        execution_policy: EngineScreenExecutionPolicy,
    ) -> "EngineScreenEngineContract":
        content = {
            "adapter_version": STOCKFISH_ADAPTER_VERSION,
            "engine_author": identity.author,
            "engine_binary_sha256": identity.binary_sha256,
            "engine_name": identity.name,
            "hash_mebibytes": execution_policy.hash_mebibytes,
            "node_limit": node_limit,
            "show_wdl": True,
            "threads": 1,
            "timeout_milliseconds": execution_policy.timeout_milliseconds,
        }
        return cls(
            contract_id=semantic_id(ENGINE_SCREEN_ENGINE_CONTRACT_VERSION, content),
            engine_name=identity.name,
            engine_author=identity.author,
            engine_binary_sha256=identity.binary_sha256,
            node_limit=node_limit,
            hash_mebibytes=execution_policy.hash_mebibytes,
            timeout_milliseconds=execution_policy.timeout_milliseconds,
        )


@dataclass(frozen=True, slots=True)
class EngineScreenObservation:
    observation_id: str
    request_id: str
    node_id: str
    engine_contract_id: str
    position_id: str
    fen: str
    side_to_move: str
    score_kind: str
    centipawns_white: int | None
    mate_for_white: int | None
    numeric_white: int
    wdl_white: tuple[int, int, int]
    best_move_uci: str
    depth: int
    selective_depth: int
    nodes: int
    pv_uci: tuple[str, ...]

    def __post_init__(self) -> None:
        for value, label in (
            (self.observation_id, "screen observation_id"),
            (self.request_id, "screen observation request_id"),
            (self.node_id, "screen observation node_id"),
            (self.engine_contract_id, "screen observation engine_contract_id"),
            (self.position_id, "screen observation position_id"),
        ):
            _identifier(value, label)
        if self.side_to_move not in {"white", "black"}:
            raise EngineScreeningError("screen observation side_to_move is invalid")
        if self.score_kind not in {"cp", "mate"}:
            raise EngineScreeningError("screen observation score kind is invalid")
        if type(self.numeric_white) is not int:
            raise EngineScreeningError("screen observation numeric score is invalid")
        if self.score_kind == "cp":
            if (
                type(self.centipawns_white) is not int
                or self.mate_for_white is not None
                or abs(self.centipawns_white) > MATE_NUMERIC_CP
                or self.numeric_white != self.centipawns_white
            ):
                raise EngineScreeningError("screen centipawn observation is invalid")
        elif (
            self.centipawns_white is not None
            or type(self.mate_for_white) is not int
            or self.mate_for_white == 0
        ):
            raise EngineScreeningError("screen mate observation is invalid")
        else:
            distance_penalty = min(abs(self.mate_for_white), 999) * 10
            expected_numeric = (
                1 if self.mate_for_white > 0 else -1
            ) * (MATE_NUMERIC_CP - distance_penalty)
            if self.numeric_white != expected_numeric:
                raise EngineScreeningError("screen mate numeric score is invalid")
        if (
            type(self.wdl_white) is not tuple
            or len(self.wdl_white) != 3
            or any(type(value) is not int or value < 0 for value in self.wdl_white)
            or sum(self.wdl_white) != 1_000
        ):
            raise EngineScreeningError("screen observation WDL is invalid")
        if not isinstance(self.best_move_uci, str) or not _MOVE_RE.fullmatch(
            self.best_move_uci
        ):
            raise EngineScreeningError("screen observation best move is malformed")
        _strict_int(self.depth, "screen observation depth", 1, 10**9)
        _strict_int(
            self.selective_depth,
            "screen observation selective_depth",
            0,
            10**9,
        )
        _strict_int(self.nodes, "screen observation nodes", 1, 10**12)
        if (
            type(self.pv_uci) is not tuple
            or len(self.pv_uci) > MAX_ENGINE_SCREEN_PV_PLIES
            or any(not isinstance(move, str) or not _MOVE_RE.fullmatch(move) for move in self.pv_uci)
        ):
            raise EngineScreeningError("screen observation PV is malformed")
        if (
            not isinstance(self.fen, str)
            or not self.fen
            or len(self.fen.encode("utf-8")) > 256
            or any(character in self.fen for character in "\r\n\x00")
        ):
            raise EngineScreeningError("screen observation FEN is malformed")
        if self.observation_id != semantic_id(
            ENGINE_SCREEN_OBSERVATION_VERSION, self._content_mapping()
        ):
            raise EngineScreeningError("screen observation identity is inconsistent")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "best_move_uci": self.best_move_uci,
            "centipawns_white": self.centipawns_white,
            "depth": self.depth,
            "engine_contract_id": self.engine_contract_id,
            "fen": self.fen,
            "mate_for_white": self.mate_for_white,
            "node_id": self.node_id,
            "nodes": self.nodes,
            "numeric_white": self.numeric_white,
            "position_id": self.position_id,
            "pv_uci": list(self.pv_uci),
            "request_id": self.request_id,
            "score_kind": self.score_kind,
            "selective_depth": self.selective_depth,
            "side_to_move": self.side_to_move,
            "wdl_white": list(self.wdl_white),
        }

    def _mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "screen observation")
        return {"observation_id": self.observation_id, **self._content_mapping()}


def _observation_from_position(
    request: EngineScreenRequest,
    contract: EngineScreenEngineContract,
    position: PositionEvaluation,
) -> EngineScreenObservation:
    if (
        position.match_id != request.representative_game_id
        or position.position_index != request.ply
        or position.fen != request.fen
        or position.side_to_move != request.side_to_move
    ):
        raise EngineScreeningError(
            "engine position disagrees with its replay-bound screen request"
        )
    content = {
        "best_move_uci": position.best_move_uci,
        "centipawns_white": position.centipawns_white,
        "depth": position.depth,
        "engine_contract_id": contract.contract_id,
        "fen": position.fen,
        "mate_for_white": position.mate_for_white,
        "node_id": request.node_id,
        "nodes": position.nodes,
        "numeric_white": position.numeric_white,
        "position_id": request.position_id,
        "pv_uci": position.pv_uci.split() if position.pv_uci else [],
        "request_id": request.request_id,
        "score_kind": position.score_kind,
        "selective_depth": position.selective_depth,
        "side_to_move": position.side_to_move,
        "wdl_white": list(position.wdl_white),
    }
    return EngineScreenObservation(
        observation_id=semantic_id(ENGINE_SCREEN_OBSERVATION_VERSION, content),
        request_id=request.request_id,
        node_id=request.node_id,
        engine_contract_id=contract.contract_id,
        position_id=request.position_id,
        fen=position.fen,
        side_to_move=position.side_to_move,
        score_kind=position.score_kind,
        centipawns_white=position.centipawns_white,
        mate_for_white=position.mate_for_white,
        numeric_white=position.numeric_white,
        wdl_white=position.wdl_white,
        best_move_uci=position.best_move_uci,
        depth=position.depth,
        selective_depth=position.selective_depth,
        nodes=position.nodes,
        pv_uci=tuple(position.pv_uci.split()) if position.pv_uci else (),
    )


class EngineScreenEvaluator(Protocol):
    @property
    def contract(self) -> EngineScreenEngineContract: ...

    def evaluate(self, request: EngineScreenRequest) -> PositionEvaluation: ...


@dataclass(frozen=True, slots=True)
class EngineScreenBatchResult:
    batch: EngineScreenBatch
    engine_contract: EngineScreenEngineContract
    observations: tuple[EngineScreenObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.batch, EngineScreenBatch):
            raise EngineScreeningError("screen result batch is not typed")
        if not isinstance(self.engine_contract, EngineScreenEngineContract):
            raise EngineScreeningError("screen result engine contract is not typed")
        _typed_revalidate(self.engine_contract, "screen result engine contract")
        if type(self.observations) is not tuple:
            raise EngineScreeningError("screen result observations are not a tuple")
        if tuple(item.request_id for item in self.observations) != tuple(
            item.request_id for item in self.batch.pending_requests
        ):
            raise EngineScreeningError("screen result observations do not cover pending work")
        request_by_id = {
            item.request_id: item for item in self.batch.pending_requests
        }
        for item in self.observations:
            if not isinstance(item, EngineScreenObservation):
                raise EngineScreeningError("screen result observation is not typed")
            _typed_revalidate(item, "screen result observation")
            request = request_by_id[item.request_id]
            if (
                item.node_id != request.node_id
                or item.position_id != request.position_id
                or item.fen != request.fen
                or item.side_to_move != request.side_to_move
                or item.engine_contract_id != self.engine_contract.contract_id
            ):
                raise EngineScreeningError(
                    "screen result observation has foreign request lineage"
                )

    def _content_mapping_unchecked(self) -> dict[str, object]:
        return {
            "batch_id": self.batch._batch_id_unchecked(),
            "claim_boundary": {
                "deep_analysis_performed": False,
                "engine_identity_content_bound": True,
                "engine_origin_independently_authenticated": False,
                "engine_values_structurally_validated": True,
                "event_plan_source_replayed": True,
                "outcomes_used": False,
                "persistence_performed": False,
            },
            "contract_version": ENGINE_SCREEN_BATCH_RESULT_VERSION,
            "engine_contract": self.engine_contract.to_mapping(),
            "observation_count": len(self.observations),
            "observations": [item._mapping() for item in self.observations],
            "selection_id": self.batch._selection_id_unchecked(),
        }

    def _result_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_SCREEN_BATCH_RESULT_VERSION, self._content_mapping_unchecked()
        )

    @property
    def result_id(self) -> str:
        validate_engine_screen_batch_result(self)
        mapping, _raw = _bounded_result_mapping_unchecked(self)
        return str(mapping["result_id"])

    def to_mapping(self) -> dict[str, object]:
        validate_engine_screen_batch_result(self)
        mapping, _raw = _bounded_result_mapping_unchecked(self)
        return mapping


@dataclass(frozen=True, slots=True)
class EngineScreenEvidenceSet:
    """One engine contract's canonical observations across resumed batches."""

    work_plan: EngineScreenWorkPlan
    engine_contract: EngineScreenEngineContract
    observations: tuple[EngineScreenObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.work_plan, EngineScreenWorkPlan):
            raise EngineScreeningError("screen evidence work plan is not typed")
        if not isinstance(self.engine_contract, EngineScreenEngineContract):
            raise EngineScreeningError("screen evidence engine contract is not typed")
        self.work_plan.__post_init__()
        _validate_engine_contract_for_work(
            self.engine_contract, self.work_plan
        )
        if (
            type(self.observations) is not tuple
            or not self.observations
            or len(self.observations) > len(self.work_plan.requests)
        ):
            raise EngineScreeningError(
                "screen evidence observations are empty or exceed the work plan"
            )
        request_by_id = {
            item.request_id: item for item in self.work_plan.requests
        }
        order = {
            item.request_id: index
            for index, item in enumerate(self.work_plan.requests)
        }
        if len({item.request_id for item in self.observations}) != len(
            self.observations
        ):
            raise EngineScreeningError("screen evidence repeats request identities")
        if tuple(
            order.get(item.request_id, -1) for item in self.observations
        ) != tuple(sorted(order.get(item.request_id, -1) for item in self.observations)):
            raise EngineScreeningError("screen evidence observations are not canonical")
        for observation in self.observations:
            if not isinstance(observation, EngineScreenObservation):
                raise EngineScreeningError(
                    "screen evidence observation is not typed"
                )
            _typed_revalidate(observation, "screen evidence observation")
            request = request_by_id.get(observation.request_id)
            if (
                request is None
                or observation.node_id != request.node_id
                or observation.position_id != request.position_id
                or observation.fen != request.fen
                or observation.side_to_move != request.side_to_move
                or observation.engine_contract_id
                != self.engine_contract.contract_id
            ):
                raise EngineScreeningError(
                    "screen evidence observation has foreign request lineage"
                )

    @property
    def missing_request_ids(self) -> tuple[str, ...]:
        observed = {item.request_id for item in self.observations}
        return tuple(
            item.request_id
            for item in self.work_plan.requests
            if item.request_id not in observed
        )

    def _content_mapping_unchecked(self) -> dict[str, object]:
        observation_ids = tuple(item.observation_id for item in self.observations)
        missing_ids = self.missing_request_ids
        return {
            "claim_boundary": {
                "deep_analysis_performed": False,
                "engine_origin_independently_authenticated": False,
                "engine_values_structurally_validated": True,
                "event_plan_source_replayed": True,
                "outcomes_used": False,
                "store_presence_claimed": False,
            },
            "contract_version": ENGINE_SCREEN_EVIDENCE_SET_VERSION,
            "engine_contract": self.engine_contract.to_mapping(),
            "missing_request_count": len(missing_ids),
            "ordered_missing_request_id_digest": _ordered_digest(missing_ids),
            "observation_count": len(self.observations),
            "ordered_observation_id_digest": _ordered_digest(observation_ids),
            "work_plan_id": self.work_plan._work_plan_id_unchecked(),
        }

    def _evidence_set_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_SCREEN_EVIDENCE_SET_VERSION,
            self._content_mapping_unchecked(),
        )

    def _mapping_unchecked(self) -> dict[str, object]:
        return {
            "evidence_set_id": self._evidence_set_id_unchecked(),
            **self._content_mapping_unchecked(),
        }

    @property
    def evidence_set_id(self) -> str:
        validate_engine_screen_evidence_set(self)
        return self._evidence_set_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_screen_evidence_set(self)
        return self._mapping_unchecked()


def _validate_engine_contract_for_work(
    contract: EngineScreenEngineContract,
    work_plan: EngineScreenWorkPlan,
) -> None:
    _typed_revalidate(contract, "screen engine contract")
    execution = work_plan.execution_policy
    event_policy = work_plan._event_plan.policy
    if (
        contract.node_limit != event_policy.screen_search_nodes_per_position
        or contract.hash_mebibytes != execution.hash_mebibytes
        or contract.timeout_milliseconds != execution.timeout_milliseconds
        or contract.threads != execution.threads
    ):
        raise EngineScreeningError("screen engine contract disagrees with work policy")


def execute_engine_screen_batch(
    batch: EngineScreenBatch,
    evaluator: EngineScreenEvaluator,
) -> EngineScreenBatchResult:
    """Evaluate exactly the pending requests in canonical order."""

    validate_engine_screen_batch(batch)
    return _execute_engine_screen_batch_after_replay(batch, evaluator)


def _execute_engine_screen_batch_after_replay(
    batch: EngineScreenBatch,
    evaluator: EngineScreenEvaluator,
) -> EngineScreenBatchResult:
    """Evaluate after the caller replayed the complete batch lineage."""

    pending = batch.pending_requests
    if not pending:
        raise EngineScreeningError("screen batch has no pending requests")
    try:
        contract = evaluator.contract
    except (AttributeError, TypeError, ValueError):
        raise EngineScreeningError("screen evaluator has no valid contract") from None
    if not isinstance(contract, EngineScreenEngineContract):
        raise EngineScreeningError("screen evaluator contract is not typed")
    _validate_engine_contract_for_work(contract, batch.work_plan)
    observations: list[EngineScreenObservation] = []
    for request in pending:
        try:
            position = evaluator.evaluate(request)
        except EngineScreeningError:
            raise
        except (AttributeError, TypeError, ValueError, StockfishProtocolError) as exc:
            raise EngineScreeningError("screen evaluator failed one request") from exc
        if not isinstance(position, PositionEvaluation):
            raise EngineScreeningError("screen evaluator returned an untyped position")
        observations.append(_observation_from_position(request, contract, position))
    return EngineScreenBatchResult(
        batch=batch,
        engine_contract=contract,
        observations=tuple(observations),
    )


def validate_engine_screen_batch_result(result: EngineScreenBatchResult) -> None:
    if not isinstance(result, EngineScreenBatchResult):
        raise EngineScreeningError("result must be EngineScreenBatchResult")
    try:
        result.__post_init__()
        validate_engine_screen_batch(result.batch)
        _validate_engine_contract_for_work(
            result.engine_contract, result.batch.work_plan
        )
    except EngineScreeningError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineScreeningError("screen result is structurally forged") from None


def _build_engine_screen_evidence_set_after_replay(
    work_plan: EngineScreenWorkPlan,
    engine_contract: EngineScreenEngineContract,
    observations: Iterable[EngineScreenObservation],
) -> EngineScreenEvidenceSet:
    """Canonicalize observations after the work plan's complete source replay."""

    try:
        values = tuple(islice(iter(observations), len(work_plan.requests) + 1))
    except TypeError:
        raise EngineScreeningError(
            "screen observations must be iterable"
        ) from None
    if not values or len(values) > len(work_plan.requests):
        raise EngineScreeningError(
            "screen observations are empty or exceed the work plan"
        )
    order = {
        item.request_id: index for index, item in enumerate(work_plan.requests)
    }
    try:
        ordered = tuple(sorted(values, key=lambda item: order[item.request_id]))
    except (AttributeError, KeyError, TypeError):
        raise EngineScreeningError(
            "screen observations contain foreign work"
        ) from None
    return EngineScreenEvidenceSet(
        work_plan=work_plan,
        engine_contract=engine_contract,
        observations=ordered,
    )


def build_engine_screen_evidence_set(
    results: Iterable[EngineScreenBatchResult],
) -> EngineScreenEvidenceSet:
    """Replay once and merge one contract's disjoint resumed-batch results."""

    try:
        values = tuple(
            islice(iter(results), MAX_ENGINE_PLAN_NODES + 1)
        )
    except TypeError:
        raise EngineScreeningError("screen results must be iterable") from None
    if not values or len(values) > MAX_ENGINE_PLAN_NODES:
        raise EngineScreeningError(
            "screen results are empty or exceed the result bound"
        )
    first = values[0]
    validate_engine_screen_batch_result(first)
    work_plan = first.batch.work_plan
    contract = first.engine_contract
    observations = list(first.observations)
    for result in values[1:]:
        if not isinstance(result, EngineScreenBatchResult):
            raise EngineScreeningError("screen result is not typed")
        try:
            result.__post_init__()
            result.batch.__post_init__()
        except EngineScreeningError:
            raise
        except (AttributeError, TypeError, ValueError, DomainValidationError):
            raise EngineScreeningError(
                "screen result is structurally forged"
            ) from None
        if result.batch.work_plan is not work_plan:
            raise EngineScreeningError(
                "screen results do not retain one replayed work plan"
            )
        if result.engine_contract != contract:
            raise EngineScreeningError(
                "screen results mix engine contracts"
            )
        observations.extend(result.observations)
    return _build_engine_screen_evidence_set_after_replay(
        work_plan, contract, observations
    )


def validate_engine_screen_evidence_set(
    evidence_set: EngineScreenEvidenceSet,
) -> None:
    if not isinstance(evidence_set, EngineScreenEvidenceSet):
        raise EngineScreeningError(
            "evidence_set must be EngineScreenEvidenceSet"
        )
    try:
        evidence_set.__post_init__()
        validate_engine_screen_work_plan(evidence_set.work_plan)
    except EngineScreeningError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineScreeningError(
            "screen evidence set is structurally forged"
        ) from None


def _bounded_result_mapping_unchecked(
    result: EngineScreenBatchResult,
) -> tuple[dict[str, object], bytes]:
    try:
        content = result._content_mapping_unchecked()
        mapping = {
            "result_id": semantic_id(ENGINE_SCREEN_BATCH_RESULT_VERSION, content),
            **content,
        }
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
    except (AttributeError, TypeError, ValueError, UnicodeError) as exc:
        raise EngineScreeningError("screen result cannot be canonically emitted") from exc
    if len(raw) > MAX_ENGINE_SCREEN_RESULT_BYTES:
        raise EngineScreeningError("canonical screen result exceeds its byte bound")
    return mapping, raw


def render_engine_screen_batch_result_bytes(
    result: EngineScreenBatchResult,
) -> bytes:
    validate_engine_screen_batch_result(result)
    _mapping, raw = _bounded_result_mapping_unchecked(result)
    return raw


class StockfishScreenEvaluator:
    """Explicit context-managed evaluator for one screen work plan."""

    def __init__(self, work_plan: EngineScreenWorkPlan, engine_path: Path) -> None:
        validate_engine_screen_work_plan(work_plan)
        self._initialize_after_replay(work_plan, engine_path)

    def _initialize_after_replay(
        self, work_plan: EngineScreenWorkPlan, engine_path: Path
    ) -> None:
        self._work_plan = work_plan
        execution = work_plan.execution_policy
        self._config = StockfishConfig(
            engine_path=engine_path,
            node_limit=work_plan._event_plan.policy.screen_search_nodes_per_position,
            hash_mebibytes=execution.hash_mebibytes,
            timeout_seconds=execution.timeout_milliseconds / 1_000,
        )
        self._runner: StockfishRunner | None = None
        self._contract: EngineScreenEngineContract | None = None

    @classmethod
    def _from_replayed_work_plan(
        cls, work_plan: EngineScreenWorkPlan, engine_path: Path
    ) -> "StockfishScreenEvaluator":
        instance = cls.__new__(cls)
        instance._initialize_after_replay(work_plan, engine_path)
        return instance

    def __enter__(self) -> "StockfishScreenEvaluator":
        if self._runner is not None:
            raise EngineScreeningError("Stockfish screen evaluator cannot start twice")
        runner = StockfishRunner(self._config)
        try:
            runner.__enter__()
            contract = EngineScreenEngineContract.from_identity(
                runner.identity,
                node_limit=self._config.node_limit,
                execution_policy=self._work_plan.execution_policy,
            )
        except BaseException:
            runner.close()
            raise
        self._runner = runner
        self._contract = contract
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        runner = self._runner
        self._runner = None
        self._contract = None
        if runner is not None:
            runner.__exit__(exc_type, exc, traceback)

    @property
    def contract(self) -> EngineScreenEngineContract:
        if self._contract is None:
            raise EngineScreeningError("Stockfish screen evaluator is not running")
        return self._contract

    def evaluate(self, request: EngineScreenRequest) -> PositionEvaluation:
        runner = self._runner
        if runner is None:
            raise EngineScreeningError("Stockfish screen evaluator is not running")
        _typed_revalidate(request, "Stockfish screen request")
        return runner.analyse_fen_position(
            match_id=request.representative_game_id,
            position_index=request.ply,
            fen=request.fen,
        )


__all__ = [
    "DEFAULT_ENGINE_SCREEN_EXECUTION_POLICY",
    "ENGINE_SCREEN_BATCH_RESULT_VERSION",
    "ENGINE_SCREEN_BATCH_VERSION",
    "ENGINE_SCREEN_EVIDENCE_SET_VERSION",
    "ENGINE_SCREEN_EXECUTION_POLICY_VERSION",
    "ENGINE_SCREEN_OBSERVATION_VERSION",
    "ENGINE_SCREEN_REQUEST_VERSION",
    "ENGINE_SCREEN_WORK_PLAN_VERSION",
    "MAX_ENGINE_SCREEN_BATCH_SIZE",
    "MAX_ENGINE_SCREEN_RESULT_BYTES",
    "EngineScreenBatch",
    "EngineScreenBatchResult",
    "EngineScreenEngineContract",
    "EngineScreenEvidenceSet",
    "EngineScreenExecutionPolicy",
    "EngineScreenObservation",
    "EngineScreenRequest",
    "EngineScreenWorkPlan",
    "EngineScreeningError",
    "StockfishScreenEvaluator",
    "build_engine_screen_work_plan",
    "build_engine_screen_batch_plan",
    "build_engine_screen_evidence_set",
    "execute_engine_screen_batch",
    "render_engine_screen_batch_result_bytes",
    "select_engine_screen_batch",
    "validate_engine_screen_batch",
    "validate_engine_screen_batch_result",
    "validate_engine_screen_evidence_set",
    "validate_engine_screen_work_plan",
]
