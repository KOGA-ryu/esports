"""Bounded, resumable execution contracts for planned deep engine requests.

This module consumes a completely replayed :class:`EngineEpisodePlan`.  It
selects fixed request batches, runs only those requests through a typed
evaluator, and binds every ranked line to the exact plan, request, policy, and
engine binary.  It never reads game outcomes and it does not persist data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import re
from typing import Final, Iterable, Protocol, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.engine_episode_plan import (
    EngineDeepRequest,
    EngineEpisodePlan,
    EngineEpisodePlanError,
    EngineEpisodePolicy,
    validate_engine_episode_plan,
)
from probability_lab.stockfish import (
    MATE_NUMERIC_CP,
    STOCKFISH_DEEP_ADAPTER_VERSION,
    SUPPORTED_STOCKFISH_DEEP_ADAPTER_VERSIONS,
    EngineIdentity,
    PositionEvaluation,
    StockfishConfig,
    StockfishProtocolError,
    StockfishRunner,
    _validate_deep_variation,
)


ENGINE_DEEP_EXECUTION_POLICY_VERSION: Final = (
    "chess-engine-deep-execution-policy-v1"
)
ENGINE_DEEP_BATCH_VERSION: Final = "chess-engine-deep-batch-v1"
ENGINE_DEEP_SELECTION_VERSION: Final = "chess-engine-deep-selection-v1"
ENGINE_DEEP_ENGINE_CONTRACT_VERSION: Final = (
    "chess-engine-deep-engine-contract-v1"
)
ENGINE_DEEP_LINE_OBSERVATION_VERSION: Final = (
    "chess-engine-deep-line-observation-v1"
)
ENGINE_DEEP_BATCH_RESULT_VERSION: Final = "chess-engine-deep-batch-result-v1"
ENGINE_DEEP_EVIDENCE_SET_VERSION: Final = "chess-engine-deep-evidence-set-v1"

MAX_ENGINE_DEEP_BATCH_SIZE: Final = 128
MAX_ENGINE_DEEP_REQUESTS: Final = 1_024
MAX_ENGINE_DEEP_LINES: Final = 10_240
MAX_ENGINE_DEEP_PV_PLIES: Final = 256
MAX_ENGINE_DEEP_RESULT_BYTES: Final = 8 * 1024 * 1024
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")
_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_REQUEST_KINDS = ("root_multipv_alternatives", "root_played_move")


class EngineDeepExecutionError(DomainValidationError):
    """The deep execution contract, result, or replay binding is invalid."""


def _strict_int(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EngineDeepExecutionError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise EngineDeepExecutionError(f"{label} is malformed")
    return value


def _text(value: object, label: str, maximum_bytes: int = 512) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value.encode("utf-8")) > maximum_bytes
        or any(character in value for character in "\r\n\x00")
    ):
        raise EngineDeepExecutionError(f"{label} is malformed")
    return value


def _typed_revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except (EngineDeepExecutionError, EngineEpisodePlanError):
        raise
    except (AttributeError, TypeError, ValueError):
        raise EngineDeepExecutionError(f"{label} is structurally invalid") from None


def _ordered_digest(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _fen_metadata(fen: object) -> tuple[int, str]:
    if (
        not isinstance(fen, str)
        or not fen
        or len(fen.encode("utf-8")) > 256
        or any(character in fen for character in "\r\n\x00")
    ):
        raise EngineDeepExecutionError("deep FEN is malformed")
    fields = fen.split()
    if len(fields) != 6 or fields[1] not in {"w", "b"}:
        raise EngineDeepExecutionError("deep FEN has invalid metadata")
    try:
        fullmove = int(fields[5])
    except ValueError:
        raise EngineDeepExecutionError("deep FEN fullmove is invalid") from None
    if fullmove < 1:
        raise EngineDeepExecutionError("deep FEN fullmove is invalid")
    ply = (fullmove - 1) * 2 + (0 if fields[1] == "w" else 1)
    if not 0 <= ply <= 700:
        raise EngineDeepExecutionError("deep FEN ply exceeds the supported bound")
    return ply, "white" if fields[1] == "w" else "black"


@dataclass(frozen=True, slots=True)
class EngineDeepExecutionPolicy:
    """Operational restart shape; scientific search choices stay in the plan."""

    request_batch_size: int = 16
    contract_version: str = ENGINE_DEEP_EXECUTION_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != ENGINE_DEEP_EXECUTION_POLICY_VERSION:
            raise EngineDeepExecutionError(
                "deep execution policy version is unsupported"
            )
        _strict_int(
            self.request_batch_size,
            "deep request_batch_size",
            1,
            MAX_ENGINE_DEEP_BATCH_SIZE,
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "request_batch_size": self.request_batch_size,
        }

    @property
    def policy_id(self) -> str:
        _typed_revalidate(self, "deep execution policy")
        return semantic_id(
            ENGINE_DEEP_EXECUTION_POLICY_VERSION, self._content_mapping()
        )

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_ENGINE_DEEP_EXECUTION_POLICY = EngineDeepExecutionPolicy()


@dataclass(frozen=True, slots=True)
class EngineDeepBatch:
    episode_plan: EngineEpisodePlan
    execution_policy: EngineDeepExecutionPolicy
    batch_index: int
    requests: tuple[EngineDeepRequest, ...]
    completed_request_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.episode_plan, EngineEpisodePlan):
            raise EngineDeepExecutionError("deep batch episode plan is not typed")
        if not isinstance(self.execution_policy, EngineDeepExecutionPolicy):
            raise EngineDeepExecutionError("deep batch execution policy is not typed")
        _typed_revalidate(self.execution_policy, "deep batch execution policy")
        _strict_int(self.batch_index, "deep batch_index", 0, MAX_ENGINE_DEEP_REQUESTS)
        if (
            type(self.requests) is not tuple
            or not self.requests
            or len(self.requests) > self.execution_policy.request_batch_size
        ):
            raise EngineDeepExecutionError("deep batch requests are invalid")
        plan_order = {
            request.request_id: index
            for index, request in enumerate(self.episode_plan.deep_requests)
        }
        indices: list[int] = []
        for request in self.requests:
            if not isinstance(request, EngineDeepRequest):
                raise EngineDeepExecutionError("deep batch request is not typed")
            try:
                request.__post_init__()
                indices.append(plan_order[request.request_id])
            except (EngineEpisodePlanError, KeyError):
                raise EngineDeepExecutionError(
                    "deep batch request has foreign plan lineage"
                ) from None
        if tuple(indices) != tuple(sorted(indices)) or len(set(indices)) != len(indices):
            raise EngineDeepExecutionError("deep batch request order is not canonical")
        if (
            type(self.completed_request_ids) is not tuple
            or tuple(sorted(set(self.completed_request_ids)))
            != self.completed_request_ids
            or not set(self.completed_request_ids)
            <= {request.request_id for request in self.requests}
        ):
            raise EngineDeepExecutionError(
                "deep completed request IDs are not canonical"
            )
        for request_id in self.completed_request_ids:
            _identifier(request_id, "deep completed request_id")

    @property
    def pending_requests(self) -> tuple[EngineDeepRequest, ...]:
        completed = set(self.completed_request_ids)
        return tuple(
            request
            for request in self.requests
            if request.request_id not in completed
        )

    def _batch_content_unchecked(self) -> dict[str, object]:
        request_ids = tuple(request.request_id for request in self.requests)
        return {
            "batch_index": self.batch_index,
            "execution_policy_id": self.execution_policy.policy_id,
            "full_request_count": len(self.requests),
            "ordered_full_request_id_digest": _ordered_digest(request_ids),
            "plan_id": self.episode_plan._plan_id_unchecked(),
        }

    def _batch_id_unchecked(self) -> str:
        return semantic_id(ENGINE_DEEP_BATCH_VERSION, self._batch_content_unchecked())

    def _selection_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_DEEP_SELECTION_VERSION,
            {
                "batch_id": self._batch_id_unchecked(),
                "completed_request_ids": list(self.completed_request_ids),
                "ordered_pending_request_id_digest": _ordered_digest(
                    tuple(request.request_id for request in self.pending_requests)
                ),
            },
        )

    def _mapping_unchecked(self) -> dict[str, object]:
        return {
            "batch_id": self._batch_id_unchecked(),
            "batch_index": self.batch_index,
            "completed_request_count": len(self.completed_request_ids),
            "completed_request_ids": list(self.completed_request_ids),
            "contract_version": ENGINE_DEEP_BATCH_VERSION,
            "execution_policy": self.execution_policy.to_mapping(),
            "pending_request_count": len(self.pending_requests),
            "plan_id": self.episode_plan._plan_id_unchecked(),
            "requests": [
                {
                    "multi_pv": request.multi_pv,
                    "priority_rank": request.priority_rank,
                    "request_id": request.request_id,
                    "request_kind": request.request_kind,
                    "transition_id": request.transition_id,
                }
                for request in self.requests
            ],
            "selection_id": self._selection_id_unchecked(),
        }

    @property
    def batch_id(self) -> str:
        validate_engine_deep_batch(self)
        return self._batch_id_unchecked()

    @property
    def selection_id(self) -> str:
        validate_engine_deep_batch(self)
        return self._selection_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_deep_batch(self)
        return self._mapping_unchecked()


def _derive_engine_deep_batch_after_replay(
    episode_plan: EngineEpisodePlan,
    *,
    batch_index: int,
    completed_request_ids: Sequence[str],
    execution_policy: EngineDeepExecutionPolicy,
) -> EngineDeepBatch:
    _typed_revalidate(execution_policy, "deep execution policy")
    requests = episode_plan.deep_requests
    if not requests:
        raise EngineDeepExecutionError("episode plan has no deep requests")
    batch_size = execution_policy.request_batch_size
    batch_count = math.ceil(len(requests) / batch_size)
    _strict_int(batch_index, "deep batch_index", 0, batch_count - 1)
    if isinstance(completed_request_ids, (str, bytes)):
        raise EngineDeepExecutionError("completed request IDs must be a sequence")
    try:
        raw_completed = tuple(completed_request_ids)
    except TypeError:
        raise EngineDeepExecutionError(
            "completed request IDs must be a sequence"
        ) from None
    if len(raw_completed) > len(requests):
        raise EngineDeepExecutionError("completed request IDs exceed the plan")
    completed = tuple(sorted(set(raw_completed)))
    if len(completed) != len(raw_completed):
        raise EngineDeepExecutionError("completed request IDs contain duplicates")
    known = {request.request_id for request in requests}
    if any(not isinstance(item, str) or item not in known for item in completed):
        raise EngineDeepExecutionError("completed request IDs contain foreign work")
    start = batch_index * batch_size
    selected = requests[start : start + batch_size]
    selected_ids = {request.request_id for request in selected}
    return EngineDeepBatch(
        episode_plan=episode_plan,
        execution_policy=execution_policy,
        batch_index=batch_index,
        requests=selected,
        completed_request_ids=tuple(
            request_id for request_id in completed if request_id in selected_ids
        ),
    )


def select_engine_deep_batch(
    episode_plan: EngineEpisodePlan,
    *,
    batch_index: int,
    completed_request_ids: Sequence[str] = (),
    execution_policy: EngineDeepExecutionPolicy = (
        DEFAULT_ENGINE_DEEP_EXECUTION_POLICY
    ),
) -> EngineDeepBatch:
    validate_engine_episode_plan(episode_plan)
    return _derive_engine_deep_batch_after_replay(
        episode_plan,
        batch_index=batch_index,
        completed_request_ids=completed_request_ids,
        execution_policy=execution_policy,
    )


def build_engine_deep_batch_plan(
    episode_plan: EngineEpisodePlan,
    *,
    batch_index: int,
    completed_request_ids: Sequence[str] = (),
    execution_policy: EngineDeepExecutionPolicy = (
        DEFAULT_ENGINE_DEEP_EXECUTION_POLICY
    ),
) -> tuple[EngineDeepBatch, dict[str, object]]:
    """Replay the episode plan once and emit one canonical dry batch."""

    validate_engine_episode_plan(episode_plan)
    return _build_engine_deep_batch_plan_after_replay(
        episode_plan,
        batch_index=batch_index,
        completed_request_ids=completed_request_ids,
        execution_policy=execution_policy,
    )


def _build_engine_deep_batch_plan_after_replay(
    episode_plan: EngineEpisodePlan,
    *,
    batch_index: int,
    completed_request_ids: Sequence[str],
    execution_policy: EngineDeepExecutionPolicy,
) -> tuple[EngineDeepBatch, dict[str, object]]:
    batch = _derive_engine_deep_batch_after_replay(
        episode_plan,
        batch_index=batch_index,
        completed_request_ids=completed_request_ids,
        execution_policy=execution_policy,
    )
    return batch, batch._mapping_unchecked()


def validate_engine_deep_batch(batch: EngineDeepBatch) -> None:
    if not isinstance(batch, EngineDeepBatch):
        raise EngineDeepExecutionError("batch must be EngineDeepBatch")
    try:
        batch.__post_init__()
        validate_engine_episode_plan(batch.episode_plan)
        expected = _derive_engine_deep_batch_after_replay(
            batch.episode_plan,
            batch_index=batch.batch_index,
            completed_request_ids=batch.completed_request_ids,
            execution_policy=batch.execution_policy,
        )
    except (EngineDeepExecutionError, EngineEpisodePlanError):
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineDeepExecutionError("deep batch is structurally forged") from None
    if batch.requests != expected.requests:
        raise EngineDeepExecutionError(
            "deep batch requests disagree with complete episode-plan replay"
        )


@dataclass(frozen=True, slots=True)
class EngineDeepEngineContract:
    contract_id: str
    episode_policy_id: str
    engine_name: str
    engine_author: str
    engine_binary_sha256: str
    node_limit: int
    alternative_line_count: int
    hash_mebibytes: int
    timeout_milliseconds: int
    threads: int = 1
    adapter_version: str = STOCKFISH_DEEP_ADAPTER_VERSION

    def __post_init__(self) -> None:
        _identifier(self.contract_id, "deep engine contract_id")
        _identifier(self.episode_policy_id, "deep engine episode_policy_id")
        _text(self.engine_name, "deep engine_name")
        _text(self.engine_author, "deep engine_author")
        if not re.fullmatch(r"[0-9a-f]{64}", self.engine_binary_sha256):
            raise EngineDeepExecutionError("deep engine binary SHA-256 is malformed")
        _strict_int(self.node_limit, "deep engine node_limit", 1_000, 1_000_000)
        _strict_int(
            self.alternative_line_count,
            "deep engine alternative_line_count",
            2,
            10,
        )
        _strict_int(self.hash_mebibytes, "deep engine hash_mebibytes", 1, 1_024)
        _strict_int(
            self.timeout_milliseconds,
            "deep engine timeout_milliseconds",
            2_000,
            120_000,
        )
        if (
            self.threads != 1
            or self.adapter_version
            not in SUPPORTED_STOCKFISH_DEEP_ADAPTER_VERSIONS
        ):
            raise EngineDeepExecutionError(
                "deep engine deterministic contract is invalid"
            )
        if self.contract_id != semantic_id(
            ENGINE_DEEP_ENGINE_CONTRACT_VERSION, self._content_mapping()
        ):
            raise EngineDeepExecutionError("deep engine contract identity is inconsistent")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "adapter_version": self.adapter_version,
            "alternative_line_count": self.alternative_line_count,
            "clear_hash_between_requests": True,
            "engine_author": self.engine_author,
            "engine_binary_sha256": self.engine_binary_sha256,
            "engine_name": self.engine_name,
            "episode_policy_id": self.episode_policy_id,
            "hash_mebibytes": self.hash_mebibytes,
            "multipv_required": True,
            "node_limit": self.node_limit,
            "searchmoves_constrained": True,
            "show_wdl": True,
            "threads": self.threads,
            "timeout_milliseconds": self.timeout_milliseconds,
        }

    def to_mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "deep engine contract")
        return {"contract_id": self.contract_id, **self._content_mapping()}

    @classmethod
    def from_identity(
        cls,
        identity: EngineIdentity,
        *,
        episode_policy: EngineEpisodePolicy,
    ) -> "EngineDeepEngineContract":
        if not isinstance(identity, EngineIdentity):
            raise EngineDeepExecutionError("deep engine identity is not typed")
        _text(identity.name, "deep engine identity name")
        _text(identity.author, "deep engine identity author")
        if not re.fullmatch(r"[0-9a-f]{64}", identity.binary_sha256):
            raise EngineDeepExecutionError("deep engine identity hash is malformed")
        _typed_revalidate(episode_policy, "deep episode policy")
        content = {
            "adapter_version": STOCKFISH_DEEP_ADAPTER_VERSION,
            "alternative_line_count": episode_policy.alternative_line_count,
            "clear_hash_between_requests": True,
            "engine_author": identity.author,
            "engine_binary_sha256": identity.binary_sha256,
            "engine_name": identity.name,
            "episode_policy_id": episode_policy.policy_id,
            "hash_mebibytes": episode_policy.hash_mebibytes,
            "multipv_required": True,
            "node_limit": episode_policy.deep_node_limit,
            "searchmoves_constrained": True,
            "show_wdl": True,
            "threads": 1,
            "timeout_milliseconds": episode_policy.timeout_milliseconds,
        }
        return cls(
            contract_id=semantic_id(ENGINE_DEEP_ENGINE_CONTRACT_VERSION, content),
            episode_policy_id=episode_policy.policy_id,
            engine_name=identity.name,
            engine_author=identity.author,
            engine_binary_sha256=identity.binary_sha256,
            node_limit=episode_policy.deep_node_limit,
            alternative_line_count=episode_policy.alternative_line_count,
            hash_mebibytes=episode_policy.hash_mebibytes,
            timeout_milliseconds=episode_policy.timeout_milliseconds,
        )


def _validate_engine_contract_for_plan(
    contract: EngineDeepEngineContract,
    episode_plan: EngineEpisodePlan,
) -> None:
    _typed_revalidate(contract, "deep engine contract")
    policy = episode_plan.policy
    if (
        contract.episode_policy_id != policy.policy_id
        or contract.node_limit != policy.deep_node_limit
        or contract.alternative_line_count != policy.alternative_line_count
        or contract.hash_mebibytes != policy.hash_mebibytes
        or contract.timeout_milliseconds != policy.timeout_milliseconds
        or contract.threads != policy.threads
    ):
        raise EngineDeepExecutionError(
            "deep engine contract disagrees with the episode policy"
        )


@dataclass(frozen=True, slots=True)
class EngineDeepLineObservation:
    observation_id: str
    plan_id: str
    request_id: str
    request_kind: str
    transition_id: str
    root_node_id: str
    engine_contract_id: str
    line_rank: int
    fen: str
    side_to_move: str
    score_kind: str
    centipawns_white: int | None
    mate_for_white: int | None
    numeric_white: int
    wdl_white: tuple[int, int, int]
    root_move_uci: str
    depth: int
    selective_depth: int
    nodes: int
    pv_uci: tuple[str, ...]

    def __post_init__(self) -> None:
        for value, label in (
            (self.observation_id, "deep line observation_id"),
            (self.plan_id, "deep line plan_id"),
            (self.request_id, "deep line request_id"),
            (self.transition_id, "deep line transition_id"),
            (self.root_node_id, "deep line root_node_id"),
            (self.engine_contract_id, "deep line engine_contract_id"),
        ):
            _identifier(value, label)
        if self.request_kind not in _REQUEST_KINDS:
            raise EngineDeepExecutionError("deep line request kind is invalid")
        _strict_int(self.line_rank, "deep line rank", 1, 10)
        _ply, expected_side = _fen_metadata(self.fen)
        if self.side_to_move != expected_side:
            raise EngineDeepExecutionError("deep line side disagrees with its FEN")
        if self.score_kind not in {"cp", "mate"}:
            raise EngineDeepExecutionError("deep line score kind is invalid")
        if type(self.numeric_white) is not int:
            raise EngineDeepExecutionError("deep line numeric score is invalid")
        if self.score_kind == "cp":
            if (
                type(self.centipawns_white) is not int
                or self.mate_for_white is not None
                or abs(self.centipawns_white) > MATE_NUMERIC_CP
                or self.numeric_white != self.centipawns_white
            ):
                raise EngineDeepExecutionError("deep centipawn line is invalid")
        elif (
            self.centipawns_white is not None
            or type(self.mate_for_white) is not int
            or self.mate_for_white == 0
            or abs(self.mate_for_white) > 10**9
        ):
            raise EngineDeepExecutionError("deep mate line is invalid")
        else:
            distance_penalty = min(abs(self.mate_for_white), 999) * 10
            expected_numeric = (
                1 if self.mate_for_white > 0 else -1
            ) * (MATE_NUMERIC_CP - distance_penalty)
            if self.numeric_white != expected_numeric:
                raise EngineDeepExecutionError("deep mate numeric score is invalid")
        if (
            type(self.wdl_white) is not tuple
            or len(self.wdl_white) != 3
            or any(type(value) is not int or value < 0 for value in self.wdl_white)
            or sum(self.wdl_white) != 1_000
        ):
            raise EngineDeepExecutionError("deep line WDL is invalid")
        if not isinstance(self.root_move_uci, str) or not _MOVE_RE.fullmatch(
            self.root_move_uci
        ):
            raise EngineDeepExecutionError("deep line root move is malformed")
        _strict_int(self.depth, "deep line depth", 1, 10**9)
        _strict_int(self.selective_depth, "deep line selective_depth", 0, 10**9)
        _strict_int(self.nodes, "deep line nodes", 1, 10**12)
        if (
            type(self.pv_uci) is not tuple
            or not self.pv_uci
            or len(self.pv_uci) > MAX_ENGINE_DEEP_PV_PLIES
            or any(
                not isinstance(move, str) or not _MOVE_RE.fullmatch(move)
                for move in self.pv_uci
            )
            or self.pv_uci[0] != self.root_move_uci
        ):
            raise EngineDeepExecutionError("deep line PV is malformed")
        if self.observation_id != semantic_id(
            ENGINE_DEEP_LINE_OBSERVATION_VERSION, self._content_mapping()
        ):
            raise EngineDeepExecutionError("deep line identity is inconsistent")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "centipawns_white": self.centipawns_white,
            "depth": self.depth,
            "engine_contract_id": self.engine_contract_id,
            "fen": self.fen,
            "line_rank": self.line_rank,
            "mate_for_white": self.mate_for_white,
            "nodes": self.nodes,
            "numeric_white": self.numeric_white,
            "plan_id": self.plan_id,
            "pv_uci": list(self.pv_uci),
            "request_id": self.request_id,
            "request_kind": self.request_kind,
            "root_move_uci": self.root_move_uci,
            "root_node_id": self.root_node_id,
            "score_kind": self.score_kind,
            "selective_depth": self.selective_depth,
            "side_to_move": self.side_to_move,
            "transition_id": self.transition_id,
            "wdl_white": list(self.wdl_white),
        }

    def _mapping(self) -> dict[str, object]:
        _typed_revalidate(self, "deep line observation")
        return {"observation_id": self.observation_id, **self._content_mapping()}


def _observation_from_position(
    *,
    episode_plan: EngineEpisodePlan,
    request: EngineDeepRequest,
    contract: EngineDeepEngineContract,
    line_rank: int,
    position: PositionEvaluation,
) -> EngineDeepLineObservation:
    ply, side = _fen_metadata(request.root_fen)
    if (
        position.match_id != request.request_id
        or position.position_index != ply
        or position.fen != request.root_fen
        or position.side_to_move != side
    ):
        raise EngineDeepExecutionError(
            "engine line disagrees with its replay-bound deep request"
        )
    pv = tuple(position.pv_uci.split()) if position.pv_uci else ()
    content = {
        "centipawns_white": position.centipawns_white,
        "depth": position.depth,
        "engine_contract_id": contract.contract_id,
        "fen": position.fen,
        "line_rank": line_rank,
        "mate_for_white": position.mate_for_white,
        "nodes": position.nodes,
        "numeric_white": position.numeric_white,
        "plan_id": episode_plan._plan_id_unchecked(),
        "pv_uci": list(pv),
        "request_id": request.request_id,
        "request_kind": request.request_kind,
        "root_move_uci": position.best_move_uci,
        "root_node_id": request.root_node_id,
        "score_kind": position.score_kind,
        "selective_depth": position.selective_depth,
        "side_to_move": position.side_to_move,
        "transition_id": request.transition_id,
        "wdl_white": list(position.wdl_white),
    }
    return EngineDeepLineObservation(
        observation_id=semantic_id(ENGINE_DEEP_LINE_OBSERVATION_VERSION, content),
        plan_id=episode_plan._plan_id_unchecked(),
        request_id=request.request_id,
        request_kind=request.request_kind,
        transition_id=request.transition_id,
        root_node_id=request.root_node_id,
        engine_contract_id=contract.contract_id,
        line_rank=line_rank,
        fen=position.fen,
        side_to_move=position.side_to_move,
        score_kind=position.score_kind,
        centipawns_white=position.centipawns_white,
        mate_for_white=position.mate_for_white,
        numeric_white=position.numeric_white,
        wdl_white=position.wdl_white,
        root_move_uci=position.best_move_uci,
        depth=position.depth,
        selective_depth=position.selective_depth,
        nodes=position.nodes,
        pv_uci=pv,
    )


class EngineDeepEvaluator(Protocol):
    @property
    def contract(self) -> EngineDeepEngineContract: ...

    def evaluate(
        self, request: EngineDeepRequest
    ) -> tuple[PositionEvaluation, ...]: ...


def _validate_observation_binding(
    observation: EngineDeepLineObservation,
    *,
    request: EngineDeepRequest,
    plan_id: str,
    contract_id: str,
) -> None:
    _typed_revalidate(observation, "deep line observation")
    _ply, side = _fen_metadata(request.root_fen)
    if (
        observation.plan_id != plan_id
        or observation.request_id != request.request_id
        or observation.request_kind != request.request_kind
        or observation.transition_id != request.transition_id
        or observation.root_node_id != request.root_node_id
        or observation.engine_contract_id != contract_id
        or observation.fen != request.root_fen
        or observation.side_to_move != side
    ):
        raise EngineDeepExecutionError(
            "deep line observation has foreign request lineage"
        )
    if (
        request.request_kind == "root_played_move"
        and observation.root_move_uci != request.played_move_uci
    ):
        raise EngineDeepExecutionError(
            "played-move deep line violates its root constraint"
        )
    try:
        _validate_deep_variation(observation.fen, observation.pv_uci)
    except StockfishProtocolError as exc:
        raise EngineDeepExecutionError(
            "deep line observation contains an illegal PV"
        ) from exc


@dataclass(frozen=True, slots=True)
class EngineDeepBatchResult:
    batch: EngineDeepBatch
    engine_contract: EngineDeepEngineContract
    observations: tuple[EngineDeepLineObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.batch, EngineDeepBatch):
            raise EngineDeepExecutionError("deep result batch is not typed")
        if not isinstance(self.engine_contract, EngineDeepEngineContract):
            raise EngineDeepExecutionError("deep result engine contract is not typed")
        _typed_revalidate(self.engine_contract, "deep result engine contract")
        if type(self.observations) is not tuple or not self.observations:
            raise EngineDeepExecutionError("deep result observations are invalid")
        pending = self.batch.pending_requests
        expected_count = sum(request.multi_pv for request in pending)
        if len(self.observations) != expected_count:
            raise EngineDeepExecutionError(
                "deep result observations do not cover pending work"
            )
        plan_id = self.batch.episode_plan._plan_id_unchecked()
        offset = 0
        for request in pending:
            request_lines = self.observations[offset : offset + request.multi_pv]
            offset += request.multi_pv
            if tuple(line.line_rank for line in request_lines) != tuple(
                range(1, request.multi_pv + 1)
            ):
                raise EngineDeepExecutionError(
                    "deep result line ranks are incomplete or noncanonical"
                )
            roots: list[str] = []
            for line in request_lines:
                if not isinstance(line, EngineDeepLineObservation):
                    raise EngineDeepExecutionError(
                        "deep result observation is not typed"
                    )
                _validate_observation_binding(
                    line,
                    request=request,
                    plan_id=plan_id,
                    contract_id=self.engine_contract.contract_id,
                )
                roots.append(line.root_move_uci)
            if len(set(roots)) != len(roots):
                raise EngineDeepExecutionError(
                    "deep result repeats a root move within one request"
                )

    def _content_mapping_unchecked(self) -> dict[str, object]:
        return {
            "batch_id": self.batch._batch_id_unchecked(),
            "claim_boundary": {
                "deep_analysis_performed": True,
                "engine_identity_content_bound": True,
                "engine_origin_independently_authenticated": False,
                "engine_values_structurally_validated": True,
                "episode_plan_source_replayed": True,
                "outcomes_used": False,
                "persistence_performed": False,
                "puzzle_claimed": False,
            },
            "contract_version": ENGINE_DEEP_BATCH_RESULT_VERSION,
            "engine_contract": self.engine_contract.to_mapping(),
            "observation_count": len(self.observations),
            "observations": [line._mapping() for line in self.observations],
            "plan_id": self.batch.episode_plan._plan_id_unchecked(),
            "selection_id": self.batch._selection_id_unchecked(),
        }

    def _result_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_DEEP_BATCH_RESULT_VERSION, self._content_mapping_unchecked()
        )

    @property
    def result_id(self) -> str:
        validate_engine_deep_batch_result(self)
        mapping, _raw = _bounded_result_mapping_unchecked(self)
        return str(mapping["result_id"])

    def to_mapping(self) -> dict[str, object]:
        validate_engine_deep_batch_result(self)
        mapping, _raw = _bounded_result_mapping_unchecked(self)
        return mapping


def execute_engine_deep_batch(
    batch: EngineDeepBatch,
    evaluator: EngineDeepEvaluator,
) -> EngineDeepBatchResult:
    """Evaluate exactly the pending requests in canonical plan order."""

    validate_engine_deep_batch(batch)
    return _execute_engine_deep_batch_after_replay(batch, evaluator)


def _execute_engine_deep_batch_after_replay(
    batch: EngineDeepBatch,
    evaluator: EngineDeepEvaluator,
) -> EngineDeepBatchResult:
    pending = batch.pending_requests
    if not pending:
        raise EngineDeepExecutionError("deep batch has no pending requests")
    try:
        contract = evaluator.contract
    except (AttributeError, TypeError, ValueError):
        raise EngineDeepExecutionError("deep evaluator has no valid contract") from None
    if not isinstance(contract, EngineDeepEngineContract):
        raise EngineDeepExecutionError("deep evaluator contract is not typed")
    _validate_engine_contract_for_plan(contract, batch.episode_plan)
    observations: list[EngineDeepLineObservation] = []
    plan_request_indexes = {
        request.request_id: index
        for index, request in enumerate(batch.episode_plan.deep_requests)
    }
    for request in pending:
        try:
            positions = evaluator.evaluate(request)
        except EngineDeepExecutionError:
            raise
        except (AttributeError, TypeError, ValueError, StockfishProtocolError) as exc:
            safe_detail = (
                f"StockfishProtocolError: {exc}"
                if isinstance(exc, StockfishProtocolError)
                else type(exc).__name__
            )
            raise EngineDeepExecutionError(
                "deep evaluator failed canonical request "
                f"index={plan_request_indexes[request.request_id]} "
                f"request_id={request.request_id} "
                f"kind={request.request_kind} "
                f"transition_id={request.transition_id} "
                f"root_node_id={request.root_node_id}: {safe_detail}"
            ) from exc
        if (
            type(positions) is not tuple
            or len(positions) != request.multi_pv
            or any(not isinstance(position, PositionEvaluation) for position in positions)
        ):
            raise EngineDeepExecutionError(
                "deep evaluator returned an invalid ranked line set"
            )
        observations.extend(
            _observation_from_position(
                episode_plan=batch.episode_plan,
                request=request,
                contract=contract,
                line_rank=rank,
                position=position,
            )
            for rank, position in enumerate(positions, start=1)
        )
    return EngineDeepBatchResult(
        batch=batch,
        engine_contract=contract,
        observations=tuple(observations),
    )


def validate_engine_deep_batch_result(result: EngineDeepBatchResult) -> None:
    if not isinstance(result, EngineDeepBatchResult):
        raise EngineDeepExecutionError("result must be EngineDeepBatchResult")
    try:
        result.__post_init__()
        validate_engine_deep_batch(result.batch)
        _validate_engine_contract_for_plan(
            result.engine_contract, result.batch.episode_plan
        )
    except (EngineDeepExecutionError, EngineEpisodePlanError):
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineDeepExecutionError("deep result is structurally forged") from None


@dataclass(frozen=True, slots=True)
class EngineDeepEvidenceSet:
    """One engine contract's complete request-level results across resumes."""

    episode_plan: EngineEpisodePlan
    engine_contract: EngineDeepEngineContract
    observations: tuple[EngineDeepLineObservation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.episode_plan, EngineEpisodePlan):
            raise EngineDeepExecutionError("deep evidence episode plan is not typed")
        if not isinstance(self.engine_contract, EngineDeepEngineContract):
            raise EngineDeepExecutionError("deep evidence engine contract is not typed")
        self.episode_plan.__post_init__()
        _validate_engine_contract_for_plan(
            self.engine_contract, self.episode_plan
        )
        if (
            type(self.observations) is not tuple
            or not self.observations
            or len(self.observations) > MAX_ENGINE_DEEP_LINES
        ):
            raise EngineDeepExecutionError("deep evidence observations are invalid")
        request_by_id = {
            request.request_id: request
            for request in self.episode_plan.deep_requests
        }
        order = {
            request.request_id: index
            for index, request in enumerate(self.episode_plan.deep_requests)
        }
        keys = tuple(
            (order.get(line.request_id, -1), line.line_rank)
            for line in self.observations
        )
        if keys != tuple(sorted(keys)) or len(
            {(line.request_id, line.line_rank) for line in self.observations}
        ) != len(self.observations):
            raise EngineDeepExecutionError(
                "deep evidence line order or identity is not canonical"
            )
        plan_id = self.episode_plan._plan_id_unchecked()
        grouped: dict[str, list[EngineDeepLineObservation]] = {}
        for line in self.observations:
            if not isinstance(line, EngineDeepLineObservation):
                raise EngineDeepExecutionError("deep evidence line is not typed")
            request = request_by_id.get(line.request_id)
            if request is None:
                raise EngineDeepExecutionError("deep evidence contains foreign work")
            _validate_observation_binding(
                line,
                request=request,
                plan_id=plan_id,
                contract_id=self.engine_contract.contract_id,
            )
            grouped.setdefault(line.request_id, []).append(line)
        for request_id, lines in grouped.items():
            request = request_by_id[request_id]
            if tuple(line.line_rank for line in lines) != tuple(
                range(1, request.multi_pv + 1)
            ):
                raise EngineDeepExecutionError(
                    "deep evidence contains a partial request result"
                )
            if len({line.root_move_uci for line in lines}) != len(lines):
                raise EngineDeepExecutionError(
                    "deep evidence repeats a request root move"
                )

    @property
    def completed_request_ids(self) -> tuple[str, ...]:
        observed = {line.request_id for line in self.observations}
        return tuple(
            request.request_id
            for request in self.episode_plan.deep_requests
            if request.request_id in observed
        )

    @property
    def missing_request_ids(self) -> tuple[str, ...]:
        completed = set(self.completed_request_ids)
        return tuple(
            request.request_id
            for request in self.episode_plan.deep_requests
            if request.request_id not in completed
        )

    def _content_mapping_unchecked(self) -> dict[str, object]:
        completed = self.completed_request_ids
        missing = self.missing_request_ids
        observation_ids = tuple(line.observation_id for line in self.observations)
        return {
            "claim_boundary": {
                "deep_analysis_performed": True,
                "engine_origin_independently_authenticated": False,
                "engine_values_structurally_validated": True,
                "episode_plan_source_replayed": True,
                "outcomes_used": False,
                "store_presence_claimed": False,
            },
            "completed_request_count": len(completed),
            "contract_version": ENGINE_DEEP_EVIDENCE_SET_VERSION,
            "engine_contract": self.engine_contract.to_mapping(),
            "line_observation_count": len(self.observations),
            "missing_request_count": len(missing),
            "ordered_completed_request_id_digest": _ordered_digest(completed),
            "ordered_missing_request_id_digest": _ordered_digest(missing),
            "ordered_observation_id_digest": _ordered_digest(observation_ids),
            "plan_id": self.episode_plan._plan_id_unchecked(),
        }

    def _evidence_set_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_DEEP_EVIDENCE_SET_VERSION, self._content_mapping_unchecked()
        )

    def _mapping_unchecked(self) -> dict[str, object]:
        return {
            "evidence_set_id": self._evidence_set_id_unchecked(),
            **self._content_mapping_unchecked(),
        }

    @property
    def evidence_set_id(self) -> str:
        validate_engine_deep_evidence_set(self)
        return self._evidence_set_id_unchecked()

    def to_mapping(self) -> dict[str, object]:
        validate_engine_deep_evidence_set(self)
        return self._mapping_unchecked()


def _build_engine_deep_evidence_set_after_replay(
    episode_plan: EngineEpisodePlan,
    engine_contract: EngineDeepEngineContract,
    observations: Iterable[EngineDeepLineObservation],
) -> EngineDeepEvidenceSet:
    try:
        values = tuple(islice(iter(observations), MAX_ENGINE_DEEP_LINES + 1))
    except TypeError:
        raise EngineDeepExecutionError("deep observations must be iterable") from None
    if not values or len(values) > MAX_ENGINE_DEEP_LINES:
        raise EngineDeepExecutionError(
            "deep observations are empty or exceed the line bound"
        )
    order = {
        request.request_id: index
        for index, request in enumerate(episode_plan.deep_requests)
    }
    try:
        ordered = tuple(
            sorted(values, key=lambda line: (order[line.request_id], line.line_rank))
        )
    except (AttributeError, KeyError, TypeError):
        raise EngineDeepExecutionError("deep observations contain foreign work") from None
    return EngineDeepEvidenceSet(
        episode_plan=episode_plan,
        engine_contract=engine_contract,
        observations=ordered,
    )


def build_engine_deep_evidence_set(
    results: Iterable[EngineDeepBatchResult],
) -> EngineDeepEvidenceSet:
    try:
        values = tuple(islice(iter(results), MAX_ENGINE_DEEP_REQUESTS + 1))
    except TypeError:
        raise EngineDeepExecutionError("deep results must be iterable") from None
    if not values or len(values) > MAX_ENGINE_DEEP_REQUESTS:
        raise EngineDeepExecutionError("deep results are empty or exceed the bound")
    first = values[0]
    validate_engine_deep_batch_result(first)
    plan = first.batch.episode_plan
    contract = first.engine_contract
    observations = list(first.observations)
    for result in values[1:]:
        validate_engine_deep_batch_result(result)
        if result.batch.episode_plan is not plan:
            raise EngineDeepExecutionError(
                "deep results do not retain one replayed episode plan"
            )
        if result.engine_contract != contract:
            raise EngineDeepExecutionError("deep results mix engine contracts")
        observations.extend(result.observations)
    return _build_engine_deep_evidence_set_after_replay(
        plan, contract, observations
    )


def validate_engine_deep_evidence_set(
    evidence_set: EngineDeepEvidenceSet,
) -> None:
    if not isinstance(evidence_set, EngineDeepEvidenceSet):
        raise EngineDeepExecutionError(
            "evidence_set must be EngineDeepEvidenceSet"
        )
    try:
        evidence_set.__post_init__()
        validate_engine_episode_plan(evidence_set.episode_plan)
    except (EngineDeepExecutionError, EngineEpisodePlanError):
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineDeepExecutionError(
            "deep evidence set is structurally forged"
        ) from None


def _bounded_result_mapping_unchecked(
    result: EngineDeepBatchResult,
) -> tuple[dict[str, object], bytes]:
    try:
        content = result._content_mapping_unchecked()
        mapping = {
            "result_id": semantic_id(ENGINE_DEEP_BATCH_RESULT_VERSION, content),
            **content,
        }
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
    except (AttributeError, TypeError, ValueError, UnicodeError) as exc:
        raise EngineDeepExecutionError(
            "deep result cannot be canonically emitted"
        ) from exc
    if len(raw) > MAX_ENGINE_DEEP_RESULT_BYTES:
        raise EngineDeepExecutionError("canonical deep result exceeds its byte bound")
    return mapping, raw


def render_engine_deep_batch_result_bytes(result: EngineDeepBatchResult) -> bytes:
    validate_engine_deep_batch_result(result)
    _mapping, raw = _bounded_result_mapping_unchecked(result)
    return raw


def validate_engine_deep_batch_result_bytes(
    raw: bytes,
    *,
    batch: EngineDeepBatch,
    engine_contract: EngineDeepEngineContract,
    observations: Iterable[EngineDeepLineObservation],
) -> EngineDeepBatchResult:
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_ENGINE_DEEP_RESULT_BYTES:
        raise EngineDeepExecutionError("deep result bytes are empty or oversized")
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError, ValueError):
        raise EngineDeepExecutionError("deep result JSON is malformed") from None
    try:
        bounded_observations = tuple(
            islice(iter(observations), MAX_ENGINE_DEEP_LINES + 1)
        )
    except TypeError:
        raise EngineDeepExecutionError(
            "deep observations must be iterable"
        ) from None
    if len(bounded_observations) > MAX_ENGINE_DEEP_LINES:
        raise EngineDeepExecutionError("deep observations exceed the line bound")
    result = EngineDeepBatchResult(
        batch=batch,
        engine_contract=engine_contract,
        observations=bounded_observations,
    )
    expected = render_engine_deep_batch_result_bytes(result)
    if not isinstance(parsed, dict) or raw != expected:
        raise EngineDeepExecutionError(
            "deep result bytes disagree with complete source replay"
        )
    return result


class StockfishDeepEvaluator:
    """One explicit Stockfish process bound to one replayed episode plan."""

    def __init__(self, episode_plan: EngineEpisodePlan, engine_path: Path) -> None:
        validate_engine_episode_plan(episode_plan)
        self._initialize_after_replay(episode_plan, engine_path)

    def _initialize_after_replay(
        self, episode_plan: EngineEpisodePlan, engine_path: Path
    ) -> None:
        self._episode_plan = episode_plan
        policy = episode_plan.policy
        self._config = StockfishConfig(
            engine_path=engine_path,
            node_limit=policy.deep_node_limit,
            hash_mebibytes=policy.hash_mebibytes,
            timeout_seconds=policy.timeout_milliseconds / 1_000,
        )
        self._runner: StockfishRunner | None = None
        self._contract: EngineDeepEngineContract | None = None

    @classmethod
    def _from_replayed_episode_plan(
        cls, episode_plan: EngineEpisodePlan, engine_path: Path
    ) -> "StockfishDeepEvaluator":
        instance = cls.__new__(cls)
        instance._initialize_after_replay(episode_plan, engine_path)
        return instance

    def __enter__(self) -> "StockfishDeepEvaluator":
        if self._runner is not None:
            raise EngineDeepExecutionError("Stockfish deep evaluator cannot start twice")
        runner = StockfishRunner(self._config)
        try:
            runner.__enter__()
            contract = EngineDeepEngineContract.from_identity(
                runner.identity,
                episode_policy=self._episode_plan.policy,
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
    def contract(self) -> EngineDeepEngineContract:
        if self._contract is None:
            raise EngineDeepExecutionError("Stockfish deep evaluator is not running")
        return self._contract

    def evaluate(
        self, request: EngineDeepRequest
    ) -> tuple[PositionEvaluation, ...]:
        runner = self._runner
        if runner is None:
            raise EngineDeepExecutionError("Stockfish deep evaluator is not running")
        try:
            request.__post_init__()
        except EngineEpisodePlanError as exc:
            raise EngineDeepExecutionError("deep request is invalid") from exc
        ply, _side = _fen_metadata(request.root_fen)
        return runner.analyse_fen_lines(
            match_id=request.request_id,
            position_index=ply,
            fen=request.root_fen,
            multi_pv=request.multi_pv,
            search_moves=request.search_moves,
        )


__all__ = [
    "DEFAULT_ENGINE_DEEP_EXECUTION_POLICY",
    "ENGINE_DEEP_BATCH_RESULT_VERSION",
    "ENGINE_DEEP_BATCH_VERSION",
    "ENGINE_DEEP_ENGINE_CONTRACT_VERSION",
    "ENGINE_DEEP_EVIDENCE_SET_VERSION",
    "ENGINE_DEEP_EXECUTION_POLICY_VERSION",
    "ENGINE_DEEP_LINE_OBSERVATION_VERSION",
    "MAX_ENGINE_DEEP_BATCH_SIZE",
    "MAX_ENGINE_DEEP_RESULT_BYTES",
    "EngineDeepBatch",
    "EngineDeepBatchResult",
    "EngineDeepEngineContract",
    "EngineDeepEvidenceSet",
    "EngineDeepExecutionError",
    "EngineDeepExecutionPolicy",
    "EngineDeepLineObservation",
    "StockfishDeepEvaluator",
    "build_engine_deep_batch_plan",
    "build_engine_deep_evidence_set",
    "execute_engine_deep_batch",
    "render_engine_deep_batch_result_bytes",
    "select_engine_deep_batch",
    "validate_engine_deep_batch",
    "validate_engine_deep_batch_result",
    "validate_engine_deep_batch_result_bytes",
    "validate_engine_deep_evidence_set",
]
