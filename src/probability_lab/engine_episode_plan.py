"""Outcome-blind interpretation of shallow engine screens into deep work.

The module consumes a source-replayed :class:`EngineScreenEvidenceSet`.
It derives mover-perspective WDL losses for every non-forced transition,
coalesces qualifying transitions into per-game episodes only after shallow
coverage is complete, and plans bounded deep searches.  It never consumes a
game result and never starts an engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Final, Sequence

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.domain import DomainValidationError
from probability_lab.engine_event_plan import EnginePrefixNode
from probability_lab.engine_screening import (
    EngineScreenEvidenceSet,
    EngineScreenObservation,
    EngineScreeningError,
    validate_engine_screen_evidence_set,
)


ENGINE_EPISODE_POLICY_VERSION: Final = "chess-engine-episode-policy-v1"
ENGINE_SWING_EVENT_VERSION: Final = "chess-engine-swing-event-v1"
ENGINE_CRITICAL_EPISODE_VERSION: Final = "chess-engine-critical-episode-v1"
ENGINE_DEEP_REQUEST_VERSION: Final = "chess-engine-deep-request-v1"
ENGINE_EPISODE_COVERAGE_VERSION: Final = "chess-engine-episode-coverage-v1"
ENGINE_EPISODE_PLAN_VERSION: Final = "chess-engine-episode-plan-v1"
ENGINE_TRANSITION_VERSION: Final = "chess-engine-transition-v1"

MAX_ENGINE_EPISODE_TRANSITIONS: Final = 100_000
MAX_ENGINE_SWING_EVENTS: Final = 20_000
MAX_ENGINE_CRITICAL_EPISODES: Final = 20_000
MAX_ENGINE_EPISODE_PLAN_BYTES: Final = 8 * 1024 * 1024
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*-v[0-9]+:[0-9a-f]{64}$")
_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.ASCII)
_REJECTION_REASONS = (
    "missing_before_screen",
    "missing_after_screen",
    "screen_best_matches_played",
    "wdl_loss_below_threshold",
    "qualifying_wdl_loss",
)
_BLOCKERS = ("screening_incomplete",)
_REQUEST_KINDS = ("root_multipv_alternatives", "root_played_move")


class EngineEpisodePlanError(DomainValidationError):
    """The shallow interpretation policy or replay-derived plan is invalid."""


def _strict_int(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EngineEpisodePlanError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise EngineEpisodePlanError(f"{label} is malformed")
    return value


def _move(value: object, label: str) -> str:
    if not isinstance(value, str) or not _MOVE_RE.fullmatch(value):
        raise EngineEpisodePlanError(f"{label} is malformed")
    return value


def _typed_revalidate(value: object, label: str) -> None:
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except (EngineEpisodePlanError, EngineScreeningError):
        raise
    except (AttributeError, TypeError, ValueError):
        raise EngineEpisodePlanError(f"{label} is structurally invalid") from None


def _ordered_digest(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class EngineEpisodePolicy:
    """Frozen scientific and execution-planning choices."""

    minimum_wdl_loss_millionths: int = 100_000
    max_episode_gap_plies: int = 2
    max_episode_span_plies: int = 6
    max_events_per_episode: int = 8
    max_selected_episodes: int = 128
    max_selected_episodes_per_game: int = 3
    max_deep_transitions: int = 64
    deep_node_limit: int = 50_000
    alternative_line_count: int = 3
    hash_mebibytes: int = 16
    timeout_milliseconds: int = 60_000
    threads: int = 1
    clear_hash_between_requests: bool = True
    show_wdl: bool = True
    contract_version: str = ENGINE_EPISODE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != ENGINE_EPISODE_POLICY_VERSION:
            raise EngineEpisodePlanError("engine episode policy version is unsupported")
        _strict_int(
            self.minimum_wdl_loss_millionths,
            "minimum_wdl_loss_millionths",
            1,
            1_000_000,
        )
        _strict_int(self.max_episode_gap_plies, "max_episode_gap_plies", 1, 16)
        _strict_int(self.max_episode_span_plies, "max_episode_span_plies", 1, 32)
        if self.max_episode_span_plies < self.max_episode_gap_plies:
            raise EngineEpisodePlanError(
                "episode span must not be shorter than its adjacency gap"
            )
        _strict_int(self.max_events_per_episode, "max_events_per_episode", 1, 32)
        _strict_int(self.max_selected_episodes, "max_selected_episodes", 1, 1_024)
        _strict_int(
            self.max_selected_episodes_per_game,
            "max_selected_episodes_per_game",
            1,
            64,
        )
        _strict_int(self.max_deep_transitions, "max_deep_transitions", 1, 512)
        if self.max_deep_transitions > self.max_selected_episodes:
            raise EngineEpisodePlanError(
                "deep-transition cap exceeds selected-episode cap"
            )
        _strict_int(self.deep_node_limit, "deep_node_limit", 1_000, 1_000_000)
        _strict_int(self.alternative_line_count, "alternative_line_count", 2, 10)
        _strict_int(self.hash_mebibytes, "hash_mebibytes", 1, 1_024)
        _strict_int(
            self.timeout_milliseconds,
            "timeout_milliseconds",
            2_000,
            120_000,
        )
        if self.threads != 1:
            raise EngineEpisodePlanError("deep planning requires exactly one thread")
        if self.clear_hash_between_requests is not True or self.show_wdl is not True:
            raise EngineEpisodePlanError(
                "deep planning requires hash reset and WDL for every request"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "alternative_line_count": self.alternative_line_count,
            "clear_hash_between_requests": self.clear_hash_between_requests,
            "contract_version": self.contract_version,
            "deep_node_limit": self.deep_node_limit,
            "hash_mebibytes": self.hash_mebibytes,
            "max_deep_transitions": self.max_deep_transitions,
            "max_episode_gap_plies": self.max_episode_gap_plies,
            "max_episode_span_plies": self.max_episode_span_plies,
            "max_events_per_episode": self.max_events_per_episode,
            "max_selected_episodes": self.max_selected_episodes,
            "max_selected_episodes_per_game": (
                self.max_selected_episodes_per_game
            ),
            "minimum_wdl_loss_millionths": self.minimum_wdl_loss_millionths,
            "show_wdl": self.show_wdl,
            "threads": self.threads,
            "timeout_milliseconds": self.timeout_milliseconds,
        }

    @property
    def policy_id(self) -> str:
        _typed_revalidate(self, "engine episode policy")
        return semantic_id(ENGINE_EPISODE_POLICY_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_ENGINE_EPISODE_POLICY = EngineEpisodePolicy()


@dataclass(frozen=True, slots=True)
class EngineSwingEvent:
    swing_event_id: str
    transition_id: str
    policy_id: str
    parent_node_id: str
    result_node_id: str
    before_observation_id: str
    after_observation_id: str | None
    after_evidence_kind: str
    played_move_uci: str
    screen_best_move_uci: str
    ply: int
    mover: str
    phase: str
    game_ids: tuple[str, ...]
    tag_kinds: tuple[str, ...]
    expected_before_millionths: int
    expected_after_millionths: int
    signed_expectation_change_millionths: int
    wdl_loss_millionths: int

    def __post_init__(self) -> None:
        for value, label in (
            (self.swing_event_id, "swing event_id"),
            (self.transition_id, "swing transition_id"),
            (self.policy_id, "swing policy_id"),
            (self.parent_node_id, "swing parent_node_id"),
            (self.result_node_id, "swing result_node_id"),
            (self.before_observation_id, "swing before_observation_id"),
        ):
            _identifier(value, label)
        if self.after_observation_id is not None:
            _identifier(self.after_observation_id, "swing after_observation_id")
        if self.after_evidence_kind not in {"screen_observation", "terminal_exact"}:
            raise EngineEpisodePlanError("swing after evidence kind is invalid")
        if (self.after_observation_id is None) != (
            self.after_evidence_kind == "terminal_exact"
        ):
            raise EngineEpisodePlanError("swing after evidence identity is inconsistent")
        _move(self.played_move_uci, "swing played move")
        _move(self.screen_best_move_uci, "swing screen best move")
        if self.played_move_uci == self.screen_best_move_uci:
            raise EngineEpisodePlanError("qualifying swing cannot match the screen best move")
        _strict_int(self.ply, "swing ply", 1, 700)
        if self.mover not in {"white", "black"}:
            raise EngineEpisodePlanError("swing mover is invalid")
        if self.phase not in {"opening", "middlegame", "endgame"}:
            raise EngineEpisodePlanError("swing phase is invalid")
        if (
            type(self.game_ids) is not tuple
            or not self.game_ids
            or tuple(sorted(set(self.game_ids))) != self.game_ids
        ):
            raise EngineEpisodePlanError("swing game IDs are not canonical")
        if (
            type(self.tag_kinds) is not tuple
            or tuple(sorted(set(self.tag_kinds))) != self.tag_kinds
        ):
            raise EngineEpisodePlanError("swing tags are not canonical")
        for value, label in (
            (self.expected_before_millionths, "swing expected before"),
            (self.expected_after_millionths, "swing expected after"),
            (self.wdl_loss_millionths, "swing WDL loss"),
        ):
            _strict_int(value, label, 0, 1_000_000)
        if self.signed_expectation_change_millionths != (
            self.expected_after_millionths - self.expected_before_millionths
        ):
            raise EngineEpisodePlanError("swing signed change is inconsistent")
        if self.wdl_loss_millionths != max(
            0,
            self.expected_before_millionths - self.expected_after_millionths,
        ):
            raise EngineEpisodePlanError("swing WDL loss is inconsistent")
        if self.swing_event_id != semantic_id(
            ENGINE_SWING_EVENT_VERSION, self._identity_mapping()
        ):
            raise EngineEpisodePlanError("swing event identity is inconsistent")

    def _identity_mapping(self) -> dict[str, object]:
        return {
            "after_evidence_kind": self.after_evidence_kind,
            "after_observation_id": self.after_observation_id,
            "before_observation_id": self.before_observation_id,
            "expected_after_millionths": self.expected_after_millionths,
            "expected_before_millionths": self.expected_before_millionths,
            "game_ids": list(self.game_ids),
            "mover": self.mover,
            "parent_node_id": self.parent_node_id,
            "phase": self.phase,
            "played_move_uci": self.played_move_uci,
            "ply": self.ply,
            "policy_id": self.policy_id,
            "result_node_id": self.result_node_id,
            "screen_best_move_uci": self.screen_best_move_uci,
            "signed_expectation_change_millionths": (
                self.signed_expectation_change_millionths
            ),
            "tag_kinds": list(self.tag_kinds),
            "transition_id": self.transition_id,
            "wdl_loss_millionths": self.wdl_loss_millionths,
        }

    def _mapping(self) -> dict[str, object]:
        return {"swing_event_id": self.swing_event_id, **self._identity_mapping()}


@dataclass(frozen=True, slots=True)
class EngineCriticalEpisode:
    episode_id: str
    policy_id: str
    game_id: str
    start_ply: int
    end_ply: int
    event_ids: tuple[str, ...]
    representative_event_id: str
    representative_transition_id: str
    maximum_wdl_loss_millionths: int

    def __post_init__(self) -> None:
        for value, label in (
            (self.episode_id, "episode_id"),
            (self.policy_id, "episode policy_id"),
            (self.representative_event_id, "episode representative event_id"),
            (
                self.representative_transition_id,
                "episode representative transition_id",
            ),
        ):
            _identifier(value, label)
        if not isinstance(self.game_id, str) or not self.game_id:
            raise EngineEpisodePlanError("episode game_id is missing")
        _strict_int(self.start_ply, "episode start ply", 1, 700)
        _strict_int(self.end_ply, "episode end ply", self.start_ply, 700)
        if (
            type(self.event_ids) is not tuple
            or not self.event_ids
            or len(set(self.event_ids)) != len(self.event_ids)
            or self.representative_event_id not in self.event_ids
        ):
            raise EngineEpisodePlanError("episode event IDs are invalid")
        for event_id in self.event_ids:
            _identifier(event_id, "episode event_id")
        _strict_int(
            self.maximum_wdl_loss_millionths,
            "episode maximum WDL loss",
            1,
            1_000_000,
        )
        if self.episode_id != semantic_id(
            ENGINE_CRITICAL_EPISODE_VERSION, self._identity_mapping()
        ):
            raise EngineEpisodePlanError("episode identity is inconsistent")

    def _identity_mapping(self) -> dict[str, object]:
        return {
            "end_ply": self.end_ply,
            "event_ids": list(self.event_ids),
            "game_id": self.game_id,
            "maximum_wdl_loss_millionths": self.maximum_wdl_loss_millionths,
            "policy_id": self.policy_id,
            "representative_event_id": self.representative_event_id,
            "representative_transition_id": self.representative_transition_id,
            "start_ply": self.start_ply,
        }

    def _mapping(self) -> dict[str, object]:
        return {"episode_id": self.episode_id, **self._identity_mapping()}


@dataclass(frozen=True, slots=True)
class EngineDeepRequest:
    request_id: str
    policy_id: str
    priority_rank: int
    request_kind: str
    swing_event_id: str
    transition_id: str
    episode_ids: tuple[str, ...]
    root_node_id: str
    root_observation_id: str
    root_fen: str
    played_move_uci: str
    screen_best_move_uci: str
    search_moves: tuple[str, ...]
    multi_pv: int
    node_limit: int

    def __post_init__(self) -> None:
        for value, label in (
            (self.request_id, "deep request_id"),
            (self.policy_id, "deep request policy_id"),
            (self.swing_event_id, "deep request swing_event_id"),
            (self.transition_id, "deep request transition_id"),
            (self.root_node_id, "deep request root_node_id"),
            (self.root_observation_id, "deep request root_observation_id"),
        ):
            _identifier(value, label)
        _strict_int(self.priority_rank, "deep request priority rank", 1, 512)
        if self.request_kind not in _REQUEST_KINDS:
            raise EngineEpisodePlanError("deep request kind is invalid")
        if (
            type(self.episode_ids) is not tuple
            or not self.episode_ids
            or tuple(sorted(set(self.episode_ids))) != self.episode_ids
        ):
            raise EngineEpisodePlanError("deep request episode IDs are not canonical")
        for episode_id in self.episode_ids:
            _identifier(episode_id, "deep request episode_id")
        if (
            not isinstance(self.root_fen, str)
            or not self.root_fen
            or len(self.root_fen.encode("utf-8")) > 256
            or any(character in self.root_fen for character in "\r\n\x00")
        ):
            raise EngineEpisodePlanError("deep request root FEN is invalid")
        _move(self.played_move_uci, "deep request played move")
        _move(self.screen_best_move_uci, "deep request screen best move")
        if type(self.search_moves) is not tuple:
            raise EngineEpisodePlanError("deep request search moves are not a tuple")
        for move in self.search_moves:
            _move(move, "deep request search move")
        if self.request_kind == "root_multipv_alternatives":
            if self.search_moves or not 2 <= self.multi_pv <= 10:
                raise EngineEpisodePlanError("alternative request policy is inconsistent")
        elif self.search_moves != (self.played_move_uci,) or self.multi_pv != 1:
            raise EngineEpisodePlanError("played-move request policy is inconsistent")
        _strict_int(self.node_limit, "deep request node limit", 1_000, 1_000_000)
        if self.request_id != semantic_id(
            ENGINE_DEEP_REQUEST_VERSION, self._identity_mapping()
        ):
            raise EngineEpisodePlanError("deep request identity is inconsistent")

    def _identity_mapping(self) -> dict[str, object]:
        return {
            "episode_ids": list(self.episode_ids),
            "multi_pv": self.multi_pv,
            "node_limit": self.node_limit,
            "played_move_uci": self.played_move_uci,
            "policy_id": self.policy_id,
            "priority_rank": self.priority_rank,
            "request_kind": self.request_kind,
            "root_fen": self.root_fen,
            "root_node_id": self.root_node_id,
            "root_observation_id": self.root_observation_id,
            "screen_best_move_uci": self.screen_best_move_uci,
            "search_moves": list(self.search_moves),
            "swing_event_id": self.swing_event_id,
            "transition_id": self.transition_id,
        }

    def _mapping(self) -> dict[str, object]:
        return {"request_id": self.request_id, **self._identity_mapping()}


@dataclass(frozen=True, slots=True)
class EngineEpisodeCoverage:
    screen_request_count: int
    screen_observation_count: int
    missing_screen_request_count: int
    nonforced_transition_count: int
    nonforced_transition_occurrence_count: int
    complete_transition_count: int
    incomplete_transition_count: int
    qualifying_swing_count: int
    qualifying_swing_occurrence_count: int
    episode_count: int
    selected_episode_count: int
    selected_unique_transition_count: int
    deep_request_count: int
    shared_lineage_deep_searches_avoided: int
    excluded_by_per_game_cap: int
    excluded_by_episode_cap: int
    excluded_by_deep_transition_cap: int
    rejection_reason_counts: tuple[tuple[str, int], ...]
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        integer_fields = (
            "screen_request_count",
            "screen_observation_count",
            "missing_screen_request_count",
            "nonforced_transition_count",
            "nonforced_transition_occurrence_count",
            "complete_transition_count",
            "incomplete_transition_count",
            "qualifying_swing_count",
            "qualifying_swing_occurrence_count",
            "episode_count",
            "selected_episode_count",
            "selected_unique_transition_count",
            "deep_request_count",
            "shared_lineage_deep_searches_avoided",
            "excluded_by_per_game_cap",
            "excluded_by_episode_cap",
            "excluded_by_deep_transition_cap",
        )
        for name in integer_fields:
            _strict_int(getattr(self, name), f"coverage {name}", 0, 10**9)
        if (
            self.screen_observation_count + self.missing_screen_request_count
            != self.screen_request_count
        ):
            raise EngineEpisodePlanError("screen coverage does not conserve requests")
        if (
            self.complete_transition_count + self.incomplete_transition_count
            != self.nonforced_transition_count
        ):
            raise EngineEpisodePlanError(
                "transition coverage does not conserve nonforced transitions"
            )
        if self.selected_unique_transition_count > self.selected_episode_count:
            raise EngineEpisodePlanError("deep transition count exceeds episodes")
        if self.deep_request_count != 2 * self.selected_unique_transition_count:
            raise EngineEpisodePlanError("deep requests do not pair each transition")
        if self.shared_lineage_deep_searches_avoided != (
            2 * self.selected_episode_count - self.deep_request_count
        ):
            raise EngineEpisodePlanError("shared-lineage reuse count is inconsistent")
        if (
            type(self.rejection_reason_counts) is not tuple
            or tuple(name for name, _count in self.rejection_reason_counts)
            != _REJECTION_REASONS
        ):
            raise EngineEpisodePlanError("transition rejection audit is not canonical")
        for _name, count in self.rejection_reason_counts:
            _strict_int(count, "transition rejection count", 0, 10**9)
        if sum(count for _name, count in self.rejection_reason_counts) != (
            self.nonforced_transition_count
        ):
            raise EngineEpisodePlanError("transition rejection audit does not conserve")
        if (
            type(self.blockers) is not tuple
            or tuple(sorted(set(self.blockers))) != self.blockers
            or any(item not in _BLOCKERS for item in self.blockers)
        ):
            raise EngineEpisodePlanError("episode blockers are not canonical")
        if ("screening_incomplete" in self.blockers) != (
            self.missing_screen_request_count > 0
        ):
            raise EngineEpisodePlanError("screening blocker disagrees with coverage")
        if self.blockers and (
            self.episode_count
            or self.selected_episode_count
            or self.deep_request_count
        ):
            raise EngineEpisodePlanError(
                "incomplete screening cannot emit episodes or deep requests"
            )

    def _mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "complete_transition_count": self.complete_transition_count,
            "contract_version": ENGINE_EPISODE_COVERAGE_VERSION,
            "deep_request_count": self.deep_request_count,
            "episode_count": self.episode_count,
            "excluded_by_deep_transition_cap": (
                self.excluded_by_deep_transition_cap
            ),
            "excluded_by_episode_cap": self.excluded_by_episode_cap,
            "excluded_by_per_game_cap": self.excluded_by_per_game_cap,
            "incomplete_transition_count": self.incomplete_transition_count,
            "missing_screen_request_count": self.missing_screen_request_count,
            "nonforced_transition_count": self.nonforced_transition_count,
            "nonforced_transition_occurrence_count": (
                self.nonforced_transition_occurrence_count
            ),
            "qualifying_swing_count": self.qualifying_swing_count,
            "qualifying_swing_occurrence_count": (
                self.qualifying_swing_occurrence_count
            ),
            "rejection_reason_counts": [
                {"count": count, "reason": reason}
                for reason, count in self.rejection_reason_counts
            ],
            "screen_observation_count": self.screen_observation_count,
            "screen_request_count": self.screen_request_count,
            "selected_episode_count": self.selected_episode_count,
            "selected_unique_transition_count": (
                self.selected_unique_transition_count
            ),
            "shared_lineage_deep_searches_avoided": (
                self.shared_lineage_deep_searches_avoided
            ),
        }


@dataclass(frozen=True, slots=True)
class EngineEpisodePlan:
    evidence_set_id: str
    event_plan_id: str
    work_plan_id: str
    policy: EngineEpisodePolicy
    swings: tuple[EngineSwingEvent, ...]
    episodes: tuple[EngineCriticalEpisode, ...]
    selected_episode_ids: tuple[str, ...]
    deep_requests: tuple[EngineDeepRequest, ...]
    coverage: EngineEpisodeCoverage
    _evidence_set: EngineScreenEvidenceSet = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        for value, label in (
            (self.evidence_set_id, "episode plan evidence_set_id"),
            (self.event_plan_id, "episode plan event_plan_id"),
            (self.work_plan_id, "episode plan work_plan_id"),
        ):
            _identifier(value, label)
        if not isinstance(self.policy, EngineEpisodePolicy):
            raise EngineEpisodePlanError("episode plan policy is not typed")
        _typed_revalidate(self.policy, "episode plan policy")
        if not isinstance(self._evidence_set, EngineScreenEvidenceSet):
            raise EngineEpisodePlanError("episode plan retained evidence is not typed")
        for values, item_type, label, maximum in (
            (self.swings, EngineSwingEvent, "swings", MAX_ENGINE_SWING_EVENTS),
            (
                self.episodes,
                EngineCriticalEpisode,
                "episodes",
                MAX_ENGINE_CRITICAL_EPISODES,
            ),
            (self.deep_requests, EngineDeepRequest, "deep requests", 1_024),
        ):
            if (
                type(values) is not tuple
                or len(values) > maximum
                or any(not isinstance(item, item_type) for item in values)
            ):
                raise EngineEpisodePlanError(f"episode plan {label} are invalid")
            for item in values:
                _typed_revalidate(item, f"episode plan {label} item")
        if tuple(
            (item.ply, item.transition_id) for item in self.swings
        ) != tuple(sorted((item.ply, item.transition_id) for item in self.swings)):
            raise EngineEpisodePlanError("episode plan swings are not canonical")
        if tuple(
            (item.game_id, item.start_ply, item.episode_id)
            for item in self.episodes
        ) != tuple(
            sorted(
                (item.game_id, item.start_ply, item.episode_id)
                for item in self.episodes
            )
        ):
            raise EngineEpisodePlanError("episode plan episodes are not canonical")
        if (
            type(self.selected_episode_ids) is not tuple
            or len(set(self.selected_episode_ids)) != len(self.selected_episode_ids)
            or not set(self.selected_episode_ids)
            <= {item.episode_id for item in self.episodes}
        ):
            raise EngineEpisodePlanError("selected episode IDs are invalid")
        if tuple(
            (item.priority_rank, _REQUEST_KINDS.index(item.request_kind))
            for item in self.deep_requests
        ) != tuple(
            sorted(
                (
                    item.priority_rank,
                    _REQUEST_KINDS.index(item.request_kind),
                )
                for item in self.deep_requests
            )
        ):
            raise EngineEpisodePlanError("deep requests are not in priority order")
        if not isinstance(self.coverage, EngineEpisodeCoverage):
            raise EngineEpisodePlanError("episode coverage is not typed")
        _typed_revalidate(self.coverage, "episode coverage")
        if (
            len(self.swings) != self.coverage.qualifying_swing_count
            or len(self.episodes) != self.coverage.episode_count
            or len(self.selected_episode_ids)
            != self.coverage.selected_episode_count
            or len(self.deep_requests) != self.coverage.deep_request_count
        ):
            raise EngineEpisodePlanError("episode plan counts disagree with coverage")

    def _content_mapping_unchecked(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "deep_analysis_performed": False,
                "deep_execution_authorized": False,
                "effective_sample_size_claimed": False,
                "engine_origin_independently_authenticated": False,
                "final_results_used": False,
                "outcome_blind": True,
                "shallow_observations_structurally_replay_bound": True,
                "source_event_plan_replayed": True,
                "writes_performed": False,
            },
            "contract_version": ENGINE_EPISODE_PLAN_VERSION,
            "coverage": self.coverage._mapping(),
            "deep_requests": [item._mapping() for item in self.deep_requests],
            "episodes": [item._mapping() for item in self.episodes],
            "evidence": self._evidence_set._mapping_unchecked(),
            "event_plan_id": self.event_plan_id,
            "policy": self.policy.to_mapping(),
            "selected_episode_ids": list(self.selected_episode_ids),
            "swings": [item._mapping() for item in self.swings],
            "work_plan_id": self.work_plan_id,
        }

    def _plan_id_unchecked(self) -> str:
        return semantic_id(
            ENGINE_EPISODE_PLAN_VERSION, self._content_mapping_unchecked()
        )

    def _mapping_unchecked(self) -> dict[str, object]:
        return {
            "plan_id": self._plan_id_unchecked(),
            **self._content_mapping_unchecked(),
        }

    @property
    def plan_id(self) -> str:
        validate_engine_episode_plan(self)
        mapping, _raw = _bounded_mapping_unchecked(self)
        return str(mapping["plan_id"])

    def to_mapping(self) -> dict[str, object]:
        validate_engine_episode_plan(self)
        mapping, _raw = _bounded_mapping_unchecked(self)
        return mapping


def _expectation_millionths(
    observation: EngineScreenObservation, mover: str
) -> int:
    white_win, draw, white_loss = observation.wdl_white
    wins = white_win if mover == "white" else white_loss
    return (2 * wins + draw) * 500


def _terminal_expectation_millionths(node: EnginePrefixNode, mover: str) -> int:
    if node.terminal_kind == "stalemate":
        return 500_000
    if node.terminal_kind != "checkmate":
        raise EngineEpisodePlanError("terminal endpoint is not exact")
    winner = "black" if node.side_to_move == "white" else "white"
    return 1_000_000 if mover == winner else 0


def _transition_id(parent: EnginePrefixNode, child: EnginePrefixNode) -> str:
    return semantic_id(
        ENGINE_TRANSITION_VERSION,
        {
            "parent_node_id": parent.node_id,
            "played_move_uci": child.played_move_uci,
            "result_node_id": child.node_id,
        },
    )


def _derive_swing(
    *,
    parent: EnginePrefixNode,
    child: EnginePrefixNode,
    before: EngineScreenObservation,
    after: EngineScreenObservation | None,
    tag_kinds: tuple[str, ...],
    policy: EngineEpisodePolicy,
) -> EngineSwingEvent:
    if child.played_move_uci is None:
        raise EngineEpisodePlanError("non-root transition omitted its move")
    mover = parent.side_to_move
    expected_before = _expectation_millionths(before, mover)
    if child.terminal_kind is None:
        if after is None:
            raise EngineEpisodePlanError("ordinary transition omitted after evidence")
        expected_after = _expectation_millionths(after, mover)
        after_kind = "screen_observation"
        after_id = after.observation_id
    else:
        expected_after = _terminal_expectation_millionths(child, mover)
        after_kind = "terminal_exact"
        after_id = None
    loss = max(0, expected_before - expected_after)
    transition_id = _transition_id(parent, child)
    content = {
        "after_evidence_kind": after_kind,
        "after_observation_id": after_id,
        "before_observation_id": before.observation_id,
        "expected_after_millionths": expected_after,
        "expected_before_millionths": expected_before,
        "game_ids": list(child.game_ids),
        "mover": mover,
        "parent_node_id": parent.node_id,
        "phase": parent.phase,
        "played_move_uci": child.played_move_uci,
        "ply": child.ply,
        "policy_id": policy.policy_id,
        "result_node_id": child.node_id,
        "screen_best_move_uci": before.best_move_uci,
        "signed_expectation_change_millionths": expected_after - expected_before,
        "tag_kinds": list(tag_kinds),
        "transition_id": transition_id,
        "wdl_loss_millionths": loss,
    }
    return EngineSwingEvent(
        swing_event_id=semantic_id(ENGINE_SWING_EVENT_VERSION, content),
        transition_id=transition_id,
        policy_id=policy.policy_id,
        parent_node_id=parent.node_id,
        result_node_id=child.node_id,
        before_observation_id=before.observation_id,
        after_observation_id=after_id,
        after_evidence_kind=after_kind,
        played_move_uci=child.played_move_uci,
        screen_best_move_uci=before.best_move_uci,
        ply=child.ply,
        mover=mover,
        phase=parent.phase,
        game_ids=child.game_ids,
        tag_kinds=tag_kinds,
        expected_before_millionths=expected_before,
        expected_after_millionths=expected_after,
        signed_expectation_change_millionths=expected_after - expected_before,
        wdl_loss_millionths=loss,
    )


def _episode_from_events(
    game_id: str,
    events: tuple[EngineSwingEvent, ...],
    policy: EngineEpisodePolicy,
) -> EngineCriticalEpisode:
    representative = min(
        events,
        key=lambda item: (-item.wdl_loss_millionths, item.ply, item.swing_event_id),
    )
    event_ids = tuple(item.swing_event_id for item in events)
    content = {
        "end_ply": events[-1].ply,
        "event_ids": list(event_ids),
        "game_id": game_id,
        "maximum_wdl_loss_millionths": representative.wdl_loss_millionths,
        "policy_id": policy.policy_id,
        "representative_event_id": representative.swing_event_id,
        "representative_transition_id": representative.transition_id,
        "start_ply": events[0].ply,
    }
    return EngineCriticalEpisode(
        episode_id=semantic_id(ENGINE_CRITICAL_EPISODE_VERSION, content),
        policy_id=policy.policy_id,
        game_id=game_id,
        start_ply=events[0].ply,
        end_ply=events[-1].ply,
        event_ids=event_ids,
        representative_event_id=representative.swing_event_id,
        representative_transition_id=representative.transition_id,
        maximum_wdl_loss_millionths=representative.wdl_loss_millionths,
    )


def _coalesce_episodes(
    swings: tuple[EngineSwingEvent, ...],
    policy: EngineEpisodePolicy,
) -> tuple[EngineCriticalEpisode, ...]:
    by_game: dict[str, list[EngineSwingEvent]] = {}
    for swing in swings:
        for game_id in swing.game_ids:
            by_game.setdefault(game_id, []).append(swing)
    episodes: list[EngineCriticalEpisode] = []
    for game_id in sorted(by_game):
        ordered = sorted(
            by_game[game_id], key=lambda item: (item.ply, item.swing_event_id)
        )
        current: list[EngineSwingEvent] = []
        for swing in ordered:
            if not current:
                current = [swing]
                continue
            can_join = (
                swing.ply - current[-1].ply <= policy.max_episode_gap_plies
                and swing.ply - current[0].ply <= policy.max_episode_span_plies
                and len(current) < policy.max_events_per_episode
            )
            if can_join:
                current.append(swing)
            else:
                episodes.append(
                    _episode_from_events(game_id, tuple(current), policy)
                )
                current = [swing]
        if current:
            episodes.append(_episode_from_events(game_id, tuple(current), policy))
        if len(episodes) > MAX_ENGINE_CRITICAL_EPISODES:
            raise EngineEpisodePlanError("critical episodes exceed their bound")
    return tuple(
        sorted(
            episodes,
            key=lambda item: (item.game_id, item.start_ply, item.episode_id),
        )
    )


def _select_episodes(
    episodes: tuple[EngineCriticalEpisode, ...],
    policy: EngineEpisodePolicy,
) -> tuple[
    tuple[EngineCriticalEpisode, ...],
    tuple[str, ...],
    int,
    int,
    int,
]:
    ranked = sorted(
        episodes,
        key=lambda item: (
            -item.maximum_wdl_loss_millionths,
            item.game_id,
            item.start_ply,
            item.episode_id,
        ),
    )
    selected: list[EngineCriticalEpisode] = []
    per_game: dict[str, int] = {}
    transitions: list[str] = []
    transition_set: set[str] = set()
    per_game_excluded = 0
    episode_cap_excluded = 0
    deep_cap_excluded = 0
    for episode in ranked:
        if len(selected) >= policy.max_selected_episodes:
            episode_cap_excluded += 1
            continue
        if per_game.get(episode.game_id, 0) >= (
            policy.max_selected_episodes_per_game
        ):
            per_game_excluded += 1
            continue
        transition_id = episode.representative_transition_id
        if (
            transition_id not in transition_set
            and len(transitions) >= policy.max_deep_transitions
        ):
            deep_cap_excluded += 1
            continue
        selected.append(episode)
        per_game[episode.game_id] = per_game.get(episode.game_id, 0) + 1
        if transition_id not in transition_set:
            transition_set.add(transition_id)
            transitions.append(transition_id)
    return (
        tuple(selected),
        tuple(transitions),
        per_game_excluded,
        episode_cap_excluded,
        deep_cap_excluded,
    )


def _deep_requests(
    *,
    selected: tuple[EngineCriticalEpisode, ...],
    transition_order: tuple[str, ...],
    swing_by_transition: dict[str, EngineSwingEvent],
    node_by_id: dict[str, EnginePrefixNode],
    policy: EngineEpisodePolicy,
) -> tuple[EngineDeepRequest, ...]:
    episodes_by_transition: dict[str, list[str]] = {}
    for episode in selected:
        episodes_by_transition.setdefault(
            episode.representative_transition_id, []
        ).append(episode.episode_id)
    requests: list[EngineDeepRequest] = []
    for rank, transition_id in enumerate(transition_order, start=1):
        swing = swing_by_transition[transition_id]
        root = node_by_id[swing.parent_node_id]
        episode_ids = tuple(sorted(episodes_by_transition[transition_id]))
        for kind in _REQUEST_KINDS:
            search_moves = (
                ()
                if kind == "root_multipv_alternatives"
                else (swing.played_move_uci,)
            )
            multi_pv = (
                policy.alternative_line_count
                if kind == "root_multipv_alternatives"
                else 1
            )
            content = {
                "episode_ids": list(episode_ids),
                "multi_pv": multi_pv,
                "node_limit": policy.deep_node_limit,
                "played_move_uci": swing.played_move_uci,
                "policy_id": policy.policy_id,
                "priority_rank": rank,
                "request_kind": kind,
                "root_fen": root.fen,
                "root_node_id": root.node_id,
                "root_observation_id": swing.before_observation_id,
                "screen_best_move_uci": swing.screen_best_move_uci,
                "search_moves": list(search_moves),
                "swing_event_id": swing.swing_event_id,
                "transition_id": transition_id,
            }
            requests.append(
                EngineDeepRequest(
                    request_id=semantic_id(ENGINE_DEEP_REQUEST_VERSION, content),
                    policy_id=policy.policy_id,
                    priority_rank=rank,
                    request_kind=kind,
                    swing_event_id=swing.swing_event_id,
                    transition_id=transition_id,
                    episode_ids=episode_ids,
                    root_node_id=root.node_id,
                    root_observation_id=swing.before_observation_id,
                    root_fen=root.fen,
                    played_move_uci=swing.played_move_uci,
                    screen_best_move_uci=swing.screen_best_move_uci,
                    search_moves=search_moves,
                    multi_pv=multi_pv,
                    node_limit=policy.deep_node_limit,
                )
            )
    return tuple(requests)


def _derive_engine_episode_plan_after_replay(
    evidence_set: EngineScreenEvidenceSet,
    policy: EngineEpisodePolicy,
) -> EngineEpisodePlan:
    work_plan = evidence_set.work_plan
    event_plan = work_plan._event_plan
    if len(event_plan.nodes) > MAX_ENGINE_EPISODE_TRANSITIONS + 1:
        raise EngineEpisodePlanError(
            "event graph exceeds the interpretation transition bound"
        )
    node_by_id = {item.node_id: item for item in event_plan.nodes}
    observation_by_node = {
        item.node_id: item for item in evidence_set.observations
    }
    tags_by_edge = {
        (item.parent_node_id, item.result_node_id): item.tag_kinds
        for item in event_plan.candidates
    }
    reason_counts = {reason: 0 for reason in _REJECTION_REASONS}
    swings: list[EngineSwingEvent] = []
    nonforced_count = 0
    nonforced_occurrences = 0
    complete_count = 0
    incomplete_count = 0
    for child in event_plan.nodes:
        if child.parent_node_id is None:
            continue
        parent = node_by_id[child.parent_node_id]
        if parent.legal_move_count <= 1:
            continue
        nonforced_count += 1
        nonforced_occurrences += len(child.game_ids)
        if nonforced_count > MAX_ENGINE_EPISODE_TRANSITIONS:
            raise EngineEpisodePlanError(
                "nonforced transitions exceed their interpretation bound"
            )
        before = observation_by_node.get(parent.node_id)
        if before is None:
            reason_counts["missing_before_screen"] += 1
            incomplete_count += 1
            continue
        after = (
            None
            if child.terminal_kind is not None
            else observation_by_node.get(child.node_id)
        )
        if child.terminal_kind is None and after is None:
            reason_counts["missing_after_screen"] += 1
            incomplete_count += 1
            continue
        complete_count += 1
        if child.played_move_uci == before.best_move_uci:
            reason_counts["screen_best_matches_played"] += 1
            continue
        swing = _derive_swing(
            parent=parent,
            child=child,
            before=before,
            after=after,
            tag_kinds=tags_by_edge.get((parent.node_id, child.node_id), ()),
            policy=policy,
        )
        if swing.wdl_loss_millionths < policy.minimum_wdl_loss_millionths:
            reason_counts["wdl_loss_below_threshold"] += 1
            continue
        reason_counts["qualifying_wdl_loss"] += 1
        swings.append(swing)
        if len(swings) > MAX_ENGINE_SWING_EVENTS:
            raise EngineEpisodePlanError("qualifying swings exceed their bound")
    ordered_swings = tuple(
        sorted(swings, key=lambda item: (item.ply, item.transition_id))
    )
    blockers = (
        ("screening_incomplete",)
        if evidence_set.missing_request_ids
        else ()
    )
    if blockers:
        episodes: tuple[EngineCriticalEpisode, ...] = ()
        selected: tuple[EngineCriticalEpisode, ...] = ()
        transition_order: tuple[str, ...] = ()
        per_game_excluded = 0
        episode_cap_excluded = 0
        deep_cap_excluded = 0
        requests: tuple[EngineDeepRequest, ...] = ()
    else:
        episodes = _coalesce_episodes(ordered_swings, policy)
        (
            selected,
            transition_order,
            per_game_excluded,
            episode_cap_excluded,
            deep_cap_excluded,
        ) = _select_episodes(episodes, policy)
        swing_by_transition = {
            item.transition_id: item for item in ordered_swings
        }
        requests = _deep_requests(
            selected=selected,
            transition_order=transition_order,
            swing_by_transition=swing_by_transition,
            node_by_id=node_by_id,
            policy=policy,
        )
    selected_ids = tuple(item.episode_id for item in selected)
    coverage = EngineEpisodeCoverage(
        screen_request_count=len(work_plan.requests),
        screen_observation_count=len(evidence_set.observations),
        missing_screen_request_count=len(evidence_set.missing_request_ids),
        nonforced_transition_count=nonforced_count,
        nonforced_transition_occurrence_count=nonforced_occurrences,
        complete_transition_count=complete_count,
        incomplete_transition_count=incomplete_count,
        qualifying_swing_count=len(ordered_swings),
        qualifying_swing_occurrence_count=sum(
            len(item.game_ids) for item in ordered_swings
        ),
        episode_count=len(episodes),
        selected_episode_count=len(selected_ids),
        selected_unique_transition_count=len(transition_order),
        deep_request_count=len(requests),
        shared_lineage_deep_searches_avoided=(
            2 * len(selected_ids) - len(requests)
        ),
        excluded_by_per_game_cap=per_game_excluded,
        excluded_by_episode_cap=episode_cap_excluded,
        excluded_by_deep_transition_cap=deep_cap_excluded,
        rejection_reason_counts=tuple(
            (reason, reason_counts[reason]) for reason in _REJECTION_REASONS
        ),
        blockers=blockers,
    )
    return EngineEpisodePlan(
        evidence_set_id=evidence_set._evidence_set_id_unchecked(),
        event_plan_id=work_plan.event_plan_id,
        work_plan_id=work_plan._work_plan_id_unchecked(),
        policy=policy,
        swings=ordered_swings,
        episodes=episodes,
        selected_episode_ids=selected_ids,
        deep_requests=requests,
        coverage=coverage,
        _evidence_set=evidence_set,
    )


def build_engine_episode_plan(
    evidence_set: EngineScreenEvidenceSet,
    *,
    policy: EngineEpisodePolicy = DEFAULT_ENGINE_EPISODE_POLICY,
) -> EngineEpisodePlan:
    """Complete-replay shallow evidence into an outcome-blind deep-work plan."""

    if not isinstance(policy, EngineEpisodePolicy):
        raise EngineEpisodePlanError("policy must be EngineEpisodePolicy")
    _typed_revalidate(policy, "engine episode policy")
    validate_engine_screen_evidence_set(evidence_set)
    return _derive_engine_episode_plan_after_replay(evidence_set, policy)


def _build_engine_episode_plan_mapping_after_replay(
    evidence_set: EngineScreenEvidenceSet,
    *,
    policy: EngineEpisodePolicy = DEFAULT_ENGINE_EPISODE_POLICY,
) -> tuple[EngineEpisodePlan, dict[str, object]]:
    """Derive and emit after same-call event/work/evidence replay."""

    if not isinstance(policy, EngineEpisodePolicy):
        raise EngineEpisodePlanError("policy must be EngineEpisodePolicy")
    _typed_revalidate(policy, "engine episode policy")
    plan = _derive_engine_episode_plan_after_replay(evidence_set, policy)
    mapping, _raw = _bounded_mapping_unchecked(plan)
    return plan, mapping


def validate_engine_episode_plan(plan: EngineEpisodePlan) -> None:
    if not isinstance(plan, EngineEpisodePlan):
        raise EngineEpisodePlanError("plan must be EngineEpisodePlan")
    try:
        plan.__post_init__()
        validate_engine_screen_evidence_set(plan._evidence_set)
        expected = _derive_engine_episode_plan_after_replay(
            plan._evidence_set, plan.policy
        )
    except (EngineEpisodePlanError, EngineScreeningError):
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError):
        raise EngineEpisodePlanError("episode plan is structurally forged") from None
    for name in (
        "evidence_set_id",
        "event_plan_id",
        "work_plan_id",
        "swings",
        "episodes",
        "selected_episode_ids",
        "deep_requests",
        "coverage",
    ):
        if getattr(plan, name) != getattr(expected, name):
            raise EngineEpisodePlanError(
                f"episode plan {name} disagrees with complete source replay"
            )


def _bounded_mapping_unchecked(
    plan: EngineEpisodePlan,
) -> tuple[dict[str, object], bytes]:
    try:
        content = plan._content_mapping_unchecked()
        mapping = {
            "plan_id": semantic_id(ENGINE_EPISODE_PLAN_VERSION, content),
            **content,
        }
        raw = (canonical_json(mapping) + "\n").encode("utf-8")
    except (AttributeError, TypeError, ValueError, UnicodeError) as exc:
        raise EngineEpisodePlanError(
            "episode plan cannot be canonically emitted"
        ) from exc
    if len(raw) > MAX_ENGINE_EPISODE_PLAN_BYTES:
        raise EngineEpisodePlanError(
            "canonical episode plan exceeds its byte bound"
        )
    return mapping, raw


def render_engine_episode_plan_bytes(plan: EngineEpisodePlan) -> bytes:
    validate_engine_episode_plan(plan)
    _mapping, raw = _bounded_mapping_unchecked(plan)
    return raw


def validate_engine_episode_plan_bytes(
    raw: bytes,
    *,
    evidence_set: EngineScreenEvidenceSet,
    policy: EngineEpisodePolicy = DEFAULT_ENGINE_EPISODE_POLICY,
) -> EngineEpisodePlan:
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_ENGINE_EPISODE_PLAN_BYTES:
        raise EngineEpisodePlanError("episode plan bytes are empty or oversized")
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError, ValueError):
        raise EngineEpisodePlanError("episode plan JSON is malformed") from None
    plan = build_engine_episode_plan(evidence_set, policy=policy)
    expected = render_engine_episode_plan_bytes(plan)
    if not isinstance(parsed, dict) or raw != expected:
        raise EngineEpisodePlanError(
            "episode plan bytes disagree with complete source replay"
        )
    return plan


__all__ = [
    "DEFAULT_ENGINE_EPISODE_POLICY",
    "ENGINE_EPISODE_PLAN_VERSION",
    "ENGINE_EPISODE_POLICY_VERSION",
    "MAX_ENGINE_EPISODE_PLAN_BYTES",
    "EngineCriticalEpisode",
    "EngineDeepRequest",
    "EngineEpisodeCoverage",
    "EngineEpisodePlan",
    "EngineEpisodePlanError",
    "EngineEpisodePolicy",
    "EngineSwingEvent",
    "build_engine_episode_plan",
    "render_engine_episode_plan_bytes",
    "validate_engine_episode_plan",
    "validate_engine_episode_plan_bytes",
]
