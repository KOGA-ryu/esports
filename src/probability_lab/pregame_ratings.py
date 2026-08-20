"""Strict lagged Chess.com ratings for leakage-safe pregame profiles.

The Chess.com archive fields carried by :class:`ValidatedPerformanceGame` are
postgame observations.  This module never re-labels one as a rating known at
the start of that same game.  Instead, it extracts immutable rating facts and
selects the latest compatible fact from a *different* game whose end is
strictly before the target.

Two availability policies are deliberately separate:

``RETROSPECTIVE_RECONSTRUCTED``
    The rating fact is eligible after the source game's end.  This supports a
    historical walk-forward reconstruction, but is not evidence that a live
    system possessed the archive response at that time.

``OPERATIONAL_SOURCE``
    The rating fact is eligible only after game end and both exact source
    observations were retrieved.  This is the policy required for a claim
    about information actually available to this pipeline before a target.

There is no database, network, engine, fallback-rating, or persistence path in
this module.  Inputs must already be strict reconstructed performance games.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import heapq
import re
from typing import Iterable

from probability_lab.canonical import semantic_id
from probability_lab.chesscom import CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION
from probability_lab.domain import DomainValidationError, require_nonempty, require_utc, utc_text
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_GAMES,
    PERFORMANCE_ADAPTER_VERSION,
    PerformanceGameAnalysis,
    ValidatedPerformanceGame,
    performance_game_fingerprint,
)
from probability_lab.player_profiles import NORMALIZED_CONTROL_POLICY, PlayEnvironment, RatingEvidence


PREGAME_RATING_ADAPTER_VERSION = "chesscom-pregame-rating-adapter-v1"
PREGAME_RATING_SELECTION_VERSION = "latest-strictly-prior-compatible-v1"
RETROSPECTIVE_AVAILABILITY_VERSION = "retrospective-reconstructed-game-end-v1"
OPERATIONAL_AVAILABILITY_VERSION = "operational-complete-source-observation-v1"

MAX_PREGAME_RATING_GAMES = MAX_PERFORMANCE_BATCH_GAMES * 64
MAX_PREGAME_RATING_OBSERVATIONS = MAX_PREGAME_RATING_GAMES * 2
MAX_PREGAME_RATING_TARGETS = MAX_PREGAME_RATING_GAMES * 2
MAX_PREGAME_RATING_CANDIDATE_CHECKS = 20_000_000

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class PregameRatingError(DomainValidationError):
    """Rating evidence or selection violates the strict adapter contract."""


def _text(value: object, field_name: str, *, maximum: int = 1_024) -> str:
    if not isinstance(value, str):
        raise PregameRatingError(f"{field_name} must be a string")
    clean = require_nonempty(value, field_name)
    if clean != value:
        raise PregameRatingError(f"{field_name} must already be stripped")
    if len(clean) > maximum:
        raise PregameRatingError(f"{field_name} exceeds {maximum} characters")
    return clean


def _identifier(value: object, field_name: str) -> str:
    clean = _text(value, field_name, maximum=256)
    if _IDENTIFIER.fullmatch(clean) is None:
        raise PregameRatingError(f"{field_name} must be an identifier")
    return clean


def _player_id(value: object, field_name: str) -> str:
    clean = _identifier(value, field_name)
    if clean != clean.casefold():
        raise PregameRatingError(f"{field_name} must be casefolded")
    return clean


def _positive_int(value: object, field_name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise PregameRatingError(f"{field_name} must be an integer from 1 to {maximum}")
    return value


def _strict_tuple(value: object, field_name: str, expected: type, *, maximum: int) -> tuple:
    if type(value) is not tuple:
        raise PregameRatingError(f"{field_name} must be an immutable tuple")
    if len(value) > maximum:
        raise PregameRatingError(f"{field_name} exceeds its {maximum}-item bound")
    if any(not isinstance(item, expected) for item in value):
        raise PregameRatingError(f"{field_name} must contain {expected.__name__}")
    return value


def _bounded_iterable(value: object, field_name: str, expected: tuple[type, ...], *, maximum: int) -> tuple:
    if isinstance(value, (str, bytes, bytearray)):
        raise PregameRatingError(f"{field_name} must be an iterable of reconstructed games")
    try:
        iterator = iter(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise PregameRatingError(f"{field_name} must be iterable") from exc
    items: list[object] = []
    for item in iterator:
        if len(items) >= maximum:
            raise PregameRatingError(f"{field_name} exceeds its {maximum}-item bound")
        if not isinstance(item, expected):
            raise PregameRatingError(
                "games must contain ValidatedPerformanceGame or PerformanceGameAnalysis"
            )
        items.append(item)
    return tuple(items)


CHESSCOM_RATING_SOURCE_AUTHORITY_ID = semantic_id(
    "rating-source-authority-v1",
    {
        "adapter_version": PERFORMANCE_ADAPTER_VERSION,
        "bundle_contract_version": CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
        "fields": [
            "white_rating_postgame_observed",
            "black_rating_postgame_observed",
        ],
        "platform": "chesscom",
        "semantics": "postgame-observed",
    },
)


def chesscom_rating_pool_id(time_class: str) -> str:
    """Return the exact Chess.com pool identity for one source time class."""

    clean = _identifier(time_class, "time_class")
    if clean != clean.casefold():
        raise PregameRatingError("time_class must be casefolded")
    return semantic_id(
        "rating-pool-v1",
        {
            "source_authority_id": CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
            "time_class": clean,
        },
    )


def chesscom_rating_competition_context_id(*, rules: str, rated: bool) -> str:
    """Return an online-only context identity; it can never denote OTB play."""

    clean_rules = _identifier(rules, "rules")
    if type(rated) is not bool:
        raise PregameRatingError("rated must be boolean")
    return semantic_id(
        "rating-competition-context-v1",
        {
            "environment": PlayEnvironment.ONLINE.value,
            "platform": "chesscom",
            "rated": rated,
            "rules": clean_rules,
        },
    )


def chesscom_normalized_control_id(*, time_class: str, time_control: str) -> str:
    """Use the same exact control identity as the persisted profile adapter."""

    clean_class = _identifier(time_class, "time_class")
    if clean_class != clean_class.casefold():
        raise PregameRatingError("time_class must be casefolded")
    clean_control = _text(time_control, "time_control", maximum=256)
    return semantic_id(
        "normalized-control-v1",
        {
            "policy": NORMALIZED_CONTROL_POLICY,
            "time_class": clean_class,
            "time_control": clean_control,
        },
    )


@dataclass(frozen=True, slots=True)
class PregameRatingBounds:
    """Caller-visible limits checked before allocating games or candidate work."""

    max_games: int = MAX_PERFORMANCE_BATCH_GAMES
    max_observations: int = MAX_PERFORMANCE_BATCH_GAMES * 2
    max_targets: int = MAX_PERFORMANCE_BATCH_GAMES * 2
    max_candidate_checks: int = 100_000

    def __post_init__(self) -> None:
        _positive_int(self.max_games, "max_games", MAX_PREGAME_RATING_GAMES)
        _positive_int(
            self.max_observations,
            "max_observations",
            MAX_PREGAME_RATING_OBSERVATIONS,
        )
        _positive_int(self.max_targets, "max_targets", MAX_PREGAME_RATING_TARGETS)
        _positive_int(
            self.max_candidate_checks,
            "max_candidate_checks",
            MAX_PREGAME_RATING_CANDIDATE_CHECKS,
        )

    def to_mapping(self) -> dict[str, int]:
        return {
            "max_candidate_checks": self.max_candidate_checks,
            "max_games": self.max_games,
            "max_observations": self.max_observations,
            "max_targets": self.max_targets,
        }


@dataclass(frozen=True, slots=True)
class RatingScope:
    """Exact identities which must all match before a rating may be reused."""

    source_authority_id: str
    rating_pool_id: str
    competition_context_id: str
    environment: PlayEnvironment
    normalized_control_policy_id: str
    normalized_control_id: str

    def __post_init__(self) -> None:
        for field_name in (
            "source_authority_id",
            "rating_pool_id",
            "competition_context_id",
            "normalized_control_policy_id",
            "normalized_control_id",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if not isinstance(self.environment, PlayEnvironment):
            raise PregameRatingError("environment must be PlayEnvironment")

    def to_mapping(self) -> dict[str, str]:
        return {
            "competition_context_id": self.competition_context_id,
            "environment": self.environment.value,
            "normalized_control_id": self.normalized_control_id,
            "normalized_control_policy_id": self.normalized_control_policy_id,
            "rating_pool_id": self.rating_pool_id,
            "source_authority_id": self.source_authority_id,
        }


def chesscom_rating_scope(game: ValidatedPerformanceGame) -> RatingScope:
    """Derive the online Chess.com authority/pool/context/control scope."""

    if not isinstance(game, ValidatedPerformanceGame):
        raise PregameRatingError("game must be ValidatedPerformanceGame")
    return RatingScope(
        source_authority_id=CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
        rating_pool_id=chesscom_rating_pool_id(game.time_class),
        competition_context_id=chesscom_rating_competition_context_id(
            rules=game.rules,
            rated=game.rated,
        ),
        environment=PlayEnvironment.ONLINE,
        normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
        normalized_control_id=chesscom_normalized_control_id(
            time_class=game.time_class,
            time_control=game.time_control,
        ),
    )


@dataclass(frozen=True, slots=True)
class PostgameRatingObservation:
    """One player's rating field from one exact reconstructed source game."""

    source_game_id: str
    source_game_fingerprint: str
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_parser_version: str
    pgn_parser_version: str
    subject_player_id: str
    opponent_player_id: str
    subject_color: str
    value: int
    game_start_utc: datetime
    game_end_utc: datetime
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    time_class: str
    time_control: str
    rules: str
    rated: bool
    scope: RatingScope

    def __post_init__(self) -> None:
        for field_name in (
            "source_game_id",
            "bundle_id",
            "json_acquisition_id",
            "pgn_acquisition_id",
            "json_parser_version",
            "pgn_parser_version",
        ):
            object.__setattr__(self, field_name, _text(getattr(self, field_name), field_name))
        if not isinstance(self.source_game_fingerprint, str) or _SHA256.fullmatch(
            self.source_game_fingerprint
        ) is None:
            raise PregameRatingError("source_game_fingerprint must be lowercase SHA-256")
        object.__setattr__(
            self,
            "subject_player_id",
            _player_id(self.subject_player_id, "subject_player_id"),
        )
        object.__setattr__(
            self,
            "opponent_player_id",
            _player_id(self.opponent_player_id, "opponent_player_id"),
        )
        if self.subject_player_id == self.opponent_player_id:
            raise PregameRatingError("rating subject cannot be its own opponent")
        if self.subject_color not in {"white", "black"}:
            raise PregameRatingError("subject_color must be white or black")
        if isinstance(self.value, bool) or not isinstance(self.value, int) or not 1 <= self.value <= 9_999:
            raise PregameRatingError("rating value must be an integer from 1 to 9999")
        for field_name in (
            "game_start_utc",
            "game_end_utc",
            "json_source_retrieved_at_utc",
            "pgn_source_retrieved_at_utc",
        ):
            require_utc(getattr(self, field_name), field_name)
        if self.game_start_utc >= self.game_end_utc:
            raise PregameRatingError("game start must precede game end")
        if (
            self.json_source_retrieved_at_utc < self.game_end_utc
            or self.pgn_source_retrieved_at_utc < self.game_end_utc
        ):
            raise PregameRatingError("source retrieval cannot precede game end")
        clean_class = _identifier(self.time_class, "time_class")
        if clean_class != clean_class.casefold():
            raise PregameRatingError("time_class must be casefolded")
        object.__setattr__(self, "time_class", clean_class)
        object.__setattr__(self, "time_control", _text(self.time_control, "time_control", maximum=256))
        object.__setattr__(self, "rules", _identifier(self.rules, "rules"))
        if type(self.rated) is not bool:
            raise PregameRatingError("rated must be boolean")
        if not isinstance(self.scope, RatingScope):
            raise PregameRatingError("scope must be RatingScope")
        expected_scope = RatingScope(
            source_authority_id=CHESSCOM_RATING_SOURCE_AUTHORITY_ID,
            rating_pool_id=chesscom_rating_pool_id(self.time_class),
            competition_context_id=chesscom_rating_competition_context_id(
                rules=self.rules,
                rated=self.rated,
            ),
            environment=PlayEnvironment.ONLINE,
            normalized_control_policy_id=NORMALIZED_CONTROL_POLICY,
            normalized_control_id=chesscom_normalized_control_id(
                time_class=self.time_class,
                time_control=self.time_control,
            ),
        )
        if self.scope != expected_scope:
            raise PregameRatingError("rating scope disagrees with exact Chess.com game context")

    @property
    def retrospective_available_at_utc(self) -> datetime:
        return self.game_end_utc

    @property
    def operational_available_at_utc(self) -> datetime:
        return max(
            self.game_end_utc,
            self.json_source_retrieved_at_utc,
            self.pgn_source_retrieved_at_utc,
        )

    @property
    def observation_id(self) -> str:
        return semantic_id("postgame-rating-observation-v1", self.to_mapping())

    @property
    def rating_fact_id(self) -> str:
        return semantic_id(
            "postgame-rating-fact-v1",
            {
                "observation_id": self.observation_id,
                "rating_observed_at_utc": utc_text(self.game_end_utc),
                "scope": self.scope.to_mapping(),
                "subject_player_id": self.subject_player_id,
                "value": self.value,
            },
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "adapter_version": PREGAME_RATING_ADAPTER_VERSION,
            "bundle_id": self.bundle_id,
            "game_end_utc": utc_text(self.game_end_utc),
            "game_start_utc": utc_text(self.game_start_utc),
            "json_acquisition_id": self.json_acquisition_id,
            "json_parser_version": self.json_parser_version,
            "json_source_retrieved_at_utc": utc_text(self.json_source_retrieved_at_utc),
            "opponent_player_id": self.opponent_player_id,
            "operational_available_at_utc": utc_text(self.operational_available_at_utc),
            "pgn_acquisition_id": self.pgn_acquisition_id,
            "pgn_parser_version": self.pgn_parser_version,
            "pgn_source_retrieved_at_utc": utc_text(self.pgn_source_retrieved_at_utc),
            "rated": self.rated,
            "retrospective_available_at_utc": utc_text(self.retrospective_available_at_utc),
            "rules": self.rules,
            "scope": self.scope.to_mapping(),
            "source_game_fingerprint": self.source_game_fingerprint,
            "source_game_id": self.source_game_id,
            "subject_color": self.subject_color,
            "subject_player_id": self.subject_player_id,
            "time_class": self.time_class,
            "time_control": self.time_control,
            "value": self.value,
        }


def _observation_sort_key(item: PostgameRatingObservation) -> tuple[object, ...]:
    return (
        item.game_end_utc,
        item.source_game_id,
        item.subject_player_id,
        item.observation_id,
    )


@dataclass(frozen=True, slots=True)
class RatingObservationBatch:
    observations: tuple[PostgameRatingObservation, ...]
    source_game_count: int
    bounds: PregameRatingBounds

    def __post_init__(self) -> None:
        observations = _strict_tuple(
            self.observations,
            "observations",
            PostgameRatingObservation,
            maximum=MAX_PREGAME_RATING_OBSERVATIONS,
        )
        if not isinstance(self.bounds, PregameRatingBounds):
            raise PregameRatingError("bounds must be PregameRatingBounds")
        if (
            isinstance(self.source_game_count, bool)
            or not isinstance(self.source_game_count, int)
            or not 0 <= self.source_game_count <= self.bounds.max_games
        ):
            raise PregameRatingError("source_game_count is outside the selected game bound")
        if len(observations) != self.source_game_count * 2:
            raise PregameRatingError("each source game must emit exactly two rating observations")
        if len(observations) > self.bounds.max_observations:
            raise PregameRatingError("rating observations exceed the selected observation bound")
        if tuple(sorted(observations, key=_observation_sort_key)) != observations:
            raise PregameRatingError("rating observations must use canonical chronological order")
        ids = tuple(item.observation_id for item in observations)
        if len(set(ids)) != len(ids):
            raise PregameRatingError("rating observation identity collision")
        logical: dict[tuple[str, str], PostgameRatingObservation] = {}
        for item in observations:
            key = (item.source_game_id, item.subject_player_id)
            previous = logical.setdefault(key, item)
            if previous is not item:
                raise PregameRatingError("duplicate source-game/subject rating observation")
        per_game: dict[str, list[PostgameRatingObservation]] = {}
        for item in observations:
            per_game.setdefault(item.source_game_id, []).append(item)
        if any(
            len(items) != 2
            or {item.subject_color for item in items} != {"white", "black"}
            or items[0].opponent_player_id != items[1].subject_player_id
            or items[1].opponent_player_id != items[0].subject_player_id
            or items[0].scope != items[1].scope
            for items in per_game.values()
        ):
            raise PregameRatingError("source game does not contain one reciprocal rating pair")

    @property
    def batch_id(self) -> str:
        return semantic_id(
            "rating-observation-batch-v1",
            {
                "adapter_version": PREGAME_RATING_ADAPTER_VERSION,
                "bounds": self.bounds.to_mapping(),
                "observation_ids": [item.observation_id for item in self.observations],
                "source_game_count": self.source_game_count,
            },
        )

    @property
    def source_game_ids(self) -> tuple[str, ...]:
        return tuple(sorted({item.source_game_id for item in self.observations}))

    def to_mapping(self) -> dict[str, object]:
        return {
            "adapter_version": PREGAME_RATING_ADAPTER_VERSION,
            "batch_id": self.batch_id,
            "bounds": self.bounds.to_mapping(),
            "observations": [item.to_mapping() for item in self.observations],
            "source_game_count": self.source_game_count,
            "source_game_ids": list(self.source_game_ids),
        }


def _validated_games(
    values: Iterable[ValidatedPerformanceGame | PerformanceGameAnalysis],
    bounds: PregameRatingBounds,
) -> tuple[ValidatedPerformanceGame, ...]:
    raw = _bounded_iterable(
        values,
        "games",
        (ValidatedPerformanceGame, PerformanceGameAnalysis),
        maximum=bounds.max_games,
    )
    games = tuple(item.game if isinstance(item, PerformanceGameAnalysis) else item for item in raw)
    by_source: dict[str, ValidatedPerformanceGame] = {}
    for game in games:
        if game.source_game_id in by_source:
            raise PregameRatingError("games contain a duplicate source_game_id")
        by_source[game.source_game_id] = game
    return tuple(
        sorted(
            games,
            key=lambda item: (item.start_time_utc, item.end_time_utc, item.source_game_id),
        )
    )


def _observations_for_game(game: ValidatedPerformanceGame) -> tuple[PostgameRatingObservation, ...]:
    scope = chesscom_rating_scope(game)
    fingerprint = performance_game_fingerprint(game)
    common = {
        "source_game_id": game.source_game_id,
        "source_game_fingerprint": fingerprint,
        "bundle_id": game.bundle_id,
        "json_acquisition_id": game.json_acquisition_id,
        "pgn_acquisition_id": game.pgn_acquisition_id,
        "json_parser_version": game.json_parser_version,
        "pgn_parser_version": game.pgn_parser_version,
        "game_start_utc": game.start_time_utc,
        "game_end_utc": game.end_time_utc,
        "json_source_retrieved_at_utc": game.json_source_retrieved_at_utc,
        "pgn_source_retrieved_at_utc": game.pgn_source_retrieved_at_utc,
        "time_class": game.time_class,
        "time_control": game.time_control,
        "rules": game.rules,
        "rated": game.rated,
        "scope": scope,
    }
    return (
        PostgameRatingObservation(
            **common,
            subject_player_id=game.white_username.casefold(),
            opponent_player_id=game.black_username.casefold(),
            subject_color="white",
            value=game.white_rating_postgame_observed,
        ),
        PostgameRatingObservation(
            **common,
            subject_player_id=game.black_username.casefold(),
            opponent_player_id=game.white_username.casefold(),
            subject_color="black",
            value=game.black_rating_postgame_observed,
        ),
    )


def build_postgame_rating_observations(
    games: Iterable[ValidatedPerformanceGame | PerformanceGameAnalysis],
    *,
    bounds: PregameRatingBounds = PregameRatingBounds(),
) -> RatingObservationBatch:
    """Extract two immutable postgame rating facts per strict source game."""

    if not isinstance(bounds, PregameRatingBounds):
        raise PregameRatingError("bounds must be PregameRatingBounds")
    validated = _validated_games(games, bounds)
    count = len(validated) * 2
    if count > bounds.max_observations:
        raise PregameRatingError("rating observations exceed the selected observation bound")
    observations = tuple(
        sorted(
            (observation for game in validated for observation in _observations_for_game(game)),
            key=_observation_sort_key,
        )
    )
    return RatingObservationBatch(
        observations=observations,
        source_game_count=len(validated),
        bounds=bounds,
    )


@dataclass(frozen=True, slots=True)
class PregameRatingTarget:
    """One player's exact rating request at a target game's start."""

    source_game_id: str
    subject_player_id: str
    event_start_utc: datetime
    scope: RatingScope

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_game_id", _text(self.source_game_id, "source_game_id"))
        object.__setattr__(
            self,
            "subject_player_id",
            _player_id(self.subject_player_id, "subject_player_id"),
        )
        require_utc(self.event_start_utc, "event_start_utc")
        if not isinstance(self.scope, RatingScope):
            raise PregameRatingError("scope must be RatingScope")

    @property
    def event_id(self) -> str:
        return semantic_id("chess-game-event-v1", {"source_game_id": self.source_game_id})

    @property
    def target_id(self) -> str:
        return semantic_id("pregame-rating-target-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "event_start_utc": utc_text(self.event_start_utc),
            "scope": self.scope.to_mapping(),
            "source_game_id": self.source_game_id,
            "subject_player_id": self.subject_player_id,
        }


def pregame_rating_target(
    game_or_analysis: ValidatedPerformanceGame | PerformanceGameAnalysis,
    *,
    subject_player_id: str,
) -> PregameRatingTarget:
    """Build an exact target for either participant without copying its rating."""

    if isinstance(game_or_analysis, PerformanceGameAnalysis):
        game = game_or_analysis.game
    elif isinstance(game_or_analysis, ValidatedPerformanceGame):
        game = game_or_analysis
    else:
        raise PregameRatingError(
            "game must be ValidatedPerformanceGame or PerformanceGameAnalysis"
        )
    subject = _player_id(subject_player_id, "subject_player_id")
    participants = {game.white_username.casefold(), game.black_username.casefold()}
    if subject not in participants:
        raise PregameRatingError("rating target subject is not a game participant")
    return PregameRatingTarget(
        source_game_id=game.source_game_id,
        subject_player_id=subject,
        event_start_utc=game.start_time_utc,
        scope=chesscom_rating_scope(game),
    )


def pregame_rating_targets(
    games: Iterable[ValidatedPerformanceGame | PerformanceGameAnalysis],
    *,
    bounds: PregameRatingBounds = PregameRatingBounds(),
) -> tuple[PregameRatingTarget, ...]:
    """Return canonical white/black targets for deterministic walk-forward work."""

    if not isinstance(bounds, PregameRatingBounds):
        raise PregameRatingError("bounds must be PregameRatingBounds")
    validated = _validated_games(games, bounds)
    count = len(validated) * 2
    if count > bounds.max_targets:
        raise PregameRatingError("rating targets exceed the selected target bound")
    return tuple(
        target
        for game in validated
        for target in (
            pregame_rating_target(game, subject_player_id=game.white_username.casefold()),
            pregame_rating_target(game, subject_player_id=game.black_username.casefold()),
        )
    )


class RatingAvailabilityPolicy(str, Enum):
    RETROSPECTIVE_RECONSTRUCTED = RETROSPECTIVE_AVAILABILITY_VERSION
    OPERATIONAL_SOURCE = OPERATIONAL_AVAILABILITY_VERSION


def pregame_rating_context_id(
    scope: RatingScope,
    availability_policy: RatingAvailabilityPolicy,
) -> str:
    """Return the exact profile-config rating context for one policy.

    This policy-specific identity prevents a retrospective rating from being
    admitted by a profile configuration intended for operational evidence (or
    vice versa), even if both happen to carry the same numeric rating.
    """

    if not isinstance(scope, RatingScope):
        raise PregameRatingError("scope must be RatingScope")
    if not isinstance(availability_policy, RatingAvailabilityPolicy):
        raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
    return semantic_id(
        "pregame-rating-context-v1",
        {
            "availability_policy": availability_policy.value,
            "scope": scope.to_mapping(),
            "selection_version": PREGAME_RATING_SELECTION_VERSION,
        },
    )


class RatingCandidateDisposition(str, Enum):
    SELECTED = "selected-latest-strictly-prior-compatible"
    ELIGIBLE_BUT_OLDER = "eligible-but-older"
    AMBIGUOUS_LATEST = "ambiguous-latest-prior"
    TARGET_GAME = "excluded-target-game"
    SUBJECT_MISMATCH = "excluded-subject-mismatch"
    SOURCE_AUTHORITY_MISMATCH = "excluded-source-authority-mismatch"
    RATING_POOL_MISMATCH = "excluded-rating-pool-mismatch"
    COMPETITION_CONTEXT_MISMATCH = "excluded-competition-context-mismatch"
    ENVIRONMENT_MISMATCH = "excluded-environment-mismatch"
    CONTROL_POLICY_MISMATCH = "excluded-control-policy-mismatch"
    CONTROL_MISMATCH = "excluded-control-mismatch"
    NOT_STRICTLY_PRIOR = "excluded-not-strictly-prior"
    NOT_OPERATIONALLY_AVAILABLE = "excluded-not-operationally-available"


class RatingMissingReason(str, Enum):
    NO_SUBJECT_OBSERVATION = "no-subject-observation"
    NO_EXACT_SCOPE_OBSERVATION = "no-exact-scope-observation"
    NO_STRICTLY_PRIOR_OBSERVATION = "no-strictly-prior-compatible-observation"
    NOT_OPERATIONALLY_AVAILABLE = "prior-compatible-observation-not-operationally-available"
    AMBIGUOUS_LATEST = "ambiguous-latest-prior-observation"


@dataclass(frozen=True, slots=True)
class RatingCandidateDecision:
    observation_id: str
    disposition: RatingCandidateDisposition

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_id", _identifier(self.observation_id, "observation_id"))
        if not isinstance(self.disposition, RatingCandidateDisposition):
            raise PregameRatingError("disposition must be RatingCandidateDisposition")

    def to_mapping(self) -> dict[str, str]:
        return {
            "disposition": self.disposition.value,
            "observation_id": self.observation_id,
        }


@dataclass(frozen=True, slots=True)
class RatingEvidenceLineage:
    """Exact source and availability proof for one selected RatingEvidence."""

    target: PregameRatingTarget
    observation: PostgameRatingObservation
    availability_policy: RatingAvailabilityPolicy
    admitted_available_at_utc: datetime
    selection_reason: str = PREGAME_RATING_SELECTION_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.target, PregameRatingTarget):
            raise PregameRatingError("target must be PregameRatingTarget")
        if not isinstance(self.observation, PostgameRatingObservation):
            raise PregameRatingError("observation must be PostgameRatingObservation")
        if not isinstance(self.availability_policy, RatingAvailabilityPolicy):
            raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
        require_utc(self.admitted_available_at_utc, "admitted_available_at_utc")
        expected_available = (
            self.observation.retrospective_available_at_utc
            if self.availability_policy is RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED
            else self.observation.operational_available_at_utc
        )
        if self.admitted_available_at_utc != expected_available:
            raise PregameRatingError("admitted availability disagrees with its policy")
        if self.observation.source_game_id == self.target.source_game_id:
            raise PregameRatingError("target game's own rating cannot enter its pregame lineage")
        if self.observation.subject_player_id != self.target.subject_player_id:
            raise PregameRatingError("rating lineage subject disagrees with target")
        if self.observation.scope != self.target.scope:
            raise PregameRatingError("rating lineage scope disagrees with target")
        if self.observation.game_end_utc >= self.target.event_start_utc:
            raise PregameRatingError("rating lineage is not strictly prior to target")
        if self.admitted_available_at_utc >= self.target.event_start_utc:
            raise PregameRatingError("rating lineage was not available before target")
        if self.selection_reason != PREGAME_RATING_SELECTION_VERSION:
            raise PregameRatingError("selection_reason is unsupported")

    @property
    def lineage_id(self) -> str:
        return semantic_id("pregame-rating-lineage-v1", self.to_mapping())

    @property
    def rating_evidence(self) -> RatingEvidence:
        return RatingEvidence(
            subject_player_id=self.observation.subject_player_id,
            value=float(self.observation.value),
            evidence_id=semantic_id(
                "pregame-rating-evidence-v1",
                {
                    "admitted_available_at_utc": utc_text(
                        self.admitted_available_at_utc
                    ),
                    "availability_policy": self.availability_policy.value,
                    "rating_context_id": pregame_rating_context_id(
                        self.observation.scope,
                        self.availability_policy,
                    ),
                    "rating_fact_id": self.observation.rating_fact_id,
                    "selection_version": self.selection_reason,
                },
            ),
            source_authority_id=self.observation.scope.source_authority_id,
            rating_pool_id=self.observation.scope.rating_pool_id,
            competition_context_id=pregame_rating_context_id(
                self.observation.scope,
                self.availability_policy,
            ),
            normalized_control_policy_id=(
                self.observation.scope.normalized_control_policy_id
            ),
            normalized_control_id=self.observation.scope.normalized_control_id,
            as_of_utc=self.admitted_available_at_utc,
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "admitted_available_at_utc": utc_text(self.admitted_available_at_utc),
            "availability_policy": self.availability_policy.value,
            "evidence_id": self.rating_evidence.evidence_id,
            "observation": self.observation.to_mapping(),
            "observation_id": self.observation.observation_id,
            "operational_available_at_utc": utc_text(
                self.observation.operational_available_at_utc
            ),
            "rating_observed_at_utc": utc_text(self.observation.game_end_utc),
            "rating_context_id": self.rating_evidence.competition_context_id,
            "rating_fact_id": self.observation.rating_fact_id,
            "selection_reason": self.selection_reason,
            "source_game_id": self.observation.source_game_id,
            "source_game_fingerprint": self.observation.source_game_fingerprint,
            "target": self.target.to_mapping(),
            "target_id": self.target.target_id,
        }


@dataclass(frozen=True, slots=True)
class PregameRatingResolution:
    target: PregameRatingTarget
    availability_policy: RatingAvailabilityPolicy
    batch_id: str
    evidence: RatingEvidence | None
    lineage: RatingEvidenceLineage | None
    missing_reason: RatingMissingReason | None
    decisions: tuple[RatingCandidateDecision, ...]
    candidate_checks: int

    def __post_init__(self) -> None:
        if not isinstance(self.target, PregameRatingTarget):
            raise PregameRatingError("target must be PregameRatingTarget")
        if not isinstance(self.availability_policy, RatingAvailabilityPolicy):
            raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
        object.__setattr__(self, "batch_id", _identifier(self.batch_id, "batch_id"))
        decisions = _strict_tuple(
            self.decisions,
            "decisions",
            RatingCandidateDecision,
            maximum=MAX_PREGAME_RATING_OBSERVATIONS,
        )
        if tuple(sorted(decisions, key=lambda item: item.observation_id)) != decisions:
            raise PregameRatingError("candidate decisions must use canonical identity order")
        if len({item.observation_id for item in decisions}) != len(decisions):
            raise PregameRatingError("candidate decisions repeat an observation")
        if (
            isinstance(self.candidate_checks, bool)
            or not isinstance(self.candidate_checks, int)
            or self.candidate_checks != len(decisions)
        ):
            raise PregameRatingError("candidate_checks must equal the complete decision count")
        selected = tuple(
            item for item in decisions if item.disposition is RatingCandidateDisposition.SELECTED
        )
        if self.evidence is None:
            if self.lineage is not None or not isinstance(self.missing_reason, RatingMissingReason):
                raise PregameRatingError("a missing rating requires one typed missing reason")
            if selected:
                raise PregameRatingError("a missing rating cannot contain a selected decision")
        else:
            if not isinstance(self.evidence, RatingEvidence):
                raise PregameRatingError("evidence must be RatingEvidence or None")
            if not isinstance(self.lineage, RatingEvidenceLineage):
                raise PregameRatingError("selected rating requires typed lineage")
            if self.missing_reason is not None:
                raise PregameRatingError("selected rating cannot carry a missing reason")
            if self.lineage.target != self.target:
                raise PregameRatingError("selected lineage target disagrees with resolution")
            if self.lineage.availability_policy is not self.availability_policy:
                raise PregameRatingError("selected lineage availability policy disagrees")
            if self.evidence != self.lineage.rating_evidence:
                raise PregameRatingError("RatingEvidence disagrees with selected lineage")
            if len(selected) != 1 or selected[0].observation_id != self.lineage.observation.observation_id:
                raise PregameRatingError("selected decision disagrees with rating lineage")

    @property
    def status(self) -> str:
        return "selected" if self.evidence is not None else "missing"

    @property
    def resolution_id(self) -> str:
        return semantic_id("pregame-rating-resolution-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "availability_policy": self.availability_policy.value,
            "batch_id": self.batch_id,
            "candidate_checks": self.candidate_checks,
            "decisions": [item.to_mapping() for item in self.decisions],
            "evidence": None if self.evidence is None else self.evidence.to_mapping(),
            "lineage": None if self.lineage is None else self.lineage.to_mapping(),
            "missing_reason": None if self.missing_reason is None else self.missing_reason.value,
            "selection_version": PREGAME_RATING_SELECTION_VERSION,
            "status": self.status,
            "target": self.target.to_mapping(),
        }


@dataclass(frozen=True, slots=True)
class CompactRatingAudit:
    """Bounded audit counts and digest for one indexed walk-forward target."""

    total_observation_count: int
    subject_observation_count: int
    exact_scope_observation_count: int
    strictly_prior_count: int
    available_count: int
    latest_available_count: int
    eligible_state_digest: str
    selected_observation_id: str | None

    def __post_init__(self) -> None:
        counts = (
            self.total_observation_count,
            self.subject_observation_count,
            self.exact_scope_observation_count,
            self.strictly_prior_count,
            self.available_count,
            self.latest_available_count,
        )
        if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in counts):
            raise PregameRatingError("compact rating audit counts must be non-negative integers")
        if not (
            self.latest_available_count
            <= self.available_count
            <= self.strictly_prior_count
            <= self.exact_scope_observation_count
            <= self.subject_observation_count
            <= self.total_observation_count
        ):
            raise PregameRatingError("compact rating audit count partitions are inconsistent")
        if (self.available_count == 0) is not (self.latest_available_count == 0):
            raise PregameRatingError(
                "compact rating audit latest count disagrees with available evidence"
            )
        object.__setattr__(
            self,
            "eligible_state_digest",
            _identifier(self.eligible_state_digest, "eligible_state_digest"),
        )
        if self.selected_observation_id is not None:
            object.__setattr__(
                self,
                "selected_observation_id",
                _identifier(self.selected_observation_id, "selected_observation_id"),
            )
            if self.latest_available_count != 1:
                raise PregameRatingError(
                    "selected observation requires one unambiguous latest observation"
                )
        elif self.latest_available_count == 1:
            raise PregameRatingError(
                "one unambiguous latest observation must be selected"
            )

    @property
    def audit_id(self) -> str:
        return semantic_id("compact-pregame-rating-audit-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "available_count": self.available_count,
            "eligible_state_digest": self.eligible_state_digest,
            "exact_scope_observation_count": self.exact_scope_observation_count,
            "latest_available_count": self.latest_available_count,
            "selected_observation_id": self.selected_observation_id,
            "strictly_prior_count": self.strictly_prior_count,
            "subject_observation_count": self.subject_observation_count,
            "total_observation_count": self.total_observation_count,
        }


def _compact_missing_reason(
    audit: CompactRatingAudit,
    availability_policy: RatingAvailabilityPolicy,
) -> RatingMissingReason | None:
    """Derive the only status compatible with a compact audit partition."""

    if (
        availability_policy is RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED
        and audit.available_count != audit.strictly_prior_count
    ):
        raise PregameRatingError(
            "retrospective compact audit must admit every strictly prior observation"
        )
    if audit.latest_available_count == 1:
        return None
    if audit.latest_available_count > 1:
        return RatingMissingReason.AMBIGUOUS_LATEST
    if audit.subject_observation_count == 0:
        return RatingMissingReason.NO_SUBJECT_OBSERVATION
    if audit.exact_scope_observation_count == 0:
        return RatingMissingReason.NO_EXACT_SCOPE_OBSERVATION
    if audit.strictly_prior_count == 0:
        return RatingMissingReason.NO_STRICTLY_PRIOR_OBSERVATION
    if (
        availability_policy is RatingAvailabilityPolicy.OPERATIONAL_SOURCE
        and audit.available_count == 0
    ):
        return RatingMissingReason.NOT_OPERATIONALLY_AVAILABLE
    raise PregameRatingError("compact rating audit has no coherent selection status")


@dataclass(frozen=True, slots=True)
class CompactPregameRatingResolution:
    """One bounded walk-forward result without per-candidate decision objects."""

    target: PregameRatingTarget
    availability_policy: RatingAvailabilityPolicy
    batch_id: str
    evidence: RatingEvidence | None
    lineage: RatingEvidenceLineage | None
    missing_reason: RatingMissingReason | None
    audit: CompactRatingAudit

    def __post_init__(self) -> None:
        if not isinstance(self.target, PregameRatingTarget):
            raise PregameRatingError("target must be PregameRatingTarget")
        if not isinstance(self.availability_policy, RatingAvailabilityPolicy):
            raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
        object.__setattr__(self, "batch_id", _identifier(self.batch_id, "batch_id"))
        if not isinstance(self.audit, CompactRatingAudit):
            raise PregameRatingError("audit must be CompactRatingAudit")
        expected_missing_reason = _compact_missing_reason(
            self.audit,
            self.availability_policy,
        )
        if self.missing_reason is not expected_missing_reason:
            raise PregameRatingError(
                "compact missing reason disagrees with the exact audit partition"
            )
        if self.evidence is None:
            if self.lineage is not None or not isinstance(self.missing_reason, RatingMissingReason):
                raise PregameRatingError("a compact missing rating requires one typed reason")
            if self.audit.selected_observation_id is not None:
                raise PregameRatingError("a missing rating cannot name a selected observation")
        else:
            if not isinstance(self.evidence, RatingEvidence):
                raise PregameRatingError("evidence must be RatingEvidence or None")
            if not isinstance(self.lineage, RatingEvidenceLineage):
                raise PregameRatingError("selected compact rating requires typed lineage")
            if self.missing_reason is not None:
                raise PregameRatingError("selected compact rating cannot carry a missing reason")
            if self.lineage.target != self.target:
                raise PregameRatingError("compact lineage target disagrees with resolution")
            if self.lineage.availability_policy is not self.availability_policy:
                raise PregameRatingError("compact lineage availability policy disagrees")
            if self.evidence != self.lineage.rating_evidence:
                raise PregameRatingError("compact RatingEvidence disagrees with lineage")
            if self.audit.selected_observation_id != self.lineage.observation.observation_id:
                raise PregameRatingError("compact audit selection disagrees with lineage")

    @property
    def status(self) -> str:
        return "selected" if self.evidence is not None else "missing"

    @property
    def resolution_id(self) -> str:
        return semantic_id("compact-pregame-rating-resolution-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "audit": self.audit.to_mapping(),
            "availability_policy": self.availability_policy.value,
            "batch_id": self.batch_id,
            "evidence": None if self.evidence is None else self.evidence.to_mapping(),
            "lineage": None if self.lineage is None else self.lineage.to_mapping(),
            "missing_reason": None if self.missing_reason is None else self.missing_reason.value,
            "selection_version": PREGAME_RATING_SELECTION_VERSION,
            "status": self.status,
            "target": self.target.to_mapping(),
        }


def _target_sort_key(item: PregameRatingTarget) -> tuple[object, ...]:
    return (item.event_start_utc, item.source_game_id, item.subject_player_id, item.target_id)


@dataclass(frozen=True, slots=True)
class WalkForwardRatingBatch:
    """Compact, indexed resolution of both participants for every target game."""

    source_observations: RatingObservationBatch
    source_batch_id: str
    availability_policy: RatingAvailabilityPolicy
    bounds: PregameRatingBounds
    resolutions: tuple[CompactPregameRatingResolution, ...]
    indexed_work: int

    def __post_init__(self) -> None:
        if not isinstance(self.source_observations, RatingObservationBatch):
            raise PregameRatingError(
                "source_observations must be RatingObservationBatch"
            )
        object.__setattr__(
            self,
            "source_batch_id",
            _identifier(self.source_batch_id, "source_batch_id"),
        )
        if self.source_batch_id != self.source_observations.batch_id:
            raise PregameRatingError(
                "walk-forward source batch ID disagrees with its observations"
            )
        if not isinstance(self.availability_policy, RatingAvailabilityPolicy):
            raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
        if not isinstance(self.bounds, PregameRatingBounds):
            raise PregameRatingError("bounds must be PregameRatingBounds")
        if self.bounds != self.source_observations.bounds:
            raise PregameRatingError(
                "walk-forward bounds disagree with the source observation batch"
            )
        resolutions = _strict_tuple(
            self.resolutions,
            "resolutions",
            CompactPregameRatingResolution,
            maximum=MAX_PREGAME_RATING_TARGETS,
        )
        if len(resolutions) > self.bounds.max_targets:
            raise PregameRatingError("walk-forward resolutions exceed the selected target bound")
        if tuple(sorted(resolutions, key=lambda item: _target_sort_key(item.target))) != resolutions:
            raise PregameRatingError("walk-forward resolutions must use canonical target order")
        if len({item.target.target_id for item in resolutions}) != len(resolutions):
            raise PregameRatingError("walk-forward resolutions repeat a target identity")
        if any(
            item.batch_id != self.source_batch_id
            or item.availability_policy is not self.availability_policy
            for item in resolutions
        ):
            raise PregameRatingError("walk-forward resolution lineage disagrees with batch")
        if (
            isinstance(self.indexed_work, bool)
            or not isinstance(self.indexed_work, int)
            or not 0 <= self.indexed_work <= self.bounds.max_candidate_checks
        ):
            raise PregameRatingError("indexed_work is outside the selected work bound")
        expected_resolutions, expected_work = _derive_walk_forward_resolutions(
            self.source_observations,
            availability_policy=self.availability_policy,
            bounds=self.bounds,
        )
        if self.resolutions != expected_resolutions or self.indexed_work != expected_work:
            raise PregameRatingError(
                "walk-forward results disagree with deterministic source-batch replay"
            )

    @property
    def walk_forward_id(self) -> str:
        return semantic_id("walk-forward-rating-batch-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "availability_policy": self.availability_policy.value,
            "bounds": self.bounds.to_mapping(),
            "indexed_work": self.indexed_work,
            "resolution_ids": [item.resolution_id for item in self.resolutions],
            "resolutions": [item.to_mapping() for item in self.resolutions],
            "source_batch_id": self.source_batch_id,
        }


@dataclass(frozen=True, slots=True)
class GamePregameRatingPair:
    """Exhaustive white/black rating resolution for one requested target game."""

    source_game_id: str
    event_start_utc: datetime
    white: PregameRatingResolution
    black: PregameRatingResolution

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_game_id", _text(self.source_game_id, "source_game_id"))
        require_utc(self.event_start_utc, "event_start_utc")
        if not isinstance(self.white, PregameRatingResolution) or not isinstance(
            self.black, PregameRatingResolution
        ):
            raise PregameRatingError("game rating pair requires two exhaustive resolutions")
        if (
            self.white.target.source_game_id != self.source_game_id
            or self.black.target.source_game_id != self.source_game_id
            or self.white.target.event_start_utc != self.event_start_utc
            or self.black.target.event_start_utc != self.event_start_utc
            or self.white.target.subject_player_id == self.black.target.subject_player_id
            or self.white.availability_policy is not self.black.availability_policy
            or self.white.batch_id != self.black.batch_id
        ):
            raise PregameRatingError("white/black rating resolutions are not one target game")

    @property
    def pair_id(self) -> str:
        return semantic_id("game-pregame-rating-pair-v1", self.to_mapping())

    def to_mapping(self) -> dict[str, object]:
        return {
            "black": self.black.to_mapping(),
            "event_start_utc": utc_text(self.event_start_utc),
            "source_game_id": self.source_game_id,
            "white": self.white.to_mapping(),
        }


def _scope_disposition(
    observation: PostgameRatingObservation,
    target: PregameRatingTarget,
) -> RatingCandidateDisposition | None:
    if observation.scope.source_authority_id != target.scope.source_authority_id:
        return RatingCandidateDisposition.SOURCE_AUTHORITY_MISMATCH
    if observation.scope.rating_pool_id != target.scope.rating_pool_id:
        return RatingCandidateDisposition.RATING_POOL_MISMATCH
    if observation.scope.competition_context_id != target.scope.competition_context_id:
        return RatingCandidateDisposition.COMPETITION_CONTEXT_MISMATCH
    if observation.scope.environment is not target.scope.environment:
        return RatingCandidateDisposition.ENVIRONMENT_MISMATCH
    if (
        observation.scope.normalized_control_policy_id
        != target.scope.normalized_control_policy_id
    ):
        return RatingCandidateDisposition.CONTROL_POLICY_MISMATCH
    if observation.scope.normalized_control_id != target.scope.normalized_control_id:
        return RatingCandidateDisposition.CONTROL_MISMATCH
    return None


def resolve_pregame_rating(
    batch: RatingObservationBatch,
    target: PregameRatingTarget,
    *,
    availability_policy: RatingAvailabilityPolicy,
) -> PregameRatingResolution:
    """Select one latest exact-compatible, strictly prior postgame rating."""

    if not isinstance(batch, RatingObservationBatch):
        raise PregameRatingError("batch must be RatingObservationBatch")
    if not isinstance(target, PregameRatingTarget):
        raise PregameRatingError("target must be PregameRatingTarget")
    if not isinstance(availability_policy, RatingAvailabilityPolicy):
        raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
    if len(batch.observations) > batch.bounds.max_candidate_checks:
        raise PregameRatingError("rating resolution exceeds the candidate-check bound")

    dispositions: dict[str, RatingCandidateDisposition] = {}
    eligible: list[PostgameRatingObservation] = []
    subject_seen = False
    exact_scope_seen = False
    strictly_prior_seen = False
    operationally_blocked = False
    for observation in batch.observations:
        observation_id = observation.observation_id
        if observation.subject_player_id != target.subject_player_id:
            dispositions[observation_id] = RatingCandidateDisposition.SUBJECT_MISMATCH
            continue
        subject_seen = True
        mismatch = _scope_disposition(observation, target)
        if observation.source_game_id == target.source_game_id:
            if mismatch is None:
                exact_scope_seen = True
            dispositions[observation_id] = RatingCandidateDisposition.TARGET_GAME
            continue
        if mismatch is not None:
            dispositions[observation_id] = mismatch
            continue
        exact_scope_seen = True
        if observation.game_end_utc >= target.event_start_utc:
            dispositions[observation_id] = RatingCandidateDisposition.NOT_STRICTLY_PRIOR
            continue
        strictly_prior_seen = True
        if (
            availability_policy is RatingAvailabilityPolicy.OPERATIONAL_SOURCE
            and observation.operational_available_at_utc >= target.event_start_utc
        ):
            operationally_blocked = True
            dispositions[observation_id] = RatingCandidateDisposition.NOT_OPERATIONALLY_AVAILABLE
            continue
        eligible.append(observation)

    evidence: RatingEvidence | None = None
    lineage: RatingEvidenceLineage | None = None
    missing_reason: RatingMissingReason | None = None
    if eligible:
        latest_time = max(item.game_end_utc for item in eligible)
        latest = tuple(item for item in eligible if item.game_end_utc == latest_time)
        if len(latest) != 1:
            for item in latest:
                dispositions[item.observation_id] = RatingCandidateDisposition.AMBIGUOUS_LATEST
            for item in eligible:
                if item.game_end_utc < latest_time:
                    dispositions[item.observation_id] = RatingCandidateDisposition.ELIGIBLE_BUT_OLDER
            missing_reason = RatingMissingReason.AMBIGUOUS_LATEST
        else:
            selected = latest[0]
            for item in eligible:
                dispositions[item.observation_id] = (
                    RatingCandidateDisposition.SELECTED
                    if item is selected
                    else RatingCandidateDisposition.ELIGIBLE_BUT_OLDER
                )
            admitted = (
                selected.retrospective_available_at_utc
                if availability_policy is RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED
                else selected.operational_available_at_utc
            )
            lineage = RatingEvidenceLineage(
                target=target,
                observation=selected,
                availability_policy=availability_policy,
                admitted_available_at_utc=admitted,
            )
            evidence = lineage.rating_evidence
    elif not subject_seen:
        missing_reason = RatingMissingReason.NO_SUBJECT_OBSERVATION
    elif not exact_scope_seen:
        missing_reason = RatingMissingReason.NO_EXACT_SCOPE_OBSERVATION
    elif not strictly_prior_seen:
        missing_reason = RatingMissingReason.NO_STRICTLY_PRIOR_OBSERVATION
    elif availability_policy is RatingAvailabilityPolicy.OPERATIONAL_SOURCE and operationally_blocked:
        missing_reason = RatingMissingReason.NOT_OPERATIONALLY_AVAILABLE
    else:  # Defensive completeness: every prior compatible candidate is eligible above.
        raise PregameRatingError("rating selection reached an impossible empty partition")

    decisions = tuple(
        RatingCandidateDecision(observation_id=key, disposition=dispositions[key])
        for key in sorted(dispositions)
    )
    return PregameRatingResolution(
        target=target,
        availability_policy=availability_policy,
        batch_id=batch.batch_id,
        evidence=evidence,
        lineage=lineage,
        missing_reason=missing_reason,
        decisions=decisions,
        candidate_checks=len(batch.observations),
    )


def resolve_game_pregame_ratings(
    batch: RatingObservationBatch,
    game_or_analysis: ValidatedPerformanceGame | PerformanceGameAnalysis,
    *,
    availability_policy: RatingAvailabilityPolicy,
) -> GamePregameRatingPair:
    """Resolve both participants for one target with exhaustive candidate audits."""

    if isinstance(game_or_analysis, PerformanceGameAnalysis):
        game = game_or_analysis.game
    elif isinstance(game_or_analysis, ValidatedPerformanceGame):
        game = game_or_analysis
    else:
        raise PregameRatingError(
            "game must be ValidatedPerformanceGame or PerformanceGameAnalysis"
        )
    white = resolve_pregame_rating(
        batch,
        pregame_rating_target(
            game,
            subject_player_id=game.white_username.casefold(),
        ),
        availability_policy=availability_policy,
    )
    black = resolve_pregame_rating(
        batch,
        pregame_rating_target(
            game,
            subject_player_id=game.black_username.casefold(),
        ),
        availability_policy=availability_policy,
    )
    return GamePregameRatingPair(
        source_game_id=game.source_game_id,
        event_start_utc=game.start_time_utc,
        white=white,
        black=black,
    )


def _scope_key(subject: str, scope: RatingScope) -> tuple[str, ...]:
    return (
        subject,
        scope.source_authority_id,
        scope.rating_pool_id,
        scope.competition_context_id,
        scope.environment.value,
        scope.normalized_control_policy_id,
        scope.normalized_control_id,
    )


def _utc_microseconds(value: datetime) -> int:
    """Return an exact sortable UTC integer without platform timestamp limits."""

    require_utc(value, "datetime")
    return (
        value.toordinal() * 86_400_000_000
        + value.hour * 3_600_000_000
        + value.minute * 60_000_000
        + value.second * 1_000_000
        + value.microsecond
    )


def _availability_time(
    observation: PostgameRatingObservation,
    availability_policy: RatingAvailabilityPolicy,
) -> datetime:
    return (
        observation.retrospective_available_at_utc
        if availability_policy is RatingAvailabilityPolicy.RETROSPECTIVE_RECONSTRUCTED
        else observation.operational_available_at_utc
    )


def _initial_eligible_digest(
    batch_id: str,
    key: tuple[str, ...],
    availability_policy: RatingAvailabilityPolicy,
) -> str:
    return semantic_id(
        "eligible-rating-state-v1",
        {
            "availability_policy": availability_policy.value,
            "batch_id": batch_id,
            "scope_key": list(key),
            "state": "empty",
        },
    )


def _compact_resolution(
    *,
    batch_id: str,
    total_observation_count: int,
    target: PregameRatingTarget,
    availability_policy: RatingAvailabilityPolicy,
    subject_count: int,
    exact_scope_count: int,
    strictly_prior_count: int,
    available_count: int,
    eligible_state_digest: str,
    latest: tuple[PostgameRatingObservation, ...],
) -> CompactPregameRatingResolution:
    evidence: RatingEvidence | None = None
    lineage: RatingEvidenceLineage | None = None
    selected_id: str | None = None
    if len(latest) == 1:
        selected = latest[0]
        lineage = RatingEvidenceLineage(
            target=target,
            observation=selected,
            availability_policy=availability_policy,
            admitted_available_at_utc=_availability_time(selected, availability_policy),
        )
        evidence = lineage.rating_evidence
        selected_id = selected.observation_id
        missing_reason = None
    elif len(latest) > 1:
        missing_reason = RatingMissingReason.AMBIGUOUS_LATEST
    elif subject_count == 0:
        missing_reason = RatingMissingReason.NO_SUBJECT_OBSERVATION
    elif exact_scope_count == 0:
        missing_reason = RatingMissingReason.NO_EXACT_SCOPE_OBSERVATION
    elif strictly_prior_count == 0:
        missing_reason = RatingMissingReason.NO_STRICTLY_PRIOR_OBSERVATION
    elif availability_policy is RatingAvailabilityPolicy.OPERATIONAL_SOURCE:
        missing_reason = RatingMissingReason.NOT_OPERATIONALLY_AVAILABLE
    else:
        raise PregameRatingError("compact retrospective index lost an eligible observation")
    audit = CompactRatingAudit(
        total_observation_count=total_observation_count,
        subject_observation_count=subject_count,
        exact_scope_observation_count=exact_scope_count,
        strictly_prior_count=strictly_prior_count,
        available_count=available_count,
        latest_available_count=len(latest),
        eligible_state_digest=eligible_state_digest,
        selected_observation_id=selected_id,
    )
    return CompactPregameRatingResolution(
        target=target,
        availability_policy=availability_policy,
        batch_id=batch_id,
        evidence=evidence,
        lineage=lineage,
        missing_reason=missing_reason,
        audit=audit,
    )


def _targets_from_observation_batch(
    batch: RatingObservationBatch,
    bounds: PregameRatingBounds,
) -> tuple[PregameRatingTarget, ...]:
    if len(batch.observations) > bounds.max_targets:
        raise PregameRatingError("rating targets exceed the selected target bound")
    targets = tuple(
        sorted(
            (
                PregameRatingTarget(
                    source_game_id=observation.source_game_id,
                    subject_player_id=observation.subject_player_id,
                    event_start_utc=observation.game_start_utc,
                    scope=observation.scope,
                )
                for observation in batch.observations
            ),
            key=_target_sort_key,
        )
    )
    if len({item.target_id for item in targets}) != len(targets):
        raise PregameRatingError("rating observation batch produces duplicate targets")
    return targets


def _derive_walk_forward_resolutions(
    batch: RatingObservationBatch,
    *,
    availability_policy: RatingAvailabilityPolicy,
    bounds: PregameRatingBounds,
) -> tuple[tuple[CompactPregameRatingResolution, ...], int]:
    """Deterministically rebuild compact results from the complete source batch."""

    if not isinstance(batch, RatingObservationBatch):
        raise PregameRatingError("batch must be RatingObservationBatch")
    if not isinstance(availability_policy, RatingAvailabilityPolicy):
        raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
    if not isinstance(bounds, PregameRatingBounds) or bounds != batch.bounds:
        raise PregameRatingError("walk-forward bounds disagree with source observations")
    targets = _targets_from_observation_batch(batch, bounds)
    batch_id = batch.batch_id
    # One observation-index visit, at most one activation visit, and one target
    # visit. Sorting is bounded by the same admitted object counts.
    indexed_work = len(batch.observations) * 2 + len(targets)
    if indexed_work > bounds.max_candidate_checks:
        raise PregameRatingError("walk-forward ratings exceed the indexed-work bound")

    subject_counts: dict[str, int] = {}
    observation_groups: dict[tuple[str, ...], list[PostgameRatingObservation]] = {}
    for observation in batch.observations:
        subject_counts[observation.subject_player_id] = (
            subject_counts.get(observation.subject_player_id, 0) + 1
        )
        observation_groups.setdefault(
            _scope_key(observation.subject_player_id, observation.scope), []
        ).append(observation)
    target_groups: dict[tuple[str, ...], list[PregameRatingTarget]] = {}
    for target in targets:
        target_groups.setdefault(
            _scope_key(target.subject_player_id, target.scope), []
        ).append(target)

    by_target: dict[str, CompactPregameRatingResolution] = {}
    for key, group_targets in target_groups.items():
        group_observations = observation_groups.get(key, [])
        activation_order = sorted(
            group_observations,
            key=lambda item: (
                _availability_time(item, availability_policy),
                item.game_end_utc,
                item.source_game_id,
                item.observation_id,
            ),
        )
        end_times = sorted(item.game_end_utc for item in group_observations)
        active_by_end: dict[datetime, list[PostgameRatingObservation]] = {}
        latest_end_heap: list[tuple[int, datetime]] = []
        active_count = 0
        activation_index = 0
        state_digest = _initial_eligible_digest(batch_id, key, availability_policy)
        for target in sorted(group_targets, key=_target_sort_key):
            while (
                activation_index < len(activation_order)
                and _availability_time(
                    activation_order[activation_index], availability_policy
                )
                < target.event_start_utc
            ):
                observation = activation_order[activation_index]
                activation_index += 1
                bucket = active_by_end.setdefault(observation.game_end_utc, [])
                if not bucket:
                    heapq.heappush(
                        latest_end_heap,
                        (-_utc_microseconds(observation.game_end_utc), observation.game_end_utc),
                    )
                bucket.append(observation)
                active_count += 1
                state_digest = semantic_id(
                    "eligible-rating-state-step-v1",
                    {
                        "admitted_available_at_utc": utc_text(
                            _availability_time(observation, availability_policy)
                        ),
                        "observation_id": observation.observation_id,
                        "prior_state_digest": state_digest,
                    },
                )
            latest = (
                tuple(active_by_end[latest_end_heap[0][1]])
                if latest_end_heap
                else ()
            )
            by_target[target.target_id] = _compact_resolution(
                batch_id=batch_id,
                total_observation_count=len(batch.observations),
                target=target,
                availability_policy=availability_policy,
                subject_count=subject_counts.get(target.subject_player_id, 0),
                exact_scope_count=len(group_observations),
                strictly_prior_count=bisect_left(end_times, target.event_start_utc),
                available_count=active_count,
                eligible_state_digest=state_digest,
                latest=latest,
            )

    resolutions = tuple(by_target[target.target_id] for target in targets)
    return resolutions, indexed_work


def resolve_walk_forward_pregame_ratings(
    games: Iterable[ValidatedPerformanceGame | PerformanceGameAnalysis],
    *,
    availability_policy: RatingAvailabilityPolicy,
    bounds: PregameRatingBounds = PregameRatingBounds(),
) -> WalkForwardRatingBatch:
    """Resolve every target with a compact O(n log n) exact-scope index.

    Unlike :func:`resolve_pregame_rating`, this full-history helper does not
    materialize one decision per target/candidate pair.  Each scope group is
    swept once in availability order; every target retains exact counts, a
    chained digest of its eligible state, and the selected source lineage.
    """

    if not isinstance(bounds, PregameRatingBounds):
        raise PregameRatingError("bounds must be PregameRatingBounds")
    if not isinstance(availability_policy, RatingAvailabilityPolicy):
        raise PregameRatingError("availability_policy must be RatingAvailabilityPolicy")
    validated = _validated_games(games, bounds)
    batch = build_postgame_rating_observations(validated, bounds=bounds)
    resolutions, indexed_work = _derive_walk_forward_resolutions(
        batch,
        availability_policy=availability_policy,
        bounds=bounds,
    )
    return WalkForwardRatingBatch(
        source_observations=batch,
        source_batch_id=batch.batch_id,
        availability_policy=availability_policy,
        bounds=bounds,
        resolutions=resolutions,
        indexed_work=indexed_work,
    )


__all__ = [
    "CHESSCOM_RATING_SOURCE_AUTHORITY_ID",
    "CompactPregameRatingResolution",
    "CompactRatingAudit",
    "GamePregameRatingPair",
    "MAX_PREGAME_RATING_CANDIDATE_CHECKS",
    "MAX_PREGAME_RATING_GAMES",
    "MAX_PREGAME_RATING_OBSERVATIONS",
    "MAX_PREGAME_RATING_TARGETS",
    "OPERATIONAL_AVAILABILITY_VERSION",
    "PREGAME_RATING_ADAPTER_VERSION",
    "PREGAME_RATING_SELECTION_VERSION",
    "PostgameRatingObservation",
    "PregameRatingBounds",
    "PregameRatingError",
    "PregameRatingResolution",
    "PregameRatingTarget",
    "RETROSPECTIVE_AVAILABILITY_VERSION",
    "RatingAvailabilityPolicy",
    "RatingCandidateDecision",
    "RatingCandidateDisposition",
    "RatingEvidenceLineage",
    "RatingMissingReason",
    "RatingObservationBatch",
    "RatingScope",
    "WalkForwardRatingBatch",
    "build_postgame_rating_observations",
    "chesscom_normalized_control_id",
    "chesscom_rating_competition_context_id",
    "chesscom_rating_pool_id",
    "chesscom_rating_scope",
    "pregame_rating_target",
    "pregame_rating_context_id",
    "pregame_rating_targets",
    "resolve_game_pregame_ratings",
    "resolve_pregame_rating",
    "resolve_walk_forward_pregame_ratings",
]
