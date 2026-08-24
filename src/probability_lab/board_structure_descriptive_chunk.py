"""Replay-backed descriptive vectors for one authenticated Board V2 chunk.

This adapter invokes the accepted public BoardStructure V2 chunk builder once,
then applies the pure 39-cell player-game projector.  It does not use the
private Board replay carrier, define temporal history, aggregate player style,
or expose any writer, CLI, or publication seam.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
from pathlib import Path
import re
from typing import Final

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk_module
from probability_lab import board_structure_descriptive_observations as descriptive
from probability_lab import board_structure_exposure as board_module
from probability_lab import cohort_source_universe_v2 as source_v2_module
from probability_lab.board_structure_chunk_exposure_v2 import (
    BoardStructureChunkAuthorityV2,
    BoardStructureChunkExposureEvidenceV2,
    build_board_structure_chunk_exposure_v2_from_file,
)
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptiveMeasurementV1,
    BoardStructureDescriptiveMetricDefinitionV1,
    BoardStructureDescriptiveMetricRegistryV1,
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
    project_board_structure_player_game_descriptive_v1,
)
from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, parse_utc_text


BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-policy-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_AUTHORITY_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-authority-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-coverage-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-evidence-v1"
)

MAX_TARGET_GAMES: Final = 400
MAX_PLAYER_GAMES: Final = 800
REQUIRED_MEASUREMENTS_PER_PLAYER_GAME: Final = 39
MAX_MEASUREMENTS: Final = 31_200
MAX_ARTIFACT_BYTES: Final = 64 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024

_PROJECTION_STAGE: Final = (
    "after-complete-board-structure-v2-target-replay-v1"
)
_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")


class BoardStructureDescriptiveChunkError(DomainValidationError):
    """A descriptive chunk cannot support its replay-backed claim."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureDescriptiveChunkError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if type(value) is not str:
        raise BoardStructureDescriptiveChunkError(
            f"{label} is not bounded canonical text"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BoardStructureDescriptiveChunkError(
            f"{label} is not bounded canonical text"
        ) from exc
    if (
        not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(encoded) > maximum
    ):
        raise BoardStructureDescriptiveChunkError(
            f"{label} is not bounded canonical text"
        )
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureDescriptiveChunkError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureDescriptiveChunkError(f"{label} is malformed")
    return text


def _validated(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureDescriptiveChunkError(
            f"{label} must be exact {expected.__name__}"
        )
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureDescriptiveChunkError:
        raise
    except DomainValidationError as exc:
        raise BoardStructureDescriptiveChunkError(f"{label} is invalid") from exc
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            f"{label} is structurally invalid"
        ) from exc
    return value


def _canonical_manifest_path(value: object) -> Path:
    if (
        type(value) is not type(Path())
        or not value.is_absolute()  # type: ignore[union-attr]
        or value != value.resolve(strict=False)  # type: ignore[union-attr]
    ):
        raise BoardStructureDescriptiveChunkError(
            "manifest path must be canonical absolute"
        )
    return value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkPolicyV1:
    maximum_target_game_count: int = MAX_TARGET_GAMES
    maximum_player_game_count: int = MAX_PLAYER_GAMES
    required_measurements_per_player_game: int = (
        REQUIRED_MEASUREMENTS_PER_PLAYER_GAME
    )
    maximum_measurement_count: int = MAX_MEASUREMENTS
    maximum_artifact_bytes: int = MAX_ARTIFACT_BYTES
    contract_version: str = BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_VERSION

    def __post_init__(self) -> None:
        for name, maximum in (
            ("maximum_target_game_count", MAX_TARGET_GAMES),
            ("maximum_player_game_count", MAX_PLAYER_GAMES),
            ("maximum_measurement_count", MAX_MEASUREMENTS),
            ("maximum_artifact_bytes", MAX_ARTIFACT_BYTES),
        ):
            _integer(getattr(self, name), name, minimum=1, maximum=maximum)
        _integer(
            self.required_measurements_per_player_game,
            "required measurements per player-game",
            minimum=REQUIRED_MEASUREMENTS_PER_PLAYER_GAME,
            maximum=REQUIRED_MEASUREMENTS_PER_PLAYER_GAME,
        )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_VERSION
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk policy version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


_DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1: Final = (
    BoardStructureDescriptiveChunkPolicyV1()
)


def _upstream_evidence_id_unchecked(
    value: BoardStructureChunkExposureEvidenceV2,
) -> str:
    return semantic_id(
        board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
        value._unchecked_content_mapping(),
    )


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkAuthorityV1:
    upstream_board_chunk_authority: BoardStructureChunkAuthorityV2
    upstream_board_chunk_evidence_v2_id: str
    upstream_board_structure_policy_id: str
    upstream_board_structure_metric_registry_id: str
    descriptive_metric_registry_id: str
    projection_stage: str
    chunk_membership_may_define_reference_history: bool
    target_game_vectors_are_same_game_pregame_features: bool
    quarantine_exclusions_are_descriptive_vectors: bool
    contract_version: str = BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_AUTHORITY_VERSION

    def __post_init__(self) -> None:
        _validated(
            self.upstream_board_chunk_authority,
            BoardStructureChunkAuthorityV2,
            "upstream BoardStructure chunk authority",
        )
        for value, label, prefix in (
            (
                self.upstream_board_chunk_evidence_v2_id,
                "upstream BoardStructure V2 evidence",
                board_chunk_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            ),
            (
                self.upstream_board_structure_policy_id,
                "upstream BoardStructure policy",
                board_module.BOARD_STRUCTURE_POLICY_VERSION,
            ),
            (
                self.upstream_board_structure_metric_registry_id,
                "upstream BoardStructure metric registry",
                board_module.BOARD_STRUCTURE_METRIC_REGISTRY_VERSION,
            ),
            (
                self.descriptive_metric_registry_id,
                "descriptive metric registry",
                descriptive.METRIC_REGISTRY_VERSION,
            ),
        ):
            _identifier(value, label, prefix=prefix)
        if (
            self.upstream_board_structure_policy_id
            != board_module.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY.policy_id
            or self.upstream_board_structure_metric_registry_id
            != board_module.DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.registry_id
            or self.descriptive_metric_registry_id
            != DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk registry or upstream policy is unsupported"
            )
        if type(self.projection_stage) is not str or self.projection_stage != _PROJECTION_STAGE:
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk projection stage is unsupported"
            )
        for name in (
            "chunk_membership_may_define_reference_history",
            "target_game_vectors_are_same_game_pregame_features",
            "quarantine_exclusions_are_descriptive_vectors",
        ):
            value = getattr(self, name)
            if type(value) is not bool or value:
                raise BoardStructureDescriptiveChunkError(f"{name} must remain false")
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_AUTHORITY_VERSION
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk authority version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "chunk_membership_may_define_reference_history": self.chunk_membership_may_define_reference_history,
            "contract_version": self.contract_version,
            "descriptive_metric_registry_id": self.descriptive_metric_registry_id,
            "projection_stage": self.projection_stage,
            "quarantine_exclusions_are_descriptive_vectors": self.quarantine_exclusions_are_descriptive_vectors,
            "target_game_vectors_are_same_game_pregame_features": self.target_game_vectors_are_same_game_pregame_features,
            "upstream_board_chunk_authority": self.upstream_board_chunk_authority._mapping(),
            "upstream_board_chunk_evidence_v2_id": self.upstream_board_chunk_evidence_v2_id,
            "upstream_board_structure_metric_registry_id": self.upstream_board_structure_metric_registry_id,
            "upstream_board_structure_policy_id": self.upstream_board_structure_policy_id,
        }

    @property
    def authority_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_AUTHORITY_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"authority_id": self.authority_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkCoverageV1:
    target_game_count: int
    player_game_count: int
    measurement_count: int
    observed_measurement_count: int
    not_applicable_measurement_count: int
    manifest_tracked_player_game_count: int
    opponent_only_player_game_count: int
    dual_tracked_game_count: int
    player_count: int
    pair_count: int
    utc_day_count: int
    resolved_quarantine_group_count: int
    quarantine_vector_count: int
    contract_version: str = BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION

    def __post_init__(self) -> None:
        for name, maximum in (
            ("target_game_count", MAX_TARGET_GAMES),
            ("player_game_count", MAX_PLAYER_GAMES),
            ("measurement_count", MAX_MEASUREMENTS),
            ("observed_measurement_count", MAX_MEASUREMENTS),
            ("not_applicable_measurement_count", MAX_MEASUREMENTS),
            ("manifest_tracked_player_game_count", MAX_PLAYER_GAMES),
            ("opponent_only_player_game_count", MAX_PLAYER_GAMES),
            ("dual_tracked_game_count", MAX_TARGET_GAMES),
            ("player_count", MAX_PLAYER_GAMES),
            ("pair_count", MAX_TARGET_GAMES),
            ("utc_day_count", MAX_TARGET_GAMES),
            (
                "resolved_quarantine_group_count",
                source_v2_module.MAX_QUARANTINE_GROUPS_V2,
            ),
            ("quarantine_vector_count", 0),
        ):
            minimum = 0 if name in {
                "not_applicable_measurement_count",
                "dual_tracked_game_count",
                "opponent_only_player_game_count",
                "resolved_quarantine_group_count",
                "quarantine_vector_count",
            } else 1
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        if (
            self.player_game_count != 2 * self.target_game_count
            or self.measurement_count
            != REQUIRED_MEASUREMENTS_PER_PLAYER_GAME * self.player_game_count
            or self.observed_measurement_count
            + self.not_applicable_measurement_count
            != self.measurement_count
            or self.manifest_tracked_player_game_count
            + self.opponent_only_player_game_count
            != self.player_game_count
            or self.manifest_tracked_player_game_count
            != self.target_game_count + self.dual_tracked_game_count
            or self.opponent_only_player_game_count
            != self.target_game_count - self.dual_tracked_game_count
            or self.quarantine_vector_count != 0
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk coverage does not conserve exact vectors"
            )
        if (
            self.player_count > self.player_game_count
            or self.pair_count > self.target_game_count
            or self.utc_day_count > self.target_game_count
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk dependence count exceeds its population"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk coverage version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self.coverage_id, **self._content_mapping()}


def _claim_boundary() -> dict[str, object]:
    return {
        "artifact_kind": "authenticated-board-structure-v2-descriptive-player-game-chunk-v1",
        "calibration_or_training_rows_constructed": False,
        "chunk_membership_defines_temporal_reference_history": False,
        "coefficients_fitted": False,
        "coverage_scope": "selected-standard-target-chunk-only-v1",
        "database_writes": 0,
        "dependence_or_effective_sample_size_estimated": False,
        "descriptive_vectors_aggregated_across_games": False,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "feature_eligibility_or_predictive_value_claimed": False,
        "game_outcomes_openings_or_postgame_ratings_projected": False,
        "history_eligibility_evaluated": False,
        "holdout_consumed": False,
        "independence_claimed": False,
        "local_paths_or_source_plan_bodies_projected": False,
        "matchup_scores_or_probabilities_emitted": False,
        "model_fitting_performed": False,
        "network_requests": 0,
        "no_private_board_replay_carrier_used": True,
        "operational_availability_claimed": False,
        "public_claim_requires_complete_board_structure_v2_replay": True,
        "quarantine_exclusions_are_descriptive_vectors": False,
        "raw_nested_dto_ids_are_source_replay_claims": False,
        "same_game_vectors_are_pregame_features": False,
        "session_evidence_constructed": False,
        "skill_or_weakness_claimed": False,
        "source_chunk_plan_is_execution_authority_not_temporal_history": True,
        "statistical_sufficiency_claimed": False,
        "strategy_or_preference_claimed": False,
        "style_quality_intent_psychology_or_causality_claimed": False,
        "target_vectors_are_raw_postgame_descriptions": True,
        "transfer_claimed": False,
        "writer_cli_or_publication_operation_exposed": False,
    }


def _authority_from_upstream_unchecked(
    upstream: BoardStructureChunkExposureEvidenceV2,
) -> BoardStructureDescriptiveChunkAuthorityV1:
    return BoardStructureDescriptiveChunkAuthorityV1(
        upstream_board_chunk_authority=upstream.chunk_authority,
        upstream_board_chunk_evidence_v2_id=(
            _upstream_evidence_id_unchecked(upstream)
        ),
        upstream_board_structure_policy_id=upstream.policy.policy_id,
        upstream_board_structure_metric_registry_id=(
            upstream.metric_registry.registry_id
        ),
        descriptive_metric_registry_id=(
            DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ),
        projection_stage=_PROJECTION_STAGE,
        chunk_membership_may_define_reference_history=False,
        target_game_vectors_are_same_game_pregame_features=False,
        quarantine_exclusions_are_descriptive_vectors=False,
    )


def _coverage_from_vector_facts(
    vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...],
    *,
    resolved_quarantine_group_count: int,
) -> BoardStructureDescriptiveChunkCoverageV1:
    source_games = {item.source_game_id for item in vectors}
    players = {
        player
        for item in vectors
        for player in (item.player_id, item.opponent_id)
    }
    return BoardStructureDescriptiveChunkCoverageV1(
        target_game_count=len(source_games),
        player_game_count=len(vectors),
        measurement_count=sum(len(item.measurements) for item in vectors),
        observed_measurement_count=sum(
            item.status == "observed"
            for vector in vectors
            for item in vector.measurements
        ),
        not_applicable_measurement_count=sum(
            item.status == "not_applicable"
            for vector in vectors
            for item in vector.measurements
        ),
        manifest_tracked_player_game_count=sum(
            item.player_manifest_tracked for item in vectors
        ),
        opponent_only_player_game_count=sum(
            not item.player_manifest_tracked for item in vectors
        ),
        dual_tracked_game_count=len({
            item.source_game_id
            for item in vectors
            if item.player_manifest_tracked and item.opponent_manifest_tracked
        }),
        player_count=len(players),
        pair_count=len({item.unordered_pair_id for item in vectors}),
        utc_day_count=len({item.utc_day for item in vectors}),
        resolved_quarantine_group_count=resolved_quarantine_group_count,
        quarantine_vector_count=0,
    )


def _coverage_from_vectors(
    upstream: BoardStructureChunkExposureEvidenceV2,
    vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...],
) -> BoardStructureDescriptiveChunkCoverageV1:
    return _coverage_from_vector_facts(
        vectors,
        resolved_quarantine_group_count=(
            upstream.chunk_authority.resolved_quarantine_group_count
        ),
    )


def _validate_vector_sequence(
    vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...],
    member_source_game_ids: tuple[str, ...],
) -> None:
    expected_order = tuple(
        sorted(
            vectors,
            key=lambda item: (
                item.event_start_utc,
                item.source_game_id,
                item.player_color,
            ),
        )
    )
    if (
        vectors != expected_order
        or len(vectors) != 2 * len(member_source_game_ids)
        or len({(item.source_game_id, item.player_color) for item in vectors})
        != len(vectors)
        or len({item.vector_id for item in vectors}) != len(vectors)
        or len({item.structural_player_game_id for item in vectors})
        != len(vectors)
        or tuple(dict.fromkeys(item.source_game_id for item in vectors))
        != member_source_game_ids
    ):
        raise BoardStructureDescriptiveChunkError(
            "descriptive vectors are not in exact reciprocal authority order"
        )
    for index, source_game_id in enumerate(member_source_game_ids):
        black, white = vectors[2 * index : 2 * index + 2]
        if (
            black.source_game_id != source_game_id
            or white.source_game_id != source_game_id
            or (black.player_color, white.player_color) != ("black", "white")
            or black.player_id != white.opponent_id
            or black.opponent_id != white.player_id
            or black.player_manifest_tracked
            != white.opponent_manifest_tracked
            or black.opponent_manifest_tracked
            != white.player_manifest_tracked
            or black.metric_registry_id != white.metric_registry_id
            or black.unordered_pair_id != white.unordered_pair_id
            or black.utc_day != white.utc_day
            or black.normalized_control_id != white.normalized_control_id
            or black.event_start_utc != white.event_start_utc
            or black.retrospective_available_after_utc
            != white.retrospective_available_after_utc
            or black.source_available_at_utc != white.source_available_at_utc
            or black.history_eligibility_status
            != white.history_eligibility_status
            or black.history_eligibility_reason_code
            != white.history_eligibility_reason_code
        ):
            raise BoardStructureDescriptiveChunkError(
                "descriptive vectors are not exact reciprocal game rows"
            )


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkEvidenceV1:
    policy: BoardStructureDescriptiveChunkPolicyV1
    descriptive_metric_registry: BoardStructureDescriptiveMetricRegistryV1
    authority: BoardStructureDescriptiveChunkAuthorityV1
    player_game_vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]
    coverage: BoardStructureDescriptiveChunkCoverageV1
    manifest_path: Path = field(repr=False, compare=False)
    source_plan: CohortSourceChunkPlanV2 = field(repr=False, compare=False)
    upstream_board_chunk: BoardStructureChunkExposureEvidenceV2 = field(
        repr=False,
        compare=False,
    )
    contract_version: str = BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION

    def __post_init__(self) -> None:
        try:
            _validated(
                self.policy,
                BoardStructureDescriptiveChunkPolicyV1,
                "descriptive chunk policy",
            )
            _validated(
                self.descriptive_metric_registry,
                BoardStructureDescriptiveMetricRegistryV1,
                "descriptive metric registry",
            )
            if (
                self.descriptive_metric_registry
                != DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk registry is not the frozen V1 registry"
                )
            _validated(
                self.authority,
                BoardStructureDescriptiveChunkAuthorityV1,
                "descriptive chunk authority",
            )
            _validated(
                self.coverage,
                BoardStructureDescriptiveChunkCoverageV1,
                "descriptive chunk coverage",
            )
            _validated(self.source_plan, CohortSourceChunkPlanV2, "V2 source plan")
            _validated(
                self.upstream_board_chunk,
                BoardStructureChunkExposureEvidenceV2,
                "upstream BoardStructure V2 chunk",
            )
            path = _canonical_manifest_path(self.manifest_path)
            if path != self.manifest_path:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk manifest path must be canonical absolute"
                )
            if (
                self.upstream_board_chunk.manifest_path != path
                or self.upstream_board_chunk.source_plan is not self.source_plan
                or self.authority != _authority_from_upstream_unchecked(
                    self.upstream_board_chunk
                )
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk differs from its private upstream child"
                )
            if (
                type(self.player_game_vectors) is not tuple
                or not 2 <= len(self.player_game_vectors)
                <= self.policy.maximum_player_game_count
                or len(self.player_game_vectors)
                != 2 * len(self.authority.upstream_board_chunk_authority.member_source_game_ids)
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive vector count is outside exact policy"
                )
            if (
                len(self.authority.upstream_board_chunk_authority.member_source_game_ids)
                > self.policy.maximum_target_game_count
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive target count exceeds policy"
                )
            expected_vectors: list[BoardStructureDescriptivePlayerGameVectorV1] = []
            for row, vector in zip(
                self.upstream_board_chunk.player_games,
                self.player_game_vectors,
                strict=True,
            ):
                _validated(
                    vector,
                    BoardStructureDescriptivePlayerGameVectorV1,
                    "descriptive player-game vector",
                )
                expected = project_board_structure_player_game_descriptive_v1(row)
                if vector.to_mapping() != expected.to_mapping():
                    raise BoardStructureDescriptiveChunkError(
                        "descriptive vector differs from exact upstream projection"
                    )
                expected_vectors.append(expected)
            _validate_vector_sequence(
                self.player_game_vectors,
                self.authority.upstream_board_chunk_authority.member_source_game_ids,
            )
            if (
                tuple(expected_vectors) != self.player_game_vectors
                or len({item.vector_id for item in self.player_game_vectors})
                != len(self.player_game_vectors)
                or sum(
                    len(item.measurements) for item in self.player_game_vectors
                )
                > self.policy.maximum_measurement_count
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive vectors are not canonical, unique, or bounded"
                )
            quarantine_ids = {
                item.portable_exclusion.source_game_id
                for item in self.source_plan.source_universe.quarantine_exclusion_bindings
            }
            if quarantine_ids & {
                item.source_game_id for item in self.player_game_vectors
            }:
                raise BoardStructureDescriptiveChunkError(
                    "quarantine exclusion entered descriptive vectors"
                )
            expected_coverage = _coverage_from_vectors(
                self.upstream_board_chunk,
                self.player_game_vectors,
            )
            if self.coverage != expected_coverage:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk coverage differs from exact vectors"
                )
            upstream_coverage = self.upstream_board_chunk.coverage
            if (
                self.coverage.target_game_count
                != upstream_coverage.admitted_game_count
                or self.coverage.player_game_count
                != upstream_coverage.player_game_count
                or self.coverage.manifest_tracked_player_game_count
                != upstream_coverage.manifest_tracked_player_game_count
                or self.coverage.opponent_only_player_game_count
                != upstream_coverage.opponent_only_player_game_count
                or self.coverage.dual_tracked_game_count
                != upstream_coverage.dual_tracked_game_count
                or self.coverage.player_count != upstream_coverage.player_count
                or self.coverage.pair_count != upstream_coverage.pair_count
                or self.coverage.utc_day_count != upstream_coverage.utc_day_count
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive coverage differs from upstream Board coverage"
                )
            if (
                type(self.contract_version) is not str
                or self.contract_version
                != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk evidence version is unsupported"
                )
            _, raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
                "evidence_id",
                self._unchecked_content_mapping(),
            )
            if (
                not 1 <= len(raw) <= MAX_ARTIFACT_BYTES
                or len(raw) > self.policy.maximum_artifact_bytes
            ):
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk artifact exceeds its byte cap"
                )
        except BoardStructureDescriptiveChunkError:
            raise
        except DomainValidationError as exc:
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk evidence is invalid"
            ) from exc
        except (
            AttributeError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk evidence is structurally invalid"
            ) from exc

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "authority": self.authority._mapping(),
            "claim_boundary": _claim_boundary(),
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "descriptive_metric_registry": self.descriptive_metric_registry.to_mapping(),
            "policy": self.policy.to_mapping(),
            "player_game_vectors": [
                item.to_mapping() for item in self.player_game_vectors
            ],
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_board_structure_descriptive_chunk_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_v2_id=(
                    self.authority.upstream_board_chunk_authority.chunk_receipt_v2_id
                ),
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
                "evidence_id",
                current,
            )
            _, rebuilt_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
                "evidence_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_raw != rebuilt_raw:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk differs from complete fresh Board V2 replay"
                )
            return current
        except BoardStructureDescriptiveChunkError:
            raise
        except (
            AttributeError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk evidence is structurally invalid"
            ) from exc

    @property
    def evidence_id(self) -> str:
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "evidence_id": semantic_id(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
                content,
            ),
            **content,
        }


def _preflight_source_request(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    chunk_receipt_v2_id: str,
    policy: BoardStructureDescriptiveChunkPolicyV1,
) -> Path:
    if type(policy) is not BoardStructureDescriptiveChunkPolicyV1:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk builder requires exact policy"
        )
    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk builder requires exact V2 source plan"
        )
    try:
        policy.__post_init__()
        source_plan.__post_init__()
        path = _canonical_manifest_path(manifest_path)
        _identifier(
            chunk_receipt_v2_id,
            "requested V2 chunk receipt",
            prefix=source_v2_module.TARGET_CHUNK_RECEIPT_V2_VERSION,
        )
    except BoardStructureDescriptiveChunkError:
        raise
    except (DomainValidationError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk request is invalid"
        ) from exc
    matches = tuple(
        item
        for item in source_plan.chunks
        if item._chunk_receipt_id == chunk_receipt_v2_id
    )
    if len(matches) != 1:
        raise BoardStructureDescriptiveChunkError(
            "requested V2 chunk does not resolve exactly once"
        )
    standard = matches[0].standard_chunk_receipt
    planned_games = standard.game_count
    planned_players = 2 * planned_games
    planned_measurements = (
        policy.required_measurements_per_player_game * planned_players
    )
    _, minimum_artifact = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
        "evidence_id",
        {
            "authority": {},
            "claim_boundary": _claim_boundary(),
            "contract_version": BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            "coverage": {},
            "descriptive_metric_registry": (
                DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.to_mapping()
            ),
            "player_game_vectors": [{} for _ in range(planned_players)],
            "policy": policy.to_mapping(),
        },
    )
    if (
        planned_games > policy.maximum_target_game_count
        or planned_players > policy.maximum_player_game_count
        or planned_measurements > policy.maximum_measurement_count
        or len(minimum_artifact) > policy.maximum_artifact_bytes
    ):
        raise BoardStructureDescriptiveChunkError(
            "requested V2 chunk exceeds descriptive policy before replay"
        )
    return path


def _derive_board_structure_descriptive_chunk_from_exact_upstream(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureDescriptiveChunkPolicyV1,
    upstream_board_chunk: BoardStructureChunkExposureEvidenceV2,
) -> BoardStructureDescriptiveChunkEvidenceV1:
    """Project one already-derived exact Board V2 child without source replay."""

    if type(policy) is not BoardStructureDescriptiveChunkPolicyV1:
        raise BoardStructureDescriptiveChunkError(
            "descriptive projection requires exact policy"
        )
    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureDescriptiveChunkError(
            "descriptive projection requires exact V2 source plan"
        )
    if type(upstream_board_chunk) is not BoardStructureChunkExposureEvidenceV2:
        raise BoardStructureDescriptiveChunkError(
            "descriptive projection requires exact BoardStructure V2 evidence"
        )
    path = _canonical_manifest_path(manifest_path)
    if (
        upstream_board_chunk.manifest_path != path
        or upstream_board_chunk.source_plan is not source_plan
    ):
        raise BoardStructureDescriptiveChunkError(
            "descriptive projection private authority differs from Board V2 child"
        )
    try:
        vectors = tuple(
            project_board_structure_player_game_descriptive_v1(row)
            for row in upstream_board_chunk.player_games
        )
        authority = _authority_from_upstream_unchecked(upstream_board_chunk)
        coverage = _coverage_from_vectors(upstream_board_chunk, vectors)
        return BoardStructureDescriptiveChunkEvidenceV1(
            policy=policy,
            descriptive_metric_registry=(
                DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1
            ),
            authority=authority,
            player_game_vectors=vectors,
            coverage=coverage,
            manifest_path=path,
            source_plan=source_plan,
            upstream_board_chunk=upstream_board_chunk,
        )
    except BoardStructureDescriptiveChunkError:
        raise
    except DomainValidationError as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive projection from BoardStructure V2 failed"
        ) from exc
    except (AttributeError, KeyError, TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive projection is structurally invalid"
        ) from exc


def _build_board_structure_descriptive_chunk_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    chunk_receipt_v2_id: str,
    policy: BoardStructureDescriptiveChunkPolicyV1,
) -> BoardStructureDescriptiveChunkEvidenceV1:
    path = _preflight_source_request(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_v2_id=chunk_receipt_v2_id,
        policy=policy,
    )
    try:
        upstream = build_board_structure_chunk_exposure_v2_from_file(
            path,
            source_plan=source_plan,
            chunk_receipt_v2_id=chunk_receipt_v2_id,
            policy=board_module.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
    except (DomainValidationError, OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "complete upstream BoardStructure V2 replay failed"
        ) from exc
    return _derive_board_structure_descriptive_chunk_from_exact_upstream(
        path,
        source_plan=source_plan,
        policy=policy,
        upstream_board_chunk=upstream,
    )


def build_board_structure_descriptive_chunk_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    chunk_receipt_v2_id: str,
    policy: BoardStructureDescriptiveChunkPolicyV1 = (
        _DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1
    ),
) -> BoardStructureDescriptiveChunkEvidenceV1:
    """Build one replay-backed descriptive vector artifact for a V2 chunk."""

    return _build_board_structure_descriptive_chunk_from_file(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_v2_id=chunk_receipt_v2_id,
        policy=policy,
    )


def render_board_structure_descriptive_chunk_bytes(
    value: BoardStructureDescriptiveChunkEvidenceV1,
) -> bytes:
    """Fresh-replay and canonically render one descriptive chunk."""

    if type(value) is not BoardStructureDescriptiveChunkEvidenceV1:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk render requires exact typed evidence"
        )
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            "evidence_id",
            content,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk cannot be canonically rendered"
        ) from exc
    if (
        not 1 <= len(raw) <= MAX_ARTIFACT_BYTES
        or len(raw) > value.policy.maximum_artifact_bytes
    ):
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk exceeds its byte cap"
        )
    return raw


def _json_depth_preflight(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk JSON exceeds depth bound"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive chunk bytes are not valid JSON"
                )
    if depth != 0 or in_string:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes are not valid JSON"
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureDescriptiveChunkError(
                f"descriptive chunk JSON duplicates key: {key}"
            )
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk JSON integer exceeds digit bound"
        )
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureDescriptiveChunkError(
        "descriptive chunk JSON floats are unsupported"
    )


def _reject_constant(value: str) -> object:
    raise BoardStructureDescriptiveChunkError(
        f"descriptive chunk JSON constant is unsupported: {value}"
    )


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureDescriptiveChunkError(
            f"{label} has an unsupported schema"
        )
    return value


def _bounded_tree(value: object) -> None:
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is str:
        _text(value, "descriptive chunk text")
        return
    if type(value) is list:
        if len(value) > MAX_MEASUREMENTS:
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk collection exceeds bound"
            )
        for item in value:
            _bounded_tree(item)
        return
    if type(value) is dict:
        if len(value) > 128:
            raise BoardStructureDescriptiveChunkError(
                "descriptive chunk object exceeds bound"
            )
        for key, item in value.items():
            _text(key, "descriptive chunk key", maximum=256)
            _bounded_tree(item)
        return
    raise BoardStructureDescriptiveChunkError(
        "descriptive chunk contains an unsupported primitive"
    )


def _roundtrip_mapping(value: object, mapping: dict[str, object], label: str) -> None:
    try:
        if hasattr(value, "to_mapping"):
            rebuilt = value.to_mapping()  # type: ignore[union-attr]
        else:
            rebuilt = value._mapping()  # type: ignore[union-attr]
    except (DomainValidationError, AttributeError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            f"{label} fails exact DTO validation"
        ) from exc
    if rebuilt != mapping:
        raise BoardStructureDescriptiveChunkError(
            f"{label} is not the canonical DTO mapping"
        )


def _parse_policy(value: object) -> BoardStructureDescriptiveChunkPolicyV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptiveChunkPolicyV1)}
        | {"policy_id"},
        "descriptive chunk policy",
    )
    try:
        policy = BoardStructureDescriptiveChunkPolicyV1(**{
            item.name: mapping[item.name]
            for item in fields(BoardStructureDescriptiveChunkPolicyV1)
        })
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk policy is invalid"
        ) from exc
    _roundtrip_mapping(policy, mapping, "descriptive chunk policy")
    return policy


def _parse_board_authority(value: object) -> BoardStructureChunkAuthorityV2:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureChunkAuthorityV2)}
        | {"authority_id"},
        "upstream BoardStructure chunk authority",
    )
    kwargs = {
        item.name: (
            tuple(mapping[item.name])
            if item.name == "member_source_game_ids"
            and type(mapping[item.name]) is list
            else mapping[item.name]
        )
        for item in fields(BoardStructureChunkAuthorityV2)
    }
    try:
        authority = BoardStructureChunkAuthorityV2(**kwargs)
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "upstream BoardStructure chunk authority is invalid"
        ) from exc
    _roundtrip_mapping(
        authority,
        mapping,
        "upstream BoardStructure chunk authority",
    )
    return authority


def _parse_authority(value: object) -> BoardStructureDescriptiveChunkAuthorityV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptiveChunkAuthorityV1)}
        | {"authority_id"},
        "descriptive chunk authority",
    )
    try:
        authority = BoardStructureDescriptiveChunkAuthorityV1(
            upstream_board_chunk_authority=_parse_board_authority(
                mapping["upstream_board_chunk_authority"]
            ),
            **{
                item.name: mapping[item.name]
                for item in fields(BoardStructureDescriptiveChunkAuthorityV1)
                if item.name != "upstream_board_chunk_authority"
            },
        )
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk authority is invalid"
        ) from exc
    _roundtrip_mapping(authority, mapping, "descriptive chunk authority")
    return authority


def _parse_definition(value: object) -> BoardStructureDescriptiveMetricDefinitionV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptiveMetricDefinitionV1)}
        | {"definition_id"},
        "descriptive metric definition",
    )
    try:
        definition = BoardStructureDescriptiveMetricDefinitionV1(**{
            item.name: mapping[item.name]
            for item in fields(BoardStructureDescriptiveMetricDefinitionV1)
        })
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive metric definition is invalid"
        ) from exc
    _roundtrip_mapping(definition, mapping, "descriptive metric definition")
    return definition


def _parse_registry(value: object) -> BoardStructureDescriptiveMetricRegistryV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptiveMetricRegistryV1)}
        | {"registry_id"},
        "descriptive metric registry",
    )
    definitions = mapping["definitions"]
    if type(definitions) is not list or len(definitions) != 39:
        raise BoardStructureDescriptiveChunkError(
            "descriptive metric registry cardinality is invalid"
        )
    try:
        registry = BoardStructureDescriptiveMetricRegistryV1(
            definitions=tuple(_parse_definition(item) for item in definitions),
            contract_version=mapping["contract_version"],
        )
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive metric registry is invalid"
        ) from exc
    _roundtrip_mapping(registry, mapping, "descriptive metric registry")
    if registry != DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1:
        raise BoardStructureDescriptiveChunkError(
            "descriptive metric registry is not frozen V1"
        )
    return registry


def _parse_measurement(value: object) -> BoardStructureDescriptiveMeasurementV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptiveMeasurementV1)}
        | {"measurement_id"},
        "descriptive measurement",
    )
    try:
        measurement = BoardStructureDescriptiveMeasurementV1(**{
            item.name: mapping[item.name]
            for item in fields(BoardStructureDescriptiveMeasurementV1)
        })
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive measurement is invalid"
        ) from exc
    _roundtrip_mapping(measurement, mapping, "descriptive measurement")
    return measurement


def _parse_vector(value: object) -> BoardStructureDescriptivePlayerGameVectorV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptivePlayerGameVectorV1)}
        | {"vector_id"},
        "descriptive player-game vector",
    )
    measurements = mapping["measurements"]
    if type(measurements) is not list or len(measurements) != 39:
        raise BoardStructureDescriptiveChunkError(
            "descriptive vector measurement cardinality is invalid"
        )
    kwargs: dict[str, object] = {}
    for item in fields(BoardStructureDescriptivePlayerGameVectorV1):
        if item.name == "measurements":
            kwargs[item.name] = tuple(
                _parse_measurement(value) for value in measurements
            )
        elif item.name.endswith("_utc"):
            raw = mapping[item.name]
            if type(raw) is not str:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive vector UTC field is invalid"
                )
            try:
                kwargs[item.name] = parse_utc_text(raw, item.name)
            except DomainValidationError as exc:
                raise BoardStructureDescriptiveChunkError(
                    "descriptive vector UTC field is invalid"
                ) from exc
        else:
            kwargs[item.name] = mapping[item.name]
    try:
        vector = BoardStructureDescriptivePlayerGameVectorV1(**kwargs)
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive player-game vector is invalid"
        ) from exc
    _roundtrip_mapping(vector, mapping, "descriptive player-game vector")
    return vector


def _parse_coverage(value: object) -> BoardStructureDescriptiveChunkCoverageV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureDescriptiveChunkCoverageV1)}
        | {"coverage_id"},
        "descriptive chunk coverage",
    )
    try:
        coverage = BoardStructureDescriptiveChunkCoverageV1(**{
            item.name: mapping[item.name]
            for item in fields(BoardStructureDescriptiveChunkCoverageV1)
        })
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk coverage is invalid"
        ) from exc
    _roundtrip_mapping(coverage, mapping, "descriptive chunk coverage")
    return coverage


def _preflight_root(
    root: dict[str, object],
) -> tuple[BoardStructureDescriptiveChunkPolicyV1, str]:
    if root["contract_version"] != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk root version is unsupported"
        )
    _identifier(
        root["evidence_id"],
        "descriptive chunk evidence ID",
        prefix=BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
    )
    policy = _parse_policy(root["policy"])
    _parse_registry(root["descriptive_metric_registry"])
    authority = _parse_authority(root["authority"])
    vectors_raw = root["player_game_vectors"]
    if (
        type(vectors_raw) is not list
        or not 2 <= len(vectors_raw) <= policy.maximum_player_game_count
    ):
        raise BoardStructureDescriptiveChunkError(
            "serialized descriptive vector count is outside policy"
        )
    vectors = tuple(_parse_vector(item) for item in vectors_raw)
    _validate_vector_sequence(
        vectors,
        authority.upstream_board_chunk_authority.member_source_game_ids,
    )
    coverage = _parse_coverage(root["coverage"])
    expected_coverage = _coverage_from_vector_facts(
        vectors,
        resolved_quarantine_group_count=(
            authority.upstream_board_chunk_authority.resolved_quarantine_group_count
        ),
    )
    if (
        coverage != expected_coverage
        or len(vectors) != coverage.player_game_count
        or len({item.source_game_id for item in vectors})
        != coverage.target_game_count
        or sum(len(item.measurements) for item in vectors)
        != coverage.measurement_count
        or coverage.target_game_count > policy.maximum_target_game_count
        or coverage.measurement_count > policy.maximum_measurement_count
        or coverage.quarantine_vector_count != 0
    ):
        raise BoardStructureDescriptiveChunkError(
            "serialized descriptive counts differ or exceed policy"
        )
    if root["claim_boundary"] != _claim_boundary():
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk claim boundary is invalid"
        )
    content = {key: value for key, value in root.items() if key != "evidence_id"}
    if root["evidence_id"] != semantic_id(
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
        content,
    ):
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk evidence identity is invalid"
        )
    return policy, authority.upstream_board_chunk_authority.chunk_receipt_v2_id


def validate_board_structure_descriptive_chunk_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
    source_plan: CohortSourceChunkPlanV2,
) -> BoardStructureDescriptiveChunkEvidenceV1:
    """Preflight bounded canonical bytes, then replay Board V2 exactly once."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_ARTIFACT_BYTES:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes are missing or excessive"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes must be UTF-8"
        ) from exc
    _json_depth_preflight(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except BoardStructureDescriptiveChunkError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes are not valid bounded JSON"
        ) from None
    root = _exact_mapping(
        payload,
        {
            "authority",
            "claim_boundary",
            "contract_version",
            "coverage",
            "descriptive_metric_registry",
            "evidence_id",
            "policy",
            "player_game_vectors",
        },
        "descriptive chunk root",
    )
    _bounded_tree(root)
    try:
        canonical_preflight = canonical_json(root).encode("utf-8") + b"\n"
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes cannot be canonically encoded"
        ) from exc
    if raw != canonical_preflight:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes are not canonical"
        )
    policy, chunk_receipt_v2_id = _preflight_root(root)
    if len(raw) > policy.maximum_artifact_bytes:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes exceed embedded policy"
        )
    rebuilt = _build_board_structure_descriptive_chunk_from_file(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_v2_id=chunk_receipt_v2_id,
        policy=policy,
    )
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "evidence_id": semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            content,
        ),
        **content,
    }
    if root != expected:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes differ from complete Board V2 replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
        "evidence_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureDescriptiveChunkError(
            "descriptive chunk bytes are not canonical"
        )
    return rebuilt


__all__ = [
    "BoardStructureDescriptiveChunkAuthorityV1",
    "BoardStructureDescriptiveChunkCoverageV1",
    "BoardStructureDescriptiveChunkError",
    "BoardStructureDescriptiveChunkEvidenceV1",
    "BoardStructureDescriptiveChunkPolicyV1",
    "build_board_structure_descriptive_chunk_from_file",
    "render_board_structure_descriptive_chunk_bytes",
    "validate_board_structure_descriptive_chunk_bytes",
]
