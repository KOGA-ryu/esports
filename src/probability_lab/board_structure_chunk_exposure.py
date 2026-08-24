"""Chunk-authorized BoardStructure exposure derived after full source replay.

The original :mod:`board_structure_exposure` V1 API and identities remain
unchanged.  This module adds a separate root that authenticates an original
cohort manifest and complete source-universe plan before it filters to one
exact target-chunk membership.  It never constructs a reduced manifest and
never treats a chunk as temporal reference history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Final

from probability_lab import board_structure_exposure as board_module
from probability_lab import cohort_source_universe as source_module
from probability_lab.board_structure_exposure import (
    BoardStructureCoverage,
    BoardStructureExposurePolicy,
    BoardStructureMetricRegistry,
    DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
    DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
    PlayerGameBoardStructureEvidence,
    SourceBundleProjection,
    SourceLineage,
)
from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    semantic_id,
)
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.cohort import CohortManifest, load_cohort_manifest
from probability_lab.cohort_source_universe import (
    PORTABLE_CHUNK_MEMBERSHIP_VERSION,
    PORTABLE_PARTITION_DECISION_VERSION,
    SOURCE_CHUNK_PLAN_VERSION,
    SOURCE_UNIVERSE_RECEIPT_VERSION,
    TARGET_CHUNK_RECEIPT_VERSION,
    CohortSourceChunkPlan,
    CohortSourceChunkPolicy,
    CohortTargetChunkReceipt,
)
from probability_lab.domain import DomainValidationError
from probability_lab.performance import ValidatedPerformanceGame


BOARD_STRUCTURE_CHUNK_AUTHORITY_VERSION: Final = (
    "chess-board-structure-chunk-authority-v1"
)
CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION: Final = (
    "chess-board-structure-chunk-supporting-source-projection-v1"
)
BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION: Final = (
    "chess-board-structure-chunk-exposure-evidence-v1"
)

MAX_CHUNK_ARTIFACT_BYTES: Final = 32 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024

_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")


class BoardStructureChunkExposureError(DomainValidationError):
    """A chunk authority or derived BoardStructure slice is untrustworthy."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureChunkExposureError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(value.encode("utf-8")) > maximum
    ):
        raise BoardStructureChunkExposureError(f"{label} is not bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureChunkExposureError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureChunkExposureError(f"{label} is malformed")
    return text


def _validated(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureChunkExposureError(f"{label} must be exact {expected.__name__}")
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureChunkExposureError:
        raise
    except DomainValidationError as exc:
        raise BoardStructureChunkExposureError(f"{label} is invalid") from exc
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureChunkExposureError(f"{label} is structurally invalid") from exc
    return value


def _ordered_ids(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str,
) -> tuple[str, ...]:
    if type(value) is not tuple or not 1 <= len(value) <= maximum:
        raise BoardStructureChunkExposureError(f"{label} count is outside bound")
    output = tuple(_identifier(item, f"{label} item", prefix=prefix) for item in value)
    if len(set(output)) != len(output):
        raise BoardStructureChunkExposureError(f"{label} must be unique")
    return output


@dataclass(frozen=True, slots=True)
class BoardStructureChunkAuthority:
    source_chunk_plan_id: str
    source_universe_id: str
    partition_decision_id: str
    portable_membership_id: str
    chunk_receipt_id: str
    chunk_index: int
    member_source_game_ids: tuple[str, ...]
    reference_history_universe_id: str
    chunk_membership_may_define_reference_history: bool
    full_source_universe_validated_before_filter: bool
    target_filter_stage: str
    contract_version: str = BOARD_STRUCTURE_CHUNK_AUTHORITY_VERSION

    def __post_init__(self) -> None:
        for value, label, prefix in (
            (self.source_chunk_plan_id, "source chunk plan ID", SOURCE_CHUNK_PLAN_VERSION),
            (self.source_universe_id, "source universe ID", SOURCE_UNIVERSE_RECEIPT_VERSION),
            (self.partition_decision_id, "partition decision ID", PORTABLE_PARTITION_DECISION_VERSION),
            (self.portable_membership_id, "portable membership ID", PORTABLE_CHUNK_MEMBERSHIP_VERSION),
            (self.chunk_receipt_id, "chunk receipt ID", TARGET_CHUNK_RECEIPT_VERSION),
            (self.reference_history_universe_id, "reference history universe ID", SOURCE_UNIVERSE_RECEIPT_VERSION),
        ):
            _identifier(value, label, prefix=prefix)
        _integer(
            self.chunk_index,
            "chunk index",
            minimum=0,
            maximum=source_module.MAX_CHUNKS - 1,
        )
        member_ids = _ordered_ids(
            self.member_source_game_ids,
            "chunk authority members",
            maximum=board_module.MAX_UNIQUE_GAMES,
            prefix="chesscom-game-v1",
        )
        expected_membership_id = semantic_id(
            PORTABLE_CHUNK_MEMBERSHIP_VERSION,
            {
                "chunk_index": self.chunk_index,
                "member_source_game_ids": list(member_ids),
                "partition_decision_id": self.partition_decision_id,
            },
        )
        if self.portable_membership_id != expected_membership_id:
            raise BoardStructureChunkExposureError(
                "chunk authority portable membership identity is invalid"
            )
        if self.reference_history_universe_id != self.source_universe_id:
            raise BoardStructureChunkExposureError(
                "chunk reference history must bind the full source universe"
            )
        if (
            type(self.chunk_membership_may_define_reference_history) is not bool
            or self.chunk_membership_may_define_reference_history
            or type(self.full_source_universe_validated_before_filter) is not bool
            or not self.full_source_universe_validated_before_filter
        ):
            raise BoardStructureChunkExposureError(
                "chunk authority does not preserve full-universe validation"
            )
        if (
            type(self.target_filter_stage) is not str
            or self.target_filter_stage
            != "after-complete-plan-and-source-replay-validation-v1"
        ):
            raise BoardStructureChunkExposureError("chunk target filter stage is unsupported")
        if (
            type(self.contract_version) is not str
            or self.contract_version != BOARD_STRUCTURE_CHUNK_AUTHORITY_VERSION
        ):
            raise BoardStructureChunkExposureError("chunk authority version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "chunk_index": self.chunk_index,
            "chunk_membership_may_define_reference_history": self.chunk_membership_may_define_reference_history,
            "chunk_receipt_id": self.chunk_receipt_id,
            "contract_version": self.contract_version,
            "full_source_universe_validated_before_filter": self.full_source_universe_validated_before_filter,
            "member_source_game_ids": list(self.member_source_game_ids),
            "partition_decision_id": self.partition_decision_id,
            "portable_membership_id": self.portable_membership_id,
            "reference_history_universe_id": self.reference_history_universe_id,
            "source_chunk_plan_id": self.source_chunk_plan_id,
            "source_universe_id": self.source_universe_id,
            "target_filter_stage": self.target_filter_stage,
        }

    @property
    def authority_id(self) -> str:
        self.__post_init__()
        return semantic_id(BOARD_STRUCTURE_CHUNK_AUTHORITY_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"authority_id": self.authority_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class ChunkSupportingSourceProjection:
    source_universe_id: str
    cohort_key: str
    manifest_tracked_player_ids: tuple[str, ...]
    supporting_bundles: tuple[SourceBundleProjection, ...]
    contract_version: str = CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.source_universe_id,
            "supporting projection source universe",
            prefix=SOURCE_UNIVERSE_RECEIPT_VERSION,
        )
        _text(self.cohort_key, "supporting projection cohort key", maximum=128)
        if type(self.manifest_tracked_player_ids) is not tuple or not self.manifest_tracked_player_ids:
            raise BoardStructureChunkExposureError("supporting projection requires tracked players")
        for player_id in self.manifest_tracked_player_ids:
            _identifier(player_id, "manifest tracked player")
        if self.manifest_tracked_player_ids != tuple(sorted(set(self.manifest_tracked_player_ids))):
            raise BoardStructureChunkExposureError("manifest tracked players are not canonical")
        if (
            type(self.supporting_bundles) is not tuple
            or not 1 <= len(self.supporting_bundles) <= board_module.MAX_SOURCE_BUNDLES
        ):
            raise BoardStructureChunkExposureError("supporting bundle count is outside bound")
        for bundle in self.supporting_bundles:
            _validated(bundle, SourceBundleProjection, "supporting source bundle")
        expected = tuple(
            sorted(
                self.supporting_bundles,
                key=lambda item: (
                    item.cohort_player_id,
                    item.source_year,
                    item.source_month,
                    item.source_bundle_id,
                ),
            )
        )
        if (
            self.supporting_bundles != expected
            or len({item.bundle_projection_id for item in self.supporting_bundles})
            != len(self.supporting_bundles)
            or not {item.cohort_player_id for item in self.supporting_bundles}
            <= set(self.manifest_tracked_player_ids)
        ):
            raise BoardStructureChunkExposureError(
                "supporting source bundles are not canonical or manifest-bound"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version != CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION
        ):
            raise BoardStructureChunkExposureError(
                "chunk supporting source projection version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "manifest_tracked_player_ids": list(self.manifest_tracked_player_ids),
            "source_universe_id": self.source_universe_id,
            "supporting_bundles": [item._mapping() for item in self.supporting_bundles],
        }

    @property
    def bundles(self) -> tuple[SourceBundleProjection, ...]:
        """Compatibility view for the existing exact coverage constructor."""

        return self.supporting_bundles

    @property
    def projection_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"projection_id": self.projection_id, **self._content_mapping()}


def _claim_boundary(
    policy: BoardStructureExposurePolicy,
) -> dict[str, object]:
    boundary = board_module._claim_boundary(policy)
    boundary.update({
        "artifact_kind": "authenticated-chunk-authorized-engine-free-player-game-board-structure-exposure",
        "chunk_membership_defines_temporal_reference_history": False,
        "coefficients_fitted": False,
        "database_writes": 0,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "embedded_coverage_scope": "selected-target-chunk-only-v1",
        "full_manifest_and_source_universe_validated_before_filter": True,
        "full_universe_exclusions_remain_in_source_plan": True,
        "full_manifest_board_structure_v1_identity_changed": False,
        "game_outcomes_or_postgame_ratings_projected": False,
        "holdout_consumed": False,
        "matchup_scores_or_probabilities_emitted": False,
        "network_requests": 0,
        "no_reduced_or_synthetic_manifest_constructed": True,
        "provided_source_plan_private_manifest_path_used_as_authority": False,
        "source_chunk_plan_is_execution_authority_not_temporal_history": True,
        "style_quality_intent_or_causality_claimed": False,
    })
    return boundary


@dataclass(frozen=True, slots=True)
class BoardStructureChunkExposureEvidence:
    policy: BoardStructureExposurePolicy
    metric_registry: BoardStructureMetricRegistry
    chunk_authority: BoardStructureChunkAuthority
    supporting_source_projection: ChunkSupportingSourceProjection
    player_games: tuple[PlayerGameBoardStructureEvidence, ...]
    coverage: BoardStructureCoverage
    manifest_path: Path = field(repr=False, compare=False)
    source_plan: CohortSourceChunkPlan = field(repr=False, compare=False)
    contract_version: str = BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION

    def __post_init__(self) -> None:
        _validated(self.policy, BoardStructureExposurePolicy, "board-structure policy")
        _validated(self.metric_registry, BoardStructureMetricRegistry, "metric registry")
        if self.policy.metric_registry_id != self.metric_registry.registry_id:
            raise BoardStructureChunkExposureError("policy and metric registry differ")
        _validated(self.chunk_authority, BoardStructureChunkAuthority, "chunk authority")
        _validated(
            self.supporting_source_projection,
            ChunkSupportingSourceProjection,
            "supporting source projection",
        )
        if (
            self.supporting_source_projection.source_universe_id
            != self.chunk_authority.source_universe_id
        ):
            raise BoardStructureChunkExposureError(
                "source projection and chunk authority differ"
            )
        if (
            not isinstance(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
            or self.manifest_path != self.manifest_path.resolve(strict=False)
        ):
            raise BoardStructureChunkExposureError("manifest path must be canonical absolute")
        if type(self.source_plan) is not CohortSourceChunkPlan:
            raise BoardStructureChunkExposureError("source plan must be exact typed plan")
        if (
            type(self.player_games) is not tuple
            or not 2 <= len(self.player_games) <= board_module.MAX_PLAYER_GAMES
        ):
            raise BoardStructureChunkExposureError("chunk player-game count is outside bound")
        for player_game in self.player_games:
            _validated(
                player_game,
                PlayerGameBoardStructureEvidence,
                "chunk player-game",
            )
        expected = tuple(
            sorted(
                self.player_games,
                key=lambda item: (
                    item.event_start_utc,
                    item.source_game_id,
                    item.player_color,
                ),
            )
        )
        if (
            self.player_games != expected
            or len({(item.source_game_id, item.player_color) for item in self.player_games})
            != len(self.player_games)
        ):
            raise BoardStructureChunkExposureError(
                "chunk player-games are not canonical and unique"
            )
        by_game: dict[str, list[PlayerGameBoardStructureEvidence]] = {}
        for player_game in self.player_games:
            by_game.setdefault(player_game.source_game_id, []).append(player_game)
        if tuple(by_game) != self.chunk_authority.member_source_game_ids:
            raise BoardStructureChunkExposureError(
                "derived game membership differs from chunk authority"
            )
        tracked = set(self.supporting_source_projection.manifest_tracked_player_ids)
        bundles = {
            item.bundle_projection_id: item
            for item in self.supporting_source_projection.supporting_bundles
        }
        used_bundle_projection_ids: set[str] = set()
        source_game_lineage_count = 0
        for source_game_id, rows in by_game.items():
            if len(rows) != 2 or tuple(item.player_color for item in rows) != ("black", "white"):
                raise BoardStructureChunkExposureError(
                    "every chunk target requires reciprocal player-game rows"
                )
            black, white = rows
            if (
                black.player_id != white.opponent_id
                or white.player_id != black.opponent_id
                or black.source_lineages != white.source_lineages
                or black.player_manifest_tracked != (black.player_id in tracked)
                or black.opponent_manifest_tracked != (black.opponent_id in tracked)
                or white.player_manifest_tracked != (white.player_id in tracked)
                or white.opponent_manifest_tracked != (white.opponent_id in tracked)
            ):
                raise BoardStructureChunkExposureError(
                    f"reciprocal or manifest-tracking facts disagree for {source_game_id}"
                )
            source_game_lineage_count += len(black.source_lineages)
            for lineage in black.source_lineages:
                bundle = bundles.get(lineage.bundle_projection_id)
                if (
                    bundle is None
                    or bundle.cohort_player_id != lineage.cohort_player_id
                    or bundle.json_acquisition_id != lineage.json_acquisition_id
                    or bundle.pgn_acquisition_id != lineage.pgn_acquisition_id
                ):
                    raise BoardStructureChunkExposureError(
                        "chunk lineage differs from supporting bundle projection"
                    )
                used_bundle_projection_ids.add(lineage.bundle_projection_id)
        if used_bundle_projection_ids != set(bundles):
            raise BoardStructureChunkExposureError(
                "embedded chunk lineage bundle union is not exact"
            )
        _validated(self.coverage, BoardStructureCoverage, "chunk coverage")
        if (
            self.coverage.admitted_game_count != len(by_game)
            or self.coverage.player_game_count != len(self.player_games)
            or self.coverage.source_bundle_count
            != len(self.supporting_source_projection.supporting_bundles)
            or self.coverage.source_unique_game_count != len(by_game)
            or self.coverage.source_replayable_game_count != len(by_game)
            or self.coverage.source_adapter_exclusion_count != 0
            or self.coverage.population_excluded_game_count != 0
            or self.coverage.source_game_lineage_count
            != source_game_lineage_count
        ):
            raise BoardStructureChunkExposureError(
                "chunk coverage differs from exact target content"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version != BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION
        ):
            raise BoardStructureChunkExposureError(
                "board-structure chunk evidence version is unsupported"
            )
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
            "evidence_id",
            self._unchecked_content_mapping(),
        )
        if len(raw) > MAX_CHUNK_ARTIFACT_BYTES:
            raise BoardStructureChunkExposureError(
                "board-structure chunk artifact exceeds final 32 MiB byte cap"
            )

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "chunk_authority": self.chunk_authority._mapping(),
            "claim_boundary": _claim_boundary(self.policy),
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "metric_registry": self.metric_registry.to_mapping(),
            "player_games": [item._mapping() for item in self.player_games],
            "policy": self.policy.to_mapping(),
            "supporting_source_projection": self.supporting_source_projection._mapping(),
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_board_structure_chunk_exposure_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_id=self.chunk_authority.chunk_receipt_id,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_bytes = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
                "evidence_id",
                current,
            )
            _, rebuilt_bytes = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
                "evidence_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_bytes != rebuilt_bytes:
                raise BoardStructureChunkExposureError(
                    "chunk evidence differs from complete plan/source replay"
                )
            return current
        except BoardStructureChunkExposureError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise BoardStructureChunkExposureError(
                "board-structure chunk evidence is structurally invalid"
            ) from exc

    @property
    def evidence_id(self) -> str:
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "evidence_id": semantic_id(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
                content,
            ),
            **content,
        }


def _compatible_policies(
    source_policy: CohortSourceChunkPolicy,
    board_policy: BoardStructureExposurePolicy,
) -> None:
    if (
        source_policy.population_rules != board_policy.rules
        or source_policy.population_rated_required != board_policy.rated_required
        or source_policy.population_time_class != board_policy.time_class
        or source_policy.population_time_control != board_policy.time_control
        or source_policy.max_chunk_bundles != board_policy.maximum_source_bundles
        or source_policy.max_chunk_lineages != board_policy.maximum_game_lineages
        or source_policy.max_chunk_games > board_policy.maximum_unique_games
        or source_policy.max_chunk_plies != board_policy.maximum_plies
        or source_policy.max_chunk_positions != board_policy.maximum_positions
        or source_policy.max_chunk_estimated_canonical_bytes
        != board_policy.maximum_artifact_bytes
    ):
        raise BoardStructureChunkExposureError(
            "source chunk policy is incompatible with BoardStructure V1"
        )


def _bundle_projection(
    bundle: source_module.CohortSourceBundleReceipt,
) -> SourceBundleProjection:
    return SourceBundleProjection(
        cohort_player_id=bundle.cohort_player_id,
        source_year=bundle.year,
        source_month=bundle.month,
        source_bundle_id=bundle.source_bundle_id,
        json_acquisition_id=bundle.json_acquisition_id,
        pgn_acquisition_id=bundle.pgn_acquisition_id,
        json_content_sha256=bundle.json_content_sha256,
        pgn_content_sha256=bundle.pgn_content_sha256,
        json_retrieved_at_utc=bundle.json_retrieved_at_utc,
        pgn_retrieved_at_utc=bundle.pgn_retrieved_at_utc,
        source_contract_id=bundle.source_contract_id,
        json_parser_version=bundle.json_parser_version,
        pgn_parser_version=bundle.pgn_parser_version,
        trust_contract_version=bundle.trust_contract_version,
        assessor_version=bundle.assessor_version,
        source_classifier_version=bundle.source_classifier_version,
        source_replay_strategy=bundle.source_replay_strategy,
        source_scope=bundle.source_scope,
        admitted_standard_game_count=bundle.admitted_standard_game_lineage_count,
        adapter_exclusion_count=bundle.adapter_excluded_game_lineage_count,
        quarantined_source_game_count=bundle.quarantined_source_game_count,
    )


def _fresh_plan_and_replay(
    manifest_path: Path,
    source_plan: CohortSourceChunkPlan,
) -> tuple[
    CohortManifest,
    CohortSourceChunkPlan,
    tuple[ValidatedPerformanceGame, ...],
]:
    if type(source_plan) is not CohortSourceChunkPlan:
        raise BoardStructureChunkExposureError("source_plan must be exact typed plan")
    try:
        source_plan.__post_init__()
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureChunkExposureError("source plan is structurally invalid") from exc
    try:
        manifest = load_cohort_manifest(manifest_path)
        universe, replayable_games = source_module._load_source_universe_with_replay(
            manifest,
            policy=source_plan.policy,
        )
        partition_decision, chunks = source_module._partition_source_universe(
            universe,
            policy=source_plan.policy,
        )
        rebuilt = source_module.BoardStructureSourceChunkPlan(
            policy=source_plan.policy,
            source_universe=universe,
            partition_decision=partition_decision,
            chunks=chunks,
            manifest_path=manifest_path,
        )
    except (DomainValidationError, OSError) as exc:
        raise BoardStructureChunkExposureError(
            "complete source plan and manifest replay failed"
        ) from exc
    try:
        _, supplied_bytes = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_VERSION,
            "plan_id",
            source_plan._unchecked_content_mapping(),
        )
        _, rebuilt_bytes = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_VERSION,
            "plan_id",
            rebuilt._unchecked_content_mapping(),
        )
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureChunkExposureError(
            "provided source plan cannot be canonically compared"
        ) from exc
    if supplied_bytes != rebuilt_bytes:
        raise BoardStructureChunkExposureError(
            "provided source plan is foreign, stale, forged, or incomplete"
        )
    return manifest, rebuilt, replayable_games


def _select_chunk(
    plan: CohortSourceChunkPlan,
    chunk_receipt_id: str,
) -> CohortTargetChunkReceipt:
    _identifier(
        chunk_receipt_id,
        "requested chunk receipt ID",
        prefix=TARGET_CHUNK_RECEIPT_VERSION,
    )
    matches = tuple(
        item for item in plan.chunks if item.chunk_receipt_id == chunk_receipt_id
    )
    if len(matches) != 1:
        raise BoardStructureChunkExposureError(
            "chunk receipt does not resolve exactly once in validated source plan"
        )
    return matches[0]


def _build_board_structure_chunk_exposure_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlan,
    chunk_receipt_id: str,
    policy: BoardStructureExposurePolicy,
) -> BoardStructureChunkExposureEvidence:
    if type(policy) is not BoardStructureExposurePolicy:
        raise BoardStructureChunkExposureError(
            "chunk builder requires exact BoardStructure policy"
        )
    try:
        policy.__post_init__()
    except DomainValidationError as exc:
        raise BoardStructureChunkExposureError("BoardStructure policy is invalid") from exc
    if (
        not isinstance(manifest_path, Path)
        or not manifest_path.is_absolute()
        or manifest_path != manifest_path.resolve(strict=False)
    ):
        raise BoardStructureChunkExposureError("manifest path must be canonical absolute")
    _identifier(
        chunk_receipt_id,
        "requested chunk receipt ID",
        prefix=TARGET_CHUNK_RECEIPT_VERSION,
    )
    _manifest, rebuilt_plan, replayed_games = _fresh_plan_and_replay(
        manifest_path,
        source_plan,
    )
    _compatible_policies(rebuilt_plan.policy, policy)
    chunk = _select_chunk(rebuilt_plan, chunk_receipt_id)
    plan_id = semantic_id(
        SOURCE_CHUNK_PLAN_VERSION,
        rebuilt_plan._unchecked_content_mapping(),
    )
    authority = BoardStructureChunkAuthority(
        source_chunk_plan_id=plan_id,
        source_universe_id=rebuilt_plan.source_universe.source_universe_id,
        partition_decision_id=rebuilt_plan.partition_decision.partition_decision_id,
        portable_membership_id=chunk.portable_membership_id,
        chunk_receipt_id=chunk.chunk_receipt_id,
        chunk_index=chunk.chunk_index,
        member_source_game_ids=chunk.member_source_game_ids,
        reference_history_universe_id=chunk.reference_history_universe_id,
        chunk_membership_may_define_reference_history=(
            chunk.chunk_membership_may_define_reference_history
        ),
        full_source_universe_validated_before_filter=True,
        target_filter_stage="after-complete-plan-and-source-replay-validation-v1",
    )
    universe = rebuilt_plan.source_universe
    game_receipts = {item.source_game_id: item for item in universe.games}
    raw_games = {item.source_game_id: item for item in replayed_games}
    lineage_receipts = {
        item.lineage_receipt_id: item for item in universe.lineages
    }
    bundle_receipts = {
        item.bundle_receipt_id: item for item in universe.bundles
    }
    supporting_bundle_receipt_ids = set(chunk.supporting_bundle_receipt_ids)
    source_bundles = tuple(
        _bundle_projection(item)
        for item in universe.bundles
        if item.bundle_receipt_id in supporting_bundle_receipt_ids
    )
    if len(source_bundles) != len(supporting_bundle_receipt_ids):
        raise BoardStructureChunkExposureError(
            "chunk supporting bundles differ from full source universe"
        )
    supporting_projection = ChunkSupportingSourceProjection(
        source_universe_id=universe.source_universe_id,
        cohort_key=universe.cohort_key,
        manifest_tracked_player_ids=universe.tracked_player_ids,
        supporting_bundles=source_bundles,
    )
    board_bundle_by_generic_id = {
        generic.bundle_receipt_id: projected
        for generic, projected in (
            (bundle_receipts[item], _bundle_projection(bundle_receipts[item]))
            for item in supporting_bundle_receipt_ids
        )
    }
    replay_groups: list[board_module._ReplayGameGroup] = []
    total_lineages = 0
    used_supporting_bundle_receipt_ids: set[str] = set()
    for source_game_id in chunk.member_source_game_ids:
        game_receipt = game_receipts.get(source_game_id)
        raw_game = raw_games.get(source_game_id)
        if (
            game_receipt is None
            or raw_game is None
            or game_receipt.board_structure_population_status != "admitted"
            or game_receipt.source_replay_status != "replayable"
        ):
            raise BoardStructureChunkExposureError(
                "chunk target is absent or non-admitted after full replay"
            )
        neutral = board_module._source_neutral_mapping(raw_game)
        if source_module._hash_mapping(neutral) != game_receipt.source_facts_sha256:
            raise BoardStructureChunkExposureError(
                "chunk target source-neutral facts differ from universe receipt"
            )
        neutral_id = semantic_id(board_module.SOURCE_NEUTRAL_FACTS_VERSION, neutral)
        board_lineages: list[SourceLineage] = []
        for lineage_id in game_receipt.lineage_receipt_ids:
            lineage = lineage_receipts.get(lineage_id)
            if lineage is None or lineage.source_replay_status != "replayable":
                raise BoardStructureChunkExposureError(
                    "chunk target lineage is absent or non-replayable"
                )
            projected_bundle = board_bundle_by_generic_id.get(
                lineage.bundle_receipt_id
            )
            if projected_bundle is None:
                raise BoardStructureChunkExposureError(
                    "chunk target lineage lacks supporting bundle"
                )
            used_supporting_bundle_receipt_ids.add(lineage.bundle_receipt_id)
            board_lineages.append(
                SourceLineage(
                    cohort_player_id=lineage.cohort_player_id,
                    bundle_projection_id=projected_bundle.bundle_projection_id,
                    source_game_id=source_game_id,
                    source_neutral_facts_id=neutral_id,
                    json_acquisition_id=lineage.json_acquisition_id,
                    pgn_acquisition_id=lineage.pgn_acquisition_id,
                    json_retrieved_at_utc=lineage.json_retrieved_at_utc,
                    pgn_retrieved_at_utc=lineage.pgn_retrieved_at_utc,
                    game_end_utc=lineage.game_end_utc,
                    source_available_at_utc=lineage.source_available_at_utc,
                )
            )
        lineages = tuple(sorted(board_lineages, key=lambda item: item.lineage_id))
        total_lineages += len(lineages)
        replay_groups.append(
            board_module._ReplayGameGroup(
                game=raw_game,
                source_neutral_mapping=neutral,
                integrity_mapping=board_module._source_integrity_mapping(raw_game),
                source_neutral_facts_id=neutral_id,
                lineages=lineages,
            )
        )
    if total_lineages != chunk.lineage_count:
        raise BoardStructureChunkExposureError(
            "chunk target lineage total differs from validated receipt"
        )
    if used_supporting_bundle_receipt_ids != supporting_bundle_receipt_ids:
        raise BoardStructureChunkExposureError(
            "chunk target lineage bundle union differs from validated receipt"
        )
    groups = tuple(replay_groups)
    tracked_players = set(universe.tracked_player_ids)
    player_games: list[PlayerGameBoardStructureEvidence] = []
    for group in groups:
        if board_module._population_exclusion(group.game, policy) is not None:
            raise BoardStructureChunkExposureError(
                "validated chunk contains a non-target population game"
            )
        try:
            positions = replay_uci_positions(
                group.game.uci_game.moves,
                match_id=group.game.source_game_id,
            )
        except DomainValidationError as exc:
            raise BoardStructureChunkExposureError(
                "chunk target legal UCI replay failed"
            ) from exc
        for color in ("black", "white"):
            player_games.append(
                board_module._derive_player_game(
                    group,
                    positions,
                    color=color,
                    tracked_players=tracked_players,
                    policy=policy,
                )
            )
    output = tuple(
        sorted(
            player_games,
            key=lambda item: (
                item.event_start_utc,
                item.source_game_id,
                item.player_color,
            ),
        )
    )
    exclusion_counts = {reason: 0 for reason in board_module._EXCLUSION_REASONS}
    coverage = board_module._coverage(
        supporting_projection,  # type: ignore[arg-type]
        groups,
        source_adapter_exclusion_count=0,
        source_game_lineage_count=total_lineages,
        admitted_groups=groups,
        player_games=output,
        exclusion_counts=exclusion_counts,
    )
    return BoardStructureChunkExposureEvidence(
        policy=policy,
        metric_registry=DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
        chunk_authority=authority,
        supporting_source_projection=supporting_projection,
        player_games=output,
        coverage=coverage,
        manifest_path=manifest_path,
        source_plan=source_plan,
    )


def build_board_structure_chunk_exposure_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlan,
    chunk_receipt_id: str,
    policy: BoardStructureExposurePolicy = DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
) -> BoardStructureChunkExposureEvidence:
    """Derive one exact target chunk only after full plan/source validation."""

    return _build_board_structure_chunk_exposure_from_file(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_id=chunk_receipt_id,
        policy=policy,
    )


def render_board_structure_chunk_exposure_bytes(
    value: BoardStructureChunkExposureEvidence,
) -> bytes:
    """Fresh-replay and canonically render one chunk-authorized root."""

    if type(value) is not BoardStructureChunkExposureEvidence:
        raise BoardStructureChunkExposureError(
            "chunk render requires exact typed evidence"
        )
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
            "evidence_id",
            content,
        )
    except (TypeError, ValueError) as exc:
        raise BoardStructureChunkExposureError(
            "chunk evidence cannot be canonically rendered"
        ) from exc
    if not 1 <= len(raw) <= MAX_CHUNK_ARTIFACT_BYTES:
        raise BoardStructureChunkExposureError(
            "chunk artifact exceeds final 32 MiB byte cap"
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
                raise BoardStructureChunkExposureError(
                    "chunk evidence JSON exceeds depth bound"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureChunkExposureError(
                    "chunk evidence bytes are not valid JSON"
                )
    if depth != 0 or in_string:
        raise BoardStructureChunkExposureError(
            "chunk evidence bytes are not valid JSON"
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureChunkExposureError(
                f"chunk evidence JSON duplicates key: {key}"
            )
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise BoardStructureChunkExposureError(
            "chunk evidence JSON integer exceeds digit bound"
        )
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureChunkExposureError(
        "chunk evidence JSON floats are unsupported"
    )


def _reject_constant(value: str) -> object:
    raise BoardStructureChunkExposureError(
        f"chunk evidence JSON constant is unsupported: {value}"
    )


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureChunkExposureError(f"{label} has an unsupported schema")
    return value


def validate_board_structure_chunk_exposure_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
    source_plan: CohortSourceChunkPlan,
) -> BoardStructureChunkExposureEvidence:
    """Validate bytes through the original manifest and complete source plan."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_CHUNK_ARTIFACT_BYTES:
        raise BoardStructureChunkExposureError(
            "chunk evidence bytes are missing or excessive"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureChunkExposureError(
            "chunk evidence bytes must be UTF-8"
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
    except BoardStructureChunkExposureError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureChunkExposureError(
            "chunk evidence bytes are not valid bounded JSON"
        ) from None
    root = _exact_mapping(
        payload,
        {
            "chunk_authority",
            "claim_boundary",
            "contract_version",
            "coverage",
            "evidence_id",
            "metric_registry",
            "player_games",
            "policy",
            "supporting_source_projection",
        },
        "board-structure chunk root",
    )
    if (
        type(root["contract_version"]) is not str
        or root["contract_version"] != BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION
    ):
        raise BoardStructureChunkExposureError(
            "chunk evidence root version is unsupported"
        )
    _identifier(
        root["evidence_id"],
        "chunk evidence ID",
        prefix=BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
    )
    try:
        serialized_policy = board_module._parse_policy(root["policy"])
    except DomainValidationError as exc:
        raise BoardStructureChunkExposureError(
            "chunk evidence policy is invalid"
        ) from exc
    if root["claim_boundary"] != _claim_boundary(serialized_policy):
        raise BoardStructureChunkExposureError(
            "chunk evidence claim boundary is invalid"
        )
    if root["metric_registry"] != DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.to_mapping():
        raise BoardStructureChunkExposureError(
            "chunk evidence metric registry is unsupported"
        )
    authority = root["chunk_authority"]
    if type(authority) is not dict:
        raise BoardStructureChunkExposureError("chunk authority must be an object")
    chunk_receipt_id = authority.get("chunk_receipt_id")
    _identifier(
        chunk_receipt_id,
        "chunk authority receipt ID",
        prefix=TARGET_CHUNK_RECEIPT_VERSION,
    )
    if (
        type(root["coverage"]) is not dict
        or type(root["metric_registry"]) is not dict
        or type(root["policy"]) is not dict
        or type(root["supporting_source_projection"]) is not dict
        or not isinstance(root["player_games"], list)
        or not 2 <= len(root["player_games"]) <= board_module.MAX_PLAYER_GAMES
    ):
        raise BoardStructureChunkExposureError(
            "chunk evidence nested roots are not bounded objects"
        )
    content_without_id = {
        key: value for key, value in root.items() if key != "evidence_id"
    }
    if root["evidence_id"] != semantic_id(
        BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
        content_without_id,
    ):
        raise BoardStructureChunkExposureError(
            "chunk evidence identity is invalid"
        )
    rebuilt = _build_board_structure_chunk_exposure_from_file(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_id=chunk_receipt_id,
        policy=serialized_policy,
    )
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "evidence_id": semantic_id(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
            content,
        ),
        **content,
    }
    if root != expected:
        raise BoardStructureChunkExposureError(
            "chunk evidence bytes differ from complete plan/source replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION,
        "evidence_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureChunkExposureError(
            "chunk evidence bytes are not canonical"
        )
    return rebuilt


__all__ = [
    "BOARD_STRUCTURE_CHUNK_AUTHORITY_VERSION",
    "BOARD_STRUCTURE_CHUNK_EXPOSURE_VERSION",
    "BoardStructureChunkAuthority",
    "BoardStructureChunkExposureError",
    "BoardStructureChunkExposureEvidence",
    "CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION",
    "ChunkSupportingSourceProjection",
    "build_board_structure_chunk_exposure_from_file",
    "render_board_structure_chunk_exposure_bytes",
    "validate_board_structure_chunk_exposure_bytes",
]
