"""Four-way-source-authorized BoardStructure evidence for one target chunk.

This module keeps the V1 mechanical measurement vocabulary unchanged.  It
first reconstructs the complete V2 standard/quarantine source plan and its
standard replay representatives under one freshness fence, compares the
caller-supplied plan, resolves one outer V2 chunk, and only then performs legal
board replay for that chunk's standard target games.  Clockless quarantine
exclusions are source-accounting evidence only: they are never games, history,
lineages, resources, or BoardStructure rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Final

from probability_lab import board_structure_chunk_exposure as chunk_v1_module
from probability_lab import board_structure_exposure as board_module
from probability_lab import cohort_source_universe as standard_source_module
from probability_lab import cohort_source_universe_v2 as source_v2_module
from probability_lab.board_structure_chunk_exposure import (
    ChunkSupportingSourceProjection,
)
from probability_lab.board_structure_exposure import (
    BoardStructureCoverage,
    BoardStructureExposurePolicy,
    BoardStructureMetricRegistry,
    DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
    DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
    PlayerGameBoardStructureEvidence,
    SourceLineage,
)
from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.chess_classification import replay_uci_positions
from probability_lab.cohort_source_universe import (
    PORTABLE_CHUNK_MEMBERSHIP_VERSION,
    PORTABLE_PARTITION_DECISION_VERSION,
    SOURCE_UNIVERSE_RECEIPT_VERSION,
    TARGET_CHUNK_RECEIPT_VERSION,
)
from probability_lab.cohort_source_universe_v2 import (
    PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION,
    SOURCE_CHUNK_PLAN_V2_VERSION,
    SOURCE_UNIVERSE_RECEIPT_V2_VERSION,
    TARGET_CHUNK_RECEIPT_V2_VERSION,
    CohortSourceChunkPlanV2,
    CohortTargetChunkReceiptV2,
)
from probability_lab.domain import DomainValidationError, parse_utc_text
from probability_lab.performance import ValidatedPerformanceGame


BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION: Final = (
    "chess-board-structure-chunk-authority-v2"
)
BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION: Final = (
    "chess-board-structure-chunk-exposure-evidence-v2"
)

MAX_CHUNK_ARTIFACT_BYTES_V2: Final = 32 * 1024 * 1024
MAX_JSON_DEPTH_V2: Final = 32
MAX_JSON_INTEGER_DIGITS_V2: Final = 19
MAX_TEXT_BYTES_V2: Final = 1_024

_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")
_TARGET_FILTER_STAGE: Final = (
    "after-complete-v2-plan-and-dual-source-replay-validation-v2"
)


class BoardStructureChunkExposureV2Error(DomainValidationError):
    """A V2 chunk authority or its mechanical evidence is untrustworthy."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureChunkExposureV2Error(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES_V2) -> str:
    if type(value) is not str:
        raise BoardStructureChunkExposureV2Error(
            f"{label} is not bounded canonical text"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BoardStructureChunkExposureV2Error(
            f"{label} is not bounded canonical text"
        ) from exc
    if (
        not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(encoded) > maximum
    ):
        raise BoardStructureChunkExposureV2Error(
            f"{label} is not bounded canonical text"
        )
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureChunkExposureV2Error(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureChunkExposureV2Error(f"{label} is malformed")
    return text


def _validated(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureChunkExposureV2Error(
            f"{label} must be exact {expected.__name__}"
        )
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureChunkExposureV2Error:
        raise
    except DomainValidationError as exc:
        raise BoardStructureChunkExposureV2Error(f"{label} is invalid") from exc
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise BoardStructureChunkExposureV2Error(
            f"{label} is structurally invalid"
        ) from exc
    return value


def _ordered_ids(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str,
) -> tuple[str, ...]:
    if type(value) is not tuple or not 1 <= len(value) <= maximum:
        raise BoardStructureChunkExposureV2Error(f"{label} count is outside bound")
    output = tuple(_identifier(item, f"{label} item", prefix=prefix) for item in value)
    if len(set(output)) != len(output):
        raise BoardStructureChunkExposureV2Error(f"{label} must be unique")
    return output


@dataclass(frozen=True, slots=True)
class BoardStructureChunkAuthorityV2:
    source_chunk_plan_v2_id: str
    full_source_universe_id: str
    chronological_standard_universe_id: str
    portable_partition_decision_v2_id: str
    standard_partition_decision_id: str
    portable_membership_id: str
    chunk_receipt_v2_id: str
    standard_chunk_receipt_id: str
    chunk_index: int
    member_source_game_ids: tuple[str, ...]
    source_quarantine_policy_id: str
    source_quarantine_receipt_id: str
    resolved_quarantine_group_count: int
    resolved_quarantine_lineage_occurrence_count: int
    fatal_unresolved_quarantine_record_count: int
    reference_history_universe_id: str
    quarantine_exclusions_in_chunk: bool
    quarantine_exclusions_define_reference_history: bool
    quarantine_exclusions_are_board_rows: bool
    chunk_membership_may_define_reference_history: bool
    full_dual_source_universe_validated_before_filter: bool
    target_filter_stage: str
    contract_version: str = BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION

    def __post_init__(self) -> None:
        for value, label, prefix in (
            (self.source_chunk_plan_v2_id, "V2 source chunk plan", SOURCE_CHUNK_PLAN_V2_VERSION),
            (self.full_source_universe_id, "full source universe", SOURCE_UNIVERSE_RECEIPT_V2_VERSION),
            (self.chronological_standard_universe_id, "chronological standard universe", SOURCE_UNIVERSE_RECEIPT_VERSION),
            (self.portable_partition_decision_v2_id, "portable V2 partition", PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION),
            (self.standard_partition_decision_id, "standard partition", PORTABLE_PARTITION_DECISION_VERSION),
            (self.portable_membership_id, "portable membership", PORTABLE_CHUNK_MEMBERSHIP_VERSION),
            (self.chunk_receipt_v2_id, "outer V2 chunk", TARGET_CHUNK_RECEIPT_V2_VERSION),
            (self.standard_chunk_receipt_id, "standard chunk", TARGET_CHUNK_RECEIPT_VERSION),
            (self.source_quarantine_policy_id, "source quarantine policy", source_v2_module.QUARANTINE_POLICY_VERSION),
            (self.source_quarantine_receipt_id, "source quarantine receipt", source_v2_module.QUARANTINE_RECEIPT_VERSION),
            (self.reference_history_universe_id, "reference history universe", SOURCE_UNIVERSE_RECEIPT_VERSION),
        ):
            _identifier(value, label, prefix=prefix)
        _integer(
            self.chunk_index,
            "chunk index",
            minimum=0,
            maximum=standard_source_module.MAX_CHUNKS - 1,
        )
        members = _ordered_ids(
            self.member_source_game_ids,
            "V2 chunk members",
            maximum=board_module.MAX_UNIQUE_GAMES,
            prefix="chesscom-game-v1",
        )
        expected_membership_id = semantic_id(
            PORTABLE_CHUNK_MEMBERSHIP_VERSION,
            {
                "chunk_index": self.chunk_index,
                "member_source_game_ids": list(members),
                "partition_decision_id": self.standard_partition_decision_id,
            },
        )
        if self.portable_membership_id != expected_membership_id:
            raise BoardStructureChunkExposureV2Error(
                "portable membership differs from inherited standard partition"
            )
        _integer(
            self.resolved_quarantine_group_count,
            "resolved quarantine groups",
            minimum=0,
            maximum=source_v2_module.MAX_QUARANTINE_GROUPS_V2,
        )
        _integer(
            self.resolved_quarantine_lineage_occurrence_count,
            "resolved quarantine lineages",
            minimum=0,
            maximum=source_v2_module.MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
        )
        if (
            self.resolved_quarantine_lineage_occurrence_count
            < self.resolved_quarantine_group_count
        ):
            raise BoardStructureChunkExposureV2Error(
                "quarantine lineage count cannot be below quarantine groups"
            )
        _integer(
            self.fatal_unresolved_quarantine_record_count,
            "fatal unresolved quarantine records",
            minimum=0,
            maximum=0,
        )
        if self.reference_history_universe_id != self.chronological_standard_universe_id:
            raise BoardStructureChunkExposureV2Error(
                "reference history must be the chronological standard universe"
            )
        for name in (
            "quarantine_exclusions_in_chunk",
            "quarantine_exclusions_define_reference_history",
            "quarantine_exclusions_are_board_rows",
            "chunk_membership_may_define_reference_history",
        ):
            value = getattr(self, name)
            if type(value) is not bool or value:
                raise BoardStructureChunkExposureV2Error(f"{name} must remain false")
        if (
            type(self.full_dual_source_universe_validated_before_filter) is not bool
            or not self.full_dual_source_universe_validated_before_filter
        ):
            raise BoardStructureChunkExposureV2Error(
                "complete dual source validation must precede target filtering"
            )
        if type(self.target_filter_stage) is not str or self.target_filter_stage != _TARGET_FILTER_STAGE:
            raise BoardStructureChunkExposureV2Error(
                "V2 target filter stage is unsupported"
            )
        if type(self.contract_version) is not str or self.contract_version != BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION:
            raise BoardStructureChunkExposureV2Error(
                "V2 chunk authority version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "chronological_standard_universe_id": self.chronological_standard_universe_id,
            "chunk_index": self.chunk_index,
            "chunk_membership_may_define_reference_history": self.chunk_membership_may_define_reference_history,
            "chunk_receipt_v2_id": self.chunk_receipt_v2_id,
            "contract_version": self.contract_version,
            "fatal_unresolved_quarantine_record_count": self.fatal_unresolved_quarantine_record_count,
            "full_dual_source_universe_validated_before_filter": self.full_dual_source_universe_validated_before_filter,
            "full_source_universe_id": self.full_source_universe_id,
            "member_source_game_ids": list(self.member_source_game_ids),
            "portable_membership_id": self.portable_membership_id,
            "portable_partition_decision_v2_id": self.portable_partition_decision_v2_id,
            "quarantine_exclusions_are_board_rows": self.quarantine_exclusions_are_board_rows,
            "quarantine_exclusions_define_reference_history": self.quarantine_exclusions_define_reference_history,
            "quarantine_exclusions_in_chunk": self.quarantine_exclusions_in_chunk,
            "reference_history_universe_id": self.reference_history_universe_id,
            "resolved_quarantine_group_count": self.resolved_quarantine_group_count,
            "resolved_quarantine_lineage_occurrence_count": self.resolved_quarantine_lineage_occurrence_count,
            "source_chunk_plan_v2_id": self.source_chunk_plan_v2_id,
            "source_quarantine_policy_id": self.source_quarantine_policy_id,
            "source_quarantine_receipt_id": self.source_quarantine_receipt_id,
            "standard_chunk_receipt_id": self.standard_chunk_receipt_id,
            "standard_partition_decision_id": self.standard_partition_decision_id,
            "target_filter_stage": self.target_filter_stage,
        }

    @property
    def authority_id(self) -> str:
        """Return a structural content ID; replay authority belongs to the root."""

        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"authority_id": self.authority_id, **self._content_mapping()}


def _claim_boundary(policy: BoardStructureExposurePolicy) -> dict[str, object]:
    boundary = board_module._claim_boundary(policy)
    boundary.update({
        "artifact_kind": "authenticated-four-way-source-authorized-engine-free-player-game-board-structure-chunk-exposure-v2",
        "complete_four_way_source_universe_validated_before_filter": True,
        "chronological_standard_universe_alone_defines_possible_history": True,
        "chunk_membership_defines_temporal_reference_history": False,
        "embedded_coverage_scope": "selected-standard-target-chunk-only-v2",
        "full_manifest_and_dual_source_universe_validated_before_filter": True,
        "game_outcomes_or_postgame_ratings_projected": False,
        "no_reduced_or_synthetic_manifest_or_bundle_constructed": True,
        "operational_availability_claimed": False,
        "quarantine_exclusions_are_board_rows": False,
        "quarantine_exclusions_define_reference_history": False,
        "quarantine_exclusions_enter_chunk_resources": False,
        "source_chunk_plan_is_execution_authority_not_temporal_history": True,
        "statistical_sufficiency_or_effective_sample_size_claimed": False,
        "target_game_board_measurements_are_same_game_pregame_features": False,
        "transfer_claimed": False,
    })
    return boundary


def _authority_from_plan(
    plan: CohortSourceChunkPlanV2,
    chunk: CohortTargetChunkReceiptV2,
) -> BoardStructureChunkAuthorityV2:
    source = plan.source_universe
    standard = source.chronological_standard_universe
    coverage = source.coverage
    return BoardStructureChunkAuthorityV2(
        source_chunk_plan_v2_id=semantic_id(
            SOURCE_CHUNK_PLAN_V2_VERSION,
            plan._unchecked_content_mapping(),
        ),
        full_source_universe_id=source._full_source_universe_id,
        chronological_standard_universe_id=standard.source_universe_id,
        portable_partition_decision_v2_id=plan.partition_decision._partition_decision_id,
        standard_partition_decision_id=plan.partition_decision.standard_partition_decision.partition_decision_id,
        portable_membership_id=chunk.portable_membership_id,
        chunk_receipt_v2_id=chunk._chunk_receipt_id,
        standard_chunk_receipt_id=chunk.standard_chunk_receipt.chunk_receipt_id,
        chunk_index=chunk.chunk_index,
        member_source_game_ids=chunk.standard_chunk_receipt.member_source_game_ids,
        source_quarantine_policy_id=source.quarantine_receipt.policy.policy_id,
        source_quarantine_receipt_id=source_v2_module._structural_quarantine_receipt_id(
            source.quarantine_receipt
        ),
        resolved_quarantine_group_count=coverage.resolved_quarantine_group_count,
        resolved_quarantine_lineage_occurrence_count=coverage.resolved_quarantine_lineage_occurrence_count,
        fatal_unresolved_quarantine_record_count=coverage.fatal_unresolved_record_count,
        reference_history_universe_id=chunk.chronological_standard_universe_id,
        quarantine_exclusions_in_chunk=chunk.quarantine_exclusions_in_chunk,
        quarantine_exclusions_define_reference_history=chunk.quarantine_exclusions_define_reference_history,
        quarantine_exclusions_are_board_rows=False,
        chunk_membership_may_define_reference_history=chunk.chunk_membership_may_define_reference_history,
        full_dual_source_universe_validated_before_filter=True,
        target_filter_stage=_TARGET_FILTER_STAGE,
    )


@dataclass(frozen=True, slots=True)
class BoardStructureChunkExposureEvidenceV2:
    policy: BoardStructureExposurePolicy
    metric_registry: BoardStructureMetricRegistry
    chunk_authority: BoardStructureChunkAuthorityV2
    supporting_source_projection: ChunkSupportingSourceProjection
    player_games: tuple[PlayerGameBoardStructureEvidence, ...]
    coverage: BoardStructureCoverage
    manifest_path: Path = field(repr=False, compare=False)
    source_plan: CohortSourceChunkPlanV2 = field(repr=False, compare=False)
    contract_version: str = BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION

    def __post_init__(self) -> None:
        try:
            _validated(self.policy, BoardStructureExposurePolicy, "BoardStructure policy")
            _validated(self.metric_registry, BoardStructureMetricRegistry, "metric registry")
            _validated(self.chunk_authority, BoardStructureChunkAuthorityV2, "V2 chunk authority")
            _validated(
                self.supporting_source_projection,
                ChunkSupportingSourceProjection,
                "supporting source projection",
            )
            _validated(self.source_plan, CohortSourceChunkPlanV2, "V2 source plan")
            path = source_v2_module._canonical_manifest_path(self.manifest_path)
            if path != self.manifest_path:
                raise BoardStructureChunkExposureV2Error(
                    "manifest path must be canonical absolute"
                )
            if self.policy.metric_registry_id != self.metric_registry.registry_id:
                raise BoardStructureChunkExposureV2Error(
                    "policy and metric registry differ"
                )
            matches = tuple(
                item
                for item in self.source_plan.chunks
                if item._chunk_receipt_id == self.chunk_authority.chunk_receipt_v2_id
            )
            if len(matches) != 1:
                raise BoardStructureChunkExposureV2Error(
                    "authority chunk does not resolve once in its structural plan"
                )
            chunk = matches[0]
            if self.chunk_authority != _authority_from_plan(self.source_plan, chunk):
                raise BoardStructureChunkExposureV2Error(
                    "V2 authority differs from its complete structural plan"
                )
            standard = self.source_plan.source_universe.chronological_standard_universe
            expected_bundles = tuple(
                chunk_v1_module._bundle_projection(item)
                for item in standard.bundles
                if item.bundle_receipt_id
                in set(chunk.standard_chunk_receipt.supporting_bundle_receipt_ids)
            )
            projection = self.supporting_source_projection
            if (
                projection.source_universe_id != standard.source_universe_id
                or projection.cohort_key != standard.cohort_key
                or projection.manifest_tracked_player_ids != standard.tracked_player_ids
                or projection.supporting_bundles != expected_bundles
            ):
                raise BoardStructureChunkExposureV2Error(
                    "supporting standard projection differs from exact V2 chunk support"
                )
            if (
                type(self.player_games) is not tuple
                or not 2 <= len(self.player_games) <= board_module.MAX_PLAYER_GAMES
                or len(self.player_games)
                != 2 * len(self.chunk_authority.member_source_game_ids)
            ):
                raise BoardStructureChunkExposureV2Error(
                    "V2 chunk player-game count is outside its exact bound"
                )
            for row in self.player_games:
                _validated(row, PlayerGameBoardStructureEvidence, "V2 player-game")
            expected_rows = tuple(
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
                self.player_games != expected_rows
                or len({(item.source_game_id, item.player_color) for item in self.player_games})
                != len(self.player_games)
            ):
                raise BoardStructureChunkExposureV2Error(
                    "V2 player-games are not canonical and unique"
                )
            by_game: dict[str, list[PlayerGameBoardStructureEvidence]] = {}
            for row in self.player_games:
                by_game.setdefault(row.source_game_id, []).append(row)
            if tuple(by_game) != self.chunk_authority.member_source_game_ids:
                raise BoardStructureChunkExposureV2Error(
                    "derived game order differs from outer V2 chunk authority"
                )
            tracked = set(projection.manifest_tracked_player_ids)
            bundles = {item.bundle_projection_id: item for item in projection.supporting_bundles}
            used_bundles: set[str] = set()
            lineage_count = 0
            quarantine_ids = {
                item.portable_exclusion.source_game_id
                for item in self.source_plan.source_universe.quarantine_exclusion_bindings
            }
            for source_game_id, rows in by_game.items():
                if source_game_id in quarantine_ids or len(rows) != 2 or tuple(
                    item.player_color for item in rows
                ) != ("black", "white"):
                    raise BoardStructureChunkExposureV2Error(
                        "every standard target requires two reciprocal non-quarantine rows"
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
                    raise BoardStructureChunkExposureV2Error(
                        "reciprocal or manifest-tracking Board facts disagree"
                    )
                lineage_count += len(black.source_lineages)
                for lineage in black.source_lineages:
                    if lineage.source_game_id in quarantine_ids:
                        raise BoardStructureChunkExposureV2Error(
                            "quarantine exclusion entered a standard source lineage"
                        )
                    bundle = bundles.get(lineage.bundle_projection_id)
                    if (
                        bundle is None
                        or bundle.cohort_player_id != lineage.cohort_player_id
                        or bundle.json_acquisition_id != lineage.json_acquisition_id
                        or bundle.pgn_acquisition_id != lineage.pgn_acquisition_id
                    ):
                        raise BoardStructureChunkExposureV2Error(
                            "player-game lineage differs from supporting bundle"
                        )
                    used_bundles.add(lineage.bundle_projection_id)
            if used_bundles != set(bundles):
                raise BoardStructureChunkExposureV2Error(
                    "selected lineage supporting-bundle union is not exact"
                )
            _validated(self.coverage, BoardStructureCoverage, "V2 chunk coverage")
            standard_chunk = chunk.standard_chunk_receipt
            if (
                self.coverage.admitted_game_count != len(by_game)
                or self.coverage.player_game_count != len(self.player_games)
                or self.coverage.source_bundle_count != len(projection.supporting_bundles)
                or self.coverage.source_unique_game_count != len(by_game)
                or self.coverage.source_replayable_game_count != len(by_game)
                or self.coverage.source_adapter_exclusion_count != 0
                or self.coverage.population_excluded_game_count != 0
                or self.coverage.source_game_lineage_count != lineage_count
                or self.coverage.admitted_game_count != standard_chunk.game_count
                or self.coverage.source_bundle_count != standard_chunk.bundle_count
                or self.coverage.source_game_lineage_count != standard_chunk.lineage_count
                or self.coverage.total_ply_count != standard_chunk.ply_count
                or self.coverage.total_position_count != standard_chunk.position_count
            ):
                raise BoardStructureChunkExposureV2Error(
                    "V2 Board coverage differs from exact standard chunk resources"
                )
            if type(self.contract_version) is not str or self.contract_version != BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION:
                raise BoardStructureChunkExposureV2Error(
                    "V2 BoardStructure chunk evidence version is unsupported"
                )
            _, raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                "evidence_id",
                self._unchecked_content_mapping(),
            )
            if not 1 <= len(raw) <= MAX_CHUNK_ARTIFACT_BYTES_V2:
                raise BoardStructureChunkExposureV2Error(
                    "V2 BoardStructure chunk artifact exceeds 32 MiB"
                )
        except BoardStructureChunkExposureV2Error:
            raise
        except DomainValidationError as exc:
            raise BoardStructureChunkExposureV2Error(
                "V2 BoardStructure chunk evidence is invalid"
            ) from exc
        except (AttributeError, KeyError, StopIteration, TypeError, UnicodeEncodeError, ValueError) as exc:
            raise BoardStructureChunkExposureV2Error(
                "V2 BoardStructure chunk evidence is structurally invalid"
            ) from exc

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
            rebuilt = _build_board_structure_chunk_exposure_v2_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                chunk_receipt_v2_id=self.chunk_authority.chunk_receipt_v2_id,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                "evidence_id",
                current,
            )
            _, rebuilt_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                "evidence_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_raw != rebuilt_raw:
                raise BoardStructureChunkExposureV2Error(
                    "V2 evidence differs from complete fresh dual-source replay"
                )
            return current
        except BoardStructureChunkExposureV2Error:
            raise
        except (AttributeError, KeyError, StopIteration, TypeError, UnicodeEncodeError, ValueError) as exc:
            raise BoardStructureChunkExposureV2Error(
                "V2 BoardStructure chunk evidence is structurally invalid"
            ) from exc

    @property
    def evidence_id(self) -> str:
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "evidence_id": semantic_id(
                BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                content,
            ),
            **content,
        }


def _compatible_policies(
    source_policy: standard_source_module.BoardStructureChunkPolicy,
    board_policy: BoardStructureExposurePolicy,
) -> None:
    try:
        chunk_v1_module._compatible_policies(source_policy, board_policy)
    except DomainValidationError as exc:
        raise BoardStructureChunkExposureV2Error(
            "V2 source chunk policy is incompatible with BoardStructure V1"
        ) from exc


def _fresh_plan_and_replay_v2(
    manifest_path: Path,
    source_plan: CohortSourceChunkPlanV2,
) -> tuple[CohortSourceChunkPlanV2, tuple[ValidatedPerformanceGame, ...]]:
    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureChunkExposureV2Error(
            "source_plan must be exact CohortSourceChunkPlanV2"
        )
    try:
        source_plan.__post_init__()
        carried = source_v2_module._build_cohort_source_chunk_plan_v2_with_replay_from_file(
            manifest_path,
            policy=source_plan.policy,
        )
        rebuilt = carried.plan
        _, supplied_raw = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_V2_VERSION,
            "plan_id",
            source_plan._unchecked_content_mapping(),
        )
        _, rebuilt_raw = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_V2_VERSION,
            "plan_id",
            rebuilt._unchecked_content_mapping(),
        )
    except BoardStructureChunkExposureV2Error:
        raise
    except (DomainValidationError, OSError, AttributeError, KeyError, StopIteration, TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureChunkExposureV2Error(
            "complete V2 plan and same-fence dual-source replay failed"
        ) from exc
    if supplied_raw != rebuilt_raw:
        raise BoardStructureChunkExposureV2Error(
            "provided V2 plan is foreign, stale, forged, or incomplete"
        )
    return rebuilt, carried.replayable_games


def _select_chunk_v2(
    plan: CohortSourceChunkPlanV2,
    chunk_receipt_v2_id: str,
) -> CohortTargetChunkReceiptV2:
    _identifier(
        chunk_receipt_v2_id,
        "requested outer V2 chunk receipt",
        prefix=TARGET_CHUNK_RECEIPT_V2_VERSION,
    )
    matches = tuple(
        item for item in plan.chunks if item._chunk_receipt_id == chunk_receipt_v2_id
    )
    if len(matches) != 1:
        raise BoardStructureChunkExposureV2Error(
            "outer V2 chunk receipt does not resolve exactly once"
        )
    return matches[0]


@dataclass(frozen=True, slots=True)
class _PreparedBoardStructureChunkReplayV2:
    """One fresh V2 source replay plus immutable indexes for chunk derivation.

    This is a private execution carrier, not a serializable receipt.  It keeps
    the caller's structurally identical plan only so each derived public child
    retains the same private replay input.  Every public claim is still rebuilt
    from ``manifest_path`` by the root boundary.
    """

    manifest_path: Path
    supplied_source_plan: CohortSourceChunkPlanV2
    source_plan: CohortSourceChunkPlanV2
    policy: BoardStructureExposurePolicy
    replayable_games: tuple[ValidatedPerformanceGame, ...]
    game_receipts_by_source_game_id: Mapping[
        str, standard_source_module.SourceUniverseGame
    ]
    replayable_games_by_source_game_id: Mapping[str, ValidatedPerformanceGame]
    lineage_receipts_by_id: Mapping[
        str, standard_source_module.SourceUniverseLineageReceipt
    ]
    bundle_receipts_by_id: Mapping[
        str, standard_source_module.SourceUniverseBundleReceipt
    ]
    quarantine_source_game_ids: frozenset[str]


def _unique_index(
    values: tuple[object, ...],
    *,
    key_name: str,
    label: str,
) -> Mapping[str, object]:
    output: dict[str, object] = {}
    for value in values:
        key = getattr(value, key_name, None)
        if type(key) is not str or key in output:
            raise BoardStructureChunkExposureV2Error(
                f"{label} are not exact and unique"
            )
        output[key] = value
    return MappingProxyType(output)


def _prepare_board_structure_chunk_replay_v2_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureExposurePolicy,
) -> _PreparedBoardStructureChunkReplayV2:
    """Freshly replay and index the complete V2 source universe exactly once."""

    if type(policy) is not BoardStructureExposurePolicy:
        raise BoardStructureChunkExposureV2Error(
            "V2 preparation requires exact BoardStructure policy"
        )
    try:
        policy.__post_init__()
        path = source_v2_module._canonical_manifest_path(manifest_path)
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureChunkExposureV2Error(
            "V2 BoardStructure policy or manifest path is invalid"
        ) from exc
    rebuilt_plan, replayed_games = _fresh_plan_and_replay_v2(path, source_plan)
    _compatible_policies(rebuilt_plan.policy, policy)
    source = rebuilt_plan.source_universe
    standard = source.chronological_standard_universe
    game_receipts = _unique_index(
        standard.games,
        key_name="source_game_id",
        label="chronological standard game receipts",
    )
    raw_games = _unique_index(
        replayed_games,
        key_name="source_game_id",
        label="same-fence standard replay representatives",
    )
    lineage_receipts = _unique_index(
        standard.lineages,
        key_name="lineage_receipt_id",
        label="chronological standard lineage receipts",
    )
    bundle_receipts = _unique_index(
        standard.bundles,
        key_name="bundle_receipt_id",
        label="chronological standard bundle receipts",
    )
    quarantine_ids = frozenset(
        item.portable_exclusion.source_game_id
        for item in source.quarantine_exclusion_bindings
    )
    if quarantine_ids & (
        set(game_receipts)
        | set(raw_games)
        | {item.source_game_id for item in standard.lineages}
    ):
        raise BoardStructureChunkExposureV2Error(
            "clockless quarantine exclusions entered the standard replay lane"
        )
    return _PreparedBoardStructureChunkReplayV2(
        manifest_path=path,
        supplied_source_plan=source_plan,
        source_plan=rebuilt_plan,
        policy=policy,
        replayable_games=replayed_games,
        game_receipts_by_source_game_id=game_receipts,
        replayable_games_by_source_game_id=raw_games,
        lineage_receipts_by_id=lineage_receipts,
        bundle_receipts_by_id=bundle_receipts,
        quarantine_source_game_ids=quarantine_ids,
    )


def _derive_board_structure_chunk_exposure_v2_from_prepared(
    prepared: _PreparedBoardStructureChunkReplayV2,
    *,
    chunk_receipt_v2_id: str,
) -> BoardStructureChunkExposureEvidenceV2:
    """Derive exactly one child from a complete prepared V2 replay carrier."""

    if type(prepared) is not _PreparedBoardStructureChunkReplayV2:
        raise BoardStructureChunkExposureV2Error(
            "V2 derivation requires an exact prepared replay carrier"
        )
    rebuilt_plan = prepared.source_plan
    source_plan = prepared.supplied_source_plan
    policy = prepared.policy
    path = prepared.manifest_path
    chunk = _select_chunk_v2(rebuilt_plan, chunk_receipt_v2_id)
    authority = _authority_from_plan(rebuilt_plan, chunk)
    source = rebuilt_plan.source_universe
    standard = source.chronological_standard_universe
    standard_chunk = chunk.standard_chunk_receipt
    game_receipts = prepared.game_receipts_by_source_game_id
    raw_games = prepared.replayable_games_by_source_game_id
    lineage_receipts = prepared.lineage_receipts_by_id
    bundle_receipts = prepared.bundle_receipts_by_id
    quarantine_ids = prepared.quarantine_source_game_ids
    if quarantine_ids & set(standard_chunk.member_source_game_ids):
        raise BoardStructureChunkExposureV2Error(
            "clockless quarantine exclusion entered the requested standard chunk"
        )
    supporting_bundle_ids = set(standard_chunk.supporting_bundle_receipt_ids)
    source_bundles = tuple(
        chunk_v1_module._bundle_projection(item)
        for item in standard.bundles
        if item.bundle_receipt_id in supporting_bundle_ids
    )
    if len(source_bundles) != len(supporting_bundle_ids):
        raise BoardStructureChunkExposureV2Error(
            "V2 chunk supporting bundles differ from the standard universe"
        )
    supporting_projection = ChunkSupportingSourceProjection(
        source_universe_id=standard.source_universe_id,
        cohort_key=standard.cohort_key,
        manifest_tracked_player_ids=standard.tracked_player_ids,
        supporting_bundles=source_bundles,
    )
    projected_bundles = {
        bundle_receipt_id: chunk_v1_module._bundle_projection(
            bundle_receipts[bundle_receipt_id]
        )
        for bundle_receipt_id in supporting_bundle_ids
    }
    replay_groups: list[board_module._ReplayGameGroup] = []
    total_lineages = 0
    used_bundle_ids: set[str] = set()
    total_plies = 0
    total_positions = 0
    for source_game_id in standard_chunk.member_source_game_ids:
        receipt = game_receipts.get(source_game_id)
        raw_game = raw_games.get(source_game_id)
        if (
            receipt is None
            or raw_game is None
            or receipt.source_replay_status != "replayable"
            or receipt.board_structure_population_status != "admitted"
            or source_game_id in quarantine_ids
        ):
            raise BoardStructureChunkExposureV2Error(
                "V2 target is absent, non-admitted, or quarantined after full replay"
            )
        neutral = board_module._source_neutral_mapping(raw_game)
        if (
            standard_source_module._hash_mapping(neutral)
            != receipt.source_facts_sha256
            or standard_source_module._hash_mapping(list(raw_game.uci_game.moves))
            != receipt.uci_mainline_sha256
            or receipt.ply_count != len(raw_game.uci_game.moves)
            or receipt.position_count != len(raw_game.uci_game.moves) + 1
        ):
            raise BoardStructureChunkExposureV2Error(
                "V2 target neutral facts or UCI commitment differ from source replay"
            )
        neutral_id = semantic_id(board_module.SOURCE_NEUTRAL_FACTS_VERSION, neutral)
        lineages: list[SourceLineage] = []
        for lineage_id in receipt.lineage_receipt_ids:
            lineage = lineage_receipts.get(lineage_id)
            if (
                lineage is None
                or lineage.source_replay_status != "replayable"
                or lineage.source_game_id != source_game_id
            ):
                raise BoardStructureChunkExposureV2Error(
                    "V2 target lineage is absent or non-replayable"
                )
            projected = projected_bundles.get(lineage.bundle_receipt_id)
            if projected is None:
                raise BoardStructureChunkExposureV2Error(
                    "V2 target lineage lacks exact supporting bundle"
                )
            used_bundle_ids.add(lineage.bundle_receipt_id)
            lineages.append(SourceLineage(
                cohort_player_id=lineage.cohort_player_id,
                bundle_projection_id=projected.bundle_projection_id,
                source_game_id=source_game_id,
                source_neutral_facts_id=neutral_id,
                json_acquisition_id=lineage.json_acquisition_id,
                pgn_acquisition_id=lineage.pgn_acquisition_id,
                json_retrieved_at_utc=lineage.json_retrieved_at_utc,
                pgn_retrieved_at_utc=lineage.pgn_retrieved_at_utc,
                game_end_utc=lineage.game_end_utc,
                source_available_at_utc=lineage.source_available_at_utc,
            ))
        canonical_lineages = tuple(sorted(lineages, key=lambda item: item.lineage_id))
        total_lineages += len(canonical_lineages)
        total_plies += receipt.ply_count
        total_positions += receipt.position_count
        replay_groups.append(board_module._ReplayGameGroup(
            game=raw_game,
            source_neutral_mapping=neutral,
            integrity_mapping=board_module._source_integrity_mapping(raw_game),
            source_neutral_facts_id=neutral_id,
            lineages=canonical_lineages,
        ))
    if (
        total_lineages != standard_chunk.lineage_count
        or used_bundle_ids != supporting_bundle_ids
        or total_plies != standard_chunk.ply_count
        or total_positions != standard_chunk.position_count
        or len(replay_groups) != standard_chunk.game_count
    ):
        raise BoardStructureChunkExposureV2Error(
            "V2 selected standard resources differ from the exact chunk receipt"
        )
    groups = tuple(replay_groups)
    tracked = set(standard.tracked_player_ids)
    player_games: list[PlayerGameBoardStructureEvidence] = []
    for group in groups:
        if board_module._population_exclusion(group.game, policy) is not None:
            raise BoardStructureChunkExposureV2Error(
                "validated V2 standard chunk contains a non-target game"
            )
        try:
            positions = replay_uci_positions(
                group.game.uci_game.moves,
                match_id=group.game.source_game_id,
            )
        except DomainValidationError as exc:
            raise BoardStructureChunkExposureV2Error(
                "V2 target legal UCI replay failed"
            ) from exc
        for color in ("black", "white"):
            player_games.append(board_module._derive_player_game(
                group,
                positions,
                color=color,
                tracked_players=tracked,
                policy=policy,
            ))
    output = tuple(sorted(
        player_games,
        key=lambda item: (item.event_start_utc, item.source_game_id, item.player_color),
    ))
    coverage = board_module._coverage(
        supporting_projection,  # type: ignore[arg-type]
        groups,
        source_adapter_exclusion_count=0,
        source_game_lineage_count=total_lineages,
        admitted_groups=groups,
        player_games=output,
        exclusion_counts={reason: 0 for reason in board_module._EXCLUSION_REASONS},
    )
    return BoardStructureChunkExposureEvidenceV2(
        policy=policy,
        metric_registry=DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
        chunk_authority=authority,
        supporting_source_projection=supporting_projection,
        player_games=output,
        coverage=coverage,
        manifest_path=path,
        source_plan=source_plan,
    )


def _build_board_structure_chunk_exposure_v2_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    chunk_receipt_v2_id: str,
    policy: BoardStructureExposurePolicy,
) -> BoardStructureChunkExposureEvidenceV2:
    """Prepare once, then derive only the requested public V2 child."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureChunkExposureV2Error(
            "source_plan must be exact CohortSourceChunkPlanV2"
        )
    if type(policy) is not BoardStructureExposurePolicy:
        raise BoardStructureChunkExposureV2Error(
            "V2 builder requires exact BoardStructure policy"
        )
    try:
        source_plan.__post_init__()
        policy.__post_init__()
        path = source_v2_module._canonical_manifest_path(manifest_path)
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureChunkExposureV2Error(
            "V2 BoardStructure plan, policy, or manifest path is invalid"
        ) from exc
    _identifier(
        chunk_receipt_v2_id,
        "requested outer V2 chunk receipt",
        prefix=TARGET_CHUNK_RECEIPT_V2_VERSION,
    )
    prepared = _prepare_board_structure_chunk_replay_v2_from_file(
        path,
        source_plan=source_plan,
        policy=policy,
    )
    return _derive_board_structure_chunk_exposure_v2_from_prepared(
        prepared,
        chunk_receipt_v2_id=chunk_receipt_v2_id,
    )


def build_board_structure_chunk_exposure_v2_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    chunk_receipt_v2_id: str,
    policy: BoardStructureExposurePolicy = DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
) -> BoardStructureChunkExposureEvidenceV2:
    """Derive one standard target chunk after complete same-fence V2 replay."""

    return _build_board_structure_chunk_exposure_v2_from_file(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_v2_id=chunk_receipt_v2_id,
        policy=policy,
    )


def render_board_structure_chunk_exposure_v2_bytes(
    value: BoardStructureChunkExposureEvidenceV2,
) -> bytes:
    """Fresh-replay and canonically render one V2 BoardStructure root."""

    if type(value) is not BoardStructureChunkExposureEvidenceV2:
        raise BoardStructureChunkExposureV2Error(
            "V2 render requires exact typed evidence"
        )
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            "evidence_id",
            content,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence cannot be canonically rendered"
        ) from exc
    if not 1 <= len(raw) <= MAX_CHUNK_ARTIFACT_BYTES_V2:
        raise BoardStructureChunkExposureV2Error(
            "V2 BoardStructure artifact exceeds 32 MiB"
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
            if depth > MAX_JSON_DEPTH_V2:
                raise BoardStructureChunkExposureV2Error(
                    "V2 evidence JSON exceeds depth bound"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureChunkExposureV2Error(
                    "V2 evidence bytes are not valid JSON"
                )
    if depth != 0 or in_string:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes are not valid JSON"
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureChunkExposureV2Error(
                f"V2 evidence JSON duplicates key: {key}"
            )
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS_V2:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence JSON integer exceeds digit bound"
        )
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureChunkExposureV2Error(
        "V2 evidence JSON floats are unsupported"
    )


def _reject_constant(value: str) -> object:
    raise BoardStructureChunkExposureV2Error(
        f"V2 evidence JSON constant is unsupported: {value}"
    )


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureChunkExposureV2Error(
            f"{label} has an unsupported schema"
        )
    return value


def _bounded_tree(value: object) -> None:
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is str:
        _text(value, "V2 evidence text")
        return
    if type(value) is list:
        if len(value) > board_module.MAX_LOGICAL_RECEIPTS:
            raise BoardStructureChunkExposureV2Error(
                "V2 evidence collection exceeds its bound"
            )
        for item in value:
            _bounded_tree(item)
        return
    if type(value) is dict:
        if len(value) > 256:
            raise BoardStructureChunkExposureV2Error(
                "V2 evidence object exceeds its bound"
            )
        for key, item in value.items():
            _text(key, "V2 evidence key", maximum=256)
            _bounded_tree(item)
        return
    raise BoardStructureChunkExposureV2Error(
        "V2 evidence contains an unsupported primitive"
    )


_DTO_SCHEMA_BY_VERSION: Final = {
    board_module.BOARD_STRUCTURE_METRIC_DEFINITION_VERSION: (
        board_module.BoardStructureMetricDefinition,
        "definition_id",
        (),
    ),
    board_module.BOARD_STRUCTURE_METRIC_REGISTRY_VERSION: (
        BoardStructureMetricRegistry,
        "registry_id",
        (),
    ),
    board_module.BOARD_STRUCTURE_POLICY_VERSION: (
        BoardStructureExposurePolicy,
        "policy_id",
        (),
    ),
    board_module.SOURCE_BUNDLE_PROJECTION_VERSION: (
        board_module.SourceBundleProjection,
        "bundle_projection_id",
        (),
    ),
    board_module.SOURCE_LINEAGE_VERSION: (
        SourceLineage,
        "lineage_id",
        (),
    ),
    board_module.BINARY_EXPOSURE_VERSION: (
        board_module.BinaryDecisionExposure,
        "receipt_id",
        (),
    ),
    board_module.CONDITIONAL_TRANSITION_RATE_VERSION: (
        board_module.ConditionalTransitionRate,
        "receipt_id",
        (),
    ),
    board_module.BINARY_TRANSITION_ACTOR_VERSION: (
        board_module.BinaryTransitionActor,
        "receipt_id",
        (),
    ),
    board_module.BINARY_TRANSITION_VERSION: (
        board_module.BinaryStructureTransition,
        "receipt_id",
        (),
    ),
    board_module.MATERIAL_EXPOSURE_VERSION: (
        board_module.MaterialDecisionExposure,
        "receipt_id",
        (),
    ),
    board_module.MATERIAL_TRANSITION_ACTOR_VERSION: (
        board_module.MaterialTransitionActor,
        "receipt_id",
        (),
    ),
    board_module.MATERIAL_TRANSITION_VERSION: (
        board_module.MaterialRelationTransition,
        "receipt_id",
        ("metric_code",),
    ),
    board_module.CASTLING_EVENT_VERSION: (
        board_module.CastlingCompletionEvent,
        "receipt_id",
        ("metric_code",),
    ),
    board_module.PLAYER_GAME_BOARD_STRUCTURE_VERSION: (
        PlayerGameBoardStructureEvidence,
        "structural_player_game_id",
        (),
    ),
    board_module.BOARD_STRUCTURE_COVERAGE_VERSION: (
        BoardStructureCoverage,
        "coverage_id",
        (),
    ),
    chunk_v1_module.CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION: (
        ChunkSupportingSourceProjection,
        "projection_id",
        (),
    ),
    BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION: (
        BoardStructureChunkAuthorityV2,
        "authority_id",
        (),
    ),
}


def _deserialize_structural_field(
    value: object,
    *,
    field_name: str,
    label: str,
) -> object:
    """Rebuild a retained DTO field without consulting any source."""

    if field_name.endswith("_utc"):
        if type(value) is not str:
            raise BoardStructureChunkExposureV2Error(
                f"{label} must be canonical UTC text"
            )
        try:
            return parse_utc_text(value, label)
        except DomainValidationError as exc:
            raise BoardStructureChunkExposureV2Error(
                f"{label} must be canonical UTC text"
            ) from exc
    if type(value) is list:
        return tuple(
            _deserialize_structural_field(
                item,
                field_name=field_name,
                label=f"{label}[{index}]",
            )
            for index, item in enumerate(value)
        )
    if type(value) is dict and "contract_version" in value:
        return _construct_structural_dto(value, label)
    return value


def _construct_structural_dto(
    value: dict[str, object],
    label: str,
) -> object:
    """Run the frozen DTO constructor and all scalar/invariant checks."""

    version = value.get("contract_version")
    if type(version) is not str or version not in _DTO_SCHEMA_BY_VERSION:
        raise BoardStructureChunkExposureV2Error(
            f"{label} has an unsupported nested DTO version"
        )
    dto_type, id_key, extra_keys = _DTO_SCHEMA_BY_VERSION[version]
    expected = {item.name for item in fields(dto_type)} | set(extra_keys) | {id_key}
    if set(value) != expected:
        raise BoardStructureChunkExposureV2Error(
            f"{label} has an unsupported nested DTO schema"
        )
    kwargs = {
        item.name: _deserialize_structural_field(
            value[item.name],
            field_name=item.name,
            label=f"{label}.{item.name}",
        )
        for item in fields(dto_type)
    }
    try:
        rebuilt = dto_type(**kwargs)
        mapping_method = getattr(rebuilt, "_mapping", None)
        if mapping_method is None:
            mapping_method = getattr(rebuilt, "to_mapping")
        rebuilt_mapping = mapping_method()
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureChunkExposureV2Error(
            f"{label} fails frozen DTO scalar or invariant validation"
        ) from exc
    if rebuilt_mapping != value:
        raise BoardStructureChunkExposureV2Error(
            f"{label} is not the canonical frozen DTO mapping"
        )
    return rebuilt


def _preflight_structural_dto(value: object, label: str) -> None:
    """Verify every retained DTO schema and structural content ID recursively."""

    if type(value) is list:
        for index, item in enumerate(value):
            _preflight_structural_dto(item, f"{label}[{index}]")
        return
    if type(value) is not dict:
        return
    if "contract_version" in value:
        version = value["contract_version"]
        if type(version) is not str or version not in _DTO_SCHEMA_BY_VERSION:
            raise BoardStructureChunkExposureV2Error(
                f"{label} has an unsupported nested DTO version"
            )
        dto_type, id_key, extra_keys = _DTO_SCHEMA_BY_VERSION[version]
        expected = {item.name for item in fields(dto_type)} | set(extra_keys) | {id_key}
        if set(value) != expected:
            raise BoardStructureChunkExposureV2Error(
                f"{label} has an unsupported nested DTO schema"
            )
        _identifier(value[id_key], f"{label} structural ID", prefix=version)
        content = {key: item for key, item in value.items() if key != id_key}
        try:
            expected_id = semantic_id(version, content)
        except (TypeError, UnicodeEncodeError, ValueError) as exc:
            raise BoardStructureChunkExposureV2Error(
                f"{label} structural ID cannot be recomputed"
            ) from exc
        if value[id_key] != expected_id:
            raise BoardStructureChunkExposureV2Error(
                f"{label} structural content ID is invalid"
            )
        _construct_structural_dto(value, label)
        return
    for key, item in value.items():
        _preflight_structural_dto(item, f"{label}.{key}")


def _preflight_player_game_shape(row: dict[str, object], label: str) -> None:
    lineages = row["source_lineages"]
    binary_exposures = row["binary_exposures"]
    binary_transitions = row["binary_transitions"]
    material_exposures = row["material_exposures"]
    phase_rules = row["phase_rule_ids"]
    if (
        type(lineages) is not list
        or not 1 <= len(lineages) <= board_module.MAX_GAME_LINEAGES
        or type(binary_exposures) is not list
        or len(binary_exposures)
        != len(board_module.BINARY_METRIC_CODES) * len(board_module.PHASE_CELLS)
        or type(binary_transitions) is not list
        or len(binary_transitions) != len(board_module.BINARY_METRIC_CODES)
        or type(material_exposures) is not list
        or len(material_exposures) != len(board_module.PHASE_CELLS)
        or type(phase_rules) is not list
        or not 1 <= len(phase_rules) <= 32
    ):
        raise BoardStructureChunkExposureV2Error(
            f"{label} nested collection cardinality is invalid"
        )
    material_transition = row["material_transition"]
    castling = row["castling_event"]
    if (
        type(material_transition) is not dict
        or type(material_transition.get("actors")) is not list
        or len(material_transition["actors"]) != 2
        or type(castling) is not dict
    ):
        raise BoardStructureChunkExposureV2Error(
            f"{label} material/castling receipt shape is invalid"
        )
    for transition in binary_transitions:
        if (
            type(transition) is not dict
            or type(transition.get("actors")) is not list
            or len(transition["actors"]) != 2
        ):
            raise BoardStructureChunkExposureV2Error(
                f"{label} binary transition actor cardinality is invalid"
            )
        for actor in transition["actors"]:
            if (
                type(actor) is not dict
                or type(actor.get("matrix_counts")) is not list
                or len(actor["matrix_counts"]) != len(board_module.BINARY_MATRIX_CELLS)
                or type(actor.get("entry")) is not dict
                or type(actor.get("exit")) is not dict
            ):
                raise BoardStructureChunkExposureV2Error(
                    f"{label} binary actor receipt shape is invalid"
                )
    for actor in material_transition["actors"]:
        if (
            type(actor) is not dict
            or type(actor.get("matrix_counts")) is not list
            or len(actor["matrix_counts"]) != len(board_module.MATERIAL_MATRIX_CELLS)
        ):
            raise BoardStructureChunkExposureV2Error(
                f"{label} material actor matrix cardinality is invalid"
            )


def _preflight_root(root: dict[str, object]) -> tuple[BoardStructureExposurePolicy, str]:
    if root["contract_version"] != BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION:
        raise BoardStructureChunkExposureV2Error(
            "V2 BoardStructure root version is unsupported"
        )
    _identifier(
        root["evidence_id"],
        "V2 evidence ID",
        prefix=BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
    )
    try:
        policy = board_module._parse_policy(root["policy"])
    except DomainValidationError as exc:
        raise BoardStructureChunkExposureV2Error("V2 policy is invalid") from exc
    if root["metric_registry"] != DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.to_mapping():
        raise BoardStructureChunkExposureV2Error(
            "V2 metric registry is unsupported"
        )
    if root["claim_boundary"] != _claim_boundary(policy):
        raise BoardStructureChunkExposureV2Error(
            "V2 claim boundary is invalid"
        )
    authority = _exact_mapping(
        root["chunk_authority"],
        {
            "authority_id",
            "chronological_standard_universe_id",
            "chunk_index",
            "chunk_membership_may_define_reference_history",
            "chunk_receipt_v2_id",
            "contract_version",
            "fatal_unresolved_quarantine_record_count",
            "full_dual_source_universe_validated_before_filter",
            "full_source_universe_id",
            "member_source_game_ids",
            "portable_membership_id",
            "portable_partition_decision_v2_id",
            "quarantine_exclusions_are_board_rows",
            "quarantine_exclusions_define_reference_history",
            "quarantine_exclusions_in_chunk",
            "reference_history_universe_id",
            "resolved_quarantine_group_count",
            "resolved_quarantine_lineage_occurrence_count",
            "source_chunk_plan_v2_id",
            "source_quarantine_policy_id",
            "source_quarantine_receipt_id",
            "standard_chunk_receipt_id",
            "standard_partition_decision_id",
            "target_filter_stage",
        },
        "V2 chunk authority",
    )
    if authority["contract_version"] != BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION:
        raise BoardStructureChunkExposureV2Error(
            "V2 chunk authority version is unsupported"
        )
    chunk_id = _identifier(
        authority["chunk_receipt_v2_id"],
        "V2 authority chunk receipt",
        prefix=TARGET_CHUNK_RECEIPT_V2_VERSION,
    )
    members = authority["member_source_game_ids"]
    rows = root["player_games"]
    if (
        type(members) is not list
        or not 1 <= len(members) <= board_module.MAX_UNIQUE_GAMES
        or len(set(members)) != len(members)
        or type(rows) is not list
        or len(rows) != 2 * len(members)
        or len(rows) > board_module.MAX_PLAYER_GAMES
    ):
        raise BoardStructureChunkExposureV2Error(
            "V2 root member/player-game cardinality is outside bounds"
        )
    for value in members:
        _identifier(value, "V2 serialized member", prefix="chesscom-game-v1")
    projection = root["supporting_source_projection"]
    coverage = root["coverage"]
    if (
        type(projection) is not dict
        or projection.get("contract_version")
        != chunk_v1_module.CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION
        or type(projection.get("supporting_bundles")) is not list
        or not 1 <= len(projection["supporting_bundles"]) <= board_module.MAX_SOURCE_BUNDLES
        or type(coverage) is not dict
        or coverage.get("contract_version") != board_module.BOARD_STRUCTURE_COVERAGE_VERSION
    ):
        raise BoardStructureChunkExposureV2Error(
            "V2 supporting projection or coverage version/cardinality is invalid"
        )
    _preflight_structural_dto(authority, "V2 chunk authority")
    _preflight_structural_dto(root["policy"], "V2 BoardStructure policy")
    _preflight_structural_dto(root["metric_registry"], "V2 metric registry")
    _preflight_structural_dto(projection, "V2 supporting source projection")
    _preflight_structural_dto(coverage, "V2 BoardStructure coverage")
    for index, row in enumerate(rows):
        if (
            type(row) is not dict
            or row.get("contract_version") != board_module.PLAYER_GAME_BOARD_STRUCTURE_VERSION
            or type(row.get("source_lineages")) is not list
            or not 1 <= len(row["source_lineages"]) <= board_module.MAX_GAME_LINEAGES
        ):
            raise BoardStructureChunkExposureV2Error(
                "V2 serialized player-game is malformed or outside bounds"
            )
        _preflight_structural_dto(row, f"V2 player-game[{index}]")
        _preflight_player_game_shape(row, f"V2 player-game[{index}]")
    content = {key: value for key, value in root.items() if key != "evidence_id"}
    if root["evidence_id"] != semantic_id(
        BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
        content,
    ):
        raise BoardStructureChunkExposureV2Error("V2 evidence identity is invalid")
    return policy, chunk_id


def validate_board_structure_chunk_exposure_v2_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
    source_plan: CohortSourceChunkPlanV2,
) -> BoardStructureChunkExposureEvidenceV2:
    """Preflight bytes, then validate them through complete same-fence replay."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_CHUNK_ARTIFACT_BYTES_V2:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes are missing or excessive"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes must be UTF-8"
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
    except BoardStructureChunkExposureV2Error:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes are not valid bounded JSON"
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
        "V2 BoardStructure root",
    )
    _bounded_tree(root)
    try:
        canonical_preflight = canonical_json(root).encode("utf-8") + b"\n"
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes cannot be canonically encoded"
        ) from exc
    if raw != canonical_preflight:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes are not canonical"
        )
    policy, chunk_id = _preflight_root(root)
    rebuilt = _build_board_structure_chunk_exposure_v2_from_file(
        manifest_path,
        source_plan=source_plan,
        chunk_receipt_v2_id=chunk_id,
        policy=policy,
    )
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "evidence_id": semantic_id(
            BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            content,
        ),
        **content,
    }
    if root != expected:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes differ from complete dual-source replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
        "evidence_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureChunkExposureV2Error(
            "V2 evidence bytes are not canonical"
        )
    return rebuilt


__all__ = [
    "BoardStructureChunkAuthorityV2",
    "BoardStructureChunkExposureEvidenceV2",
    "BoardStructureChunkExposureV2Error",
    "build_board_structure_chunk_exposure_v2_from_file",
    "render_board_structure_chunk_exposure_v2_bytes",
    "validate_board_structure_chunk_exposure_v2_bytes",
]
