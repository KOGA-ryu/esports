"""Compact conservation receipt for every BoardStructure V2 target chunk.

The collection is an execution-coverage catalogue, not a row dataset.  One
fresh four-way source replay is prepared, every fixed target chunk is derived
from that same immutable carrier, and only compact content commitments are
retained.  Child evidence bodies, the source plan body, paths, temporal
portfolios, and statistical aggregates are deliberately absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
from pathlib import Path
import re
from typing import Final

from probability_lab import board_structure_chunk_exposure as chunk_v1_module
from probability_lab import board_structure_chunk_exposure_v2 as chunk_v2_module
from probability_lab import board_structure_exposure as board_module
from probability_lab import cohort_source_universe as standard_source_module
from probability_lab import cohort_source_universe_v2 as source_v2_module
from probability_lab.board_structure_exposure import (
    DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
    DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY,
)
from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError


# Local private aliases make the one-preparation/many-derivations boundary
# explicit and independently instrumentable without widening the public API.
_prepare_board_structure_chunk_replay_v2_from_file = (
    chunk_v2_module._prepare_board_structure_chunk_replay_v2_from_file
)
_derive_board_structure_chunk_exposure_v2_from_prepared = (
    chunk_v2_module._derive_board_structure_chunk_exposure_v2_from_prepared
)


BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_VERSION: Final = (
    "chess-board-structure-chunk-collection-policy-v1"
)
BOARD_STRUCTURE_CHUNK_COLLECTION_AUTHORITY_VERSION: Final = (
    "chess-board-structure-chunk-collection-authority-v1"
)
BOARD_STRUCTURE_CHUNK_COLLECTION_ENTRY_VERSION: Final = (
    "chess-board-structure-chunk-collection-entry-v1"
)
BOARD_STRUCTURE_CHUNK_COLLECTION_COVERAGE_VERSION: Final = (
    "chess-board-structure-chunk-collection-coverage-v1"
)
BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION: Final = (
    "chess-board-structure-chunk-collection-receipt-v1"
)

MAX_COLLECTION_CHUNKS: Final = 64
MAX_COLLECTION_TARGET_GAMES: Final = 5_000
MAX_COLLECTION_PLAYER_GAMES: Final = 10_000
MAX_COLLECTION_TARGET_LINEAGES: Final = 20_000
MAX_COLLECTION_PLIES: Final = 1_000_000
MAX_COLLECTION_POSITIONS: Final = 1_000_000
MAX_TOTAL_CHUNK_CANONICAL_BYTES: Final = 512 * 1024 * 1024
MAX_COLLECTION_RECEIPT_BYTES: Final = 1 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024

_DERIVATION_STAGE: Final = (
    "after-one-complete-v2-dual-source-replay-before-all-chunk-derivation-v1"
)
_CONSERVATION_STATUS: Final = (
    "exact-no-missing-duplicate-or-extra-targets-v1"
)
_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")


class BoardStructureChunkCollectionError(DomainValidationError):
    """A complete chunk collection cannot support its structural claim."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureChunkCollectionError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if type(value) is not str:
        raise BoardStructureChunkCollectionError(
            f"{label} is not bounded canonical text"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BoardStructureChunkCollectionError(
            f"{label} is not bounded canonical text"
        ) from exc
    if (
        not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(encoded) > maximum
    ):
        raise BoardStructureChunkCollectionError(
            f"{label} is not bounded canonical text"
        )
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureChunkCollectionError(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureChunkCollectionError(f"{label} is malformed")
    return text


def _sha(value: object, label: str) -> str:
    text = _text(value, label, maximum=64)
    if _SHA_RE.fullmatch(text) is None:
        raise BoardStructureChunkCollectionError(f"{label} is not SHA-256")
    return text


def _validated(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureChunkCollectionError(
            f"{label} must be exact {expected.__name__}"
        )
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureChunkCollectionError:
        raise
    except DomainValidationError as exc:
        raise BoardStructureChunkCollectionError(f"{label} is invalid") from exc
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            f"{label} is structurally invalid"
        ) from exc
    return value


def _digest(payload: object) -> str:
    try:
        raw = canonical_json(payload).encode("utf-8")
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            "collection digest payload is not canonical"
        ) from exc
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class BoardStructureChunkCollectionPolicyV1:
    maximum_chunk_count: int = MAX_COLLECTION_CHUNKS
    maximum_target_game_count: int = MAX_COLLECTION_TARGET_GAMES
    maximum_player_game_count: int = MAX_COLLECTION_PLAYER_GAMES
    maximum_target_lineage_occurrence_count: int = MAX_COLLECTION_TARGET_LINEAGES
    maximum_total_ply_count: int = MAX_COLLECTION_PLIES
    maximum_total_position_count: int = MAX_COLLECTION_POSITIONS
    maximum_total_chunk_canonical_bytes: int = MAX_TOTAL_CHUNK_CANONICAL_BYTES
    maximum_collection_receipt_bytes: int = MAX_COLLECTION_RECEIPT_BYTES
    contract_version: str = BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_VERSION

    def __post_init__(self) -> None:
        for name, maximum in (
            ("maximum_chunk_count", MAX_COLLECTION_CHUNKS),
            ("maximum_target_game_count", MAX_COLLECTION_TARGET_GAMES),
            ("maximum_player_game_count", MAX_COLLECTION_PLAYER_GAMES),
            (
                "maximum_target_lineage_occurrence_count",
                MAX_COLLECTION_TARGET_LINEAGES,
            ),
            ("maximum_total_ply_count", MAX_COLLECTION_PLIES),
            ("maximum_total_position_count", MAX_COLLECTION_POSITIONS),
            (
                "maximum_total_chunk_canonical_bytes",
                MAX_TOTAL_CHUNK_CANONICAL_BYTES,
            ),
            (
                "maximum_collection_receipt_bytes",
                MAX_COLLECTION_RECEIPT_BYTES,
            ),
        ):
            _integer(getattr(self, name), name, minimum=1, maximum=maximum)
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_VERSION
        ):
            raise BoardStructureChunkCollectionError(
                "collection policy version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


DEFAULT_BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_V1 = (
    BoardStructureChunkCollectionPolicyV1()
)


@dataclass(frozen=True, slots=True)
class BoardStructureChunkCollectionAuthorityV1:
    source_chunk_plan_v2_id: str
    full_source_universe_id: str
    chronological_standard_universe_id: str
    reference_history_universe_id: str
    portable_partition_decision_v2_id: str
    standard_partition_decision_id: str
    source_quarantine_policy_id: str
    source_quarantine_receipt_id: str
    board_structure_policy_id: str
    board_structure_metric_registry_id: str
    derivation_stage: str
    all_plan_chunks_consumed: bool
    all_chunks_from_one_replay_carrier: bool
    source_generation_rechecked_after_last_chunk: bool
    chunk_membership_may_define_reference_history: bool
    quarantine_exclusions_are_board_rows: bool
    contract_version: str = BOARD_STRUCTURE_CHUNK_COLLECTION_AUTHORITY_VERSION

    def __post_init__(self) -> None:
        for value, label, prefix in (
            (
                self.source_chunk_plan_v2_id,
                "collection source plan",
                source_v2_module.SOURCE_CHUNK_PLAN_V2_VERSION,
            ),
            (
                self.full_source_universe_id,
                "collection full universe",
                source_v2_module.SOURCE_UNIVERSE_RECEIPT_V2_VERSION,
            ),
            (
                self.chronological_standard_universe_id,
                "collection chronological universe",
                standard_source_module.SOURCE_UNIVERSE_RECEIPT_VERSION,
            ),
            (
                self.reference_history_universe_id,
                "collection reference history",
                standard_source_module.SOURCE_UNIVERSE_RECEIPT_VERSION,
            ),
            (
                self.portable_partition_decision_v2_id,
                "collection V2 partition",
                source_v2_module.PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION,
            ),
            (
                self.standard_partition_decision_id,
                "collection standard partition",
                standard_source_module.PORTABLE_PARTITION_DECISION_VERSION,
            ),
            (
                self.source_quarantine_policy_id,
                "collection quarantine policy",
                source_v2_module.QUARANTINE_POLICY_VERSION,
            ),
            (
                self.source_quarantine_receipt_id,
                "collection quarantine receipt",
                source_v2_module.QUARANTINE_RECEIPT_VERSION,
            ),
            (
                self.board_structure_policy_id,
                "collection BoardStructure policy",
                board_module.BOARD_STRUCTURE_POLICY_VERSION,
            ),
            (
                self.board_structure_metric_registry_id,
                "collection BoardStructure registry",
                board_module.BOARD_STRUCTURE_METRIC_REGISTRY_VERSION,
            ),
        ):
            _identifier(value, label, prefix=prefix)
        if (
            self.reference_history_universe_id
            != self.chronological_standard_universe_id
        ):
            raise BoardStructureChunkCollectionError(
                "collection history must be the chronological standard universe"
            )
        if self.derivation_stage != _DERIVATION_STAGE or type(
            self.derivation_stage
        ) is not str:
            raise BoardStructureChunkCollectionError(
                "collection derivation stage is unsupported"
            )
        for name in (
            "all_plan_chunks_consumed",
            "all_chunks_from_one_replay_carrier",
            "source_generation_rechecked_after_last_chunk",
        ):
            value = getattr(self, name)
            if type(value) is not bool or not value:
                raise BoardStructureChunkCollectionError(f"{name} must remain true")
        for name in (
            "chunk_membership_may_define_reference_history",
            "quarantine_exclusions_are_board_rows",
        ):
            value = getattr(self, name)
            if type(value) is not bool or value:
                raise BoardStructureChunkCollectionError(f"{name} must remain false")
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_CHUNK_COLLECTION_AUTHORITY_VERSION
        ):
            raise BoardStructureChunkCollectionError(
                "collection authority version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def authority_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_COLLECTION_AUTHORITY_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"authority_id": self.authority_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureChunkCollectionEntryV1:
    chunk_index: int
    chunk_receipt_v2_id: str
    standard_chunk_receipt_id: str
    portable_membership_id: str
    chunk_authority_id: str
    board_structure_chunk_evidence_id: str
    supporting_source_projection_id: str
    coverage_id: str
    member_source_game_ids_sha256: str
    player_game_key_sequence_sha256: str
    canonical_chunk_sha256: str
    canonical_chunk_byte_count: int
    game_count: int
    player_game_count: int
    supporting_bundle_count: int
    lineage_occurrence_count: int
    ply_count: int
    position_count: int
    quarantine_board_row_count: int
    contract_version: str = BOARD_STRUCTURE_CHUNK_COLLECTION_ENTRY_VERSION

    def __post_init__(self) -> None:
        _integer(
            self.chunk_index,
            "collection entry chunk index",
            minimum=0,
            maximum=MAX_COLLECTION_CHUNKS - 1,
        )
        for value, label, prefix in (
            (
                self.chunk_receipt_v2_id,
                "entry V2 chunk",
                source_v2_module.TARGET_CHUNK_RECEIPT_V2_VERSION,
            ),
            (
                self.standard_chunk_receipt_id,
                "entry standard chunk",
                standard_source_module.TARGET_CHUNK_RECEIPT_VERSION,
            ),
            (
                self.portable_membership_id,
                "entry portable membership",
                standard_source_module.PORTABLE_CHUNK_MEMBERSHIP_VERSION,
            ),
            (
                self.chunk_authority_id,
                "entry chunk authority",
                chunk_v2_module.BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION,
            ),
            (
                self.board_structure_chunk_evidence_id,
                "entry BoardStructure child",
                chunk_v2_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            ),
            (
                self.supporting_source_projection_id,
                "entry supporting projection",
                chunk_v1_module.CHUNK_SUPPORTING_SOURCE_PROJECTION_VERSION,
            ),
            (
                self.coverage_id,
                "entry BoardStructure coverage",
                board_module.BOARD_STRUCTURE_COVERAGE_VERSION,
            ),
        ):
            _identifier(value, label, prefix=prefix)
        for value, label in (
            (self.member_source_game_ids_sha256, "entry member digest"),
            (self.player_game_key_sequence_sha256, "entry player-game digest"),
            (self.canonical_chunk_sha256, "entry child byte digest"),
        ):
            _sha(value, label)
        for name, minimum, maximum in (
            (
                "canonical_chunk_byte_count",
                1,
                chunk_v2_module.MAX_CHUNK_ARTIFACT_BYTES_V2,
            ),
            ("game_count", 1, standard_source_module.DEFAULT_CHUNK_MAX_GAMES),
            (
                "player_game_count",
                2,
                2 * standard_source_module.DEFAULT_CHUNK_MAX_GAMES,
            ),
            (
                "supporting_bundle_count",
                1,
                standard_source_module.DEFAULT_CHUNK_MAX_BUNDLES,
            ),
            (
                "lineage_occurrence_count",
                1,
                standard_source_module.DEFAULT_CHUNK_MAX_LINEAGES,
            ),
            ("ply_count", 1, standard_source_module.DEFAULT_CHUNK_MAX_PLIES),
            (
                "position_count",
                1,
                standard_source_module.DEFAULT_CHUNK_MAX_POSITIONS,
            ),
            ("quarantine_board_row_count", 0, 0),
        ):
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        if self.player_game_count != 2 * self.game_count:
            raise BoardStructureChunkCollectionError(
                "collection entry is not reciprocal"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_CHUNK_COLLECTION_ENTRY_VERSION
        ):
            raise BoardStructureChunkCollectionError(
                "collection entry version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def entry_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_COLLECTION_ENTRY_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"entry_id": self.entry_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureChunkCollectionCoverageV1:
    source_plan_chunk_count: int
    catalogued_chunk_count: int
    source_plan_target_game_count: int
    catalogued_unique_target_game_count: int
    catalogued_player_game_count: int
    source_plan_target_lineage_occurrence_count: int
    catalogued_target_lineage_occurrence_count: int
    source_plan_target_ply_count: int
    catalogued_target_ply_count: int
    source_plan_target_position_count: int
    catalogued_target_position_count: int
    supporting_bundle_union_count: int
    supporting_bundle_union_sha256: str
    resolved_quarantine_group_count: int
    resolved_quarantine_lineage_occurrence_count: int
    quarantine_board_row_count: int
    total_chunk_canonical_byte_count: int
    ordered_target_source_game_ids_sha256: str
    ordered_player_game_key_sequence_sha256: str
    conservation_status: str
    contract_version: str = BOARD_STRUCTURE_CHUNK_COLLECTION_COVERAGE_VERSION

    def __post_init__(self) -> None:
        bounds = {
            "source_plan_chunk_count": MAX_COLLECTION_CHUNKS,
            "catalogued_chunk_count": MAX_COLLECTION_CHUNKS,
            "source_plan_target_game_count": MAX_COLLECTION_TARGET_GAMES,
            "catalogued_unique_target_game_count": MAX_COLLECTION_TARGET_GAMES,
            "catalogued_player_game_count": MAX_COLLECTION_PLAYER_GAMES,
            "source_plan_target_lineage_occurrence_count": MAX_COLLECTION_TARGET_LINEAGES,
            "catalogued_target_lineage_occurrence_count": MAX_COLLECTION_TARGET_LINEAGES,
            "source_plan_target_ply_count": MAX_COLLECTION_PLIES,
            "catalogued_target_ply_count": MAX_COLLECTION_PLIES,
            "source_plan_target_position_count": MAX_COLLECTION_POSITIONS,
            "catalogued_target_position_count": MAX_COLLECTION_POSITIONS,
            "supporting_bundle_union_count": source_v2_module.MAX_SOURCE_BUNDLES_V2,
            "resolved_quarantine_group_count": source_v2_module.MAX_QUARANTINE_GROUPS_V2,
            "resolved_quarantine_lineage_occurrence_count": source_v2_module.MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            "quarantine_board_row_count": 0,
            "total_chunk_canonical_byte_count": MAX_TOTAL_CHUNK_CANONICAL_BYTES,
        }
        required_positive = {
            "source_plan_chunk_count",
            "catalogued_chunk_count",
            "source_plan_target_game_count",
            "catalogued_unique_target_game_count",
            "catalogued_player_game_count",
            "source_plan_target_lineage_occurrence_count",
            "catalogued_target_lineage_occurrence_count",
            "source_plan_target_ply_count",
            "catalogued_target_ply_count",
            "source_plan_target_position_count",
            "catalogued_target_position_count",
            "supporting_bundle_union_count",
            "total_chunk_canonical_byte_count",
        }
        for name, maximum in bounds.items():
            _integer(
                getattr(self, name),
                name,
                minimum=1 if name in required_positive else 0,
                maximum=maximum,
            )
        for value, label in (
            (self.supporting_bundle_union_sha256, "supporting bundle union digest"),
            (self.ordered_target_source_game_ids_sha256, "ordered target digest"),
            (
                self.ordered_player_game_key_sequence_sha256,
                "ordered player-game digest",
            ),
        ):
            _sha(value, label)
        if (
            self.source_plan_chunk_count != self.catalogued_chunk_count
            or self.source_plan_target_game_count
            != self.catalogued_unique_target_game_count
            or self.source_plan_target_lineage_occurrence_count
            != self.catalogued_target_lineage_occurrence_count
            or self.source_plan_target_ply_count != self.catalogued_target_ply_count
            or self.source_plan_target_position_count
            != self.catalogued_target_position_count
            or self.catalogued_player_game_count
            != 2 * self.catalogued_unique_target_game_count
            or self.resolved_quarantine_lineage_occurrence_count
            < self.resolved_quarantine_group_count
            or self.quarantine_board_row_count != 0
        ):
            raise BoardStructureChunkCollectionError(
                "collection coverage does not conserve exact target resources"
            )
        if (
            type(self.conservation_status) is not str
            or self.conservation_status != _CONSERVATION_STATUS
        ):
            raise BoardStructureChunkCollectionError(
                "collection conservation status is unsupported"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_CHUNK_COLLECTION_COVERAGE_VERSION
        ):
            raise BoardStructureChunkCollectionError(
                "collection coverage version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_COLLECTION_COVERAGE_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self.coverage_id, **self._content_mapping()}


def _claim_boundary() -> dict[str, object]:
    return {
        "artifact_kind": "authenticated-complete-board-structure-v2-target-chunk-collection-receipt-v1",
        "board_structure_child_bodies_embedded": False,
        "calibration_or_training_rows_constructed": False,
        "catalogue_or_child_files_claimed_present": False,
        "chunk_membership_defines_temporal_reference_history": False,
        "chunks_are_execution_coverage_only": True,
        "coefficients_fitted": False,
        "complete_source_generation_rechecked_after_last_chunk": True,
        "complete_target_union_conserved": True,
        "database_writes": 0,
        "effective_sample_size_or_statistical_sufficiency_claimed": False,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "feature_dataset_or_model_artifact_constructed": False,
        "game_outcomes_openings_sessions_or_postgame_ratings_projected": False,
        "holdout_consumed": False,
        "local_paths_or_raw_source_rows_projected": False,
        "matchup_scores_or_probabilities_emitted": False,
        "network_requests": 0,
        "opening_or_session_facts_used_for_inclusion_or_measurement": False,
        "operational_availability_claimed": False,
        "outcome_or_postgame_rating_used_for_inclusion_or_measurement": False,
        "output_artifacts_written": False,
        "player_pair_day_or_concentration_counts_summed_across_chunks": False,
        "player_game_rows_embedded": False,
        "quarantine_exclusions_are_board_rows": False,
        "replayable_nontarget_and_adapter_excluded_groups_are_target_rows": False,
        "source_acquisition_performed": False,
        "source_database_or_raw_member_mutation": False,
        "source_plan_body_embedded": False,
        "statistical_aggregate_constructed": False,
        "style_quality_intent_psychology_or_causality_claimed": False,
        "temporal_portfolio_or_reference_history_materialized": False,
        "transfer_claimed": False,
    }


def _authority_from_plan(
    plan: CohortSourceChunkPlanV2,
) -> BoardStructureChunkCollectionAuthorityV1:
    source = plan.source_universe
    standard = source.chronological_standard_universe
    return BoardStructureChunkCollectionAuthorityV1(
        source_chunk_plan_v2_id=semantic_id(
            source_v2_module.SOURCE_CHUNK_PLAN_V2_VERSION,
            plan._unchecked_content_mapping(),
        ),
        full_source_universe_id=source._full_source_universe_id,
        chronological_standard_universe_id=standard.source_universe_id,
        reference_history_universe_id=standard.source_universe_id,
        portable_partition_decision_v2_id=plan.partition_decision._partition_decision_id,
        standard_partition_decision_id=(
            plan.partition_decision.standard_partition_decision.partition_decision_id
        ),
        source_quarantine_policy_id=source.quarantine_receipt.policy.policy_id,
        source_quarantine_receipt_id=(
            source_v2_module._structural_quarantine_receipt_id(
                source.quarantine_receipt
            )
        ),
        board_structure_policy_id=DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY.policy_id,
        board_structure_metric_registry_id=(
            DEFAULT_BOARD_STRUCTURE_METRIC_REGISTRY.registry_id
        ),
        derivation_stage=_DERIVATION_STAGE,
        all_plan_chunks_consumed=True,
        all_chunks_from_one_replay_carrier=True,
        source_generation_rechecked_after_last_chunk=True,
        chunk_membership_may_define_reference_history=False,
        quarantine_exclusions_are_board_rows=False,
    )


def _planned_totals(plan: CohortSourceChunkPlanV2) -> dict[str, int]:
    chunks = tuple(item.standard_chunk_receipt for item in plan.chunks)
    return {
        "chunks": len(chunks),
        "games": sum(item.game_count for item in chunks),
        "player_games": 2 * sum(item.game_count for item in chunks),
        "lineages": sum(item.lineage_count for item in chunks),
        "plies": sum(item.ply_count for item in chunks),
        "positions": sum(item.position_count for item in chunks),
    }


def _enforce_policy_plan_caps(
    plan: CohortSourceChunkPlanV2,
    policy: BoardStructureChunkCollectionPolicyV1,
) -> dict[str, int]:
    totals = _planned_totals(plan)
    for name, policy_name in (
        ("chunks", "maximum_chunk_count"),
        ("games", "maximum_target_game_count"),
        ("player_games", "maximum_player_game_count"),
        ("lineages", "maximum_target_lineage_occurrence_count"),
        ("plies", "maximum_total_ply_count"),
        ("positions", "maximum_total_position_count"),
    ):
        if totals[name] > getattr(policy, policy_name):
            raise BoardStructureChunkCollectionError(
                f"collection source plan exceeds {policy_name}"
            )
    return totals


@dataclass(frozen=True, slots=True)
class BoardStructureChunkCollectionReceiptV1:
    policy: BoardStructureChunkCollectionPolicyV1
    authority: BoardStructureChunkCollectionAuthorityV1
    entries: tuple[BoardStructureChunkCollectionEntryV1, ...]
    coverage: BoardStructureChunkCollectionCoverageV1
    manifest_path: Path = field(repr=False, compare=False)
    source_plan: CohortSourceChunkPlanV2 = field(repr=False, compare=False)
    contract_version: str = BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION

    def __post_init__(self) -> None:
        try:
            _validated(
                self.policy,
                BoardStructureChunkCollectionPolicyV1,
                "collection policy",
            )
            _validated(
                self.authority,
                BoardStructureChunkCollectionAuthorityV1,
                "collection authority",
            )
            _validated(
                self.coverage,
                BoardStructureChunkCollectionCoverageV1,
                "collection coverage",
            )
            _validated(self.source_plan, CohortSourceChunkPlanV2, "collection source plan")
            path = source_v2_module._canonical_manifest_path(self.manifest_path)
            if path != self.manifest_path:
                raise BoardStructureChunkCollectionError(
                    "collection manifest path must be canonical absolute"
                )
            if (
                type(self.entries) is not tuple
                or not 1 <= len(self.entries) <= self.policy.maximum_chunk_count
            ):
                raise BoardStructureChunkCollectionError(
                    "collection entry count is outside policy"
                )
            for item in self.entries:
                _validated(item, BoardStructureChunkCollectionEntryV1, "collection entry")
            if tuple(item.chunk_index for item in self.entries) != tuple(
                range(len(self.entries))
            ) or len({item.entry_id for item in self.entries}) != len(self.entries):
                raise BoardStructureChunkCollectionError(
                    "collection entries are not contiguous and unique"
                )
            plan = self.source_plan
            _enforce_policy_plan_caps(plan, self.policy)
            if self.authority != _authority_from_plan(plan):
                raise BoardStructureChunkCollectionError(
                    "collection authority differs from its structural source plan"
                )
            if len(self.entries) != len(plan.chunks):
                raise BoardStructureChunkCollectionError(
                    "collection entries differ from source plan chunk count"
                )
            for entry, outer in zip(self.entries, plan.chunks, strict=True):
                standard = outer.standard_chunk_receipt
                if (
                    entry.chunk_index != outer.chunk_index
                    or entry.chunk_receipt_v2_id != outer._chunk_receipt_id
                    or entry.standard_chunk_receipt_id != standard.chunk_receipt_id
                    or entry.portable_membership_id != outer.portable_membership_id
                    or entry.member_source_game_ids_sha256
                    != _digest(list(standard.member_source_game_ids))
                    or entry.game_count != standard.game_count
                    or entry.player_game_count != 2 * standard.game_count
                    or entry.supporting_bundle_count != standard.bundle_count
                    or entry.lineage_occurrence_count != standard.lineage_count
                    or entry.ply_count != standard.ply_count
                    or entry.position_count != standard.position_count
                    or entry.quarantine_board_row_count != 0
                ):
                    raise BoardStructureChunkCollectionError(
                        "collection entry differs from exact source plan chunk"
                    )
            totals = _planned_totals(plan)
            flattened_targets = tuple(
                source_game_id
                for item in plan.chunks
                for source_game_id in item.standard_chunk_receipt.member_source_game_ids
            )
            if len(set(flattened_targets)) != len(flattened_targets):
                raise BoardStructureChunkCollectionError(
                    "collection source plan target chunks overlap"
                )
            expected_target_order = tuple(
                item.source_game_id
                for item in (
                    plan.partition_decision.standard_partition_decision.members
                )
                if item.target_status == "target"
            )
            if flattened_targets != expected_target_order:
                raise BoardStructureChunkCollectionError(
                    "collection target union differs from exact ordered partition"
                )
            coverage = self.coverage
            if (
                coverage.source_plan_chunk_count != totals["chunks"]
                or coverage.catalogued_chunk_count != len(self.entries)
                or coverage.source_plan_target_game_count != totals["games"]
                or coverage.catalogued_unique_target_game_count
                != sum(item.game_count for item in self.entries)
                or coverage.catalogued_player_game_count
                != sum(item.player_game_count for item in self.entries)
                or coverage.source_plan_target_lineage_occurrence_count
                != totals["lineages"]
                or coverage.catalogued_target_lineage_occurrence_count
                != sum(item.lineage_occurrence_count for item in self.entries)
                or coverage.source_plan_target_ply_count != totals["plies"]
                or coverage.catalogued_target_ply_count
                != sum(item.ply_count for item in self.entries)
                or coverage.source_plan_target_position_count != totals["positions"]
                or coverage.catalogued_target_position_count
                != sum(item.position_count for item in self.entries)
                or coverage.total_chunk_canonical_byte_count
                != sum(item.canonical_chunk_byte_count for item in self.entries)
                or coverage.ordered_target_source_game_ids_sha256
                != _digest(list(flattened_targets))
                or coverage.resolved_quarantine_group_count
                != plan.source_universe.coverage.resolved_quarantine_group_count
                or coverage.resolved_quarantine_lineage_occurrence_count
                != plan.source_universe.coverage.resolved_quarantine_lineage_occurrence_count
                or coverage.quarantine_board_row_count != 0
            ):
                raise BoardStructureChunkCollectionError(
                    "collection coverage differs from entries or source plan"
                )
            if (
                coverage.total_chunk_canonical_byte_count
                > self.policy.maximum_total_chunk_canonical_bytes
            ):
                raise BoardStructureChunkCollectionError(
                    "collection child bytes exceed policy"
                )
            if (
                type(self.contract_version) is not str
                or self.contract_version
                != BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION
            ):
                raise BoardStructureChunkCollectionError(
                    "collection receipt version is unsupported"
                )
            _, raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
                "receipt_id",
                self._unchecked_content_mapping(),
            )
            if (
                not 1 <= len(raw) <= MAX_COLLECTION_RECEIPT_BYTES
                or len(raw) > self.policy.maximum_collection_receipt_bytes
            ):
                raise BoardStructureChunkCollectionError(
                    "collection receipt exceeds its byte cap"
                )
        except BoardStructureChunkCollectionError:
            raise
        except DomainValidationError as exc:
            raise BoardStructureChunkCollectionError(
                "collection receipt is invalid"
            ) from exc
        except (
            AttributeError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureChunkCollectionError(
                "collection receipt is structurally invalid"
            ) from exc

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "authority": self.authority._mapping(),
            "claim_boundary": _claim_boundary(),
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "entries": [item._mapping() for item in self.entries],
            "policy": self.policy.to_mapping(),
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_board_structure_chunk_collection_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
                "receipt_id",
                current,
            )
            _, rebuilt_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
                "receipt_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_raw != rebuilt_raw:
                raise BoardStructureChunkCollectionError(
                    "collection differs from complete fresh source replay"
                )
            return current
        except BoardStructureChunkCollectionError:
            raise
        except (
            AttributeError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureChunkCollectionError(
                "collection receipt is structurally invalid"
            ) from exc

    @property
    def receipt_id(self) -> str:
        return semantic_id(
            BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "receipt_id": semantic_id(
                BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
                content,
            ),
            **content,
        }


def _build_board_structure_chunk_collection_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureChunkCollectionPolicyV1,
) -> BoardStructureChunkCollectionReceiptV1:
    if type(policy) is not BoardStructureChunkCollectionPolicyV1:
        raise BoardStructureChunkCollectionError(
            "collection builder requires exact collection policy"
        )
    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureChunkCollectionError(
            "collection builder requires exact V2 source plan"
        )
    try:
        policy.__post_init__()
        source_plan.__post_init__()
        path = source_v2_module._canonical_manifest_path(manifest_path)
        _enforce_policy_plan_caps(source_plan, policy)
    except BoardStructureChunkCollectionError:
        raise
    except (DomainValidationError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            "collection policy, source plan, or manifest path is invalid"
        ) from exc

    try:
        initial = source_v2_module._snapshot_manifest_and_generations(path)
        prepared = _prepare_board_structure_chunk_replay_v2_from_file(
            path,
            source_plan=source_plan,
            policy=DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
    except (DomainValidationError, OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            "collection source replay preparation failed"
        ) from exc

    fresh_plan = prepared.source_plan
    _enforce_policy_plan_caps(fresh_plan, policy)
    authority = _authority_from_plan(fresh_plan)
    entries: list[BoardStructureChunkCollectionEntryV1] = []
    target_ids: list[str] = []
    player_game_keys: list[list[str]] = []
    supporting_bundle_ids: set[str] = set()
    seen_targets: set[str] = set()
    total_chunk_bytes = 0
    quarantine_ids = set(prepared.quarantine_source_game_ids)

    for expected_index, outer in enumerate(fresh_plan.chunks):
        if outer.chunk_index != expected_index:
            raise BoardStructureChunkCollectionError(
                "collection source chunks are not contiguous"
            )
        try:
            child = _derive_board_structure_chunk_exposure_v2_from_prepared(
                prepared,
                chunk_receipt_v2_id=outer._chunk_receipt_id,
            )
            _validated(
                child,
                chunk_v2_module.BoardStructureChunkExposureEvidenceV2,
                "collection derived child",
            )
            child_evidence_id, child_raw = _identified_canonical_json_bytes(
                chunk_v2_module.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                "evidence_id",
                child._unchecked_content_mapping(),
            )
        except (DomainValidationError, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise BoardStructureChunkCollectionError(
                "collection child derivation failed"
            ) from exc
        standard = outer.standard_chunk_receipt
        members = tuple(child.chunk_authority.member_source_game_ids)
        if members != standard.member_source_game_ids:
            raise BoardStructureChunkCollectionError(
                "collection child membership differs from source plan"
            )
        if seen_targets.intersection(members):
            raise BoardStructureChunkCollectionError(
                "collection child target chunks overlap"
            )
        seen_targets.update(members)
        target_ids.extend(members)
        if quarantine_ids.intersection(members):
            raise BoardStructureChunkCollectionError(
                "quarantine exclusion entered collection membership"
            )
        rows_by_game: dict[str, list[object]] = {}
        child_keys: list[list[str]] = []
        for row in child.player_games:
            if row.source_game_id in quarantine_ids or any(
                lineage.source_game_id in quarantine_ids
                for lineage in row.source_lineages
            ):
                raise BoardStructureChunkCollectionError(
                    "quarantine exclusion entered a collection Board row or lineage"
                )
            rows_by_game.setdefault(row.source_game_id, []).append(row)
            key = [row.source_game_id, row.player_color, row._structural_id]
            child_keys.append(key)
            player_game_keys.append(key)
        if tuple(rows_by_game) != members or any(
            tuple(row.player_color for row in rows_by_game[source_game_id])
            != ("black", "white")
            for source_game_id in members
        ):
            raise BoardStructureChunkCollectionError(
                "collection child rows are not exact reciprocal membership"
            )
        projected_bundle_ids = {
            bundle.bundle_projection_id
            for bundle in child.supporting_source_projection.supporting_bundles
        }
        supporting_bundle_ids.update(projected_bundle_ids)
        total_chunk_bytes += len(child_raw)
        if total_chunk_bytes > policy.maximum_total_chunk_canonical_bytes:
            raise BoardStructureChunkCollectionError(
                "collection child canonical bytes exceed policy"
            )
        entry = BoardStructureChunkCollectionEntryV1(
            chunk_index=expected_index,
            chunk_receipt_v2_id=outer._chunk_receipt_id,
            standard_chunk_receipt_id=standard.chunk_receipt_id,
            portable_membership_id=outer.portable_membership_id,
            chunk_authority_id=child.chunk_authority.authority_id,
            board_structure_chunk_evidence_id=child_evidence_id,
            supporting_source_projection_id=(
                child.supporting_source_projection.projection_id
            ),
            coverage_id=child.coverage.coverage_id,
            member_source_game_ids_sha256=_digest(list(members)),
            player_game_key_sequence_sha256=_digest(child_keys),
            canonical_chunk_sha256=hashlib.sha256(child_raw).hexdigest(),
            canonical_chunk_byte_count=len(child_raw),
            game_count=child.coverage.admitted_game_count,
            player_game_count=child.coverage.player_game_count,
            supporting_bundle_count=child.coverage.source_bundle_count,
            lineage_occurrence_count=child.coverage.source_game_lineage_count,
            ply_count=child.coverage.total_ply_count,
            position_count=child.coverage.total_position_count,
            quarantine_board_row_count=0,
        )
        entries.append(entry)
        # Keep only compact keys/commitments across iterations.  In
        # particular, Python loop variables would otherwise retain the final
        # heavyweight player-game row until the next child had been built.
        del (
            child_keys,
            child_raw,
            child,
            rows_by_game,
            projected_bundle_ids,
            standard,
            members,
            row,
            key,
        )

    try:
        final = source_v2_module._snapshot_manifest_and_generations(path)
    except (DomainValidationError, OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            "collection final source generation snapshot failed"
        ) from exc
    if (
        final.manifest_bytes != initial.manifest_bytes
        or final.generation_rows != initial.generation_rows
    ):
        raise BoardStructureChunkCollectionError(
            "manifest or source generation changed during collection derivation"
        )

    standard_partition = (
        fresh_plan.partition_decision.standard_partition_decision
    )
    expected_targets = tuple(
        item.source_game_id
        for item in standard_partition.members
        if item.target_status == "target"
    )
    outside_target_ids = {
        item.source_game_id
        for item in standard_partition.members
        if item.target_status != "target"
    }
    if (
        tuple(target_ids) != expected_targets
        or seen_targets != set(expected_targets)
        or seen_targets & outside_target_ids
        or seen_targets & quarantine_ids
        or len({tuple(item) for item in player_game_keys})
        != len(player_game_keys)
    ):
        raise BoardStructureChunkCollectionError(
            "collection target or reciprocal-key concatenation is not exact and disjoint"
        )
    totals = _planned_totals(fresh_plan)
    typed_entries = tuple(entries)
    coverage = BoardStructureChunkCollectionCoverageV1(
        source_plan_chunk_count=len(fresh_plan.chunks),
        catalogued_chunk_count=len(typed_entries),
        source_plan_target_game_count=totals["games"],
        catalogued_unique_target_game_count=len(seen_targets),
        catalogued_player_game_count=len(player_game_keys),
        source_plan_target_lineage_occurrence_count=totals["lineages"],
        catalogued_target_lineage_occurrence_count=sum(
            item.lineage_occurrence_count for item in typed_entries
        ),
        source_plan_target_ply_count=totals["plies"],
        catalogued_target_ply_count=sum(item.ply_count for item in typed_entries),
        source_plan_target_position_count=totals["positions"],
        catalogued_target_position_count=sum(
            item.position_count for item in typed_entries
        ),
        supporting_bundle_union_count=len(supporting_bundle_ids),
        supporting_bundle_union_sha256=_digest(sorted(supporting_bundle_ids)),
        resolved_quarantine_group_count=(
            fresh_plan.source_universe.coverage.resolved_quarantine_group_count
        ),
        resolved_quarantine_lineage_occurrence_count=(
            fresh_plan.source_universe.coverage.resolved_quarantine_lineage_occurrence_count
        ),
        quarantine_board_row_count=0,
        total_chunk_canonical_byte_count=total_chunk_bytes,
        ordered_target_source_game_ids_sha256=_digest(target_ids),
        ordered_player_game_key_sequence_sha256=_digest(player_game_keys),
        conservation_status=_CONSERVATION_STATUS,
    )
    return BoardStructureChunkCollectionReceiptV1(
        policy=policy,
        authority=authority,
        entries=typed_entries,
        coverage=coverage,
        manifest_path=path,
        source_plan=source_plan,
    )


def build_board_structure_chunk_collection_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureChunkCollectionPolicyV1 = (
        DEFAULT_BOARD_STRUCTURE_CHUNK_COLLECTION_POLICY_V1
    ),
) -> BoardStructureChunkCollectionReceiptV1:
    """Build one compact receipt for all fixed BoardStructure V2 chunks."""

    return _build_board_structure_chunk_collection_from_file(
        manifest_path,
        source_plan=source_plan,
        policy=policy,
    )


def render_board_structure_chunk_collection_bytes(
    value: BoardStructureChunkCollectionReceiptV1,
) -> bytes:
    """Fresh-replay and canonically render a complete collection receipt."""

    if type(value) is not BoardStructureChunkCollectionReceiptV1:
        raise BoardStructureChunkCollectionError(
            "collection render requires exact typed receipt"
        )
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            "receipt_id",
            content,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            "collection receipt cannot be canonically rendered"
        ) from exc
    if (
        not 1 <= len(raw) <= MAX_COLLECTION_RECEIPT_BYTES
        or len(raw) > value.policy.maximum_collection_receipt_bytes
    ):
        raise BoardStructureChunkCollectionError(
            "collection receipt exceeds its byte cap"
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
                raise BoardStructureChunkCollectionError(
                    "collection JSON exceeds depth bound"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureChunkCollectionError(
                    "collection bytes are not valid JSON"
                )
    if depth != 0 or in_string:
        raise BoardStructureChunkCollectionError(
            "collection bytes are not valid JSON"
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureChunkCollectionError(
                f"collection JSON duplicates key: {key}"
            )
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise BoardStructureChunkCollectionError(
            "collection JSON integer exceeds digit bound"
        )
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureChunkCollectionError(
        "collection JSON floats are unsupported"
    )


def _reject_constant(value: str) -> object:
    raise BoardStructureChunkCollectionError(
        f"collection JSON constant is unsupported: {value}"
    )


def _bounded_tree(value: object) -> None:
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is str:
        _text(value, "collection text")
        return
    if type(value) is list:
        if len(value) > MAX_COLLECTION_PLAYER_GAMES:
            raise BoardStructureChunkCollectionError(
                "collection list exceeds bound"
            )
        for item in value:
            _bounded_tree(item)
        return
    if type(value) is dict:
        if len(value) > 128:
            raise BoardStructureChunkCollectionError(
                "collection object exceeds bound"
            )
        for key, item in value.items():
            _text(key, "collection key", maximum=256)
            _bounded_tree(item)
        return
    raise BoardStructureChunkCollectionError(
        "collection contains an unsupported primitive"
    )


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureChunkCollectionError(
            f"{label} has an unsupported schema"
        )
    return value


def _construct_compact_dto(
    value: object,
    dto_type: type,
    id_key: str,
    label: str,
) -> object:
    expected = {item.name for item in fields(dto_type)} | {id_key}
    mapping = _exact_mapping(value, expected, label)
    kwargs = {item.name: mapping[item.name] for item in fields(dto_type)}
    try:
        rebuilt = dto_type(**kwargs)
        if dto_type is BoardStructureChunkCollectionPolicyV1:
            rebuilt_mapping = rebuilt.to_mapping()
        else:
            rebuilt_mapping = rebuilt._mapping()
    except (DomainValidationError, TypeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            f"{label} fails exact DTO construction"
        ) from exc
    if rebuilt_mapping != mapping:
        raise BoardStructureChunkCollectionError(
            f"{label} is not the canonical DTO mapping"
        )
    return rebuilt


def _preflight_root(
    root: dict[str, object],
) -> BoardStructureChunkCollectionPolicyV1:
    if root["contract_version"] != BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION:
        raise BoardStructureChunkCollectionError(
            "collection root version is unsupported"
        )
    _identifier(
        root["receipt_id"],
        "collection receipt ID",
        prefix=BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
    )
    policy = _construct_compact_dto(
        root["policy"],
        BoardStructureChunkCollectionPolicyV1,
        "policy_id",
        "collection policy",
    )
    if type(policy) is not BoardStructureChunkCollectionPolicyV1:
        raise BoardStructureChunkCollectionError("collection policy is invalid")
    _construct_compact_dto(
        root["authority"],
        BoardStructureChunkCollectionAuthorityV1,
        "authority_id",
        "collection authority",
    )
    entries = root["entries"]
    if type(entries) is not list or not 1 <= len(entries) <= policy.maximum_chunk_count:
        raise BoardStructureChunkCollectionError(
            "collection serialized entry count is outside policy"
        )
    typed_entries: list[BoardStructureChunkCollectionEntryV1] = []
    for index, entry in enumerate(entries):
        rebuilt = _construct_compact_dto(
            entry,
            BoardStructureChunkCollectionEntryV1,
            "entry_id",
            f"collection entry[{index}]",
        )
        if rebuilt.chunk_index != index:  # type: ignore[union-attr]
            raise BoardStructureChunkCollectionError(
                "collection serialized entries are not contiguous"
            )
        typed_entries.append(rebuilt)  # type: ignore[arg-type]
    coverage = _construct_compact_dto(
        root["coverage"],
        BoardStructureChunkCollectionCoverageV1,
        "coverage_id",
        "collection coverage",
    )
    if type(coverage) is not BoardStructureChunkCollectionCoverageV1:
        raise BoardStructureChunkCollectionError(
            "collection serialized coverage is invalid"
        )
    entry_totals = {
        "games": sum(item.game_count for item in typed_entries),
        "player_games": sum(item.player_game_count for item in typed_entries),
        "lineages": sum(item.lineage_occurrence_count for item in typed_entries),
        "plies": sum(item.ply_count for item in typed_entries),
        "positions": sum(item.position_count for item in typed_entries),
        "bytes": sum(item.canonical_chunk_byte_count for item in typed_entries),
        "quarantine_rows": sum(
            item.quarantine_board_row_count for item in typed_entries
        ),
    }
    if (
        coverage.catalogued_chunk_count != len(entries)
        or coverage.source_plan_chunk_count != len(entries)
        or coverage.source_plan_target_game_count != entry_totals["games"]
        or coverage.catalogued_unique_target_game_count != entry_totals["games"]
        or coverage.catalogued_player_game_count != entry_totals["player_games"]
        or coverage.source_plan_target_lineage_occurrence_count
        != entry_totals["lineages"]
        or coverage.catalogued_target_lineage_occurrence_count
        != entry_totals["lineages"]
        or coverage.source_plan_target_ply_count != entry_totals["plies"]
        or coverage.catalogued_target_ply_count != entry_totals["plies"]
        or coverage.source_plan_target_position_count != entry_totals["positions"]
        or coverage.catalogued_target_position_count != entry_totals["positions"]
        or coverage.total_chunk_canonical_byte_count != entry_totals["bytes"]
        or coverage.quarantine_board_row_count != entry_totals["quarantine_rows"]
    ):
        raise BoardStructureChunkCollectionError(
            "collection serialized additive conservation is inexact"
        )
    for total_name, maximum in (
        ("games", policy.maximum_target_game_count),
        ("player_games", policy.maximum_player_game_count),
        ("lineages", policy.maximum_target_lineage_occurrence_count),
        ("plies", policy.maximum_total_ply_count),
        ("positions", policy.maximum_total_position_count),
        ("bytes", policy.maximum_total_chunk_canonical_bytes),
    ):
        if entry_totals[total_name] > maximum:
            raise BoardStructureChunkCollectionError(
                f"collection serialized {total_name} exceeds embedded policy"
            )
    if root["claim_boundary"] != _claim_boundary():
        raise BoardStructureChunkCollectionError(
            "collection claim boundary is invalid"
        )
    content = {key: value for key, value in root.items() if key != "receipt_id"}
    if root["receipt_id"] != semantic_id(
        BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
        content,
    ):
        raise BoardStructureChunkCollectionError(
            "collection receipt identity is invalid"
        )
    return policy


def validate_board_structure_chunk_collection_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
    source_plan: CohortSourceChunkPlanV2,
) -> BoardStructureChunkCollectionReceiptV1:
    """Bound and preflight canonical bytes, then fresh-replay the collection."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_COLLECTION_RECEIPT_BYTES:
        raise BoardStructureChunkCollectionError(
            "collection bytes are missing or excessive"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureChunkCollectionError(
            "collection bytes must be UTF-8"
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
    except BoardStructureChunkCollectionError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureChunkCollectionError(
            "collection bytes are not valid bounded JSON"
        ) from None
    root = _exact_mapping(
        payload,
        {
            "authority",
            "claim_boundary",
            "contract_version",
            "coverage",
            "entries",
            "policy",
            "receipt_id",
        },
        "collection root",
    )
    _bounded_tree(root)
    try:
        canonical_preflight = canonical_json(root).encode("utf-8") + b"\n"
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureChunkCollectionError(
            "collection bytes cannot be canonically encoded"
        ) from exc
    if raw != canonical_preflight:
        raise BoardStructureChunkCollectionError(
            "collection bytes are not canonical"
        )
    policy = _preflight_root(root)
    if len(raw) > policy.maximum_collection_receipt_bytes:
        raise BoardStructureChunkCollectionError(
            "collection bytes exceed embedded policy"
        )
    rebuilt = _build_board_structure_chunk_collection_from_file(
        manifest_path,
        source_plan=source_plan,
        policy=policy,
    )
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "receipt_id": semantic_id(
            BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
            content,
        ),
        **content,
    }
    if root != expected:
        raise BoardStructureChunkCollectionError(
            "collection bytes differ from complete fresh source replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_CHUNK_COLLECTION_RECEIPT_VERSION,
        "receipt_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureChunkCollectionError(
            "collection bytes are not canonical"
        )
    return rebuilt


__all__ = [
    "BoardStructureChunkCollectionAuthorityV1",
    "BoardStructureChunkCollectionCoverageV1",
    "BoardStructureChunkCollectionEntryV1",
    "BoardStructureChunkCollectionError",
    "BoardStructureChunkCollectionPolicyV1",
    "BoardStructureChunkCollectionReceiptV1",
    "build_board_structure_chunk_collection_from_file",
    "render_board_structure_chunk_collection_bytes",
    "validate_board_structure_chunk_collection_bytes",
]
