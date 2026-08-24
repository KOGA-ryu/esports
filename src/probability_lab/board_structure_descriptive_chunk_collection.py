"""Compact conservation receipt for every descriptive BoardStructure chunk.

One complete V2 source replay carrier serves every fixed BoardStructure target
chunk.  Each exact Board child is projected through the frozen descriptive
adapter, committed by canonical identity and digest, then released.  The root
contains no child body, source-plan body, path, statistical aggregate, or
temporal-history materialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
from pathlib import Path
import re
from typing import Final

from probability_lab import board_structure_chunk_collection as board_collection
from probability_lab import board_structure_chunk_exposure_v2 as board_chunk
from probability_lab import board_structure_descriptive_chunk as descriptive_chunk
from probability_lab import board_structure_descriptive_observations as descriptive
from probability_lab import cohort_source_universe as source_v1
from probability_lab import cohort_source_universe_v2 as source_v2
from probability_lab.board_structure_chunk_collection import (
    BoardStructureChunkCollectionAuthorityV1,
)
from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    canonical_json,
    semantic_id,
)
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError


_prepare_board_structure_chunk_replay_v2_from_file = (
    board_chunk._prepare_board_structure_chunk_replay_v2_from_file
)
_derive_board_structure_chunk_exposure_v2_from_prepared = (
    board_chunk._derive_board_structure_chunk_exposure_v2_from_prepared
)
_derive_board_structure_descriptive_chunk_from_exact_upstream = (
    descriptive_chunk._derive_board_structure_descriptive_chunk_from_exact_upstream
)
_snapshot_manifest_and_generations = source_v2._snapshot_manifest_and_generations


BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-collection-policy-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_AUTHORITY_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-collection-authority-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_ENTRY_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-collection-entry-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_COVERAGE_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-collection-coverage-v1"
)
BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION: Final = (
    "chess-board-structure-descriptive-chunk-collection-receipt-v1"
)

MAX_COLLECTION_CHUNKS: Final = 64
MAX_COLLECTION_TARGET_GAMES: Final = 5_000
MAX_COLLECTION_PLAYER_GAMES: Final = 10_000
REQUIRED_MEASUREMENTS_PER_PLAYER_GAME: Final = 39
MAX_COLLECTION_MEASUREMENTS: Final = 390_000
MAX_TOTAL_BOARD_CHUNK_CANONICAL_BYTES: Final = 512 * 1024 * 1024
MAX_TOTAL_DESCRIPTIVE_CHUNK_CANONICAL_BYTES: Final = 512 * 1024 * 1024
MAX_COLLECTION_RECEIPT_BYTES: Final = 1 * 1024 * 1024
MAX_JSON_DEPTH: Final = 32
MAX_JSON_INTEGER_DIGITS: Final = 19
MAX_TEXT_BYTES: Final = 1_024

_DERIVATION_STAGE: Final = (
    "after-one-complete-v2-board-replay-before-all-descriptive-chunk-projections-v1"
)
_CONSERVATION_STATUS: Final = (
    "exact-no-missing-duplicate-or-extra-descriptive-targets-v1"
)
_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")


class BoardStructureDescriptiveChunkCollectionError(DomainValidationError):
    """A descriptive chunk collection cannot support its replay claim."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES) -> str:
    if type(value) is not str:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is not bounded canonical text"
        )
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is not bounded canonical text"
        ) from exc
    if (
        not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(encoded) > maximum
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is not bounded canonical text"
        )
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is malformed"
        )
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is malformed"
        )
    return text


def _sha(value: object, label: str) -> str:
    text = _text(value, label, maximum=64)
    if _SHA_RE.fullmatch(text) is None:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is not SHA-256"
        )
    return text


def _validated(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} must be exact {expected.__name__}"
        )
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except BoardStructureDescriptiveChunkCollectionError:
        raise
    except DomainValidationError as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is invalid"
        ) from exc
    except (
        AttributeError,
        KeyError,
        StopIteration,
        TypeError,
        UnicodeEncodeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is structurally invalid"
        ) from exc
    return value


def _digest(payload: object) -> str:
    try:
        raw = canonical_json(payload).encode("utf-8")
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection digest payload is not canonical"
        ) from exc
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkCollectionPolicyV1:
    maximum_chunk_count: int = MAX_COLLECTION_CHUNKS
    maximum_target_game_count: int = MAX_COLLECTION_TARGET_GAMES
    maximum_player_game_count: int = MAX_COLLECTION_PLAYER_GAMES
    required_measurements_per_player_game: int = (
        REQUIRED_MEASUREMENTS_PER_PLAYER_GAME
    )
    maximum_measurement_count: int = MAX_COLLECTION_MEASUREMENTS
    maximum_total_board_chunk_canonical_bytes: int = (
        MAX_TOTAL_BOARD_CHUNK_CANONICAL_BYTES
    )
    maximum_total_descriptive_chunk_canonical_bytes: int = (
        MAX_TOTAL_DESCRIPTIVE_CHUNK_CANONICAL_BYTES
    )
    maximum_collection_receipt_bytes: int = MAX_COLLECTION_RECEIPT_BYTES
    contract_version: str = (
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_VERSION
    )

    def __post_init__(self) -> None:
        for name, maximum in (
            ("maximum_chunk_count", MAX_COLLECTION_CHUNKS),
            ("maximum_target_game_count", MAX_COLLECTION_TARGET_GAMES),
            ("maximum_player_game_count", MAX_COLLECTION_PLAYER_GAMES),
            ("maximum_measurement_count", MAX_COLLECTION_MEASUREMENTS),
            (
                "maximum_total_board_chunk_canonical_bytes",
                MAX_TOTAL_BOARD_CHUNK_CANONICAL_BYTES,
            ),
            (
                "maximum_total_descriptive_chunk_canonical_bytes",
                MAX_TOTAL_DESCRIPTIVE_CHUNK_CANONICAL_BYTES,
            ),
            (
                "maximum_collection_receipt_bytes",
                MAX_COLLECTION_RECEIPT_BYTES,
            ),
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
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_VERSION
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection policy version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_VERSION,
            self._content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, **self._content_mapping()}


_DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_V1: Final = (
    BoardStructureDescriptiveChunkCollectionPolicyV1()
)


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkCollectionAuthorityV1:
    upstream_board_chunk_collection_authority: (
        BoardStructureChunkCollectionAuthorityV1
    )
    descriptive_chunk_policy_id: str
    descriptive_metric_registry_id: str
    derivation_stage: str
    all_plan_chunks_consumed: bool
    all_chunks_from_one_replay_carrier: bool
    source_generation_rechecked_after_last_chunk: bool
    chunk_membership_may_define_reference_history: bool
    target_game_vectors_are_same_game_pregame_features: bool
    quarantine_exclusions_are_descriptive_vectors: bool
    child_bodies_embedded: bool
    contract_version: str = (
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_AUTHORITY_VERSION
    )

    def __post_init__(self) -> None:
        _validated(
            self.upstream_board_chunk_collection_authority,
            BoardStructureChunkCollectionAuthorityV1,
            "upstream BoardStructure collection authority",
        )
        _identifier(
            self.descriptive_chunk_policy_id,
            "descriptive child policy",
            prefix=descriptive_chunk.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_VERSION,
        )
        _identifier(
            self.descriptive_metric_registry_id,
            "descriptive metric registry",
            prefix=descriptive.METRIC_REGISTRY_VERSION,
        )
        if (
            self.descriptive_chunk_policy_id
            != descriptive_chunk._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1.policy_id
            or self.descriptive_metric_registry_id
            != descriptive.DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection child policy or registry is unsupported"
            )
        if type(self.derivation_stage) is not str or self.derivation_stage != _DERIVATION_STAGE:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection derivation stage is unsupported"
            )
        for name in (
            "all_plan_chunks_consumed",
            "all_chunks_from_one_replay_carrier",
            "source_generation_rechecked_after_last_chunk",
        ):
            value = getattr(self, name)
            if type(value) is not bool or not value:
                raise BoardStructureDescriptiveChunkCollectionError(
                    f"{name} must remain true"
                )
        for name in (
            "chunk_membership_may_define_reference_history",
            "target_game_vectors_are_same_game_pregame_features",
            "quarantine_exclusions_are_descriptive_vectors",
            "child_bodies_embedded",
        ):
            value = getattr(self, name)
            if type(value) is not bool or value:
                raise BoardStructureDescriptiveChunkCollectionError(
                    f"{name} must remain false"
                )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_AUTHORITY_VERSION
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection authority version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "all_chunks_from_one_replay_carrier": self.all_chunks_from_one_replay_carrier,
            "all_plan_chunks_consumed": self.all_plan_chunks_consumed,
            "child_bodies_embedded": self.child_bodies_embedded,
            "chunk_membership_may_define_reference_history": self.chunk_membership_may_define_reference_history,
            "contract_version": self.contract_version,
            "derivation_stage": self.derivation_stage,
            "descriptive_chunk_policy_id": self.descriptive_chunk_policy_id,
            "descriptive_metric_registry_id": self.descriptive_metric_registry_id,
            "quarantine_exclusions_are_descriptive_vectors": self.quarantine_exclusions_are_descriptive_vectors,
            "source_generation_rechecked_after_last_chunk": self.source_generation_rechecked_after_last_chunk,
            "target_game_vectors_are_same_game_pregame_features": self.target_game_vectors_are_same_game_pregame_features,
            "upstream_board_chunk_collection_authority": self.upstream_board_chunk_collection_authority._mapping(),
        }

    @property
    def authority_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_AUTHORITY_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"authority_id": self.authority_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkCollectionEntryV1:
    chunk_index: int
    chunk_receipt_v2_id: str
    portable_membership_id: str
    upstream_board_chunk_authority_id: str
    upstream_board_chunk_evidence_v2_id: str
    upstream_board_chunk_canonical_sha256: str
    upstream_board_chunk_canonical_byte_count: int
    descriptive_chunk_authority_id: str
    descriptive_chunk_coverage_id: str
    descriptive_chunk_evidence_id: str
    descriptive_chunk_canonical_sha256: str
    descriptive_chunk_canonical_byte_count: int
    member_source_game_ids_sha256: str
    player_game_key_sequence_sha256: str
    descriptive_vector_id_sequence_sha256: str
    game_count: int
    player_game_count: int
    measurement_count: int
    observed_measurement_count: int
    not_applicable_measurement_count: int
    resolved_quarantine_group_count: int
    quarantine_vector_count: int
    contract_version: str = (
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_ENTRY_VERSION
    )

    def __post_init__(self) -> None:
        _integer(
            self.chunk_index,
            "descriptive collection chunk index",
            minimum=0,
            maximum=MAX_COLLECTION_CHUNKS - 1,
        )
        for value, label, prefix in (
            (
                self.chunk_receipt_v2_id,
                "entry V2 chunk receipt",
                source_v2.TARGET_CHUNK_RECEIPT_V2_VERSION,
            ),
            (
                self.portable_membership_id,
                "entry portable membership",
                source_v1.PORTABLE_CHUNK_MEMBERSHIP_VERSION,
            ),
            (
                self.upstream_board_chunk_authority_id,
                "entry BoardStructure authority",
                board_chunk.BOARD_STRUCTURE_CHUNK_AUTHORITY_V2_VERSION,
            ),
            (
                self.upstream_board_chunk_evidence_v2_id,
                "entry BoardStructure evidence",
                board_chunk.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
            ),
            (
                self.descriptive_chunk_authority_id,
                "entry descriptive authority",
                descriptive_chunk.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_AUTHORITY_VERSION,
            ),
            (
                self.descriptive_chunk_coverage_id,
                "entry descriptive coverage",
                descriptive_chunk.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COVERAGE_VERSION,
            ),
            (
                self.descriptive_chunk_evidence_id,
                "entry descriptive evidence",
                descriptive_chunk.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
            ),
        ):
            _identifier(value, label, prefix=prefix)
        for value, label in (
            (
                self.upstream_board_chunk_canonical_sha256,
                "entry BoardStructure byte digest",
            ),
            (
                self.descriptive_chunk_canonical_sha256,
                "entry descriptive byte digest",
            ),
            (self.member_source_game_ids_sha256, "entry member digest"),
            (
                self.player_game_key_sequence_sha256,
                "entry player-game sequence digest",
            ),
            (
                self.descriptive_vector_id_sequence_sha256,
                "entry descriptive-vector sequence digest",
            ),
        ):
            _sha(value, label)
        for name, minimum, maximum in (
            (
                "upstream_board_chunk_canonical_byte_count",
                1,
                board_chunk.MAX_CHUNK_ARTIFACT_BYTES_V2,
            ),
            (
                "descriptive_chunk_canonical_byte_count",
                1,
                descriptive_chunk.MAX_ARTIFACT_BYTES,
            ),
            ("game_count", 1, 400),
            ("player_game_count", 2, 800),
            ("measurement_count", 78, 31_200),
            ("observed_measurement_count", 0, 31_200),
            ("not_applicable_measurement_count", 0, 31_200),
            (
                "resolved_quarantine_group_count",
                0,
                source_v2.MAX_QUARANTINE_GROUPS_V2,
            ),
            ("quarantine_vector_count", 0, 0),
        ):
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        if (
            self.player_game_count != 2 * self.game_count
            or self.measurement_count
            != REQUIRED_MEASUREMENTS_PER_PLAYER_GAME * self.player_game_count
            or self.observed_measurement_count
            + self.not_applicable_measurement_count
            != self.measurement_count
            or self.quarantine_vector_count != 0
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection entry does not conserve exact vectors"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_ENTRY_VERSION
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection entry version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def entry_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_ENTRY_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"entry_id": self.entry_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkCollectionCoverageV1:
    source_plan_chunk_count: int
    catalogued_chunk_count: int
    source_plan_target_game_count: int
    catalogued_unique_target_game_count: int
    catalogued_player_game_count: int
    catalogued_measurement_count: int
    catalogued_observed_measurement_count: int
    catalogued_not_applicable_measurement_count: int
    resolved_quarantine_group_count: int
    resolved_quarantine_lineage_occurrence_count: int
    quarantine_vector_count: int
    total_board_chunk_canonical_byte_count: int
    total_descriptive_chunk_canonical_byte_count: int
    ordered_target_source_game_ids_sha256: str
    ordered_player_game_key_sequence_sha256: str
    ordered_descriptive_vector_id_sequence_sha256: str
    conservation_status: str
    contract_version: str = (
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_COVERAGE_VERSION
    )

    def __post_init__(self) -> None:
        bounds = {
            "source_plan_chunk_count": MAX_COLLECTION_CHUNKS,
            "catalogued_chunk_count": MAX_COLLECTION_CHUNKS,
            "source_plan_target_game_count": MAX_COLLECTION_TARGET_GAMES,
            "catalogued_unique_target_game_count": MAX_COLLECTION_TARGET_GAMES,
            "catalogued_player_game_count": MAX_COLLECTION_PLAYER_GAMES,
            "catalogued_measurement_count": MAX_COLLECTION_MEASUREMENTS,
            "catalogued_observed_measurement_count": MAX_COLLECTION_MEASUREMENTS,
            "catalogued_not_applicable_measurement_count": MAX_COLLECTION_MEASUREMENTS,
            "resolved_quarantine_group_count": source_v2.MAX_QUARANTINE_GROUPS_V2,
            "resolved_quarantine_lineage_occurrence_count": source_v2.MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            "quarantine_vector_count": 0,
            "total_board_chunk_canonical_byte_count": MAX_TOTAL_BOARD_CHUNK_CANONICAL_BYTES,
            "total_descriptive_chunk_canonical_byte_count": MAX_TOTAL_DESCRIPTIVE_CHUNK_CANONICAL_BYTES,
        }
        required_positive = {
            "source_plan_chunk_count",
            "catalogued_chunk_count",
            "source_plan_target_game_count",
            "catalogued_unique_target_game_count",
            "catalogued_player_game_count",
            "catalogued_measurement_count",
            "catalogued_observed_measurement_count",
            "total_board_chunk_canonical_byte_count",
            "total_descriptive_chunk_canonical_byte_count",
        }
        for name, maximum in bounds.items():
            _integer(
                getattr(self, name),
                name,
                minimum=1 if name in required_positive else 0,
                maximum=maximum,
            )
        for value, label in (
            (
                self.ordered_target_source_game_ids_sha256,
                "ordered target digest",
            ),
            (
                self.ordered_player_game_key_sequence_sha256,
                "ordered player-game digest",
            ),
            (
                self.ordered_descriptive_vector_id_sequence_sha256,
                "ordered descriptive-vector digest",
            ),
        ):
            _sha(value, label)
        if (
            self.source_plan_chunk_count != self.catalogued_chunk_count
            or self.source_plan_target_game_count
            != self.catalogued_unique_target_game_count
            or self.catalogued_player_game_count
            != 2 * self.catalogued_unique_target_game_count
            or self.catalogued_measurement_count
            != REQUIRED_MEASUREMENTS_PER_PLAYER_GAME
            * self.catalogued_player_game_count
            or self.catalogued_observed_measurement_count
            + self.catalogued_not_applicable_measurement_count
            != self.catalogued_measurement_count
            or self.resolved_quarantine_lineage_occurrence_count
            < self.resolved_quarantine_group_count
            or self.quarantine_vector_count != 0
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection coverage does not conserve exact vectors"
            )
        if (
            type(self.conservation_status) is not str
            or self.conservation_status != _CONSERVATION_STATUS
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection conservation status is unsupported"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version
            != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_COVERAGE_VERSION
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection coverage version is unsupported"
            )

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_COVERAGE_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self.coverage_id, **self._content_mapping()}


def _claim_boundary() -> dict[str, object]:
    return {
        "artifact_kind": "authenticated-complete-descriptive-board-structure-v2-target-chunk-collection-receipt-v1",
        "board_or_descriptive_child_bodies_embedded": False,
        "calibration_or_training_rows_constructed": False,
        "catalogue_or_child_files_claimed_present": False,
        "chunk_membership_defines_temporal_reference_history": False,
        "chunks_are_execution_coverage_only": True,
        "coefficients_or_model_fitted": False,
        "complete_source_generation_rechecked_after_last_projection": True,
        "complete_target_and_vector_union_conserved": True,
        "database_writes": 0,
        "effective_sample_size_independence_or_statistical_sufficiency_claimed": False,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "feature_dataset_model_or_portfolio_constructed": False,
        "feature_qualification_claimed": False,
        "game_outcomes_openings_sessions_or_postgame_ratings_projected": False,
        "history_eligibility_evaluated": False,
        "holdout_consumed": False,
        "local_paths_raw_rows_or_source_plan_body_projected": False,
        "matchup_scores_or_probabilities_emitted": False,
        "network_requests": 0,
        "nested_structural_ids_are_independent_replay_claims": False,
        "opening_outcome_rating_or_session_used_for_inclusion_or_measurement": False,
        "operational_availability_claimed": False,
        "output_artifacts_written": False,
        "player_pair_day_or_concentration_counts_summed_across_chunks": False,
        "player_game_rows_or_descriptive_vectors_embedded": False,
        "preference_strategy_skill_or_weakness_claimed": False,
        "quarantine_exclusions_are_descriptive_vectors": False,
        "replayable_nontarget_and_adapter_excluded_groups_are_target_vectors": False,
        "same_game_vectors_are_pregame_features": False,
        "source_acquisition_performed": False,
        "source_database_or_raw_member_mutation": False,
        "statistical_aggregate_constructed": False,
        "style_quality_intent_psychology_or_causality_claimed": False,
        "temporal_portfolio_or_reference_history_materialized": False,
        "transfer_claimed": False,
        "writer_cli_or_publication_operation_exposed": False,
    }


def _authority_from_plan(
    plan: CohortSourceChunkPlanV2,
) -> BoardStructureDescriptiveChunkCollectionAuthorityV1:
    return BoardStructureDescriptiveChunkCollectionAuthorityV1(
        upstream_board_chunk_collection_authority=(
            board_collection._authority_from_plan(plan)
        ),
        descriptive_chunk_policy_id=(
            descriptive_chunk._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1.policy_id
        ),
        descriptive_metric_registry_id=(
            descriptive.DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        ),
        derivation_stage=_DERIVATION_STAGE,
        all_plan_chunks_consumed=True,
        all_chunks_from_one_replay_carrier=True,
        source_generation_rechecked_after_last_chunk=True,
        chunk_membership_may_define_reference_history=False,
        target_game_vectors_are_same_game_pregame_features=False,
        quarantine_exclusions_are_descriptive_vectors=False,
        child_bodies_embedded=False,
    )


def _planned_totals(plan: CohortSourceChunkPlanV2) -> dict[str, int]:
    games = sum(item.standard_chunk_receipt.game_count for item in plan.chunks)
    players = 2 * games
    return {
        "chunks": len(plan.chunks),
        "games": games,
        "player_games": players,
        "measurements": REQUIRED_MEASUREMENTS_PER_PLAYER_GAME * players,
    }


def _enforce_policy_plan_caps(
    plan: CohortSourceChunkPlanV2,
    policy: BoardStructureDescriptiveChunkCollectionPolicyV1,
) -> dict[str, int]:
    totals = _planned_totals(plan)
    for name, policy_name in (
        ("chunks", "maximum_chunk_count"),
        ("games", "maximum_target_game_count"),
        ("player_games", "maximum_player_game_count"),
        ("measurements", "maximum_measurement_count"),
    ):
        if totals[name] > getattr(policy, policy_name):
            raise BoardStructureDescriptiveChunkCollectionError(
                f"descriptive collection source plan exceeds {policy_name}"
            )
    _, minimum_receipt = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
        "receipt_id",
        {
            "authority": {},
            "claim_boundary": _claim_boundary(),
            "contract_version": (
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ),
            "coverage": {},
            "entries": [{} for _ in range(totals["chunks"])],
            "policy": policy.to_mapping(),
        },
    )
    if (
        3 * totals["chunks"]
        > policy.maximum_total_board_chunk_canonical_bytes
        or 3 * totals["chunks"]
        > policy.maximum_total_descriptive_chunk_canonical_bytes
        or len(minimum_receipt) > policy.maximum_collection_receipt_bytes
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection policy cannot hold its required children or receipt"
        )
    return totals


@dataclass(frozen=True, slots=True)
class BoardStructureDescriptiveChunkCollectionReceiptV1:
    policy: BoardStructureDescriptiveChunkCollectionPolicyV1
    authority: BoardStructureDescriptiveChunkCollectionAuthorityV1
    entries: tuple[BoardStructureDescriptiveChunkCollectionEntryV1, ...]
    coverage: BoardStructureDescriptiveChunkCollectionCoverageV1
    manifest_path: Path = field(repr=False, compare=False)
    source_plan: CohortSourceChunkPlanV2 = field(repr=False, compare=False)
    contract_version: str = (
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
    )

    def __post_init__(self) -> None:
        try:
            _validated(
                self.policy,
                BoardStructureDescriptiveChunkCollectionPolicyV1,
                "descriptive collection policy",
            )
            _validated(
                self.authority,
                BoardStructureDescriptiveChunkCollectionAuthorityV1,
                "descriptive collection authority",
            )
            _validated(
                self.coverage,
                BoardStructureDescriptiveChunkCollectionCoverageV1,
                "descriptive collection coverage",
            )
            _validated(
                self.source_plan,
                CohortSourceChunkPlanV2,
                "descriptive collection source plan",
            )
            path = source_v2._canonical_manifest_path(self.manifest_path)
            if path != self.manifest_path:
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection manifest path must be canonical absolute"
                )
            if (
                type(self.entries) is not tuple
                or not 1 <= len(self.entries) <= self.policy.maximum_chunk_count
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection entry count is outside policy"
                )
            for entry in self.entries:
                _validated(
                    entry,
                    BoardStructureDescriptiveChunkCollectionEntryV1,
                    "descriptive collection entry",
                )
            if tuple(item.chunk_index for item in self.entries) != tuple(
                range(len(self.entries))
            ) or len({item.entry_id for item in self.entries}) != len(self.entries):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection entries are not contiguous and unique"
                )
            totals = _enforce_policy_plan_caps(self.source_plan, self.policy)
            if self.authority != _authority_from_plan(self.source_plan):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection authority differs from source plan"
                )
            if len(self.entries) != len(self.source_plan.chunks):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection entries differ from source plan"
                )
            expected_targets: list[str] = []
            for entry, outer in zip(
                self.entries,
                self.source_plan.chunks,
                strict=True,
            ):
                standard = outer.standard_chunk_receipt
                expected_targets.extend(standard.member_source_game_ids)
                if (
                    entry.chunk_index != outer.chunk_index
                    or entry.chunk_receipt_v2_id != outer._chunk_receipt_id
                    or entry.portable_membership_id
                    != outer.portable_membership_id
                    or entry.member_source_game_ids_sha256
                    != _digest(list(standard.member_source_game_ids))
                    or entry.game_count != standard.game_count
                    or entry.player_game_count != 2 * standard.game_count
                    or entry.measurement_count
                    != REQUIRED_MEASUREMENTS_PER_PLAYER_GAME
                    * entry.player_game_count
                    or entry.resolved_quarantine_group_count
                    != self.source_plan.source_universe.coverage.resolved_quarantine_group_count
                    or entry.quarantine_vector_count != 0
                ):
                    raise BoardStructureDescriptiveChunkCollectionError(
                        "descriptive collection entry differs from source plan"
                    )
            standard_partition = (
                self.source_plan.partition_decision.standard_partition_decision
            )
            partition_targets = tuple(
                item.source_game_id
                for item in standard_partition.members
                if item.target_status == "target"
            )
            if (
                tuple(expected_targets) != partition_targets
                or len(set(expected_targets)) != len(expected_targets)
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection target union is not exact"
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
                or coverage.catalogued_measurement_count
                != sum(item.measurement_count for item in self.entries)
                or coverage.catalogued_observed_measurement_count
                != sum(item.observed_measurement_count for item in self.entries)
                or coverage.catalogued_not_applicable_measurement_count
                != sum(
                    item.not_applicable_measurement_count
                    for item in self.entries
                )
                or coverage.resolved_quarantine_group_count
                != self.source_plan.source_universe.coverage.resolved_quarantine_group_count
                or coverage.resolved_quarantine_lineage_occurrence_count
                != self.source_plan.source_universe.coverage.resolved_quarantine_lineage_occurrence_count
                or coverage.quarantine_vector_count
                != sum(item.quarantine_vector_count for item in self.entries)
                or coverage.total_board_chunk_canonical_byte_count
                != sum(
                    item.upstream_board_chunk_canonical_byte_count
                    for item in self.entries
                )
                or coverage.total_descriptive_chunk_canonical_byte_count
                != sum(
                    item.descriptive_chunk_canonical_byte_count
                    for item in self.entries
                )
                or coverage.ordered_target_source_game_ids_sha256
                != _digest(expected_targets)
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection coverage differs from entries or plan"
                )
            if (
                coverage.total_board_chunk_canonical_byte_count
                > self.policy.maximum_total_board_chunk_canonical_bytes
                or coverage.total_descriptive_chunk_canonical_byte_count
                > self.policy.maximum_total_descriptive_chunk_canonical_bytes
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection child bytes exceed policy"
                )
            if (
                type(self.contract_version) is not str
                or self.contract_version
                != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection receipt version is unsupported"
                )
            _, raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
                "receipt_id",
                self._unchecked_content_mapping(),
            )
            if (
                not 1 <= len(raw) <= MAX_COLLECTION_RECEIPT_BYTES
                or len(raw) > self.policy.maximum_collection_receipt_bytes
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection receipt exceeds its byte cap"
                )
        except BoardStructureDescriptiveChunkCollectionError:
            raise
        except DomainValidationError as exc:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection receipt is invalid"
            ) from exc
        except (
            AttributeError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection receipt is structurally invalid"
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
            rebuilt = _build_board_structure_descriptive_chunk_collection_from_file(
                self.manifest_path,
                source_plan=self.source_plan,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
                "receipt_id",
                current,
            )
            _, rebuilt_raw = _identified_canonical_json_bytes(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
                "receipt_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_raw != rebuilt_raw:
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection differs from complete fresh replay"
                )
            return current
        except BoardStructureDescriptiveChunkCollectionError:
            raise
        except (
            AttributeError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection receipt is structurally invalid"
            ) from exc

    @property
    def receipt_id(self) -> str:
        return semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
            self._validated_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "receipt_id": semantic_id(
                BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
                content,
            ),
            **content,
        }


def _build_board_structure_descriptive_chunk_collection_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureDescriptiveChunkCollectionPolicyV1,
) -> BoardStructureDescriptiveChunkCollectionReceiptV1:
    if type(policy) is not BoardStructureDescriptiveChunkCollectionPolicyV1:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection builder requires exact policy"
        )
    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection builder requires exact V2 source plan"
        )
    try:
        policy.__post_init__()
        source_plan.__post_init__()
        path = source_v2._canonical_manifest_path(manifest_path)
        _enforce_policy_plan_caps(source_plan, policy)
    except BoardStructureDescriptiveChunkCollectionError:
        raise
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection request is invalid"
        ) from exc

    try:
        initial = _snapshot_manifest_and_generations(path)
        prepared = _prepare_board_structure_chunk_replay_v2_from_file(
            path,
            source_plan=source_plan,
            policy=board_chunk.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
    except (
        DomainValidationError,
        OSError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection source replay preparation failed"
        ) from exc

    fresh_plan = prepared.source_plan
    totals = _enforce_policy_plan_caps(fresh_plan, policy)
    entries: list[BoardStructureDescriptiveChunkCollectionEntryV1] = []
    target_ids: list[str] = []
    player_game_keys: list[list[str]] = []
    vector_ids: list[str] = []
    seen_targets: set[str] = set()
    quarantine_ids = set(prepared.quarantine_source_game_ids)
    total_board_bytes = 0
    total_descriptive_bytes = 0

    for expected_index, outer in enumerate(fresh_plan.chunks):
        if outer.chunk_index != expected_index:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection source chunks are not contiguous"
            )
        try:
            board_child = _derive_board_structure_chunk_exposure_v2_from_prepared(
                prepared,
                chunk_receipt_v2_id=outer._chunk_receipt_id,
            )
            _validated(
                board_child,
                board_chunk.BoardStructureChunkExposureEvidenceV2,
                "derived BoardStructure child",
            )
            board_evidence_id, board_raw = _identified_canonical_json_bytes(
                board_chunk.BOARD_STRUCTURE_CHUNK_EXPOSURE_V2_VERSION,
                "evidence_id",
                board_child._unchecked_content_mapping(),
            )
            descriptive_child = (
                _derive_board_structure_descriptive_chunk_from_exact_upstream(
                    path,
                    source_plan=source_plan,
                    policy=(
                        descriptive_chunk._DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_POLICY_V1
                    ),
                    upstream_board_chunk=board_child,
                )
            )
            _validated(
                descriptive_child,
                descriptive_chunk.BoardStructureDescriptiveChunkEvidenceV1,
                "derived descriptive child",
            )
            descriptive_evidence_id, descriptive_raw = (
                _identified_canonical_json_bytes(
                    descriptive_chunk.BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_EVIDENCE_VERSION,
                    "evidence_id",
                    descriptive_child._unchecked_content_mapping(),
                )
            )
        except (
            DomainValidationError,
            AttributeError,
            KeyError,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection child derivation failed"
            ) from exc

        standard = outer.standard_chunk_receipt
        members = tuple(board_child.chunk_authority.member_source_game_ids)
        if (
            members != standard.member_source_game_ids
            or descriptive_child.authority.upstream_board_chunk_authority
            != board_child.chunk_authority
            or descriptive_child.authority.upstream_board_chunk_evidence_v2_id
            != board_evidence_id
            or descriptive_child.coverage.target_game_count != standard.game_count
            or descriptive_child.coverage.player_game_count
            != len(board_child.player_games)
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive child differs from exact BoardStructure child"
            )
        if seen_targets.intersection(members):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection target chunks overlap"
            )
        seen_targets.update(members)
        target_ids.extend(members)
        if quarantine_ids.intersection(members):
            raise BoardStructureDescriptiveChunkCollectionError(
                "quarantine exclusion entered descriptive membership"
            )

        child_player_keys: list[list[str]] = []
        child_vector_ids: list[str] = []
        if len(board_child.player_games) != len(
            descriptive_child.player_game_vectors
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive vector cardinality differs from Board rows"
            )
        for row, vector in zip(
            board_child.player_games,
            descriptive_child.player_game_vectors,
            strict=True,
        ):
            if (
                row.source_game_id in quarantine_ids
                or vector.source_game_id in quarantine_ids
                or any(
                    lineage.source_game_id in quarantine_ids
                    for lineage in row.source_lineages
                )
                or vector.source_game_id != row.source_game_id
                or vector.player_color != row.player_color
                or vector.structural_player_game_id != row._structural_id
            ):
                raise BoardStructureDescriptiveChunkCollectionError(
                    "quarantine or cross-row substitution entered descriptive vectors"
                )
            key = [row.source_game_id, row.player_color, row._structural_id]
            child_player_keys.append(key)
            player_game_keys.append(key)
            child_vector_ids.append(vector.vector_id)
            vector_ids.append(vector.vector_id)

        total_board_bytes += len(board_raw)
        total_descriptive_bytes += len(descriptive_raw)
        if (
            total_board_bytes
            > policy.maximum_total_board_chunk_canonical_bytes
            or total_descriptive_bytes
            > policy.maximum_total_descriptive_chunk_canonical_bytes
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection child canonical bytes exceed policy"
            )
        entry = BoardStructureDescriptiveChunkCollectionEntryV1(
            chunk_index=expected_index,
            chunk_receipt_v2_id=outer._chunk_receipt_id,
            portable_membership_id=outer.portable_membership_id,
            upstream_board_chunk_authority_id=(
                board_child.chunk_authority.authority_id
            ),
            upstream_board_chunk_evidence_v2_id=board_evidence_id,
            upstream_board_chunk_canonical_sha256=(
                hashlib.sha256(board_raw).hexdigest()
            ),
            upstream_board_chunk_canonical_byte_count=len(board_raw),
            descriptive_chunk_authority_id=(
                descriptive_child.authority.authority_id
            ),
            descriptive_chunk_coverage_id=(
                descriptive_child.coverage.coverage_id
            ),
            descriptive_chunk_evidence_id=descriptive_evidence_id,
            descriptive_chunk_canonical_sha256=(
                hashlib.sha256(descriptive_raw).hexdigest()
            ),
            descriptive_chunk_canonical_byte_count=len(descriptive_raw),
            member_source_game_ids_sha256=_digest(list(members)),
            player_game_key_sequence_sha256=_digest(child_player_keys),
            descriptive_vector_id_sequence_sha256=_digest(child_vector_ids),
            game_count=descriptive_child.coverage.target_game_count,
            player_game_count=descriptive_child.coverage.player_game_count,
            measurement_count=descriptive_child.coverage.measurement_count,
            observed_measurement_count=(
                descriptive_child.coverage.observed_measurement_count
            ),
            not_applicable_measurement_count=(
                descriptive_child.coverage.not_applicable_measurement_count
            ),
            resolved_quarantine_group_count=(
                descriptive_child.coverage.resolved_quarantine_group_count
            ),
            quarantine_vector_count=(
                descriptive_child.coverage.quarantine_vector_count
            ),
        )
        entries.append(entry)
        del (
            board_child,
            board_raw,
            descriptive_child,
            descriptive_raw,
            child_player_keys,
            child_vector_ids,
            standard,
            members,
            row,
            vector,
            key,
        )

    try:
        final = _snapshot_manifest_and_generations(path)
    except (
        DomainValidationError,
        OSError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection final generation snapshot failed"
        ) from exc
    if (
        final.manifest_bytes != initial.manifest_bytes
        or final.generation_rows != initial.generation_rows
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "manifest or source generation changed during descriptive collection"
        )

    standard_partition = fresh_plan.partition_decision.standard_partition_decision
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
        or len(set(vector_ids)) != len(vector_ids)
        or len(player_game_keys) != totals["player_games"]
        or len(vector_ids) != totals["player_games"]
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection target, row, or vector union is not exact"
        )

    typed_entries = tuple(entries)
    coverage = BoardStructureDescriptiveChunkCollectionCoverageV1(
        source_plan_chunk_count=totals["chunks"],
        catalogued_chunk_count=len(typed_entries),
        source_plan_target_game_count=totals["games"],
        catalogued_unique_target_game_count=len(seen_targets),
        catalogued_player_game_count=len(player_game_keys),
        catalogued_measurement_count=sum(
            item.measurement_count for item in typed_entries
        ),
        catalogued_observed_measurement_count=sum(
            item.observed_measurement_count for item in typed_entries
        ),
        catalogued_not_applicable_measurement_count=sum(
            item.not_applicable_measurement_count for item in typed_entries
        ),
        resolved_quarantine_group_count=(
            fresh_plan.source_universe.coverage.resolved_quarantine_group_count
        ),
        resolved_quarantine_lineage_occurrence_count=(
            fresh_plan.source_universe.coverage.resolved_quarantine_lineage_occurrence_count
        ),
        quarantine_vector_count=sum(
            item.quarantine_vector_count for item in typed_entries
        ),
        total_board_chunk_canonical_byte_count=total_board_bytes,
        total_descriptive_chunk_canonical_byte_count=total_descriptive_bytes,
        ordered_target_source_game_ids_sha256=_digest(target_ids),
        ordered_player_game_key_sequence_sha256=_digest(player_game_keys),
        ordered_descriptive_vector_id_sequence_sha256=_digest(vector_ids),
        conservation_status=_CONSERVATION_STATUS,
    )
    authority = _authority_from_plan(fresh_plan)
    return BoardStructureDescriptiveChunkCollectionReceiptV1(
        policy=policy,
        authority=authority,
        entries=typed_entries,
        coverage=coverage,
        manifest_path=path,
        source_plan=source_plan,
    )


def build_board_structure_descriptive_chunk_collection_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureDescriptiveChunkCollectionPolicyV1 = (
        _DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_POLICY_V1
    ),
) -> BoardStructureDescriptiveChunkCollectionReceiptV1:
    """Build one compact receipt for every fixed descriptive target chunk."""

    return _build_board_structure_descriptive_chunk_collection_from_file(
        manifest_path,
        source_plan=source_plan,
        policy=policy,
    )


def render_board_structure_descriptive_chunk_collection_bytes(
    value: BoardStructureDescriptiveChunkCollectionReceiptV1,
) -> bytes:
    """Fresh-replay and canonically render a descriptive collection receipt."""

    if type(value) is not BoardStructureDescriptiveChunkCollectionReceiptV1:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection render requires exact typed receipt"
        )
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
            "receipt_id",
            content,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection cannot be canonically rendered"
        ) from exc
    if (
        not 1 <= len(raw) <= MAX_COLLECTION_RECEIPT_BYTES
        or len(raw) > value.policy.maximum_collection_receipt_bytes
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection receipt exceeds its byte cap"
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
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection JSON exceeds depth bound"
                )
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise BoardStructureDescriptiveChunkCollectionError(
                    "descriptive collection bytes are not valid JSON"
                )
    if depth != 0 or in_string:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes are not valid JSON"
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise BoardStructureDescriptiveChunkCollectionError(
                f"descriptive collection JSON duplicates key: {key}"
            )
        output[key] = value
    return output


def _parse_integer(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection JSON integer exceeds digit bound"
        )
    return int(value)


def _reject_float(value: str) -> float:
    raise BoardStructureDescriptiveChunkCollectionError(
        "descriptive collection JSON floats are unsupported"
    )


def _reject_constant(value: str) -> object:
    raise BoardStructureDescriptiveChunkCollectionError(
        f"descriptive collection JSON constant is unsupported: {value}"
    )


def _bounded_tree(value: object) -> None:
    if value is None or type(value) in {bool, int}:
        return
    if type(value) is str:
        _text(value, "descriptive collection text")
        return
    if type(value) is list:
        if len(value) > MAX_COLLECTION_PLAYER_GAMES:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection list exceeds bound"
            )
        for item in value:
            _bounded_tree(item)
        return
    if type(value) is dict:
        if len(value) > 128:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection object exceeds bound"
            )
        for key, item in value.items():
            _text(key, "descriptive collection key", maximum=256)
            _bounded_tree(item)
        return
    raise BoardStructureDescriptiveChunkCollectionError(
        "descriptive collection contains an unsupported primitive"
    )


def _exact_mapping(value: object, keys: set[str], label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} has an unsupported schema"
        )
    return value


def _construct_compact_dto(
    value: object,
    dto_type: type,
    id_key: str,
    label: str,
) -> object:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(dto_type)} | {id_key},
        label,
    )
    try:
        rebuilt = dto_type(**{
            item.name: mapping[item.name] for item in fields(dto_type)
        })
        rebuilt_mapping = (
            rebuilt.to_mapping()
            if dto_type is BoardStructureDescriptiveChunkCollectionPolicyV1
            else rebuilt._mapping()
        )
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        UnicodeEncodeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} fails exact DTO construction"
        ) from exc
    if rebuilt_mapping != mapping:
        raise BoardStructureDescriptiveChunkCollectionError(
            f"{label} is not the canonical DTO mapping"
        )
    return rebuilt


def _parse_board_collection_authority(
    value: object,
) -> BoardStructureChunkCollectionAuthorityV1:
    mapping = _exact_mapping(
        value,
        {item.name for item in fields(BoardStructureChunkCollectionAuthorityV1)}
        | {"authority_id"},
        "upstream BoardStructure collection authority",
    )
    try:
        authority = BoardStructureChunkCollectionAuthorityV1(**{
            item.name: mapping[item.name]
            for item in fields(BoardStructureChunkCollectionAuthorityV1)
        })
        if authority._mapping() != mapping:
            raise BoardStructureDescriptiveChunkCollectionError(
                "upstream BoardStructure collection authority is noncanonical"
            )
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "upstream BoardStructure collection authority is invalid"
        ) from exc
    return authority


def _parse_authority(
    value: object,
) -> BoardStructureDescriptiveChunkCollectionAuthorityV1:
    mapping = _exact_mapping(
        value,
        {
            item.name
            for item in fields(
                BoardStructureDescriptiveChunkCollectionAuthorityV1
            )
        }
        | {"authority_id"},
        "descriptive collection authority",
    )
    try:
        authority = BoardStructureDescriptiveChunkCollectionAuthorityV1(
            upstream_board_chunk_collection_authority=(
                _parse_board_collection_authority(
                    mapping["upstream_board_chunk_collection_authority"]
                )
            ),
            **{
                item.name: mapping[item.name]
                for item in fields(
                    BoardStructureDescriptiveChunkCollectionAuthorityV1
                )
                if item.name != "upstream_board_chunk_collection_authority"
            },
        )
        if authority._mapping() != mapping:
            raise BoardStructureDescriptiveChunkCollectionError(
                "descriptive collection authority is noncanonical"
            )
    except (
        DomainValidationError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection authority is invalid"
        ) from exc
    return authority


def _preflight_root(
    root: dict[str, object],
) -> BoardStructureDescriptiveChunkCollectionPolicyV1:
    if (
        root["contract_version"]
        != BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection root version is unsupported"
        )
    _identifier(
        root["receipt_id"],
        "descriptive collection receipt ID",
        prefix=BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
    )
    policy = _construct_compact_dto(
        root["policy"],
        BoardStructureDescriptiveChunkCollectionPolicyV1,
        "policy_id",
        "descriptive collection policy",
    )
    if type(policy) is not BoardStructureDescriptiveChunkCollectionPolicyV1:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection policy is invalid"
        )
    authority = _parse_authority(root["authority"])
    entries_raw = root["entries"]
    if (
        type(entries_raw) is not list
        or not 1 <= len(entries_raw) <= policy.maximum_chunk_count
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "serialized descriptive entry count is outside policy"
        )
    entries: list[BoardStructureDescriptiveChunkCollectionEntryV1] = []
    for index, item in enumerate(entries_raw):
        rebuilt = _construct_compact_dto(
            item,
            BoardStructureDescriptiveChunkCollectionEntryV1,
            "entry_id",
            f"descriptive collection entry[{index}]",
        )
        if (
            type(rebuilt)
            is not BoardStructureDescriptiveChunkCollectionEntryV1
            or rebuilt.chunk_index != index
        ):
            raise BoardStructureDescriptiveChunkCollectionError(
                "serialized descriptive entries are not contiguous"
            )
        entries.append(rebuilt)
    coverage = _construct_compact_dto(
        root["coverage"],
        BoardStructureDescriptiveChunkCollectionCoverageV1,
        "coverage_id",
        "descriptive collection coverage",
    )
    if type(coverage) is not BoardStructureDescriptiveChunkCollectionCoverageV1:
        raise BoardStructureDescriptiveChunkCollectionError(
            "serialized descriptive coverage is invalid"
        )
    totals = {
        "chunks": len(entries),
        "games": sum(item.game_count for item in entries),
        "player_games": sum(item.player_game_count for item in entries),
        "measurements": sum(item.measurement_count for item in entries),
        "observed": sum(item.observed_measurement_count for item in entries),
        "not_applicable": sum(
            item.not_applicable_measurement_count for item in entries
        ),
        "board_bytes": sum(
            item.upstream_board_chunk_canonical_byte_count for item in entries
        ),
        "descriptive_bytes": sum(
            item.descriptive_chunk_canonical_byte_count for item in entries
        ),
        "quarantine_vectors": sum(
            item.quarantine_vector_count for item in entries
        ),
    }
    if (
        coverage.source_plan_chunk_count != totals["chunks"]
        or coverage.catalogued_chunk_count != totals["chunks"]
        or coverage.source_plan_target_game_count != totals["games"]
        or coverage.catalogued_unique_target_game_count != totals["games"]
        or coverage.catalogued_player_game_count != totals["player_games"]
        or coverage.catalogued_measurement_count != totals["measurements"]
        or coverage.catalogued_observed_measurement_count != totals["observed"]
        or coverage.catalogued_not_applicable_measurement_count
        != totals["not_applicable"]
        or coverage.total_board_chunk_canonical_byte_count
        != totals["board_bytes"]
        or coverage.total_descriptive_chunk_canonical_byte_count
        != totals["descriptive_bytes"]
        or coverage.quarantine_vector_count != totals["quarantine_vectors"]
        or any(
            item.resolved_quarantine_group_count
            != coverage.resolved_quarantine_group_count
            for item in entries
        )
        or authority.upstream_board_chunk_collection_authority.all_plan_chunks_consumed
        is not True
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "serialized descriptive additive conservation is inexact"
        )
    for total_name, maximum in (
        ("chunks", policy.maximum_chunk_count),
        ("games", policy.maximum_target_game_count),
        ("player_games", policy.maximum_player_game_count),
        ("measurements", policy.maximum_measurement_count),
        ("board_bytes", policy.maximum_total_board_chunk_canonical_bytes),
        (
            "descriptive_bytes",
            policy.maximum_total_descriptive_chunk_canonical_bytes,
        ),
    ):
        if totals[total_name] > maximum:
            raise BoardStructureDescriptiveChunkCollectionError(
                f"serialized descriptive {total_name} exceeds policy"
            )
    if root["claim_boundary"] != _claim_boundary():
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection claim boundary is invalid"
        )
    content = {key: value for key, value in root.items() if key != "receipt_id"}
    if root["receipt_id"] != semantic_id(
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
        content,
    ):
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection receipt identity is invalid"
        )
    return policy


def validate_board_structure_descriptive_chunk_collection_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
    source_plan: CohortSourceChunkPlanV2,
) -> BoardStructureDescriptiveChunkCollectionReceiptV1:
    """Preflight compact canonical bytes, then replay the full collection."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_COLLECTION_RECEIPT_BYTES:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes are missing or excessive"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes must be UTF-8"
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
    except BoardStructureDescriptiveChunkCollectionError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes are not valid bounded JSON"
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
        "descriptive collection root",
    )
    _bounded_tree(root)
    try:
        canonical_preflight = canonical_json(root).encode("utf-8") + b"\n"
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes cannot be canonically encoded"
        ) from exc
    if raw != canonical_preflight:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes are not canonical"
        )
    policy = _preflight_root(root)
    if len(raw) > policy.maximum_collection_receipt_bytes:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes exceed embedded policy"
        )
    rebuilt = _build_board_structure_descriptive_chunk_collection_from_file(
        manifest_path,
        source_plan=source_plan,
        policy=policy,
    )
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "receipt_id": semantic_id(
            BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
            content,
        ),
        **content,
    }
    if root != expected:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes differ from complete fresh replay"
        )
    _, canonical = _identified_canonical_json_bytes(
        BOARD_STRUCTURE_DESCRIPTIVE_CHUNK_COLLECTION_RECEIPT_VERSION,
        "receipt_id",
        content,
    )
    if raw != canonical:
        raise BoardStructureDescriptiveChunkCollectionError(
            "descriptive collection bytes are not canonical"
        )
    return rebuilt


__all__ = [
    "BoardStructureDescriptiveChunkCollectionAuthorityV1",
    "BoardStructureDescriptiveChunkCollectionCoverageV1",
    "BoardStructureDescriptiveChunkCollectionEntryV1",
    "BoardStructureDescriptiveChunkCollectionError",
    "BoardStructureDescriptiveChunkCollectionPolicyV1",
    "BoardStructureDescriptiveChunkCollectionReceiptV1",
    "build_board_structure_descriptive_chunk_collection_from_file",
    "render_board_structure_descriptive_chunk_collection_bytes",
    "validate_board_structure_descriptive_chunk_collection_bytes",
]
