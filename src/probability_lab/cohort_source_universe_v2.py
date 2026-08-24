"""Four-way, read-only cohort source-universe and target-chunk planning.

V2 composes two independently authenticated source lanes under one outer
freshness fence.  Clock-authenticated standard chess games retain the V1
three-way target/non-target/adapter partition and fixed target chunks.  The
accepted source-quarantine resolver contributes a fourth, clockless exclusion
partition.  Those exclusions are never games, history, target members, Board
rows, or resource-estimator inputs.

Only the plan root makes a replay-validated public claim.  Nested DTOs and
their content identifiers are structural; every public plan mapping, ID,
render, and byte validation repeats the complete dual-source replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Final, Mapping

from probability_lab.canonical import (
    _identified_canonical_json_bytes,
    semantic_id,
)
from probability_lab.chesscom_inventory import ChessComInventoryError
from probability_lab.cohort import (
    MAX_COHORT_PLAYERS,
    CohortManifest,
    CohortSource,
    load_cohort_manifest,
    render_cohort_manifest,
)
from probability_lab.cohort_source_quarantine import (
    DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
    PORTABLE_QUARANTINE_EXCLUSION_VERSION,
    QUARANTINE_BUNDLE_LINEAGE_VERSION,
    QUARANTINE_POLICY_VERSION,
    QUARANTINE_RECEIPT_VERSION,
    ChessComQuarantineMemberReceiptV1,
    CohortPortableQuarantineExclusionV1,
    CohortQuarantineBundleLineageV1,
    CohortSourceQuarantineCoverageV1,
    CohortSourceQuarantineError,
    CohortSourceQuarantinePolicyV1,
    CohortSourceQuarantineReceiptV1,
    CohortUnresolvedQuarantineRecordV1,
    _build_cohort_source_quarantine_receipt_from_file,
    _source_generation,
)
from probability_lab.cohort_source_universe import (
    BOARD_STRUCTURE_CHUNK_POLICY_VERSION,
    DEFAULT_CHUNK_MAX_BUNDLES,
    DEFAULT_CHUNK_MAX_GAMES,
    DEFAULT_CHUNK_MAX_LINEAGES,
    DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
    MAX_GAME_PLIES,
    MAX_PLAN_BYTES,
    PORTABLE_CHUNK_MEMBERSHIP_VERSION,
    PORTABLE_PARTITION_DECISION_VERSION,
    SOURCE_UNIVERSE_BUNDLE_VERSION,
    SOURCE_UNIVERSE_GAME_VERSION,
    SOURCE_UNIVERSE_LINEAGE_VERSION,
    BoardStructureChunkPlanError,
    BoardStructureChunkPolicy,
    BoardStructureSourceUniverseReceipt,
    BoardStructureTargetChunkReceipt,
    CohortPortablePartitionMember,
    CohortPortableTargetPartitionDecision,
    SourceUniverseBundleReceipt,
    SourceUniverseCoverage,
    SourceUniverseGame,
    SourceUniverseLineageReceipt,
    _hash_mapping,
    _integrity_game_mapping,
    _lineage,
    _neutral_exclusion_mapping,
    _neutral_game_mapping,
    _partition_source_universe,
    _population_status,
    _read_source_bundle_once,
)
from probability_lab.domain import DomainValidationError, parse_utc_text
from probability_lab.performance import (
    PerformanceEvidenceError,
    PerformanceSourceExclusion,
    ValidatedPerformanceGame,
    ValidatedPerformanceSourceBundle,
)


QUARANTINE_EXCLUSION_BINDING_V2_VERSION: Final = (
    "chess-cohort-source-quarantine-exclusion-binding-v2"
)
SOURCE_UNIVERSE_COVERAGE_V2_VERSION: Final = (
    "chess-cohort-source-universe-coverage-v2"
)
SOURCE_UNIVERSE_RECEIPT_V2_VERSION: Final = (
    "chess-cohort-source-universe-receipt-v2"
)
PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION: Final = (
    "chess-cohort-portable-source-partition-decision-v2"
)
TARGET_CHUNK_RECEIPT_V2_VERSION: Final = "chess-cohort-target-chunk-receipt-v2"
SOURCE_CHUNK_PLAN_V2_VERSION: Final = "chess-cohort-source-chunk-plan-v2"
_SOURCE_BUNDLE_CROSSWALK_V2_VERSION: Final = (
    "chess-cohort-source-bundle-crosswalk-v2"
)

MAX_SOURCE_BUNDLES_V2: Final = 384
MAX_STANDARD_LINEAGE_OCCURRENCES_V2: Final = 20_000
MAX_STANDARD_GROUPS_V2: Final = 20_000
MAX_QUARANTINE_GROUPS_V2: Final = 20_000
MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2: Final = 20_000
MAX_COMBINED_GROUPS_V2: Final = 40_000
MAX_COMBINED_LINEAGE_OCCURRENCES_V2: Final = 40_000
MAX_STANDARD_REPLAYABLE_PLIES_V2: Final = 1_000_000
MAX_STANDARD_REPLAYABLE_POSITIONS_V2: Final = 1_000_000
MAX_V2_PLAN_BYTES: Final = 64 * 1024 * 1024
MAX_QUARANTINE_RECEIPT_BYTES_V2: Final = 64 * 1024 * 1024
MAX_JSON_DEPTH_V2: Final = 32
MAX_JSON_INTEGER_DIGITS_V2: Final = 19
MAX_TEXT_BYTES_V2: Final = 1_024

_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}$")


class CohortSourceUniverseV2Error(DomainValidationError):
    """The four-way source universe cannot support a public claim."""


def _integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CohortSourceUniverseV2Error(
            f"{label} must be an integer from {minimum} to {maximum}"
        )
    return value


def _text(value: object, label: str, *, maximum: int = MAX_TEXT_BYTES_V2) -> str:
    if type(value) is not str:
        raise CohortSourceUniverseV2Error(f"{label} is not bounded canonical text")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CohortSourceUniverseV2Error(
            f"{label} is not bounded canonical text"
        ) from exc
    if (
        not value
        or value != value.strip()
        or "\x00" in value
        or any(character in "\r\n" for character in value)
        or len(encoded) > maximum
    ):
        raise CohortSourceUniverseV2Error(f"{label} is not bounded canonical text")
    return value


def _identifier(value: object, label: str, *, prefix: str | None = None) -> str:
    text = _text(value, label, maximum=256)
    if _IDENTIFIER_RE.fullmatch(text) is None:
        raise CohortSourceUniverseV2Error(f"{label} is malformed")
    if prefix is not None and (
        not text.startswith(prefix + ":")
        or len(text) != len(prefix) + 65
        or _SHA_RE.fullmatch(text.rsplit(":", 1)[1]) is None
    ):
        raise CohortSourceUniverseV2Error(f"{label} is malformed")
    return text


def _validated_instance(value: object, expected: type, label: str) -> object:
    if type(value) is not expected:
        raise CohortSourceUniverseV2Error(f"{label} must be exact {expected.__name__}")
    try:
        value.__post_init__()  # type: ignore[attr-defined]
    except CohortSourceUniverseV2Error:
        raise
    except (
        AttributeError,
        BoardStructureChunkPlanError,
        CohortSourceQuarantineError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise CohortSourceUniverseV2Error(f"{label} is structurally invalid") from exc
    return value


def _canonical_ids(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str | None = None,
    nonempty: bool = False,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum or (nonempty and not value):
        raise CohortSourceUniverseV2Error(f"{label} exceeds its bound")
    result = tuple(_identifier(item, f"{label} item", prefix=prefix) for item in value)
    if result != tuple(sorted(set(result))):
        raise CohortSourceUniverseV2Error(f"{label} must be canonical and unique")
    return result


def _structural_quarantine_receipt_id(
    receipt: CohortSourceQuarantineReceiptV1,
) -> str:
    _validated_instance(receipt, CohortSourceQuarantineReceiptV1, "quarantine receipt")
    return semantic_id(QUARANTINE_RECEIPT_VERSION, receipt._unchecked_content_mapping())


@dataclass(frozen=True, slots=True)
class _CohortSourceBundleCrosswalkV2:
    quarantine_bundle_lineage_id: str
    standard_bundle_receipt_id: str
    cohort_player_id: str
    year: int
    month: int
    source_bundle_id: str
    contract_version: str = _SOURCE_BUNDLE_CROSSWALK_V2_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.quarantine_bundle_lineage_id,
            "crosswalk quarantine lineage",
            prefix=QUARANTINE_BUNDLE_LINEAGE_VERSION,
        )
        _identifier(
            self.standard_bundle_receipt_id,
            "crosswalk standard bundle",
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
        )
        _identifier(self.cohort_player_id, "crosswalk cohort player")
        _integer(self.year, "crosswalk year", minimum=2007, maximum=9999)
        _integer(self.month, "crosswalk month", minimum=1, maximum=12)
        _identifier(
            self.source_bundle_id,
            "crosswalk source bundle",
            prefix="chesscom-month-bundle-v2",
        )
        if type(self.contract_version) is not str or self.contract_version != _SOURCE_BUNDLE_CROSSWALK_V2_VERSION:
            raise CohortSourceUniverseV2Error("crosswalk version is unsupported")

    @property
    def _crosswalk_id(self) -> str:
        self.__post_init__()
        return semantic_id(_SOURCE_BUNDLE_CROSSWALK_V2_VERSION, self._content_mapping())

    def _content_mapping(self) -> dict[str, object]:
        return {
            "cohort_player_id": self.cohort_player_id,
            "contract_version": self.contract_version,
            "month": self.month,
            "quarantine_bundle_lineage_id": self.quarantine_bundle_lineage_id,
            "source_bundle_id": self.source_bundle_id,
            "standard_bundle_receipt_id": self.standard_bundle_receipt_id,
            "year": self.year,
        }

    def _mapping(self) -> dict[str, object]:
        return {"crosswalk_id": self._crosswalk_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortSourceQuarantineExclusionBindingV2:
    portable_exclusion: CohortPortableQuarantineExclusionV1
    supporting_standard_source_bundle_receipt_ids: tuple[str, ...]
    contract_version: str = QUARANTINE_EXCLUSION_BINDING_V2_VERSION

    def __post_init__(self) -> None:
        _validated_instance(
            self.portable_exclusion,
            CohortPortableQuarantineExclusionV1,
            "portable quarantine exclusion",
        )
        _canonical_ids(
            self.supporting_standard_source_bundle_receipt_ids,
            "quarantine exclusion supporting standard bundles",
            maximum=MAX_SOURCE_BUNDLES_V2,
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
            nonempty=True,
        )
        if self.portable_exclusion.event_start_status != "unavailable":
            raise CohortSourceUniverseV2Error("quarantine exclusion cannot have an event clock")
        if type(self.contract_version) is not str or self.contract_version != QUARANTINE_EXCLUSION_BINDING_V2_VERSION:
            raise CohortSourceUniverseV2Error("quarantine exclusion binding version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "portable_exclusion": self.portable_exclusion._mapping(),
            "supporting_standard_source_bundle_receipt_ids": list(
                self.supporting_standard_source_bundle_receipt_ids
            ),
        }

    @property
    def _binding_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            QUARANTINE_EXCLUSION_BINDING_V2_VERSION, self._content_mapping()
        )

    def _mapping(self) -> dict[str, object]:
        return {"binding_id": self._binding_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortSourceUniverseCoverageV2:
    source_bundle_count: int
    standard_lineage_occurrence_count: int
    target_standard_lineage_occurrence_count: int
    replayable_nontarget_standard_lineage_occurrence_count: int
    adapter_excluded_standard_lineage_occurrence_count: int
    standard_unique_group_count: int
    target_standard_group_count: int
    replayable_nontarget_standard_group_count: int
    adapter_excluded_standard_group_count: int
    standard_duplicate_lineage_occurrence_count: int
    resolved_quarantine_group_count: int
    resolved_quarantine_lineage_occurrence_count: int
    quarantine_duplicate_lineage_occurrence_count: int
    full_unique_source_group_count: int
    full_source_lineage_occurrence_count: int
    full_duplicate_lineage_occurrence_count: int
    json_raw_record_count: int
    pgn_raw_record_count: int
    raw_member_row_count: int
    paired_admitted_raw_member_row_count: int
    quarantine_member_receipt_count: int
    fatal_unresolved_record_count: int
    standard_total_replayable_ply_count: int
    standard_total_replayable_position_count: int
    contract_version: str = SOURCE_UNIVERSE_COVERAGE_V2_VERSION

    def __post_init__(self) -> None:
        bounds = {
            "source_bundle_count": MAX_SOURCE_BUNDLES_V2,
            "standard_lineage_occurrence_count": MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            "target_standard_lineage_occurrence_count": MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            "replayable_nontarget_standard_lineage_occurrence_count": MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            "adapter_excluded_standard_lineage_occurrence_count": MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            "standard_unique_group_count": MAX_STANDARD_GROUPS_V2,
            "target_standard_group_count": MAX_STANDARD_GROUPS_V2,
            "replayable_nontarget_standard_group_count": MAX_STANDARD_GROUPS_V2,
            "adapter_excluded_standard_group_count": MAX_STANDARD_GROUPS_V2,
            "standard_duplicate_lineage_occurrence_count": MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            "resolved_quarantine_group_count": MAX_QUARANTINE_GROUPS_V2,
            "resolved_quarantine_lineage_occurrence_count": MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            "quarantine_duplicate_lineage_occurrence_count": MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            "full_unique_source_group_count": MAX_COMBINED_GROUPS_V2,
            "full_source_lineage_occurrence_count": MAX_COMBINED_LINEAGE_OCCURRENCES_V2,
            "full_duplicate_lineage_occurrence_count": MAX_COMBINED_LINEAGE_OCCURRENCES_V2,
            "json_raw_record_count": MAX_COMBINED_LINEAGE_OCCURRENCES_V2,
            "pgn_raw_record_count": MAX_COMBINED_LINEAGE_OCCURRENCES_V2,
            "raw_member_row_count": 2 * MAX_COMBINED_LINEAGE_OCCURRENCES_V2,
            "paired_admitted_raw_member_row_count": 2 * MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            "quarantine_member_receipt_count": MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            "fatal_unresolved_record_count": MAX_QUARANTINE_GROUPS_V2,
            "standard_total_replayable_ply_count": MAX_STANDARD_REPLAYABLE_PLIES_V2,
            "standard_total_replayable_position_count": MAX_STANDARD_REPLAYABLE_POSITIONS_V2,
        }
        for name, maximum in bounds.items():
            minimum = 1 if name in {
                "source_bundle_count",
                "standard_lineage_occurrence_count",
                "standard_unique_group_count",
                "full_unique_source_group_count",
                "full_source_lineage_occurrence_count",
            } else 0
            _integer(getattr(self, name), name, minimum=minimum, maximum=maximum)
        if (
            self.standard_lineage_occurrence_count
            != self.target_standard_lineage_occurrence_count
            + self.replayable_nontarget_standard_lineage_occurrence_count
            + self.adapter_excluded_standard_lineage_occurrence_count
            or self.standard_unique_group_count
            != self.target_standard_group_count
            + self.replayable_nontarget_standard_group_count
            + self.adapter_excluded_standard_group_count
            or self.standard_duplicate_lineage_occurrence_count
            != self.standard_lineage_occurrence_count - self.standard_unique_group_count
            or self.quarantine_duplicate_lineage_occurrence_count
            != self.resolved_quarantine_lineage_occurrence_count
            - self.resolved_quarantine_group_count
            or self.full_unique_source_group_count
            != self.standard_unique_group_count + self.resolved_quarantine_group_count
            or self.full_source_lineage_occurrence_count
            != self.standard_lineage_occurrence_count
            + self.resolved_quarantine_lineage_occurrence_count
            or self.full_duplicate_lineage_occurrence_count
            != self.standard_duplicate_lineage_occurrence_count
            + self.quarantine_duplicate_lineage_occurrence_count
            or self.full_duplicate_lineage_occurrence_count
            != self.full_source_lineage_occurrence_count
            - self.full_unique_source_group_count
            or self.raw_member_row_count
            != self.json_raw_record_count + self.pgn_raw_record_count
            or self.paired_admitted_raw_member_row_count
            != 2 * self.standard_lineage_occurrence_count
            or self.raw_member_row_count
            != self.paired_admitted_raw_member_row_count
            + self.quarantine_member_receipt_count
            or self.fatal_unresolved_record_count != 0
        ):
            raise CohortSourceUniverseV2Error("V2 source coverage is not conserved")
        if type(self.contract_version) is not str or self.contract_version != SOURCE_UNIVERSE_COVERAGE_V2_VERSION:
            raise CohortSourceUniverseV2Error("V2 source coverage version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def _coverage_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_COVERAGE_V2_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"coverage_id": self._coverage_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class CohortSourceUniverseReceiptV2:
    cohort_key: str
    tracked_player_ids: tuple[str, ...]
    chronological_standard_universe: BoardStructureSourceUniverseReceipt
    quarantine_receipt: CohortSourceQuarantineReceiptV1
    bundle_crosswalk: tuple[_CohortSourceBundleCrosswalkV2, ...]
    quarantine_exclusion_bindings: tuple[CohortSourceQuarantineExclusionBindingV2, ...]
    coverage: CohortSourceUniverseCoverageV2
    contract_version: str = SOURCE_UNIVERSE_RECEIPT_V2_VERSION

    def __post_init__(self) -> None:
        _text(self.cohort_key, "V2 source cohort key", maximum=128)
        players = _canonical_ids(
            self.tracked_player_ids,
            "V2 tracked players",
            maximum=MAX_COHORT_PLAYERS,
            nonempty=True,
        )
        _validated_instance(
            self.chronological_standard_universe,
            BoardStructureSourceUniverseReceipt,
            "chronological standard universe",
        )
        _validated_instance(
            self.quarantine_receipt,
            CohortSourceQuarantineReceiptV1,
            "quarantine receipt",
        )
        if (
            self.cohort_key != self.chronological_standard_universe.cohort_key
            or self.cohort_key != self.quarantine_receipt.cohort_key
            or players != self.chronological_standard_universe.tracked_player_ids
            or players != self.quarantine_receipt.tracked_player_ids
        ):
            raise CohortSourceUniverseV2Error("dual source lanes describe different cohorts")
        if (
            type(self.quarantine_receipt.policy) is not CohortSourceQuarantinePolicyV1
            or self.quarantine_receipt.policy
            != DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1
            or self.quarantine_receipt.coverage.source_universe_v2_input_status != "ready"
            or self.quarantine_receipt.coverage.fatal_unresolved_record_count != 0
            or self.quarantine_receipt.unresolved_records
        ):
            raise CohortSourceUniverseV2Error("quarantine resolver is not ready for V2")
        if type(self.bundle_crosswalk) is not tuple or len(self.bundle_crosswalk) != len(
            self.chronological_standard_universe.bundles
        ):
            raise CohortSourceUniverseV2Error("bundle crosswalk cardinality is inexact")
        for item in self.bundle_crosswalk:
            _validated_instance(item, _CohortSourceBundleCrosswalkV2, "bundle crosswalk")
        expected_crosswalk = tuple(
            sorted(
                self.bundle_crosswalk,
                key=lambda item: (
                    item.cohort_player_id,
                    item.year,
                    item.month,
                    item.source_bundle_id,
                ),
            )
        )
        if (
            self.bundle_crosswalk != expected_crosswalk
            or len({item._crosswalk_id for item in self.bundle_crosswalk})
            != len(self.bundle_crosswalk)
            or len({item.quarantine_bundle_lineage_id for item in self.bundle_crosswalk})
            != len(self.bundle_crosswalk)
            or len({item.standard_bundle_receipt_id for item in self.bundle_crosswalk})
            != len(self.bundle_crosswalk)
        ):
            raise CohortSourceUniverseV2Error("bundle crosswalk is not one-to-one canonical")
        if type(self.quarantine_exclusion_bindings) is not tuple or len(
            self.quarantine_exclusion_bindings
        ) > MAX_QUARANTINE_GROUPS_V2:
            raise CohortSourceUniverseV2Error("quarantine bindings exceed their bound")
        for item in self.quarantine_exclusion_bindings:
            _validated_instance(
                item,
                CohortSourceQuarantineExclusionBindingV2,
                "quarantine exclusion binding",
            )
        if self.quarantine_exclusion_bindings != tuple(
            sorted(
                self.quarantine_exclusion_bindings,
                key=lambda item: item.portable_exclusion.source_game_id,
            )
        ) or len({item.portable_exclusion.source_game_id for item in self.quarantine_exclusion_bindings}) != len(
            self.quarantine_exclusion_bindings
        ):
            raise CohortSourceUniverseV2Error("quarantine bindings are not canonical and unique")
        standard_ids = {item.source_game_id for item in self.chronological_standard_universe.games}
        quarantine_ids = {
            item.portable_exclusion.source_game_id
            for item in self.quarantine_exclusion_bindings
        }
        if standard_ids & quarantine_ids:
            raise CohortSourceUniverseV2Error("standard and quarantine stable IDs collide")
        if tuple(item.portable_exclusion for item in self.quarantine_exclusion_bindings) != self.quarantine_receipt.resolved_exclusions:
            raise CohortSourceUniverseV2Error("quarantine bindings differ from resolver exclusions")
        bundles = {
            item.bundle_receipt_id: item
            for item in self.chronological_standard_universe.bundles
        }
        q_lineages = {
            item._bundle_lineage_id: item
            for item in self.quarantine_receipt.bundle_lineages
        }
        lineage_by_q = {
            item.quarantine_bundle_lineage_id: item for item in self.bundle_crosswalk
        }
        for row in self.bundle_crosswalk:
            standard = bundles.get(row.standard_bundle_receipt_id)
            quarantine = q_lineages.get(row.quarantine_bundle_lineage_id)
            if standard is None or quarantine is None or (
                row.cohort_player_id,
                row.year,
                row.month,
                row.source_bundle_id,
            ) != (
                standard.cohort_player_id,
                standard.year,
                standard.month,
                standard.source_bundle_id,
            ) or (
                row.cohort_player_id,
                row.year,
                row.month,
                row.source_bundle_id,
            ) != (
                quarantine.cohort_player_id,
                quarantine.year,
                quarantine.month,
                quarantine.source_bundle_id,
            ):
                raise CohortSourceUniverseV2Error("bundle crosswalk references inconsistent support")
        if set(lineage_by_q) != set(q_lineages) or {
            item.standard_bundle_receipt_id for item in self.bundle_crosswalk
        } != set(bundles):
            raise CohortSourceUniverseV2Error("bundle crosswalk does not conserve both lanes")
        for binding in self.quarantine_exclusion_bindings:
            expected = tuple(
                sorted(
                    lineage_by_q[item].standard_bundle_receipt_id
                    for item in binding.portable_exclusion.supporting_bundle_lineage_ids
                )
            )
            if binding.supporting_standard_source_bundle_receipt_ids != expected:
                raise CohortSourceUniverseV2Error("quarantine exclusion support crosswalk is inexact")
        _validated_instance(self.coverage, CohortSourceUniverseCoverageV2, "V2 coverage")
        expected_coverage = _coverage_v2(
            self.chronological_standard_universe,
            self.quarantine_receipt,
        )
        if self.coverage != expected_coverage:
            raise CohortSourceUniverseV2Error("V2 coverage differs from exact lanes")
        if type(self.contract_version) is not str or self.contract_version != SOURCE_UNIVERSE_RECEIPT_V2_VERSION:
            raise CohortSourceUniverseV2Error("V2 source-universe version is unsupported")

    @property
    def _chronological_standard_universe_id(self) -> str:
        self.__post_init__()
        return self.chronological_standard_universe.source_universe_id

    def _content_mapping(self) -> dict[str, object]:
        quarantine_content = self.quarantine_receipt._unchecked_content_mapping()
        quarantine_id = semantic_id(QUARANTINE_RECEIPT_VERSION, quarantine_content)
        return {
            "bundle_crosswalk": [item._mapping() for item in self.bundle_crosswalk],
            "chronological_standard_universe": self.chronological_standard_universe._mapping(),
            "chronological_standard_universe_id": self.chronological_standard_universe.source_universe_id,
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "coverage": self.coverage._mapping(),
            "quarantine_exclusion_bindings": [
                item._mapping() for item in self.quarantine_exclusion_bindings
            ],
            "quarantine_policy_id": self.quarantine_receipt.policy.policy_id,
            "quarantine_receipt": {"receipt_id": quarantine_id, **quarantine_content},
            "quarantine_receipt_id": quarantine_id,
            "tracked_player_ids": list(self.tracked_player_ids),
        }

    @property
    def _full_source_universe_id(self) -> str:
        self.__post_init__()
        return semantic_id(SOURCE_UNIVERSE_RECEIPT_V2_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {
            "full_source_universe_id": self._full_source_universe_id,
            **self._content_mapping(),
        }


@dataclass(frozen=True, slots=True)
class CohortPortableSourcePartitionDecisionV2:
    full_source_universe_id: str
    chronological_standard_universe_id: str
    policy_id: str
    quarantine_policy_id: str
    quarantine_receipt_id: str
    standard_partition_decision: CohortPortableTargetPartitionDecision
    quarantine_exclusions: tuple[CohortPortableQuarantineExclusionV1, ...]
    quarantine_exclusions_have_event_start_clocks: bool
    contract_version: str = PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.full_source_universe_id,
            "portable V2 full universe",
            prefix=SOURCE_UNIVERSE_RECEIPT_V2_VERSION,
        )
        _identifier(
            self.chronological_standard_universe_id,
            "portable V2 chronological universe",
            prefix="chess-board-structure-source-universe-receipt-v1",
        )
        _identifier(
            self.policy_id,
            "portable V2 chunk policy",
            prefix=BOARD_STRUCTURE_CHUNK_POLICY_VERSION,
        )
        _identifier(
            self.quarantine_policy_id,
            "portable V2 quarantine policy",
            prefix=QUARANTINE_POLICY_VERSION,
        )
        _identifier(
            self.quarantine_receipt_id,
            "portable V2 quarantine receipt",
            prefix=QUARANTINE_RECEIPT_VERSION,
        )
        _validated_instance(
            self.standard_partition_decision,
            CohortPortableTargetPartitionDecision,
            "portable V2 standard partition",
        )
        if self.standard_partition_decision.policy_id != self.policy_id:
            raise CohortSourceUniverseV2Error("portable V2 policy differs from standard partition")
        if type(self.quarantine_exclusions) is not tuple or len(
            self.quarantine_exclusions
        ) > MAX_QUARANTINE_GROUPS_V2:
            raise CohortSourceUniverseV2Error("portable V2 quarantine exclusions exceed bound")
        for item in self.quarantine_exclusions:
            _validated_instance(
                item,
                CohortPortableQuarantineExclusionV1,
                "portable V2 quarantine exclusion",
            )
        if self.quarantine_exclusions != tuple(
            sorted(self.quarantine_exclusions, key=lambda item: item.source_game_id)
        ) or len({item.source_game_id for item in self.quarantine_exclusions}) != len(
            self.quarantine_exclusions
        ):
            raise CohortSourceUniverseV2Error("portable V2 quarantine partition is not canonical")
        if type(self.quarantine_exclusions_have_event_start_clocks) is not bool or self.quarantine_exclusions_have_event_start_clocks:
            raise CohortSourceUniverseV2Error("quarantine exclusions cannot define clocks")
        if type(self.contract_version) is not str or self.contract_version != PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION:
            raise CohortSourceUniverseV2Error("portable V2 partition version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "chronological_standard_universe_id": self.chronological_standard_universe_id,
            "contract_version": self.contract_version,
            "full_source_universe_id": self.full_source_universe_id,
            "policy_id": self.policy_id,
            "quarantine_exclusions": [item._mapping() for item in self.quarantine_exclusions],
            "quarantine_exclusions_have_event_start_clocks": self.quarantine_exclusions_have_event_start_clocks,
            "quarantine_policy_id": self.quarantine_policy_id,
            "quarantine_receipt_id": self.quarantine_receipt_id,
            "standard_partition_decision": self.standard_partition_decision._mapping(),
            "standard_partition_decision_id": self.standard_partition_decision.partition_decision_id,
        }

    @property
    def _partition_decision_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION,
            self._content_mapping(),
        )

    def _mapping(self) -> dict[str, object]:
        return {
            "partition_decision_id": self._partition_decision_id,
            **self._content_mapping(),
        }


@dataclass(frozen=True, slots=True)
class CohortTargetChunkReceiptV2:
    full_source_universe_id: str
    chronological_standard_universe_id: str
    portable_partition_decision_v2_id: str
    standard_partition_decision_id: str
    portable_membership_id: str
    chunk_index: int
    previous_chunk_receipt_v2_id: str | None
    standard_chunk_receipt: BoardStructureTargetChunkReceipt
    quarantine_exclusions_in_chunk: bool
    quarantine_exclusions_define_reference_history: bool
    chunk_membership_may_define_reference_history: bool
    contract_version: str = TARGET_CHUNK_RECEIPT_V2_VERSION

    def __post_init__(self) -> None:
        _identifier(
            self.full_source_universe_id,
            "V2 chunk full universe",
            prefix=SOURCE_UNIVERSE_RECEIPT_V2_VERSION,
        )
        _identifier(
            self.chronological_standard_universe_id,
            "V2 chunk chronological universe",
            prefix="chess-board-structure-source-universe-receipt-v1",
        )
        _identifier(
            self.portable_partition_decision_v2_id,
            "V2 chunk portable partition",
            prefix=PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION,
        )
        _identifier(
            self.standard_partition_decision_id,
            "V2 chunk standard partition",
            prefix=PORTABLE_PARTITION_DECISION_VERSION,
        )
        _identifier(
            self.portable_membership_id,
            "V2 chunk portable membership",
            prefix=PORTABLE_CHUNK_MEMBERSHIP_VERSION,
        )
        _integer(self.chunk_index, "V2 chunk index", minimum=0, maximum=MAX_STANDARD_GROUPS_V2 - 1)
        if self.previous_chunk_receipt_v2_id is not None:
            _identifier(
                self.previous_chunk_receipt_v2_id,
                "previous V2 chunk",
                prefix=TARGET_CHUNK_RECEIPT_V2_VERSION,
            )
        _validated_instance(
            self.standard_chunk_receipt,
            BoardStructureTargetChunkReceipt,
            "V2 standard target chunk",
        )
        if (
            self.standard_chunk_receipt.source_universe_id
            != self.chronological_standard_universe_id
            or self.standard_chunk_receipt.partition_decision_id
            != self.standard_partition_decision_id
            or self.standard_chunk_receipt.portable_membership_id
            != self.portable_membership_id
            or self.standard_chunk_receipt.chunk_index != self.chunk_index
            or self.standard_chunk_receipt.reference_history_universe_id
            != self.chronological_standard_universe_id
        ):
            raise CohortSourceUniverseV2Error("V2 chunk differs from standard-core authority")
        for name in (
            "quarantine_exclusions_in_chunk",
            "quarantine_exclusions_define_reference_history",
            "chunk_membership_may_define_reference_history",
        ):
            value = getattr(self, name)
            if type(value) is not bool or value:
                raise CohortSourceUniverseV2Error(f"{name} must remain false")
        if type(self.contract_version) is not str or self.contract_version != TARGET_CHUNK_RECEIPT_V2_VERSION:
            raise CohortSourceUniverseV2Error("V2 chunk version is unsupported")

    def _content_mapping(self) -> dict[str, object]:
        return {
            "chronological_standard_universe_id": self.chronological_standard_universe_id,
            "chunk_index": self.chunk_index,
            "chunk_membership_may_define_reference_history": self.chunk_membership_may_define_reference_history,
            "contract_version": self.contract_version,
            "full_source_universe_id": self.full_source_universe_id,
            "portable_membership_id": self.portable_membership_id,
            "portable_partition_decision_v2_id": self.portable_partition_decision_v2_id,
            "previous_chunk_receipt_v2_id": self.previous_chunk_receipt_v2_id,
            "quarantine_exclusions_define_reference_history": self.quarantine_exclusions_define_reference_history,
            "quarantine_exclusions_in_chunk": self.quarantine_exclusions_in_chunk,
            "standard_chunk_receipt": self.standard_chunk_receipt._mapping(),
            "standard_partition_decision_id": self.standard_partition_decision_id,
        }

    @property
    def _chunk_receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(TARGET_CHUNK_RECEIPT_V2_VERSION, self._content_mapping())

    def _mapping(self) -> dict[str, object]:
        return {"chunk_receipt_id": self._chunk_receipt_id, **self._content_mapping()}


def _coverage_v2(
    standard: BoardStructureSourceUniverseReceipt,
    quarantine: CohortSourceQuarantineReceiptV1,
) -> CohortSourceUniverseCoverageV2:
    games = standard.games
    target = tuple(
        item for item in games if item.board_structure_population_status == "admitted"
    )
    non_target = tuple(
        item
        for item in games
        if item.board_structure_population_status == "population_excluded"
    )
    adapter = tuple(
        item for item in games if item.board_structure_population_status == "adapter_excluded"
    )
    q = quarantine.coverage
    return CohortSourceUniverseCoverageV2(
        source_bundle_count=len(standard.bundles),
        standard_lineage_occurrence_count=len(standard.lineages),
        target_standard_lineage_occurrence_count=sum(
            len(item.lineage_receipt_ids) for item in target
        ),
        replayable_nontarget_standard_lineage_occurrence_count=sum(
            len(item.lineage_receipt_ids) for item in non_target
        ),
        adapter_excluded_standard_lineage_occurrence_count=sum(
            len(item.lineage_receipt_ids) for item in adapter
        ),
        standard_unique_group_count=len(games),
        target_standard_group_count=len(target),
        replayable_nontarget_standard_group_count=len(non_target),
        adapter_excluded_standard_group_count=len(adapter),
        standard_duplicate_lineage_occurrence_count=len(standard.lineages) - len(games),
        resolved_quarantine_group_count=q.resolved_exclusion_count,
        resolved_quarantine_lineage_occurrence_count=q.resolved_lineage_occurrence_count,
        quarantine_duplicate_lineage_occurrence_count=q.duplicate_quarantine_lineage_count,
        full_unique_source_group_count=len(games) + q.resolved_exclusion_count,
        full_source_lineage_occurrence_count=len(standard.lineages)
        + q.resolved_lineage_occurrence_count,
        full_duplicate_lineage_occurrence_count=(len(standard.lineages) - len(games))
        + q.duplicate_quarantine_lineage_count,
        json_raw_record_count=q.json_raw_record_count,
        pgn_raw_record_count=q.pgn_raw_record_count,
        raw_member_row_count=q.raw_member_row_count,
        paired_admitted_raw_member_row_count=q.paired_admitted_raw_member_row_count,
        quarantine_member_receipt_count=q.quarantine_member_receipt_count,
        fatal_unresolved_record_count=q.fatal_unresolved_record_count,
        standard_total_replayable_ply_count=standard.coverage.total_replayable_ply_count,
        standard_total_replayable_position_count=standard.coverage.total_replayable_position_count,
    )


@dataclass(slots=True)
class _GameAccumulatorV2:
    representative_game: ValidatedPerformanceGame | None
    representative_exclusion: PerformanceSourceExclusion | None
    neutral_mapping: Mapping[str, object]
    integrity_mapping: Mapping[str, object] | None
    lineages: list[SourceUniverseLineageReceipt]


@dataclass(frozen=True, slots=True)
class _ChronologicalStandardReplayV2:
    receipt: BoardStructureSourceUniverseReceipt
    replayable_games: tuple[ValidatedPerformanceGame, ...]

    def __post_init__(self) -> None:
        _validated_instance(
            self.receipt,
            BoardStructureSourceUniverseReceipt,
            "chronological standard replay receipt",
        )
        if type(self.replayable_games) is not tuple or len(
            self.replayable_games
        ) > MAX_STANDARD_GROUPS_V2:
            raise CohortSourceUniverseV2Error(
                "chronological standard replay games exceed their bound"
            )
        if any(type(item) is not ValidatedPerformanceGame for item in self.replayable_games):
            raise CohortSourceUniverseV2Error(
                "chronological standard replay games must be exact typed evidence"
            )
        receipt_games = tuple(
            item
            for item in self.receipt.games
            if item.source_replay_status == "replayable"
        )
        if len(receipt_games) != len(self.replayable_games) or tuple(
            item.source_game_id for item in receipt_games
        ) != tuple(item.source_game_id for item in self.replayable_games):
            raise CohortSourceUniverseV2Error(
                "chronological standard replay representatives are not exact or ordered"
            )
        for receipt_game, replayed in zip(
            receipt_games,
            self.replayable_games,
            strict=True,
        ):
            if (
                receipt_game.source_facts_sha256
                != _hash_mapping(_neutral_game_mapping(replayed))
                or receipt_game.uci_mainline_sha256
                != _hash_mapping(list(replayed.uci_game.moves))
                or receipt_game.event_start_utc != replayed.start_time_utc
                or receipt_game.game_end_utc != replayed.end_time_utc
                or receipt_game.white_player_id != replayed.white_username.casefold()
                or receipt_game.black_player_id != replayed.black_username.casefold()
                or receipt_game.rules != replayed.rules
                or receipt_game.rated != replayed.rated
                or receipt_game.time_class != replayed.time_class
                or receipt_game.time_control != replayed.time_control
                or receipt_game.ply_count != len(replayed.uci_game.moves)
                or receipt_game.position_count != len(replayed.uci_game.moves) + 1
            ):
                raise CohortSourceUniverseV2Error(
                    "chronological standard replay representative differs from receipt"
                )


def _verify_and_project_standard_bundle_v2(
    source: CohortSource,
    replayed: ValidatedPerformanceSourceBundle,
    trusted: object,
    *,
    player_id: str,
) -> SourceUniverseBundleReceipt:
    """Project the exact standard lane while retaining truthful quarantine counts."""

    try:
        json_retrieved = parse_utc_text(
            source.json_retrieved_at_utc, "manifest JSON retrieval"
        )
        pgn_retrieved = parse_utc_text(
            source.pgn_retrieved_at_utc, "manifest PGN retrieval"
        )
        trusted_coverage = (
            trusted.json_raw_game_count,
            trusted.pgn_raw_game_count,
            trusted.json_quarantined_game_count,
            trusted.pgn_quarantined_game_count,
            trusted.quarantined_source_game_count,
        )
        replayed_coverage = (
            replayed.json_raw_game_count,
            replayed.pgn_raw_game_count,
            replayed.json_quarantined_game_count,
            replayed.pgn_quarantined_game_count,
            replayed.quarantined_source_game_count,
        )
        if any(value is not None for value in trusted_coverage) and trusted_coverage != replayed_coverage:
            raise CohortSourceUniverseV2Error(
                "trusted and replayed source coverage disagree"
            )
        if (
            trusted.username != player_id
            or trusted.year != source.year
            or trusted.month != source.month
            or trusted.bundle_id != source.bundle_id
            or trusted.json_acquisition_id != source.json_acquisition_id
            or trusted.pgn_acquisition_id != source.pgn_acquisition_id
            or trusted.json_content_hash != source.json_content_hash
            or trusted.pgn_content_hash != source.pgn_content_hash
            or trusted.json_retrieved_at_utc != json_retrieved
            or trusted.pgn_retrieved_at_utc != pgn_retrieved
            or trusted.game_count != source.game_count
            or trusted.json_parser_version != replayed.contract.json_parser_version
            or trusted.pgn_parser_version != replayed.contract.pgn_parser_version
            or trusted.trust_contract_version != replayed.contract.trust_contract_version
            or trusted.assessor_version != replayed.contract.assessor_version
            or replayed.username != player_id
            or replayed.year != source.year
            or replayed.month != source.month
            or replayed.bundle_id != source.bundle_id
            or replayed.json_acquisition_id != source.json_acquisition_id
            or replayed.pgn_acquisition_id != source.pgn_acquisition_id
            or replayed.admitted_standard_game_count != source.game_count
            or len(replayed.games) + len(replayed.exclusions) != source.game_count
        ):
            raise CohortSourceUniverseV2Error(
                "manifest, trusted inventory, and standard replay disagree"
            )
        if any(
            game.json_source_retrieved_at_utc != json_retrieved
            or game.pgn_source_retrieved_at_utc != pgn_retrieved
            for game in replayed.games
        ):
            raise CohortSourceUniverseV2Error(
                "standard game retrieval clocks differ from manifest"
            )
        contract = replayed.contract
        return SourceUniverseBundleReceipt(
            cohort_player_id=player_id,
            year=source.year,
            month=source.month,
            source_bundle_id=source.bundle_id,
            json_acquisition_id=source.json_acquisition_id,
            pgn_acquisition_id=source.pgn_acquisition_id,
            json_content_sha256=source.json_content_hash,
            pgn_content_sha256=source.pgn_content_hash,
            json_retrieved_at_utc=json_retrieved,
            pgn_retrieved_at_utc=pgn_retrieved,
            bundle_created_at_utc=trusted.created_at_utc,
            source_contract_id=contract.contract_id,
            json_parser_version=contract.json_parser_version,
            pgn_parser_version=contract.pgn_parser_version,
            trust_contract_version=contract.trust_contract_version,
            assessor_version=contract.assessor_version,
            source_classifier_version=trusted.source_classifier_version,
            source_replay_strategy=contract.source_replay_strategy,
            source_scope=contract.source_scope,
            full_month_completeness_claimed=contract.full_month_completeness_claimed,
            performance_persistence_supported=contract.performance_persistence_supported,
            bundle_dispositions=trusted.bundle_dispositions,
            json_dispositions=trusted.json_dispositions,
            pgn_dispositions=trusted.pgn_dispositions,
            manifest_declared_game_lineage_count=source.game_count,
            admitted_standard_game_lineage_count=replayed.admitted_standard_game_count,
            replayable_game_lineage_count=len(replayed.games),
            adapter_excluded_game_lineage_count=len(replayed.exclusions),
            json_raw_game_count=replayed.json_raw_game_count,
            pgn_raw_game_count=replayed.pgn_raw_game_count,
            json_quarantined_game_count=replayed.json_quarantined_game_count,
            pgn_quarantined_game_count=replayed.pgn_quarantined_game_count,
            quarantined_source_game_count=replayed.quarantined_source_game_count,
            chronology_overlap_pair_count=replayed.chronology_overlap_pair_count,
        )
    except CohortSourceUniverseV2Error:
        raise
    except (AttributeError, BoardStructureChunkPlanError, DomainValidationError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "standard source bundle projection failed"
        ) from exc


def _build_chronological_standard_universe_v2_with_replay(
    manifest: CohortManifest,
    *,
    policy: BoardStructureChunkPolicy,
) -> _ChronologicalStandardReplayV2:
    """Rebuild the V1 standard core and retain one replay per stable game."""

    if type(manifest) is not CohortManifest or type(policy) is not BoardStructureChunkPolicy:
        raise CohortSourceUniverseV2Error("standard V2 replay inputs are not exact")
    source_rows = tuple(
        (player.username, player.store_path, source)
        for player in manifest.players
        for source in player.sources
    )
    if not 1 <= len(source_rows) <= MAX_SOURCE_BUNDLES_V2:
        raise CohortSourceUniverseV2Error("standard source bundles exceed V2 bound")
    declared_lineages = sum(source.game_count for _, _, source in source_rows)
    if declared_lineages > MAX_STANDARD_LINEAGE_OCCURRENCES_V2:
        raise CohortSourceUniverseV2Error("standard source lineages exceed V2 bound")
    bundles: list[SourceUniverseBundleReceipt] = []
    groups: dict[str, _GameAccumulatorV2] = {}
    for player_id, store_path, source in source_rows:
        try:
            replayed, trusted = _read_source_bundle_once(
                store_path,
                username=player_id,
                bundle_id=source.bundle_id,
            )
        except (
            BoardStructureChunkPlanError,
            ChessComInventoryError,
            DomainValidationError,
            OSError,
            PerformanceEvidenceError,
        ) as exc:
            raise CohortSourceUniverseV2Error(
                "exact standard paired-source replay failed"
            ) from exc
        bundle = _verify_and_project_standard_bundle_v2(
            source,
            replayed,
            trusted,
            player_id=player_id,
        )
        bundles.append(bundle)
        for game in replayed.games:
            neutral = _neutral_game_mapping(game)
            integrity = _integrity_game_mapping(game)
            lineage = _lineage(
                player_id=player_id,
                bundle=bundle,
                source_game_id=game.source_game_id,
                source_replay_status="replayable",
                game_end_utc=game.end_time_utc,
            )
            previous = groups.get(game.source_game_id)
            if previous is None:
                groups[game.source_game_id] = _GameAccumulatorV2(
                    representative_game=game,
                    representative_exclusion=None,
                    neutral_mapping=neutral,
                    integrity_mapping=integrity,
                    lineages=[lineage],
                )
            else:
                if previous.representative_game is None:
                    raise CohortSourceUniverseV2Error(
                        "standard source game is replayable and adapter-excluded"
                    )
                if previous.neutral_mapping != neutral or previous.integrity_mapping != integrity:
                    raise CohortSourceUniverseV2Error(
                        "duplicate replayable standard game facts disagree"
                    )
                if lineage.lineage_receipt_id in {
                    item.lineage_receipt_id for item in previous.lineages
                }:
                    raise CohortSourceUniverseV2Error("standard source lineage is repeated")
                previous.lineages.append(lineage)
        for exclusion in replayed.exclusions:
            neutral = _neutral_exclusion_mapping(exclusion)
            lineage = _lineage(
                player_id=player_id,
                bundle=bundle,
                source_game_id=exclusion.source_game_id,
                source_replay_status="adapter_excluded",
                game_end_utc=exclusion.end_time_utc,
            )
            previous = groups.get(exclusion.source_game_id)
            if previous is None:
                groups[exclusion.source_game_id] = _GameAccumulatorV2(
                    representative_game=None,
                    representative_exclusion=exclusion,
                    neutral_mapping=neutral,
                    integrity_mapping=None,
                    lineages=[lineage],
                )
            else:
                if previous.representative_exclusion is None:
                    raise CohortSourceUniverseV2Error(
                        "standard source game is adapter-excluded and replayable"
                    )
                if previous.neutral_mapping != neutral:
                    raise CohortSourceUniverseV2Error(
                        "duplicate standard adapter exclusions disagree"
                    )
                if lineage.lineage_receipt_id in {
                    item.lineage_receipt_id for item in previous.lineages
                }:
                    raise CohortSourceUniverseV2Error("standard source lineage is repeated")
                previous.lineages.append(lineage)
    if not groups:
        raise CohortSourceUniverseV2Error("standard source replay yields no games")
    if len(groups) > MAX_STANDARD_GROUPS_V2:
        raise CohortSourceUniverseV2Error("standard source groups exceed V2 bound")
    if sum(len(item.lineages) for item in groups.values()) != declared_lineages:
        raise CohortSourceUniverseV2Error("standard replay does not conserve lineages")
    games: list[SourceUniverseGame] = []
    all_lineages: list[SourceUniverseLineageReceipt] = []
    for source_game_id, group in groups.items():
        lineages = tuple(sorted(group.lineages, key=lambda item: item.lineage_receipt_id))
        all_lineages.extend(lineages)
        bundle_ids = tuple(sorted({item.bundle_receipt_id for item in lineages}))
        if group.representative_game is not None:
            game = group.representative_game
            ply_count = len(game.uci_game.moves)
            if not 0 <= ply_count <= MAX_GAME_PLIES:
                raise CohortSourceUniverseV2Error("single standard game exceeds ply bound")
            try:
                population_status, reason = _population_status(game, policy)
            except BoardStructureChunkPlanError as exc:
                raise CohortSourceUniverseV2Error("standard population policy failed") from exc
            games.append(
                SourceUniverseGame(
                    source_game_id=source_game_id,
                    event_start_utc=game.start_time_utc,
                    game_end_utc=game.end_time_utc,
                    source_replay_status="replayable",
                    board_structure_population_status=population_status,
                    reason_code=reason,
                    source_facts_sha256=_hash_mapping(group.neutral_mapping),
                    white_player_id=game.white_username.casefold(),
                    black_player_id=game.black_username.casefold(),
                    rules=game.rules,
                    rated=game.rated,
                    time_class=game.time_class,
                    time_control=game.time_control,
                    ply_count=ply_count,
                    position_count=ply_count + 1,
                    uci_mainline_sha256=_hash_mapping(list(game.uci_game.moves)),
                    lineage_receipt_ids=tuple(
                        item.lineage_receipt_id for item in lineages
                    ),
                    supporting_bundle_receipt_ids=bundle_ids,
                )
            )
        else:
            exclusion = group.representative_exclusion
            if exclusion is None:
                raise CohortSourceUniverseV2Error("standard source group lacks facts")
            games.append(
                SourceUniverseGame(
                    source_game_id=source_game_id,
                    event_start_utc=exclusion.start_time_utc,
                    game_end_utc=exclusion.end_time_utc,
                    source_replay_status="adapter_excluded",
                    board_structure_population_status="adapter_excluded",
                    reason_code=exclusion.reason_code,
                    source_facts_sha256=_hash_mapping(group.neutral_mapping),
                    white_player_id=None,
                    black_player_id=None,
                    rules=None,
                    rated=None,
                    time_class=None,
                    time_control=None,
                    ply_count=0,
                    position_count=0,
                    uci_mainline_sha256=None,
                    lineage_receipt_ids=tuple(
                        item.lineage_receipt_id for item in lineages
                    ),
                    supporting_bundle_receipt_ids=bundle_ids,
                )
            )
    ordered_games = tuple(sorted(games, key=lambda item: item.ordering_key))
    total_plies = sum(item.ply_count for item in ordered_games)
    total_positions = sum(item.position_count for item in ordered_games)
    if (
        total_plies > MAX_STANDARD_REPLAYABLE_PLIES_V2
        or total_positions > MAX_STANDARD_REPLAYABLE_POSITIONS_V2
    ):
        raise CohortSourceUniverseV2Error(
            "standard replayable positions exceed V2 bound"
        )
    ordered_bundles = tuple(
        sorted(
            bundles,
            key=lambda item: (
                item.cohort_player_id,
                item.year,
                item.month,
                item.source_bundle_id,
            ),
        )
    )
    ordered_lineages = tuple(
        sorted(all_lineages, key=lambda item: item.lineage_receipt_id)
    )
    replayable = tuple(
        item for item in ordered_games if item.source_replay_status == "replayable"
    )
    adapter = tuple(
        item for item in ordered_games if item.source_replay_status == "adapter_excluded"
    )
    coverage = SourceUniverseCoverage(
        source_bundle_count=len(ordered_bundles),
        admitted_standard_game_lineage_count=len(ordered_lineages),
        replayable_game_lineage_count=sum(
            item.source_replay_status == "replayable" for item in ordered_lineages
        ),
        board_population_admitted_game_lineage_count=sum(
            len(item.lineage_receipt_ids)
            for item in ordered_games
            if item.board_structure_population_status == "admitted"
        ),
        board_population_excluded_game_lineage_count=sum(
            len(item.lineage_receipt_ids)
            for item in ordered_games
            if item.board_structure_population_status == "population_excluded"
        ),
        adapter_excluded_game_lineage_count=sum(
            item.source_replay_status == "adapter_excluded" for item in ordered_lineages
        ),
        duplicate_game_lineage_count=len(ordered_lineages) - len(ordered_games),
        unique_game_count=len(ordered_games),
        replayable_game_count=len(replayable),
        adapter_excluded_game_count=len(adapter),
        board_population_admitted_game_count=sum(
            item.board_structure_population_status == "admitted"
            for item in ordered_games
        ),
        board_population_excluded_game_count=sum(
            item.board_structure_population_status == "population_excluded"
            for item in ordered_games
        ),
        total_replayable_ply_count=total_plies,
        total_replayable_position_count=total_positions,
        quarantined_source_game_count=sum(
            item.quarantined_source_game_count for item in ordered_bundles
        ),
    )
    try:
        receipt = BoardStructureSourceUniverseReceipt(
            cohort_key=manifest.cohort_key,
            tracked_player_ids=tuple(player.username for player in manifest.players),
            ordering_rule=policy.source_universe_ordering,
            source_scope="complete-admitted-standard-source-universe-v1",
            duplicate_lineage_policy="preserve-all-and-refuse-factual-conflict-v1",
            adapter_exclusion_policy="typed-zero-ply-whole-game-group-v1",
            bundles=ordered_bundles,
            lineages=ordered_lineages,
            games=ordered_games,
            coverage=coverage,
        )
    except BoardStructureChunkPlanError as exc:
        raise CohortSourceUniverseV2Error(
            "chronological standard source receipt is invalid"
        ) from exc
    representative_games = tuple(
        groups[item.source_game_id].representative_game
        for item in ordered_games
        if item.source_replay_status == "replayable"
    )
    if any(item is None for item in representative_games):
        raise CohortSourceUniverseV2Error(
            "replayable standard group lacks a representative game"
        )
    return _ChronologicalStandardReplayV2(
        receipt=receipt,
        replayable_games=tuple(
            item for item in representative_games if item is not None
        ),
    )


def _build_chronological_standard_universe_v2(
    manifest: CohortManifest,
    *,
    policy: BoardStructureChunkPolicy,
) -> BoardStructureSourceUniverseReceipt:
    """Rebuild the V1 standard core without retaining private game objects."""

    return _build_chronological_standard_universe_v2_with_replay(
        manifest,
        policy=policy,
    ).receipt


def _crosswalk_source_lanes(
    standard: BoardStructureSourceUniverseReceipt,
    quarantine: CohortSourceQuarantineReceiptV1,
) -> tuple[
    tuple[_CohortSourceBundleCrosswalkV2, ...],
    tuple[CohortSourceQuarantineExclusionBindingV2, ...],
]:
    standard_by_key = {
        (item.cohort_player_id, item.year, item.month, item.source_bundle_id): item
        for item in standard.bundles
    }
    quarantine_by_key = {
        (item.cohort_player_id, item.year, item.month, item.source_bundle_id): item
        for item in quarantine.bundle_lineages
    }
    if (
        len(standard_by_key) != len(standard.bundles)
        or len(quarantine_by_key) != len(quarantine.bundle_lineages)
        or set(standard_by_key) != set(quarantine_by_key)
    ):
        raise CohortSourceUniverseV2Error(
            "standard and quarantine bundle support is not one-to-one"
        )
    standard_lineages_by_bundle: dict[str, set[str]] = {
        item.bundle_receipt_id: set() for item in standard.bundles
    }
    for lineage in standard.lineages:
        try:
            standard_lineages_by_bundle[lineage.bundle_receipt_id].add(
                lineage.source_game_id
            )
        except KeyError as exc:
            raise CohortSourceUniverseV2Error(
                "standard lineage references an unknown bundle"
            ) from exc
    crosswalk: list[_CohortSourceBundleCrosswalkV2] = []
    standard_id_by_quarantine_lineage: dict[str, str] = {}
    for key in sorted(standard_by_key):
        standard_bundle = standard_by_key[key]
        q_lineage = quarantine_by_key[key]
        standard_ids = standard_lineages_by_bundle[standard_bundle.bundle_receipt_id]
        json_ids = {item[1] for item in q_lineage.json_admitted_members}
        pgn_ids = {item[1] for item in q_lineage.pgn_admitted_members}
        if (
            standard_bundle.json_acquisition_id != q_lineage.json_acquisition_id
            or standard_bundle.pgn_acquisition_id != q_lineage.pgn_acquisition_id
            or standard_bundle.json_content_sha256 != q_lineage.json_content_sha256
            or standard_bundle.pgn_content_sha256 != q_lineage.pgn_content_sha256
            or standard_bundle.json_retrieved_at_utc != q_lineage.json_retrieved_at_utc
            or standard_bundle.pgn_retrieved_at_utc != q_lineage.pgn_retrieved_at_utc
            or standard_bundle.json_parser_version != q_lineage.json_parser_version
            or standard_bundle.pgn_parser_version != q_lineage.pgn_parser_version
            or standard_bundle.trust_contract_version != q_lineage.trust_contract_version
            or standard_bundle.assessor_version != q_lineage.assessor_version
            or standard_bundle.source_classifier_version
            != q_lineage.source_classifier_version
            or standard_bundle.bundle_created_at_utc != q_lineage.bundle_created_at_utc
            or standard_bundle.manifest_declared_game_lineage_count
            != q_lineage.manifest_declared_admitted_standard_count
            or standard_bundle.admitted_standard_game_lineage_count
            != q_lineage.admitted_standard_count
            or standard_bundle.json_raw_game_count != q_lineage.json_raw_record_count
            or standard_bundle.pgn_raw_game_count != q_lineage.pgn_raw_record_count
            or standard_bundle.json_quarantined_game_count
            != q_lineage.json_quarantine_record_count
            or standard_bundle.pgn_quarantined_game_count
            != q_lineage.pgn_quarantine_record_count
            or standard_bundle.quarantined_source_game_count
            != q_lineage.quarantine_stable_game_count
            or standard_ids != json_ids
            or standard_ids != pgn_ids
        ):
            raise CohortSourceUniverseV2Error(
                "bundle provenance or admitted stable-ID crosswalk disagrees"
            )
        row = _CohortSourceBundleCrosswalkV2(
            quarantine_bundle_lineage_id=q_lineage._bundle_lineage_id,
            standard_bundle_receipt_id=standard_bundle.bundle_receipt_id,
            cohort_player_id=key[0],
            year=key[1],
            month=key[2],
            source_bundle_id=key[3],
        )
        crosswalk.append(row)
        standard_id_by_quarantine_lineage[q_lineage._bundle_lineage_id] = (
            standard_bundle.bundle_receipt_id
        )
    standard_game_ids = {item.source_game_id for item in standard.games}
    quarantine_game_ids = {
        item.source_game_id for item in quarantine.resolved_exclusions
    }
    if standard_game_ids & quarantine_game_ids:
        raise CohortSourceUniverseV2Error("standard and quarantine stable IDs collide")
    bindings: list[CohortSourceQuarantineExclusionBindingV2] = []
    for exclusion in quarantine.resolved_exclusions:
        try:
            supporting_standard_ids = tuple(
                sorted(
                    standard_id_by_quarantine_lineage[lineage_id]
                    for lineage_id in exclusion.supporting_bundle_lineage_ids
                )
            )
        except KeyError as exc:
            raise CohortSourceUniverseV2Error(
                "quarantine exclusion has foreign bundle support"
            ) from exc
        bindings.append(
            CohortSourceQuarantineExclusionBindingV2(
                portable_exclusion=exclusion,
                supporting_standard_source_bundle_receipt_ids=supporting_standard_ids,
            )
        )
    return tuple(crosswalk), tuple(bindings)


@dataclass(frozen=True, slots=True)
class _JointSourceGenerationSnapshot:
    manifest: CohortManifest
    manifest_bytes: bytes
    generation_rows: tuple[tuple[object, ...], ...]


def _canonical_manifest_path(value: object) -> Path:
    if (
        type(value) is not type(Path())
        or not value.is_absolute()  # type: ignore[union-attr]
        or value != value.resolve(strict=False)  # type: ignore[union-attr]
    ):
        raise CohortSourceUniverseV2Error("manifest path must be canonical absolute")
    return value  # type: ignore[return-value]


def _snapshot_manifest_and_generations(
    manifest_path: Path,
) -> _JointSourceGenerationSnapshot:
    """Snapshot the canonical manifest and every selected raw/store generation."""

    path = _canonical_manifest_path(manifest_path)
    try:
        manifest = load_cohort_manifest(path)
        manifest_bytes = render_cohort_manifest(manifest)
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("cohort manifest replay failed") from exc
    if type(manifest) is not CohortManifest:
        raise CohortSourceUniverseV2Error("manifest replay returned an unexpected type")
    source_rows = tuple(
        (player.username, player.store_path, source)
        for player in manifest.players
        for source in player.sources
    )
    if not 1 <= len(source_rows) <= MAX_SOURCE_BUNDLES_V2:
        raise CohortSourceUniverseV2Error("manifest source bundles exceed V2 bound")
    declared = sum(source.game_count for _, _, source in source_rows)
    if declared > MAX_STANDARD_LINEAGE_OCCURRENCES_V2:
        raise CohortSourceUniverseV2Error("manifest standard lineages exceed V2 bound")
    generations: list[tuple[object, ...]] = []
    for player_id, store_path, source in source_rows:
        try:
            generation = _source_generation(
                store_path,
                json_content_hash=source.json_content_hash,
                pgn_content_hash=source.pgn_content_hash,
            )
        except (CohortSourceQuarantineError, OSError, TypeError, ValueError) as exc:
            raise CohortSourceUniverseV2Error(
                "joint source generation snapshot failed"
            ) from exc
        generations.append(
            (
                player_id,
                source.year,
                source.month,
                source.bundle_id,
                store_path,
                source.json_content_hash,
                source.pgn_content_hash,
                generation,
            )
        )
    return _JointSourceGenerationSnapshot(
        manifest=manifest,
        manifest_bytes=manifest_bytes,
        generation_rows=tuple(generations),
    )


def _quarantine_receipt_byte_size(
    receipt: CohortSourceQuarantineReceiptV1,
) -> int:
    try:
        _, raw = _identified_canonical_json_bytes(
            QUARANTINE_RECEIPT_VERSION,
            "receipt_id",
            receipt._unchecked_content_mapping(),
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "quarantine receipt cannot be canonically bound"
        ) from exc
    return len(raw)


def _build_source_universe_receipt_v2(
    standard: BoardStructureSourceUniverseReceipt,
    quarantine: CohortSourceQuarantineReceiptV1,
) -> CohortSourceUniverseReceiptV2:
    if (
        quarantine.policy != DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1
        or quarantine.policy.contract_version != QUARANTINE_POLICY_VERSION
        or quarantine.contract_version != QUARANTINE_RECEIPT_VERSION
        or quarantine.coverage.source_universe_v2_input_status != "ready"
        or quarantine.coverage.fatal_unresolved_record_count != 0
        or quarantine.unresolved_records
    ):
        raise CohortSourceUniverseV2Error(
            "quarantine resolver is blocked, foreign, or version-mismatched"
        )
    if _quarantine_receipt_byte_size(quarantine) > MAX_QUARANTINE_RECEIPT_BYTES_V2:
        raise CohortSourceUniverseV2Error("quarantine receipt exceeds 64 MiB bound")
    if len(quarantine.resolved_exclusions) > MAX_QUARANTINE_GROUPS_V2:
        raise CohortSourceUniverseV2Error("resolved quarantine groups exceed V2 bound")
    if (
        quarantine.coverage.resolved_lineage_occurrence_count
        > MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2
    ):
        raise CohortSourceUniverseV2Error(
            "resolved quarantine lineages exceed V2 bound"
        )
    crosswalk, bindings = _crosswalk_source_lanes(standard, quarantine)
    coverage = _coverage_v2(standard, quarantine)
    return CohortSourceUniverseReceiptV2(
        cohort_key=standard.cohort_key,
        tracked_player_ids=standard.tracked_player_ids,
        chronological_standard_universe=standard,
        quarantine_receipt=quarantine,
        bundle_crosswalk=crosswalk,
        quarantine_exclusion_bindings=bindings,
        coverage=coverage,
    )


def _portable_partition_v2(
    source_universe: CohortSourceUniverseReceiptV2,
    standard_partition: CohortPortableTargetPartitionDecision,
    *,
    policy: BoardStructureChunkPolicy,
) -> CohortPortableSourcePartitionDecisionV2:
    quarantine_id = _structural_quarantine_receipt_id(
        source_universe.quarantine_receipt
    )
    return CohortPortableSourcePartitionDecisionV2(
        full_source_universe_id=source_universe._full_source_universe_id,
        chronological_standard_universe_id=(
            source_universe.chronological_standard_universe.source_universe_id
        ),
        policy_id=policy.policy_id,
        quarantine_policy_id=source_universe.quarantine_receipt.policy.policy_id,
        quarantine_receipt_id=quarantine_id,
        standard_partition_decision=standard_partition,
        quarantine_exclusions=tuple(
            item.portable_exclusion
            for item in source_universe.quarantine_exclusion_bindings
        ),
        quarantine_exclusions_have_event_start_clocks=False,
    )


def _wrap_target_chunks_v2(
    source_universe: CohortSourceUniverseReceiptV2,
    partition: CohortPortableSourcePartitionDecisionV2,
    standard_chunks: tuple[BoardStructureTargetChunkReceipt, ...],
) -> tuple[CohortTargetChunkReceiptV2, ...]:
    chunks: list[CohortTargetChunkReceiptV2] = []
    previous_id: str | None = None
    for standard in standard_chunks:
        chunk = CohortTargetChunkReceiptV2(
            full_source_universe_id=source_universe._full_source_universe_id,
            chronological_standard_universe_id=(
                source_universe.chronological_standard_universe.source_universe_id
            ),
            portable_partition_decision_v2_id=partition._partition_decision_id,
            standard_partition_decision_id=(
                partition.standard_partition_decision.partition_decision_id
            ),
            portable_membership_id=standard.portable_membership_id,
            chunk_index=standard.chunk_index,
            previous_chunk_receipt_v2_id=previous_id,
            standard_chunk_receipt=standard,
            quarantine_exclusions_in_chunk=False,
            quarantine_exclusions_define_reference_history=False,
            chunk_membership_may_define_reference_history=False,
        )
        chunks.append(chunk)
        previous_id = chunk._chunk_receipt_id
    return tuple(chunks)


def _claim_boundary_v2() -> dict[str, object]:
    return {
        "artifact_kind": (
            "authenticated-four-way-source-universe-and-bounded-target-chunk-plan-v2"
        ),
        "adapter_exclusions_are_clock_authenticated_standard_groups": True,
        "board_structure_rows_emitted": 0,
        "calibration_or_training_rows_constructed": False,
        "chunk_membership_defines_reference_history": False,
        "coefficients_fitted": False,
        "database_writes": 0,
        "engine_evaluations_read": 0,
        "engine_processes_started": 0,
        "full_source_universe_has_four_disjoint_partitions": True,
        "full_source_universe_includes_clockless_quarantine_exclusions": True,
        "game_outcomes_or_postgame_ratings_projected": False,
        "holdout_consumed": False,
        "local_paths_projected": False,
        "matchup_scores_or_probabilities_emitted": False,
        "network_requests": 0,
        "no_reduced_or_synthetic_manifest_constructed": True,
        "portable_inner_standard_partition_is_v1_unchanged": True,
        "public_plan_claim_requires_complete_fresh_dual_source_replay": True,
        "quarantine_exclusions_define_event_clocks": False,
        "quarantine_exclusions_define_history": False,
        "quarantine_exclusions_enter_chunks_or_resource_estimates": False,
        "quarantine_exclusions_are_board_or_player_game_rows": False,
        "raw_member_rows_are_game_lineages": False,
        "silent_truncation_or_quarantine_zero_relabel_authorized": False,
        "standard_reference_history_uses_only_clock_authenticated_universe": True,
        "target_chunks_contain_only_exact_rated_blitz_180_standard_games": True,
        "temporal_history_materialized": False,
        "unresolved_quarantine_records_accepted": False,
        "v1_contracts_or_behavior_modified": False,
    }


@dataclass(frozen=True, slots=True)
class CohortSourceChunkPlanV2:
    policy: BoardStructureChunkPolicy
    source_universe: CohortSourceUniverseReceiptV2
    partition_decision: CohortPortableSourcePartitionDecisionV2
    chunks: tuple[CohortTargetChunkReceiptV2, ...]
    manifest_path: Path = field(repr=False, compare=False)
    contract_version: str = SOURCE_CHUNK_PLAN_V2_VERSION

    def __post_init__(self) -> None:
        _validated_instance(self.policy, BoardStructureChunkPolicy, "V2 chunk policy")
        _validated_instance(
            self.source_universe,
            CohortSourceUniverseReceiptV2,
            "V2 source universe",
        )
        _validated_instance(
            self.partition_decision,
            CohortPortableSourcePartitionDecisionV2,
            "V2 portable partition",
        )
        _canonical_manifest_path(self.manifest_path)
        standard = self.source_universe.chronological_standard_universe
        try:
            expected_standard_partition, expected_standard_chunks = (
                _partition_source_universe(standard, policy=self.policy)
            )
        except BoardStructureChunkPlanError as exc:
            raise CohortSourceUniverseV2Error(
                "standard-core target partition is invalid"
            ) from exc
        expected_partition = _portable_partition_v2(
            self.source_universe,
            expected_standard_partition,
            policy=self.policy,
        )
        if self.partition_decision != expected_partition:
            raise CohortSourceUniverseV2Error(
                "V2 portable partition differs from exact source universe"
            )
        if type(self.chunks) is not tuple or not 1 <= len(self.chunks) <= self.policy.max_chunks:
            raise CohortSourceUniverseV2Error("V2 target chunks exceed policy")
        for item in self.chunks:
            _validated_instance(item, CohortTargetChunkReceiptV2, "V2 target chunk")
        expected_chunks = _wrap_target_chunks_v2(
            self.source_universe,
            self.partition_decision,
            expected_standard_chunks,
        )
        if self.chunks != expected_chunks:
            raise CohortSourceUniverseV2Error(
                "V2 chunks differ from unchanged standard-core chunks"
            )
        if (
            type(self.contract_version) is not str
            or self.contract_version != SOURCE_CHUNK_PLAN_V2_VERSION
        ):
            raise CohortSourceUniverseV2Error("V2 source chunk plan version is unsupported")
        try:
            _, raw = _identified_canonical_json_bytes(
                SOURCE_CHUNK_PLAN_V2_VERSION,
                "plan_id",
                self._unchecked_content_mapping(),
            )
        except (TypeError, UnicodeEncodeError, ValueError) as exc:
            raise CohortSourceUniverseV2Error(
                "V2 source chunk plan cannot be canonically bound"
            ) from exc
        if not 1 <= len(raw) <= MAX_V2_PLAN_BYTES:
            raise CohortSourceUniverseV2Error("V2 source chunk plan exceeds 64 MiB")

    def _unchecked_content_mapping(self) -> dict[str, object]:
        return {
            "chunks": [item._mapping() for item in self.chunks],
            "claim_boundary": _claim_boundary_v2(),
            "contract_version": self.contract_version,
            "partition_decision": self.partition_decision._mapping(),
            "policy": self.policy.to_mapping(),
            "source_universe": self.source_universe._mapping(),
        }

    def _validated_content_mapping(self) -> dict[str, object]:
        try:
            self.__post_init__()
            rebuilt = _build_cohort_source_chunk_plan_v2_from_file(
                self.manifest_path,
                policy=self.policy,
            )
            current = self._unchecked_content_mapping()
            _, current_bytes = _identified_canonical_json_bytes(
                SOURCE_CHUNK_PLAN_V2_VERSION,
                "plan_id",
                current,
            )
            _, rebuilt_bytes = _identified_canonical_json_bytes(
                SOURCE_CHUNK_PLAN_V2_VERSION,
                "plan_id",
                rebuilt._unchecked_content_mapping(),
            )
            if current_bytes != rebuilt_bytes:
                raise CohortSourceUniverseV2Error(
                    "V2 plan differs from complete fresh dual-source replay"
                )
            return current
        except CohortSourceUniverseV2Error:
            raise
        except (
            AttributeError,
            BoardStructureChunkPlanError,
            CohortSourceQuarantineError,
            KeyError,
            StopIteration,
            TypeError,
            UnicodeEncodeError,
            ValueError,
        ) as exc:
            raise CohortSourceUniverseV2Error(
                "V2 source chunk plan is structurally invalid"
            ) from exc

    @property
    def plan_id(self) -> str:
        content = self._validated_content_mapping()
        return semantic_id(SOURCE_CHUNK_PLAN_V2_VERSION, content)

    def to_mapping(self) -> dict[str, object]:
        content = self._validated_content_mapping()
        return {
            "plan_id": semantic_id(SOURCE_CHUNK_PLAN_V2_VERSION, content),
            **content,
        }


@dataclass(frozen=True, slots=True)
class _CohortSourceChunkPlanReplayV2:
    plan: CohortSourceChunkPlanV2
    replayable_games: tuple[ValidatedPerformanceGame, ...]

    def __post_init__(self) -> None:
        _validated_instance(
            self.plan,
            CohortSourceChunkPlanV2,
            "V2 plan replay carrier plan",
        )
        _ChronologicalStandardReplayV2(
            receipt=self.plan.source_universe.chronological_standard_universe,
            replayable_games=self.replayable_games,
        )


def _build_cohort_source_chunk_plan_v2_with_replay_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureChunkPolicy,
) -> _CohortSourceChunkPlanReplayV2:
    if type(policy) is not BoardStructureChunkPolicy:
        raise CohortSourceUniverseV2Error("V2 builder requires exact typed policy")
    try:
        policy.__post_init__()
    except BoardStructureChunkPlanError as exc:
        raise CohortSourceUniverseV2Error("V2 chunk policy is invalid") from exc
    path = _canonical_manifest_path(manifest_path)
    initial = _snapshot_manifest_and_generations(path)
    try:
        quarantine = _build_cohort_source_quarantine_receipt_from_file(
            path,
            policy=DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1,
        )
    except (CohortSourceQuarantineError, DomainValidationError, OSError) as exc:
        raise CohortSourceUniverseV2Error(
            "fresh quarantine source replay failed"
        ) from exc
    if (
        type(quarantine) is not CohortSourceQuarantineReceiptV1
        or quarantine.policy != DEFAULT_COHORT_SOURCE_QUARANTINE_POLICY_V1
        or quarantine.contract_version != QUARANTINE_RECEIPT_VERSION
        or quarantine.coverage.source_universe_v2_input_status != "ready"
        or quarantine.coverage.fatal_unresolved_record_count != 0
        or quarantine.unresolved_records
    ):
        raise CohortSourceUniverseV2Error(
            "quarantine resolver blocked V2 before standard plan construction"
        )
    if _quarantine_receipt_byte_size(quarantine) > MAX_QUARANTINE_RECEIPT_BYTES_V2:
        raise CohortSourceUniverseV2Error("quarantine receipt exceeds V2 bound")
    standard_replay = _build_chronological_standard_universe_v2_with_replay(
        initial.manifest,
        policy=policy,
    )
    standard = standard_replay.receipt
    final = _snapshot_manifest_and_generations(path)
    if (
        final.manifest_bytes != initial.manifest_bytes
        or final.generation_rows != initial.generation_rows
    ):
        raise CohortSourceUniverseV2Error(
            "manifest or source generation changed during joint dual-source replay"
        )
    source_universe = _build_source_universe_receipt_v2(standard, quarantine)
    try:
        standard_partition, standard_chunks = _partition_source_universe(
            standard,
            policy=policy,
        )
    except BoardStructureChunkPlanError as exc:
        raise CohortSourceUniverseV2Error(
            "unchanged standard-core target partition failed"
        ) from exc
    partition = _portable_partition_v2(
        source_universe,
        standard_partition,
        policy=policy,
    )
    chunks = _wrap_target_chunks_v2(source_universe, partition, standard_chunks)
    plan = CohortSourceChunkPlanV2(
        policy=policy,
        source_universe=source_universe,
        partition_decision=partition,
        chunks=chunks,
        manifest_path=path,
    )
    return _CohortSourceChunkPlanReplayV2(
        plan=plan,
        replayable_games=standard_replay.replayable_games,
    )


def _build_cohort_source_chunk_plan_v2_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureChunkPolicy,
) -> CohortSourceChunkPlanV2:
    """Build only the public V2 plan and discard private replay objects."""

    return _build_cohort_source_chunk_plan_v2_with_replay_from_file(
        manifest_path,
        policy=policy,
    ).plan


def build_cohort_source_chunk_plan_v2_from_file(
    manifest_path: Path,
    *,
    policy: BoardStructureChunkPolicy = DEFAULT_COHORT_SOURCE_CHUNK_POLICY,
) -> CohortSourceChunkPlanV2:
    """Freshly replay both source lanes and plan standard-only target chunks."""

    return _build_cohort_source_chunk_plan_v2_from_file(
        manifest_path,
        policy=policy,
    )


def render_cohort_source_chunk_plan_v2_bytes(
    value: CohortSourceChunkPlanV2,
) -> bytes:
    """Freshly replay and canonically render one V2 plan root."""

    if type(value) is not CohortSourceChunkPlanV2:
        raise CohortSourceUniverseV2Error("V2 render requires exact typed plan")
    content = value._validated_content_mapping()
    try:
        _, raw = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_V2_VERSION,
            "plan_id",
            content,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("V2 plan cannot be canonically rendered") from exc
    if not 1 <= len(raw) <= MAX_V2_PLAN_BYTES:
        raise CohortSourceUniverseV2Error("V2 rendered plan exceeds 64 MiB")
    return raw


def _json_depth_preflight_v2(text: str) -> None:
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
                raise CohortSourceUniverseV2Error("V2 plan JSON exceeds depth bound")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise CohortSourceUniverseV2Error("V2 plan bytes are not valid JSON")
    if depth != 0 or in_string:
        raise CohortSourceUniverseV2Error("V2 plan bytes are not valid JSON")


def _unique_object_v2(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise CohortSourceUniverseV2Error(f"V2 plan JSON duplicates key: {key}")
        output[key] = value
    return output


def _parse_integer_v2(value: str) -> int:
    digits = value[1:] if value.startswith("-") else value
    if len(digits) > MAX_JSON_INTEGER_DIGITS_V2:
        raise CohortSourceUniverseV2Error("V2 plan integer exceeds digit bound")
    try:
        return int(value)
    except ValueError as exc:
        raise CohortSourceUniverseV2Error("V2 plan integer is invalid") from exc


def _reject_float_v2(value: str) -> float:
    raise CohortSourceUniverseV2Error("V2 plan JSON floats are unsupported")


def _reject_constant_v2(value: str) -> object:
    raise CohortSourceUniverseV2Error(
        f"V2 plan JSON constant is unsupported: {value}"
    )


def _exact_mapping_v2(
    value: object,
    keys: set[str],
    label: str,
) -> dict[str, object]:
    if type(value) is not dict or set(value) != keys:
        raise CohortSourceUniverseV2Error(f"{label} has an unsupported schema")
    return value


def _parse_policy_v2(value: object) -> BoardStructureChunkPolicy:
    mapping = _exact_mapping_v2(
        value,
        {"policy_id", *BoardStructureChunkPolicy.__dataclass_fields__},
        "V2 source chunk policy",
    )
    try:
        policy = BoardStructureChunkPolicy(
            **{
                name: mapping[name]
                for name in BoardStructureChunkPolicy.__dataclass_fields__
            }
        )
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("V2 source chunk policy is invalid") from exc
    if policy.to_mapping() != mapping:
        raise CohortSourceUniverseV2Error("V2 source chunk policy identity is invalid")
    return policy


def _bounded_list(
    value: object,
    label: str,
    *,
    maximum: int,
    minimum: int = 0,
) -> list[object]:
    if type(value) is not list or not minimum <= len(value) <= maximum:
        raise CohortSourceUniverseV2Error(f"{label} exceeds its bound")
    return value


def _bounded_object_list(
    value: object,
    label: str,
    *,
    maximum: int,
    minimum: int = 0,
) -> list[dict[str, object]]:
    rows = _bounded_list(value, label, maximum=maximum, minimum=minimum)
    if any(type(item) is not dict for item in rows):
        raise CohortSourceUniverseV2Error(f"{label} must contain exact objects")
    return rows  # type: ignore[return-value]


def _preflight_nested_id_list(
    value: object,
    label: str,
    *,
    maximum: int,
    prefix: str,
    minimum: int = 0,
) -> list[object]:
    rows = _bounded_list(value, label, maximum=maximum, minimum=minimum)
    for item in rows:
        _identifier(item, f"{label} item", prefix=prefix)
    if len(set(rows)) != len(rows):
        raise CohortSourceUniverseV2Error(f"{label} repeats an identity")
    return rows


def _preflight_quarantine_exclusion_mapping(
    value: object,
    label: str,
) -> dict[str, object]:
    row = _exact_mapping_v2(
        value,
        {
            "canonical_game_url",
            "contract_version",
            "downstream_disposition",
            "embedded_pgn_state",
            "event_start_status",
            "normalized_variant",
            "opposite_source_absence_rule",
            "portable_exclusion_id",
            "resolution_code",
            "source_game_id",
            "source_presence",
            "source_reason_code",
            "supporting_bundle_lineage_ids",
            "supporting_member_receipt_ids",
        },
        label,
    )
    _preflight_nested_id_list(
        row["supporting_bundle_lineage_ids"],
        f"{label} bundle support",
        maximum=MAX_SOURCE_BUNDLES_V2,
        prefix=QUARANTINE_BUNDLE_LINEAGE_VERSION,
        minimum=1,
    )
    _preflight_nested_id_list(
        row["supporting_member_receipt_ids"],
        f"{label} member support",
        maximum=MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
        prefix="chesscom-quarantine-member-receipt-v1",
        minimum=1,
    )
    return row


def _preflight_v2_shape(root: dict[str, object], policy: BoardStructureChunkPolicy) -> None:
    chunks = _bounded_object_list(
        root["chunks"],
        "V2 chunks",
        minimum=1,
        maximum=policy.max_chunks,
    )
    source = _exact_mapping_v2(
        root["source_universe"],
        {
            "bundle_crosswalk",
            "chronological_standard_universe",
            "chronological_standard_universe_id",
            "cohort_key",
            "contract_version",
            "coverage",
            "full_source_universe_id",
            "quarantine_exclusion_bindings",
            "quarantine_policy_id",
            "quarantine_receipt",
            "quarantine_receipt_id",
            "tracked_player_ids",
        },
        "V2 source universe",
    )
    standard = source["chronological_standard_universe"]
    quarantine = source["quarantine_receipt"]
    if type(standard) is not dict or type(quarantine) is not dict:
        raise CohortSourceUniverseV2Error("V2 nested source lanes must be objects")
    tracked_players = _bounded_list(
        source["tracked_player_ids"],
        "V2 tracked players",
        minimum=1,
        maximum=MAX_COHORT_PLAYERS,
    )
    for player in tracked_players:
        _identifier(player, "V2 tracked player")
    standard_bundles = _bounded_object_list(
        standard.get("bundles"),
        "V2 standard bundles",
        minimum=1,
        maximum=MAX_SOURCE_BUNDLES_V2,
    )
    for index, bundle in enumerate(standard_bundles):
        for name in ("bundle_dispositions", "json_dispositions", "pgn_dispositions"):
            dispositions = _bounded_list(
                bundle.get(name),
                f"V2 standard bundle {index} {name}",
                minimum=2,
                maximum=2,
            )
            if any(type(item) is not str for item in dispositions):
                raise CohortSourceUniverseV2Error(
                    "V2 standard bundle dispositions must be exact strings"
                )
    standard_lineages = _bounded_object_list(
        standard.get("lineages"),
        "V2 standard lineages",
        minimum=1,
        maximum=MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
    )
    standard_games = _bounded_object_list(
        standard.get("games"),
        "V2 standard games",
        minimum=1,
        maximum=MAX_STANDARD_GROUPS_V2,
    )
    for index, game in enumerate(standard_games):
        _preflight_nested_id_list(
            game.get("lineage_receipt_ids"),
            f"V2 standard game {index} lineages",
            maximum=MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            prefix=SOURCE_UNIVERSE_LINEAGE_VERSION,
            minimum=1,
        )
        _preflight_nested_id_list(
            game.get("supporting_bundle_receipt_ids"),
            f"V2 standard game {index} bundles",
            maximum=MAX_SOURCE_BUNDLES_V2,
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
            minimum=1,
        )
    crosswalks = _bounded_object_list(
        source["bundle_crosswalk"],
        "V2 bundle crosswalk",
        minimum=1,
        maximum=MAX_SOURCE_BUNDLES_V2,
    )
    for index, row in enumerate(crosswalks):
        _identifier(
            row.get("quarantine_bundle_lineage_id"),
            f"V2 crosswalk {index} quarantine lineage",
            prefix=QUARANTINE_BUNDLE_LINEAGE_VERSION,
        )
        _identifier(
            row.get("standard_bundle_receipt_id"),
            f"V2 crosswalk {index} standard bundle",
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
        )
    bindings = _bounded_object_list(
        source["quarantine_exclusion_bindings"],
        "V2 quarantine bindings",
        maximum=MAX_QUARANTINE_GROUPS_V2,
    )
    for index, binding in enumerate(bindings):
        binding_row = _exact_mapping_v2(
            binding,
            {
                "binding_id",
                "contract_version",
                "portable_exclusion",
                "supporting_standard_source_bundle_receipt_ids",
            },
            f"V2 quarantine binding {index}",
        )
        _preflight_quarantine_exclusion_mapping(
            binding_row["portable_exclusion"],
            f"V2 quarantine binding {index} exclusion",
        )
        _preflight_nested_id_list(
            binding_row["supporting_standard_source_bundle_receipt_ids"],
            f"V2 quarantine binding {index} standard bundles",
            maximum=MAX_SOURCE_BUNDLES_V2,
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
            minimum=1,
        )
    q_lineages = _bounded_object_list(
        quarantine.get("bundle_lineages"),
        "V2 quarantine bundle lineages",
        minimum=1,
        maximum=MAX_SOURCE_BUNDLES_V2,
    )
    for index, lineage in enumerate(q_lineages):
        for name in ("json_admitted_members", "pgn_admitted_members"):
            admitted = _bounded_object_list(
                lineage.get(name),
                f"V2 quarantine lineage {index} {name}",
                minimum=1,
                maximum=10_000,
            )
            for member in admitted:
                _identifier(
                    member.get("source_game_id"),
                    f"V2 quarantine lineage {index} admitted game",
                    prefix="chesscom-game-v1",
                )
        _preflight_nested_id_list(
            lineage.get("json_quarantine_member_receipt_ids"),
            f"V2 quarantine lineage {index} JSON members",
            maximum=MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            prefix="chesscom-quarantine-member-receipt-v1",
        )
        _preflight_nested_id_list(
            lineage.get("pgn_quarantine_member_receipt_ids"),
            f"V2 quarantine lineage {index} PGN members",
            maximum=MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
            prefix="chesscom-quarantine-member-receipt-v1",
        )
        _preflight_nested_id_list(
            lineage.get("quarantine_source_game_ids"),
            f"V2 quarantine lineage {index} source games",
            maximum=MAX_QUARANTINE_GROUPS_V2,
            prefix="chesscom-game-v1",
        )
    q_members = _bounded_object_list(
        quarantine.get("member_receipts"),
        "V2 quarantine member receipts",
        maximum=MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
    )
    for index, member in enumerate(q_members):
        player_facts = _bounded_object_list(
            member.get("player_ids_by_color"),
            f"V2 quarantine member {index} player facts",
            minimum=2,
            maximum=2,
        )
        for fact in player_facts:
            _identifier(
                fact.get("player_id"),
                f"V2 quarantine member {index} player",
            )
    resolved = _bounded_object_list(
        quarantine.get("resolved_exclusions"),
        "V2 resolved quarantine exclusions",
        maximum=MAX_QUARANTINE_GROUPS_V2,
    )
    for index, exclusion in enumerate(resolved):
        _preflight_quarantine_exclusion_mapping(
            exclusion,
            f"V2 resolved quarantine exclusion {index}",
        )
    unresolved = _bounded_object_list(
        quarantine.get("unresolved_records"),
        "V2 unresolved quarantine records",
        maximum=MAX_QUARANTINE_GROUPS_V2,
    )
    if unresolved:
        raise CohortSourceUniverseV2Error("V2 cannot accept unresolved quarantine records")
    partition = root["partition_decision"]
    if type(partition) is not dict:
        raise CohortSourceUniverseV2Error("V2 partition must be an object")
    portable_q = _bounded_object_list(
        partition.get("quarantine_exclusions"),
        "V2 portable quarantine exclusions",
        maximum=MAX_QUARANTINE_GROUPS_V2,
    )
    for index, exclusion in enumerate(portable_q):
        _preflight_quarantine_exclusion_mapping(
            exclusion,
            f"V2 portable quarantine exclusion {index}",
        )
    inner = partition.get("standard_partition_decision")
    if type(inner) is not dict:
        raise CohortSourceUniverseV2Error("V2 standard partition must be an object")
    _bounded_object_list(
        inner.get("members"),
        "V2 standard partition members",
        minimum=1,
        maximum=MAX_STANDARD_GROUPS_V2,
    )
    inner_chunks = _bounded_list(
        inner.get("target_chunk_source_game_ids"),
        "V2 standard target memberships",
        minimum=1,
        maximum=policy.max_chunks,
    )
    if len(inner_chunks) != len(chunks):
        raise CohortSourceUniverseV2Error("V2 chunk arrays have different cardinality")
    for index, member_ids in enumerate(inner_chunks):
        _preflight_nested_id_list(
            member_ids,
            f"V2 standard target membership {index}",
            maximum=policy.max_chunk_games,
            prefix="chesscom-game-v1",
            minimum=1,
        )
    for index, chunk in enumerate(chunks):
        chunk_row = _exact_mapping_v2(
            chunk,
            {
                "chronological_standard_universe_id",
                "chunk_index",
                "chunk_membership_may_define_reference_history",
                "chunk_receipt_id",
                "contract_version",
                "full_source_universe_id",
                "portable_membership_id",
                "portable_partition_decision_v2_id",
                "previous_chunk_receipt_v2_id",
                "quarantine_exclusions_define_reference_history",
                "quarantine_exclusions_in_chunk",
                "standard_chunk_receipt",
                "standard_partition_decision_id",
            },
            f"V2 chunk {index}",
        )
        standard_chunk = chunk_row["standard_chunk_receipt"]
        if type(standard_chunk) is not dict:
            raise CohortSourceUniverseV2Error(
                f"V2 standard chunk {index} must be an object"
            )
        _preflight_nested_id_list(
            standard_chunk.get("member_source_game_ids"),
            f"V2 standard chunk {index} source games",
            maximum=policy.max_chunk_games,
            prefix="chesscom-game-v1",
            minimum=1,
        )
        _preflight_nested_id_list(
            standard_chunk.get("member_universe_game_ids"),
            f"V2 standard chunk {index} universe games",
            maximum=policy.max_chunk_games,
            prefix=SOURCE_UNIVERSE_GAME_VERSION,
            minimum=1,
        )
        _preflight_nested_id_list(
            standard_chunk.get("supporting_bundle_receipt_ids"),
            f"V2 standard chunk {index} bundles",
            maximum=policy.max_chunk_bundles,
            prefix=SOURCE_UNIVERSE_BUNDLE_VERSION,
            minimum=1,
        )
        _preflight_nested_id_list(
            standard_chunk.get("lineage_receipt_ids"),
            f"V2 standard chunk {index} lineages",
            maximum=policy.max_chunk_lineages,
            prefix=SOURCE_UNIVERSE_LINEAGE_VERSION,
            minimum=1,
        )
        for name, maximum in (
            ("game_count", policy.max_chunk_games),
            ("bundle_count", policy.max_chunk_bundles),
            ("lineage_count", policy.max_chunk_lineages),
            ("ply_count", policy.max_chunk_plies),
            ("position_count", policy.max_chunk_positions),
            ("estimated_canonical_bytes", policy.max_chunk_estimated_canonical_bytes),
        ):
            _integer(
                standard_chunk.get(name),
                f"V2 standard chunk {index} {name}",
                minimum=0 if name in {"ply_count", "position_count"} else 1,
                maximum=maximum,
            )


def _parse_utc_scalar_v2(value: object, label: str) -> datetime:
    text = _text(value, label)
    try:
        return parse_utc_text(text, label)
    except DomainValidationError as exc:
        raise CohortSourceUniverseV2Error(f"{label} is invalid") from exc


def _as_tuple_v2(value: object, label: str, *, maximum: int) -> tuple[object, ...]:
    rows = _bounded_list(value, label, maximum=maximum)
    return tuple(rows)


def _require_exact_reconstruction(
    actual: object,
    expected: object,
    label: str,
) -> None:
    if actual != expected:
        raise CohortSourceUniverseV2Error(f"{label} identity or canonical mapping is invalid")


def _parse_standard_bundle_v2(value: object) -> SourceUniverseBundleReceipt:
    row = _exact_mapping_v2(
        value,
        {"bundle_receipt_id", *SourceUniverseBundleReceipt.__dataclass_fields__},
        "preflight standard bundle",
    )
    kwargs = {
        name: row[name]
        for name in SourceUniverseBundleReceipt.__dataclass_fields__
    }
    for name in (
        "json_retrieved_at_utc",
        "pgn_retrieved_at_utc",
        "bundle_created_at_utc",
    ):
        kwargs[name] = _parse_utc_scalar_v2(row[name], f"preflight bundle {name}")
    for name in ("bundle_dispositions", "json_dispositions", "pgn_dispositions"):
        kwargs[name] = _as_tuple_v2(row[name], f"preflight bundle {name}", maximum=2)
    try:
        result = SourceUniverseBundleReceipt(**kwargs)
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight standard bundle is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight standard bundle")
    return result


def _parse_standard_lineage_v2(value: object) -> SourceUniverseLineageReceipt:
    row = _exact_mapping_v2(
        value,
        {"lineage_receipt_id", *SourceUniverseLineageReceipt.__dataclass_fields__},
        "preflight standard lineage",
    )
    kwargs = {
        name: row[name]
        for name in SourceUniverseLineageReceipt.__dataclass_fields__
    }
    for name in (
        "json_retrieved_at_utc",
        "pgn_retrieved_at_utc",
        "game_end_utc",
        "source_available_at_utc",
    ):
        kwargs[name] = _parse_utc_scalar_v2(row[name], f"preflight lineage {name}")
    try:
        result = SourceUniverseLineageReceipt(**kwargs)
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight standard lineage is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight standard lineage")
    return result


def _parse_standard_game_v2(value: object) -> SourceUniverseGame:
    row = _exact_mapping_v2(
        value,
        {"universe_game_id", *SourceUniverseGame.__dataclass_fields__},
        "preflight standard game",
    )
    kwargs = {name: row[name] for name in SourceUniverseGame.__dataclass_fields__}
    for name in ("event_start_utc", "game_end_utc"):
        kwargs[name] = _parse_utc_scalar_v2(row[name], f"preflight game {name}")
    kwargs["lineage_receipt_ids"] = _as_tuple_v2(
        row["lineage_receipt_ids"],
        "preflight game lineages",
        maximum=MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
    )
    kwargs["supporting_bundle_receipt_ids"] = _as_tuple_v2(
        row["supporting_bundle_receipt_ids"],
        "preflight game bundles",
        maximum=MAX_SOURCE_BUNDLES_V2,
    )
    try:
        result = SourceUniverseGame(**kwargs)
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight standard game is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight standard game")
    return result


def _parse_standard_coverage_v2(value: object) -> SourceUniverseCoverage:
    row = _exact_mapping_v2(
        value,
        {"coverage_id", *SourceUniverseCoverage.__dataclass_fields__},
        "preflight standard coverage",
    )
    try:
        result = SourceUniverseCoverage(
            **{
                name: row[name]
                for name in SourceUniverseCoverage.__dataclass_fields__
            }
        )
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight standard coverage is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight standard coverage")
    return result


def _parse_standard_universe_v2(
    value: object,
) -> BoardStructureSourceUniverseReceipt:
    row = _exact_mapping_v2(
        value,
        {
            "source_universe_id",
            *BoardStructureSourceUniverseReceipt.__dataclass_fields__,
        },
        "preflight chronological standard universe",
    )
    bundles = tuple(
        _parse_standard_bundle_v2(item)
        for item in _bounded_object_list(
            row["bundles"],
            "preflight standard bundles",
            maximum=MAX_SOURCE_BUNDLES_V2,
            minimum=1,
        )
    )
    lineages = tuple(
        _parse_standard_lineage_v2(item)
        for item in _bounded_object_list(
            row["lineages"],
            "preflight standard lineages",
            maximum=MAX_STANDARD_LINEAGE_OCCURRENCES_V2,
            minimum=1,
        )
    )
    games = tuple(
        _parse_standard_game_v2(item)
        for item in _bounded_object_list(
            row["games"],
            "preflight standard games",
            maximum=MAX_STANDARD_GROUPS_V2,
            minimum=1,
        )
    )
    try:
        result = BoardStructureSourceUniverseReceipt(
            cohort_key=row["cohort_key"],
            tracked_player_ids=_as_tuple_v2(
                row["tracked_player_ids"],
                "preflight standard tracked players",
                maximum=MAX_COHORT_PLAYERS,
            ),
            ordering_rule=row["ordering_rule"],
            source_scope=row["source_scope"],
            duplicate_lineage_policy=row["duplicate_lineage_policy"],
            adapter_exclusion_policy=row["adapter_exclusion_policy"],
            bundles=bundles,
            lineages=lineages,
            games=games,
            coverage=_parse_standard_coverage_v2(row["coverage"]),
            contract_version=row["contract_version"],
        )
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "preflight chronological standard universe is invalid"
        ) from exc
    _require_exact_reconstruction(
        result._mapping(), row, "preflight chronological standard universe"
    )
    return result


def _parse_portable_member_v2(value: object) -> CohortPortablePartitionMember:
    row = _exact_mapping_v2(
        value,
        {"portable_member_id", *CohortPortablePartitionMember.__dataclass_fields__},
        "preflight portable standard member",
    )
    try:
        result = CohortPortablePartitionMember(
            source_game_id=row["source_game_id"],
            event_start_utc=_parse_utc_scalar_v2(
                row["event_start_utc"], "preflight portable member event start"
            ),
            source_replay_status=row["source_replay_status"],
            target_status=row["target_status"],
            reason_code=row["reason_code"],
            contract_version=row["contract_version"],
        )
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight portable standard member is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight portable member")
    return result


def _parse_standard_partition_v2(
    value: object,
) -> CohortPortableTargetPartitionDecision:
    row = _exact_mapping_v2(
        value,
        {
            "partition_decision_id",
            *CohortPortableTargetPartitionDecision.__dataclass_fields__,
        },
        "preflight standard partition",
    )
    members = tuple(
        _parse_portable_member_v2(item)
        for item in _bounded_object_list(
            row["members"],
            "preflight standard partition members",
            maximum=MAX_STANDARD_GROUPS_V2,
            minimum=1,
        )
    )
    chunk_rows = _bounded_list(
        row["target_chunk_source_game_ids"],
        "preflight standard target chunks",
        maximum=MAX_STANDARD_GROUPS_V2,
        minimum=1,
    )
    chunks = tuple(
        _as_tuple_v2(
            item,
            "preflight standard target membership",
            maximum=DEFAULT_CHUNK_MAX_GAMES,
        )
        for item in chunk_rows
    )
    try:
        result = CohortPortableTargetPartitionDecision(
            policy_id=row["policy_id"],
            ordering_rule=row["ordering_rule"],
            assignment_rule=row["assignment_rule"],
            target_membership_scope=row["target_membership_scope"],
            maximum_target_games_per_chunk=row["maximum_target_games_per_chunk"],
            members=members,
            target_chunk_source_game_ids=chunks,
            contract_version=row["contract_version"],
        )
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight standard partition is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight standard partition")
    return result


def _parse_standard_chunk_v2(value: object) -> BoardStructureTargetChunkReceipt:
    row = _exact_mapping_v2(
        value,
        {"chunk_receipt_id", *BoardStructureTargetChunkReceipt.__dataclass_fields__},
        "preflight standard target chunk",
    )
    kwargs = {
        name: row[name]
        for name in BoardStructureTargetChunkReceipt.__dataclass_fields__
    }
    for name in ("first_event_start_utc", "last_event_start_utc"):
        kwargs[name] = _parse_utc_scalar_v2(row[name], f"preflight chunk {name}")
    for name, maximum in (
        ("member_universe_game_ids", DEFAULT_CHUNK_MAX_GAMES),
        ("member_source_game_ids", DEFAULT_CHUNK_MAX_GAMES),
        ("supporting_bundle_receipt_ids", DEFAULT_CHUNK_MAX_BUNDLES),
        ("lineage_receipt_ids", DEFAULT_CHUNK_MAX_LINEAGES),
    ):
        kwargs[name] = _as_tuple_v2(row[name], f"preflight chunk {name}", maximum=maximum)
    try:
        result = BoardStructureTargetChunkReceipt(**kwargs)
    except (BoardStructureChunkPlanError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight standard target chunk is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight standard target chunk")
    return result


def _parse_quarantine_policy_v2(value: object) -> CohortSourceQuarantinePolicyV1:
    row = _exact_mapping_v2(
        value,
        {"policy_id", *CohortSourceQuarantinePolicyV1.__dataclass_fields__},
        "preflight quarantine policy",
    )
    try:
        result = CohortSourceQuarantinePolicyV1(
            **{
                name: row[name]
                for name in CohortSourceQuarantinePolicyV1.__dataclass_fields__
            }
        )
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight quarantine policy is invalid") from exc
    _require_exact_reconstruction(result.to_mapping(), row, "preflight quarantine policy")
    return result


def _parse_quarantine_member_v2(
    value: object,
) -> ChessComQuarantineMemberReceiptV1:
    row = _exact_mapping_v2(
        value,
        {"member_receipt_id", *ChessComQuarantineMemberReceiptV1.__dataclass_fields__},
        "preflight quarantine member",
    )
    player_rows = _bounded_object_list(
        row["player_ids_by_color"],
        "preflight quarantine member players",
        minimum=2,
        maximum=2,
    )
    players: list[tuple[object, object]] = []
    for player in player_rows:
        exact = _exact_mapping_v2(
            player,
            {"color", "player_id"},
            "preflight quarantine player fact",
        )
        players.append((exact["color"], exact["player_id"]))
    kwargs = {
        name: row[name]
        for name in ChessComQuarantineMemberReceiptV1.__dataclass_fields__
    }
    kwargs["retrieved_at_utc"] = _parse_utc_scalar_v2(
        row["retrieved_at_utc"], "preflight quarantine member retrieval"
    )
    kwargs["parsed_at_utc"] = _parse_utc_scalar_v2(
        row["parsed_at_utc"], "preflight quarantine member parse"
    )
    kwargs["player_ids_by_color"] = tuple(players)
    try:
        result = ChessComQuarantineMemberReceiptV1(**kwargs)
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight quarantine member is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight quarantine member")
    return result


def _parse_admitted_members_v2(
    value: object,
    label: str,
) -> tuple[tuple[object, object], ...]:
    rows = _bounded_object_list(value, label, maximum=10_000, minimum=1)
    output: list[tuple[object, object]] = []
    for item in rows:
        exact = _exact_mapping_v2(
            item,
            {"record_number", "source_game_id"},
            f"{label} member",
        )
        output.append((exact["record_number"], exact["source_game_id"]))
    return tuple(output)


def _parse_quarantine_lineage_v2(
    value: object,
) -> CohortQuarantineBundleLineageV1:
    row = _exact_mapping_v2(
        value,
        {"bundle_lineage_id", *CohortQuarantineBundleLineageV1.__dataclass_fields__},
        "preflight quarantine bundle lineage",
    )
    kwargs = {
        name: row[name]
        for name in CohortQuarantineBundleLineageV1.__dataclass_fields__
    }
    for name in (
        "json_retrieved_at_utc",
        "pgn_retrieved_at_utc",
        "json_parsed_at_utc",
        "pgn_parsed_at_utc",
        "bundle_created_at_utc",
    ):
        kwargs[name] = _parse_utc_scalar_v2(
            row[name], f"preflight quarantine lineage {name}"
        )
    kwargs["json_admitted_members"] = _parse_admitted_members_v2(
        row["json_admitted_members"], "preflight JSON admitted members"
    )
    kwargs["pgn_admitted_members"] = _parse_admitted_members_v2(
        row["pgn_admitted_members"], "preflight PGN admitted members"
    )
    for name, maximum in (
        ("json_quarantine_member_receipt_ids", MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2),
        ("pgn_quarantine_member_receipt_ids", MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2),
        ("quarantine_source_game_ids", MAX_QUARANTINE_GROUPS_V2),
    ):
        kwargs[name] = _as_tuple_v2(
            row[name], f"preflight quarantine lineage {name}", maximum=maximum
        )
    try:
        result = CohortQuarantineBundleLineageV1(**kwargs)
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "preflight quarantine bundle lineage is invalid"
        ) from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight quarantine lineage")
    return result


def _parse_quarantine_exclusion_v2(
    value: object,
) -> CohortPortableQuarantineExclusionV1:
    row = _exact_mapping_v2(
        value,
        {
            "portable_exclusion_id",
            *CohortPortableQuarantineExclusionV1.__dataclass_fields__,
        },
        "preflight portable quarantine exclusion",
    )
    kwargs = {
        name: row[name]
        for name in CohortPortableQuarantineExclusionV1.__dataclass_fields__
    }
    for name, maximum in (
        ("supporting_member_receipt_ids", MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2),
        ("supporting_bundle_lineage_ids", MAX_SOURCE_BUNDLES_V2),
    ):
        kwargs[name] = _as_tuple_v2(
            row[name], f"preflight exclusion {name}", maximum=maximum
        )
    try:
        result = CohortPortableQuarantineExclusionV1(**kwargs)
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "preflight portable quarantine exclusion is invalid"
        ) from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight quarantine exclusion")
    return result


def _parse_unresolved_quarantine_v2(
    value: object,
) -> CohortUnresolvedQuarantineRecordV1:
    row = _exact_mapping_v2(
        value,
        {"unresolved_record_id", *CohortUnresolvedQuarantineRecordV1.__dataclass_fields__},
        "preflight unresolved quarantine record",
    )
    kwargs = {
        name: row[name]
        for name in CohortUnresolvedQuarantineRecordV1.__dataclass_fields__
    }
    for name, maximum in (
        ("observed_reason_codes", 8),
        ("observed_normalized_variants", 8),
        ("supporting_member_receipt_ids", MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2),
        ("supporting_bundle_lineage_ids", MAX_SOURCE_BUNDLES_V2),
    ):
        kwargs[name] = _as_tuple_v2(
            row[name], f"preflight unresolved {name}", maximum=maximum
        )
    try:
        result = CohortUnresolvedQuarantineRecordV1(**kwargs)
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "preflight unresolved quarantine record is invalid"
        ) from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight unresolved quarantine")
    return result


def _parse_quarantine_coverage_v2(
    value: object,
) -> CohortSourceQuarantineCoverageV1:
    row = _exact_mapping_v2(
        value,
        {"coverage_id", *CohortSourceQuarantineCoverageV1.__dataclass_fields__},
        "preflight quarantine coverage",
    )
    try:
        result = CohortSourceQuarantineCoverageV1(
            **{
                name: row[name]
                for name in CohortSourceQuarantineCoverageV1.__dataclass_fields__
            }
        )
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight quarantine coverage is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight quarantine coverage")
    return result


def _parse_quarantine_receipt_v2(
    value: object,
) -> CohortSourceQuarantineReceiptV1:
    row = _exact_mapping_v2(
        value,
        {
            "bundle_lineages",
            "claim_boundary",
            "cohort_key",
            "contract_version",
            "coverage",
            "member_receipts",
            "operational_available_at_utc",
            "policy",
            "receipt_id",
            "resolution_publication_status",
            "resolution_published_at_utc",
            "resolved_exclusions",
            "tracked_player_ids",
            "unresolved_records",
        },
        "preflight quarantine receipt",
    )
    lineages = tuple(
        _parse_quarantine_lineage_v2(item)
        for item in _bounded_object_list(
            row["bundle_lineages"],
            "preflight quarantine lineages",
            maximum=MAX_SOURCE_BUNDLES_V2,
            minimum=1,
        )
    )
    members = tuple(
        _parse_quarantine_member_v2(item)
        for item in _bounded_object_list(
            row["member_receipts"],
            "preflight quarantine members",
            maximum=MAX_QUARANTINE_LINEAGE_OCCURRENCES_V2,
        )
    )
    resolved = tuple(
        _parse_quarantine_exclusion_v2(item)
        for item in _bounded_object_list(
            row["resolved_exclusions"],
            "preflight resolved quarantine",
            maximum=MAX_QUARANTINE_GROUPS_V2,
        )
    )
    unresolved = tuple(
        _parse_unresolved_quarantine_v2(item)
        for item in _bounded_object_list(
            row["unresolved_records"],
            "preflight unresolved quarantine",
            maximum=MAX_QUARANTINE_GROUPS_V2,
        )
    )
    try:
        result = CohortSourceQuarantineReceiptV1(
            cohort_key=row["cohort_key"],
            tracked_player_ids=_as_tuple_v2(
                row["tracked_player_ids"],
                "preflight quarantine tracked players",
                maximum=MAX_COHORT_PLAYERS,
            ),
            policy=_parse_quarantine_policy_v2(row["policy"]),
            bundle_lineages=lineages,
            member_receipts=members,
            resolved_exclusions=resolved,
            unresolved_records=unresolved,
            coverage=_parse_quarantine_coverage_v2(row["coverage"]),
            resolution_publication_status=row["resolution_publication_status"],
            resolution_published_at_utc=row["resolution_published_at_utc"],
            operational_available_at_utc=row["operational_available_at_utc"],
            manifest_path=Path("/"),
            contract_version=row["contract_version"],
        )
    except (CohortSourceQuarantineError, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight quarantine receipt is invalid") from exc
    content = result._unchecked_content_mapping()
    expected = {
        "receipt_id": semantic_id(QUARANTINE_RECEIPT_VERSION, content),
        **content,
    }
    _require_exact_reconstruction(expected, row, "preflight quarantine receipt")
    return result


def _parse_crosswalk_v2(value: object) -> _CohortSourceBundleCrosswalkV2:
    row = _exact_mapping_v2(
        value,
        {"crosswalk_id", *_CohortSourceBundleCrosswalkV2.__dataclass_fields__},
        "preflight V2 bundle crosswalk",
    )
    try:
        result = _CohortSourceBundleCrosswalkV2(
            **{
                name: row[name]
                for name in _CohortSourceBundleCrosswalkV2.__dataclass_fields__
            }
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 crosswalk is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight V2 crosswalk")
    return result


def _parse_binding_v2(
    value: object,
) -> CohortSourceQuarantineExclusionBindingV2:
    row = _exact_mapping_v2(
        value,
        {
            "binding_id",
            *CohortSourceQuarantineExclusionBindingV2.__dataclass_fields__,
        },
        "preflight V2 quarantine binding",
    )
    try:
        result = CohortSourceQuarantineExclusionBindingV2(
            portable_exclusion=_parse_quarantine_exclusion_v2(
                row["portable_exclusion"]
            ),
            supporting_standard_source_bundle_receipt_ids=_as_tuple_v2(
                row["supporting_standard_source_bundle_receipt_ids"],
                "preflight V2 binding standard bundles",
                maximum=MAX_SOURCE_BUNDLES_V2,
            ),
            contract_version=row["contract_version"],
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 binding is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight V2 binding")
    return result


def _parse_coverage_v2(value: object) -> CohortSourceUniverseCoverageV2:
    row = _exact_mapping_v2(
        value,
        {"coverage_id", *CohortSourceUniverseCoverageV2.__dataclass_fields__},
        "preflight V2 coverage",
    )
    try:
        result = CohortSourceUniverseCoverageV2(
            **{
                name: row[name]
                for name in CohortSourceUniverseCoverageV2.__dataclass_fields__
            }
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 coverage is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight V2 coverage")
    return result


def _parse_source_universe_receipt_v2(
    value: object,
) -> CohortSourceUniverseReceiptV2:
    row = _exact_mapping_v2(
        value,
        {
            "bundle_crosswalk",
            "chronological_standard_universe",
            "chronological_standard_universe_id",
            "cohort_key",
            "contract_version",
            "coverage",
            "full_source_universe_id",
            "quarantine_exclusion_bindings",
            "quarantine_policy_id",
            "quarantine_receipt",
            "quarantine_receipt_id",
            "tracked_player_ids",
        },
        "preflight V2 source universe",
    )
    standard = _parse_standard_universe_v2(row["chronological_standard_universe"])
    quarantine = _parse_quarantine_receipt_v2(row["quarantine_receipt"])
    crosswalk = tuple(
        _parse_crosswalk_v2(item)
        for item in _bounded_object_list(
            row["bundle_crosswalk"],
            "preflight V2 crosswalk rows",
            maximum=MAX_SOURCE_BUNDLES_V2,
            minimum=1,
        )
    )
    bindings = tuple(
        _parse_binding_v2(item)
        for item in _bounded_object_list(
            row["quarantine_exclusion_bindings"],
            "preflight V2 bindings",
            maximum=MAX_QUARANTINE_GROUPS_V2,
        )
    )
    try:
        result = CohortSourceUniverseReceiptV2(
            cohort_key=row["cohort_key"],
            tracked_player_ids=_as_tuple_v2(
                row["tracked_player_ids"],
                "preflight V2 tracked players",
                maximum=MAX_COHORT_PLAYERS,
            ),
            chronological_standard_universe=standard,
            quarantine_receipt=quarantine,
            bundle_crosswalk=crosswalk,
            quarantine_exclusion_bindings=bindings,
            coverage=_parse_coverage_v2(row["coverage"]),
            contract_version=row["contract_version"],
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 source universe is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight V2 source universe")
    return result


def _parse_partition_decision_v2(
    value: object,
) -> CohortPortableSourcePartitionDecisionV2:
    row = _exact_mapping_v2(
        value,
        {
            "chronological_standard_universe_id",
            "contract_version",
            "full_source_universe_id",
            "partition_decision_id",
            "policy_id",
            "quarantine_exclusions",
            "quarantine_exclusions_have_event_start_clocks",
            "quarantine_policy_id",
            "quarantine_receipt_id",
            "standard_partition_decision",
            "standard_partition_decision_id",
        },
        "preflight V2 partition decision",
    )
    exclusions = tuple(
        _parse_quarantine_exclusion_v2(item)
        for item in _bounded_object_list(
            row["quarantine_exclusions"],
            "preflight V2 portable quarantine exclusions",
            maximum=MAX_QUARANTINE_GROUPS_V2,
        )
    )
    try:
        result = CohortPortableSourcePartitionDecisionV2(
            full_source_universe_id=row["full_source_universe_id"],
            chronological_standard_universe_id=row[
                "chronological_standard_universe_id"
            ],
            policy_id=row["policy_id"],
            quarantine_policy_id=row["quarantine_policy_id"],
            quarantine_receipt_id=row["quarantine_receipt_id"],
            standard_partition_decision=_parse_standard_partition_v2(
                row["standard_partition_decision"]
            ),
            quarantine_exclusions=exclusions,
            quarantine_exclusions_have_event_start_clocks=row[
                "quarantine_exclusions_have_event_start_clocks"
            ],
            contract_version=row["contract_version"],
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 partition is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight V2 partition")
    return result


def _parse_target_chunk_receipt_v2(
    value: object,
) -> CohortTargetChunkReceiptV2:
    row = _exact_mapping_v2(
        value,
        {"chunk_receipt_id", *CohortTargetChunkReceiptV2.__dataclass_fields__},
        "preflight V2 target chunk",
    )
    try:
        result = CohortTargetChunkReceiptV2(
            full_source_universe_id=row["full_source_universe_id"],
            chronological_standard_universe_id=row[
                "chronological_standard_universe_id"
            ],
            portable_partition_decision_v2_id=row[
                "portable_partition_decision_v2_id"
            ],
            standard_partition_decision_id=row["standard_partition_decision_id"],
            portable_membership_id=row["portable_membership_id"],
            chunk_index=row["chunk_index"],
            previous_chunk_receipt_v2_id=row["previous_chunk_receipt_v2_id"],
            standard_chunk_receipt=_parse_standard_chunk_v2(
                row["standard_chunk_receipt"]
            ),
            quarantine_exclusions_in_chunk=row["quarantine_exclusions_in_chunk"],
            quarantine_exclusions_define_reference_history=row[
                "quarantine_exclusions_define_reference_history"
            ],
            chunk_membership_may_define_reference_history=row[
                "chunk_membership_may_define_reference_history"
            ],
            contract_version=row["contract_version"],
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 target chunk is invalid") from exc
    _require_exact_reconstruction(result._mapping(), row, "preflight V2 target chunk")
    return result


def _parse_structural_plan_v2(
    root: dict[str, object],
    *,
    policy: BoardStructureChunkPolicy,
) -> CohortSourceChunkPlanV2:
    source = _parse_source_universe_receipt_v2(root["source_universe"])
    partition = _parse_partition_decision_v2(root["partition_decision"])
    chunks = tuple(
        _parse_target_chunk_receipt_v2(item)
        for item in _bounded_object_list(
            root["chunks"],
            "preflight V2 target chunks",
            maximum=policy.max_chunks,
            minimum=1,
        )
    )
    try:
        result = CohortSourceChunkPlanV2(
            policy=policy,
            source_universe=source,
            partition_decision=partition,
            chunks=chunks,
            manifest_path=Path("/"),
            contract_version=root["contract_version"],
        )
    except (CohortSourceUniverseV2Error, TypeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("preflight V2 plan structure is invalid") from exc
    expected_content = result._unchecked_content_mapping()
    expected = {
        "plan_id": semantic_id(SOURCE_CHUNK_PLAN_V2_VERSION, expected_content),
        **expected_content,
    }
    _require_exact_reconstruction(expected, root, "preflight V2 plan")
    return result


def validate_cohort_source_chunk_plan_v2_bytes(
    raw: bytes,
    *,
    manifest_path: Path,
) -> CohortSourceChunkPlanV2:
    """Validate canonical V2 bytes through complete fresh dual-source replay."""

    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_V2_PLAN_BYTES:
        raise CohortSourceUniverseV2Error("V2 plan bytes are missing or excessive")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CohortSourceUniverseV2Error("V2 plan bytes must be UTF-8") from exc
    _json_depth_preflight_v2(text)
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object_v2,
            parse_int=_parse_integer_v2,
            parse_float=_reject_float_v2,
            parse_constant=_reject_constant_v2,
        )
    except CohortSourceUniverseV2Error:
        raise
    except (json.JSONDecodeError, RecursionError, UnicodeError, ValueError):
        raise CohortSourceUniverseV2Error(
            "V2 plan bytes are not valid bounded JSON"
        ) from None
    root = _exact_mapping_v2(
        payload,
        {
            "chunks",
            "claim_boundary",
            "contract_version",
            "partition_decision",
            "plan_id",
            "policy",
            "source_universe",
        },
        "V2 plan root",
    )
    policy = _parse_policy_v2(root["policy"])
    if len(raw) > policy.max_plan_bytes or len(raw) > MAX_V2_PLAN_BYTES:
        raise CohortSourceUniverseV2Error("V2 plan bytes exceed policy bound")
    if (
        type(root["contract_version"]) is not str
        or root["contract_version"] != SOURCE_CHUNK_PLAN_V2_VERSION
    ):
        raise CohortSourceUniverseV2Error("V2 plan root version is unsupported")
    _identifier(
        root["plan_id"],
        "V2 plan ID",
        prefix=SOURCE_CHUNK_PLAN_V2_VERSION,
    )
    if root["claim_boundary"] != _claim_boundary_v2():
        raise CohortSourceUniverseV2Error("V2 plan claim boundary is invalid")
    _preflight_v2_shape(root, policy)
    content_without_id = {key: value for key, value in root.items() if key != "plan_id"}
    try:
        expected_id = semantic_id(SOURCE_CHUNK_PLAN_V2_VERSION, content_without_id)
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("V2 plan identity cannot be computed") from exc
    if root["plan_id"] != expected_id:
        raise CohortSourceUniverseV2Error("V2 plan identity is invalid")
    try:
        _, parsed_canonical = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_V2_VERSION,
            "plan_id",
            content_without_id,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error(
            "V2 parsed plan cannot be canonically encoded"
        ) from exc
    if raw != parsed_canonical:
        raise CohortSourceUniverseV2Error(
            "V2 plan bytes are noncanonical before source replay"
        )
    _parse_structural_plan_v2(root, policy=policy)
    path = _canonical_manifest_path(manifest_path)
    rebuilt = _build_cohort_source_chunk_plan_v2_from_file(path, policy=policy)
    content = rebuilt._unchecked_content_mapping()
    expected = {
        "plan_id": semantic_id(SOURCE_CHUNK_PLAN_V2_VERSION, content),
        **content,
    }
    if root != expected:
        raise CohortSourceUniverseV2Error(
            "V2 plan bytes differ from complete fresh dual-source replay"
        )
    try:
        _, canonical = _identified_canonical_json_bytes(
            SOURCE_CHUNK_PLAN_V2_VERSION,
            "plan_id",
            content,
        )
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise CohortSourceUniverseV2Error("V2 plan cannot be canonically rebuilt") from exc
    if raw != canonical:
        raise CohortSourceUniverseV2Error("V2 plan bytes are not canonical")
    return rebuilt


__all__ = [
    "CohortPortableSourcePartitionDecisionV2",
    "CohortSourceChunkPlanV2",
    "CohortSourceQuarantineExclusionBindingV2",
    "CohortSourceUniverseCoverageV2",
    "CohortSourceUniverseReceiptV2",
    "CohortSourceUniverseV2Error",
    "CohortTargetChunkReceiptV2",
    "PORTABLE_SOURCE_PARTITION_DECISION_V2_VERSION",
    "QUARANTINE_EXCLUSION_BINDING_V2_VERSION",
    "SOURCE_CHUNK_PLAN_V2_VERSION",
    "SOURCE_UNIVERSE_COVERAGE_V2_VERSION",
    "SOURCE_UNIVERSE_RECEIPT_V2_VERSION",
    "TARGET_CHUNK_RECEIPT_V2_VERSION",
    "build_cohort_source_chunk_plan_v2_from_file",
    "render_cohort_source_chunk_plan_v2_bytes",
    "validate_cohort_source_chunk_plan_v2_bytes",
]
