"""Content-addressed source contracts for performance persistence v2.

The legacy performance writer remains the exact full-month v1 boundary.  This
module defines the additive policy that lets a separately named writer persist
either registered source contract after a complete source-bundle replay.  It
does not open SQLite, invoke an engine, or authorize acquisition.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.chesscom_bundle_contracts import (
    LEGACY_FULL_MONTH_BUNDLE_CONTRACT,
    STANDARD_SUBSET_BUNDLE_CONTRACT,
    chesscom_bundle_contract_registry_id,
)
from probability_lab.domain import DomainValidationError
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_GAMES,
    MAX_PERFORMANCE_GAME_OFFSET,
    PERFORMANCE_ADAPTER_VERSION,
    PerformanceSourceExclusion,
    ValidatedPerformanceGame,
    ValidatedPerformanceSourceBundle,
    performance_game_fingerprint,
)
from probability_lab.performance_run_contracts import PERFORMANCE_RUN_V2_NAMESPACE


PERFORMANCE_PERSISTENCE_CONTRACT_VERSION: Final = (
    "chess-performance-source-persistence-v2"
)
PERFORMANCE_PERSISTENCE_POLICY_VERSION: Final = (
    "chess-performance-source-persistence-policy-v2"
)
PERFORMANCE_SOURCE_RECEIPT_VERSION: Final = (
    "chess-performance-source-bundle-receipt-v2"
)
PERFORMANCE_RUN_ID_VERSION: Final = PERFORMANCE_RUN_V2_NAMESPACE
CUSTOM_START_POLICY: Final = "typed-exclusion-no-engine-v1"
CHRONOLOGY_OVERLAP_POLICY: Final = (
    "analysis-independent-preserve-exact-event-clocks-v1"
)

_HASH_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)


class PerformancePersistenceContractError(DomainValidationError):
    """A persistence policy, source receipt, or v2 identity is inconsistent."""


@dataclass(frozen=True, slots=True)
class PerformancePersistencePolicyV2:
    """Frozen scientific and operational choices for the additive writer."""

    contract_version: str = PERFORMANCE_PERSISTENCE_CONTRACT_VERSION
    registry_id: str = chesscom_bundle_contract_registry_id()
    supported_source_contract_ids: tuple[str, ...] = tuple(
        sorted(
            (
                LEGACY_FULL_MONTH_BUNDLE_CONTRACT.contract_id,
                STANDARD_SUBSET_BUNDLE_CONTRACT.contract_id,
            )
        )
    )
    custom_start_policy: str = CUSTOM_START_POLICY
    chronology_overlap_policy: str = CHRONOLOGY_OVERLAP_POLICY
    source_adapter_version: str = PERFORMANCE_ADAPTER_VERSION

    def __post_init__(self) -> None:
        expected_contracts = tuple(
            sorted(
                (
                    LEGACY_FULL_MONTH_BUNDLE_CONTRACT.contract_id,
                    STANDARD_SUBSET_BUNDLE_CONTRACT.contract_id,
                )
            )
        )
        if self.contract_version != PERFORMANCE_PERSISTENCE_CONTRACT_VERSION:
            raise PerformancePersistenceContractError(
                "performance persistence contract version is unsupported"
            )
        if self.registry_id != chesscom_bundle_contract_registry_id():
            raise PerformancePersistenceContractError(
                "performance source registry identity is unsupported"
            )
        if (
            not isinstance(self.supported_source_contract_ids, tuple)
            or self.supported_source_contract_ids != expected_contracts
        ):
            raise PerformancePersistenceContractError(
                "performance source contract set is not the frozen registry selection"
            )
        if self.custom_start_policy != CUSTOM_START_POLICY:
            raise PerformancePersistenceContractError(
                "custom-start persistence policy is unsupported"
            )
        if self.chronology_overlap_policy != CHRONOLOGY_OVERLAP_POLICY:
            raise PerformancePersistenceContractError(
                "chronology-overlap persistence policy is unsupported"
            )
        if self.source_adapter_version != PERFORMANCE_ADAPTER_VERSION:
            raise PerformancePersistenceContractError(
                "performance source adapter version is unsupported"
            )

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "chronology_overlap_policy": self.chronology_overlap_policy,
            "contract_version": self.contract_version,
            "custom_start_policy": self.custom_start_policy,
            "registry_id": self.registry_id,
            "source_adapter_version": self.source_adapter_version,
            "supported_source_contract_ids": list(
                self.supported_source_contract_ids
            ),
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            PERFORMANCE_PERSISTENCE_POLICY_VERSION,
            self._unchecked_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        mapping = self._unchecked_mapping()
        return {
            "policy_id": semantic_id(PERFORMANCE_PERSISTENCE_POLICY_VERSION, mapping),
            **mapping,
        }


DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2: Final = PerformancePersistencePolicyV2()


def _exclusion_mapping(item: PerformanceSourceExclusion) -> dict[str, object]:
    item.__post_init__()
    return {
        "canonical_game_url": item.canonical_game_url,
        "end_time_utc": item.end_time_utc.isoformat(),
        "reason_code": item.reason_code,
        "source_game_id": item.source_game_id,
        "start_time_utc": item.start_time_utc.isoformat(),
    }


@dataclass(frozen=True, slots=True)
class PerformanceSourcePersistenceReceipt:
    """Complete typed adapter receipt retained by one v2 persisted run."""

    source_bundle: ValidatedPerformanceSourceBundle
    policy: PerformancePersistencePolicyV2 = DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2

    def __post_init__(self) -> None:
        if not isinstance(self.source_bundle, ValidatedPerformanceSourceBundle):
            raise PerformancePersistenceContractError(
                "source receipt requires a typed source bundle"
            )
        self.source_bundle.__post_init__()
        if not isinstance(self.policy, PerformancePersistencePolicyV2):
            raise PerformancePersistenceContractError(
                "source receipt requires the frozen persistence policy"
            )
        self.policy.__post_init__()
        if self.source_bundle.contract.contract_id not in (
            self.policy.supported_source_contract_ids
        ):
            raise PerformancePersistenceContractError(
                "source bundle contract is not admitted for v2 persistence"
            )
        if not self.source_bundle.games:
            raise PerformancePersistenceContractError(
                "source bundle has no engine-adaptable standard games"
            )

    def _unchecked_content_mapping(self) -> dict[str, object]:
        source = self.source_bundle
        return {
            "adapted_games": [
                {
                    "fingerprint": performance_game_fingerprint(game),
                    "source_game_id": game.source_game_id,
                }
                for game in source.games
            ],
            "bundle_id": source.bundle_id,
            "chronology_overlap_pair_count": source.chronology_overlap_pair_count,
            "contract_id": source.contract.contract_id,
            "coverage": {
                "adapted_game_count": len(source.games),
                "admitted_standard_game_count": source.admitted_standard_game_count,
                "excluded_game_count": len(source.exclusions),
                "json_quarantined_game_count": source.json_quarantined_game_count,
                "json_raw_game_count": source.json_raw_game_count,
                "pgn_quarantined_game_count": source.pgn_quarantined_game_count,
                "pgn_raw_game_count": source.pgn_raw_game_count,
                "quarantined_source_game_count": (
                    source.quarantined_source_game_count
                ),
            },
            "exclusions": [_exclusion_mapping(item) for item in source.exclusions],
            "json_acquisition_id": source.json_acquisition_id,
            "month": source.month,
            "pgn_acquisition_id": source.pgn_acquisition_id,
            "policy_id": self.policy.policy_id,
            "registry_id": self.policy.registry_id,
            "source_replay_strategy": source.contract.source_replay_strategy,
            "source_scope": source.contract.source_scope,
            "source_adapter_version": self.policy.source_adapter_version,
            "username": source.username,
            "year": source.year,
        }

    @property
    def receipt_id(self) -> str:
        self.__post_init__()
        return semantic_id(
            PERFORMANCE_SOURCE_RECEIPT_VERSION,
            self._unchecked_content_mapping(),
        )

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        mapping = self._unchecked_content_mapping()
        return {
            "receipt_id": semantic_id(PERFORMANCE_SOURCE_RECEIPT_VERSION, mapping),
            **mapping,
        }


def build_performance_source_persistence_receipt(
    source_bundle: ValidatedPerformanceSourceBundle,
    *,
    policy: PerformancePersistencePolicyV2 = DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2,
) -> PerformanceSourcePersistenceReceipt:
    """Bind one already source-replayed bundle to the frozen v2 policy."""

    return PerformanceSourcePersistenceReceipt(
        source_bundle=source_bundle,
        policy=policy,
    )


def performance_source_run_id(
    *,
    receipt: PerformanceSourcePersistenceReceipt,
    config_id: str,
    games: Sequence[ValidatedPerformanceGame],
    requested_game_offset: int,
    requested_max_games: int,
) -> str:
    """Return the v2 run ID without weakening legacy v1 run identities."""

    receipt.__post_init__()
    if not isinstance(config_id, str) or not config_id:
        raise PerformancePersistenceContractError("config_id is empty")
    if isinstance(games, (str, bytes)):
        raise PerformancePersistenceContractError("games must be typed source games")
    materialized = tuple(games)
    if not materialized or any(
        not isinstance(game, ValidatedPerformanceGame) for game in materialized
    ):
        raise PerformancePersistenceContractError(
            "v2 run requires typed source games"
        )
    for game in materialized:
        game.__post_init__()
    if len({game.source_game_id for game in materialized}) != len(materialized):
        raise PerformancePersistenceContractError("v2 run repeats a source game")
    if materialized != tuple(
        sorted(
            materialized,
            key=lambda game: (
                game.start_time_utc,
                game.end_time_utc,
                game.source_game_id,
            ),
        )
    ):
        raise PerformancePersistenceContractError(
            "v2 run games are not in canonical source chronology"
        )
    if (
        isinstance(requested_game_offset, bool)
        or not isinstance(requested_game_offset, int)
        or not 0 <= requested_game_offset <= MAX_PERFORMANCE_GAME_OFFSET
        or isinstance(requested_max_games, bool)
        or not isinstance(requested_max_games, int)
        or not 1 <= requested_max_games <= MAX_PERFORMANCE_BATCH_GAMES
    ):
        raise PerformancePersistenceContractError("v2 run window is invalid")
    return semantic_id(
        PERFORMANCE_RUN_ID_VERSION,
        {
            "bundle_id": receipt.source_bundle.bundle_id,
            "config_id": config_id,
            "games": [
                {
                    "fingerprint": performance_game_fingerprint(game),
                    "source_game_id": game.source_game_id,
                }
                for game in materialized
            ],
            "persistence_contract_version": (
                receipt.policy.contract_version
            ),
            "persistence_policy_id": receipt.policy.policy_id,
            "requested_game_offset": requested_game_offset,
            "requested_max_games": requested_max_games,
            "source_bundle_receipt_id": receipt.receipt_id,
            "source_contract_id": receipt.source_bundle.contract.contract_id,
            "source_registry_id": receipt.policy.registry_id,
        },
    )


def require_sha256(value: object, field_name: str) -> str:
    """Small shared validator for persisted receipt identity components."""

    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise PerformancePersistenceContractError(f"{field_name} is malformed")
    return value


__all__ = [
    "CHRONOLOGY_OVERLAP_POLICY",
    "CUSTOM_START_POLICY",
    "DEFAULT_PERFORMANCE_PERSISTENCE_POLICY_V2",
    "PERFORMANCE_PERSISTENCE_CONTRACT_VERSION",
    "PERFORMANCE_PERSISTENCE_POLICY_VERSION",
    "PERFORMANCE_RUN_ID_VERSION",
    "PERFORMANCE_SOURCE_RECEIPT_VERSION",
    "PerformancePersistenceContractError",
    "PerformancePersistencePolicyV2",
    "PerformanceSourcePersistenceReceipt",
    "build_performance_source_persistence_receipt",
    "performance_source_run_id",
    "require_sha256",
]
