"""Declarative Chess.com bundle contracts admitted by read-only adapters.

This module contains policy, not source evidence.  A registry entry identifies
the exact parser, assessor, and trust-contract tuple and the replay strategy a
consumer must apply before it may emit typed game evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final

from probability_lab.canonical import semantic_id
from probability_lab.chesscom import (
    CHESSCOM_MONTH_JSON_PARSER_VERSION,
    CHESSCOM_MONTH_PGN_PARSER_VERSION,
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
)
from probability_lab.chesscom_variant_quarantine import (
    CHESSCOM_STANDARD_SUBSET_ASSESSOR_VERSION,
    CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
    CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
    CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
)
from probability_lab.domain import DomainValidationError


CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1: Final = "legacy-full-month-v1"
CHESSCOM_STANDARD_SUBSET_REPLAY_V1: Final = "standard-subset-quarantine-v1"
CHESSCOM_BUNDLE_CONTRACT_REGISTRY_VERSION: Final = (
    "chesscom-performance-bundle-contract-registry-v1"
)

_VERSION_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$", re.ASCII)
_REPLAY_STRATEGIES = frozenset(
    {
        CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
        CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    }
)


class ChessComBundleContractError(DomainValidationError):
    """A source bundle does not resolve to one frozen adapter contract."""


def _version(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _VERSION_RE.fullmatch(value) is None:
        raise ChessComBundleContractError(f"{field_name} is malformed")
    return value


@dataclass(frozen=True, slots=True)
class ChessComBundleContract:
    """One exact parser/assessor/trust tuple and its source replay policy."""

    json_parser_version: str
    pgn_parser_version: str
    trust_contract_version: str
    assessor_version: str
    source_replay_strategy: str
    source_scope: str
    full_month_completeness_claimed: bool
    performance_persistence_supported: bool

    def __post_init__(self) -> None:
        for value, field_name in (
            (self.json_parser_version, "json_parser_version"),
            (self.pgn_parser_version, "pgn_parser_version"),
            (self.trust_contract_version, "trust_contract_version"),
            (self.assessor_version, "assessor_version"),
            (self.source_replay_strategy, "source_replay_strategy"),
            (self.source_scope, "source_scope"),
        ):
            _version(value, field_name)
        if self.source_replay_strategy not in _REPLAY_STRATEGIES:
            raise ChessComBundleContractError("source replay strategy is unsupported")
        if self.source_scope not in {"full-month", "standard-subset"}:
            raise ChessComBundleContractError("source scope is unsupported")
        if type(self.full_month_completeness_claimed) is not bool:
            raise ChessComBundleContractError(
                "full_month_completeness_claimed must be boolean"
            )
        if type(self.performance_persistence_supported) is not bool:
            raise ChessComBundleContractError(
                "performance_persistence_supported must be boolean"
            )
        if self.source_replay_strategy == CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1:
            if self.source_scope != "full-month" or not self.full_month_completeness_claimed:
                raise ChessComBundleContractError(
                    "legacy replay requires a full-month completeness claim"
                )
        elif self.source_scope != "standard-subset" or self.full_month_completeness_claimed:
            raise ChessComBundleContractError(
                "subset replay cannot claim full-month completeness"
            )

    @property
    def bundle_key(self) -> tuple[str, str, str]:
        self.__post_init__()
        return (
            self.json_parser_version,
            self.pgn_parser_version,
            self.trust_contract_version,
        )

    @property
    def registry_key(self) -> tuple[str, str, str, str]:
        self.__post_init__()
        return (*self.bundle_key, self.assessor_version)

    def _mapping(self) -> dict[str, object]:
        return {
            "assessor_version": self.assessor_version,
            "full_month_completeness_claimed": (
                self.full_month_completeness_claimed
            ),
            "json_parser_version": self.json_parser_version,
            "performance_persistence_supported": (
                self.performance_persistence_supported
            ),
            "pgn_parser_version": self.pgn_parser_version,
            "source_replay_strategy": self.source_replay_strategy,
            "source_scope": self.source_scope,
            "trust_contract_version": self.trust_contract_version,
        }

    @property
    def contract_id(self) -> str:
        self.__post_init__()
        return semantic_id("chesscom-performance-bundle-contract-v1", self._mapping())

    def to_mapping(self) -> dict[str, object]:
        self.__post_init__()
        mapping = self._mapping()
        return {
            "contract_id": semantic_id(
                "chesscom-performance-bundle-contract-v1", mapping
            ),
            **mapping,
        }


LEGACY_FULL_MONTH_BUNDLE_CONTRACT: Final = ChessComBundleContract(
    json_parser_version=CHESSCOM_MONTH_JSON_PARSER_VERSION,
    pgn_parser_version=CHESSCOM_MONTH_PGN_PARSER_VERSION,
    trust_contract_version=CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
    assessor_version=CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    source_replay_strategy=CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1,
    source_scope="full-month",
    full_month_completeness_claimed=True,
    performance_persistence_supported=True,
)

STANDARD_SUBSET_BUNDLE_CONTRACT: Final = ChessComBundleContract(
    json_parser_version=CHESSCOM_STANDARD_SUBSET_JSON_PARSER_VERSION,
    pgn_parser_version=CHESSCOM_STANDARD_SUBSET_PGN_PARSER_VERSION,
    trust_contract_version=CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
    assessor_version=CHESSCOM_STANDARD_SUBSET_ASSESSOR_VERSION,
    source_replay_strategy=CHESSCOM_STANDARD_SUBSET_REPLAY_V1,
    source_scope="standard-subset",
    full_month_completeness_claimed=False,
    performance_persistence_supported=False,
)

SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS: Final = tuple(
    sorted(
        (LEGACY_FULL_MONTH_BUNDLE_CONTRACT, STANDARD_SUBSET_BUNDLE_CONTRACT),
        key=lambda item: item.registry_key,
    )
)


def _validate_registry() -> None:
    keys = tuple(item.registry_key for item in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS)
    bundle_keys = tuple(item.bundle_key for item in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS)
    if len(keys) != len(set(keys)) or len(bundle_keys) != len(set(bundle_keys)):
        raise ChessComBundleContractError("bundle contract registry is ambiguous")


_validate_registry()


def resolve_chesscom_bundle_contract(
    *,
    json_parser_version: str,
    pgn_parser_version: str,
    trust_contract_version: str,
    assessor_version: str | None = None,
) -> ChessComBundleContract:
    """Resolve one exact supported contract, rejecting unknown combinations."""

    requested = (
        _version(json_parser_version, "json_parser_version"),
        _version(pgn_parser_version, "pgn_parser_version"),
        _version(trust_contract_version, "trust_contract_version"),
    )
    matches = tuple(
        item for item in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS if item.bundle_key == requested
    )
    if len(matches) != 1:
        raise ChessComBundleContractError("bundle contract is unsupported")
    contract = matches[0]
    if assessor_version is not None and (
        _version(assessor_version, "assessor_version") != contract.assessor_version
    ):
        raise ChessComBundleContractError("bundle assessor does not match its contract")
    return contract


def chesscom_bundle_contract_registry_id() -> str:
    """Return the content address of the frozen declarative registry."""

    for item in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS:
        item.__post_init__()
    return semantic_id(
        CHESSCOM_BUNDLE_CONTRACT_REGISTRY_VERSION,
        {"contracts": [item._mapping() for item in SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS]},
    )


__all__ = [
    "CHESSCOM_BUNDLE_CONTRACT_REGISTRY_VERSION",
    "CHESSCOM_LEGACY_FULL_MONTH_REPLAY_V1",
    "CHESSCOM_STANDARD_SUBSET_REPLAY_V1",
    "ChessComBundleContract",
    "ChessComBundleContractError",
    "LEGACY_FULL_MONTH_BUNDLE_CONTRACT",
    "STANDARD_SUBSET_BUNDLE_CONTRACT",
    "SUPPORTED_CHESSCOM_BUNDLE_CONTRACTS",
    "chesscom_bundle_contract_registry_id",
    "resolve_chesscom_bundle_contract",
]
