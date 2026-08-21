"""Portable exact-source expansion plus read-only analysis readiness.

The source contract merges one replayed base cohort with explicitly selected,
already-frozen expansion bundles.  Local store paths remain private.  The
readiness audit materializes an in-memory runtime manifest with derived capacity
bounds and inspects persisted performance/move/classification coverage without
starting an engine or writing any source or output artifact.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Final, Iterator, Mapping

from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingError,
    CandidateExpansionSourceBindingPlan,
    validate_candidate_expansion_source_binding_plan,
)
from probability_lab.chesscom_inventory import TrustedChessComMonthBundle
from probability_lab.cohort import (
    MAX_COHORT_PLAYERS,
    MAX_COHORT_RUNS_PER_PLAYER,
    MAX_COHORT_TOTAL_GAMES,
    MAX_COHORT_TOTAL_POSITIONS,
    CohortAnalysis,
    CohortError,
    CohortManifest,
    CohortPlayer,
    CohortSource,
    _provenance_run_ids,
    build_cohort_plan,
)
from probability_lab.cohort_performance_routing import (
    MAX_COHORT_ROUTING_SOURCES,
    CohortPerformancePlan,
    CohortPerformanceRoutingError,
    build_cohort_performance_plan,
)
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.descriptive_analysis import (
    MAX_DESCRIPTIVE_GROUPS,
    MAX_DESCRIPTIVE_MOVES,
    MAX_DESCRIPTIVE_OPENING_ROWS,
    MAX_DESCRIPTIVE_POSITIONS,
    DescriptiveAnalysisBounds,
    DescriptiveAnalysisError,
    build_descriptive_report,
)
from probability_lab.performance_replay import (
    MAX_REPLAY_POSITIONS,
    MAX_REPLAY_TRANSITIONS,
    PerformanceReplayBounds,
    read_persisted_performance_runs,
)
from probability_lab.performance_run_contracts import (
    PERFORMANCE_RUN_ID_RE,
    PERFORMANCE_RUN_V1_NAMESPACE,
    PERFORMANCE_RUN_V2_NAMESPACE,
)


EXPANDED_COHORT_SOURCE_CONTRACT_VERSION: Final = (
    "chess-expanded-cohort-source-contract-v1"
)
EXPANDED_COHORT_SOURCE_ARTIFACT_VERSION: Final = (
    "chess-expanded-cohort-source-artifact-v1"
)
EXPANDED_COHORT_ANALYSIS_READINESS_VERSION: Final = (
    "chess-expanded-cohort-analysis-readiness-v1"
)
MAX_EXPANDED_COHORT_SOURCES: Final = MAX_COHORT_ROUTING_SOURCES
MAX_EXPANDED_COHORT_ARTIFACT_BYTES: Final = 32 * 1024 * 1024
MAX_EXPANDED_JSON_DEPTH: Final = 32
MAX_EXPANDED_JSON_ITEMS: Final = 200_000
MAX_EXPANDED_TEXT_BYTES: Final = 16 * 1024

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_GAME_ID_RE = re.compile(r"^chesscom-game-v1:[0-9a-f]{64}$")
_RUN_ID_RE = PERFORMANCE_RUN_ID_RE


class ExpandedCohortError(DomainValidationError):
    """Expanded exact sources or their current coverage cannot be trusted."""


def _integer(value: object, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ExpandedCohortError(f"{name} is outside its bound")
    return value


def _text(value: object, name: str, *, maximum: int = 512) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value.encode("utf-8")) > maximum
    ):
        raise ExpandedCohortError(f"{name} is invalid")
    return value


def _identity(value: object, name: str) -> str:
    text = _text(value, name)
    if ":" not in text or _HASH_RE.fullmatch(text.rsplit(":", 1)[-1]) is None:
        raise ExpandedCohortError(f"{name} is malformed")
    return text


def _canonical_ids(
    value: object,
    name: str,
    *,
    maximum: int = MAX_COHORT_TOTAL_GAMES,
    pattern: re.Pattern[str] | None = None,
) -> tuple[str, ...]:
    if type(value) is not tuple or len(value) > maximum:
        raise ExpandedCohortError(f"{name} exceeds its bound")
    rows = tuple(_text(item, f"{name} item") for item in value)
    if rows != tuple(sorted(set(rows))):
        raise ExpandedCohortError(f"{name} must be canonical and unique")
    if pattern is not None and any(pattern.fullmatch(item) is None for item in rows):
        raise ExpandedCohortError(f"{name} contains a malformed identity")
    return rows


@dataclass(frozen=True, slots=True)
class ExpandedCohortBounds:
    max_players: int = MAX_COHORT_PLAYERS
    max_sources: int = MAX_EXPANDED_COHORT_SOURCES
    max_games: int = MAX_COHORT_TOTAL_GAMES
    max_artifact_bytes: int = MAX_EXPANDED_COHORT_ARTIFACT_BYTES

    def __post_init__(self) -> None:
        _integer(self.max_players, "max_players", minimum=1, maximum=MAX_COHORT_PLAYERS)
        _integer(
            self.max_sources,
            "max_sources",
            minimum=1,
            maximum=MAX_EXPANDED_COHORT_SOURCES,
        )
        _integer(
            self.max_games,
            "max_games",
            minimum=1,
            maximum=MAX_COHORT_TOTAL_GAMES,
        )
        _integer(
            self.max_artifact_bytes,
            "max_artifact_bytes",
            minimum=1024,
            maximum=MAX_EXPANDED_COHORT_ARTIFACT_BYTES,
        )

    def to_mapping(self) -> dict[str, int]:
        self.__post_init__()
        return {
            "max_artifact_bytes": self.max_artifact_bytes,
            "max_games": self.max_games,
            "max_players": self.max_players,
            "max_sources": self.max_sources,
        }

    @property
    def bounds_id(self) -> str:
        return semantic_id("chess-expanded-cohort-bounds-v1", self.to_mapping())


@dataclass(frozen=True, slots=True)
class ExpandedCohortSource:
    username: str
    source: CohortSource
    roles: tuple[str, ...]
    expansion_binding_unit_id: str | None = None
    justification_source_game_ids: tuple[str, ...] = ()
    justification_acquisition_lineage_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.username, "expanded source username")
        if not isinstance(self.source, CohortSource):
            raise ExpandedCohortError("expanded source facts must be CohortSource")
        self.source.__post_init__()
        allowed = {"base_manifest", "selected_expansion"}
        if (
            type(self.roles) is not tuple
            or not self.roles
            or self.roles != tuple(sorted(set(self.roles)))
            or not set(self.roles) <= allowed
        ):
            raise ExpandedCohortError("expanded source roles are invalid")
        _canonical_ids(
            self.justification_source_game_ids,
            "expanded source justification games",
            pattern=_GAME_ID_RE,
        )
        _canonical_ids(
            self.justification_acquisition_lineage_ids,
            "expanded source justification lineages",
        )
        if "selected_expansion" in self.roles:
            _identity(
                self.expansion_binding_unit_id,
                "expanded source binding unit id",
            )
            if not self.justification_source_game_ids or not (
                self.justification_acquisition_lineage_ids
            ):
                raise ExpandedCohortError(
                    "selected expansion source requires exact justification"
                )
        elif (
            self.expansion_binding_unit_id is not None
            or self.justification_source_game_ids
            or self.justification_acquisition_lineage_ids
        ):
            raise ExpandedCohortError(
                "base-only source cannot claim expansion justification"
            )

    @property
    def month(self) -> str:
        return self.source.month_key

    def _portable_mapping(self) -> dict[str, object]:
        return {
            "justification_source_game_ids": list(
                self.justification_source_game_ids
            ),
            "roles": list(self.roles),
            "source": self.source.identity_payload(),
            "username": self.username,
        }

    def _artifact_mapping(self) -> dict[str, object]:
        return {
            **self._portable_mapping(),
            "expansion_binding_unit_id": self.expansion_binding_unit_id,
            "justification_acquisition_lineage_ids": list(
                self.justification_acquisition_lineage_ids
            ),
        }

    @property
    def _unchecked_source_id(self) -> str:
        return semantic_id("chess-expanded-cohort-source-v1", self._portable_mapping())

    def _unchecked_portable_mapping(self) -> dict[str, object]:
        return {"source_id": self._unchecked_source_id, **self._portable_mapping()}

    def _unchecked_artifact_mapping(self) -> dict[str, object]:
        return {
            "source_id": self._unchecked_source_id,
            **self._artifact_mapping(),
        }

    def to_mapping(self) -> dict[str, object]:
        raise ExpandedCohortError(
            "nested expanded source mapping requires complete contract replay"
        )


@dataclass(frozen=True, slots=True)
class ExpandedCohortPlayer:
    username: str
    sources: tuple[ExpandedCohortSource, ...]

    def __post_init__(self) -> None:
        _text(self.username, "expanded player username")
        if type(self.sources) is not tuple or not self.sources:
            raise ExpandedCohortError("expanded player requires sources")
        if any(
            not isinstance(item, ExpandedCohortSource) or item.username != self.username
            for item in self.sources
        ):
            raise ExpandedCohortError("expanded player source is invalid")
        for item in self.sources:
            item.__post_init__()
        keys = tuple((item.month, item.source.bundle_id) for item in self.sources)
        if keys != tuple(sorted(keys)) or len({item.month for item in self.sources}) != len(
            self.sources
        ):
            raise ExpandedCohortError(
                "expanded player sources must be canonical unique months"
            )

    def _unchecked_portable_mapping(self) -> dict[str, object]:
        return {
            "sources": [
                item._unchecked_portable_mapping() for item in self.sources
            ],
            "username": self.username,
        }

    def _unchecked_artifact_mapping(self) -> dict[str, object]:
        return {
            "sources": [
                item._unchecked_artifact_mapping() for item in self.sources
            ],
            "username": self.username,
        }

    def to_mapping(self) -> dict[str, object]:
        raise ExpandedCohortError(
            "nested expanded player mapping requires complete contract replay"
        )


def _analysis_policy_id(manifest: CohortManifest) -> str:
    return semantic_id(
        "chess-expanded-cohort-base-analysis-policy-v1",
        manifest.analysis.identity_payload(),
    )


def _portable_engine_policy_id(manifest: CohortManifest) -> str:
    payload = manifest.engine.contract.identity_payload()
    payload.pop("engine_resolved_path")
    return semantic_id("chess-expanded-cohort-engine-policy-v1", payload)


@dataclass(frozen=True, slots=True)
class ExpandedCohortSourceContract:
    base_manifest: CohortManifest = field(repr=False, compare=False)
    binding_plan: CandidateExpansionSourceBindingPlan = field(
        repr=False, compare=False
    )
    bounds: ExpandedCohortBounds
    cohort_key: str
    engine_policy_id: str
    base_analysis_policy_id: str
    players: tuple[ExpandedCohortPlayer, ...]
    declared_source_entry_count: int
    contract_version: str = EXPANDED_COHORT_SOURCE_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != EXPANDED_COHORT_SOURCE_CONTRACT_VERSION:
            raise ExpandedCohortError("expanded source contract version is unsupported")
        if not isinstance(self.base_manifest, CohortManifest):
            raise ExpandedCohortError("expanded source base manifest must be typed")
        if not isinstance(self.binding_plan, CandidateExpansionSourceBindingPlan):
            raise ExpandedCohortError("expanded source binding plan must be typed")
        if not isinstance(self.bounds, ExpandedCohortBounds):
            raise ExpandedCohortError("expanded source bounds must be typed")
        self.bounds.__post_init__()
        _text(self.cohort_key, "expanded cohort key", maximum=128)
        _identity(self.engine_policy_id, "expanded engine policy id")
        _identity(self.base_analysis_policy_id, "expanded analysis policy id")
        if type(self.players) is not tuple or not 1 <= len(self.players) <= self.bounds.max_players:
            raise ExpandedCohortError("expanded players exceed bounds")
        if any(not isinstance(item, ExpandedCohortPlayer) for item in self.players):
            raise ExpandedCohortError("expanded players must be typed")
        for item in self.players:
            item.__post_init__()
        usernames = tuple(item.username for item in self.players)
        if usernames != tuple(sorted(set(usernames))):
            raise ExpandedCohortError("expanded players must be canonical and unique")
        sources = tuple(source for player in self.players for source in player.sources)
        if not 1 <= len(sources) <= self.bounds.max_sources:
            raise ExpandedCohortError("expanded source count exceeds bounds")
        expected_games = sum(item.source.game_count for item in sources)
        if self.declared_source_entry_count != expected_games:
            raise ExpandedCohortError("expanded declared source entries are inconsistent")
        _integer(
            self.declared_source_entry_count,
            "expanded declared source entries",
            minimum=1,
            maximum=self.bounds.max_games,
        )
        selected_units = {
            (item.player_id, item.month)
            for item in self.binding_plan.units
            if item.local_resolution_status == "exact_bundle_selected"
        }
        expansion_sources = {
            (item.username, item.month)
            for item in sources
            if "selected_expansion" in item.roles
        }
        if expansion_sources != selected_units:
            raise ExpandedCohortError(
                "expanded sources differ from exact selected binding units"
            )

    def _portable_mapping(self) -> dict[str, object]:
        return {
            "base_analysis_policy_id": self.base_analysis_policy_id,
            "bounds": self.bounds.to_mapping(),
            "cohort_key": self.cohort_key,
            "contract_version": self.contract_version,
            "declared_source_entry_count": self.declared_source_entry_count,
            "engine_policy_id": self.engine_policy_id,
            "players": [
                item._unchecked_portable_mapping() for item in self.players
            ],
        }

    @property
    def _unchecked_contract_id(self) -> str:
        return semantic_id(
            EXPANDED_COHORT_SOURCE_CONTRACT_VERSION,
            self._portable_mapping(),
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "analysis_execution_authorized": False,
                "database_writes": 0,
                "external_manifest_file_origin_authenticated": False,
                "fitting_or_scoring": False,
                "network_requests": 0,
                "portable_identity_excludes_local_paths": True,
                "portable_identity_excludes_run_and_acquisition_lineage": True,
                "typed_base_and_binding_source_replay_validated": True,
            },
            "source_receipts": {
                "base_manifest_id": self.base_manifest.manifest_id,
                "binding_artifact_id": self.binding_plan._unchecked_artifact_id,
                "binding_plan_id": self.binding_plan._unchecked_plan_id,
                "engine_config_id": self.base_manifest.engine.contract.config_id,
            },
            "source_lineage": {
                "players": [
                    item._unchecked_artifact_mapping() for item in self.players
                ],
            },
            "source_contract": self._portable_mapping(),
        }

    @property
    def contract_id(self) -> str:
        witness = validate_expanded_cohort_source_contract(self)
        return witness._unchecked_contract_id

    @property
    def artifact_id(self) -> str:
        witness = validate_expanded_cohort_source_contract(self)
        return semantic_id(
            EXPANDED_COHORT_SOURCE_ARTIFACT_VERSION,
            witness._content_mapping(),
        )

    def _unchecked_public_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {
            "artifact_id": semantic_id(
                EXPANDED_COHORT_SOURCE_ARTIFACT_VERSION,
                content,
            ),
            "contract_id": self._unchecked_contract_id,
            **content,
        }

    def to_mapping(self) -> dict[str, object]:
        witness = validate_expanded_cohort_source_contract(self)
        return witness._unchecked_public_mapping()


@dataclass(frozen=True, slots=True)
class _FreshExpandedSourceContractWitness:
    """Private one-use identity proof for a just-derived source contract."""

    contract: ExpandedCohortSourceContract
    contract_id: str
    base_manifest: CohortManifest
    binding_plan: CandidateExpansionSourceBindingPlan

    def __post_init__(self) -> None:
        if type(self.contract) is not ExpandedCohortSourceContract:
            raise ExpandedCohortError("fresh expanded contract is not exact")
        if (
            self.contract.base_manifest is not self.base_manifest
            or self.contract.binding_plan is not self.binding_plan
            or self.contract._unchecked_contract_id != self.contract_id
        ):
            raise ExpandedCohortError(
                "fresh expanded contract source identities disagree"
            )


_FRESH_EXPANDED_SOURCE_CONTRACT_CAPTURE: ContextVar[
    list[_FreshExpandedSourceContractWitness] | None
] = ContextVar("fresh_expanded_source_contract_capture", default=None)


@contextmanager
def _capture_built_expanded_source_contract_witnesses() -> Iterator[
    list[_FreshExpandedSourceContractWitness]
]:
    """Capture exact contracts only inside one private lexical call stack."""

    captured: list[_FreshExpandedSourceContractWitness] = []
    token = _FRESH_EXPANDED_SOURCE_CONTRACT_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _FRESH_EXPANDED_SOURCE_CONTRACT_CAPTURE.reset(token)


def _record_fresh_expanded_source_contract(
    contract: ExpandedCohortSourceContract,
) -> None:
    captured = _FRESH_EXPANDED_SOURCE_CONTRACT_CAPTURE.get()
    if captured is None:
        return
    captured.append(
        _FreshExpandedSourceContractWitness(
            contract=contract,
            contract_id=contract._unchecked_contract_id,
            base_manifest=contract.base_manifest,
            binding_plan=contract.binding_plan,
        )
    )


def _consume_fresh_expanded_source_contract(
    contract: ExpandedCohortSourceContract,
) -> bool:
    captured = _FRESH_EXPANDED_SOURCE_CONTRACT_CAPTURE.get()
    if captured is None or any(
        not isinstance(item, _FreshExpandedSourceContractWitness)
        for item in captured
    ):
        return False
    try:
        matching = tuple(
            (index, witness)
            for index, witness in enumerate(captured)
            if witness.contract is contract
        )
    except AttributeError:
        return False
    if len(matching) > 1:
        raise ExpandedCohortError(
            "fresh expanded contract emitted multiple lexical witnesses"
        )
    if not matching:
        return False
    index, witness = matching[0]
    del captured[index]
    try:
        witness.__post_init__()
    except (AttributeError, DomainValidationError, TypeError, ValueError):
        return False
    return True


def _cohort_source_from_bundle(bundle: TrustedChessComMonthBundle) -> CohortSource:
    return CohortSource(
        year=bundle.year,
        month=bundle.month,
        bundle_id=bundle.bundle_id,
        json_acquisition_id=bundle.json_acquisition_id,
        pgn_acquisition_id=bundle.pgn_acquisition_id,
        json_content_hash=bundle.json_content_hash,
        pgn_content_hash=bundle.pgn_content_hash,
        json_retrieved_at_utc=utc_text(bundle.json_retrieved_at_utc),
        pgn_retrieved_at_utc=utc_text(bundle.pgn_retrieved_at_utc),
        game_count=bundle.game_count,
    )


def _merge_expanded_source(
    existing: ExpandedCohortSource,
    incoming: ExpandedCohortSource,
) -> ExpandedCohortSource:
    if existing.source != incoming.source:
        raise ExpandedCohortError(
            "one expanded player-month resolves conflicting exact bundles"
        )
    return ExpandedCohortSource(
        username=existing.username,
        source=existing.source,
        roles=tuple(sorted(set(existing.roles) | set(incoming.roles))),
        expansion_binding_unit_id=(
            incoming.expansion_binding_unit_id
            if incoming.expansion_binding_unit_id is not None
            else existing.expansion_binding_unit_id
        ),
        justification_source_game_ids=tuple(
            sorted(
                set(existing.justification_source_game_ids)
                | set(incoming.justification_source_game_ids)
            )
        ),
        justification_acquisition_lineage_ids=tuple(
            sorted(
                set(existing.justification_acquisition_lineage_ids)
                | set(incoming.justification_acquisition_lineage_ids)
            )
        ),
    )


def _require_candidate_inventory_base_scope(
    base_manifest: CohortManifest,
    binding_plan: CandidateExpansionSourceBindingPlan,
) -> None:
    inventory = binding_plan.source_plan.source_inventory
    if inventory.manifest_id != base_manifest.manifest_id:
        raise ExpandedCohortError(
            "binding inventory does not identify the exact base manifest"
        )
    sources = {
        (player.username, source.bundle_id): source
        for player in base_manifest.players
        for source in player.sources
    }
    expected_engine = base_manifest.engine.contract.config_id
    expected_vocabulary = base_manifest.analysis.move_vocabulary_id
    expected_corpus = base_manifest.analysis.opening_corpus_id
    for entry in inventory.entries:
        for acquisition in entry.acquisition_lineages:
            game = acquisition.analysis.game
            source = sources.get(
                (acquisition.cohort_username, game.bundle_id)
            )
            if (
                acquisition.manifest_id != base_manifest.manifest_id
                or source is None
                or game.json_acquisition_id != source.json_acquisition_id
                or game.pgn_acquisition_id != source.pgn_acquisition_id
                or utc_text(game.json_source_retrieved_at_utc)
                != source.json_retrieved_at_utc
                or utc_text(game.pgn_source_retrieved_at_utc)
                != source.pgn_retrieved_at_utc
                or acquisition.run.engine.config_id != expected_engine
                or acquisition.move.parameters.vocabulary_id
                != expected_vocabulary
                or acquisition.classification.corpus.corpus_id
                != expected_corpus
            ):
                raise ExpandedCohortError(
                    "binding inventory lineage is outside the base manifest scope"
                )


def _build_expanded_cohort_source_contract_from_validated_binding(
    base_manifest: CohortManifest,
    binding_plan: CandidateExpansionSourceBindingPlan,
    *,
    bounds: ExpandedCohortBounds = ExpandedCohortBounds(),
) -> ExpandedCohortSourceContract:
    """Merge one same-call validated binding without a second local replay.

    This private seam does not make the returned DTO publicly trustworthy:
    every ordinary public ID, mapping, renderer, and readiness call still
    performs complete replay. It exists only for an immediate lexical handoff
    from the frozen-input cohort builder.
    """

    if not isinstance(base_manifest, CohortManifest):
        raise ExpandedCohortError("base manifest must be CohortManifest")
    if not isinstance(binding_plan, CandidateExpansionSourceBindingPlan):
        raise ExpandedCohortError("binding plan must be typed")
    if not isinstance(bounds, ExpandedCohortBounds):
        raise ExpandedCohortError("expanded bounds must be typed")
    bounds.__post_init__()
    try:
        build_cohort_plan(base_manifest)
    except (CohortError, DomainValidationError) as exc:
        raise ExpandedCohortError("expanded base-manifest replay failed") from exc
    _require_candidate_inventory_base_scope(base_manifest, binding_plan)
    if any(
        item.local_resolution_status != "exact_bundle_selected"
        or item.selected_bundle_id is None
        for item in binding_plan.units
    ):
        raise ExpandedCohortError(
            "expanded source contract requires every exact bundle selection"
        )

    by_key: dict[tuple[str, str], ExpandedCohortSource] = {}
    for player in base_manifest.players:
        for source in player.sources:
            row = ExpandedCohortSource(
                username=player.username,
                source=source,
                roles=("base_manifest",),
            )
            by_key[(player.username, source.month_key)] = row

    for unit in binding_plan.units:
        selected = tuple(
            item
            for item in unit.candidate_bundles
            if item.bundle_id == unit.selected_bundle_id
        )
        if len(selected) != 1:
            raise ExpandedCohortError("selected expansion bundle is not exact")
        row = ExpandedCohortSource(
            username=unit.player_id,
            source=_cohort_source_from_bundle(selected[0]),
            roles=("selected_expansion",),
            expansion_binding_unit_id=unit._unchecked_unit_id,
            justification_source_game_ids=unit.justification_source_game_ids,
            justification_acquisition_lineage_ids=(
                unit.justification_acquisition_lineage_ids
            ),
        )
        key = (row.username, row.month)
        by_key[key] = (
            _merge_expanded_source(by_key[key], row) if key in by_key else row
        )
    if len(by_key) > bounds.max_sources:
        raise ExpandedCohortError("expanded sources exceed selected bounds")
    grouped: dict[str, list[ExpandedCohortSource]] = {}
    for (username, _), source in sorted(by_key.items()):
        grouped.setdefault(username, []).append(source)
    players = tuple(
        ExpandedCohortPlayer(username, tuple(sources))
        for username, sources in sorted(grouped.items())
    )
    contract = ExpandedCohortSourceContract(
        base_manifest=base_manifest,
        binding_plan=binding_plan,
        bounds=bounds,
        cohort_key=base_manifest.cohort_key,
        engine_policy_id=_portable_engine_policy_id(base_manifest),
        base_analysis_policy_id=_analysis_policy_id(base_manifest),
        players=players,
        declared_source_entry_count=sum(
            item.source.game_count for player in players for item in player.sources
        ),
    )
    raw = (
        canonical_json(
            {
                "artifact_id": semantic_id(
                    EXPANDED_COHORT_SOURCE_ARTIFACT_VERSION,
                    contract._content_mapping(),
                ),
                "contract_id": contract._unchecked_contract_id,
                **contract._content_mapping(),
            }
        )
        + "\n"
    ).encode("utf-8")
    if len(raw) > bounds.max_artifact_bytes:
        raise ExpandedCohortError("expanded source contract exceeds its byte bound")
    _record_fresh_expanded_source_contract(contract)
    return contract


def build_expanded_cohort_source_contract(
    base_manifest: CohortManifest,
    binding_plan: CandidateExpansionSourceBindingPlan,
    *,
    bounds: ExpandedCohortBounds = ExpandedCohortBounds(),
) -> ExpandedCohortSourceContract:
    """Replay and merge base plus exact-selected sources without writing."""

    if not isinstance(base_manifest, CohortManifest):
        raise ExpandedCohortError("base manifest must be CohortManifest")
    if not isinstance(binding_plan, CandidateExpansionSourceBindingPlan):
        raise ExpandedCohortError("binding plan must be typed")
    if not isinstance(bounds, ExpandedCohortBounds):
        raise ExpandedCohortError("expanded bounds must be typed")
    bounds.__post_init__()
    try:
        validate_candidate_expansion_source_binding_plan(binding_plan)
    except (CandidateExpansionSourceBindingError, DomainValidationError) as exc:
        raise ExpandedCohortError("expanded source replay failed") from exc
    return _build_expanded_cohort_source_contract_from_validated_binding(
        base_manifest,
        binding_plan,
        bounds=bounds,
    )


def validate_expanded_cohort_source_contract(
    value: ExpandedCohortSourceContract,
) -> ExpandedCohortSourceContract:
    if not isinstance(value, ExpandedCohortSourceContract):
        raise ExpandedCohortError("expanded source contract must be typed")
    try:
        value.__post_init__()
        rebuilt = build_expanded_cohort_source_contract(
            value.base_manifest,
            value.binding_plan,
            bounds=value.bounds,
        )
    except ExpandedCohortError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError) as exc:
        raise ExpandedCohortError("expanded source contract replay failed") from exc
    if rebuilt._content_mapping() != value._content_mapping():
        raise ExpandedCohortError(
            "expanded source contract differs from complete source replay"
        )
    return rebuilt


def render_expanded_cohort_source_contract_bytes(
    value: ExpandedCohortSourceContract,
) -> bytes:
    witness = validate_expanded_cohort_source_contract(value)
    mapping = witness._unchecked_public_mapping()
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > witness.bounds.max_artifact_bytes:
        raise ExpandedCohortError("expanded source contract exceeds its byte bound")
    return raw


def _expanded_cohort_key(base: str) -> str:
    candidate = f"{base}-expanded"
    if len(candidate) <= 128:
        return candidate
    return f"expanded-{semantic_id('expanded-cohort-key-v1', {'base': base}).split(':', 1)[1][:24]}"


def _private_store_paths(
    contract: ExpandedCohortSourceContract,
) -> dict[str, Path]:
    paths = {item.username: item.store_path for item in contract.base_manifest.players}
    for item in contract.binding_plan._operator_store_bindings:
        existing = paths.get(item.player_id)
        if existing is not None and existing != item.path:
            raise ExpandedCohortError(
                "one expanded player resolves conflicting private stores"
            )
        paths[item.player_id] = item.path
    expected = {item.username for item in contract.players}
    if set(paths) != expected:
        raise ExpandedCohortError(
            "expanded source contract lacks one exact private store binding"
        )
    return paths


def _runtime_manifest(
    contract: ExpandedCohortSourceContract,
    *,
    max_total_positions: int,
    max_runs_per_player: int,
) -> CohortManifest:
    return _selected_runtime_manifest(
        contract,
        selected={player.username: player.sources for player in contract.players},
        max_total_positions=max_total_positions,
        max_runs_per_player=max_runs_per_player,
        purpose="complete-expanded-cohort",
    )


def _selected_runtime_manifest(
    contract: ExpandedCohortSourceContract,
    *,
    selected: Mapping[str, tuple[ExpandedCohortSource, ...]],
    max_total_positions: int,
    max_runs_per_player: int,
    purpose: str,
) -> CohortManifest:
    paths = _private_store_paths(contract)
    analysis = contract.base_manifest.analysis
    source_rows = tuple(
        source
        for username in sorted(selected)
        for source in selected[username]
    )
    if not source_rows:
        raise ExpandedCohortError("runtime manifest requires at least one exact source")
    runtime_analysis = CohortAnalysis(
        batch_games=analysis.batch_games,
        max_total_games=sum(item.source.game_count for item in source_rows),
        max_total_positions=max_total_positions,
        max_runs_per_player=max_runs_per_player,
        move_vocabulary_id=analysis.move_vocabulary_id,
        opening_corpus_id=analysis.opening_corpus_id,
        minimum_group_games=analysis.minimum_group_games,
        minimum_group_moves=analysis.minimum_group_moves,
    )
    return CohortManifest(
        cohort_key=_expanded_cohort_key(contract.cohort_key),
        resolved_source_id=semantic_id(
            "chess-cohort-resolved-sources-v1",
            {
                "expanded_source_contract_id": contract._unchecked_contract_id,
                "purpose": purpose,
                "source_ids": [item._unchecked_source_id for item in source_rows],
            },
        ),
        output_directory=contract.base_manifest.output_directory,
        engine=contract.base_manifest.engine,
        analysis=runtime_analysis,
        players=tuple(
            CohortPlayer(
                username=player.username,
                store_path=paths[player.username],
                sources=tuple(item.source for item in selected[player.username]),
            )
            for player in contract.players
            if player.username in selected
        ),
    )


def _derived_row_game_ids_by_run(
    manifest: CohortManifest,
    player: CohortPlayer,
    run_ids: tuple[str, ...],
    *,
    maximum: int,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    if not run_ids:
        return {}, {}
    placeholders = ", ".join("?" for _ in run_ids)
    path = player.store_path.resolve(strict=True)
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise ExpandedCohortError("expanded derived store cannot be inspected") from exc
    uri = path.as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('move_game_evidence_sets_v1', "
                    "'game_classification_evidence_sets_v1')"
                ).fetchall()
            }
            move_rows = ()
            classification_rows = ()
            if "move_game_evidence_sets_v1" in tables:
                move_rows = tuple(
                    connection.execute(
                        f"SELECT source_run_id, source_game_id "
                        "FROM move_game_evidence_sets_v1 "
                        f"WHERE source_run_id IN ({placeholders}) "
                        "AND vocabulary_id = ? "
                        "ORDER BY source_run_id, source_game_id LIMIT ?",
                        (*run_ids, manifest.analysis.move_vocabulary_id, maximum + 1),
                    ).fetchall()
                )
            if "game_classification_evidence_sets_v1" in tables:
                classification_rows = tuple(
                    connection.execute(
                        f"SELECT source_run_id, source_game_id "
                        "FROM game_classification_evidence_sets_v1 "
                        f"WHERE source_run_id IN ({placeholders}) "
                        "AND opening_corpus_id = ? "
                        "ORDER BY source_run_id, source_game_id LIMIT ?",
                        (*run_ids, manifest.analysis.opening_corpus_id, maximum + 1),
                    ).fetchall()
                )
            connection.rollback()
    except sqlite3.Error as exc:
        raise ExpandedCohortError("expanded derived coverage is unreadable") from exc
    try:
        after = os.lstat(path)
    except OSError as exc:
        raise ExpandedCohortError("expanded derived store changed while read") from exc
    identity = lambda item: (
        item.st_dev,
        item.st_ino,
        item.st_mode,
        item.st_size,
        item.st_mtime_ns,
        item.st_ctime_ns,
    )
    if identity(before) != identity(after):
        raise ExpandedCohortError("expanded derived store changed while read")
    if len(move_rows) > maximum or len(classification_rows) > maximum:
        raise ExpandedCohortError("expanded derived coverage exceeds bounds")
    requested = set(run_ids)

    def group(
        rows: tuple[tuple[object, ...], ...],
        name: str,
    ) -> dict[str, tuple[str, ...]]:
        output: dict[str, list[str]] = {run_id: [] for run_id in run_ids}
        observed: set[tuple[str, str]] = set()
        for raw_run_id, raw_game_id in rows:
            source_run_id = _text(raw_run_id, f"{name} run id")
            source_game_id = _text(raw_game_id, f"{name} game id")
            if source_run_id not in requested or _RUN_ID_RE.fullmatch(source_run_id) is None:
                raise ExpandedCohortError(f"{name} row names an unexpected run")
            if _GAME_ID_RE.fullmatch(source_game_id) is None:
                raise ExpandedCohortError(f"{name} row names a malformed game")
            key = (source_run_id, source_game_id)
            if key in observed:
                raise ExpandedCohortError(f"{name} coverage repeats a run-game row")
            observed.add(key)
            output[source_run_id].append(source_game_id)
        return {
            run_id: _canonical_ids(
                tuple(game_ids),
                f"{name} game ids",
                maximum=maximum,
                pattern=_GAME_ID_RE,
            )
            for run_id, game_ids in output.items()
        }

    return group(move_rows, "expanded move"), group(
        classification_rows,
        "expanded classification",
    )


@dataclass(frozen=True, slots=True)
class ExpandedCohortPlayerReadiness:
    username: str
    source_count: int
    declared_source_entries: int
    routing_blocked_source_entries: int
    routing_ready_source_ids: tuple[str, ...]
    routing_blocked_source_ids: tuple[str, ...]
    admitted_source_games: int
    excluded_source_games: int
    selected_game_ids: tuple[str, ...]
    performance_complete_game_ids: tuple[str, ...]
    performance_pending_game_ids: tuple[str, ...]
    move_row_game_ids: tuple[str, ...]
    classification_row_game_ids: tuple[str, ...]
    validated_derived_game_ids: tuple[str, ...]
    derived_audit_deferred_game_ids: tuple[str, ...]
    move_missing_after_performance_game_ids: tuple[str, ...]
    classification_missing_after_performance_game_ids: tuple[str, ...]
    run_ids: tuple[str, ...]
    status: str
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.username, "readiness username")
        for value, name in (
            (self.source_count, "readiness source count"),
            (self.declared_source_entries, "readiness declared source entries"),
            (
                self.routing_blocked_source_entries,
                "readiness routing-blocked source entries",
            ),
            (self.admitted_source_games, "readiness admitted games"),
            (self.excluded_source_games, "readiness excluded games"),
        ):
            _integer(value, name, minimum=0, maximum=MAX_COHORT_TOTAL_GAMES)
        if self.source_count < 1:
            raise ExpandedCohortError("readiness player requires a source")
        ready_sources = _canonical_ids(
            self.routing_ready_source_ids,
            "readiness routing-ready source IDs",
            maximum=MAX_COHORT_ROUTING_SOURCES,
        )
        blocked_sources = _canonical_ids(
            self.routing_blocked_source_ids,
            "readiness routing-blocked source IDs",
            maximum=MAX_COHORT_ROUTING_SOURCES,
        )
        if (
            set(ready_sources) & set(blocked_sources)
            or len(ready_sources) + len(blocked_sources) != self.source_count
            or self.routing_blocked_source_entries > self.declared_source_entries
            or self.admitted_source_games + self.routing_blocked_source_entries
            != self.declared_source_entries
            or len(self.selected_game_ids) + self.excluded_source_games
            != self.admitted_source_games
        ):
            raise ExpandedCohortError("readiness source-routing partition is invalid")
        for name in (
            "selected_game_ids",
            "performance_complete_game_ids",
            "performance_pending_game_ids",
            "move_row_game_ids",
            "classification_row_game_ids",
            "validated_derived_game_ids",
            "derived_audit_deferred_game_ids",
            "move_missing_after_performance_game_ids",
            "classification_missing_after_performance_game_ids",
        ):
            _canonical_ids(
                getattr(self, name),
                f"readiness {name}",
                pattern=_GAME_ID_RE,
            )
        _canonical_ids(self.run_ids, "readiness run_ids", pattern=_RUN_ID_RE)
        selected = set(self.selected_game_ids)
        complete = set(self.performance_complete_game_ids)
        pending = set(self.performance_pending_game_ids)
        move = set(self.move_row_game_ids)
        classification = set(self.classification_row_game_ids)
        validated = set(self.validated_derived_game_ids)
        deferred = set(self.derived_audit_deferred_game_ids)
        if complete | pending != selected or complete & pending:
            raise ExpandedCohortError("readiness performance partition is invalid")
        if not deferred <= complete or not move <= complete - deferred or not classification <= complete - deferred:
            raise ExpandedCohortError("derived evidence precedes persisted performance")
        if not validated <= move & classification:
            raise ExpandedCohortError("validated derived coverage lacks both row types")
        auditable_complete = complete - deferred
        if set(self.move_missing_after_performance_game_ids) != auditable_complete - move:
            raise ExpandedCohortError("move missing coverage is inconsistent")
        if set(self.classification_missing_after_performance_game_ids) != (
            auditable_complete - classification
        ):
            raise ExpandedCohortError("classification missing coverage is inconsistent")
        allowed = {
            "source_routing_blocked",
            "performance_provenance_blocked",
            "performance_pending",
            "derived_pending",
            "analysis_evidence_complete",
        }
        if self.status not in allowed:
            raise ExpandedCohortError("readiness status is unsupported")
        _canonical_ids(self.blockers, "readiness blockers", maximum=16)
        expected_status = (
            "source_routing_blocked"
            if blocked_sources
            or "cross_source_performance_routing_blocked" in self.blockers
            else (
                "performance_provenance_blocked"
                if deferred
                or "performance_provenance_ambiguous_or_incomplete" in self.blockers
                else (
                    "performance_pending"
                    if pending
                    else (
                        "derived_pending"
                        if auditable_complete - move
                        or auditable_complete - classification
                        or validated != auditable_complete
                        else "analysis_evidence_complete"
                    )
                )
            )
        )
        if self.status != expected_status:
            raise ExpandedCohortError("readiness status differs from coverage")

    def _unchecked_mapping(self) -> dict[str, object]:
        return {
            "blockers": list(self.blockers),
            "counts": {
                "admitted_source_games": self.admitted_source_games,
                "classification_rows": len(
                    self.classification_row_game_ids
                ),
                "classification_missing_after_performance": len(
                    self.classification_missing_after_performance_game_ids
                ),
                "excluded_source_games": self.excluded_source_games,
                "declared_source_entries": self.declared_source_entries,
                "derived_audit_deferred_games": len(
                    self.derived_audit_deferred_game_ids
                ),
                "move_rows": len(self.move_row_game_ids),
                "move_missing_after_performance": len(
                    self.move_missing_after_performance_game_ids
                ),
                "performance_complete_games": len(
                    self.performance_complete_game_ids
                ),
                "performance_pending_games": len(self.performance_pending_game_ids),
                "selected_games": len(self.selected_game_ids),
                "sources": self.source_count,
                "routing_blocked_source_entries": (
                    self.routing_blocked_source_entries
                ),
                "routing_blocked_sources": len(self.routing_blocked_source_ids),
                "routing_ready_sources": len(self.routing_ready_source_ids),
                "validated_derived_games": len(self.validated_derived_game_ids),
            },
            "source_routing": {
                "blocked_source_ids": list(self.routing_blocked_source_ids),
                "ready_source_ids": list(self.routing_ready_source_ids),
            },
            "coverage": {
                "classification_row_game_ids": list(
                    self.classification_row_game_ids
                ),
                "classification_missing_after_performance_game_ids": list(
                    self.classification_missing_after_performance_game_ids
                ),
                "move_row_game_ids": list(self.move_row_game_ids),
                "derived_audit_deferred_game_ids": list(
                    self.derived_audit_deferred_game_ids
                ),
                "move_missing_after_performance_game_ids": list(
                    self.move_missing_after_performance_game_ids
                ),
                "performance_complete_game_ids": list(
                    self.performance_complete_game_ids
                ),
                "performance_pending_game_ids": list(
                    self.performance_pending_game_ids
                ),
                "selected_game_ids": list(self.selected_game_ids),
                "validated_derived_game_ids": list(
                    self.validated_derived_game_ids
                ),
            },
            "run_ids": list(self.run_ids),
            "status": self.status,
            "username": self.username,
        }

    def to_mapping(self) -> dict[str, object]:
        raise ExpandedCohortError(
            "nested readiness mapping requires complete source replay"
        )


@dataclass(frozen=True, slots=True)
class ExpandedCohortAnalysisReadiness:
    source_contract: ExpandedCohortSourceContract = field(repr=False, compare=False)
    runtime_manifest: CohortManifest | None = field(repr=False, compare=False)
    performance_plan: CohortPerformancePlan | None = field(repr=False, compare=False)
    routing_status: str
    players: tuple[ExpandedCohortPlayerReadiness, ...]
    contract_version: str = EXPANDED_COHORT_ANALYSIS_READINESS_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != EXPANDED_COHORT_ANALYSIS_READINESS_VERSION:
            raise ExpandedCohortError("expanded readiness version is unsupported")
        if not isinstance(self.source_contract, ExpandedCohortSourceContract):
            raise ExpandedCohortError("readiness source contract must be typed")
        if self.routing_status not in {
            "cohort_routing_ready",
            "source_routing_blocked",
            "cross_source_routing_blocked",
        }:
            raise ExpandedCohortError("readiness routing status is unsupported")
        if (self.runtime_manifest is None) != (self.performance_plan is None):
            raise ExpandedCohortError(
                "readiness runtime manifest and plan availability differ"
            )
        if self.routing_status == "cohort_routing_ready":
            if not isinstance(self.runtime_manifest, CohortManifest) or not isinstance(
                self.performance_plan, CohortPerformancePlan
            ):
                raise ExpandedCohortError(
                    "routing-ready readiness requires a typed runtime plan"
                )
        elif self.runtime_manifest is not None or self.performance_plan is not None:
            raise ExpandedCohortError(
                "routing-blocked readiness cannot claim a runtime plan"
            )
        if type(self.players) is not tuple or len(self.players) != len(
            self.source_contract.players
        ):
            raise ExpandedCohortError("readiness players are incomplete")
        if any(not isinstance(item, ExpandedCohortPlayerReadiness) for item in self.players):
            raise ExpandedCohortError("readiness player rows must be typed")
        for item in self.players:
            item.__post_init__()
        usernames = tuple(item.username for item in self.players)
        if usernames != tuple(item.username for item in self.source_contract.players):
            raise ExpandedCohortError("readiness players differ from source contract")
        blocked_sources = sum(
            len(item.routing_blocked_source_ids) for item in self.players
        )
        cross_source_blocked = any(
            "cross_source_performance_routing_blocked" in item.blockers
            for item in self.players
        )
        expected_routing_status = (
            "source_routing_blocked"
            if blocked_sources
            else (
                "cross_source_routing_blocked"
                if cross_source_blocked
                else "cohort_routing_ready"
            )
        )
        if self.routing_status != expected_routing_status:
            raise ExpandedCohortError(
                "readiness routing status differs from player coverage"
            )
        if self.performance_plan is not None and (
            self.performance_plan.manifest is not self.runtime_manifest
        ):
            raise ExpandedCohortError(
                "readiness performance plan is not identity-bound to runtime manifest"
            )

    def _content_mapping(self) -> dict[str, object]:
        pending = sum(len(item.performance_pending_game_ids) for item in self.players)
        move_missing = sum(
            len(item.move_missing_after_performance_game_ids) for item in self.players
        )
        classification_missing = sum(
            len(item.classification_missing_after_performance_game_ids)
            for item in self.players
        )
        blocked_sources = sum(
            len(item.routing_blocked_source_ids) for item in self.players
        )
        blocked_entries = sum(
            item.routing_blocked_source_entries for item in self.players
        )
        deferred_derived = sum(
            len(item.derived_audit_deferred_game_ids) for item in self.players
        )
        return {
            "claim_boundary": {
                "analysis_execution_authorized": False,
                "database_writes": 0,
                "derived_pipeline_executed": False,
                "engine_invoked": False,
                "fitting_or_scoring": False,
                "network_requests": 0,
                "raw_game_count_is_effective_sample_size": False,
                "runtime_manifest_available": self.runtime_manifest is not None,
                "training_rows_available": False,
            },
            "contract_version": self.contract_version,
            "counts": {
                "classification_missing_after_performance": classification_missing,
                "derived_audit_deferred_games": deferred_derived,
                "move_missing_after_performance": move_missing,
                "performance_pending_games": pending,
                "players": len(self.players),
                "routing_blocked_source_entries": blocked_entries,
                "routing_blocked_sources": blocked_sources,
                "selected_games": sum(
                    len(item.selected_game_ids) for item in self.players
                ),
            },
            "execution_blockers": sorted(
                {
                    blocker
                    for item in self.players
                    for blocker in item.blockers
                }
            ),
            "players": [item._unchecked_mapping() for item in self.players],
            "routing_status": self.routing_status,
            "receipts": {
                "performance_plan_artifact_id": (
                    None
                    if self.performance_plan is None
                    else self.performance_plan._unchecked_artifact_id
                ),
                "runtime_manifest_id": (
                    None
                    if self.runtime_manifest is None
                    else self.runtime_manifest.manifest_id
                ),
                "source_contract_artifact_id": semantic_id(
                    EXPANDED_COHORT_SOURCE_ARTIFACT_VERSION,
                    self.source_contract._content_mapping(),
                ),
                "source_contract_id": self.source_contract._unchecked_contract_id,
            },
        }

    @property
    def readiness_id(self) -> str:
        rebuilt = validate_expanded_cohort_analysis_readiness(self)
        return semantic_id(
            EXPANDED_COHORT_ANALYSIS_READINESS_VERSION,
            rebuilt._content_mapping(),
        )

    def _unchecked_public_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {
            "readiness_id": semantic_id(
                EXPANDED_COHORT_ANALYSIS_READINESS_VERSION,
                content,
            ),
            **content,
        }

    def to_mapping(self) -> dict[str, object]:
        rebuilt = validate_expanded_cohort_analysis_readiness(self)
        return rebuilt._unchecked_public_mapping()


def _performance_shape(plan: CohortPerformancePlan) -> tuple[object, ...]:
    return (
        plan.declared_game_count,
        plan.selected_game_count,
        plan.excluded_game_count,
        plan.pending_game_count,
        plan.total_positions,
        tuple(source._unchecked_mapping() for source in plan.sources),
    )


def build_expanded_cohort_analysis_readiness(
    source_contract: ExpandedCohortSourceContract,
) -> ExpandedCohortAnalysisReadiness:
    """Audit current persisted/derived coverage without executing any writer."""

    contract = (
        source_contract
        if _consume_fresh_expanded_source_contract(source_contract)
        else validate_expanded_cohort_source_contract(source_contract)
    )
    source_plans: dict[tuple[str, str, str], object] = {}
    blocked_source_ids: set[str] = set()
    for source_player in contract.players:
        for source in source_player.sources:
            selected = {source_player.username: (source,)}
            provisional_manifest = _selected_runtime_manifest(
                contract,
                selected=selected,
                max_total_positions=MAX_COHORT_TOTAL_POSITIONS,
                max_runs_per_player=MAX_COHORT_RUNS_PER_PLAYER,
                purpose=f"source-readiness-{source._unchecked_source_id}",
            )
            try:
                provisional = build_cohort_performance_plan(provisional_manifest)
                exact_manifest = _selected_runtime_manifest(
                    contract,
                    selected=selected,
                    max_total_positions=max(2, provisional.total_positions),
                    max_runs_per_player=max(
                        1,
                        sum(len(item.windows) for item in provisional.sources),
                    ),
                    purpose=f"source-readiness-{source._unchecked_source_id}",
                )
                exact = build_cohort_performance_plan(exact_manifest)
            except (CohortPerformanceRoutingError, CohortError, DomainValidationError):
                blocked_source_ids.add(source._unchecked_source_id)
                continue
            if (
                _performance_shape(exact) != _performance_shape(provisional)
                or len(exact.sources) != 1
            ):
                raise ExpandedCohortError(
                    "derived source capacity changed performance selection"
                )
            row = exact.sources[0]
            key = (row.username, row.month, row.bundle_id)
            expected_key = (
                source.username,
                source.month,
                source.source.bundle_id,
            )
            if key != expected_key or key in source_plans:
                raise ExpandedCohortError(
                    "source readiness plan differs from its exact source"
                )
            source_plans[key] = row

    cross_source_blocked = False
    for source_player in contract.players:
        selected_rows = [
            game_id
            for source in source_player.sources
            if source._unchecked_source_id not in blocked_source_ids
            for plan in (
                source_plans[
                    (source_player.username, source.month, source.source.bundle_id)
                ],
            )
            for window in plan.windows
            for game_id in window.selected_game_ids
        ]
        if len(selected_rows) != len(set(selected_rows)):
            cross_source_blocked = True

    runtime_manifest: CohortManifest | None = None
    performance_plan: CohortPerformancePlan | None = None
    if not blocked_source_ids and not cross_source_blocked:
        provisional_manifest = _runtime_manifest(
            contract,
            max_total_positions=MAX_COHORT_TOTAL_POSITIONS,
            max_runs_per_player=MAX_COHORT_RUNS_PER_PLAYER,
        )
        try:
            provisional = build_cohort_performance_plan(provisional_manifest)
            window_counts: dict[str, int] = {}
            for source in provisional.sources:
                window_counts[source.username] = window_counts.get(
                    source.username,
                    0,
                ) + len(source.windows)
            candidate_manifest = _runtime_manifest(
                contract,
                max_total_positions=max(2, provisional.total_positions),
                max_runs_per_player=max(
                    1,
                    max(window_counts.values(), default=1),
                ),
            )
            candidate_plan = build_cohort_performance_plan(candidate_manifest)
        except (CohortPerformanceRoutingError, CohortError, DomainValidationError):
            cross_source_blocked = True
        else:
            if _performance_shape(candidate_plan) != _performance_shape(provisional):
                raise ExpandedCohortError(
                    "derived runtime capacity changed expanded performance selection"
                )
            full_sources = {
                (item.username, item.month, item.bundle_id): item
                for item in candidate_plan.sources
            }
            if set(full_sources) != set(source_plans) or any(
                full_sources[key]._unchecked_mapping()
                != source_plans[key]._unchecked_mapping()
                for key in source_plans
            ):
                raise ExpandedCohortError(
                    "cohort routing differs from independent source replay"
                )
            source_plans = full_sources
            runtime_manifest = candidate_manifest
            performance_plan = candidate_plan

    routing_status = (
        "source_routing_blocked"
        if blocked_source_ids
        else (
            "cross_source_routing_blocked"
            if cross_source_blocked
            else "cohort_routing_ready"
        )
    )
    rows: list[ExpandedCohortPlayerReadiness] = []
    for source_player in contract.players:
        ready_sources = tuple(
            source
            for source in source_player.sources
            if source._unchecked_source_id not in blocked_source_ids
        )
        blocked_sources = tuple(
            source
            for source in source_player.sources
            if source._unchecked_source_id in blocked_source_ids
        )
        plans = tuple(
            source_plans[
                (source_player.username, source.month, source.source.bundle_id)
            ]
            for source in ready_sources
        )
        selected_rows = tuple(
            game_id
            for source in plans
            for window in source.windows
            for game_id in window.selected_game_ids
        )
        pending_rows = tuple(
            game_id
            for source in plans
            for window in source.windows
            for game_id in window.pending_game_ids
        )
        if len(selected_rows) != len(set(selected_rows)) or len(pending_rows) != len(
            set(pending_rows)
        ):
            cross_source_blocked = True
        selected = tuple(sorted(set(selected_rows)))
        pending = tuple(sorted(set(pending_rows)))
        complete = tuple(sorted(set(selected) - set(pending)))
        run_ids: tuple[str, ...] = ()
        player_manifest: CohortManifest | None = None
        player: CohortPlayer | None = None
        if ready_sources and len(selected_rows) == len(set(selected_rows)):
            player_manifest = _selected_runtime_manifest(
                contract,
                selected={source_player.username: ready_sources},
                max_total_positions=max(
                    2,
                    sum(
                        window.requested_positions
                        for source in plans
                        for window in source.windows
                    ),
                ),
                # Historical provenance may retain retries/revisions beyond
                # the newly derived execution-window count. Audit it under the
                # hard contract ceiling; never widen the execution manifest.
                max_runs_per_player=MAX_COHORT_RUNS_PER_PLAYER,
                purpose=f"player-readiness-{source_player.username}",
            )
            player = player_manifest.players[0]
            player_versions = {}
            for source in plans:
                namespace = source.route.run_namespace
                if namespace == PERFORMANCE_RUN_V1_NAMESPACE:
                    version = 1
                elif namespace == PERFORMANCE_RUN_V2_NAMESPACE:
                    version = 2
                else:
                    raise ExpandedCohortError(
                        "expanded performance run namespace is unsupported"
                    )
                player_versions[source.bundle_id] = version
            provenance_blocked = False
            try:
                run_ids = _provenance_run_ids(
                    player_manifest,
                    player,
                    expected_run_versions=player_versions,
                )
            except CohortError:
                provenance_blocked = True
        else:
            provenance_blocked = bool(complete)
        runs = ()
        if run_ids and not provenance_blocked:
            assert player is not None
            try:
                runs = read_persisted_performance_runs(
                    player.store_path,
                    run_ids=run_ids,
                    bounds=PerformanceReplayBounds(
                        max_games=max(1, len(complete)),
                        max_positions=MAX_REPLAY_POSITIONS,
                        max_transitions=MAX_REPLAY_TRANSITIONS,
                    ),
                )
            except (DomainValidationError, OSError, TypeError, ValueError):
                provenance_blocked = True
                runs = ()
            replayed_ids = {
                analysis.game.source_game_id
                for run in runs
                for analysis in run.games
            }
            if not provenance_blocked and replayed_ids != set(complete):
                provenance_blocked = True
                runs = ()
        elif complete:
            provenance_blocked = True
        run_game_ids = {
            run.run_id: tuple(
                analysis.game.source_game_id for analysis in run.games
            )
            for run in runs
        }
        if not provenance_blocked and (
            set(run_game_ids) != set(run_ids)
            or sum(len(game_ids) for game_ids in run_game_ids.values())
            != len(complete)
        ):
            provenance_blocked = True
            runs = ()
            run_game_ids = {}
        if (
            not provenance_blocked
            and player_manifest is not None
            and player is not None
        ):
            move_by_run, classification_by_run = _derived_row_game_ids_by_run(
                player_manifest,
                player,
                run_ids,
                maximum=max(1, len(complete)),
            )
        else:
            move_by_run, classification_by_run = {}, {}
        moves = tuple(
            sorted({game_id for values in move_by_run.values() for game_id in values})
        )
        classifications = tuple(
            sorted(
                {
                    game_id
                    for values in classification_by_run.values()
                    for game_id in values
                }
            )
        )
        deferred = complete if provenance_blocked else ()
        auditable_complete = tuple(sorted(set(complete) - set(deferred)))
        if not set(moves) <= set(auditable_complete) or not set(
            classifications
        ) <= set(auditable_complete):
            raise ExpandedCohortError(
                "expanded derived coverage is outside completed performance"
            )
        fully_derived_run_ids = (
            ()
            if provenance_blocked
            else tuple(
                run_id
                for run_id in run_ids
                if set(run_game_ids[run_id])
                <= set(move_by_run[run_id]) & set(classification_by_run[run_id])
            )
        )
        expected_validated = tuple(
            sorted(
                {
                    game_id
                    for run_id in fully_derived_run_ids
                    for game_id in run_game_ids[run_id]
                }
            )
        )
        validated_derived: tuple[str, ...] = ()
        if fully_derived_run_ids:
            assert player_manifest is not None and player is not None
            try:
                report = build_descriptive_report(
                    player.store_path,
                    source_run_ids=fully_derived_run_ids,
                    tracked_username=player.username,
                    vocabulary_id=player_manifest.analysis.move_vocabulary_id,
                    opening_corpus_id=player_manifest.analysis.opening_corpus_id,
                    bounds=DescriptiveAnalysisBounds(
                        max_runs=len(fully_derived_run_ids),
                        max_games=max(
                            len(expected_validated),
                            player_manifest.analysis.minimum_group_games,
                        ),
                        max_moves=MAX_DESCRIPTIVE_MOVES,
                        max_positions=MAX_DESCRIPTIVE_POSITIONS,
                        max_opening_rows=MAX_DESCRIPTIVE_OPENING_ROWS,
                        max_groups=MAX_DESCRIPTIVE_GROUPS,
                        minimum_group_games=(
                            player_manifest.analysis.minimum_group_games
                        ),
                        minimum_group_moves=(
                            player_manifest.analysis.minimum_group_moves
                        ),
                    ),
                )
            except DescriptiveAnalysisError as exc:
                raise ExpandedCohortError(
                    "expanded derived rows failed complete typed replay"
                ) from exc
            validated_derived = tuple(
                sorted(item.source_game_id for item in report.lineage)
            )
            if (
                report.source_run_ids != fully_derived_run_ids
                or validated_derived != expected_validated
            ):
                raise ExpandedCohortError(
                    "expanded derived report differs from persisted run coverage"
                )
        move_missing = tuple(sorted(set(auditable_complete) - set(moves)))
        classification_missing = tuple(
            sorted(set(auditable_complete) - set(classifications))
        )
        blockers = []
        if blocked_sources:
            blockers.append("source_performance_routing_blocked")
        if cross_source_blocked:
            blockers.append("cross_source_performance_routing_blocked")
        if provenance_blocked:
            blockers.append("performance_provenance_ambiguous_or_incomplete")
        if pending:
            blockers.append("performance_engine_execution_not_authorized")
        if move_missing or classification_missing:
            blockers.append("move_classification_derivation_not_authorized")
        if (
            blocked_sources
            or cross_source_blocked
            or provenance_blocked
            or pending
            or move_missing
            or classification_missing
            or set(validated_derived) != set(complete)
        ):
            blockers.append("expanded_candidate_inventory_rebuild_pending")
        status = (
            "source_routing_blocked"
            if blocked_sources or cross_source_blocked
            else (
                "performance_provenance_blocked"
                if provenance_blocked
                else (
                    "performance_pending"
                    if pending
                    else (
                        "derived_pending"
                        if move_missing
                        or classification_missing
                        or set(validated_derived) != set(auditable_complete)
                        else "analysis_evidence_complete"
                    )
                )
            )
        )
        rows.append(
            ExpandedCohortPlayerReadiness(
                username=source_player.username,
                source_count=len(source_player.sources),
                declared_source_entries=sum(
                    source.source.game_count for source in source_player.sources
                ),
                routing_blocked_source_entries=sum(
                    source.source.game_count for source in blocked_sources
                ),
                routing_ready_source_ids=tuple(
                    sorted(source._unchecked_source_id for source in ready_sources)
                ),
                routing_blocked_source_ids=tuple(
                    sorted(source._unchecked_source_id for source in blocked_sources)
                ),
                admitted_source_games=sum(
                    source.admitted_standard_game_count for source in plans
                ),
                excluded_source_games=sum(source.excluded_game_count for source in plans),
                selected_game_ids=selected,
                performance_complete_game_ids=complete,
                performance_pending_game_ids=pending,
                move_row_game_ids=moves,
                classification_row_game_ids=classifications,
                validated_derived_game_ids=validated_derived,
                derived_audit_deferred_game_ids=deferred,
                move_missing_after_performance_game_ids=move_missing,
                classification_missing_after_performance_game_ids=(
                    classification_missing
                ),
                run_ids=run_ids,
                status=status,
                blockers=tuple(sorted(blockers)),
            )
        )
    readiness = ExpandedCohortAnalysisReadiness(
        source_contract=source_contract,
        runtime_manifest=runtime_manifest,
        performance_plan=performance_plan,
        routing_status=routing_status,
        players=tuple(rows),
    )
    raw = (canonical_json(readiness._content_mapping()) + "\n").encode("utf-8")
    if len(raw) > contract.bounds.max_artifact_bytes:
        raise ExpandedCohortError("expanded readiness exceeds its byte bound")
    return readiness


def validate_expanded_cohort_analysis_readiness(
    value: ExpandedCohortAnalysisReadiness,
) -> ExpandedCohortAnalysisReadiness:
    if not isinstance(value, ExpandedCohortAnalysisReadiness):
        raise ExpandedCohortError("expanded readiness must be typed")
    try:
        value.__post_init__()
        rebuilt = build_expanded_cohort_analysis_readiness(value.source_contract)
    except ExpandedCohortError:
        raise
    except (AttributeError, TypeError, ValueError, DomainValidationError) as exc:
        raise ExpandedCohortError("expanded readiness replay failed") from exc
    if rebuilt._content_mapping() != value._content_mapping():
        raise ExpandedCohortError(
            "expanded readiness differs from complete source replay"
        )
    return rebuilt


def render_expanded_cohort_analysis_readiness_bytes(
    value: ExpandedCohortAnalysisReadiness,
) -> bytes:
    witness = validate_expanded_cohort_analysis_readiness(value)
    mapping = witness._unchecked_public_mapping()
    raw = (canonical_json(mapping) + "\n").encode("utf-8")
    if len(raw) > witness.source_contract.bounds.max_artifact_bytes:
        raise ExpandedCohortError("expanded readiness exceeds its byte bound")
    return raw


def _reject_constant(value: str) -> object:
    raise ExpandedCohortError(f"non-finite expanded JSON value: {value}")


def _parse_int(value: str) -> int:
    if len(value.lstrip("-")) > 64:
        raise ExpandedCohortError("expanded JSON integer is oversized")
    return int(value)


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ExpandedCohortError("expanded JSON repeats an object key")
        result[key] = value
    return result


def _validate_json_tree(
    value: object,
    *,
    depth: int = 0,
    counter: list[int] | None = None,
) -> None:
    if counter is None:
        counter = [0]
    if depth > MAX_EXPANDED_JSON_DEPTH:
        raise ExpandedCohortError("expanded JSON exceeds its depth bound")
    counter[0] += 1
    if counter[0] > MAX_EXPANDED_JSON_ITEMS:
        raise ExpandedCohortError("expanded JSON exceeds its collection bound")
    if value is None or type(value) is bool or type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ExpandedCohortError("expanded JSON contains a non-finite value")
        return
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_EXPANDED_TEXT_BYTES:
            raise ExpandedCohortError("expanded JSON text exceeds its bound")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_tree(item, depth=depth + 1, counter=counter)
        return
    if type(value) is dict:
        for key, item in value.items():
            if not isinstance(key, str) or len(key.encode("utf-8")) > 256:
                raise ExpandedCohortError("expanded JSON key is invalid")
            _validate_json_tree(item, depth=depth + 1, counter=counter)
        return
    raise ExpandedCohortError("expanded JSON contains an unsupported value")


def _preflight_exact_bytes(
    raw: bytes,
    *,
    maximum: int,
) -> None:
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= maximum:
        raise ExpandedCohortError("expanded artifact bytes exceed bounds")
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        raise ExpandedCohortError("expanded artifact requires one trailing LF")
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
        )
    except ExpandedCohortError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ExpandedCohortError("expanded artifact is not strict JSON") from exc
    _validate_json_tree(parsed)


def validate_expanded_cohort_source_contract_bytes(
    raw: bytes,
    *,
    replayed: ExpandedCohortSourceContract,
) -> ExpandedCohortSourceContract:
    if not isinstance(replayed, ExpandedCohortSourceContract) or not isinstance(
        replayed.bounds, ExpandedCohortBounds
    ):
        raise ExpandedCohortError("expanded source replay must be typed")
    try:
        replayed.bounds.__post_init__()
        maximum = replayed.bounds.max_artifact_bytes
    except (AttributeError, TypeError, ValueError, DomainValidationError) as exc:
        raise ExpandedCohortError("expanded source replay bounds are invalid") from exc
    _preflight_exact_bytes(raw, maximum=maximum)
    witness = validate_expanded_cohort_source_contract(replayed)
    expected = (
        canonical_json(witness._unchecked_public_mapping()) + "\n"
    ).encode("utf-8")
    if raw != expected:
        raise ExpandedCohortError("expanded artifact bytes differ from source replay")
    return witness


def validate_expanded_cohort_analysis_readiness_bytes(
    raw: bytes,
    *,
    replayed: ExpandedCohortAnalysisReadiness,
) -> ExpandedCohortAnalysisReadiness:
    if not isinstance(replayed, ExpandedCohortAnalysisReadiness) or not isinstance(
        replayed.source_contract, ExpandedCohortSourceContract
    ):
        raise ExpandedCohortError("expanded readiness replay must be typed")
    try:
        bounds = replayed.source_contract.bounds
        bounds.__post_init__()
        maximum = bounds.max_artifact_bytes
    except (AttributeError, TypeError, ValueError, DomainValidationError) as exc:
        raise ExpandedCohortError("expanded readiness replay bounds are invalid") from exc
    _preflight_exact_bytes(raw, maximum=maximum)
    witness = validate_expanded_cohort_analysis_readiness(replayed)
    expected = (
        canonical_json(witness._unchecked_public_mapping()) + "\n"
    ).encode("utf-8")
    if raw != expected:
        raise ExpandedCohortError("expanded artifact bytes differ from source replay")
    return witness


__all__ = [
    "EXPANDED_COHORT_ANALYSIS_READINESS_VERSION",
    "EXPANDED_COHORT_SOURCE_ARTIFACT_VERSION",
    "EXPANDED_COHORT_SOURCE_CONTRACT_VERSION",
    "ExpandedCohortAnalysisReadiness",
    "ExpandedCohortBounds",
    "ExpandedCohortError",
    "ExpandedCohortPlayer",
    "ExpandedCohortPlayerReadiness",
    "ExpandedCohortSource",
    "ExpandedCohortSourceContract",
    "build_expanded_cohort_analysis_readiness",
    "build_expanded_cohort_source_contract",
    "render_expanded_cohort_analysis_readiness_bytes",
    "render_expanded_cohort_source_contract_bytes",
    "validate_expanded_cohort_analysis_readiness",
    "validate_expanded_cohort_analysis_readiness_bytes",
    "validate_expanded_cohort_source_contract",
    "validate_expanded_cohort_source_contract_bytes",
]
