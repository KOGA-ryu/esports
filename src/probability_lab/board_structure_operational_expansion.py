"""Outcome-blind operational-history expansion planning for BoardStructure.

Historical operational deficits are immutable: evidence acquired now cannot
have been available before an already-played target.  This module preserves
those deficits, excludes exact frozen player-months, and ranks counterpart
player-month opportunities that could establish baselines for future targets
after exact retrieval and analysis.  It performs no acquisition or fitting.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from probability_lab import board_structure_chunk_exposure_v2 as board_chunk
from probability_lab import board_structure_prefit_readiness as prefit
from probability_lab import board_structure_prior_history as prior_history
from probability_lab import board_structure_split_readiness as split_readiness
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptivePlayerGameVectorV1,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.cohort_source_universe_v2 import CohortSourceChunkPlanV2
from probability_lab.domain import DomainValidationError, utc_text


OPERATIONAL_EXPANSION_POLICY_VERSION = (
    "chess-board-structure-operational-expansion-policy-v1"
)
OPERATIONAL_EXPANSION_PLAN_VERSION = (
    "chess-board-structure-operational-expansion-plan-v1"
)
OPERATIONAL_EXPANSION_DISPLAY_SCHEMA = (
    "chess-board-structure-operational-expansion-display-v1"
)


class BoardStructureOperationalExpansionError(DomainValidationError):
    """The source context, operational deficits, or expansion plan is invalid."""


def _exact_int(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BoardStructureOperationalExpansionError(f"{label} is invalid")
    return value


def _exact_text(value: object, label: str) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > 1024:
        raise BoardStructureOperationalExpansionError(f"{label} is invalid")
    return value


def _canonical_texts(
    values: object,
    label: str,
    *,
    maximum: int = 10_000,
) -> tuple[str, ...]:
    if type(values) is not tuple or len(values) > maximum:
        raise BoardStructureOperationalExpansionError(f"{label} is invalid")
    normalized = tuple(_exact_text(item, label) for item in values)
    if normalized != tuple(sorted(set(normalized))):
        raise BoardStructureOperationalExpansionError(f"{label} is not canonical")
    return normalized


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalExpansionPolicy:
    maximum_ranked_player_month_units: int = 512
    maximum_selected_player_month_units: int = 32
    required_history_window_size: int = 10
    objective: str = (
        "future-operational-baseline-deficit-opportunity-coverage-v1"
    )
    proposed_month_rule: str = "evaluation-event-calendar-month-v1"
    future_target_clock_rule: str = (
        "strictly-after-exact-bundle-retrieval-and-analysis-completion-v1"
    )
    contract_version: str = OPERATIONAL_EXPANSION_POLICY_VERSION

    def __post_init__(self) -> None:
        _exact_int(
            self.maximum_ranked_player_month_units,
            "maximum ranked units",
            1,
            10_000,
        )
        _exact_int(
            self.maximum_selected_player_month_units,
            "maximum selected units",
            1,
            1_000,
        )
        if (
            self.maximum_selected_player_month_units
            > self.maximum_ranked_player_month_units
        ):
            raise BoardStructureOperationalExpansionError(
                "selected-unit cap exceeds ranked-unit cap"
            )
        _exact_int(
            self.required_history_window_size,
            "required history window",
            1,
            10_000,
        )
        if self.required_history_window_size != 10:
            raise BoardStructureOperationalExpansionError(
                "operational expansion requires the frozen 10-game window"
            )
        for value, expected, label in (
            (
                self.objective,
                "future-operational-baseline-deficit-opportunity-coverage-v1",
                "expansion objective",
            ),
            (
                self.proposed_month_rule,
                "evaluation-event-calendar-month-v1",
                "proposed month rule",
            ),
            (
                self.future_target_clock_rule,
                "strictly-after-exact-bundle-retrieval-and-analysis-completion-v1",
                "future target clock rule",
            ),
            (
                self.contract_version,
                OPERATIONAL_EXPANSION_POLICY_VERSION,
                "expansion policy version",
            ),
        ):
            if type(value) is not str or value != expected:
                raise BoardStructureOperationalExpansionError(
                    f"{label} is unsupported"
                )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "future_target_clock_rule": self.future_target_clock_rule,
            "historical_operational_repair_rule": "impossible-posthoc-v1",
            "maximum_ranked_player_month_units": (
                self.maximum_ranked_player_month_units
            ),
            "maximum_selected_player_month_units": (
                self.maximum_selected_player_month_units
            ),
            "objective": self.objective,
            "proposed_month_rule": self.proposed_month_rule,
            "required_history_window_size": self.required_history_window_size,
            "selection_tie_break": (
                "not-seen-then-no-history-then-incomplete-then-games-pairs-time-player-month-v1"
            ),
        }

    @property
    def policy_id(self) -> str:
        self.__post_init__()
        return semantic_id(self.contract_version, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {"policy_id": self.policy_id, **content}


DEFAULT_OPERATIONAL_EXPANSION_POLICY = BoardStructureOperationalExpansionPolicy()


@dataclass(frozen=True, slots=True)
class OperationalSourceGameSupport:
    source_game_id: str
    lineage_receipt_ids: tuple[str, ...]
    supporting_bundle_receipt_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _exact_text(self.source_game_id, "support source game ID")
        if not _canonical_texts(
            self.lineage_receipt_ids, "support lineage IDs"
        ) or not _canonical_texts(
            self.supporting_bundle_receipt_ids, "support bundle IDs"
        ):
            raise BoardStructureOperationalExpansionError(
                "source-game support must be nonempty"
            )


@dataclass(frozen=True, slots=True)
class FrozenOperationalPlayerMonth:
    player_id: str
    month: str
    bundle_receipt_ids: tuple[str, ...]
    lineage_receipt_ids: tuple[str, ...]
    source_game_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _exact_text(self.player_id, "frozen player ID")
        _exact_text(self.month, "frozen month")
        if len(self.month) != 7 or self.month[4] != "-":
            raise BoardStructureOperationalExpansionError("frozen month is malformed")
        if not _canonical_texts(
            self.bundle_receipt_ids, "frozen bundle IDs"
        ) or not _canonical_texts(
            self.lineage_receipt_ids, "frozen lineage IDs"
        ) or not _canonical_texts(self.source_game_ids, "frozen source-game IDs"):
            raise BoardStructureOperationalExpansionError(
                "frozen player-month support must be nonempty"
            )


@dataclass(frozen=True, slots=True)
class OperationalExpansionSourceContext:
    source_plan_v2_id: str
    target_game_supports: tuple[OperationalSourceGameSupport, ...]
    frozen_player_months: tuple[FrozenOperationalPlayerMonth, ...]
    resolved_quarantine_group_count: int

    def __post_init__(self) -> None:
        _exact_text(self.source_plan_v2_id, "source plan V2 ID")
        if type(self.target_game_supports) is not tuple or not self.target_game_supports:
            raise BoardStructureOperationalExpansionError(
                "source context requires target-game support"
            )
        for item in self.target_game_supports:
            if type(item) is not OperationalSourceGameSupport:
                raise BoardStructureOperationalExpansionError(
                    "source context game support type is invalid"
                )
            item.__post_init__()
        if tuple(item.source_game_id for item in self.target_game_supports) != tuple(
            sorted({item.source_game_id for item in self.target_game_supports})
        ):
            raise BoardStructureOperationalExpansionError(
                "source context target-game supports are not canonical"
            )
        if type(self.frozen_player_months) is not tuple:
            raise BoardStructureOperationalExpansionError(
                "source context frozen months are invalid"
            )
        for item in self.frozen_player_months:
            if type(item) is not FrozenOperationalPlayerMonth:
                raise BoardStructureOperationalExpansionError(
                    "source context frozen month type is invalid"
                )
            item.__post_init__()
        frozen_keys = tuple(
            (item.player_id, item.month) for item in self.frozen_player_months
        )
        if frozen_keys != tuple(sorted(set(frozen_keys))):
            raise BoardStructureOperationalExpansionError(
                "source context frozen months are not canonical"
            )
        _exact_int(
            self.resolved_quarantine_group_count,
            "resolved quarantine group count",
            0,
            20_000,
        )


@dataclass(frozen=True, slots=True)
class HistoricalOperationalDeficitAudit:
    evaluation_source_game_ids: tuple[str, ...]
    evaluation_structural_player_game_ids: tuple[str, ...]
    player_not_seen_structural_player_game_ids: tuple[str, ...]
    not_both_players_seen_source_game_ids: tuple[str, ...]
    no_operational_history_structural_player_game_ids: tuple[str, ...]
    incomplete_operational_window_structural_player_game_ids: tuple[str, ...]

    def to_mapping(self) -> dict[str, object]:
        return {
            "not_both_players_seen_game_count": len(
                self.not_both_players_seen_source_game_ids
            ),
            "not_both_players_seen_source_game_ids": list(
                self.not_both_players_seen_source_game_ids
            ),
            "evaluation_game_count": len(self.evaluation_source_game_ids),
            "evaluation_player_game_count": len(
                self.evaluation_structural_player_game_ids
            ),
            "evaluation_source_game_ids": list(self.evaluation_source_game_ids),
            "evaluation_structural_player_game_ids": list(
                self.evaluation_structural_player_game_ids
            ),
            "historical_operational_repairs_possible": 0,
            "incomplete_operational_window_player_game_count": len(
                self.incomplete_operational_window_structural_player_game_ids
            ),
            "incomplete_operational_window_structural_player_game_ids": list(
                self.incomplete_operational_window_structural_player_game_ids
            ),
            "no_operational_history_player_game_count": len(
                self.no_operational_history_structural_player_game_ids
            ),
            "no_operational_history_structural_player_game_ids": list(
                self.no_operational_history_structural_player_game_ids
            ),
            "player_not_seen_player_game_count": len(
                self.player_not_seen_structural_player_game_ids
            ),
            "player_not_seen_structural_player_game_ids": list(
                self.player_not_seen_structural_player_game_ids
            ),
        }


@dataclass(frozen=True, slots=True)
class FrozenOperationalBaselineAudit:
    player_id: str
    month: str
    bundle_receipt_ids: tuple[str, ...]
    deficit_structural_player_game_ids: tuple[str, ...]
    known_overlap_source_game_ids: tuple[str, ...]
    status: str = "already-frozen-future-baseline-no-reacquisition-planned"

    def to_mapping(self) -> dict[str, object]:
        return {
            "bundle_receipt_ids": list(self.bundle_receipt_ids),
            "deficit_structural_player_game_ids": list(
                self.deficit_structural_player_game_ids
            ),
            "historical_operational_repairs": 0,
            "known_overlap_source_game_ids": list(
                self.known_overlap_source_game_ids
            ),
            "month": self.month,
            "player_id": self.player_id,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class OperationalExpansionUnit:
    rank: int
    player_id: str
    month: str
    selection_status: str
    target_structural_player_game_ids: tuple[str, ...]
    known_overlap_source_game_ids: tuple[str, ...]
    known_opponent_ids: tuple[str, ...]
    known_unordered_pair_ids: tuple[str, ...]
    supporting_lineage_receipt_ids: tuple[str, ...]
    supporting_bundle_receipt_ids: tuple[str, ...]
    player_not_seen_target_count: int
    no_operational_history_target_count: int
    incomplete_operational_window_target_count: int
    earliest_target_event_start_utc: datetime

    @property
    def unit_id(self) -> str:
        return semantic_id(
            "chess-board-structure-operational-expansion-unit-v1",
            self._content_mapping(),
        )

    def _content_mapping(self) -> dict[str, object]:
        return {
            "earliest_target_event_start_utc": utc_text(
                self.earliest_target_event_start_utc
            ),
            "future_target_clock_requirement": (
                "strictly-after-exact-bundle-retrieval-and-analysis-completion-v1"
            ),
            "historical_operational_repairs": 0,
            "incomplete_operational_window_target_count": (
                self.incomplete_operational_window_target_count
            ),
            "known_opponent_ids": list(self.known_opponent_ids),
            "known_overlap_source_game_ids": list(self.known_overlap_source_game_ids),
            "known_unordered_pair_ids": list(self.known_unordered_pair_ids),
            "month": self.month,
            "no_operational_history_target_count": (
                self.no_operational_history_target_count
            ),
            "player_id": self.player_id,
            "player_not_seen_target_count": self.player_not_seen_target_count,
            "projected_archive_yield": "unknown-not-estimated",
            "rank": self.rank,
            "selection_status": self.selection_status,
            "source_revision_status": "exact-bundle-selection-required",
            "supporting_bundle_receipt_ids": list(
                self.supporting_bundle_receipt_ids
            ),
            "supporting_lineage_receipt_ids": list(
                self.supporting_lineage_receipt_ids
            ),
            "target_structural_player_game_ids": list(
                self.target_structural_player_game_ids
            ),
        }

    def to_mapping(self) -> dict[str, object]:
        return {"unit_id": self.unit_id, **self._content_mapping()}


@dataclass(frozen=True, slots=True)
class OperationalExpansionCoverage:
    evaluation_game_count: int
    evaluation_player_game_count: int
    deficit_player_count: int
    frozen_deficit_player_month_count: int
    candidate_player_month_count: int
    selected_player_month_count: int
    selected_deficit_player_game_opportunity_count: int
    selected_known_overlap_game_opportunity_count: int
    historical_operational_repair_count: int
    resolved_quarantine_group_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "candidate_player_month_count": self.candidate_player_month_count,
            "deficit_player_count": self.deficit_player_count,
            "evaluation_game_count": self.evaluation_game_count,
            "evaluation_player_game_count": self.evaluation_player_game_count,
            "frozen_deficit_player_month_count": (
                self.frozen_deficit_player_month_count
            ),
            "historical_operational_repair_count": (
                self.historical_operational_repair_count
            ),
            "resolved_quarantine_group_count": self.resolved_quarantine_group_count,
            "selected_deficit_player_game_opportunity_count": (
                self.selected_deficit_player_game_opportunity_count
            ),
            "selected_known_overlap_game_opportunity_count": (
                self.selected_known_overlap_game_opportunity_count
            ),
            "selected_player_month_count": self.selected_player_month_count,
        }


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalExpansionPlan:
    policy: BoardStructureOperationalExpansionPolicy
    source_plan_v2_id: str
    prefit_policy_id: str
    prefit_structural_status: str
    prefit_failed_threshold_codes: tuple[str, ...]
    historical_deficits: HistoricalOperationalDeficitAudit
    frozen_baselines: tuple[FrozenOperationalBaselineAudit, ...]
    ranked_units: tuple[OperationalExpansionUnit, ...]
    coverage: OperationalExpansionCoverage

    def _content_mapping(self) -> dict[str, object]:
        return {
            "claim_boundary": {
                "acquisition_or_analysis_executed": False,
                "counterpart_archive_presence_confirmed": False,
                "effective_sample_size_or_model_gain_estimated": False,
                "future_operational_baseline_only": True,
                "historical_operational_repair_possible": False,
                "outcome_opening_rating_engine_or_feature_values_used": False,
                "plan_id_or_mapping_authenticates_source_replay": False,
                "projected_yield": "unknown-not-estimated",
                "real_person_or_fide_identity_inferred": False,
                "sealed_holdout_fit_probability_or_score": False,
                "source_plan_or_local_paths_embedded": False,
            },
            "coverage": self.coverage.to_mapping(),
            "display_schema": OPERATIONAL_EXPANSION_DISPLAY_SCHEMA,
            "frozen_baselines": [item.to_mapping() for item in self.frozen_baselines],
            "historical_deficits": self.historical_deficits.to_mapping(),
            "policy": self.policy.to_mapping(),
            "prefit_failed_threshold_codes": list(
                self.prefit_failed_threshold_codes
            ),
            "prefit_policy_id": self.prefit_policy_id,
            "prefit_structural_status": self.prefit_structural_status,
            "ranked_units": [item.to_mapping() for item in self.ranked_units],
            "source_plan_v2_id": self.source_plan_v2_id,
        }

    @property
    def plan_id(self) -> str:
        return semantic_id(OPERATIONAL_EXPANSION_PLAN_VERSION, self._content_mapping())

    def to_mapping(self) -> dict[str, object]:
        content = self._content_mapping()
        return {"plan_id": self.plan_id, **content}


@dataclass(frozen=True, slots=True)
class _Deficit:
    vector: BoardStructureDescriptivePlayerGameVectorV1
    player_seen: bool
    any_operational_history: bool
    complete_operational_window: bool
    support: OperationalSourceGameSupport


def _source_context_from_plan(
    plan: CohortSourceChunkPlanV2,
) -> OperationalExpansionSourceContext:
    plan.__post_init__()
    standard = plan.source_universe.chronological_standard_universe
    target_ids = {
        source_game_id
        for chunk in plan.chunks
        for source_game_id in chunk.standard_chunk_receipt.member_source_game_ids
    }
    game_by_id = {item.source_game_id: item for item in standard.games}
    supports = tuple(
        OperationalSourceGameSupport(
            source_game_id=source_game_id,
            lineage_receipt_ids=game_by_id[source_game_id].lineage_receipt_ids,
            supporting_bundle_receipt_ids=(
                game_by_id[source_game_id].supporting_bundle_receipt_ids
            ),
        )
        for source_game_id in sorted(target_ids)
    )
    lineages_by_bundle: dict[str, list[object]] = defaultdict(list)
    for lineage in standard.lineages:
        lineages_by_bundle[lineage.bundle_receipt_id].append(lineage)
    frozen_groups: dict[tuple[str, str], list[object]] = defaultdict(list)
    for bundle in standard.bundles:
        frozen_groups[
            (bundle.cohort_player_id, f"{bundle.year:04d}-{bundle.month:02d}")
        ].append(bundle)
    frozen = []
    for (player_id, month), bundles in sorted(frozen_groups.items()):
        rows = [
            lineage
            for bundle in bundles
            for lineage in lineages_by_bundle[bundle.bundle_receipt_id]
        ]
        frozen.append(
            FrozenOperationalPlayerMonth(
                player_id=player_id,
                month=month,
                bundle_receipt_ids=tuple(
                    sorted(bundle.bundle_receipt_id for bundle in bundles)
                ),
                lineage_receipt_ids=tuple(
                    sorted(lineage.lineage_receipt_id for lineage in rows)
                ),
                source_game_ids=tuple(
                    sorted({lineage.source_game_id for lineage in rows})
                ),
            )
        )
    return OperationalExpansionSourceContext(
        source_plan_v2_id=semantic_id(
            plan.contract_version,
            plan._unchecked_content_mapping(),
        ),
        target_game_supports=supports,
        frozen_player_months=tuple(frozen),
        resolved_quarantine_group_count=(
            plan.source_universe.coverage.resolved_quarantine_group_count
        ),
    )


def plan_board_structure_operational_expansion(
    vectors: Iterable[BoardStructureDescriptivePlayerGameVectorV1],
    *,
    source_context: OperationalExpansionSourceContext,
    prefit_readiness: prefit.BoardStructurePrefitReadiness,
    policy: BoardStructureOperationalExpansionPolicy = (
        DEFAULT_OPERATIONAL_EXPANSION_POLICY
    ),
) -> BoardStructureOperationalExpansionPlan:
    """Rank exact future-baseline player-month opportunities without I/O."""

    if type(policy) is not BoardStructureOperationalExpansionPolicy:
        raise BoardStructureOperationalExpansionError("expansion policy type is invalid")
    policy.__post_init__()
    if type(source_context) is not OperationalExpansionSourceContext:
        raise BoardStructureOperationalExpansionError("source context type is invalid")
    source_context.__post_init__()
    if type(prefit_readiness) is not prefit.BoardStructurePrefitReadiness:
        raise BoardStructureOperationalExpansionError("pre-fit readiness type is invalid")
    if (
        prefit_readiness.split_readiness.source_plan_v2_id
        != source_context.source_plan_v2_id
        or prefit_readiness.policy.required_history_window_size
        != policy.required_history_window_size
    ):
        raise BoardStructureOperationalExpansionError(
            "pre-fit readiness differs from the expansion source context"
        )
    try:
        ordered = prior_history._ordered_vectors(vectors)
    except prior_history.BoardStructurePriorHistoryError as exc:
        raise BoardStructureOperationalExpansionError(
            "expansion vectors are invalid"
        ) from exc
    split = prefit_readiness.split_readiness.split_diagnostic
    development_days = set(split.development_utc_days)
    evaluation_days = set(split.evaluation_utc_days)
    development = tuple(item for item in ordered if item.utc_day in development_days)
    evaluation = tuple(item for item in ordered if item.utc_day in evaluation_days)
    if (
        len(evaluation) != split.evaluation_population.player_game_count
        or not development
        or not evaluation
    ):
        raise BoardStructureOperationalExpansionError(
            "expansion vectors differ from the pre-fit split"
        )
    support_by_game = {
        item.source_game_id: item for item in source_context.target_game_supports
    }
    evaluation_game_ids = {item.source_game_id for item in evaluation}
    if not evaluation_game_ids <= set(support_by_game):
        raise BoardStructureOperationalExpansionError(
            "evaluation target lacks retained source support"
        )
    development_by_player: dict[
        str, list[BoardStructureDescriptivePlayerGameVectorV1]
    ] = defaultdict(list)
    for item in development:
        development_by_player[item.player_id].append(item)
    deficits: list[_Deficit] = []
    for target in evaluation:
        player_rows = development_by_player[target.player_id]
        eligible = tuple(
            item
            for item in player_rows
            if item.normalized_control_id == target.normalized_control_id
            and item.event_start_utc < target.event_start_utc
            and item.source_available_at_utc < target.event_start_utc
        )
        deficits.append(
            _Deficit(
                vector=target,
                player_seen=bool(player_rows),
                any_operational_history=bool(eligible),
                complete_operational_window=(
                    len(eligible) >= policy.required_history_window_size
                ),
                support=support_by_game[target.source_game_id],
            )
        )
    deficit_rows = tuple(
        item
        for item in deficits
        if not item.player_seen
        or not item.any_operational_history
        or not item.complete_operational_window
    )
    by_game: dict[str, list[_Deficit]] = defaultdict(list)
    for item in deficits:
        by_game[item.vector.source_game_id].append(item)
    not_both_seen_games = tuple(
        sorted(
            source_game_id
            for source_game_id, rows in by_game.items()
            if len(rows) != 2 or not all(item.player_seen for item in rows)
        )
    )
    historical = HistoricalOperationalDeficitAudit(
        evaluation_source_game_ids=tuple(sorted(evaluation_game_ids)),
        evaluation_structural_player_game_ids=tuple(
            sorted(item.vector.structural_player_game_id for item in deficits)
        ),
        player_not_seen_structural_player_game_ids=tuple(
            sorted(
                item.vector.structural_player_game_id
                for item in deficits
                if not item.player_seen
            )
        ),
        not_both_players_seen_source_game_ids=not_both_seen_games,
        no_operational_history_structural_player_game_ids=tuple(
            sorted(
                item.vector.structural_player_game_id
                for item in deficits
                if not item.any_operational_history
            )
        ),
        incomplete_operational_window_structural_player_game_ids=tuple(
            sorted(
                item.vector.structural_player_game_id
                for item in deficits
                if not item.complete_operational_window
            )
        ),
    )
    frozen_by_key = {
        (item.player_id, item.month): item
        for item in source_context.frozen_player_months
    }
    rows_by_unit: dict[tuple[str, str], list[_Deficit]] = defaultdict(list)
    for item in deficit_rows:
        month = item.vector.event_start_utc.strftime("%Y-%m")
        rows_by_unit[(item.vector.player_id, month)].append(item)
    frozen_audits = []
    candidates: list[tuple[tuple[object, ...], tuple[str, str], list[_Deficit]]] = []
    for key, rows in sorted(rows_by_unit.items()):
        player_id, month = key
        game_ids = {item.vector.source_game_id for item in rows}
        structural_ids = {
            item.vector.structural_player_game_id for item in rows
        }
        frozen = frozen_by_key.get(key)
        if frozen is not None:
            frozen_audits.append(
                FrozenOperationalBaselineAudit(
                    player_id=player_id,
                    month=month,
                    bundle_receipt_ids=frozen.bundle_receipt_ids,
                    deficit_structural_player_game_ids=tuple(sorted(structural_ids)),
                    known_overlap_source_game_ids=tuple(sorted(game_ids)),
                )
            )
            continue
        not_seen = sum(not item.player_seen for item in rows)
        no_history = sum(not item.any_operational_history for item in rows)
        incomplete = sum(not item.complete_operational_window for item in rows)
        pairs = {item.vector.unordered_pair_id for item in rows}
        earliest = min(item.vector.event_start_utc for item in rows)
        rank_key: tuple[object, ...] = (
            -not_seen,
            -no_history,
            -incomplete,
            -len(game_ids),
            -len(pairs),
            earliest,
            player_id,
            month,
        )
        candidates.append((rank_key, key, rows))
    candidates.sort(key=lambda item: item[0])
    if len(candidates) > policy.maximum_ranked_player_month_units:
        raise BoardStructureOperationalExpansionError(
            "candidate player-month units exceed the policy bound"
        )
    units = []
    for index, (_, (player_id, month), rows) in enumerate(candidates, start=1):
        supports = {item.support.source_game_id: item.support for item in rows}
        units.append(
            OperationalExpansionUnit(
                rank=index,
                player_id=player_id,
                month=month,
                selection_status=(
                    "selected"
                    if index <= policy.maximum_selected_player_month_units
                    else "not-selected-cap"
                ),
                target_structural_player_game_ids=tuple(
                    sorted({item.vector.structural_player_game_id for item in rows})
                ),
                known_overlap_source_game_ids=tuple(sorted(supports)),
                known_opponent_ids=tuple(
                    sorted({item.vector.opponent_id for item in rows})
                ),
                known_unordered_pair_ids=tuple(
                    sorted({item.vector.unordered_pair_id for item in rows})
                ),
                supporting_lineage_receipt_ids=tuple(
                    sorted(
                        {
                            lineage_id
                            for support in supports.values()
                            for lineage_id in support.lineage_receipt_ids
                        }
                    )
                ),
                supporting_bundle_receipt_ids=tuple(
                    sorted(
                        {
                            bundle_id
                            for support in supports.values()
                            for bundle_id in support.supporting_bundle_receipt_ids
                        }
                    )
                ),
                player_not_seen_target_count=sum(
                    not item.player_seen for item in rows
                ),
                no_operational_history_target_count=sum(
                    not item.any_operational_history for item in rows
                ),
                incomplete_operational_window_target_count=sum(
                    not item.complete_operational_window for item in rows
                ),
                earliest_target_event_start_utc=min(
                    item.vector.event_start_utc for item in rows
                ),
            )
        )
    selected = tuple(item for item in units if item.selection_status == "selected")
    selected_structural_ids = {
        structural_id
        for item in selected
        for structural_id in item.target_structural_player_game_ids
    }
    selected_game_ids = {
        source_game_id
        for item in selected
        for source_game_id in item.known_overlap_source_game_ids
    }
    coverage = OperationalExpansionCoverage(
        evaluation_game_count=len(evaluation_game_ids),
        evaluation_player_game_count=len(evaluation),
        deficit_player_count=len({item.vector.player_id for item in deficit_rows}),
        frozen_deficit_player_month_count=len(frozen_audits),
        candidate_player_month_count=len(units),
        selected_player_month_count=len(selected),
        selected_deficit_player_game_opportunity_count=len(selected_structural_ids),
        selected_known_overlap_game_opportunity_count=len(selected_game_ids),
        historical_operational_repair_count=0,
        resolved_quarantine_group_count=(
            source_context.resolved_quarantine_group_count
        ),
    )
    return BoardStructureOperationalExpansionPlan(
        policy=policy,
        source_plan_v2_id=source_context.source_plan_v2_id,
        prefit_policy_id=prefit_readiness.policy.policy_id,
        prefit_structural_status=prefit_readiness.structural_threshold_status,
        prefit_failed_threshold_codes=prefit_readiness.failed_threshold_codes,
        historical_deficits=historical,
        frozen_baselines=tuple(frozen_audits),
        ranked_units=tuple(units),
        coverage=coverage,
    )


def build_board_structure_operational_expansion_from_file(
    manifest_path: Path,
    *,
    source_plan: CohortSourceChunkPlanV2,
    policy: BoardStructureOperationalExpansionPolicy = (
        DEFAULT_OPERATIONAL_EXPANSION_POLICY
    ),
) -> BoardStructureOperationalExpansionPlan:
    """Replay once and build the in-memory future-baseline expansion plan."""

    if type(source_plan) is not CohortSourceChunkPlanV2:
        raise BoardStructureOperationalExpansionError(
            "source plan must be an exact V2 plan"
        )
    try:
        prepared = board_chunk._prepare_board_structure_chunk_replay_v2_from_file(
            manifest_path,
            source_plan=source_plan,
            policy=board_chunk.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY,
        )
        vectors = split_readiness._derive_descriptive_vectors_from_prepared(prepared)
        fresh_plan = prepared.source_plan
        source_context = _source_context_from_plan(fresh_plan)
        split_summary = split_readiness.analyze_board_structure_split_readiness(
            vectors,
            source_plan_v2_id=source_context.source_plan_v2_id,
            policy=prefit.DEFAULT_BOARD_STRUCTURE_PREFIT_SPLIT_POLICY,
        )
        readiness = prefit.evaluate_board_structure_prefit_readiness(
            split_summary,
            policy=prefit.DEFAULT_BOARD_STRUCTURE_PREFIT_POLICY,
        )
        return plan_board_structure_operational_expansion(
            vectors,
            source_context=source_context,
            prefit_readiness=readiness,
            policy=policy,
        )
    except BoardStructureOperationalExpansionError:
        raise
    except (AttributeError, DomainValidationError, KeyError, OSError, TypeError, ValueError) as exc:
        raise BoardStructureOperationalExpansionError(
            "BoardStructure operational expansion build failed"
        ) from exc


def render_board_structure_operational_expansion_for_display(
    value: BoardStructureOperationalExpansionPlan,
) -> str:
    if type(value) is not BoardStructureOperationalExpansionPlan:
        raise BoardStructureOperationalExpansionError(
            "operational expansion value is invalid"
        )
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BoardStructureOperationalExpansionError",
    "BoardStructureOperationalExpansionPlan",
    "BoardStructureOperationalExpansionPolicy",
    "DEFAULT_OPERATIONAL_EXPANSION_POLICY",
    "FrozenOperationalBaselineAudit",
    "FrozenOperationalPlayerMonth",
    "HistoricalOperationalDeficitAudit",
    "OPERATIONAL_EXPANSION_DISPLAY_SCHEMA",
    "OPERATIONAL_EXPANSION_PLAN_VERSION",
    "OPERATIONAL_EXPANSION_POLICY_VERSION",
    "OperationalExpansionCoverage",
    "OperationalExpansionSourceContext",
    "OperationalExpansionUnit",
    "OperationalSourceGameSupport",
    "build_board_structure_operational_expansion_from_file",
    "plan_board_structure_operational_expansion",
    "render_board_structure_operational_expansion_for_display",
]
