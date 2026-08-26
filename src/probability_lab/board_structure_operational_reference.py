"""Prospective BoardStructure reference history from completed acquisitions.

The acquisition plan deliberately cannot repair the operational clock of a
game that was already played.  This module replays completed player-month
stores, derives the existing engine-free BoardStructure measurements, and
builds a reference corpus that becomes usable only for targets strictly after
the complete derivation fence recorded on the result.

The result is an in-memory descriptive product.  It does not acquire data,
write an artifact, run an engine, fit a model, or relabel post-hoc evidence as
historically operational.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import stat
from typing import Callable, Iterable, Mapping, Sequence

from probability_lab import board_structure_exposure as board
from probability_lab import board_structure_operational_acquisition_runner as runner
from probability_lab import board_structure_player_statistics as player_statistics
from probability_lab import performance
from probability_lab.board_structure_descriptive_observations import (
    BoardStructureDescriptivePlayerGameVectorV1,
    DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1,
    project_board_structure_player_game_descriptive_v1,
)
from probability_lab.board_structure_operational_acquisition_handoff import (
    BoardStructureOperationalAcquisitionHandoff,
    BoardStructureOperationalAcquisitionUnit,
)
from probability_lab.canonical import canonical_json, semantic_id
from probability_lab.chesscom import CHESSCOM_CLASSIFIER_VERSION
from probability_lab.domain import DomainValidationError, require_utc, utc_text


BOARD_STRUCTURE_OPERATIONAL_REFERENCE_DISPLAY_SCHEMA = (
    "chess-board-structure-operational-reference-display-v1"
)
MAXIMUM_REFERENCE_GAMES = 10_000
MAXIMUM_REFERENCE_PLAYER_GAMES = 20_000
MAXIMUM_REFERENCE_PLIES = 1_000_000
REQUIRED_HISTORY_WINDOW_SIZE = 10


class BoardStructureOperationalReferenceError(DomainValidationError):
    """A completed acquisition store or prospective reference is invalid."""


def _ratio_ppm(numerator: int, denominator: int) -> int:
    if denominator <= 0 or not 0 <= numerator <= denominator:
        raise BoardStructureOperationalReferenceError("ratio inputs are invalid")
    return (numerator * 1_000_000 + denominator // 2) // denominator


def _digest_text_sequence(values: Iterable[str]) -> str:
    raw = canonical_json(list(values)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class OperationalReferenceUnitSummary:
    unit_sequence: int
    player_id: str
    month: str
    status: str
    bundle_id: str | None
    admitted_standard_game_count: int
    replayable_standard_game_count: int
    adapter_exclusion_count: int
    quarantined_source_game_count: int
    exact_3plus0_game_count: int
    population_exclusion_counts: tuple[tuple[str, int], ...]
    known_overlap_confirmed_source_game_ids: tuple[str, ...]
    known_overlap_missing_source_game_ids: tuple[str, ...]
    exact_3plus0_source_game_ids_sha256: str | None
    json_retrieved_at_utc: datetime | None
    pgn_retrieved_at_utc: datetime | None

    def to_mapping(self) -> dict[str, object]:
        return {
            "adapter_exclusion_count": self.adapter_exclusion_count,
            "admitted_standard_game_count": self.admitted_standard_game_count,
            "bundle_id": self.bundle_id,
            "exact_3plus0_game_count": self.exact_3plus0_game_count,
            "exact_3plus0_source_game_ids_sha256": (
                self.exact_3plus0_source_game_ids_sha256
            ),
            "historical_operational_repair_count": 0,
            "json_retrieved_at_utc": (
                None
                if self.json_retrieved_at_utc is None
                else utc_text(self.json_retrieved_at_utc)
            ),
            "known_overlap_confirmed_source_game_ids": list(
                self.known_overlap_confirmed_source_game_ids
            ),
            "known_overlap_missing_source_game_ids": list(
                self.known_overlap_missing_source_game_ids
            ),
            "month": self.month,
            "pgn_retrieved_at_utc": (
                None
                if self.pgn_retrieved_at_utc is None
                else utc_text(self.pgn_retrieved_at_utc)
            ),
            "player_id": self.player_id,
            "population_exclusion_counts": {
                key: value for key, value in self.population_exclusion_counts
            },
            "quarantined_source_game_count": self.quarantined_source_game_count,
            "replayable_standard_game_count": self.replayable_standard_game_count,
            "status": self.status,
            "unit_sequence": self.unit_sequence,
        }


@dataclass(frozen=True, slots=True)
class OperationalReferencePlayerCoverage:
    player_id: str
    planned_source_player: bool
    completed_source_player: bool
    game_count: int
    white_game_count: int
    black_game_count: int
    distinct_opponent_count: int
    distinct_utc_day_count: int
    maximum_same_opponent_game_count: int
    first_event_start_utc: datetime
    last_event_start_utc: datetime
    any_history_ready_for_future_target: bool
    complete_10_game_all_color_window: bool
    complete_10_game_white_window: bool
    complete_10_game_black_window: bool

    def to_mapping(self) -> dict[str, object]:
        return {
            "any_history_ready_for_future_target": (
                self.any_history_ready_for_future_target
            ),
            "black_game_count": self.black_game_count,
            "complete_10_game_all_color_window": (
                self.complete_10_game_all_color_window
            ),
            "complete_10_game_black_window": self.complete_10_game_black_window,
            "complete_10_game_white_window": self.complete_10_game_white_window,
            "completed_source_player": self.completed_source_player,
            "distinct_opponent_count": self.distinct_opponent_count,
            "distinct_utc_day_count": self.distinct_utc_day_count,
            "first_event_start_utc": utc_text(self.first_event_start_utc),
            "game_count": self.game_count,
            "last_event_start_utc": utc_text(self.last_event_start_utc),
            "maximum_same_opponent_game_count": (
                self.maximum_same_opponent_game_count
            ),
            "planned_source_player": self.planned_source_player,
            "player_id": self.player_id,
            "white_game_count": self.white_game_count,
        }


@dataclass(frozen=True, slots=True)
class OperationalReferenceCoverage:
    planned_unit_count: int
    completed_unit_count: int
    pending_unit_count: int
    admitted_standard_lineage_count: int
    replayable_standard_lineage_count: int
    adapter_exclusion_lineage_count: int
    quarantined_source_record_count: int
    population_excluded_lineage_count: int
    exact_3plus0_lineage_count: int
    exact_3plus0_unique_game_count: int
    exact_3plus0_duplicate_lineage_count: int
    player_game_count: int
    measurement_count: int
    confirmed_known_overlap_unit_occurrence_count: int
    missing_known_overlap_unit_occurrence_count: int
    distinct_player_count: int
    distinct_unordered_pair_count: int
    distinct_utc_day_count: int
    player_with_any_history_count: int
    player_with_complete_10_game_window_count: int
    player_color_cell_count: int
    complete_10_game_player_color_cell_count: int
    total_ply_count: int
    historical_operational_repair_count: int = 0

    def to_mapping(self) -> dict[str, int]:
        return {
            name: getattr(self, name) for name in self.__dataclass_fields__
        }


@dataclass(frozen=True, slots=True)
class BoardStructureOperationalReferenceSummary:
    handoff_id: str
    source_plan_v2_id: str
    reference_ready_after_utc: datetime
    units: tuple[OperationalReferenceUnitSummary, ...]
    coverage: OperationalReferenceCoverage
    player_coverage: tuple[OperationalReferencePlayerCoverage, ...]
    statistics: player_statistics.BoardStructurePlayerStatisticsSummary = field(
        repr=False
    )
    vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...] = field(
        repr=False,
        compare=False,
    )

    def to_mapping(self) -> dict[str, object]:
        _validate_summary(self)
        planned_players = {
            item.player_id for item in self.player_coverage if item.planned_source_player
        }
        selected_statistics = tuple(
            item
            for item in self.statistics.players
            if item.player_id in planned_players
        )
        return {
            "claim_boundary": {
                "board_metrics_are_postgame_mechanical_descriptions": True,
                "completed_source_stores_replayed_read_only": True,
                "effective_sample_size_model_probability_or_score": False,
                "engine_network_or_source_write": False,
                "existing_target_operational_history_repaired": False,
                "future_target_must_start_strictly_after_reference_ready": True,
                "handoff_id_authenticates_frozen_source_replay": False,
                "outcomes_are_retrospective_descriptions_only": True,
                "same_time_evidence_is_operationally_eligible": False,
                "style_intent_skill_quality_or_causality": False,
            },
            "coverage": self.coverage.to_mapping(),
            "descriptive_metric_registry_id": (
                self.statistics.descriptive_metric_registry_id
            ),
            "descriptive_statistics": {
                "all_player_statistics_available_in_memory": True,
                "global_statistics": self.statistics.global_statistics.to_mapping(),
                "planned_player_statistics": [
                    item.to_mapping() for item in selected_statistics
                ],
            },
            "display_schema": BOARD_STRUCTURE_OPERATIONAL_REFERENCE_DISPLAY_SCHEMA,
            "handoff_id": self.handoff_id,
            "player_coverage": [item.to_mapping() for item in self.player_coverage],
            "reference_ready_after_utc": utc_text(self.reference_ready_after_utc),
            "source_plan_v2_id": self.source_plan_v2_id,
            "units": [item.to_mapping() for item in self.units],
        }


@dataclass(frozen=True, slots=True)
class _LoadedUnit:
    unit: BoardStructureOperationalAcquisitionUnit
    projection: board.SourceBundleProjection
    games: tuple[performance.ValidatedPerformanceGame, ...]
    adapter_exclusion_count: int
    quarantined_source_game_count: int


@dataclass(frozen=True, slots=True)
class _DerivedReference:
    handoff: BoardStructureOperationalAcquisitionHandoff
    loaded_units: tuple[_LoadedUnit, ...]
    units: tuple[OperationalReferenceUnitSummary, ...]
    coverage: OperationalReferenceCoverage
    player_coverage: tuple[OperationalReferencePlayerCoverage, ...]
    statistics: player_statistics.BoardStructurePlayerStatisticsSummary
    vectors: tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]


def _store_tree_snapshot(
    root: Path,
    handoff: BoardStructureOperationalAcquisitionHandoff,
) -> tuple[tuple[object, ...], ...]:
    expected: set[str] = set()
    for unit in handoff.units:
        store_name = runner._store_path(root, unit).name
        expected.add(store_name)
        expected.add(f"{store_name}.evidence")
    try:
        top_entries = tuple(root.iterdir())
    except OSError as exc:
        raise BoardStructureOperationalReferenceError(
            "operational source root cannot be enumerated"
        ) from exc
    unexpected = tuple(item.name for item in top_entries if item.name not in expected)
    if unexpected:
        raise BoardStructureOperationalReferenceError(
            "operational source root contains an unexpected entry"
        )
    rows: list[tuple[object, ...]] = []
    pending = list(sorted(top_entries, key=lambda item: item.name, reverse=True))
    while pending:
        path = pending.pop()
        try:
            metadata = os.lstat(path)
        except OSError as exc:
            raise BoardStructureOperationalReferenceError(
                "operational source generation cannot be inspected"
            ) from exc
        if stat.S_ISLNK(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise BoardStructureOperationalReferenceError(
                "operational source generation is indirect or foreign-owned"
            )
        relative = path.relative_to(root).as_posix()
        kind = "directory" if stat.S_ISDIR(metadata.st_mode) else "file"
        if kind == "directory":
            if stat.S_IMODE(metadata.st_mode) != 0o700:
                raise BoardStructureOperationalReferenceError(
                    "operational source directory is not mode 0700"
                )
            try:
                children = tuple(path.iterdir())
            except OSError as exc:
                raise BoardStructureOperationalReferenceError(
                    "operational source directory cannot be enumerated"
                ) from exc
            pending.extend(sorted(children, key=lambda item: item.name, reverse=True))
        elif not stat.S_ISREG(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o600:
            raise BoardStructureOperationalReferenceError(
                "operational source file is not a direct mode-0600 file"
            )
        rows.append(
            (
                relative,
                kind,
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_size,
                metadata.st_mtime_ns,
                stat.S_IMODE(metadata.st_mode),
            )
        )
        if len(rows) > 8_192:
            raise BoardStructureOperationalReferenceError(
                "operational source generation exceeds its entry bound"
            )
    return tuple(sorted(rows))


def _projection_for_loaded_bundle(
    unit: BoardStructureOperationalAcquisitionUnit,
    source: performance.ValidatedPerformanceSourceBundle,
    receipt: performance._ValidatedPerformanceInventoryReceipt,
) -> board.SourceBundleProjection:
    expected_year = int(unit.source_unit.month[:4])
    expected_month = int(unit.source_unit.month[5:])
    if (
        source.username != unit.source_unit.player_id
        or source.year != expected_year
        or source.month != expected_month
        or receipt.bundle_id != source.bundle_id
        or receipt.username != source.username
        or receipt.year != source.year
        or receipt.month != source.month
        or receipt.json_acquisition_id != source.json_acquisition_id
        or receipt.pgn_acquisition_id != source.pgn_acquisition_id
        or receipt.game_count != source.admitted_standard_game_count
        or len(source.games) + len(source.exclusions)
        != source.admitted_standard_game_count
    ):
        raise BoardStructureOperationalReferenceError(
            "completed store differs from its exact acquisition unit"
        )
    if any(
        game.username != source.username
        or game.bundle_id != source.bundle_id
        or game.json_source_retrieved_at_utc != receipt.json_retrieved_at_utc
        or game.pgn_source_retrieved_at_utc != receipt.pgn_retrieved_at_utc
        for game in source.games
    ):
        raise BoardStructureOperationalReferenceError(
            "completed store games differ from bundle lineage"
        )
    contract = source.contract
    return board.SourceBundleProjection(
        cohort_player_id=source.username,
        source_year=source.year,
        source_month=source.month,
        source_bundle_id=source.bundle_id,
        json_acquisition_id=source.json_acquisition_id,
        pgn_acquisition_id=source.pgn_acquisition_id,
        json_content_sha256=receipt.json_content_hash,
        pgn_content_sha256=receipt.pgn_content_hash,
        json_retrieved_at_utc=receipt.json_retrieved_at_utc,
        pgn_retrieved_at_utc=receipt.pgn_retrieved_at_utc,
        source_contract_id=contract.contract_id,
        json_parser_version=contract.json_parser_version,
        pgn_parser_version=contract.pgn_parser_version,
        trust_contract_version=contract.trust_contract_version,
        assessor_version=contract.assessor_version,
        source_classifier_version=CHESSCOM_CLASSIFIER_VERSION,
        source_replay_strategy=contract.source_replay_strategy,
        source_scope=contract.source_scope,
        admitted_standard_game_count=source.admitted_standard_game_count,
        adapter_exclusion_count=len(source.exclusions),
        quarantined_source_game_count=source.quarantined_source_game_count,
    )


def _load_completed_units(
    handoff: BoardStructureOperationalAcquisitionHandoff,
    root: Path,
) -> tuple[_LoadedUnit, ...]:
    output: list[_LoadedUnit] = []
    for unit in handoff.units:
        store_path = runner._store_path(root, unit)
        try:
            audit = runner._audit_store(store_path, unit)
        except DomainValidationError as exc:
            raise BoardStructureOperationalReferenceError(
                "completed operational store failed exact audit"
            ) from exc
        if audit is None:
            if Path(f"{store_path}.evidence").exists():
                raise BoardStructureOperationalReferenceError(
                    "orphan operational evidence directory is present"
                )
            continue
        try:
            source, receipt = (
                performance._read_validated_performance_source_bundle_with_inventory_receipt(
                    store_path,
                    username=unit.source_unit.player_id,
                    acquisition_id=None,
                    source_selector=performance.PerformanceSourceSelector(
                        bundle_id=audit.bundle_id
                    ),
                )
            )
        except DomainValidationError as exc:
            raise BoardStructureOperationalReferenceError(
                "completed operational store failed performance replay"
            ) from exc
        if (
            audit.bundle_id != source.bundle_id
            or audit.game_count != source.admitted_standard_game_count
            or audit.json_acquisition_id != source.json_acquisition_id
            or audit.pgn_acquisition_id != source.pgn_acquisition_id
        ):
            raise BoardStructureOperationalReferenceError(
                "completed operational store changed between replay seams"
            )
        output.append(
            _LoadedUnit(
                unit=unit,
                projection=_projection_for_loaded_bundle(unit, source, receipt),
                games=source.games,
                adapter_exclusion_count=len(source.exclusions),
                quarantined_source_game_count=source.quarantined_source_game_count,
            )
        )
    return tuple(output)


def _unit_summary(
    unit: BoardStructureOperationalAcquisitionUnit,
    loaded: _LoadedUnit | None,
    *,
    policy: board.BoardStructureExposurePolicy,
) -> OperationalReferenceUnitSummary:
    if loaded is None:
        return OperationalReferenceUnitSummary(
            unit_sequence=unit.unit_sequence,
            player_id=unit.source_unit.player_id,
            month=unit.source_unit.month,
            status="pending",
            bundle_id=None,
            admitted_standard_game_count=0,
            replayable_standard_game_count=0,
            adapter_exclusion_count=0,
            quarantined_source_game_count=0,
            exact_3plus0_game_count=0,
            population_exclusion_counts=(),
            known_overlap_confirmed_source_game_ids=(),
            known_overlap_missing_source_game_ids=(),
            exact_3plus0_source_game_ids_sha256=None,
            json_retrieved_at_utc=None,
            pgn_retrieved_at_utc=None,
        )
    exclusion_counts = Counter(
        reason
        for game in loaded.games
        if (reason := board._population_exclusion(game, policy)) is not None
    )
    target_ids = tuple(
        sorted(
            game.source_game_id
            for game in loaded.games
            if board._population_exclusion(game, policy) is None
        )
    )
    replayed_ids = {game.source_game_id for game in loaded.games}
    expected_overlap = set(unit.source_unit.known_overlap_source_game_ids)
    confirmed = tuple(sorted(expected_overlap & replayed_ids))
    missing = tuple(sorted(expected_overlap - replayed_ids))
    return OperationalReferenceUnitSummary(
        unit_sequence=unit.unit_sequence,
        player_id=unit.source_unit.player_id,
        month=unit.source_unit.month,
        status="completed",
        bundle_id=loaded.projection.source_bundle_id,
        admitted_standard_game_count=loaded.projection.admitted_standard_game_count,
        replayable_standard_game_count=len(loaded.games),
        adapter_exclusion_count=loaded.adapter_exclusion_count,
        quarantined_source_game_count=loaded.quarantined_source_game_count,
        exact_3plus0_game_count=len(target_ids),
        population_exclusion_counts=tuple(sorted(exclusion_counts.items())),
        known_overlap_confirmed_source_game_ids=confirmed,
        known_overlap_missing_source_game_ids=missing,
        exact_3plus0_source_game_ids_sha256=_digest_text_sequence(target_ids),
        json_retrieved_at_utc=loaded.projection.json_retrieved_at_utc,
        pgn_retrieved_at_utc=loaded.projection.pgn_retrieved_at_utc,
    )


def _player_coverage(
    vectors: Sequence[BoardStructureDescriptivePlayerGameVectorV1],
    *,
    planned_players: set[str],
    completed_players: set[str],
) -> tuple[OperationalReferencePlayerCoverage, ...]:
    by_player: dict[str, list[BoardStructureDescriptivePlayerGameVectorV1]] = (
        defaultdict(list)
    )
    for vector in vectors:
        by_player[vector.player_id].append(vector)
    output: list[OperationalReferencePlayerCoverage] = []
    for player_id in sorted(by_player):
        rows = sorted(
            by_player[player_id],
            key=lambda item: (item.event_start_utc, item.source_game_id),
        )
        opponent_counts = Counter(item.opponent_id for item in rows)
        white = sum(item.player_color == "white" for item in rows)
        black = len(rows) - white
        output.append(
            OperationalReferencePlayerCoverage(
                player_id=player_id,
                planned_source_player=player_id in planned_players,
                completed_source_player=player_id in completed_players,
                game_count=len(rows),
                white_game_count=white,
                black_game_count=black,
                distinct_opponent_count=len(opponent_counts),
                distinct_utc_day_count=len({item.utc_day for item in rows}),
                maximum_same_opponent_game_count=max(opponent_counts.values()),
                first_event_start_utc=rows[0].event_start_utc,
                last_event_start_utc=rows[-1].event_start_utc,
                any_history_ready_for_future_target=True,
                complete_10_game_all_color_window=(
                    len(rows) >= REQUIRED_HISTORY_WINDOW_SIZE
                ),
                complete_10_game_white_window=(
                    white >= REQUIRED_HISTORY_WINDOW_SIZE
                ),
                complete_10_game_black_window=(
                    black >= REQUIRED_HISTORY_WINDOW_SIZE
                ),
            )
        )
    return tuple(output)


def _derive_reference(
    handoff: BoardStructureOperationalAcquisitionHandoff,
    loaded_units: Sequence[_LoadedUnit],
) -> _DerivedReference:
    policy = board.DEFAULT_BOARD_STRUCTURE_EXPOSURE_POLICY
    ordered_loaded = tuple(sorted(loaded_units, key=lambda item: item.unit.unit_sequence))
    if len({item.unit.unit_sequence for item in ordered_loaded}) != len(ordered_loaded):
        raise BoardStructureOperationalReferenceError(
            "completed operational units are duplicated"
        )
    handoff_by_sequence = {item.unit_sequence: item for item in handoff.units}
    if any(
        item.unit != handoff_by_sequence.get(item.unit.unit_sequence)
        for item in ordered_loaded
    ):
        raise BoardStructureOperationalReferenceError(
            "completed operational unit is foreign to the handoff"
        )
    loaded_by_sequence = {
        item.unit.unit_sequence: item for item in ordered_loaded
    }
    unit_summaries = tuple(
        _unit_summary(
            unit,
            loaded_by_sequence.get(unit.unit_sequence),
            policy=policy,
        )
        for unit in handoff.units
    )

    groups: dict[
        str,
        tuple[
            performance.ValidatedPerformanceGame,
            Mapping[str, object],
            Mapping[str, object],
            str,
            list[board.SourceLineage],
        ],
    ] = {}
    target_lineage_count = 0
    total_plies = 0
    for loaded in ordered_loaded:
        for game in loaded.games:
            if board._population_exclusion(game, policy) is not None:
                continue
            target_lineage_count += 1
            neutral = board._source_neutral_mapping(game)
            integrity = board._source_integrity_mapping(game)
            neutral_id = semantic_id(board.SOURCE_NEUTRAL_FACTS_VERSION, neutral)
            lineage = board.SourceLineage(
                cohort_player_id=loaded.unit.source_unit.player_id,
                bundle_projection_id=loaded.projection.bundle_projection_id,
                source_game_id=game.source_game_id,
                source_neutral_facts_id=neutral_id,
                json_acquisition_id=game.json_acquisition_id,
                pgn_acquisition_id=game.pgn_acquisition_id,
                json_retrieved_at_utc=game.json_source_retrieved_at_utc,
                pgn_retrieved_at_utc=game.pgn_source_retrieved_at_utc,
                game_end_utc=game.end_time_utc,
                source_available_at_utc=max(
                    game.end_time_utc,
                    game.json_source_retrieved_at_utc,
                    game.pgn_source_retrieved_at_utc,
                ),
            )
            prior = groups.get(game.source_game_id)
            if prior is None:
                groups[game.source_game_id] = (
                    game,
                    neutral,
                    integrity,
                    neutral_id,
                    [lineage],
                )
            else:
                if prior[1] != neutral or prior[2] != integrity or prior[3] != neutral_id:
                    raise BoardStructureOperationalReferenceError(
                        "duplicate acquired game disagrees on source facts"
                    )
                if lineage.lineage_id in {item.lineage_id for item in prior[4]}:
                    raise BoardStructureOperationalReferenceError(
                        "duplicate acquired game repeats a lineage"
                    )
                prior[4].append(lineage)
    if not groups:
        raise BoardStructureOperationalReferenceError(
            "completed stores contain no exact rated 3+0 reference games"
        )
    if len(groups) > MAXIMUM_REFERENCE_GAMES:
        raise BoardStructureOperationalReferenceError(
            "reference game count exceeds its fixed bound"
        )
    replay_groups = tuple(
        board._ReplayGameGroup(
            game=value[0],
            source_neutral_mapping=value[1],
            integrity_mapping=value[2],
            source_neutral_facts_id=value[3],
            lineages=tuple(sorted(value[4], key=lambda item: item.lineage_id)),
        )
        for _, value in sorted(
            groups.items(), key=lambda item: (item[1][0].start_time_utc, item[0])
        )
    )
    completed_players = {
        item.unit.source_unit.player_id for item in ordered_loaded
    }
    player_games: list[board.PlayerGameBoardStructureEvidence] = []
    outcomes: list[player_statistics._GameOutcome] = []
    for group in replay_groups:
        try:
            positions = board.replay_uci_positions(
                group.game.uci_game.moves,
                match_id=group.game.source_game_id,
            )
        except DomainValidationError as exc:
            raise BoardStructureOperationalReferenceError(
                "acquired exact 3+0 game failed legal replay"
            ) from exc
        total_plies += len(group.game.uci_game.moves)
        if total_plies > MAXIMUM_REFERENCE_PLIES:
            raise BoardStructureOperationalReferenceError(
                "reference ply count exceeds its fixed bound"
            )
        for color in ("black", "white"):
            player_games.append(
                board._derive_player_game(
                    group,
                    positions,
                    color=color,
                    tracked_players=completed_players,
                    policy=policy,
                )
            )
        white = group.game.white_username.casefold()
        black = group.game.black_username.casefold()
        outcomes.append(
            player_statistics._GameOutcome(
                source_game_id=group.game.source_game_id,
                event_start_utc=group.game.start_time_utc,
                utc_day=group.game.start_time_utc.date().isoformat(),
                white_player_id=white,
                black_player_id=black,
                unordered_pair_id=semantic_id(
                    "chess-unordered-player-pair-v1",
                    {"players": sorted((white, black))},
                ),
                result=group.game.result,
            )
        )
    ordered_player_games = tuple(
        sorted(
            player_games,
            key=lambda item: (
                item.event_start_utc,
                item.source_game_id,
                item.player_color,
            ),
        )
    )
    if len(ordered_player_games) > MAXIMUM_REFERENCE_PLAYER_GAMES:
        raise BoardStructureOperationalReferenceError(
            "reference player-game count exceeds its fixed bound"
        )
    vectors = tuple(
        project_board_structure_player_game_descriptive_v1(item)
        for item in ordered_player_games
    )
    statistics = player_statistics._summarize_player_statistics(
        outcomes,
        vectors,
        source_plan_v2_id=handoff.source_plan_v2_id,
    )
    planned_players = {item.source_unit.player_id for item in handoff.units}
    player_coverage = _player_coverage(
        vectors,
        planned_players=planned_players,
        completed_players=completed_players,
    )
    confirmed = {
        (item.unit_sequence, source_game_id)
        for item in unit_summaries
        for source_game_id in item.known_overlap_confirmed_source_game_ids
    }
    missing = {
        (item.unit_sequence, source_game_id)
        for item in unit_summaries
        for source_game_id in item.known_overlap_missing_source_game_ids
    }
    population_excluded = sum(
        sum(value for _, value in item.population_exclusion_counts)
        for item in unit_summaries
    )
    exact_lineages = sum(item.exact_3plus0_game_count for item in unit_summaries)
    coverage = OperationalReferenceCoverage(
        planned_unit_count=len(handoff.units),
        completed_unit_count=len(ordered_loaded),
        pending_unit_count=len(handoff.units) - len(ordered_loaded),
        admitted_standard_lineage_count=sum(
            item.admitted_standard_game_count for item in unit_summaries
        ),
        replayable_standard_lineage_count=sum(
            item.replayable_standard_game_count for item in unit_summaries
        ),
        adapter_exclusion_lineage_count=sum(
            item.adapter_exclusion_count for item in unit_summaries
        ),
        quarantined_source_record_count=sum(
            item.quarantined_source_game_count for item in unit_summaries
        ),
        population_excluded_lineage_count=population_excluded,
        exact_3plus0_lineage_count=exact_lineages,
        exact_3plus0_unique_game_count=len(replay_groups),
        exact_3plus0_duplicate_lineage_count=exact_lineages - len(replay_groups),
        player_game_count=len(vectors),
        measurement_count=len(vectors)
        * len(DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.definitions),
        confirmed_known_overlap_unit_occurrence_count=len(confirmed),
        missing_known_overlap_unit_occurrence_count=len(missing),
        distinct_player_count=len(player_coverage),
        distinct_unordered_pair_count=statistics.global_statistics.unordered_pair_count,
        distinct_utc_day_count=statistics.global_statistics.utc_day_count,
        player_with_any_history_count=sum(
            item.any_history_ready_for_future_target for item in player_coverage
        ),
        player_with_complete_10_game_window_count=sum(
            item.complete_10_game_all_color_window for item in player_coverage
        ),
        player_color_cell_count=2 * len(player_coverage),
        complete_10_game_player_color_cell_count=sum(
            item.complete_10_game_white_window + item.complete_10_game_black_window
            for item in player_coverage
        ),
        total_ply_count=total_plies,
    )
    return _DerivedReference(
        handoff=handoff,
        loaded_units=ordered_loaded,
        units=unit_summaries,
        coverage=coverage,
        player_coverage=player_coverage,
        statistics=statistics,
        vectors=vectors,
    )


def _validate_summary(value: BoardStructureOperationalReferenceSummary) -> None:
    try:
        require_utc(value.reference_ready_after_utc, "reference ready clock")
    except DomainValidationError as exc:
        raise BoardStructureOperationalReferenceError(
            "reference ready clock is invalid"
        ) from exc
    if (
        value.statistics.source_plan_v2_id != value.source_plan_v2_id
        or value.statistics.descriptive_metric_registry_id
        != DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1.registry_id
        or value.coverage.historical_operational_repair_count != 0
        or value.coverage.player_game_count != len(value.vectors)
        or value.coverage.measurement_count != 39 * len(value.vectors)
        or value.coverage.exact_3plus0_unique_game_count * 2 != len(value.vectors)
        or tuple(item.unit_sequence for item in value.units)
        != tuple(range(1, len(value.units) + 1))
    ):
        raise BoardStructureOperationalReferenceError(
            "operational reference summary does not conserve"
        )
    for vector in value.vectors:
        vector.__post_init__()
        if not (
            vector.event_start_utc < vector.retrospective_available_after_utc
            <= vector.source_available_at_utc
            <= value.reference_ready_after_utc
        ):
            raise BoardStructureOperationalReferenceError(
                "operational reference chronology is invalid"
            )


def _finalize_reference(
    derived: _DerivedReference,
    completed_at: datetime,
) -> BoardStructureOperationalReferenceSummary:
    try:
        require_utc(completed_at, "reference completion clock")
    except DomainValidationError as exc:
        raise BoardStructureOperationalReferenceError(
            "reference completion clock is invalid"
        ) from exc
    latest_source_clock = max(
        (
            max(
                item.projection.json_retrieved_at_utc,
                item.projection.pgn_retrieved_at_utc,
            )
            for item in derived.loaded_units
        ),
        default=completed_at,
    )
    if completed_at < latest_source_clock:
        raise BoardStructureOperationalReferenceError(
            "reference completion clock predates acquired evidence"
        )
    result = BoardStructureOperationalReferenceSummary(
        handoff_id=derived.handoff.handoff_id,
        source_plan_v2_id=derived.handoff.source_plan_v2_id,
        reference_ready_after_utc=completed_at,
        units=derived.units,
        coverage=derived.coverage,
        player_coverage=derived.player_coverage,
        statistics=derived.statistics,
        vectors=derived.vectors,
    )
    _validate_summary(result)
    return result


def build_board_structure_operational_reference(
    handoff: BoardStructureOperationalAcquisitionHandoff,
    *,
    output_root: Path,
    completion_clock: Callable[[], datetime] = _now_utc,
) -> BoardStructureOperationalReferenceSummary:
    """Replay completed stores once and derive a future-only reference corpus."""

    if type(handoff) is not BoardStructureOperationalAcquisitionHandoff:
        raise BoardStructureOperationalReferenceError(
            "operational acquisition handoff type is invalid"
        )
    handoff.__post_init__()
    if not isinstance(output_root, Path):
        raise BoardStructureOperationalReferenceError("output root is invalid")
    try:
        root = runner._validate_output_root(output_root)
        before = _store_tree_snapshot(root, handoff)
        loaded = _load_completed_units(handoff, root)
        derived = _derive_reference(handoff, loaded)
        after = _store_tree_snapshot(root, handoff)
    except BoardStructureOperationalReferenceError:
        raise
    except (DomainValidationError, OSError, TypeError, ValueError) as exc:
        raise BoardStructureOperationalReferenceError(
            "operational reference build failed"
        ) from exc
    if before != after:
        raise BoardStructureOperationalReferenceError(
            "operational source generation changed during derivation"
        )
    return _finalize_reference(derived, completion_clock())


def select_strictly_prior_operational_reference_vectors(
    value: BoardStructureOperationalReferenceSummary,
    *,
    target_event_start_utc: datetime,
    player_id: str | None = None,
    player_color: str | None = None,
    target_source_game_id: str | None = None,
    window_size: int | None = None,
) -> tuple[BoardStructureDescriptivePlayerGameVectorV1, ...]:
    """Select an exact-control history for one genuinely future target."""

    if type(value) is not BoardStructureOperationalReferenceSummary:
        raise BoardStructureOperationalReferenceError(
            "operational reference value is invalid"
        )
    _validate_summary(value)
    try:
        require_utc(target_event_start_utc, "future target start")
    except DomainValidationError as exc:
        raise BoardStructureOperationalReferenceError(
            "future target start is invalid"
        ) from exc
    if player_id is not None and (type(player_id) is not str or not player_id):
        raise BoardStructureOperationalReferenceError("player ID is invalid")
    if player_color is not None and player_color not in {"white", "black"}:
        raise BoardStructureOperationalReferenceError("player color is invalid")
    if target_source_game_id is not None and (
        type(target_source_game_id) is not str or not target_source_game_id
    ):
        raise BoardStructureOperationalReferenceError(
            "target source-game ID is invalid"
        )
    if window_size is not None and (
        type(window_size) is not int or not 1 <= window_size <= 10_000
    ):
        raise BoardStructureOperationalReferenceError("window size is invalid")
    eligible = tuple(
        vector
        for vector in value.vectors
        if value.reference_ready_after_utc < target_event_start_utc
        and vector.event_start_utc < target_event_start_utc
        and vector.source_available_at_utc < target_event_start_utc
        and (player_id is None or vector.player_id == player_id)
        and (player_color is None or vector.player_color == player_color)
        and (
            target_source_game_id is None
            or vector.source_game_id != target_source_game_id
        )
    )
    return eligible if window_size is None else eligible[-window_size:]


def render_board_structure_operational_reference_for_display(
    value: BoardStructureOperationalReferenceSummary,
) -> str:
    """Return compact deterministic JSON without embedding the row corpus."""

    if type(value) is not BoardStructureOperationalReferenceSummary:
        raise BoardStructureOperationalReferenceError(
            "operational reference value is invalid"
        )
    return canonical_json(value.to_mapping()) + "\n"


__all__ = [
    "BOARD_STRUCTURE_OPERATIONAL_REFERENCE_DISPLAY_SCHEMA",
    "BoardStructureOperationalReferenceError",
    "BoardStructureOperationalReferenceSummary",
    "OperationalReferenceCoverage",
    "OperationalReferencePlayerCoverage",
    "OperationalReferenceUnitSummary",
    "build_board_structure_operational_reference",
    "render_board_structure_operational_reference_for_display",
    "select_strictly_prior_operational_reference_vectors",
]
