"""Chess.com + Stockfish adapter for exploratory player probability research.

The adapter is deliberately narrow.  It converts already-recorded, postgame
Stockfish evidence into chronological observations, compiles past-only feature
snapshots, and selects a small versioned feature vocabulary for the generic
walk-forward comparison engine.  It does not claim causality or profitability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from itertools import islice
import math
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType
from typing import Iterable, Mapping

from probability_lab.canonical import semantic_id
from probability_lab.chronological_features import (
    ChronologicalFeatureSnapshot,
    FeatureCompilerConfig,
    PlayerColor,
    PlayerGameObservation,
    PlayerOutcome,
    compile_chronological_snapshots,
)
from probability_lab.chesscom import read_chesscom_player_game_ids
from probability_lab.comparison import (
    ChronologicalMatchTarget,
    NumericFeatureSpec,
    ProbabilityComparisonReport,
    PregameNumericSnapshot,
    RatingOnlyConfig,
    WalkForwardModelReport,
    WalkForwardComparisonConfig,
    compare_walk_forward_models,
)
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    require_nonempty,
    utc_text,
)
from probability_lab.performance import (
    DEFAULT_WDL_LOSS_THRESHOLDS,
    PerformanceEngineContract,
)
from probability_lab.performance_evidence import ChronologicalPlayerPerformanceRow


PLAYER_RESEARCH_ADAPTER_VERSION = "chesscom-stockfish-player-research-v1"
PLAYER_RESEARCH_FEATURE_VERSION = "player-research-eight-feature-v1"
MAX_PLAYER_RESEARCH_GAMES = 2_000
MAX_STRICT_SOURCE_MANIFEST_GAMES = 100_000
STRICT_SOURCE_MANIFEST_AUTHORITY = "chesscom_strict_v3_normalized_game_set"
CALLER_ASSERTED_MANIFEST_AUTHORITY = "caller_asserted_game_set"

_CHESSCOM_GAME_URL = re.compile(
    r"https://www\.chess\.com/game/(?:live|daily)/[1-9][0-9]*\Z", re.ASCII
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_CHESSCOM_GAME_ID = re.compile(r"chesscom-game-v1:[0-9a-f]{64}\Z", re.ASCII)

PERFORMANCE_METRIC_NAMES = (
    "centipawn_loss_available",
    "centipawn_loss_max_pawns",
    "centipawn_loss_mean_pawns",
    "missed_forced_mate_rate",
    "missed_winning_advantage_rate",
    "move_count",
    "wdl_loss_ge_25000_rate",
    "wdl_loss_ge_50000_rate",
    "wdl_loss_ge_100000_rate",
    "wdl_loss_max",
    "wdl_loss_mean",
    "wdl_loss_p90",
)

MODEL_FEATURE_SPECS = (
    NumericFeatureSpec("pregame_is_white", "context"),
    NumericFeatureSpec("prior_same_class_count_log1p", "coverage"),
    NumericFeatureSpec("prior_same_class_score_mean", "form"),
    NumericFeatureSpec(
        "prior_same_class_wdl_loss_mean", "engine_quality"
    ),
    NumericFeatureSpec(
        "prior_same_class_severe_error_rate", "engine_quality"
    ),
    NumericFeatureSpec(
        "prior_same_class_missed_win_rate", "engine_opportunity"
    ),
    NumericFeatureSpec(
        "prior_h2h_score_shrunk", "opponent_history"
    ),
    NumericFeatureSpec("prior_h2h_weight", "opponent_history"),
)


@dataclass(frozen=True, slots=True)
class PlayerResearchRunProvenance:
    run_id: str
    bundle_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    json_source_retrieved_at_utc: datetime
    pgn_source_retrieved_at_utc: datetime
    analysis_recorded_at_utc: datetime
    features_available_at_utc: datetime
    strict_bundle_item_count: int


@dataclass(frozen=True, slots=True)
class PlayerResearchInputs:
    """Immutable, provenance-bound input to the walk-forward comparison."""

    dataset_id: str
    tracked_player: str
    config_id: str
    source_adapter_version: str
    contract_version: str
    engine_name: str
    engine_author: str
    engine_resolved_path: str
    engine_binary_sha256: str
    engine_adapter_version: str
    node_limit: int
    hash_mebibytes: int
    threads: int
    wdl_loss_thresholds: tuple[int, ...]
    winning_expectation_millionths: int
    run_provenance: tuple[PlayerResearchRunProvenance, ...]
    run_ids: tuple[str, ...]
    bundle_ids: tuple[str, ...]
    json_acquisition_ids: tuple[str, ...]
    pgn_acquisition_ids: tuple[str, ...]
    source_retrieved_at_utc: tuple[datetime, ...]
    analysis_recorded_at_utc: tuple[datetime, ...]
    strict_bundle_item_counts: tuple[tuple[str, int], ...]
    observations: tuple[PlayerGameObservation, ...]
    chronological_snapshots: tuple[ChronologicalFeatureSnapshot, ...]
    targets: tuple[ChronologicalMatchTarget, ...]
    model_snapshots: tuple[PregameNumericSnapshot, ...]
    compiler_config: FeatureCompilerConfig
    comparison_config: WalkForwardComparisonConfig


@dataclass(frozen=True, slots=True)
class DescriptivePerformanceGroup:
    group_kind: str
    group_key: str
    game_count: int
    win_count: int
    draw_count: int
    loss_count: int
    mean_wdl_loss: float
    mean_severe_error_rate: float
    mean_missed_winning_advantage_rate: float
    centipawn_coverage_count: int
    mean_centipawn_loss_pawns: float | None


@dataclass(frozen=True, slots=True)
class PlayerStudyResult:
    inputs: PlayerResearchInputs
    comparison: ProbabilityComparisonReport
    report: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class StrictSourceManifest:
    tracked_player: str
    source_game_ids: tuple[str, ...]
    authority: str = field(
        init=False,
        default=CALLER_ASSERTED_MANIFEST_AUTHORITY,
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tracked_player",
            require_nonempty(self.tracked_player, "tracked_player").casefold(),
        )
        if self.authority not in {
            CALLER_ASSERTED_MANIFEST_AUTHORITY,
            STRICT_SOURCE_MANIFEST_AUTHORITY,
        }:
            raise DomainValidationError("strict source manifest authority is unsupported")
        raw_values = tuple(
            islice(
                self.source_game_ids,
                MAX_STRICT_SOURCE_MANIFEST_GAMES + 1,
            )
        )
        if len(raw_values) > MAX_STRICT_SOURCE_MANIFEST_GAMES:
            raise DomainValidationError("strict source manifest is too large")
        values = tuple(
            sorted(
                require_nonempty(item, "source_game_ids item")
                for item in raw_values
            )
        )
        if not values:
            raise DomainValidationError("strict source manifest cannot be empty")
        if len(set(values)) != len(values):
            raise DomainValidationError("strict source manifest contains duplicate games")
        if any(_CHESSCOM_GAME_ID.fullmatch(value) is None for value in values):
            raise DomainValidationError(
                "strict source manifest contains a non-Chess.com game identity"
            )
        object.__setattr__(self, "source_game_ids", values)

    @property
    def manifest_id(self) -> str:
        return semantic_id(
            "strict-source-manifest-v1",
            {
                "authority": self.authority,
                "source_game_ids": self.source_game_ids,
                "tracked_player": self.tracked_player,
            },
        )


def read_strict_source_manifest(
    database_path: Path,
    *,
    tracked_player: str,
) -> StrictSourceManifest:
    """Build the exact normalized strict-v3 game set through a read-only seam."""

    player = require_nonempty(tracked_player, "tracked_player").casefold()
    game_ids = read_chesscom_player_game_ids(
        Path(database_path),
        username=player,
        max_rows=MAX_STRICT_SOURCE_MANIFEST_GAMES + 1,
    )
    if len(game_ids) > MAX_STRICT_SOURCE_MANIFEST_GAMES:
        raise DomainValidationError("strict source manifest is too large")
    if not game_ids:
        raise DomainValidationError(
            "strict Chess.com source contains no games for tracked player"
        )
    manifest = StrictSourceManifest(
        tracked_player=player,
        source_game_ids=game_ids,
    )
    object.__setattr__(manifest, "authority", STRICT_SOURCE_MANIFEST_AUTHORITY)
    return manifest


def _require_rows(
    rows: Iterable[ChronologicalPlayerPerformanceRow],
) -> tuple[ChronologicalPlayerPerformanceRow, ...]:
    values = tuple(islice(rows, MAX_PLAYER_RESEARCH_GAMES + 1))
    if not values:
        raise DomainValidationError("player research requires performance rows")
    if len(values) > MAX_PLAYER_RESEARCH_GAMES:
        raise DomainValidationError(
            f"player research is bounded to {MAX_PLAYER_RESEARCH_GAMES} games"
        )
    if not all(isinstance(row, ChronologicalPlayerPerformanceRow) for row in values):
        raise DomainValidationError(
            "player research rows must be ChronologicalPlayerPerformanceRow values"
        )
    values = tuple(
        sorted(
            values,
            key=lambda row: (
                row.start_time_utc,
                row.end_time_utc,
                row.source_game_id,
            ),
        )
    )
    if len({row.source_game_id for row in values}) != len(values):
        raise DomainValidationError("player research contains duplicate source games")
    run_contracts: dict[str, tuple[object, ...]] = {}
    bundle_contracts: dict[str, tuple[object, ...]] = {}
    for row in values:
        run_contract = (
            row.bundle_id,
            row.json_acquisition_id,
            row.pgn_acquisition_id,
            row.json_source_retrieved_at_utc,
            row.pgn_source_retrieved_at_utc,
            row.analysis_recorded_at_utc,
            row.features_available_at_utc,
            row.strict_bundle_item_count,
        )
        existing_run = run_contracts.setdefault(row.run_id, run_contract)
        if existing_run != run_contract:
            raise DomainValidationError(
                "one performance run has contradictory source provenance"
            )
        bundle_contract = (
            row.json_acquisition_id,
            row.pgn_acquisition_id,
            row.json_source_retrieved_at_utc,
            row.pgn_source_retrieved_at_utc,
            row.strict_bundle_item_count,
        )
        existing_bundle = bundle_contracts.setdefault(row.bundle_id, bundle_contract)
        if existing_bundle != bundle_contract:
            raise DomainValidationError(
                "one source bundle has contradictory acquisition provenance"
            )
    authority = {
        (
            row.config_id,
            row.username.casefold(),
            row.source_adapter_version,
            row.contract_version,
            row.engine_adapter_version,
            row.engine_name,
            row.engine_author,
            row.engine_resolved_path,
            row.engine_binary_sha256,
            row.node_limit,
            row.threads,
            row.hash_mebibytes,
            row.wdl_loss_thresholds,
            row.winning_expectation_millionths,
        )
        for row in values
    }
    if len(authority) != 1:
        raise DomainValidationError(
            "player research rows do not share one engine/source configuration"
        )
    expected_thresholds = tuple(DEFAULT_WDL_LOSS_THRESHOLDS)
    if values[0].wdl_loss_thresholds != expected_thresholds:
        raise DomainValidationError(
            "player research v1 requires the 25000/50000/100000 WDL thresholds"
        )
    for previous, current in zip(values, values[1:]):
        if previous.start_time_utc == current.start_time_utc:
            raise DomainValidationError(
                "tracked-player games cannot share an ambiguous start time"
            )
    return values


def _validate_row(row: ChronologicalPlayerPerformanceRow) -> None:
    if row.username.casefold() == row.opponent_username.casefold():
        raise DomainValidationError("tracked player cannot be their own opponent")
    if _CHESSCOM_GAME_URL.fullmatch(row.canonical_game_url) is None:
        raise DomainValidationError("performance row has a noncanonical game URL")
    expected_game_id = semantic_id(
        "chesscom-game-v1", {"canonical_game_url": row.canonical_game_url}
    )
    if row.source_game_id != expected_game_id:
        raise DomainValidationError("source game identity does not match its URL")
    if row.retrospective_features_eligible_at_utc != row.end_time_utc:
        raise DomainValidationError("retrospective feature boundary is inconsistent")
    if row.ratings_observed_for_game_at_utc != row.end_time_utc:
        raise DomainValidationError("postgame rating boundary is inconsistent")
    source_retrieved = max(
        row.json_source_retrieved_at_utc, row.pgn_source_retrieved_at_utc
    )
    if (
        source_retrieved < row.end_time_utc
        or row.analysis_recorded_at_utc < source_retrieved
        or row.features_available_at_utc != row.analysis_recorded_at_utc
    ):
        raise DomainValidationError("operational feature availability is inconsistent")
    if row.player_outcome not in {"win", "draw", "loss"}:
        raise DomainValidationError("performance row has an unresolved outcome")
    if row.player_color not in {"white", "black"}:
        raise DomainValidationError("performance row has an invalid player color")
    for value, field_name, lower, upper in (
        (row.move_count, "move_count", 1, 350),
        (
            row.player_rating_postgame_observed,
            "player_rating_postgame_observed",
            1,
            9_999,
        ),
        (
            row.opponent_rating_postgame_observed,
            "opponent_rating_postgame_observed",
            1,
            9_999,
        ),
        (row.strict_bundle_item_count, "strict_bundle_item_count", 1, 1_000_000),
        (
            row.winning_expectation_millionths,
            "winning_expectation_millionths",
            500_000,
            1_000_000,
        ),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not lower <= value <= upper
        ):
            raise DomainValidationError(f"{field_name} is outside its integer bound")
    if _SHA256.fullmatch(row.engine_binary_sha256) is None:
        raise DomainValidationError("performance row has an invalid engine SHA-256")
    if (
        isinstance(row.node_limit, bool)
        or not isinstance(row.node_limit, int)
        or not 1_000 <= row.node_limit <= 1_000_000
    ):
        raise DomainValidationError("performance row has an invalid node limit")
    if (
        isinstance(row.hash_mebibytes, bool)
        or not isinstance(row.hash_mebibytes, int)
        or not 1 <= row.hash_mebibytes <= 1_024
    ):
        raise DomainValidationError("performance row has an invalid hash allocation")
    reconstructed_contract = PerformanceEngineContract(
        engine_name=row.engine_name,
        engine_author=row.engine_author,
        engine_binary_sha256=row.engine_binary_sha256,
        engine_resolved_path=row.engine_resolved_path,
        node_limit=row.node_limit,
        hash_mebibytes=row.hash_mebibytes,
        wdl_loss_thresholds=row.wdl_loss_thresholds,
        winning_expectation_millionths=row.winning_expectation_millionths,
        threads=row.threads,
        adapter_version=row.engine_adapter_version,
    )
    if row.contract_version != reconstructed_contract.identity_payload()[
        "contract_version"
    ] or row.config_id != reconstructed_contract.config_id:
        raise DomainValidationError(
            "performance row engine provenance does not reconstruct config_id"
        )
    expected_outcome = {
        ("white", "1-0"): "win",
        ("white", "0-1"): "loss",
        ("white", "1/2-1/2"): "draw",
        ("black", "1-0"): "loss",
        ("black", "0-1"): "win",
        ("black", "1/2-1/2"): "draw",
    }.get((row.player_color, row.result))
    if expected_outcome != row.player_outcome:
        raise DomainValidationError("performance outcome disagrees with color/result")
    if row.move_count < 1:
        raise DomainValidationError("performance row has no tracked-player moves")
    if len(row.wdl_loss_threshold_counts) != len(row.wdl_loss_thresholds):
        raise DomainValidationError("performance threshold vectors differ in length")
    if any(
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= row.move_count
        for value in row.wdl_loss_threshold_counts
    ):
        raise DomainValidationError("performance threshold count is out of range")
    if any(
        earlier < later
        for earlier, later in zip(
            row.wdl_loss_threshold_counts, row.wdl_loss_threshold_counts[1:]
        )
    ):
        raise DomainValidationError("performance threshold counts are not monotone")
    mean_wdl = row.mean_wdl_loss_millionths
    if isinstance(mean_wdl, bool) or not isinstance(mean_wdl, (int, float)):
        raise DomainValidationError("mean_wdl_loss_millionths must be numeric")
    if not math.isfinite(float(mean_wdl)) or not 0.0 <= float(mean_wdl) <= 1_000_000.0:
        raise DomainValidationError(
            "mean_wdl_loss_millionths is outside [0, 1000000]"
        )
    for value, field_name in (
        (row.max_wdl_loss_millionths, "max_wdl_loss_millionths"),
        (row.p90_wdl_loss_millionths, "p90_wdl_loss_millionths"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise DomainValidationError(f"{field_name} must be an integer")
        if not 0 <= value <= 1_000_000:
            raise DomainValidationError(f"{field_name} is outside [0, 1000000]")
    if (
        row.mean_wdl_loss_millionths > row.max_wdl_loss_millionths
        or row.p90_wdl_loss_millionths > row.max_wdl_loss_millionths
    ):
        raise DomainValidationError("performance WDL aggregates are inconsistent")
    for threshold, count in zip(
        row.wdl_loss_thresholds, row.wdl_loss_threshold_counts
    ):
        if (count > 0) != (row.max_wdl_loss_millionths >= threshold):
            raise DomainValidationError(
                "performance threshold counts disagree with maximum WDL loss"
            )
        nearest_rank = math.ceil(0.9 * row.move_count)
        count_needed_for_p90 = row.move_count - nearest_rank + 1
        if (count >= count_needed_for_p90) != (
            row.p90_wdl_loss_millionths >= threshold
        ):
            raise DomainValidationError(
                "performance threshold counts disagree with nearest-rank p90"
            )
    nearest_rank = math.ceil(0.9 * row.move_count)
    minimum_total_loss = 0
    maximum_total_loss = 0
    for position in range(1, row.move_count + 1):
        lower = 0
        upper = row.max_wdl_loss_millionths
        for threshold, count in zip(
            row.wdl_loss_thresholds, row.wdl_loss_threshold_counts
        ):
            if position > row.move_count - count:
                lower = max(lower, threshold)
            else:
                upper = min(upper, threshold - 1)
        if position < nearest_rank:
            upper = min(upper, row.p90_wdl_loss_millionths)
        elif position == nearest_rank:
            lower = max(lower, row.p90_wdl_loss_millionths)
            upper = min(upper, row.p90_wdl_loss_millionths)
        else:
            lower = max(lower, row.p90_wdl_loss_millionths)
        if position == row.move_count:
            lower = max(lower, row.max_wdl_loss_millionths)
            upper = min(upper, row.max_wdl_loss_millionths)
        if lower > upper:
            raise DomainValidationError(
                "performance p90, maximum, and threshold counts are infeasible"
            )
        minimum_total_loss += lower
        maximum_total_loss += upper
    reported_total_loss = float(row.mean_wdl_loss_millionths) * row.move_count
    rounded_total_loss = round(reported_total_loss)
    if not math.isclose(
        reported_total_loss,
        float(rounded_total_loss),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise DomainValidationError(
            "performance mean cannot arise from integer WDL losses"
        )
    if rounded_total_loss < minimum_total_loss:
        raise DomainValidationError(
            "performance mean contradicts maximum and threshold counts"
        )
    if rounded_total_loss > maximum_total_loss:
        raise DomainValidationError(
            "performance mean exceeds the feasible p90/threshold upper bound"
        )
    for value, field_name in (
        (row.missed_winning_advantages, "missed_winning_advantages"),
        (row.missed_forced_mates, "missed_forced_mates"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= row.move_count
        ):
            raise DomainValidationError(f"{field_name} is out of range")
    cp_pair = (row.mean_centipawn_loss, row.max_centipawn_loss)
    if (cp_pair[0] is None) != (cp_pair[1] is None):
        raise DomainValidationError("centipawn aggregates must be both present or absent")
    if cp_pair[0] is not None:
        assert cp_pair[1] is not None
        if (
            isinstance(cp_pair[0], bool)
            or not isinstance(cp_pair[0], (int, float))
            or isinstance(cp_pair[1], bool)
            or not isinstance(cp_pair[1], int)
            or not math.isfinite(float(cp_pair[0]))
            or float(cp_pair[0]) < 0.0
            or cp_pair[1] < 0
            or float(cp_pair[0]) > float(cp_pair[1])
        ):
            raise DomainValidationError("centipawn aggregates are inconsistent")


def _performance_measurements(
    row: ChronologicalPlayerPerformanceRow,
) -> Mapping[str, float]:
    _validate_row(row)
    move_count = float(row.move_count)
    values: dict[str, float] = {
        "centipawn_loss_available": (
            1.0 if row.mean_centipawn_loss is not None else 0.0
        ),
        "missed_forced_mate_rate": row.missed_forced_mates / move_count,
        "missed_winning_advantage_rate": (
            row.missed_winning_advantages / move_count
        ),
        "move_count": move_count,
        "wdl_loss_max": row.max_wdl_loss_millionths / 1_000_000.0,
        "wdl_loss_mean": row.mean_wdl_loss_millionths / 1_000_000.0,
        "wdl_loss_p90": row.p90_wdl_loss_millionths / 1_000_000.0,
    }
    for threshold, count in zip(
        row.wdl_loss_thresholds, row.wdl_loss_threshold_counts
    ):
        values[f"wdl_loss_ge_{threshold}_rate"] = count / move_count
    if row.mean_centipawn_loss is not None:
        assert row.max_centipawn_loss is not None
        values["centipawn_loss_mean_pawns"] = row.mean_centipawn_loss / 100.0
        values["centipawn_loss_max_pawns"] = row.max_centipawn_loss / 100.0
    return MappingProxyType(dict(sorted(values.items())))


def performance_rows_to_observations(
    rows: Iterable[ChronologicalPlayerPerformanceRow],
) -> tuple[PlayerGameObservation, ...]:
    """Convert postgame evidence without exposing it to the same game's features."""

    values = _require_rows(rows)
    output = []
    for row in values:
        output.append(
            PlayerGameObservation(
                source_game_id=row.source_game_id,
                tracked_player=row.username.casefold(),
                opponent=row.opponent_username.casefold(),
                color=PlayerColor(row.player_color),
                event_start_utc=row.start_time_utc,
                observed_at_utc=row.retrospective_features_eligible_at_utc,
                postgame_rating=float(row.player_rating_postgame_observed),
                opponent_postgame_rating=float(
                    row.opponent_rating_postgame_observed
                ),
                time_class=row.time_class,
                time_control=row.time_control,
                outcome=PlayerOutcome(row.player_outcome),
                performance_measurements=_performance_measurements(row),
            )
        )
    return tuple(output)


def _selected_model_features(
    snapshot: ChronologicalFeatureSnapshot,
) -> Mapping[str, float]:
    features = snapshot.numeric_features
    prefix = "history.time_class.w200"
    opponent_prefix = "history.opponent.w200"
    same_class_count = features[f"{prefix}.count"]
    opponent_count = features[f"{opponent_prefix}.count"]
    prior_strength = snapshot.compiler_config.head_to_head_prior_strength
    selected = {
        "pregame_is_white": features["target.is_white"],
        "prior_same_class_count_log1p": math.log1p(same_class_count),
        "prior_same_class_score_mean": features[f"{prefix}.score_mean"],
        "prior_same_class_wdl_loss_mean": features[
            f"{prefix}.performance.wdl_loss_mean.mean"
        ],
        "prior_same_class_severe_error_rate": features[
            f"{prefix}.performance.wdl_loss_ge_100000_rate.mean"
        ],
        "prior_same_class_missed_win_rate": features[
            f"{prefix}.performance.missed_winning_advantage_rate.mean"
        ],
        "prior_h2h_score_shrunk": (
            opponent_count
            * (features[f"{opponent_prefix}.score_mean"] - 0.5)
            / (opponent_count + prior_strength)
        ),
        "prior_h2h_weight": (
            opponent_count / (opponent_count + prior_strength)
        ),
    }
    return MappingProxyType(dict(sorted(selected.items())))


def build_player_research_inputs(
    rows: Iterable[ChronologicalPlayerPerformanceRow],
) -> PlayerResearchInputs:
    """Build the exact past-only input set for baseline/enriched comparison."""

    values = _require_rows(rows)
    observations = performance_rows_to_observations(values)
    compiler_config = FeatureCompilerConfig(
        performance_metric_names=PERFORMANCE_METRIC_NAMES
    )
    snapshots = compile_chronological_snapshots(
        observations, config=compiler_config
    )
    targets: list[ChronologicalMatchTarget] = []
    model_snapshots: list[PregameNumericSnapshot] = []
    for snapshot in snapshots:
        selected = _selected_model_features(snapshot)
        model_snapshot_id = semantic_id(
            "player-research-model-snapshot-v1",
            {
                "adapter_version": PLAYER_RESEARCH_ADAPTER_VERSION,
                "color": snapshot.color.value,
                "compiler_id": snapshot.compiler_id,
                "event_start_utc": utc_text(snapshot.event_start_utc),
                "feature_version": PLAYER_RESEARCH_FEATURE_VERSION,
                "features": dict(selected),
                "history_observation_ids": snapshot.history_observation_ids,
                "opponent": snapshot.opponent,
                "rating_observation_ids": snapshot.rating_observation_ids,
                "source_game_id": snapshot.source_game_id,
                "time_class": snapshot.time_class,
                "time_control": snapshot.time_control,
                "tracked_player": snapshot.tracked_player,
            },
        )
        targets.append(
            ChronologicalMatchTarget(
                match_id=snapshot.source_game_id,
                event_start_utc=snapshot.event_start_utc,
                side_a_competitor_id=(
                    f"chesscom:{snapshot.tracked_player.casefold()}:{snapshot.time_class}"
                ),
                side_b_competitor_id=(
                    f"chesscom:{snapshot.opponent.casefold()}:{snapshot.time_class}"
                ),
                outcome={
                    PlayerOutcome.WIN: Outcome.SIDE_A_WIN,
                    PlayerOutcome.DRAW: Outcome.DRAW,
                    PlayerOutcome.LOSS: Outcome.SIDE_B_WIN,
                }[snapshot.outcome],
                observed_at_utc=snapshot.observed_at_utc,
                session_id=None,
            )
        )
        model_snapshots.append(
            PregameNumericSnapshot(
                snapshot_id=model_snapshot_id,
                match_id=snapshot.source_game_id,
                as_of_utc=snapshot.event_start_utc,
                event_start_utc=snapshot.event_start_utc,
                numeric_features=selected,
            )
        )
    comparison_config = WalkForwardComparisonConfig(
        feature_specs=MODEL_FEATURE_SPECS,
        rating=RatingOnlyConfig(side_a_advantage=0.0),
    )
    first = values[0]
    run_provenance_by_id: dict[str, PlayerResearchRunProvenance] = {}
    for row in values:
        run_provenance_by_id.setdefault(
            row.run_id,
            PlayerResearchRunProvenance(
                run_id=row.run_id,
                bundle_id=row.bundle_id,
                json_acquisition_id=row.json_acquisition_id,
                pgn_acquisition_id=row.pgn_acquisition_id,
                json_source_retrieved_at_utc=row.json_source_retrieved_at_utc,
                pgn_source_retrieved_at_utc=row.pgn_source_retrieved_at_utc,
                analysis_recorded_at_utc=row.analysis_recorded_at_utc,
                features_available_at_utc=row.features_available_at_utc,
                strict_bundle_item_count=row.strict_bundle_item_count,
            ),
        )
    run_provenance = tuple(
        run_provenance_by_id[key] for key in sorted(run_provenance_by_id)
    )
    run_ids = tuple(sorted({row.run_id for row in values}))
    bundle_ids = tuple(sorted({row.bundle_id for row in values}))
    json_acquisition_ids = tuple(
        sorted({row.json_acquisition_id for row in values})
    )
    pgn_acquisition_ids = tuple(
        sorted({row.pgn_acquisition_id for row in values})
    )
    source_retrieved_at_utc = tuple(
        sorted(
            {
                row.json_source_retrieved_at_utc
                for row in values
            }
            | {
                row.pgn_source_retrieved_at_utc
                for row in values
            }
        )
    )
    analysis_recorded_at_utc = tuple(
        sorted({row.analysis_recorded_at_utc for row in values})
    )
    strict_bundle_item_counts = tuple(
        sorted(
            {
                (row.bundle_id, row.strict_bundle_item_count)
                for row in values
            }
        )
    )
    dataset_id = semantic_id(
        "player-research-dataset-v1",
        {
            "adapter_version": PLAYER_RESEARCH_ADAPTER_VERSION,
            "comparison_config": comparison_config.parameters(),
            "compiler_config": compiler_config.to_mapping(),
            "config_id": first.config_id,
            "source_adapter_version": first.source_adapter_version,
            "contract_version": first.contract_version,
            "bundle_ids": bundle_ids,
            "json_acquisition_ids": json_acquisition_ids,
            "pgn_acquisition_ids": pgn_acquisition_ids,
            "source_retrieved_at_utc": [
                utc_text(item) for item in source_retrieved_at_utc
            ],
            "analysis_recorded_at_utc": [
                utc_text(item) for item in analysis_recorded_at_utc
            ],
            "strict_bundle_item_counts": strict_bundle_item_counts,
            "engine_name": first.engine_name,
            "engine_author": first.engine_author,
            "engine_resolved_path": first.engine_resolved_path,
            "engine_adapter_version": first.engine_adapter_version,
            "engine_binary_sha256": first.engine_binary_sha256,
            "feature_version": PLAYER_RESEARCH_FEATURE_VERSION,
            "game_ids": [row.source_game_id for row in values],
            "observation_ids": [item.observation_id for item in observations],
            "resolved_snapshot_ids": [item.snapshot_id for item in snapshots],
            "hash_mebibytes": first.hash_mebibytes,
            "threads": first.threads,
            "node_limit": first.node_limit,
            "run_provenance": [
                {
                    "analysis_recorded_at_utc": utc_text(item.analysis_recorded_at_utc),
                    "bundle_id": item.bundle_id,
                    "features_available_at_utc": utc_text(item.features_available_at_utc),
                    "json_acquisition_id": item.json_acquisition_id,
                    "json_source_retrieved_at_utc": utc_text(
                        item.json_source_retrieved_at_utc
                    ),
                    "pgn_acquisition_id": item.pgn_acquisition_id,
                    "pgn_source_retrieved_at_utc": utc_text(
                        item.pgn_source_retrieved_at_utc
                    ),
                    "run_id": item.run_id,
                    "strict_bundle_item_count": item.strict_bundle_item_count,
                }
                for item in run_provenance
            ],
            "run_ids": run_ids,
            "thresholds": first.wdl_loss_thresholds,
            "winning_expectation_millionths": (
                first.winning_expectation_millionths
            ),
        },
    )
    return PlayerResearchInputs(
        dataset_id=dataset_id,
        tracked_player=first.username.casefold(),
        config_id=first.config_id,
        source_adapter_version=first.source_adapter_version,
        contract_version=first.contract_version,
        engine_name=first.engine_name,
        engine_author=first.engine_author,
        engine_resolved_path=first.engine_resolved_path,
        engine_binary_sha256=first.engine_binary_sha256,
        engine_adapter_version=first.engine_adapter_version,
        node_limit=first.node_limit,
        hash_mebibytes=first.hash_mebibytes,
        threads=first.threads,
        wdl_loss_thresholds=first.wdl_loss_thresholds,
        winning_expectation_millionths=first.winning_expectation_millionths,
        run_provenance=run_provenance,
        run_ids=run_ids,
        bundle_ids=bundle_ids,
        json_acquisition_ids=json_acquisition_ids,
        pgn_acquisition_ids=pgn_acquisition_ids,
        source_retrieved_at_utc=source_retrieved_at_utc,
        analysis_recorded_at_utc=analysis_recorded_at_utc,
        strict_bundle_item_counts=strict_bundle_item_counts,
        observations=observations,
        chronological_snapshots=snapshots,
        targets=tuple(targets),
        model_snapshots=tuple(model_snapshots),
        compiler_config=compiler_config,
        comparison_config=comparison_config,
    )


def _descriptive_group(
    kind: str,
    key: str,
    observations: tuple[PlayerGameObservation, ...],
) -> DescriptivePerformanceGroup:
    count = len(observations)
    cp = tuple(
        row.performance_measurements["centipawn_loss_mean_pawns"]
        for row in observations
        if "centipawn_loss_mean_pawns" in row.performance_measurements
    )
    return DescriptivePerformanceGroup(
        group_kind=kind,
        group_key=key,
        game_count=count,
        win_count=sum(row.outcome is PlayerOutcome.WIN for row in observations),
        draw_count=sum(row.outcome is PlayerOutcome.DRAW for row in observations),
        loss_count=sum(row.outcome is PlayerOutcome.LOSS for row in observations),
        mean_wdl_loss=(
            sum(row.performance_measurements["wdl_loss_mean"] for row in observations)
            / count
        ),
        mean_severe_error_rate=(
            sum(
                row.performance_measurements["wdl_loss_ge_100000_rate"]
                for row in observations
            )
            / count
        ),
        mean_missed_winning_advantage_rate=(
            sum(
                row.performance_measurements["missed_winning_advantage_rate"]
                for row in observations
            )
            / count
        ),
        centipawn_coverage_count=len(cp),
        mean_centipawn_loss_pawns=(sum(cp) / len(cp) if cp else None),
    )


def describe_player_performance(
    inputs: PlayerResearchInputs,
    *,
    opponent_limit: int = 20,
) -> tuple[DescriptivePerformanceGroup, ...]:
    """Return deterministic descriptive groups; never causal interpretations."""

    if not isinstance(inputs, PlayerResearchInputs):
        raise DomainValidationError("inputs must be PlayerResearchInputs")
    if (
        isinstance(opponent_limit, bool)
        or not isinstance(opponent_limit, int)
        or not 1 <= opponent_limit <= 100
    ):
        raise DomainValidationError("opponent_limit must be an integer from 1 to 100")
    observations = inputs.observations
    groups = [_descriptive_group("all", "all", observations)]
    for time_class in sorted({row.time_class for row in observations}):
        members = tuple(row for row in observations if row.time_class == time_class)
        groups.append(_descriptive_group("time_class", time_class, members))
    opponents = []
    for opponent in sorted({row.opponent for row in observations}):
        members = tuple(row for row in observations if row.opponent == opponent)
        opponents.append((opponent, members))
    opponents.sort(key=lambda item: (-len(item[1]), item[0]))
    groups.extend(
        _descriptive_group("opponent", opponent, members)
        for opponent, members in opponents[:opponent_limit]
    )
    return tuple(groups)


def research_input_summary(inputs: PlayerResearchInputs) -> dict[str, object]:
    """Small deterministic summary suitable for dry-run and CLI output."""

    return {
        "adapter_version": PLAYER_RESEARCH_ADAPTER_VERSION,
        "analyzed_game_count": len(inputs.observations),
        "claim_status": "descriptive_only_predictive_not_causal",
        "compiler_id": inputs.compiler_config.compiler_id,
        "config_id": inputs.config_id,
        "contract_version": inputs.contract_version,
        "dataset_id": inputs.dataset_id,
        "engine_adapter_version": inputs.engine_adapter_version,
        "engine_author": inputs.engine_author,
        "engine_binary_sha256": inputs.engine_binary_sha256,
        "engine_name": inputs.engine_name,
        "engine_resolved_path": inputs.engine_resolved_path,
        "feature_order": [item.name for item in MODEL_FEATURE_SPECS],
        "feature_version": PLAYER_RESEARCH_FEATURE_VERSION,
        "first_event_utc": utc_text(inputs.observations[0].event_start_utc),
        "hash_mebibytes": inputs.hash_mebibytes,
        "threads": inputs.threads,
        "last_event_utc": utc_text(inputs.observations[-1].event_start_utc),
        "node_limit": inputs.node_limit,
        "rating_policy": "internal_outcome_updated_only_after_observation",
        "run_provenance": [
            {
                "analysis_recorded_at_utc": utc_text(item.analysis_recorded_at_utc),
                "bundle_id": item.bundle_id,
                "features_available_at_utc": utc_text(item.features_available_at_utc),
                "json_acquisition_id": item.json_acquisition_id,
                "json_source_retrieved_at_utc": utc_text(
                    item.json_source_retrieved_at_utc
                ),
                "pgn_acquisition_id": item.pgn_acquisition_id,
                "pgn_source_retrieved_at_utc": utc_text(
                    item.pgn_source_retrieved_at_utc
                ),
                "run_id": item.run_id,
                "strict_bundle_item_count": item.strict_bundle_item_count,
            }
            for item in inputs.run_provenance
        ],
        "run_ids": list(inputs.run_ids),
        "bundle_ids": list(inputs.bundle_ids),
        "json_acquisition_ids": list(inputs.json_acquisition_ids),
        "pgn_acquisition_ids": list(inputs.pgn_acquisition_ids),
        "source_retrieved_at_utc": [
            utc_text(item) for item in inputs.source_retrieved_at_utc
        ],
        "analysis_recorded_at_utc": [
            utc_text(item) for item in inputs.analysis_recorded_at_utc
        ],
        "strict_bundle_item_counts": [
            {"bundle_id": bundle_id, "item_count": item_count}
            for bundle_id, item_count in inputs.strict_bundle_item_counts
        ],
        "source_rating_policy": "postgame_only_never_same_game_predictor",
        "source_adapter_version": inputs.source_adapter_version,
        "tracked_player": inputs.tracked_player,
        "wdl_loss_thresholds_millionths": list(inputs.wdl_loss_thresholds),
        "winning_expectation_millionths": inputs.winning_expectation_millionths,
    }


def _counts_mapping(report: WalkForwardModelReport) -> dict[str, int]:
    return {
        "evaluated_count": report.counts.evaluated_count,
        "final_fit_training_count": report.counts.final_fit_training_count,
        "forecast_count": report.counts.forecast_count,
        "input_target_count": report.counts.input_target_count,
        "terminal_unapplied_outcome_count": (
            report.counts.terminal_unapplied_outcome_count
        ),
        "unresolved_count": report.counts.unresolved_count,
    }


def _model_report_mapping(
    report: WalkForwardModelReport,
    *,
    include_forecasts: bool,
    targets_by_match: Mapping[str, ChronologicalMatchTarget],
) -> dict[str, object]:
    value: dict[str, object] = {
        "active_feature_order": list(report.active_feature_order),
        "blocked_summaries": [
            {
                "block_key": item.block_key,
                "block_kind": item.block_kind,
                "count": item.count,
                "mean_brier_score": item.mean_brier_score,
                "mean_log_loss": item.mean_log_loss,
            }
            for item in report.blocked_summaries
        ],
        "calibration": [
            {
                "bin_index": item.bin_index,
                "count": item.count,
                "empirical_frequency": item.empirical_frequency,
                "lower_bound": item.lower_bound,
                "mean_probability": item.mean_probability,
                "outcome_class": item.outcome_class.value,
                "upper_bound": item.upper_bound,
            }
            for item in report.calibration_bins
        ],
        "coefficients": [
            {
                "interpretation": item.interpretation,
                "outcome_class": item.outcome_class.value,
                "term": item.term,
                "value": item.value,
            }
            for item in report.final_coefficients
        ],
        "config_id": report.config_id,
        "config_parameters": [list(item) for item in report.config_parameters],
        "counts": _counts_mapping(report),
        "interpretation": report.interpretation,
        "label": report.label,
        "mean_brier_score": report.mean_brier_score,
        "mean_log_loss": report.mean_log_loss,
        "model_id": report.model_id,
    }
    if include_forecasts:
        value["forecasts"] = [
            {
                "as_of_utc": utc_text(item.as_of_utc),
                "actual_outcome": (
                    targets_by_match[item.match_id].outcome.value
                    if targets_by_match[item.match_id].outcome is not None
                    else None
                ),
                "audit": {
                    "active_feature_order": list(
                        item.audit.active_feature_order
                    ),
                    "config_id": item.audit.config_id,
                    "eligible_prior_outcome_count": (
                        item.audit.eligible_prior_outcome_count
                    ),
                    "eligible_prior_outcome_lineage_id": (
                        item.audit.eligible_prior_outcome_lineage_id
                    ),
                    "feature_values": [
                        {
                            "name": feature.name,
                            "raw_value": feature.raw_value,
                            "standardized_value": feature.standardized_value,
                        }
                        for feature in item.audit.feature_values
                    ],
                    "fit_training_count": item.audit.fit_training_count,
                    "fit_training_lineage_id": (
                        item.audit.fit_training_lineage_id
                    ),
                    "side_a_internal_rating": (
                        item.audit.side_a_internal_rating
                    ),
                    "side_b_internal_rating": (
                        item.audit.side_b_internal_rating
                    ),
                    "state_id": item.audit.state_id,
                },
                "event_start_utc": utc_text(item.event_start_utc),
                "forecast_id": item.forecast_id,
                "match_id": item.match_id,
                "model_id": item.model_id,
                "outcome_observed_at_utc": (
                    utc_text(targets_by_match[item.match_id].observed_at_utc)
                    if targets_by_match[item.match_id].observed_at_utc is not None
                    else None
                ),
                "probabilities": {
                    "draw": item.probabilities.draw,
                    "side_a_win": item.probabilities.side_a_win,
                    "side_b_win": item.probabilities.side_b_win,
                },
                "snapshot_id": item.snapshot_id,
            }
            for item in report.forecasts
        ]
    else:
        value["forecast_scores"] = [
            {
                "actual_outcome": (
                    targets_by_match[item.match_id].outcome.value
                    if targets_by_match[item.match_id].outcome is not None
                    else None
                ),
                "match_id": item.match_id,
                "probabilities": {
                    "draw": item.probabilities.draw,
                    "side_a_win": item.probabilities.side_a_win,
                    "side_b_win": item.probabilities.side_b_win,
                },
            }
            for item in report.forecasts
        ]
    return value


def _descriptive_mapping(item: DescriptivePerformanceGroup) -> dict[str, object]:
    return {
        "centipawn_coverage_count": item.centipawn_coverage_count,
        "draw_count": item.draw_count,
        "game_count": item.game_count,
        "group_key": item.group_key,
        "group_kind": item.group_kind,
        "loss_count": item.loss_count,
        "mean_centipawn_loss_pawns": item.mean_centipawn_loss_pawns,
        "mean_missed_winning_advantage_rate": (
            item.mean_missed_winning_advantage_rate
        ),
        "mean_severe_error_rate": item.mean_severe_error_rate,
        "mean_wdl_loss": item.mean_wdl_loss,
        "win_count": item.win_count,
    }


def _deep_freeze_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _deep_freeze_json(member) for key, member in value.items()}
        )
    if isinstance(value, list):
        return tuple(_deep_freeze_json(member) for member in value)
    return value


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(member) for key, member in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(member) for member in value]
    return value


def run_player_research(
    inputs: PlayerResearchInputs,
    *,
    strict_source_manifest: StrictSourceManifest | None = None,
    opponent_limit: int = 20,
) -> PlayerStudyResult:
    """Run and serialize the deterministic retrospective model comparison."""

    if not isinstance(inputs, PlayerResearchInputs):
        raise DomainValidationError("inputs must be PlayerResearchInputs")
    analyzed_count = len(inputs.observations)
    strict_source_game_count: int | None = None
    if strict_source_manifest is not None:
        if not isinstance(strict_source_manifest, StrictSourceManifest):
            raise DomainValidationError(
                "strict_source_manifest must be StrictSourceManifest"
            )
        if strict_source_manifest.tracked_player != inputs.tracked_player:
            raise DomainValidationError(
                "strict source manifest is for a different tracked player"
            )
        source_ids = set(strict_source_manifest.source_game_ids)
        analyzed_ids = {item.source_game_id for item in inputs.observations}
        if not analyzed_ids <= source_ids:
            raise DomainValidationError(
                "strict source manifest does not cover every analyzed game"
            )
        if strict_source_manifest.authority == STRICT_SOURCE_MANIFEST_AUTHORITY:
            strict_source_game_count = len(source_ids)
    comparison = compare_walk_forward_models(
        inputs.targets, inputs.model_snapshots, inputs.comparison_config
    )
    targets_by_match = {item.match_id: item for item in inputs.targets}
    descriptive = describe_player_performance(
        inputs, opponent_limit=opponent_limit
    )
    coverage: dict[str, object] = {
        "analyzed_game_count": analyzed_count,
        "engine_analyzed_subset_only": True,
        "representative_sample_claim": False,
        "rolling_window_unit": "prior_engine_analyzed_games",
        "strict_source_game_count": strict_source_game_count,
        "strict_source_manifest_authority": (
            strict_source_manifest.authority
            if strict_source_manifest is not None
            else None
        ),
        "strict_source_manifest_id": (
            strict_source_manifest.manifest_id
            if strict_source_manifest is not None
            else None
        ),
        "strict_source_manifest_game_ids": (
            list(strict_source_manifest.source_game_ids)
            if strict_source_manifest is not None
            else None
        ),
    }
    if strict_source_game_count is not None:
        coverage["analyzed_fraction"] = analyzed_count / strict_source_game_count
        coverage["coverage_status"] = (
            "complete"
            if analyzed_count == strict_source_game_count
            else "partial"
        )
    elif strict_source_manifest is not None:
        coverage["analyzed_fraction"] = None
        coverage["coverage_status"] = "caller_asserted_denominator"
    else:
        coverage["analyzed_fraction"] = None
        coverage["coverage_status"] = "denominator_unknown"
    descriptive_values = [_descriptive_mapping(item) for item in descriptive]
    terminal_unapplied_match_ids = sorted(
        {
            match_id
            for match_id, target in targets_by_match.items()
            if target.outcome is not None
        }
        - {item.match_id for item in comparison.training_lineage}
    )
    if len(terminal_unapplied_match_ids) != (
        comparison.rating_baseline.counts.terminal_unapplied_outcome_count
    ):
        raise DomainValidationError(
            "comparison terminal-outcome lineage is internally inconsistent"
        )
    report_id = semantic_id(
        "player-research-study-report-v1",
        {
            "comparison_report_id": comparison.report_id,
            "dataset_id": inputs.dataset_id,
            "descriptive_performance": descriptive_values,
            "opponent_limit": opponent_limit,
            "strict_source_manifest_id": (
                strict_source_manifest.manifest_id
                if strict_source_manifest is not None
                else None
            ),
        },
    )
    report: dict[str, object] = {
        "adapter_version": PLAYER_RESEARCH_ADAPTER_VERSION,
        "claim_status": "descriptive_only_predictive_not_causal",
        "comparison": {
            "claim_status": comparison.claim_status,
            "comparisons": [
                {
                    "claim_status": item.claim_status,
                    "comparison_model_id": item.comparison_model_id,
                    "interpretation": item.interpretation,
                    "label": item.label,
                    "mean_brier_change_vs_reference": (
                        item.mean_brier_change_vs_reference
                    ),
                    "mean_log_loss_change_vs_reference": (
                        item.mean_log_loss_change_vs_reference
                    ),
                    "reference_model_id": item.reference_model_id,
                }
                for item in comparison.comparisons
            ],
            "config_id": comparison.config_id,
            "enriched": _model_report_mapping(
                comparison.enriched,
                include_forecasts=True,
                targets_by_match=targets_by_match,
            ),
            "feature_family_ablations": [
                _model_report_mapping(
                    item,
                    include_forecasts=False,
                    targets_by_match=targets_by_match,
                )
                for item in comparison.feature_family_ablations
            ],
            "rating_baseline": _model_report_mapping(
                comparison.rating_baseline,
                include_forecasts=True,
                targets_by_match=targets_by_match,
            ),
            "report_id": comparison.report_id,
            "training_lineage": [
                {
                    "lineage_id": item.lineage_id,
                    "match_id": item.match_id,
                    "observation_batch_id": item.observation_batch_id,
                    "observed_at_utc": utc_text(item.observed_at_utc),
                    "outcome": item.outcome.value,
                    "prefix_count": item.prefix_count,
                    "previous_lineage_id": item.previous_lineage_id,
                }
                for item in comparison.training_lineage
            ],
            "terminal_unapplied_match_ids": terminal_unapplied_match_ids,
        },
        "coverage": coverage,
        "dataset_id": inputs.dataset_id,
        "descriptive_performance": descriptive_values,
        "feature_formulas": {
            "prior_h2h_score_shrunk": (
                "n * (prior_opponent_score_mean - 0.5) / (n + 20)"
            ),
            "prior_h2h_weight": "n / (n + 20)",
            "pregame_is_white": "1 if tracked player is white else 0",
            "prior_same_class_count_log1p": (
                "log1p(prior_same_time_class_engine_analyzed_count)"
            ),
            "prior_same_class_missed_win_rate": (
                "mean prior missed-winning-advantage count per move"
            ),
            "prior_same_class_score_mean": (
                "mean prior W=1,D=0.5,L=0 score in same time class"
            ),
            "prior_same_class_severe_error_rate": (
                "mean prior count of >=0.10 expected-score losses per move"
            ),
            "prior_same_class_wdl_loss_mean": (
                "mean prior mover-perspective expected-score loss"
            ),
        },
        "feature_order": [item.name for item in MODEL_FEATURE_SPECS],
        "feature_version": PLAYER_RESEARCH_FEATURE_VERSION,
        "interpretation_boundaries": [
            "retrospective_features_eligible_at=end is a counterfactual replay convention; Stockfish was actually computed at analysis_recorded_at, so this run does not prove the features were captured or available at the historical event.",
            "Chess.com archive ratings are postgame observations and never predict the same game.",
            "Model differences are historical predictive associations, not causes or trading edge.",
            "Partial engine coverage is not assumed representative of the strict source corpus.",
        ],
        "report_id": report_id,
        "schema": "esports-probability-lab/player-study-report/v1",
        "source_summary": research_input_summary(inputs),
        "targets": [
            {
                "event_start_utc": utc_text(item.event_start_utc),
                "match_id": item.match_id,
                "observed_at_utc": (
                    utc_text(item.observed_at_utc)
                    if item.observed_at_utc is not None
                    else None
                ),
                "outcome": item.outcome.value if item.outcome is not None else None,
                "session_id": item.session_id,
                "side_a_competitor_id": item.side_a_competitor_id,
                "side_b_competitor_id": item.side_b_competitor_id,
            }
            for item in inputs.targets
        ],
    }
    return PlayerStudyResult(
        inputs=inputs,
        comparison=comparison,
        report=_deep_freeze_json(report),
    )


def write_player_study_report(path: Path, result: PlayerStudyResult) -> int:
    """Atomically create one readable JSON report without overwriting."""

    if not isinstance(result, PlayerStudyResult):
        raise DomainValidationError("result must be PlayerStudyResult")
    destination = Path(path)
    parent = destination.parent
    if not parent.is_dir():
        raise DomainValidationError("report parent directory must already exist")
    if destination.exists() or destination.is_symlink():
        raise DomainValidationError("report output already exists")
    payload = (
        json.dumps(
            _thaw_json(result.report),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    temporary: str | None = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=parent
        )
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            raise DomainValidationError("report output already exists") from None
        return len(payload)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


__all__ = [
    "DescriptivePerformanceGroup",
    "MODEL_FEATURE_SPECS",
    "MAX_PLAYER_RESEARCH_GAMES",
    "MAX_STRICT_SOURCE_MANIFEST_GAMES",
    "PERFORMANCE_METRIC_NAMES",
    "PLAYER_RESEARCH_ADAPTER_VERSION",
    "PLAYER_RESEARCH_FEATURE_VERSION",
    "PlayerResearchInputs",
    "PlayerResearchRunProvenance",
    "PlayerStudyResult",
    "StrictSourceManifest",
    "STRICT_SOURCE_MANIFEST_AUTHORITY",
    "build_player_research_inputs",
    "describe_player_performance",
    "performance_rows_to_observations",
    "research_input_summary",
    "read_strict_source_manifest",
    "run_player_research",
    "write_player_study_report",
]
