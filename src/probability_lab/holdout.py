"""Locked retrospective temporal holdout workflow for player research.

June--July is used to choose one fixed feature variant.  August is replayed
chronologically with only that variant and the rating-only baseline.  The seal
is content-addressed and deliberately contains no holdout labels or scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from probability_lab.canonical import semantic_id
from probability_lab.chesscom import (
    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
)
from probability_lab.comparison import (
    NumericFeatureSpec,
    PregameNumericSnapshot,
    ProbabilityComparisonReport,
    WalkForwardComparisonConfig,
    WalkForwardForecast,
    WalkForwardModelReport,
    compare_walk_forward_models,
    replay_selected_walk_forward_variant,
)
from probability_lab.domain import (
    DomainValidationError,
    Outcome,
    parse_utc_text,
    require_nonempty,
    require_utc,
    utc_text,
)
from probability_lab.performance_evidence import ChronologicalPlayerPerformanceRow
from probability_lab.player_research import (
    MODEL_FEATURE_SPECS,
    PlayerResearchInputs,
    build_player_research_inputs,
)


HOLDOUT_SEAL_SCHEMA = "esports-probability-lab/player-holdout-seal/v1"
HOLDOUT_REPORT_SCHEMA = "esports-probability-lab/player-holdout-report/v1"
HOLDOUT_PROTOCOL_VERSION = "locked-retrospective-temporal-holdout-v1"
BOOTSTRAP_ALGORITHM = "sha256-counter-utc-day-paired-v1"
BOOTSTRAP_REPLICATES = 10_000
MAX_HOLDOUT_FILE_BYTES = 16 * 1024 * 1024
MAX_SEALED_SOURCE_FILES = 128
MAX_SEALED_SOURCE_FILE_BYTES = 4 * 1024 * 1024
MAX_SEALED_SOURCE_TOTAL_BYTES = 32 * 1024 * 1024
MINIMUM_PROTOCOL_HOLDOUT_GAMES = 100

_OUTCOMES = (Outcome.SIDE_A_WIN, Outcome.DRAW, Outcome.SIDE_B_WIN)
_LINEAGE_ROOT = semantic_id("training-lineage-root-v1", {"training_count": 0})
_NORMALIZED_GAME_ID_PREFIX = "chesscom-json-game-row-v1:"


def _deep_freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType(
            {str(key): _deep_freeze(member) for key, member in value.items()}
        )
    if isinstance(value, list):
        return tuple(_deep_freeze(member) for member in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw(member) for key, member in value.items()}
    if isinstance(value, tuple):
        return [_thaw(member) for member in value]
    return value


@dataclass(frozen=True, slots=True)
class TemporalHoldoutWindows:
    development_start_utc: datetime
    holdout_start_utc: datetime
    holdout_end_utc: datetime

    def __post_init__(self) -> None:
        for name in (
            "development_start_utc",
            "holdout_start_utc",
            "holdout_end_utc",
        ):
            require_utc(getattr(self, name), name)
        if not (
            self.development_start_utc
            < self.holdout_start_utc
            < self.holdout_end_utc
        ):
            raise DomainValidationError(
                "holdout windows must be ordered, non-empty UTC half-open intervals"
            )

    def mapping(self) -> dict[str, str]:
        return {
            "development_start_utc": utc_text(self.development_start_utc),
            "holdout_start_utc": utc_text(self.holdout_start_utc),
            "holdout_end_utc": utc_text(self.holdout_end_utc),
            "interval_semantics": "half_open_event_start_utc",
        }


@dataclass(frozen=True, slots=True)
class StrictBundleGameEvidence:
    bundle_id: str
    source_game_id: str
    json_acquisition_id: str
    pgn_acquisition_id: str
    normalized_hash: str
    end_time_utc: str


@dataclass(frozen=True, slots=True)
class StrictBundleGameManifest:
    tracked_player: str
    bundle_ids: tuple[str, ...]
    bundle_months: tuple[tuple[str, int, int], ...]
    json_acquisition_ids: tuple[str, ...]
    pgn_acquisition_ids: tuple[str, ...]
    games: tuple[StrictBundleGameEvidence, ...]

    def __post_init__(self) -> None:
        player = require_nonempty(self.tracked_player, "tracked_player").casefold()
        object.__setattr__(self, "tracked_player", player)
        for field_name in (
            "bundle_ids",
            "json_acquisition_ids",
            "pgn_acquisition_ids",
        ):
            values = tuple(sorted(getattr(self, field_name)))
            if not values or len(set(values)) != len(values):
                raise DomainValidationError(
                    f"strict bundle manifest {field_name} must be non-empty and unique"
                )
            for value in values:
                require_nonempty(value, field_name)
            object.__setattr__(self, field_name, values)
        bundle_months = tuple(sorted(self.bundle_months))
        if (
            not bundle_months
            or len({item[0] for item in bundle_months}) != len(bundle_months)
            or {item[0] for item in bundle_months} != set(self.bundle_ids)
        ):
            raise DomainValidationError(
                "strict bundle manifest month lineage is incomplete or duplicated"
            )
        for bundle_id, year, month in bundle_months:
            require_nonempty(bundle_id, "bundle_months bundle_id")
            if (
                isinstance(year, bool)
                or not isinstance(year, int)
                or isinstance(month, bool)
                or not isinstance(month, int)
                or not 2000 <= year <= 2200
                or not 1 <= month <= 12
            ):
                raise DomainValidationError("strict bundle manifest month is invalid")
        object.__setattr__(self, "bundle_months", bundle_months)
        games = tuple(sorted(self.games, key=lambda item: item.source_game_id))
        if not games or len({item.source_game_id for item in games}) != len(games):
            raise DomainValidationError(
                "strict bundle manifest games must be non-empty and unique"
            )
        for item in games:
            if item.bundle_id not in self.bundle_ids:
                raise DomainValidationError("strict game refers to an unlisted bundle")
            if item.json_acquisition_id not in self.json_acquisition_ids:
                raise DomainValidationError(
                    "strict game refers to an unlisted JSON acquisition"
                )
            if item.pgn_acquisition_id not in self.pgn_acquisition_ids:
                raise DomainValidationError(
                    "strict game refers to an unlisted PGN acquisition"
                )
            normalized_digest = item.normalized_hash.removeprefix(
                _NORMALIZED_GAME_ID_PREFIX
            )
            if (
                not item.normalized_hash.startswith(_NORMALIZED_GAME_ID_PREFIX)
                or len(normalized_digest) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in normalized_digest
                )
            ):
                raise DomainValidationError("strict game normalized hash is invalid")
            parse_utc_text(item.end_time_utc, "strict game end_time_utc")
        object.__setattr__(self, "games", games)

    @property
    def source_game_ids(self) -> tuple[str, ...]:
        return tuple(item.source_game_id for item in self.games)

    @property
    def manifest_id(self) -> str:
        return semantic_id("strict-bundle-game-manifest-v1", self.mapping())

    def mapping(self) -> dict[str, object]:
        return {
            "authority": "exact_validated_chesscom_v3_bundles",
            "bundle_ids": list(self.bundle_ids),
            "bundle_months": [
                {"bundle_id": bundle_id, "month": month, "year": year}
                for bundle_id, year, month in self.bundle_months
            ],
            "games": [
                {
                    "bundle_id": item.bundle_id,
                    "end_time_utc": item.end_time_utc,
                    "json_acquisition_id": item.json_acquisition_id,
                    "normalized_hash": item.normalized_hash,
                    "pgn_acquisition_id": item.pgn_acquisition_id,
                    "source_game_id": item.source_game_id,
                }
                for item in self.games
            ],
            "json_acquisition_ids": list(self.json_acquisition_ids),
            "pgn_acquisition_ids": list(self.pgn_acquisition_ids),
            "tracked_player": self.tracked_player,
        }


@dataclass(frozen=True, slots=True)
class PlayerHoldoutSeal:
    payload: Mapping[str, object]

    @property
    def seal_id(self) -> str:
        return str(self.payload["seal_id"])


@dataclass(frozen=True, slots=True)
class PlayerHoldoutEvaluation:
    seal: PlayerHoldoutSeal
    replay: ProbabilityComparisonReport
    report: Mapping[str, object]


def read_strict_bundle_game_manifest(
    database_path: Path,
    *,
    username: str,
    bundle_ids: Sequence[str],
    max_rows: int = 2_000,
) -> StrictBundleGameManifest:
    """Read an exact, bounded validated-v3 bundle manifest without writes."""

    player = require_nonempty(username, "username").casefold()
    bundles = tuple(sorted(require_nonempty(item, "bundle_id") for item in bundle_ids))
    if not bundles or len(set(bundles)) != len(bundles):
        raise DomainValidationError("bundle_ids must be a non-empty unique collection")
    if len(bundles) > 100:
        raise DomainValidationError("strict bundle manifest has too many bundle IDs")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 1 <= max_rows <= 2_000:
        raise DomainValidationError("strict bundle manifest max_rows is outside the bound")
    path = Path(database_path)
    if not path.is_file():
        raise DomainValidationError(f"ledger does not exist: {path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    placeholders = ", ".join("?" for _ in bundles)
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        try:
            rows = connection.execute(
                f"""
                SELECT b.bundle_id, b.username, b.year, b.month,
                       b.json_acquisition_id,
                       b.pgn_acquisition_id, c.source_game_id,
                       j.normalized_hash, j.end_time_utc
                FROM chesscom_month_bundles_v3 AS b
                JOIN chesscom_month_bundle_games_v3 AS c
                  ON c.bundle_id = b.bundle_id
                JOIN chesscom_month_json_games_v2 AS j
                  ON j.acquisition_id = b.json_acquisition_id
                 AND j.parser_version = b.json_parser_version
                 AND j.source_game_id = c.source_game_id
                WHERE b.bundle_id IN ({placeholders})
                  AND b.username = ? COLLATE NOCASE
                  AND b.trust_contract_version = ?
                  AND c.json_mainline_hash = c.pgn_mainline_hash
                  AND c.json_rules = 'chess'
                  AND c.json_variant_semantics <> 'nonstandard'
                  AND c.pgn_variant_semantics <> 'nonstandard'
                  AND EXISTS (
                      SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                      WHERE a.bundle_id = b.bundle_id
                        AND a.disposition = 'validated'
                        AND a.assessor_version = ?
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM chesscom_month_bundle_assessments_v3 AS a
                      WHERE a.bundle_id = b.bundle_id
                        AND a.disposition = 'divergent'
                  )
                ORDER BY b.bundle_id, c.source_game_id
                LIMIT ?
                """,
                (
                    *bundles,
                    player,
                    CHESSCOM_STRICT_BUNDLE_CONTRACT_VERSION,
                    CHESSCOM_STRICT_BUNDLE_ASSESSOR_VERSION,
                    max_rows + 1,
                ),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise DomainValidationError(
                "ledger has no exact Chess.com v3 bundle evidence"
            ) from exc
    if len(rows) > max_rows:
        raise DomainValidationError("strict bundle manifest exceeds the row bound")
    resolved_bundles = {str(row["bundle_id"]) for row in rows}
    if resolved_bundles != set(bundles):
        raise DomainValidationError(
            "strict bundle manifest did not resolve every requested bundle"
        )
    by_game: dict[str, StrictBundleGameEvidence] = {}
    for row in rows:
        game = StrictBundleGameEvidence(
            bundle_id=str(row["bundle_id"]),
            source_game_id=str(row["source_game_id"]),
            json_acquisition_id=str(row["json_acquisition_id"]),
            pgn_acquisition_id=str(row["pgn_acquisition_id"]),
            normalized_hash=str(row["normalized_hash"]),
            end_time_utc=str(row["end_time_utc"]),
        )
        previous = by_game.setdefault(game.source_game_id, game)
        if previous != game:
            raise DomainValidationError(
                "strict bundles contain a duplicate or conflicting game identity"
            )
    return StrictBundleGameManifest(
        tracked_player=player,
        bundle_ids=bundles,
        bundle_months=tuple(
            sorted(
                {
                    (str(row["bundle_id"]), int(row["year"]), int(row["month"]))
                    for row in rows
                }
            )
        ),
        json_acquisition_ids=tuple(
            sorted({str(row["json_acquisition_id"]) for row in rows})
        ),
        pgn_acquisition_ids=tuple(
            sorted({str(row["pgn_acquisition_id"]) for row in rows})
        ),
        games=tuple(by_game.values()),
    )


def partition_player_research_rows(
    rows: Iterable[ChronologicalPlayerPerformanceRow],
    windows: TemporalHoldoutWindows,
    *,
    allow_outside: bool = False,
) -> tuple[
    tuple[ChronologicalPlayerPerformanceRow, ...],
    tuple[ChronologicalPlayerPerformanceRow, ...],
]:
    if not isinstance(windows, TemporalHoldoutWindows):
        raise DomainValidationError("windows must be TemporalHoldoutWindows")
    development: list[ChronologicalPlayerPerformanceRow] = []
    holdout: list[ChronologicalPlayerPerformanceRow] = []
    outside: list[str] = []
    for row in rows:
        if not isinstance(row, ChronologicalPlayerPerformanceRow):
            raise DomainValidationError("holdout rows have the wrong type")
        event = row.start_time_utc
        if windows.development_start_utc <= event < windows.holdout_start_utc:
            development.append(row)
        elif windows.holdout_start_utc <= event < windows.holdout_end_utc:
            holdout.append(row)
        else:
            outside.append(row.source_game_id)
    if outside and not allow_outside:
        raise DomainValidationError(
            "selected performance rows include games outside the sealed windows"
        )
    key = lambda row: (row.start_time_utc, row.end_time_utc, row.source_game_id)
    return tuple(sorted(development, key=key)), tuple(sorted(holdout, key=key))


def _source_code_digests() -> dict[str, str]:
    """Bind every imported package module from the actual executing package."""

    root = Path(__file__).parent
    paths = tuple(sorted(root.glob("*.py"), key=lambda item: item.name))
    if not paths or len(paths) > MAX_SEALED_SOURCE_FILES:
        raise DomainValidationError("holdout source package file count is outside bounds")
    output: dict[str, str] = {}
    total_bytes = 0
    for path in paths:
        name = path.name
        if not path.is_file() or path.is_symlink():
            raise DomainValidationError(f"holdout source file is unavailable: {name}")
        size = path.stat().st_size
        if size > MAX_SEALED_SOURCE_FILE_BYTES:
            raise DomainValidationError(f"holdout source file is too large: {name}")
        total_bytes += size
        if total_bytes > MAX_SEALED_SOURCE_TOTAL_BYTES:
            raise DomainValidationError("holdout source package exceeds the byte bound")
        output[f"probability_lab/{name}"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return dict(sorted(output.items()))


def _require_exact_coverage(
    rows: Sequence[ChronologicalPlayerPerformanceRow],
    manifest: StrictBundleGameManifest,
    *,
    partition: str,
) -> None:
    analyzed = {row.source_game_id for row in rows}
    source = set(manifest.source_game_ids)
    if analyzed != source:
        missing = len(source - analyzed)
        extra = len(analyzed - source)
        raise DomainValidationError(
            f"{partition} coverage is not exact (missing={missing}, extra={extra})"
        )
    row_bundles = {row.bundle_id for row in rows}
    if row_bundles != set(manifest.bundle_ids):
        raise DomainValidationError(f"{partition} bundle provenance is not exact")
    if {row.json_acquisition_id for row in rows} != set(manifest.json_acquisition_ids):
        raise DomainValidationError(f"{partition} JSON acquisition provenance differs")
    if {row.pgn_acquisition_id for row in rows} != set(manifest.pgn_acquisition_ids):
        raise DomainValidationError(f"{partition} PGN acquisition provenance differs")
    expected_lineage = {
        item.source_game_id: (
            item.bundle_id,
            item.json_acquisition_id,
            item.pgn_acquisition_id,
            item.end_time_utc,
        )
        for item in manifest.games
    }
    actual_lineage = {
        row.source_game_id: (
            row.bundle_id,
            row.json_acquisition_id,
            row.pgn_acquisition_id,
            utc_text(row.end_time_utc),
        )
        for row in rows
    }
    if actual_lineage != expected_lineage:
        raise DomainValidationError(f"{partition} per-game source lineage differs")


def _window_months(start: datetime, end: datetime) -> set[tuple[int, int]]:
    cursor = datetime(start.year, start.month, 1, tzinfo=start.tzinfo)
    output: set[tuple[int, int]] = set()
    while cursor < end:
        output.add((cursor.year, cursor.month))
        if cursor.month == 12:
            cursor = datetime(cursor.year + 1, 1, 1, tzinfo=cursor.tzinfo)
        else:
            cursor = datetime(
                cursor.year, cursor.month + 1, 1, tzinfo=cursor.tzinfo
            )
    return output


def _require_window_month_coverage(
    manifest: StrictBundleGameManifest,
    *,
    start: datetime,
    end: datetime,
    partition: str,
) -> None:
    expected = _window_months(start, end)
    actual = {(year, month) for _, year, month in manifest.bundle_months}
    if actual != expected:
        raise DomainValidationError(
            f"{partition} source bundles do not cover every declared calendar month"
        )


def _inputs_identity(inputs: PlayerResearchInputs) -> dict[str, object]:
    return {
        "analysis_recorded_at_utc": [
            utc_text(item) for item in inputs.analysis_recorded_at_utc
        ],
        "bundle_ids": list(inputs.bundle_ids),
        "config_id": inputs.config_id,
        "dataset_id": inputs.dataset_id,
        "game_ids": [item.source_game_id for item in inputs.observations],
        "json_acquisition_ids": list(inputs.json_acquisition_ids),
        "observation_ids": [item.observation_id for item in inputs.observations],
        "pgn_acquisition_ids": list(inputs.pgn_acquisition_ids),
        "resolved_snapshot_ids": [
            item.snapshot_id for item in inputs.chronological_snapshots
        ],
        "run_ids": list(inputs.run_ids),
        "source_retrieved_at_utc": [
            utc_text(item) for item in inputs.source_retrieved_at_utc
        ],
        "strict_bundle_item_counts": [list(item) for item in inputs.strict_bundle_item_counts],
    }


def _model_metrics(report: WalkForwardModelReport) -> dict[str, object]:
    return {
        "active_feature_order": list(report.active_feature_order),
        "mean_brier_score": report.mean_brier_score,
        "mean_log_loss": report.mean_log_loss,
        "model_id": report.model_id,
        "model_config_id": report.config_id,
        "variant_label": report.label,
    }


def _choose_development_variant(
    comparison: ProbabilityComparisonReport,
) -> WalkForwardModelReport:
    candidates = (comparison.enriched, *comparison.feature_family_ablations)
    if any(
        item.mean_log_loss is None or item.mean_brier_score is None
        for item in candidates
    ):
        raise DomainValidationError("development candidates require resolved scores")
    return min(
        candidates,
        key=lambda item: (
            float(item.mean_log_loss),
            float(item.mean_brier_score),
            item.label,
        ),
    )


def _lineage_boundary(
    inputs: PlayerResearchInputs, cutoff_utc: datetime
) -> tuple[int, str]:
    require_utc(cutoff_utc, "cutoff_utc")
    eligible = sorted(
        (
            target
            for target in inputs.targets
            if target.outcome is not None
            and target.observed_at_utc is not None
            and target.observed_at_utc < cutoff_utc
        ),
        key=lambda item: (item.observed_at_utc, item.match_id),
    )
    if len(eligible) != len(inputs.targets):
        raise DomainValidationError(
            "every development outcome must be observable before holdout start"
        )
    previous = _LINEAGE_ROOT
    index = 0
    prefix_count = 0
    while index < len(eligible):
        observed_at = eligible[index].observed_at_utc
        assert observed_at is not None
        end = index + 1
        while end < len(eligible) and eligible[end].observed_at_utc == observed_at:
            end += 1
        members = eligible[index:end]
        batch_id = semantic_id(
            "training-observation-batch-v1",
            {
                "match_ids": [item.match_id for item in members],
                "observed_at_utc": utc_text(observed_at),
            },
        )
        for target in members:
            assert target.outcome is not None
            prefix_count += 1
            previous = semantic_id(
                "training-lineage-step-v1",
                {
                    "match_id": target.match_id,
                    "observation_batch_id": batch_id,
                    "observed_at_utc": utc_text(observed_at),
                    "outcome": target.outcome.value,
                    "prefix_count": prefix_count,
                    "previous_lineage_id": previous,
                },
            )
        index = end
    return prefix_count, previous


def seal_player_holdout(
    development_rows: Iterable[ChronologicalPlayerPerformanceRow],
    *,
    source_manifest: StrictBundleGameManifest,
    windows: TemporalHoldoutWindows,
    sealed_at_utc: datetime,
    selected_variant_label: str | None = None,
) -> PlayerHoldoutSeal:
    """Choose one variant using development data and create an immutable seal."""

    require_utc(sealed_at_utc, "sealed_at_utc")
    development, holdout = partition_player_research_rows(
        development_rows, windows
    )
    if holdout:
        raise DomainValidationError("a holdout seal cannot contain holdout games")
    if not development:
        raise DomainValidationError("a holdout seal requires development games")
    _require_exact_coverage(
        development, source_manifest, partition="development"
    )
    _require_window_month_coverage(
        source_manifest,
        start=windows.development_start_utc,
        end=windows.holdout_start_utc,
        partition="development",
    )
    inputs = build_player_research_inputs(development)
    if sealed_at_utc < max(inputs.analysis_recorded_at_utc):
        raise DomainValidationError(
            "holdout seal time predates development analysis"
        )
    if inputs.tracked_player != source_manifest.tracked_player:
        raise DomainValidationError("development source manifest is for another player")
    comparison = compare_walk_forward_models(
        inputs.targets, inputs.model_snapshots, inputs.comparison_config
    )
    automatically_selected = _choose_development_variant(comparison)
    candidates_by_label = {
        item.label: item
        for item in (comparison.enriched, *comparison.feature_family_ablations)
    }
    if selected_variant_label is None:
        selected = automatically_selected
        selection_order = "minimum_development_log_loss_then_brier_then_label"
    else:
        requested = require_nonempty(
            selected_variant_label, "selected_variant_label"
        )
        if requested not in candidates_by_label:
            raise DomainValidationError(
                "selected variant was not one of the development-only candidates"
            )
        selected = candidates_by_label[requested]
        selection_order = "explicit_choice_from_sealed_development_only_metrics"
    active_specs = tuple(
        spec
        for spec in MODEL_FEATURE_SPECS
        if spec.name in selected.active_feature_order
    )
    if tuple(item.name for item in active_specs) != selected.active_feature_order:
        raise DomainValidationError("selected development feature order is inconsistent")
    lineage_count, lineage_id = _lineage_boundary(
        inputs, windows.holdout_start_utc
    )
    development_lineage_ids = {
        item.match_id for item in comparison.training_lineage
    }
    terminal_unapplied_ids = sorted(
        {item.match_id for item in inputs.targets} - development_lineage_ids
    )
    candidate_metrics = sorted(
        (
            _model_metrics(item)
            for item in (comparison.enriched, *comparison.feature_family_ablations)
        ),
        key=lambda item: str(item["variant_label"]),
    )
    base: dict[str, object] = {
        "bootstrap_protocol": {
            "algorithm_id": BOOTSTRAP_ALGORITHM,
            "block": "non_overlapping_utc_day",
            "confidence_interval": "95_percent_nearest_rank",
            "paired": True,
            "replicate_count": BOOTSTRAP_REPLICATES,
            "seed_material": "seal_id_plus_exact_holdout_evidence_id",
        },
        "claim_status": "locked_retrospective_not_prospective",
        "development": {
            "candidate_metrics": candidate_metrics,
            "comparison_report_id": comparison.report_id,
            "development_only_replay_boundary": {
                "final_fit_training_count": len(comparison.training_lineage),
                "last_applied_lineage_id": (
                    comparison.training_lineage[-1].lineage_id
                    if comparison.training_lineage
                    else _LINEAGE_ROOT
                ),
                "terminal_unapplied_match_ids": terminal_unapplied_ids,
            },
            "identity": _inputs_identity(inputs),
            "lineage_at_holdout_start": {
                "lineage_id": lineage_id,
                "training_count": lineage_count,
            },
            "source_manifest": source_manifest.mapping(),
            "source_manifest_id": source_manifest.manifest_id,
        },
        "metric_pass_protocol": {
            "coverage_required": "exact_for_observed_holdout_source_snapshot",
            "minimum_holdout_game_count": MINIMUM_PROTOCOL_HOLDOUT_GAMES,
            "minimum_utc_day_blocks": 2,
            "primary_metric": "mean_log_loss_selected_minus_baseline",
            "primary_observed_threshold": "less_than_zero",
            "primary_bootstrap_upper_95_threshold": "less_than_zero",
            "secondary_metric": "mean_brier_selected_minus_baseline",
            "secondary_observed_threshold": "less_than_or_equal_to_zero",
        },
        "protocol_version": HOLDOUT_PROTOCOL_VERSION,
        "schema": HOLDOUT_SEAL_SCHEMA,
        "sealed_at_utc": utc_text(sealed_at_utc),
        "sealed_at_semantics": "operator_asserted_retrospective_lock_time_not_proof_of_prior_unseen_labels",
        "selected_variant": {
            "active_feature_specs": [
                {"family": item.family, "name": item.name} for item in active_specs
            ],
            "model_config_id": selected.config_id,
            "model_id": selected.model_id,
            "automatic_best_variant_label": automatically_selected.label,
            "selection_order": selection_order,
            "variant_label": selected.label,
        },
        "source_code_sha256": _source_code_digests(),
        "tracked_player": inputs.tracked_player,
        "windows": windows.mapping(),
    }
    seal_id = semantic_id("player-holdout-seal-v1", base)
    payload = {**base, "seal_id": seal_id}
    _validate_holdout_seal_payload(payload)
    return PlayerHoldoutSeal(_deep_freeze(payload))  # type: ignore[arg-type]


def _selected_specs(seal: PlayerHoldoutSeal) -> tuple[NumericFeatureSpec, ...]:
    selected = seal.payload.get("selected_variant")
    if not isinstance(selected, Mapping):
        raise DomainValidationError("holdout seal selected_variant is malformed")
    raw_specs = selected.get("active_feature_specs")
    if not isinstance(raw_specs, tuple):
        raise DomainValidationError("holdout seal active feature specs are malformed")
    specs: list[NumericFeatureSpec] = []
    for item in raw_specs:
        if not isinstance(item, Mapping) or set(item) != {"family", "name"}:
            raise DomainValidationError("holdout seal feature spec is malformed")
        specs.append(NumericFeatureSpec(str(item["name"]), str(item["family"])))
    expected_by_name = {item.name: item for item in MODEL_FEATURE_SPECS}
    if any(expected_by_name.get(item.name) != item for item in specs):
        raise DomainValidationError("holdout seal contains an unknown feature contract")
    if len({item.name for item in specs}) != len(specs):
        raise DomainValidationError("holdout seal contains duplicate features")
    label = str(selected.get("variant_label"))
    expected = tuple(MODEL_FEATURE_SPECS)
    if label == "enriched_all_features":
        expected_active = expected
    elif label.startswith("ablation_without:"):
        family = label.split(":", 1)[1]
        expected_active = tuple(item for item in expected if item.family != family)
        if len(expected_active) == len(expected):
            raise DomainValidationError("holdout seal names an unknown ablation family")
    else:
        raise DomainValidationError("holdout seal selected variant label is unsupported")
    if tuple(specs) != expected_active:
        raise DomainValidationError("holdout seal label and feature set disagree")
    return tuple(specs)


def _seal_windows(seal: PlayerHoldoutSeal) -> TemporalHoldoutWindows:
    value = seal.payload.get("windows")
    if not isinstance(value, Mapping):
        raise DomainValidationError("holdout seal windows are malformed")
    if set(value) != {
        "development_start_utc",
        "holdout_start_utc",
        "holdout_end_utc",
        "interval_semantics",
    } or value["interval_semantics"] != "half_open_event_start_utc":
        raise DomainValidationError("holdout seal window contract is unsupported")
    return TemporalHoldoutWindows(
        parse_utc_text(str(value["development_start_utc"]), "development_start_utc"),
        parse_utc_text(str(value["holdout_start_utc"]), "holdout_start_utc"),
        parse_utc_text(str(value["holdout_end_utc"]), "holdout_end_utc"),
    )


def _project_snapshots(
    inputs: PlayerResearchInputs, specs: tuple[NumericFeatureSpec, ...]
) -> tuple[PregameNumericSnapshot, ...]:
    names = tuple(item.name for item in specs)
    return tuple(
        PregameNumericSnapshot(
            snapshot_id=item.snapshot_id,
            match_id=item.match_id,
            as_of_utc=item.as_of_utc,
            event_start_utc=item.event_start_utc,
            numeric_features={name: item.numeric_features[name] for name in names},
        )
        for item in inputs.model_snapshots
    )


def _losses(
    report: WalkForwardModelReport,
    targets: Mapping[str, object],
    holdout_ids: set[str],
) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    for forecast in report.forecasts:
        if forecast.match_id not in holdout_ids:
            continue
        target = targets[forecast.match_id]
        outcome = getattr(target, "outcome")
        if outcome not in _OUTCOMES:
            raise DomainValidationError("holdout target has no resolved outcome")
        probabilities = forecast.probabilities.ordered()
        actual_index = _OUTCOMES.index(outcome)
        brier = sum(
            (value - (1.0 if index == actual_index else 0.0)) ** 2
            for index, value in enumerate(probabilities)
        )
        log_loss = -math.log(max(1e-15, probabilities[actual_index]))
        output[forecast.match_id] = {
            "brier": brier,
            "event_start_utc": utc_text(forecast.event_start_utc),
            "forecast": forecast,
            "log_loss": log_loss,
            "outcome": outcome.value,
        }
    if set(output) != holdout_ids:
        raise DomainValidationError("holdout replay did not forecast every holdout game")
    return output


def _mean(values: Iterable[float]) -> float:
    items = tuple(values)
    if not items:
        raise DomainValidationError("cannot summarize an empty metric")
    return sum(items) / len(items)


def _counter_index(seed_id: str, replicate: int, draw: int, bound: int) -> int:
    material = f"{BOOTSTRAP_ALGORITHM}\0{seed_id}\0{replicate}\0{draw}".encode()
    return int.from_bytes(hashlib.sha256(material).digest(), "big") % bound


def _nearest_rank(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(probability * len(ordered)))
    return ordered[rank - 1]


def _bootstrap(
    paired: Sequence[dict[str, object]], *, seal_id: str, evidence_id: str
) -> dict[str, object]:
    blocks: dict[str, list[dict[str, object]]] = {}
    for item in paired:
        day = str(item["event_start_utc"])[:10]
        blocks.setdefault(day, []).append(item)
    days = tuple(sorted(blocks))
    seed_id = semantic_id(
        "holdout-bootstrap-seed-v1",
        {"evidence_id": evidence_id, "seal_id": seal_id},
    )
    if len(days) < 2:
        return {
            "algorithm_id": BOOTSTRAP_ALGORITHM,
            "available": False,
            "day_count": len(days),
            "reason": "fewer_than_two_utc_day_blocks",
            "replicate_count": BOOTSTRAP_REPLICATES,
            "seed_id": seed_id,
        }
    brier_samples: list[float] = []
    log_samples: list[float] = []
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled: list[dict[str, object]] = []
        for draw in range(len(days)):
            sampled.extend(blocks[days[_counter_index(seed_id, replicate, draw, len(days))]])
        brier_samples.append(_mean(float(item["brier_delta"]) for item in sampled))
        log_samples.append(_mean(float(item["log_loss_delta"]) for item in sampled))
    def summary(values: Sequence[float]) -> dict[str, float]:
        return {
            "fraction_below_zero": sum(value < 0.0 for value in values) / len(values),
            "lower_95": _nearest_rank(values, 0.025),
            "upper_95": _nearest_rank(values, 0.975),
        }
    block_sizes = [len(blocks[day]) for day in days]
    return {
        "algorithm_id": BOOTSTRAP_ALGORITHM,
        "available": True,
        "brier_delta": summary(brier_samples),
        "day_count": len(days),
        "games_per_day_max": max(block_sizes),
        "games_per_day_min": min(block_sizes),
        "log_loss_delta": summary(log_samples),
        "replicate_count": BOOTSTRAP_REPLICATES,
        "seed_id": seed_id,
    }


def _calibration(
    losses: Mapping[str, Mapping[str, object]], *, bin_count: int = 10
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for outcome_index, outcome in enumerate(_OUTCOMES):
        for bin_index in range(bin_count):
            members: list[tuple[float, float]] = []
            for value in losses.values():
                forecast = value["forecast"]
                assert isinstance(forecast, WalkForwardForecast)
                probability = forecast.probabilities.ordered()[outcome_index]
                if min(int(probability * bin_count), bin_count - 1) == bin_index:
                    members.append(
                        (probability, 1.0 if value["outcome"] == outcome.value else 0.0)
                    )
            output.append(
                {
                    "bin_index": bin_index,
                    "count": len(members),
                    "empirical_frequency": (
                        _mean(item[1] for item in members) if members else None
                    ),
                    "mean_probability": (
                        _mean(item[0] for item in members) if members else None
                    ),
                    "outcome_class": outcome.value,
                }
            )
    return output


def _forecast_mapping(value: Mapping[str, object]) -> dict[str, object]:
    forecast = value["forecast"]
    assert isinstance(forecast, WalkForwardForecast)
    return {
        "audit": {
            "active_feature_order": list(forecast.audit.active_feature_order),
            "eligible_prior_outcome_count": forecast.audit.eligible_prior_outcome_count,
            "eligible_prior_outcome_lineage_id": forecast.audit.eligible_prior_outcome_lineage_id,
            "fit_training_count": forecast.audit.fit_training_count,
            "fit_training_lineage_id": forecast.audit.fit_training_lineage_id,
            "state_id": forecast.audit.state_id,
        },
        "brier_score": value["brier"],
        "event_start_utc": value["event_start_utc"],
        "forecast_id": forecast.forecast_id,
        "log_loss": value["log_loss"],
        "match_id": forecast.match_id,
        "outcome": value["outcome"],
        "probabilities": {
            "draw": forecast.probabilities.draw,
            "side_a_win": forecast.probabilities.side_a_win,
            "side_b_win": forecast.probabilities.side_b_win,
        },
        "snapshot_id": forecast.snapshot_id,
    }


def evaluate_player_holdout(
    all_rows: Iterable[ChronologicalPlayerPerformanceRow],
    *,
    seal: PlayerHoldoutSeal,
    development_source_manifest: StrictBundleGameManifest,
    holdout_source_manifest: StrictBundleGameManifest,
    evaluated_at_utc: datetime,
) -> PlayerHoldoutEvaluation:
    """Reconstruct development, replay both windows, and score holdout only."""

    if not isinstance(seal, PlayerHoldoutSeal):
        raise DomainValidationError("seal must be PlayerHoldoutSeal")
    require_utc(evaluated_at_utc, "evaluated_at_utc")
    windows = _seal_windows(seal)
    development, holdout = partition_player_research_rows(all_rows, windows)
    if not development or not holdout:
        raise DomainValidationError("holdout evaluation requires both partitions")
    _require_exact_coverage(
        development, development_source_manifest, partition="development"
    )
    _require_exact_coverage(holdout, holdout_source_manifest, partition="holdout")
    _require_window_month_coverage(
        development_source_manifest,
        start=windows.development_start_utc,
        end=windows.holdout_start_utc,
        partition="development",
    )
    _require_window_month_coverage(
        holdout_source_manifest,
        start=windows.holdout_start_utc,
        end=windows.holdout_end_utc,
        partition="holdout",
    )
    if development_source_manifest.tracked_player != seal.payload["tracked_player"]:
        raise DomainValidationError("development source player differs from seal")
    if holdout_source_manifest.tracked_player != seal.payload["tracked_player"]:
        raise DomainValidationError("holdout source player differs from seal")
    if _source_code_digests() != dict(seal.payload["source_code_sha256"]):
        raise DomainValidationError("holdout source-code digests differ from the seal")
    development_inputs = build_player_research_inputs(development)
    sealed_development = seal.payload["development"]
    if not isinstance(sealed_development, Mapping):
        raise DomainValidationError("holdout seal development section is malformed")
    if _inputs_identity(development_inputs) != _thaw(sealed_development["identity"]):
        raise DomainValidationError("development inputs or provenance differ from the seal")
    if development_source_manifest.manifest_id != sealed_development["source_manifest_id"]:
        raise DomainValidationError("development strict-source manifest differs from seal")

    combined_inputs = build_player_research_inputs((*development, *holdout))
    if evaluated_at_utc < max(
        item.features_available_at_utc for item in (*development, *holdout)
    ):
        raise DomainValidationError(
            "evaluation time predates the recorded availability of selected evidence"
        )
    sealed_identity = sealed_development["identity"]
    assert isinstance(sealed_identity, Mapping)
    development_count = len(development)
    if [item.source_game_id for item in combined_inputs.observations[:development_count]] != list(sealed_identity["game_ids"]):
        raise DomainValidationError("combined replay violates development game-prefix invariance")
    if [item.snapshot_id for item in combined_inputs.chronological_snapshots[:development_count]] != list(sealed_identity["resolved_snapshot_ids"]):
        raise DomainValidationError("combined replay violates development snapshot-prefix invariance")

    specs = _selected_specs(seal)
    selected_section = seal.payload["selected_variant"]
    assert isinstance(selected_section, Mapping)
    replay_config = WalkForwardComparisonConfig(
        feature_specs=specs,
        rating=combined_inputs.comparison_config.rating,
        online=combined_inputs.comparison_config.online,
        calibration_bin_count=combined_inputs.comparison_config.calibration_bin_count,
    )
    replay = replay_selected_walk_forward_variant(
        combined_inputs.targets,
        _project_snapshots(combined_inputs, specs),
        replay_config,
        selected_label=str(selected_section["variant_label"]),
    )
    if replay.feature_family_ablations:
        raise DomainValidationError("holdout replay unexpectedly ran an ablation")
    if replay.enriched.model_id != selected_section["model_id"] or replay.enriched.config_id != selected_section["model_config_id"]:
        raise DomainValidationError("frozen selected-model identity did not reconstruct")

    targets = {item.match_id: item for item in combined_inputs.targets}
    holdout_ids = {row.source_game_id for row in holdout}
    baseline = _losses(replay.rating_baseline, targets, holdout_ids)
    selected = _losses(replay.enriched, targets, holdout_ids)
    expected_boundary = sealed_development["lineage_at_holdout_start"]
    assert isinstance(expected_boundary, Mapping)
    first_id = min(holdout_ids, key=lambda item: targets[item].event_start_utc)
    first_audit = selected[first_id]["forecast"]
    assert isinstance(first_audit, WalkForwardForecast)
    if (
        first_audit.audit.fit_training_count != expected_boundary["training_count"]
        or first_audit.audit.fit_training_lineage_id != expected_boundary["lineage_id"]
    ):
        raise DomainValidationError("first holdout forecast does not start at sealed lineage")

    paired = []
    for match_id in sorted(holdout_ids, key=lambda item: targets[item].event_start_utc):
        paired.append(
            {
                "brier_delta": float(selected[match_id]["brier"]) - float(baseline[match_id]["brier"]),
                "event_start_utc": selected[match_id]["event_start_utc"],
                "log_loss_delta": float(selected[match_id]["log_loss"]) - float(baseline[match_id]["log_loss"]),
                "match_id": match_id,
            }
        )
    evidence_id = semantic_id(
        "holdout-evidence-v1",
        {
            "holdout_identity": _inputs_identity(build_player_research_inputs(holdout)),
            "source_manifest_id": holdout_source_manifest.manifest_id,
        },
    )
    bootstrap = _bootstrap(paired, seal_id=seal.seal_id, evidence_id=evidence_id)
    baseline_brier = _mean(float(item["brier"]) for item in baseline.values())
    selected_brier = _mean(float(item["brier"]) for item in selected.values())
    baseline_log = _mean(float(item["log_loss"]) for item in baseline.values())
    selected_log = _mean(float(item["log_loss"]) for item in selected.values())
    deltas = {
        "mean_brier_selected_minus_baseline": selected_brier - baseline_brier,
        "mean_log_loss_selected_minus_baseline": selected_log - baseline_log,
    }
    window_complete = (
        evaluated_at_utc >= windows.holdout_end_utc
        and min(item.pgn_source_retrieved_at_utc for item in holdout)
        >= windows.holdout_end_utc
        and min(item.json_source_retrieved_at_utc for item in holdout)
        >= windows.holdout_end_utc
    )
    status = (
        "locked_retrospective_final"
        if window_complete
        else "locked_retrospective_interim"
    )
    bootstrap_log = bootstrap.get("log_loss_delta")
    protocol_checks = {
        "bootstrap_available": bootstrap["available"] is True,
        "holdout_game_minimum": len(holdout) >= MINIMUM_PROTOCOL_HOLDOUT_GAMES,
        "observed_brier_not_worse": deltas["mean_brier_selected_minus_baseline"] <= 0.0,
        "observed_log_loss_better": deltas["mean_log_loss_selected_minus_baseline"] < 0.0,
        "upper_95_log_loss_below_zero": (
            isinstance(bootstrap_log, Mapping)
            and float(bootstrap_log["upper_95"]) < 0.0
        ),
        "window_final": window_complete,
    }
    protocol_passed = all(protocol_checks.values())
    report_base: dict[str, object] = {
        "bootstrap": bootstrap,
        "claim_status": "descriptive_only_no_generalization_or_significance_claim",
        "development_reconstruction": {
            "dataset_id": development_inputs.dataset_id,
            "game_count": len(development),
            "source_manifest_id": development_source_manifest.manifest_id,
        },
        "evaluated_at_utc": utc_text(evaluated_at_utc),
        "holdout": {
            "baseline": {
                "calibration": _calibration(baseline),
                "forecasts": [_forecast_mapping(baseline[item]) for item in sorted(baseline)],
                "mean_brier_score": baseline_brier,
                "mean_log_loss": baseline_log,
                "model_id": replay.rating_baseline.model_id,
            },
            "deltas": deltas,
            "evidence_id": evidence_id,
            "game_count": len(holdout),
            "game_ids": sorted(holdout_ids),
            "selected": {
                "calibration": _calibration(selected),
                "forecasts": [_forecast_mapping(selected[item]) for item in sorted(selected)],
                "mean_brier_score": selected_brier,
                "mean_log_loss": selected_log,
                "model_id": replay.enriched.model_id,
            },
            "source_manifest": holdout_source_manifest.mapping(),
            "source_manifest_id": holdout_source_manifest.manifest_id,
        },
        "interpretation": (
            "August is a locked retrospective holdout. Before the declared holdout end, "
            "this is an interim result and cannot be presented as a completed holdout."
        ),
        "protocol_checks": protocol_checks,
        "protocol_passed": protocol_passed,
        "replay_report_id": replay.report_id,
        "schema": HOLDOUT_REPORT_SCHEMA,
        "seal_id": seal.seal_id,
        "status": status,
        "tracked_player": seal.payload["tracked_player"],
        "windows": _thaw(seal.payload["windows"]),
    }
    report_id = semantic_id("player-holdout-report-v1", report_base)
    report = {**report_base, "report_id": report_id}
    return PlayerHoldoutEvaluation(
        seal=seal,
        replay=replay,
        report=_deep_freeze(report),  # type: ignore[arg-type]
    )


def _json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise DomainValidationError(f"JSON contains duplicate key: {key}")
        output[key] = value
    return output


def _reject_constant(value: str) -> object:
    raise DomainValidationError(f"JSON contains a non-finite number: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise DomainValidationError("JSON contains an out-of-range floating-point number")
    return parsed


def _parse_bounded_int(value: str) -> int:
    digits = value.removeprefix("-")
    if len(digits) > 19:
        raise DomainValidationError("JSON integer exceeds the supported bound")
    return int(value)


def _require_object(
    value: object, *, keys: set[str], field_name: str
) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise DomainValidationError(f"holdout seal {field_name} is malformed")
    return value


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise DomainValidationError(f"holdout seal {field_name} must be text")
    return require_nonempty(value, f"holdout seal {field_name}")


def _require_semantic_id(value: object, prefix: str, field_name: str) -> str:
    text = _require_text(value, field_name)
    expected_prefix = f"{prefix}:"
    if not text.startswith(expected_prefix):
        raise DomainValidationError(
            f"holdout seal {field_name} has the wrong semantic identity prefix"
        )
    digest = text.removeprefix(expected_prefix)
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise DomainValidationError(
            f"holdout seal {field_name} has an invalid semantic identity"
        )
    return text


def _require_integer(
    value: object, *, minimum: int, maximum: int, field_name: str
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise DomainValidationError(f"holdout seal {field_name} is out of range")
    return value


def _require_number(
    value: object, *, minimum: float, maximum: float, field_name: str
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainValidationError(f"holdout seal {field_name} must be numeric")
    number = float(value)
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise DomainValidationError(f"holdout seal {field_name} is out of range")
    return number


def _require_text_list(
    value: object,
    *,
    field_name: str,
    minimum: int = 1,
    maximum: int = 2_000,
    unique: bool = True,
    semantic_prefix: str | None = None,
) -> list[str]:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise DomainValidationError(
            f"holdout seal {field_name} must be a bounded list"
        )
    output: list[str] = []
    for index, item in enumerate(value):
        if semantic_prefix is None:
            output.append(_require_text(item, f"{field_name}[{index}]"))
        else:
            output.append(
                _require_semantic_id(
                    item, semantic_prefix, f"{field_name}[{index}]"
                )
            )
    if unique and len(set(output)) != len(output):
        raise DomainValidationError(f"holdout seal {field_name} contains duplicates")
    return output


def _require_utc_list(value: object, field_name: str) -> list[str]:
    values = _require_text_list(value, field_name=field_name, maximum=2_000)
    parsed = [parse_utc_text(item, field_name) for item in values]
    if parsed != sorted(parsed) or len(set(parsed)) != len(parsed):
        raise DomainValidationError(
            f"holdout seal {field_name} must be unique chronological UTC values"
        )
    return values


def _manifest_from_sealed_mapping(value: object) -> StrictBundleGameManifest:
    mapping = _require_object(
        value,
        keys={
            "authority",
            "bundle_ids",
            "bundle_months",
            "games",
            "json_acquisition_ids",
            "pgn_acquisition_ids",
            "tracked_player",
        },
        field_name="development.source_manifest",
    )
    if mapping["authority"] != "exact_validated_chesscom_v3_bundles":
        raise DomainValidationError(
            "holdout seal development.source_manifest authority is unsupported"
        )
    bundle_ids = _require_text_list(
        mapping["bundle_ids"],
        field_name="development.source_manifest.bundle_ids",
        maximum=100,
        semantic_prefix="chesscom-month-bundle-v2",
    )
    if bundle_ids != sorted(bundle_ids):
        raise DomainValidationError(
            "holdout seal development.source_manifest.bundle_ids is not canonical"
        )
    raw_months = mapping["bundle_months"]
    if not isinstance(raw_months, list) or not 1 <= len(raw_months) <= 100:
        raise DomainValidationError(
            "holdout seal development.source_manifest.bundle_months is malformed"
        )
    bundle_months: list[tuple[str, int, int]] = []
    for index, raw in enumerate(raw_months):
        member = _require_object(
            raw,
            keys={"bundle_id", "month", "year"},
            field_name=f"development.source_manifest.bundle_months[{index}]",
        )
        bundle_months.append(
            (
                _require_text(
                    member["bundle_id"],
                    f"development.source_manifest.bundle_months[{index}].bundle_id",
                ),
                _require_integer(
                    member["year"],
                    minimum=2000,
                    maximum=2200,
                    field_name=f"development.source_manifest.bundle_months[{index}].year",
                ),
                _require_integer(
                    member["month"],
                    minimum=1,
                    maximum=12,
                    field_name=f"development.source_manifest.bundle_months[{index}].month",
                ),
            )
        )
    raw_games = mapping["games"]
    if not isinstance(raw_games, list) or not 1 <= len(raw_games) <= 2_000:
        raise DomainValidationError(
            "holdout seal development.source_manifest.games is malformed"
        )
    games: list[StrictBundleGameEvidence] = []
    for index, raw in enumerate(raw_games):
        member = _require_object(
            raw,
            keys={
                "bundle_id",
                "end_time_utc",
                "json_acquisition_id",
                "normalized_hash",
                "pgn_acquisition_id",
                "source_game_id",
            },
            field_name=f"development.source_manifest.games[{index}]",
        )
        end_time = _require_text(
            member["end_time_utc"],
            f"development.source_manifest.games[{index}].end_time_utc",
        )
        parse_utc_text(end_time, "development source game end_time_utc")
        games.append(
            StrictBundleGameEvidence(
                bundle_id=_require_text(
                    member["bundle_id"],
                    f"development.source_manifest.games[{index}].bundle_id",
                ),
                source_game_id=_require_semantic_id(
                    member["source_game_id"],
                    "chesscom-game-v1",
                    f"development.source_manifest.games[{index}].source_game_id",
                ),
                json_acquisition_id=_require_semantic_id(
                    member["json_acquisition_id"],
                    "source-observation-v2",
                    f"development.source_manifest.games[{index}].json_acquisition_id",
                ),
                pgn_acquisition_id=_require_semantic_id(
                    member["pgn_acquisition_id"],
                    "source-observation-v2",
                    f"development.source_manifest.games[{index}].pgn_acquisition_id",
                ),
                normalized_hash=_require_semantic_id(
                    member["normalized_hash"],
                    "chesscom-json-game-row-v1",
                    f"development.source_manifest.games[{index}].normalized_hash",
                ),
                end_time_utc=end_time,
            )
        )
    manifest = StrictBundleGameManifest(
        tracked_player=_require_text(
            mapping["tracked_player"],
            "development.source_manifest.tracked_player",
        ),
        bundle_ids=tuple(bundle_ids),
        bundle_months=tuple(bundle_months),
        json_acquisition_ids=tuple(
            _require_text_list(
                mapping["json_acquisition_ids"],
                field_name="development.source_manifest.json_acquisition_ids",
                maximum=100,
                semantic_prefix="source-observation-v2",
            )
        ),
        pgn_acquisition_ids=tuple(
            _require_text_list(
                mapping["pgn_acquisition_ids"],
                field_name="development.source_manifest.pgn_acquisition_ids",
                maximum=100,
                semantic_prefix="source-observation-v2",
            )
        ),
        games=tuple(games),
    )
    if manifest.mapping() != mapping:
        raise DomainValidationError(
            "holdout seal development.source_manifest is not canonical"
        )
    return manifest


def _validate_candidate_metrics(value: object) -> dict[str, dict[str, object]]:
    expected_labels = {"enriched_all_features"} | {
        f"ablation_without:{family}"
        for family in {item.family for item in MODEL_FEATURE_SPECS}
    }
    if not isinstance(value, list) or len(value) != len(expected_labels):
        raise DomainValidationError(
            "holdout seal development.candidate_metrics is malformed"
        )
    candidates: dict[str, dict[str, object]] = {}
    expected_names = tuple(item.name for item in MODEL_FEATURE_SPECS)
    family_by_name = {item.name: item.family for item in MODEL_FEATURE_SPECS}
    for index, raw in enumerate(value):
        member = _require_object(
            raw,
            keys={
                "active_feature_order",
                "mean_brier_score",
                "mean_log_loss",
                "model_id",
                "model_config_id",
                "variant_label",
            },
            field_name=f"development.candidate_metrics[{index}]",
        )
        label = _require_text(
            member["variant_label"],
            f"development.candidate_metrics[{index}].variant_label",
        )
        if label not in expected_labels or label in candidates:
            raise DomainValidationError(
                "holdout seal development candidate labels are invalid"
            )
        active = tuple(
            _require_text_list(
                member["active_feature_order"],
                field_name=f"development.candidate_metrics[{index}].active_feature_order",
                minimum=1,
                maximum=len(MODEL_FEATURE_SPECS),
            )
        )
        expected_active = (
            expected_names
            if label == "enriched_all_features"
            else tuple(
                name
                for name in expected_names
                if family_by_name[name] != label.split(":", 1)[1]
            )
        )
        if active != expected_active:
            raise DomainValidationError(
                "holdout seal development candidate feature order is invalid"
            )
        _require_number(
            member["mean_brier_score"],
            minimum=0.0,
            maximum=2.0,
            field_name=f"development.candidate_metrics[{index}].mean_brier_score",
        )
        _require_number(
            member["mean_log_loss"],
            minimum=0.0,
            maximum=100.0,
            field_name=f"development.candidate_metrics[{index}].mean_log_loss",
        )
        _require_semantic_id(
            member["model_id"],
            "walk-forward-model-v1",
            f"development.candidate_metrics[{index}].model_id",
        )
        _require_semantic_id(
            member["model_config_id"],
            "walk-forward-model-config-v1",
            f"development.candidate_metrics[{index}].model_config_id",
        )
        candidates[label] = member
    if set(candidates) != expected_labels or list(candidates) != sorted(candidates):
        raise DomainValidationError(
            "holdout seal development candidate table is not canonical"
        )
    return candidates


def _validate_holdout_seal_payload(payload: dict[str, object]) -> None:
    expected_top = {
        "bootstrap_protocol",
        "claim_status",
        "development",
        "metric_pass_protocol",
        "protocol_version",
        "schema",
        "seal_id",
        "sealed_at_semantics",
        "sealed_at_utc",
        "selected_variant",
        "source_code_sha256",
        "tracked_player",
        "windows",
    }
    if set(payload) != expected_top or payload.get("schema") != HOLDOUT_SEAL_SCHEMA:
        raise DomainValidationError("holdout seal schema or fields are unsupported")
    if payload["protocol_version"] != HOLDOUT_PROTOCOL_VERSION:
        raise DomainValidationError("holdout seal protocol version is unsupported")
    if payload["claim_status"] != "locked_retrospective_not_prospective":
        raise DomainValidationError("holdout seal claim status is unsupported")
    if payload["sealed_at_semantics"] != (
        "operator_asserted_retrospective_lock_time_not_proof_of_prior_unseen_labels"
    ):
        raise DomainValidationError("holdout seal time semantics are unsupported")
    sealed_at = parse_utc_text(
        _require_text(payload["sealed_at_utc"], "sealed_at_utc"),
        "sealed_at_utc",
    )
    tracked_player = _require_text(payload["tracked_player"], "tracked_player")
    if tracked_player != tracked_player.casefold():
        raise DomainValidationError("holdout seal tracked_player is not canonical")
    _require_semantic_id(payload["seal_id"], "player-holdout-seal-v1", "seal_id")

    bootstrap = _require_object(
        payload["bootstrap_protocol"],
        keys={
            "algorithm_id",
            "block",
            "confidence_interval",
            "paired",
            "replicate_count",
            "seed_material",
        },
        field_name="bootstrap_protocol",
    )
    if bootstrap != {
        "algorithm_id": BOOTSTRAP_ALGORITHM,
        "block": "non_overlapping_utc_day",
        "confidence_interval": "95_percent_nearest_rank",
        "paired": True,
        "replicate_count": BOOTSTRAP_REPLICATES,
        "seed_material": "seal_id_plus_exact_holdout_evidence_id",
    }:
        raise DomainValidationError("holdout seal bootstrap protocol is unsupported")
    metric = _require_object(
        payload["metric_pass_protocol"],
        keys={
            "coverage_required",
            "minimum_holdout_game_count",
            "minimum_utc_day_blocks",
            "primary_metric",
            "primary_observed_threshold",
            "primary_bootstrap_upper_95_threshold",
            "secondary_metric",
            "secondary_observed_threshold",
        },
        field_name="metric_pass_protocol",
    )
    if metric != {
        "coverage_required": "exact_for_observed_holdout_source_snapshot",
        "minimum_holdout_game_count": MINIMUM_PROTOCOL_HOLDOUT_GAMES,
        "minimum_utc_day_blocks": 2,
        "primary_metric": "mean_log_loss_selected_minus_baseline",
        "primary_observed_threshold": "less_than_zero",
        "primary_bootstrap_upper_95_threshold": "less_than_zero",
        "secondary_metric": "mean_brier_selected_minus_baseline",
        "secondary_observed_threshold": "less_than_or_equal_to_zero",
    }:
        raise DomainValidationError("holdout seal metric pass protocol is unsupported")

    windows_mapping = _require_object(
        payload["windows"],
        keys={
            "development_start_utc",
            "holdout_start_utc",
            "holdout_end_utc",
            "interval_semantics",
        },
        field_name="windows",
    )
    temporary_seal = PlayerHoldoutSeal(_deep_freeze({"windows": windows_mapping}))  # type: ignore[arg-type]
    windows = _seal_windows(temporary_seal)

    digests = payload["source_code_sha256"]
    if not isinstance(digests, dict) or not 1 <= len(digests) <= MAX_SEALED_SOURCE_FILES:
        raise DomainValidationError("holdout seal source_code_sha256 is malformed")
    expected_digest_keys = set(_source_code_digests())
    if set(digests) != expected_digest_keys:
        raise DomainValidationError(
            "holdout seal source_code_sha256 does not cover the package"
        )
    for name, digest in digests.items():
        if (
            not isinstance(name, str)
            or not name.startswith("probability_lab/")
            or "/" in name.removeprefix("probability_lab/")
            or not name.endswith(".py")
        ):
            raise DomainValidationError("holdout seal source-code path is invalid")
        _require_semantic_id(
            f"sha256:{digest}", "sha256", f"source_code_sha256[{name}]"
        )

    development = _require_object(
        payload["development"],
        keys={
            "candidate_metrics",
            "comparison_report_id",
            "development_only_replay_boundary",
            "identity",
            "lineage_at_holdout_start",
            "source_manifest",
            "source_manifest_id",
        },
        field_name="development",
    )
    candidates = _validate_candidate_metrics(development["candidate_metrics"])
    _require_semantic_id(
        development["comparison_report_id"],
        "walk-forward-comparison-report-v1",
        "development.comparison_report_id",
    )
    manifest = _manifest_from_sealed_mapping(development["source_manifest"])
    manifest_id = _require_semantic_id(
        development["source_manifest_id"],
        "strict-bundle-game-manifest-v1",
        "development.source_manifest_id",
    )
    if manifest_id != manifest.manifest_id:
        raise DomainValidationError(
            "holdout seal development source manifest identity does not match"
        )
    if manifest.tracked_player != tracked_player:
        raise DomainValidationError(
            "holdout seal development source player differs from tracked_player"
        )
    _require_window_month_coverage(
        manifest,
        start=windows.development_start_utc,
        end=windows.holdout_start_utc,
        partition="development",
    )

    identity = _require_object(
        development["identity"],
        keys={
            "analysis_recorded_at_utc",
            "bundle_ids",
            "config_id",
            "dataset_id",
            "game_ids",
            "json_acquisition_ids",
            "observation_ids",
            "pgn_acquisition_ids",
            "resolved_snapshot_ids",
            "run_ids",
            "source_retrieved_at_utc",
            "strict_bundle_item_counts",
        },
        field_name="development.identity",
    )
    analysis_times = _require_utc_list(
        identity["analysis_recorded_at_utc"],
        "development.identity.analysis_recorded_at_utc",
    )
    source_times = _require_utc_list(
        identity["source_retrieved_at_utc"],
        "development.identity.source_retrieved_at_utc",
    )
    if sealed_at < max(parse_utc_text(item) for item in analysis_times):
        raise DomainValidationError("holdout seal time predates development analysis")
    bundle_ids = _require_text_list(
        identity["bundle_ids"],
        field_name="development.identity.bundle_ids",
        maximum=100,
        semantic_prefix="chesscom-month-bundle-v2",
    )
    if bundle_ids != list(manifest.bundle_ids):
        raise DomainValidationError("holdout seal development bundle identity differs")
    _require_semantic_id(
        identity["config_id"],
        "performance-engine-config-v1",
        "development.identity.config_id",
    )
    _require_semantic_id(
        identity["dataset_id"],
        "player-research-dataset-v1",
        "development.identity.dataset_id",
    )
    game_ids = _require_text_list(
        identity["game_ids"],
        field_name="development.identity.game_ids",
        semantic_prefix="chesscom-game-v1",
    )
    game_count = len(game_ids)
    if set(game_ids) != set(manifest.source_game_ids):
        raise DomainValidationError("holdout seal development game identity differs")
    json_ids = _require_text_list(
        identity["json_acquisition_ids"],
        field_name="development.identity.json_acquisition_ids",
        maximum=100,
        semantic_prefix="source-observation-v2",
    )
    pgn_ids = _require_text_list(
        identity["pgn_acquisition_ids"],
        field_name="development.identity.pgn_acquisition_ids",
        maximum=100,
        semantic_prefix="source-observation-v2",
    )
    if json_ids != list(manifest.json_acquisition_ids) or pgn_ids != list(
        manifest.pgn_acquisition_ids
    ):
        raise DomainValidationError(
            "holdout seal development acquisition identity differs"
        )
    _require_text_list(
        identity["observation_ids"],
        field_name="development.identity.observation_ids",
        minimum=game_count,
        maximum=game_count,
        semantic_prefix="player-game-observation-v1",
    )
    _require_text_list(
        identity["resolved_snapshot_ids"],
        field_name="development.identity.resolved_snapshot_ids",
        minimum=game_count,
        maximum=game_count,
        semantic_prefix="chronological-feature-snapshot-v1",
    )
    _require_text_list(
        identity["run_ids"],
        field_name="development.identity.run_ids",
        maximum=2_000,
        semantic_prefix="performance-analysis-run-v1",
    )
    if not source_times:
        raise DomainValidationError("holdout seal development source times are empty")
    raw_counts = identity["strict_bundle_item_counts"]
    if not isinstance(raw_counts, list) or len(raw_counts) != len(bundle_ids):
        raise DomainValidationError(
            "holdout seal development strict bundle counts are malformed"
        )
    counts: dict[str, int] = {}
    for index, raw in enumerate(raw_counts):
        if not isinstance(raw, list) or len(raw) != 2:
            raise DomainValidationError(
                "holdout seal development strict bundle count is malformed"
            )
        bundle_id = _require_text(
            raw[0], f"development.identity.strict_bundle_item_counts[{index}][0]"
        )
        count = _require_integer(
            raw[1],
            minimum=1,
            maximum=1_000_000,
            field_name=f"development.identity.strict_bundle_item_counts[{index}][1]",
        )
        if bundle_id in counts:
            raise DomainValidationError(
                "holdout seal development strict bundle counts contain duplicates"
            )
        counts[bundle_id] = count
    if list(counts) != bundle_ids:
        raise DomainValidationError(
            "holdout seal development strict bundle counts are not canonical"
        )

    boundary = _require_object(
        development["development_only_replay_boundary"],
        keys={
            "final_fit_training_count",
            "last_applied_lineage_id",
            "terminal_unapplied_match_ids",
        },
        field_name="development.development_only_replay_boundary",
    )
    final_fit_count = _require_integer(
        boundary["final_fit_training_count"],
        minimum=0,
        maximum=game_count,
        field_name="development.development_only_replay_boundary.final_fit_training_count",
    )
    if final_fit_count != game_count - 1:
        raise DomainValidationError(
            "holdout seal development-only training count is inconsistent"
        )
    _require_semantic_id(
        boundary["last_applied_lineage_id"],
        (
            "training-lineage-root-v1"
            if final_fit_count == 0
            else "training-lineage-step-v1"
        ),
        "development.development_only_replay_boundary.last_applied_lineage_id",
    )
    terminal = _require_text_list(
        boundary["terminal_unapplied_match_ids"],
        field_name="development.development_only_replay_boundary.terminal_unapplied_match_ids",
        minimum=1,
        maximum=1,
        semantic_prefix="chesscom-game-v1",
    )
    if terminal[0] not in set(game_ids):
        raise DomainValidationError(
            "holdout seal terminal development game is not in the dataset"
        )
    cutoff = _require_object(
        development["lineage_at_holdout_start"],
        keys={"lineage_id", "training_count"},
        field_name="development.lineage_at_holdout_start",
    )
    if _require_integer(
        cutoff["training_count"],
        minimum=0,
        maximum=game_count,
        field_name="development.lineage_at_holdout_start.training_count",
    ) != game_count:
        raise DomainValidationError(
            "holdout seal cutoff training count is inconsistent"
        )
    _require_semantic_id(
        cutoff["lineage_id"],
        "training-lineage-step-v1",
        "development.lineage_at_holdout_start.lineage_id",
    )

    selected = _require_object(
        payload["selected_variant"],
        keys={
            "active_feature_specs",
            "automatic_best_variant_label",
            "model_config_id",
            "model_id",
            "selection_order",
            "variant_label",
        },
        field_name="selected_variant",
    )
    variant_label = _require_text(
        selected["variant_label"], "selected_variant.variant_label"
    )
    automatic_label = _require_text(
        selected["automatic_best_variant_label"],
        "selected_variant.automatic_best_variant_label",
    )
    if variant_label not in candidates or automatic_label not in candidates:
        raise DomainValidationError("holdout seal selected candidate is unknown")
    automatic = min(
        candidates.values(),
        key=lambda item: (
            float(item["mean_log_loss"]),
            float(item["mean_brier_score"]),
            str(item["variant_label"]),
        ),
    )
    if automatic_label != automatic["variant_label"]:
        raise DomainValidationError(
            "holdout seal automatic development selection is inconsistent"
        )
    selection_order = _require_text(
        selected["selection_order"], "selected_variant.selection_order"
    )
    if selection_order not in {
        "minimum_development_log_loss_then_brier_then_label",
        "explicit_choice_from_sealed_development_only_metrics",
    }:
        raise DomainValidationError("holdout seal selection policy is unsupported")
    if (
        selection_order == "minimum_development_log_loss_then_brier_then_label"
        and variant_label != automatic_label
    ):
        raise DomainValidationError("holdout seal automatic selection did not choose best")
    candidate = candidates[variant_label]
    model_id = _require_semantic_id(
        selected["model_id"], "walk-forward-model-v1", "selected_variant.model_id"
    )
    config_id = _require_semantic_id(
        selected["model_config_id"],
        "walk-forward-model-config-v1",
        "selected_variant.model_config_id",
    )
    if model_id != candidate["model_id"] or config_id != candidate["model_config_id"]:
        raise DomainValidationError(
            "holdout seal selected model identity differs from candidate table"
        )
    raw_specs = selected["active_feature_specs"]
    if not isinstance(raw_specs, list) or not 1 <= len(raw_specs) <= len(
        MODEL_FEATURE_SPECS
    ):
        raise DomainValidationError("holdout seal selected feature specs are malformed")
    selected_names: list[str] = []
    for index, raw in enumerate(raw_specs):
        member = _require_object(
            raw,
            keys={"family", "name"},
            field_name=f"selected_variant.active_feature_specs[{index}]",
        )
        name = _require_text(
            member["name"], f"selected_variant.active_feature_specs[{index}].name"
        )
        family = _require_text(
            member["family"],
            f"selected_variant.active_feature_specs[{index}].family",
        )
        expected = {item.name: item.family for item in MODEL_FEATURE_SPECS}
        if expected.get(name) != family:
            raise DomainValidationError(
                "holdout seal selected feature specification is unknown"
            )
        selected_names.append(name)
    if selected_names != candidate["active_feature_order"]:
        raise DomainValidationError(
            "holdout seal selected feature specs differ from candidate table"
        )


def read_player_holdout_seal(path: Path) -> PlayerHoldoutSeal:
    source = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise DomainValidationError(
            "holdout seal must be a regular non-symlink file"
        ) from exc
    try:
        information = os.fstat(descriptor)
        if not stat.S_ISREG(information.st_mode):
            raise DomainValidationError(
                "holdout seal must be a regular non-symlink file"
            )
        if information.st_size > MAX_HOLDOUT_FILE_BYTES:
            raise DomainValidationError("holdout seal exceeds the file-size bound")
        with os.fdopen(descriptor, "rb", closefd=True) as stream:
            descriptor = -1
            body = stream.read(MAX_HOLDOUT_FILE_BYTES + 1)
        if len(body) > MAX_HOLDOUT_FILE_BYTES:
            raise DomainValidationError("holdout seal exceeds the file-size bound")
        payload = json.loads(
            body.decode("utf-8", errors="strict"),
            object_pairs_hook=_json_pairs,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
            parse_int=_parse_bounded_int,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise DomainValidationError("holdout seal is not strict UTF-8 JSON") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise DomainValidationError("holdout seal root must be an object")
    _validate_holdout_seal_payload(payload)
    seal_id = payload.pop("seal_id")
    expected_id = semantic_id("player-holdout-seal-v1", payload)
    payload["seal_id"] = seal_id
    if seal_id != expected_id:
        raise DomainValidationError("holdout seal content identity does not match")
    seal = PlayerHoldoutSeal(_deep_freeze(payload))  # type: ignore[arg-type]
    _seal_windows(seal)
    _selected_specs(seal)
    return seal


def _write_json_no_overwrite(path: Path, payload: Mapping[str, object]) -> int:
    destination = Path(path)
    if not destination.parent.is_dir():
        raise DomainValidationError("output parent directory must already exist")
    if destination.exists() or destination.is_symlink():
        raise DomainValidationError("output already exists")
    body = (
        json.dumps(
            _thaw(payload),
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
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            raise DomainValidationError("output already exists") from None
        return len(body)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def write_player_holdout_seal(path: Path, seal: PlayerHoldoutSeal) -> int:
    if not isinstance(seal, PlayerHoldoutSeal):
        raise DomainValidationError("seal must be PlayerHoldoutSeal")
    return _write_json_no_overwrite(path, seal.payload)


def write_player_holdout_report(path: Path, result: PlayerHoldoutEvaluation) -> int:
    if not isinstance(result, PlayerHoldoutEvaluation):
        raise DomainValidationError("result must be PlayerHoldoutEvaluation")
    return _write_json_no_overwrite(path, result.report)


__all__ = [
    "BOOTSTRAP_ALGORITHM",
    "BOOTSTRAP_REPLICATES",
    "HOLDOUT_PROTOCOL_VERSION",
    "HOLDOUT_REPORT_SCHEMA",
    "HOLDOUT_SEAL_SCHEMA",
    "PlayerHoldoutEvaluation",
    "PlayerHoldoutSeal",
    "StrictBundleGameEvidence",
    "StrictBundleGameManifest",
    "TemporalHoldoutWindows",
    "evaluate_player_holdout",
    "partition_player_research_rows",
    "read_player_holdout_seal",
    "read_strict_bundle_game_manifest",
    "seal_player_holdout",
    "write_player_holdout_report",
    "write_player_holdout_seal",
]
