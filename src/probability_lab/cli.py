"""Command-line interface for offline probability research."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any, Sequence

from probability_lab import __version__
from probability_lab.analysis_pipeline import (
    AnalysisPipelineError,
    run_analysis_pipeline,
)
from probability_lab.annotated_replay import (
    AnnotatedReplayError,
    AnnotatedReplayPolicy,
    build_annotated_game_replay,
    render_annotated_game_replay_json,
    write_annotated_game_replay,
)
from probability_lab.acquisition import AcquisitionStore, read_acquisition_rows
from probability_lab.backtest import ChronologicalBacktester
from probability_lab.calibration import (
    CalibrationStore,
    calibrate_models,
    read_calibration_report,
)
from probability_lab.chesscom import (
    MAX_ATTEMPTS as CHESSCOM_MAX_ATTEMPTS,
    ChessComCollector,
    ChessComError,
    ChessComEvidenceStore,
    ChessComHttpClient,
    ChessComRequest,
    plan_validated_chesscom_pgn_export,
    read_chesscom_game_rows,
    write_validated_chesscom_pgn,
)
from probability_lab.chesscom_inventory import (
    read_trusted_chesscom_bundle_inventory,
)
from probability_lab.chesscom_variant_quarantine import (
    CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.clock_evidence import load_clock_evidence_batch
from probability_lab.temporal_decision_evidence import (
    build_temporal_decision_evidence,
)
from probability_lab.cohort_temporal_source_adapter import (
    _build_cohort_temporal_source_audit_projection_from_file,
)
from probability_lab.temporal_evidence_store import (
    _materialize_cohort_temporal_evidence_store_mapping_from_file,
)
from probability_lab.temporal_feature_readiness import (
    _build_cohort_temporal_feature_readiness_projection_from_file,
)
from probability_lab.game_analysis_report import (
    GameAnalysisReportError,
    GameAnalysisReportPolicy,
    build_game_analysis_report,
    render_game_analysis_report_json,
    write_game_analysis_report,
)
from probability_lab.game_analysis_workflow import (
    DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY,
    GameAnalysisWorkflowPolicy,
    build_game_analysis_workflow_plan,
    render_game_analysis_workflow_plan,
)
from probability_lab.game_analysis_execution import (
    GameAnalysisExecutionPermissions,
    build_game_analysis_execution_spec,
    execute_game_analysis_workflow,
    render_game_analysis_execution_result,
)
from probability_lab.cohort_automation import (
    CohortAutomationPermissions,
    automate_chess_cohort,
    load_cohort_automation_spec,
)
from probability_lab.cohort_candidate_inventory import (
    build_cohort_game_candidate_inventory_from_file,
)
from probability_lab.cohort_candidate_expansion import (
    build_cohort_candidate_expansion_from_file,
)
from probability_lab.candidate_expansion_source_binding import (
    load_candidate_expansion_operator_store_bindings,
    load_candidate_expansion_source_binding_policy,
)
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionPermissions,
    load_candidate_expansion_acquisition_policy,
    load_candidate_expansion_store_destinations,
)
from probability_lab.cohort_candidate_expansion_source_binding import (
    build_cohort_candidate_expansion_source_binding_from_file,
)
from probability_lab.cohort import load_cohort_manifest
from probability_lab.cohort_performance_production import (
    CohortPerformanceProductionSlicePermissions,
    _run_cohort_performance_production_slice_mapping_from_frozen_inputs,
)
from probability_lab.cohort_cross_host_performance import (
    CrossHostCohortPerformancePermissions,
    run_cross_host_cohort_performance_from_frozen_inputs,
)
from probability_lab.cohort_analysis_work_plan import (
    _build_cohort_analysis_work_plan_mapping_from_frozen_inputs,
)
from probability_lab.cohort_derivation_slice import (
    DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE,
    DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE,
    DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE,
    _run_cohort_derivation_slice_mapping_from_frozen_inputs,
)
from probability_lab.cohort_candidate_expansion_acquisition import (
    execute_cohort_candidate_expansion_acquisition_from_file,
)
from probability_lab.cohort_candidate_partition import (
    build_cohort_candidate_partition_from_file,
)
from probability_lab.cohort_candidate_master import (
    render_cohort_candidate_master_dry_run_from_files,
)
from probability_lab.cohort_matchup import prepare_cohort_matchup_from_files
from probability_lab.cohort_training import (
    CohortTrainingChronologyMode,
    build_cohort_matchup_training_dataset_from_file,
)
from probability_lab.matchup_experiment_seal import (
    build_prospective_matchup_experiment_seal_result,
    load_prospective_matchup_experiment_seal,
)
from probability_lab.synthetic_matchup_experiment import (
    build_synthetic_matchup_experiment_result,
    load_synthetic_matchup_simulation_policy,
)
from probability_lab.performance import (
    MAX_PERFORMANCE_BATCH_POSITIONS,
    CompleteStockfishPerformanceEngine,
    PerformanceSourceSelector,
    read_validated_performance_games,
)
from probability_lab.classification_evidence import (
    derive_game_classification_evidence,
)
from probability_lab.descriptive_analysis import (
    DescriptiveAnalysisBounds,
    build_descriptive_report,
)
from probability_lab.engine_event_plan import (
    _build_engine_event_plan_mapping,
    load_bundled_engine_opening_prefix_index,
    validate_engine_event_source_label,
)
from probability_lab.engine_episode_plan import (
    _build_engine_episode_plan_mapping_after_replay,
)
from probability_lab.engine_deep_execution import (
    EngineDeepExecutionPolicy,
    _build_engine_deep_batch_plan_after_replay,
)
from probability_lab.engine_deep_workflow import (
    _execute_stockfish_deep_batch_workflow_after_episode_replay,
)
from probability_lab.engine_screening import (
    EngineScreenExecutionPolicy,
    _build_engine_screen_batch_plan_after_replay,
    _derive_engine_screen_work_plan_after_replay,
)
from probability_lab.engine_screen_store import (
    _read_engine_screen_evidence_set_after_replay,
)
from probability_lab.engine_screen_workflow import (
    _execute_stockfish_screen_batch_workflow_after_event_replay,
)
from probability_lab.selective_game_report_publication import (
    SelectiveGameReportPublicationError,
    validate_selective_game_analysis_report_file_receipt,
    write_selective_game_analysis_report,
)
from probability_lab.selective_game_report_workflow import (
    SelectiveGameReportWorkflowRequest,
    _rebuild_selective_game_analysis_report_and_bytes_from_workflow,
)
from probability_lab.selective_analysis_batch_workflow import (
    SelectiveAnalysisBatchBounds,
    SelectiveAnalysisMultiRunWorkflowRequest,
    _resolve_selective_analysis_multi_run_workflow,
)
from probability_lab.selective_analysis_delivery import (
    _deliver_selective_analysis_and_bytes,
)
from probability_lab.selective_game_report_catalog import (
    _build_selective_game_report_catalog_and_bytes,
)
from probability_lab.selective_game_report_catalog_publication import (
    SelectiveGameReportCatalogPublicationError,
    validate_selective_game_report_catalog_file_receipt,
    write_selective_game_report_catalog,
)
from probability_lab.move_vocabulary import (
    DEFAULT_MOVE_VOCABULARY,
    MoveSeverity,
    derive_move_game_evidence,
)
from probability_lab.opening_classification import load_bundled_lichess_openings
from probability_lab.performance_replay import (
    PerformanceReplayBounds,
    read_persisted_performance_runs,
)
from probability_lab.performance_evidence import (
    PerformanceDatasetSelection,
    read_chronological_player_performance,
    read_performance_status,
    run_performance_batch,
)
from probability_lab.holdout import (
    TemporalHoldoutWindows,
    evaluate_player_holdout,
    partition_player_research_rows,
    read_player_holdout_seal,
    read_strict_bundle_game_manifest,
    seal_player_holdout,
    write_player_holdout_report,
    write_player_holdout_seal,
)
from probability_lab.player_research import (
    build_player_research_inputs,
    read_strict_source_manifest,
    run_player_research,
    write_player_study_report,
)
from probability_lab.profile_adapter import (
    PROFILE_AVAILABILITY_POLICY_VERSION,
    ProfileAdapterBounds,
    ProfileAdapterSelection,
    read_player_profile_observations,
)
from probability_lab.domain import DomainValidationError, parse_utc_text, utc_text
from probability_lab.engine_evidence import EngineEvidenceStore, read_engine_report
from probability_lab.ledger import (
    LedgerError,
    ProbabilityLedger,
    read_forecast_ledger_rows,
    read_forecasts_and_outcomes,
)
from probability_lab.lichess import (
    LICHESS_CLASSIFIER_VERSION,
    LICHESS_PARSER_VERSION,
    LichessExportRequest,
    LichessHttpClient,
    LichessError,
    LichessParseError,
    LichessResponseError,
    classify_lichess_response,
    parse_lichess_ndjson,
)
from probability_lab.metrics import MetricReport, summarize_metrics
from probability_lab.model import DavidsonEloConfig, DavidsonEloModel
from probability_lab.pgn import PgnValidationError, parse_pgn_file
from probability_lab.stockfish import (
    MAX_ANALYSIS_POSITIONS,
    StockfishConfig,
    StockfishError,
    StockfishRunner,
    games_from_observations,
)
from probability_lab.tactical import TacticalExtractionConfig, extract_tactical_candidates
from probability_lab.tactical_evidence import TacticalEvidenceStore, read_tactical_report
from probability_lab.tactical_pgn import TACTICAL_PGN_PARSER_VERSION, load_tactical_pgn
from probability_lab.tactical_puzzles import (
    read_tactical_puzzle_export,
    write_tactical_puzzle_jsonl,
)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(member) for key, member in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(member) for member in value]
    return value


def _print_json(value: Any) -> None:
    print(
        json.dumps(
            _json_compatible(value),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


def _utc_argument(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timestamp must be ISO-8601 UTC") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise argparse.ArgumentTypeError("timestamp must use UTC offset Z or +00:00")
    return parsed.astimezone(timezone.utc)


def _absolute_path(value: Path, label: str) -> Path:
    """Require absolute CLI input; loaders enforce direct-file semantics."""

    if not isinstance(value, Path) or not value.is_absolute():
        raise DomainValidationError(f"{label} must be an absolute path")
    return value


def _canonical_direct_input_path(value: Path, label: str) -> Path:
    """Preflight one existing absolute regular file without following aliases."""

    path = _absolute_path(value, label)
    try:
        resolved = path.resolve(strict=True)
        metadata = path.lstat()
    except OSError as exc:
        raise DomainValidationError(f"{label} is unavailable") from exc
    if (
        resolved != path
        or stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
    ):
        raise DomainValidationError(
            f"{label} must be a canonical direct regular file"
        )
    return path


def _canonical_direct_output_path(value: Path, label: str) -> Path:
    """Preflight one absolute no-alias output path and its existing parent."""

    path = _absolute_path(value, label)
    try:
        resolved_parent = path.parent.resolve(strict=True)
        parent_metadata = path.parent.lstat()
    except OSError as exc:
        raise DomainValidationError(f"{label} parent is unavailable") from exc
    if (
        resolved_parent != path.parent
        or stat.S_ISLNK(parent_metadata.st_mode)
        or not stat.S_ISDIR(parent_metadata.st_mode)
        or path != path.resolve(strict=False)
        or not path.name
    ):
        raise DomainValidationError(f"{label} must be canonical and direct")
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return path
    except OSError as exc:
        raise DomainValidationError(f"{label} cannot be inspected") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise DomainValidationError(
            f"{label} must be absent or a direct regular file"
        )
    return path


def _canonical_direct_directory(value: Path, label: str) -> Path:
    """Preflight one existing absolute directory without following aliases."""

    path = _absolute_path(value, label)
    try:
        resolved = path.resolve(strict=True)
        metadata = path.lstat()
    except OSError as exc:
        raise DomainValidationError(f"{label} is unavailable") from exc
    if (
        resolved != path
        or stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISDIR(metadata.st_mode)
    ):
        raise DomainValidationError(f"{label} must be a canonical direct directory")
    return path


def _csv_text(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("comma-separated value cannot be empty")
    return values


def _csv_float(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(item) for item in _csv_text(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("grid values must be numbers") from exc


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--initial-rating", type=float, default=1500.0)
    parser.add_argument("--rating-scale", type=float, default=400.0)
    parser.add_argument("--k-factor", type=float, default=20.0)
    parser.add_argument("--side-a-advantage", type=float, default=35.0)
    parser.add_argument("--draw-parameter", type=float, default=0.6)


def _model_from_args(args: argparse.Namespace) -> DavidsonEloModel:
    return DavidsonEloModel(
        DavidsonEloConfig(
            initial_rating=args.initial_rating,
            rating_scale=args.rating_scale,
            k_factor=args.k_factor,
            side_a_advantage=args.side_a_advantage,
            draw_parameter=args.draw_parameter,
        )
    )


def _inspect(args: argparse.Namespace) -> int:
    observations = parse_pgn_file(args.pgn, source_id=args.source_id)
    ordered = sorted(observations, key=lambda item: item.event_start_utc)
    # Run the chronological gate without persisting anything.
    ChronologicalBacktester(DavidsonEloModel()).run(ordered)
    _print_json(
        {
            "first_event_utc": utc_text(ordered[0].event_start_utc),
            "game_count": len(ordered),
            "last_event_utc": utc_text(ordered[-1].event_start_utc),
            "match_ids": [item.match_id for item in ordered],
            "source_id": ordered[0].source_id,
            "valid": True,
        }
    )
    return 0


def _analyze_chess_clock_pgn(args: argparse.Namespace) -> int:
    batch = load_clock_evidence_batch(
        args.pgn,
        source_id=args.source_id,
        max_games=args.max_games,
        game_offset=args.game_offset,
    )
    _print_json(
        {
            "mode": "read-only-source-neutral-clock-evidence",
            **batch.to_mapping(),
            "output_file_writes": 0,
        }
    )
    return 0


def _analyze_chess_temporal_decisions(args: argparse.Namespace) -> int:
    batch = load_clock_evidence_batch(
        args.pgn,
        source_id=args.source_id,
        max_games=args.max_games,
        game_offset=args.game_offset,
    )
    evidence = build_temporal_decision_evidence(batch)
    mapping = evidence.to_mapping()
    _print_json(
        {
            "claim_boundary": mapping["claim_boundary"],
            "coverage": mapping["coverage"],
            "evidence_id": mapping["evidence_id"],
            "feature_registry_id": mapping["feature_registry"]["registry_id"],
            "mode": "read-only-raw-temporal-decision-evidence",
            "output_file_writes": 0,
            "policy_id": mapping["policy"]["policy_id"],
            "source_clock_batch_id": mapping["source_clock_receipt"][
                "clock_batch_id"
            ],
        }
    )
    return 0


def _audit_cohort_temporal_sources(args: argparse.Namespace) -> int:
    mapping = _build_cohort_temporal_source_audit_projection_from_file(args.manifest)
    _print_json(
        {
            "adapter_id": mapping["adapter_id"],
            "claim_boundary": mapping["claim_boundary"],
            "coverage": mapping["coverage"],
            "manifest_id": mapping["manifest_id"],
            "mode": "strict-read-only-authenticated-temporal-source-audit",
            "output_file_writes": 0,
            "policy_id": mapping["policy_id"],
            "source_inventory_id": mapping["source_inventory_id"],
        }
    )
    return 0


def _materialize_cohort_temporal_evidence_store(args: argparse.Namespace) -> int:
    mapping = _materialize_cohort_temporal_evidence_store_mapping_from_file(
        args.manifest,
        args.output_directory,
        write_output=args.write,
    )
    _print_json(
        {
            **mapping,
            "engine_processes_started": 0,
            "mode": "authenticated-temporal-evidence-store",
            "network_requests": 0,
            "output_write_requested": args.write,
        }
    )
    return 0


def _audit_cohort_temporal_feature_readiness(args: argparse.Namespace) -> int:
    mapping = _build_cohort_temporal_feature_readiness_projection_from_file(
        args.manifest,
        args.work_directory,
    )
    coverage = mapping["coverage"]
    if not isinstance(coverage, dict):
        raise DomainValidationError("temporal readiness coverage must be a mapping")
    _print_json(
        {
            "audit_id": mapping["audit_id"],
            "blockers": mapping["blockers"],
            "claim_boundary": mapping["claim_boundary"],
            "concentration": mapping["concentration"],
            "contract_version": mapping["contract_version"],
            "coverage": {
                key: coverage[key]
                for key in (
                    "complete_clock_triplet_count",
                    "control_coverages",
                    "decision_count",
                    "elapsed_missing_count",
                    "elapsed_observed_count",
                    "game_count",
                    "lineage_count",
                    "target_side_count",
                )
            },
            "chronology": mapping["chronology"],
            "engine_processes_started": 0,
            "mode": "read-only-temporal-feature-readiness",
            "network_requests": 0,
            "output_file_writes": 0,
            "policy": mapping["policy"],
            "source_store": mapping["source_store"],
        }
    )
    return 0


def _backtest(args: argparse.Namespace) -> int:
    observations = parse_pgn_file(args.pgn, source_id=args.source_id)
    model = _model_from_args(args)
    result = ChronologicalBacktester(model).run(observations)
    with ProbabilityLedger(args.store) as ledger:
        inserted = ledger.record_backtest(result)
        counts = ledger.counts()
    _print_json(
        {
            "input_games": len(observations),
            "inserted_forecasts": inserted,
            "ledger_counts": counts,
            "model_id": model.model_id,
            "store": str(args.store),
        }
    )
    return 0


def _report_to_dict(report: MetricReport, bin_count: int) -> dict[str, Any]:
    return {
        "accuracy": report.accuracy,
        "bin_count": bin_count,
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
        "forecast_count": report.forecast_count,
        "mean_brier_score": report.mean_brier_score,
        "mean_log_loss": report.mean_log_loss,
        "scope_note": "Historical fixture scoring only; not evidence of profitability or betting edge.",
    }


def _report(args: argparse.Namespace) -> int:
    pairs = read_forecasts_and_outcomes(args.store)
    _print_json(_report_to_dict(summarize_metrics(pairs, bin_count=args.bins), args.bins))
    return 0


def _ledger(args: argparse.Namespace) -> int:
    rows = read_forecast_ledger_rows(args.store)
    _print_json({"forecast_count": len(rows), "forecasts": rows})
    return 0


def _lichess_request(args: argparse.Namespace) -> LichessExportRequest:
    return LichessExportRequest(
        username=args.username,
        max_games=args.max_games,
        perf_types=args.perf_types,
        since_utc=args.since,
        until_utc=args.until,
    )


def _calibrate_lichess(args: argparse.Namespace) -> int:
    request_contract = _lichess_request(args)
    if not args.live:
        _print_json(
            {
                "mode": "dry-run",
                "network_access": False,
                "request_id": request_contract.request_id,
                "url": request_contract.canonical_url,
                "response_type": "application/x-ndjson",
                "single_request_only": True,
                "rate_limit_contract": "wait at least 60 seconds after HTTP 429",
                "would_create_store": False,
            }
        )
        return 0

    response = LichessHttpClient(live=True).fetch(request_contract)
    retrieved_at = datetime.now(timezone.utc)
    acquisitions = AcquisitionStore(args.store)
    acquisition = acquisitions.preserve_lichess_response(
        response, retrieved_at_utc=retrieved_at
    )
    disposition, reason = classify_lichess_response(response)
    if disposition == "blocked":
        acquisitions.assess(
            acquisition,
            disposition="blocked",
            reason_code=reason,
            classifier_version=LICHESS_CLASSIFIER_VERSION,
            detail="Lichess response was preserved but is not eligible for parsing",
            assessed_at_utc=retrieved_at,
        )
        if response.status_code == 429:
            raise LichessResponseError(
                "Lichess returned HTTP 429; wait a full minute before any new request"
            )
        raise LichessResponseError("Lichess response was preserved but blocked")
    acquisitions.assess(
        acquisition,
        disposition="candidate",
        reason_code=reason,
        classifier_version=LICHESS_CLASSIFIER_VERSION,
        detail="official Lichess NDJSON response preserved before parsing",
        assessed_at_utc=retrieved_at,
    )
    try:
        parsed = parse_lichess_ndjson(
            acquisitions.load_raw(acquisition), request_contract=request_contract
        )
        experiment = calibrate_models(
            parsed.observations,
            acquisition_id=acquisition.acquisition_id,
            created_at_utc=acquisition.retrieved_at_utc,
            train_fraction=args.train_fraction,
            draw_parameters=args.draw_grid,
            side_a_advantages=args.advantage_grid,
            initial_rating=args.initial_rating,
            rating_scale=args.rating_scale,
            k_factor=args.k_factor,
        )
    except (DomainValidationError, LichessParseError):
        acquisitions.assess(
            acquisition,
            disposition="parser_error",
            reason_code="strict_parser_or_chronology_rejected",
            classifier_version=LICHESS_PARSER_VERSION,
            detail="preserved Lichess response failed strict parsing or chronology",
            assessed_at_utc=retrieved_at,
        )
        raise
    acquisitions.assess(
        acquisition,
        disposition="validated",
        reason_code="strict_games_and_chronology_validated",
        classifier_version=LICHESS_PARSER_VERSION,
        detail=(
            f"validated {parsed.response_game_count} response games; "
            f"locally capped at {parsed.locally_capped_game_count}; "
            f"excluded {parsed.overlap_excluded_count} overlapping games; "
            f"promoted {len(parsed.observations)} no-lookahead games"
        ),
        assessed_at_utc=retrieved_at,
    )
    inserted_forecasts = CalibrationStore(args.store).record(acquisition, experiment)
    linked_matches = acquisitions.link_matches(
        acquisition,
        (observation.match_id for observation in parsed.observations),
        parser_version=LICHESS_PARSER_VERSION,
        linked_at_utc=retrieved_at,
    )
    report = read_calibration_report(
        args.store, experiment_id=experiment.experiment_id, bin_count=args.bins
    )
    compact_metrics = {
        source: {
            partition: {
                key: values[key]
                for key in (
                    "forecast_count",
                    "mean_brier_score",
                    "mean_log_loss",
                    "accuracy",
                )
            }
            for partition, values in partitions.items()
        }
        for source, partitions in report["reports"].items()
    }
    _print_json(
        {
            "mode": "live-public-lichess-calibration",
            "network_requests": 1,
            "acquisition_id": acquisition.acquisition_id,
            "content_hash": acquisition.content_hash,
            "games": len(parsed.observations),
            "response_games": parsed.response_game_count,
            "locally_capped_games": parsed.locally_capped_game_count,
            "overlap_excluded_games": parsed.overlap_excluded_count,
            "inserted_forecasts": inserted_forecasts,
            "linked_matches": linked_matches,
            "experiment_id": experiment.experiment_id,
            "selected_models": report["selected_models"],
            "metrics": compact_metrics,
            "scope_note": report["scope_note"],
        }
    )
    return 0


def _calibration_report(args: argparse.Namespace) -> int:
    _print_json(
        read_calibration_report(
            args.store, experiment_id=args.experiment, bin_count=args.bins
        )
    )
    return 0


def _acquisitions(args: argparse.Namespace) -> int:
    rows = read_acquisition_rows(args.store)
    _print_json({"acquisition_count": len(rows), "acquisitions": rows})
    return 0


def _ingest_chesscom_player(args: argparse.Namespace) -> int:
    request_contract = ChessComRequest.archives(args.username)
    if not 1 <= args.months <= 24:
        raise DomainValidationError("months must be between 1 and 24")
    if not args.live:
        _print_json(
            {
                "archive_index_request_id": request_contract.request_id,
                "archive_index_url": request_contract.canonical_url,
                "contact_environment": "PROBABILITY_LAB_CHESSCOM_CONTACT",
                "latest_months": args.months,
                "max_attempts_per_request": CHESSCOM_MAX_ATTEMPTS,
                "mode": "dry-run",
                "monthly_formats": ["json", "pgn"],
                "network_access": False,
                "request_order": "archive index, then JSON and PGN serially per month",
                "would_create_store": False,
            }
        )
        return 0
    contact = args.contact or os.environ.get("PROBABILITY_LAB_CHESSCOM_CONTACT")
    if not contact:
        raise DomainValidationError(
            "live Chess.com access requires --contact or "
            "PROBABILITY_LAB_CHESSCOM_CONTACT"
        )
    store = ChessComEvidenceStore(args.store)
    collector = ChessComCollector(
        ChessComHttpClient(live=True, contact=contact), store
    )
    result = collector.collect_latest_months(args.username, month_count=args.months)
    _print_json(
        {
            "archive_index_acquisition_id": result.index.acquisition.acquisition_id,
            "archive_months_available": len(result.index.parsed.months),
            "game_count": sum(
                len(bundle.json.parsed.games) for bundle in result.months
            ),
            "mode": "live-public-chesscom-serial-ingest",
            "months": [
                {
                    "bundle_id": bundle.bundle_id,
                    "json_acquisition_id": bundle.json.acquisition.acquisition_id,
                    "month": f"{bundle.month.year:04d}-{bundle.month.month:02d}",
                    "pgn_acquisition_id": bundle.pgn.acquisition.acquisition_id,
                    "games": len(bundle.json.parsed.games),
                }
                for bundle in result.months
            ],
            "network_requests": result.network_requests,
            "serial_requests": True,
            "store": str(args.store),
        }
    )
    return 0


def _ingest_chesscom_standard_subset(args: argparse.Namespace) -> int:
    request_contract = ChessComRequest.archives(args.username)
    if not 1 <= args.months <= 24:
        raise DomainValidationError("months must be between 1 and 24")
    if not args.live:
        _print_json(
            {
                "archive_index_request_id": request_contract.request_id,
                "archive_index_url": request_contract.canonical_url,
                "contract_version": CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
                "latest_months": args.months,
                "max_attempts_per_request": CHESSCOM_MAX_ATTEMPTS,
                "mode": "dry-run-standard-subset-quarantine",
                "network_access": False,
                "request_order": "archive index, then JSON and PGN serially per month",
                "standard_set_requirement": "exact-json-pgn-agreement",
                "unsupported_variant_action": "typed-content-addressed-quarantine",
                "would_create_store": False,
            }
        )
        return 0
    contact = args.contact or os.environ.get("PROBABILITY_LAB_CHESSCOM_CONTACT")
    if not contact:
        raise DomainValidationError(
            "live Chess.com access requires --contact or "
            "PROBABILITY_LAB_CHESSCOM_CONTACT"
        )
    store = ChessComStandardSubsetEvidenceStore(args.store)
    collector = ChessComStandardSubsetCollector(
        ChessComHttpClient(live=True, contact=contact), store
    )
    result = collector.collect_latest_months(args.username, month_count=args.months)
    _print_json(
        {
            "archive_index_acquisition_id": result.index.acquisition.acquisition_id,
            "archive_months_available": len(result.index.parsed.months),
            "contract_version": CHESSCOM_STANDARD_SUBSET_CONTRACT_VERSION,
            "mode": "live-public-chesscom-standard-subset-serial-ingest",
            "months": [
                {
                    "admitted_standard_games": bundle.admitted_game_count,
                    "bundle_id": bundle.bundle_id,
                    "json_acquisition_id": bundle.json.acquisition.acquisition_id,
                    "json_raw_games": bundle.json.parsed.raw_item_count,
                    "json_quarantined_games": len(
                        bundle.json.parsed.quarantined_games
                    ),
                    "month": f"{bundle.month.year:04d}-{bundle.month.month:02d}",
                    "pgn_acquisition_id": bundle.pgn.acquisition.acquisition_id,
                    "pgn_raw_games": bundle.pgn.parsed.raw_item_count,
                    "pgn_quarantined_games": len(
                        bundle.pgn.parsed.quarantined_games
                    ),
                    "quarantined_source_games": (
                        bundle.quarantined_source_game_count
                    ),
                }
                for bundle in result.months
            ],
            "network_requests": result.network_requests,
            "serial_requests": True,
            "store": str(args.store),
        }
    )
    return 0


def _chesscom_games(args: argparse.Namespace) -> int:
    rows = read_chesscom_game_rows(args.store, acquisition_id=args.acquisition)
    _print_json({"game_count": len(rows), "games": rows})
    return 0


def _list_chesscom_bundles(args: argparse.Namespace) -> int:
    inventory = read_trusted_chesscom_bundle_inventory(
        args.store,
        username=args.username,
        year=args.year,
        month=args.month,
        max_bundles=args.max_bundles,
    )
    _print_json(
        {
            **inventory.to_mapping(),
            "database_writes": False,
            "mode": "read-only-trusted-chesscom-bundle-inventory",
            "source_network_requests": 0,
        }
    )
    return 0


def _automate_chess_cohort(args: argparse.Namespace) -> int:
    """Advance the frozen-source cohort state machine under explicit permissions."""

    spec = load_cohort_automation_spec(args.spec.absolute())
    permissions = CohortAutomationPermissions(
        allow_source_writes=args.freeze_sources,
        allow_network=args.live_source,
        allow_engine_writes=args.run_engine,
        allow_derived_writes=args.write_derived,
        allow_output_writes=args.write_reports,
        allow_profile_writes=args.write_profiles,
    )

    def collector_factory(player: object) -> ChessComCollector:
        contact = args.contact or os.environ.get("PROBABILITY_LAB_CHESSCOM_CONTACT")
        if not contact:
            raise DomainValidationError(
                "live Chess.com cohort resolution requires --contact or "
                "PROBABILITY_LAB_CHESSCOM_CONTACT"
            )
        store_locator = getattr(player, "store_locator", None)
        if not isinstance(store_locator, str):
            raise DomainValidationError("cohort player store locator is invalid")
        return ChessComCollector(
            ChessComHttpClient(live=True, contact=contact),
            ChessComEvidenceStore(Path(store_locator)),
        )

    result = automate_chess_cohort(
        spec,
        permissions=permissions,
        collector_factory=(collector_factory if args.live_source else None),
    )
    payload = result.to_mapping()
    payload.update(
        {
            "engine_permission": args.run_engine,
            "network_permission": args.live_source,
            "source_write_permission": args.freeze_sources,
            "derived_write_permission": args.write_derived,
            "output_write_permission": args.write_reports,
            "profile_write_permission": args.write_profiles,
        }
    )
    _print_json(payload)
    return 0


def _prepare_chess_cohort_matchup(args: argparse.Namespace) -> int:
    """Prepare exactly two frozen profiles; never fit or score a matchup."""

    result = prepare_cohort_matchup_from_files(
        args.manifest.absolute(),
        args.target_event.absolute(),
        write_outputs=args.write,
    )
    _print_json(result.to_mapping())
    return 0


def _audit_chess_candidate_inventory(args: argparse.Namespace) -> int:
    """Rebuild the public game inventory; never fit, score, or use a holdout."""

    result = build_cohort_game_candidate_inventory_from_file(
        args.manifest.absolute(),
        write_output=args.write,
    )
    _print_json(result.to_mapping())
    return 0


def _plan_chess_candidate_expansion(args: argparse.Namespace) -> int:
    """Plan player-month expansion; never acquire, analyze, fit, or score."""

    result = build_cohort_candidate_expansion_from_file(
        args.manifest.absolute(),
        policy_path=(None if args.policy is None else args.policy.absolute()),
        write_output=args.write,
    )
    _print_json(result.to_mapping())
    return 0


def _audit_chess_candidate_expansion_sources(args: argparse.Namespace) -> int:
    """Audit exact local bundles; never collect, resolve, fit, or score."""

    manifest_path = _absolute_path(args.manifest, "--manifest")
    policy_path = (
        None if args.policy is None else _absolute_path(args.policy, "--policy")
    )
    store_bindings_path = (
        None
        if args.store_bindings is None
        else _absolute_path(args.store_bindings, "--store-bindings")
    )
    kwargs: dict[str, object] = {
        "operator_store_bindings": (
            None
            if store_bindings_path is None
            else load_candidate_expansion_operator_store_bindings(
                store_bindings_path
            )
        ),
        "write_output": args.write,
    }
    if policy_path is not None:
        kwargs["binding_policy"] = load_candidate_expansion_source_binding_policy(
            policy_path
        )
    result = build_cohort_candidate_expansion_source_binding_from_file(
        manifest_path,
        **kwargs,
    )
    _print_json(result.to_mapping())
    return 0


def _run_chess_cohort_performance_slice(args: argparse.Namespace) -> int:
    """Run one rebuilt expanded-cohort slice; dry-run is the default."""

    manifest_path = _absolute_path(args.manifest, "--manifest")
    binding_policy_path = _absolute_path(args.binding_policy, "--binding-policy")
    store_bindings_path = _absolute_path(args.store_bindings, "--store-bindings")
    clone_root = _absolute_path(args.clone_root, "--clone-root")
    mapping = _run_cohort_performance_production_slice_mapping_from_frozen_inputs(
        load_cohort_manifest(manifest_path),
        load_candidate_expansion_source_binding_policy(binding_policy_path),
        load_candidate_expansion_operator_store_bindings(store_bindings_path),
        clone_root,
        exact_window_ids=tuple(args.window_id),
        max_windows=args.max_windows,
        permissions=CohortPerformanceProductionSlicePermissions(
            allow_engine_writes=args.allow_engine_writes
        ),
    )
    _print_json(mapping)
    return 0


def _run_chess_cohort_cross_host_performance(args: argparse.Namespace) -> int:
    """Use accepted selection evidence with one separately pinned local engine."""

    manifest_path = _absolute_path(args.manifest, "--manifest")
    binding_policy_path = _absolute_path(args.binding_policy, "--binding-policy")
    store_bindings_path = _absolute_path(args.store_bindings, "--store-bindings")
    clone_root = _absolute_path(args.clone_root, "--clone-root")
    analysis_engine = _absolute_path(args.analysis_engine, "--analysis-engine")
    result = run_cross_host_cohort_performance_from_frozen_inputs(
        load_cohort_manifest(manifest_path),
        load_candidate_expansion_source_binding_policy(binding_policy_path),
        load_candidate_expansion_operator_store_bindings(store_bindings_path),
        clone_root,
        analysis_engine,
        exact_window_ids=tuple(args.window_id),
        max_windows=args.max_windows,
        permissions=CrossHostCohortPerformancePermissions(
            prepare_analysis_clones=args.prepare_analysis_clones,
            allow_engine_writes=args.allow_engine_writes,
        ),
    )
    _print_json(result.to_mapping())
    return 0


def _plan_chess_cohort_analysis_work(args: argparse.Namespace) -> int:
    """Replay clone coverage into exact work units without executing them."""

    manifest_path = _absolute_path(args.manifest, "--manifest")
    binding_policy_path = _absolute_path(args.binding_policy, "--binding-policy")
    store_bindings_path = _absolute_path(args.store_bindings, "--store-bindings")
    clone_root = _absolute_path(args.clone_root, "--clone-root")
    mapping = _build_cohort_analysis_work_plan_mapping_from_frozen_inputs(
        load_cohort_manifest(manifest_path),
        load_candidate_expansion_source_binding_policy(binding_policy_path),
        load_candidate_expansion_operator_store_bindings(store_bindings_path),
        clone_root,
    )
    _print_json(mapping)
    return 0


def _derive_chess_cohort_analysis_slice(args: argparse.Namespace) -> int:
    """Plan or explicitly derive one replayed cohort player unit."""

    manifest_path = _absolute_path(args.manifest, "--manifest")
    binding_policy_path = _absolute_path(args.binding_policy, "--binding-policy")
    store_bindings_path = _absolute_path(args.store_bindings, "--store-bindings")
    clone_root = _absolute_path(args.clone_root, "--clone-root")
    mapping = _run_cohort_derivation_slice_mapping_from_frozen_inputs(
        load_cohort_manifest(manifest_path),
        load_candidate_expansion_source_binding_policy(binding_policy_path),
        load_candidate_expansion_operator_store_bindings(store_bindings_path),
        clone_root,
        exact_username=args.username,
        max_runs_per_invocation=args.max_runs,
        max_games_per_invocation=args.max_games,
        max_positions_per_invocation=args.max_positions,
        allow_derived_writes=args.allow_derived_writes,
    )
    _print_json(mapping)
    return 0


def _acquire_chess_candidate_expansion_sources(args: argparse.Namespace) -> int:
    """Checkpoint fixed player-month bundles; never analyze, fit, or score."""

    manifest_path = _absolute_path(args.manifest, "--manifest")
    checkpoint_directory = _absolute_path(
        args.checkpoint_directory,
        "--checkpoint-directory",
    )
    store_bindings_path = (
        None
        if args.store_bindings is None
        else _absolute_path(args.store_bindings, "--store-bindings")
    )
    binding_policy_path = (
        None
        if args.binding_policy is None
        else _absolute_path(args.binding_policy, "--binding-policy")
    )
    acquisition_policy_path = (
        None
        if args.acquisition_policy is None
        else _absolute_path(args.acquisition_policy, "--acquisition-policy")
    )
    bindings = (
        None
        if store_bindings_path is None
        else load_candidate_expansion_store_destinations(
            store_bindings_path
        )
    )
    kwargs: dict[str, object] = {
        "checkpoint_directory": checkpoint_directory,
        "operator_store_bindings": bindings,
        "permissions": CandidateExpansionAcquisitionPermissions(
            allow_source_writes=args.freeze_sources,
            allow_network=args.live_source,
        ),
    }
    if binding_policy_path is not None:
        kwargs["binding_policy"] = load_candidate_expansion_source_binding_policy(
            binding_policy_path
        )
    if acquisition_policy_path is not None:
        kwargs["acquisition_policy"] = load_candidate_expansion_acquisition_policy(
            acquisition_policy_path
        )

    def collector_factory(
        player_id: str,
        store_path: Path,
    ) -> ChessComStandardSubsetCollector:
        contact = args.contact or os.environ.get(
            "PROBABILITY_LAB_CHESSCOM_CONTACT"
        )
        if not contact:
            raise DomainValidationError(
                "live fixed-month acquisition requires --contact or "
                "PROBABILITY_LAB_CHESSCOM_CONTACT"
            )
        return ChessComStandardSubsetCollector(
            ChessComHttpClient(live=True, contact=contact),
            ChessComStandardSubsetEvidenceStore(store_path),
        )

    result = execute_cohort_candidate_expansion_acquisition_from_file(
        manifest_path,
        collector_factory=(collector_factory if args.live_source else None),
        **kwargs,
    )
    _print_json(result.to_mapping())
    return 0


def _audit_chess_candidate_partition(args: argparse.Namespace) -> int:
    """Bind outcome-blind chronology/dependence receipts; never fit or score."""

    result = build_cohort_candidate_partition_from_file(
        _absolute_path(args.manifest, "--manifest"),
        spec_path=_absolute_path(args.spec, "--spec"),
        write_output=args.write,
    )
    _print_json(result.to_mapping())
    return 0


def _seal_chess_matchup_experiment_v1(args: argparse.Namespace) -> int:
    """Validate or publish a source-free prospective policy; never execute it."""

    seal = load_prospective_matchup_experiment_seal(
        _canonical_direct_input_path(args.spec, "--spec")
    )
    result = build_prospective_matchup_experiment_seal_result(
        seal,
        _canonical_direct_directory(args.output_directory, "--output-directory"),
        write_output=args.write,
    )
    _print_json(result.to_mapping())
    return 0


def _simulate_chess_matchup_experiment_v1(args: argparse.Namespace) -> int:
    """Replay a deterministic synthetic corpus; never acquire, fit, or score."""

    seal = load_prospective_matchup_experiment_seal(
        _canonical_direct_input_path(args.seal, "--seal")
    )
    policy = load_synthetic_matchup_simulation_policy(
        _canonical_direct_input_path(args.policy, "--policy")
    )
    result = build_synthetic_matchup_experiment_result(seal, policy)
    _print_json(result.to_mapping())
    return 0


def _audit_chess_candidate_master(args: argparse.Namespace) -> int:
    """Emit one atomic dry planning audit; no writer or execution route exists."""

    raw = render_cohort_candidate_master_dry_run_from_files(
        _absolute_path(args.manifest, "--manifest"),
        partition_spec_path=_absolute_path(args.partition_spec, "--partition-spec"),
        checkpoint_directory=_absolute_path(
            args.checkpoint_directory,
            "--checkpoint-directory",
        ),
        expansion_policy_path=(
            None
            if args.expansion_policy is None
            else _absolute_path(args.expansion_policy, "--expansion-policy")
        ),
        binding_policy_path=(
            None
            if args.binding_policy is None
            else _absolute_path(args.binding_policy, "--binding-policy")
        ),
        acquisition_policy_path=(
            None
            if args.acquisition_policy is None
            else _absolute_path(args.acquisition_policy, "--acquisition-policy")
        ),
        operator_store_bindings_path=(
            None
            if args.store_bindings is None
            else _absolute_path(args.store_bindings, "--store-bindings")
        ),
    )
    sys.stdout.write(raw.decode("utf-8"))
    return 0


def _build_chess_matchup_training_dataset(args: argparse.Namespace) -> int:
    """Construct frozen chronological rows; never fit or score a model."""

    result = build_cohort_matchup_training_dataset_from_file(
        args.manifest.absolute(),
        chronology_mode=CohortTrainingChronologyMode(args.chronology_mode),
        time_class=args.time_class,
        time_control=args.time_control,
        window_start_utc=args.window_start,
        window_end_utc=args.window_end,
        write_output=args.write,
    )
    _print_json(result.to_mapping())
    return 0


def _export_chesscom_pgn(args: argparse.Namespace) -> int:
    if not args.store.is_file():
        raise ChessComError(f"ledger does not exist: {args.store}")
    plan = plan_validated_chesscom_pgn_export(
        args.store, args.acquisition, args.output
    )
    if not args.write:
        _print_json(
            {
                "acquisition_id": args.acquisition,
                "byte_count": plan.byte_count,
                "content_hash": plan.content_hash,
                "mode": "dry-run",
                "output": str(args.output),
                "would_create_output": plan.would_create_output,
                "wrote_output": False,
            }
        )
        return 0
    byte_count, written_hash = write_validated_chesscom_pgn(
        args.store, args.acquisition, args.output
    )
    _print_json(
        {
            "acquisition_id": args.acquisition,
            "byte_count": byte_count,
            "content_hash": written_hash,
            "mode": "explicit-atomic-export",
            "output": str(args.output),
            "wrote_output": True,
        }
    )
    return 0


def _stockfish_lichess(args: argparse.Namespace) -> int:
    request_contract = LichessExportRequest(
        username=args.username,
        max_games=args.max_games,
        perf_types=args.perf_types,
        include_moves=True,
        since_utc=args.since,
        until_utc=args.until,
    )
    engine_config = StockfishConfig(
        engine_path=args.engine,
        node_limit=args.node_limit,
        hash_mebibytes=args.hash_mebibytes,
        timeout_seconds=args.timeout_seconds,
    )
    if args.live_source != args.run_engine:
        raise DomainValidationError(
            "live Stockfish analysis requires both --live-source and --run-engine"
        )
    if not args.live_source:
        _print_json(
            {
                "mode": "dry-run",
                "network_access": False,
                "engine_process": False,
                "request_id": request_contract.request_id,
                "url": request_contract.canonical_url,
                "engine_path": str(engine_config.engine_path),
                "node_limit": engine_config.node_limit,
                "threads": 1,
                "hash_mebibytes": engine_config.hash_mebibytes,
                "would_create_store": False,
                "scope": "post-game engine evidence only",
            }
        )
        return 0

    response = LichessHttpClient(live=True).fetch(request_contract)
    retrieved_at = datetime.now(timezone.utc)
    acquisitions = AcquisitionStore(args.store)
    acquisition = acquisitions.preserve_lichess_response(
        response, retrieved_at_utc=retrieved_at
    )
    disposition, reason = classify_lichess_response(response)
    if disposition == "blocked":
        acquisitions.assess(
            acquisition,
            disposition="blocked",
            reason_code=reason,
            classifier_version=LICHESS_CLASSIFIER_VERSION,
            detail="Lichess move response was preserved but is not eligible for parsing",
            assessed_at_utc=retrieved_at,
        )
        if response.status_code == 429:
            raise LichessResponseError(
                "Lichess returned HTTP 429; wait a full minute before any new request"
            )
        raise LichessResponseError("Lichess move response was preserved but blocked")
    acquisitions.assess(
        acquisition,
        disposition="candidate",
        reason_code=reason,
        classifier_version=LICHESS_CLASSIFIER_VERSION,
        detail="official Lichess NDJSON move response preserved before parsing",
        assessed_at_utc=retrieved_at,
    )
    try:
        parsed = parse_lichess_ndjson(
            acquisitions.load_raw(acquisition), request_contract=request_contract
        )
        games = games_from_observations(parsed.observations)
    except (DomainValidationError, LichessParseError):
        acquisitions.assess(
            acquisition,
            disposition="parser_error",
            reason_code="strict_move_parser_or_chronology_rejected",
            classifier_version=LICHESS_PARSER_VERSION,
            detail="preserved Lichess move response failed strict parsing or chronology",
            assessed_at_utc=retrieved_at,
        )
        raise
    acquisitions.assess(
        acquisition,
        disposition="validated",
        reason_code="strict_games_moves_and_chronology_validated",
        classifier_version=LICHESS_PARSER_VERSION,
        detail=(
            f"validated {parsed.response_game_count} response games with moves; "
            f"locally capped at {parsed.locally_capped_game_count}; "
            f"excluded {parsed.overlap_excluded_count} overlaps; "
            f"eligible for {len(games)} post-game analyses"
        ),
        assessed_at_utc=retrieved_at,
    )
    with StockfishRunner(engine_config) as runner:
        analysis = runner.analyse(games)
    recorded = EngineEvidenceStore(args.store).record(acquisition, analysis)
    _print_json(
        {
            "mode": "live-lichess-local-stockfish",
            "network_requests": 1,
            "engine_processes": 1,
            "acquisition_id": acquisition.acquisition_id,
            "content_hash": acquisition.content_hash,
            "response_games": parsed.response_game_count,
            "analysed_games": len(games),
            "analysed_positions": len(analysis.positions),
            "analysed_transitions": len(analysis.move_features),
            "run_id": recorded.run_id,
            "engine_name": analysis.engine.name,
            "engine_binary_sha256": analysis.engine.binary_sha256,
            "node_limit": engine_config.node_limit,
            "inserted_run": recorded.inserted_run,
            "inserted_positions": recorded.inserted_positions,
            "scope_note": (
                "Post-game engine evidence only; no engine feature entered a "
                "pre-match probability forecast."
            ),
        }
    )
    return 0


def _stockfish_report(args: argparse.Namespace) -> int:
    _print_json(read_engine_report(args.store, run_id=args.run))
    return 0


def _stockfish_replay(args: argparse.Namespace) -> int:
    if not args.run_engine:
        raise DomainValidationError("offline replay requires explicit --run-engine")
    if not args.store.is_file():
        raise LedgerError(f"ledger does not exist: {args.store}")
    request_contract = LichessExportRequest(
        username=args.username,
        max_games=args.max_games,
        perf_types=args.perf_types,
        include_moves=True,
        since_utc=args.since,
        until_utc=args.until,
    )
    engine_config = StockfishConfig(
        engine_path=args.engine,
        node_limit=args.node_limit,
        hash_mebibytes=args.hash_mebibytes,
        timeout_seconds=args.timeout_seconds,
    )
    acquisitions = AcquisitionStore(args.store)
    acquisition = acquisitions.get(args.acquisition)
    acquisitions.require_validated(acquisition)
    if acquisition.request_id != request_contract.request_id:
        raise DomainValidationError(
            "replay request arguments do not match the preserved acquisition"
        )
    parsed = parse_lichess_ndjson(
        acquisitions.load_raw(acquisition), request_contract=request_contract
    )
    games = games_from_observations(parsed.observations)
    with StockfishRunner(engine_config) as runner:
        analysis = runner.analyse(games)
    recorded = EngineEvidenceStore(args.store).record(acquisition, analysis)
    _print_json(
        {
            "mode": "offline-preserved-acquisition-local-stockfish",
            "network_requests": 0,
            "engine_processes": 1,
            "acquisition_id": acquisition.acquisition_id,
            "content_hash": acquisition.content_hash,
            "analysed_games": len(games),
            "analysed_positions": len(analysis.positions),
            "analysed_transitions": len(analysis.move_features),
            "run_id": recorded.run_id,
            "engine_name": analysis.engine.name,
            "engine_binary_sha256": analysis.engine.binary_sha256,
            "node_limit": engine_config.node_limit,
            "inserted_run": recorded.inserted_run,
            "inserted_positions": recorded.inserted_positions,
            "scope_note": (
                "Post-game engine evidence only; replay made no source request "
                "and no engine feature entered a pre-match probability forecast."
            ),
        }
    )
    return 0


def _extract_tactical_pgn(args: argparse.Namespace) -> int:
    batch = load_tactical_pgn(
        args.pgn,
        source_id=args.source_id,
        max_games=args.max_games,
        game_offset=args.game_offset,
    )
    config = TacticalExtractionConfig(
        scan_node_limit=args.scan_node_limit,
        validation_node_limit=args.validation_node_limit,
        scan_minimum_loss_cp=args.scan_minimum_loss_cp,
        validation_minimum_loss_cp=args.validation_minimum_loss_cp,
        max_candidates=args.max_candidates,
        hash_mebibytes=args.hash_mebibytes,
        timeout_seconds=args.timeout_seconds,
    )
    engine_config = StockfishConfig(
        engine_path=args.engine,
        node_limit=config.scan_node_limit,
        hash_mebibytes=config.hash_mebibytes,
        timeout_seconds=config.timeout_seconds,
    )
    input_positions = sum(len(game.moves) for game in batch.games)
    if input_positions > MAX_ANALYSIS_POSITIONS:
        raise DomainValidationError(
            f"selected PGN games exceed the {MAX_ANALYSIS_POSITIONS}-position scan limit; "
            "reduce --max-games"
        )
    if not args.run_engine:
        _print_json(
            {
                "mode": "dry-run-local-pgn-tactical-extraction",
                "network_access": False,
                "engine_process": False,
                "source_id": batch.source_id,
                "source_content_sha256": batch.source_content_sha256,
                "source_games": batch.response_game_count,
                "selected_games": batch.selected_game_count,
                "game_offset": batch.game_offset,
                "input_positions": input_positions,
                "engine_path": str(engine_config.engine_path),
                "scan_node_limit": config.scan_node_limit,
                "validation_node_limit": config.validation_node_limit,
                "max_candidates": config.max_candidates,
                "would_create_store": False,
                "scope": "post-game tactical candidates only",
            }
        )
        return 0

    extraction = extract_tactical_candidates(
        batch.games,
        engine_path=engine_config.engine_path,
        config=config,
    )
    recorded = TacticalEvidenceStore(args.store).record(batch, extraction)
    _print_json(
        {
            "mode": "local-pgn-two-stage-stockfish-extraction",
            "network_requests": 0,
            "engine_processes": 1 if extraction.deep_run_id is None else 2,
            "source_id": batch.source_id,
            "source_content_sha256": batch.source_content_sha256,
            "source_games": batch.response_game_count,
            "selected_games": batch.selected_game_count,
            "game_offset": batch.game_offset,
            "input_positions": input_positions,
            "cheap_run_id": extraction.cheap_run_id,
            "deep_run_id": extraction.deep_run_id,
            "shallow_shortlist_count": extraction.shallow_shortlist_count,
            "validated_candidate_count": len(extraction.validated_candidates),
            "run_id": recorded.run_id,
            "inserted_source": recorded.inserted_source,
            "inserted_source_preservation": recorded.inserted_source_preservation,
            "inserted_link_claims": recorded.inserted_link_claims,
            "inserted_run": recorded.inserted_run,
            "inserted_candidates": recorded.inserted_candidates,
            "scope_note": (
                "Candidates are outputs of the recorded Stockfish binary, fixed "
                "node limits, and research thresholds; they are not objective truth."
            ),
        }
    )
    return 0


def _plan_stockfish_events_pgn(args: argparse.Namespace) -> int:
    """Replay a local PGN into a compact, outcome-blind engine work receipt."""

    requested_source_id = (
        None
        if args.source_id is None
        else validate_engine_event_source_label(args.source_id)
    )
    batch = load_tactical_pgn(
        args.pgn,
        source_id=requested_source_id,
        max_games=args.max_games,
        game_offset=args.game_offset,
    )
    validate_engine_event_source_label(batch.source_id)
    _plan, plan_mapping = _build_engine_event_plan_mapping(
        batch.games,
        opening_index=load_bundled_engine_opening_prefix_index(),
    )
    _print_json(
        {
            "engine_processes": 0,
            "mode": "dry-run-local-pgn-stockfish-event-plan",
            "network_requests": 0,
            "plan": plan_mapping,
            "source": {
                "byte_count": batch.source_byte_length,
                "content_sha256": batch.source_content_sha256,
                "game_offset": batch.game_offset,
                "parser_version": TACTICAL_PGN_PARSER_VERSION,
                "response_game_count": batch.response_game_count,
                "selected_game_count": batch.selected_game_count,
                "source_id": batch.source_id,
                "trust_state": "strict-local-pgn-replayed-source-neutral",
            },
            "writes_performed": 0,
        }
    )
    return 0


def _plan_stockfish_screen_batch_pgn(args: argparse.Namespace) -> int:
    """Replay local PGN into one dry, deterministic screen batch."""

    if not args.run_engine:
        if args.engine is not None or args.store is not None:
            raise DomainValidationError(
                "--engine and --store require explicit --run-engine"
            )
    elif args.engine is None or args.store is None:
        raise DomainValidationError(
            "--run-engine requires absolute --engine and --store paths"
        )
    elif not args.engine.is_absolute() or not args.store.is_absolute():
        raise DomainValidationError(
            "--run-engine requires absolute --engine and --store paths"
        )

    requested_source_id = (
        None
        if args.source_id is None
        else validate_engine_event_source_label(args.source_id)
    )
    source = load_tactical_pgn(
        args.pgn,
        source_id=requested_source_id,
        max_games=args.max_games,
        game_offset=args.game_offset,
    )
    validate_engine_event_source_label(source.source_id)
    event_plan, event_mapping = _build_engine_event_plan_mapping(
        source.games,
        opening_index=load_bundled_engine_opening_prefix_index(),
    )
    execution_policy = EngineScreenExecutionPolicy(
        hash_mebibytes=args.hash_mebibytes,
        timeout_milliseconds=args.timeout_milliseconds,
        request_batch_size=args.request_batch_size,
    )
    if not args.run_engine:
        _work_plan, _batch, screening_mapping = (
            _build_engine_screen_batch_plan_after_replay(
                event_plan,
                event_plan_id=str(event_mapping["plan_id"]),
                batch_index=args.batch_index,
                completed_request_ids=(),
                execution_policy=execution_policy,
            )
        )
        _print_json(
            {
                "engine_processes": 0,
                "event_plan_id": event_mapping["plan_id"],
                "mode": "dry-run-local-pgn-stockfish-screen-batch",
                "network_requests": 0,
                "screening": screening_mapping,
                "source": {
                    "byte_count": source.source_byte_length,
                    "content_sha256": source.source_content_sha256,
                    "game_offset": source.game_offset,
                    "parser_version": TACTICAL_PGN_PARSER_VERSION,
                    "response_game_count": source.response_game_count,
                    "selected_game_count": source.selected_game_count,
                    "source_id": source.source_id,
                    "trust_state": "strict-local-pgn-replayed-source-neutral",
                },
                "writes_performed": 0,
            }
        )
        return 0
    workflow = _execute_stockfish_screen_batch_workflow_after_event_replay(
        event_plan,
        event_plan_id=str(event_mapping["plan_id"]),
        batch_index=args.batch_index,
        engine_path=args.engine,
        store_path=args.store,
        execution_policy=execution_policy,
    )
    result_mapping = workflow["result"]
    _print_json(
        {
            "engine_processes": workflow["engine_processes"],
            "event_plan_id": event_mapping["plan_id"],
            "mode": (
                "local-pgn-stockfish-screen-batch-recorded"
                if result_mapping is not None
                else "local-pgn-stockfish-screen-batch-already-complete"
            ),
            "network_requests": 0,
            "result": result_mapping,
            "screening": workflow["screening"],
            "source": {
                "byte_count": source.source_byte_length,
                "content_sha256": source.source_content_sha256,
                "game_offset": source.game_offset,
                "parser_version": TACTICAL_PGN_PARSER_VERSION,
                "response_game_count": source.response_game_count,
                "selected_game_count": source.selected_game_count,
                "source_id": source.source_id,
                "trust_state": "strict-local-pgn-replayed-source-neutral",
            },
            "store": workflow["store"],
            "writes_performed": workflow["writes_performed"],
        }
    )
    return 0


def _plan_stockfish_deep_requests_pgn(args: argparse.Namespace) -> int:
    """Plan, or explicitly execute, one exact deep request batch."""

    if not args.screen_store.is_absolute():
        raise DomainValidationError("--screen-store must be an absolute path")
    deep_execution_policy = EngineDeepExecutionPolicy(
        request_batch_size=args.deep_request_batch_size
    )
    if args.deep_batch_index < 0:
        raise DomainValidationError("--deep-batch-index must be nonnegative")
    if not args.run_engine:
        if args.engine is not None or args.deep_store is not None:
            raise DomainValidationError(
                "--engine and --deep-store require explicit --run-engine"
            )
    elif args.engine is None or args.deep_store is None:
        raise DomainValidationError(
            "--run-engine requires absolute --engine and --deep-store paths"
        )
    elif not args.engine.is_absolute() or not args.deep_store.is_absolute():
        raise DomainValidationError(
            "--run-engine requires absolute --engine and --deep-store paths"
        )
    requested_source_id = (
        None
        if args.source_id is None
        else validate_engine_event_source_label(args.source_id)
    )
    source = load_tactical_pgn(
        args.pgn,
        source_id=requested_source_id,
        max_games=args.max_games,
        game_offset=args.game_offset,
    )
    validate_engine_event_source_label(source.source_id)
    event_plan, event_mapping = _build_engine_event_plan_mapping(
        source.games,
        opening_index=load_bundled_engine_opening_prefix_index(),
    )
    execution_policy = EngineScreenExecutionPolicy(
        hash_mebibytes=args.hash_mebibytes,
        timeout_milliseconds=args.timeout_milliseconds,
        request_batch_size=args.request_batch_size,
    )
    work_plan = _derive_engine_screen_work_plan_after_replay(
        event_plan,
        str(event_mapping["plan_id"]),
        execution_policy,
    )
    evidence_set = _read_engine_screen_evidence_set_after_replay(
        args.screen_store,
        work_plan,
        engine_contract_id=args.engine_contract_id,
    )
    episode_plan, plan_mapping = _build_engine_episode_plan_mapping_after_replay(
        evidence_set
    )
    if not args.run_engine:
        deep_execution: dict[str, object]
        if episode_plan.deep_requests:
            _batch, batch_mapping = _build_engine_deep_batch_plan_after_replay(
                episode_plan,
                batch_index=args.deep_batch_index,
                completed_request_ids=(),
                execution_policy=deep_execution_policy,
            )
            deep_execution = {"batch": batch_mapping, "blockers": []}
        else:
            deep_execution = {
                "batch": None,
                "blockers": ["episode_plan_has_no_deep_requests"],
            }
        _print_json(
            {
                "deep_execution": deep_execution,
                "engine_processes": 0,
                "event_plan_id": event_mapping["plan_id"],
                "mode": "dry-run-local-pgn-stockfish-deep-request-plan",
                "network_requests": 0,
                "plan": plan_mapping,
                "source": {
                    "byte_count": source.source_byte_length,
                    "content_sha256": source.source_content_sha256,
                    "game_offset": source.game_offset,
                    "parser_version": TACTICAL_PGN_PARSER_VERSION,
                    "response_game_count": source.response_game_count,
                    "selected_game_count": source.selected_game_count,
                    "source_id": source.source_id,
                    "trust_state": "strict-local-pgn-replayed-source-neutral",
                },
                "store": {
                    "path_published": False,
                    "read_only": True,
                },
                "writes_performed": 0,
            }
        )
        return 0

    workflow = _execute_stockfish_deep_batch_workflow_after_episode_replay(
        episode_plan,
        batch_index=args.deep_batch_index,
        engine_path=args.engine,
        store_path=args.deep_store,
        execution_policy=deep_execution_policy,
    )
    _print_json(
        {
            "deep_execution": workflow["deep_execution"],
            "engine_processes": workflow["engine_processes"],
            "event_plan_id": event_mapping["plan_id"],
            "mode": (
                "local-pgn-stockfish-deep-batch-recorded"
                if workflow["result"] is not None
                else "local-pgn-stockfish-deep-batch-already-complete"
            ),
            "network_requests": 0,
            "plan": plan_mapping,
            "result": workflow["result"],
            "source": {
                "byte_count": source.source_byte_length,
                "content_sha256": source.source_content_sha256,
                "game_offset": source.game_offset,
                "parser_version": TACTICAL_PGN_PARSER_VERSION,
                "response_game_count": source.response_game_count,
                "selected_game_count": source.selected_game_count,
                "source_id": source.source_id,
                "trust_state": "strict-local-pgn-replayed-source-neutral",
            },
            "store": {
                **workflow["store"],
                "path_published": False,
                "screen_store_read_only": True,
            },
            "writes_performed": workflow["writes_performed"],
        }
    )
    return 0


def _report_selective_chess_game_v2(args: argparse.Namespace) -> int:
    """Replay retained evidence into Report v2 without engine or network work."""

    performance_store = _canonical_direct_input_path(
        args.performance_store, "performance store"
    )
    screen_store = _canonical_direct_input_path(args.screen_store, "screen store")
    deep_store = _canonical_direct_input_path(args.deep_store, "deep store")
    engine_pgn = _canonical_direct_input_path(args.engine_pgn, "engine PGN")
    clock_pgn = _canonical_direct_input_path(args.clock_pgn, "clock PGN")
    output = _canonical_direct_output_path(args.output, "selective report output")

    engine_source_id = validate_engine_event_source_label(args.engine_source_id)
    clock_source_id = validate_engine_event_source_label(args.clock_source_id)
    replay_bounds = PerformanceReplayBounds(
        max_games=args.max_games,
        max_positions=args.max_positions,
        max_transitions=args.max_transitions,
    )
    screen_policy = EngineScreenExecutionPolicy(
        request_batch_size=args.screen_request_batch_size,
        hash_mebibytes=args.screen_hash_mebibytes,
        timeout_milliseconds=args.screen_timeout_milliseconds,
    )
    engine_batch = load_tactical_pgn(
        engine_pgn,
        source_id=engine_source_id,
        max_games=args.engine_max_games,
        game_offset=args.engine_game_offset,
    )
    clock_batch = load_clock_evidence_batch(
        clock_pgn,
        source_id=clock_source_id,
        max_games=args.clock_max_games,
        game_offset=args.clock_game_offset,
    )
    opening_book = load_bundled_lichess_openings()
    opening_index = load_bundled_engine_opening_prefix_index()
    request = SelectiveGameReportWorkflowRequest(
        performance_store_path=performance_store,
        screen_store_path=screen_store,
        deep_store_path=deep_store,
        performance_run_id=args.performance_run_id,
        source_game_id=args.game_id,
        classification_evidence_id=args.classification_evidence_id,
        screen_engine_contract_id=args.screen_engine_contract_id,
        deep_engine_contract_id=args.deep_engine_contract_id,
        opening_book=opening_book,
        opening_index=opening_index,
        engine_source_batch=engine_batch,
        clock_batch=clock_batch,
        screen_execution_policy=screen_policy,
        replay_bounds=replay_bounds,
    )
    (
        report,
        canonical,
    ) = _rebuild_selective_game_analysis_report_and_bytes_from_workflow(request)
    digest = hashlib.sha256(canonical).hexdigest()
    mapping = json.loads(canonical)

    # Local locators are orchestration inputs, not portable report evidence.
    for private_path in (
        performance_store,
        screen_store,
        deep_store,
        engine_pgn,
        clock_pgn,
        output,
    ):
        if str(private_path).encode("utf-8") in canonical:
            raise DomainValidationError(
                "selective report canonical bytes expose a local path"
            )

    publication_status = "not-requested"
    if args.write:
        outcome = write_selective_game_analysis_report(output, report)
        verified = validate_selective_game_analysis_report_file_receipt(
            output,
            expected_sha256=outcome.sha256,
            expected_byte_count=outcome.byte_count,
        )
        if verified != canonical:
            raise SelectiveGameReportPublicationError(
                "selective report publication differs from replayed canonical bytes"
            )
        publication_status = "verified-present"

    audit = mapping["audit"]
    _print_json(
        {
            "canonical_report": {
                "byte_count": len(canonical),
                "report_id": mapping["report_id"],
                "sha256": digest,
            },
            "database_writes": False,
            "engine_processes": 0,
            "game_id": args.game_id,
            "local_input_paths_published_in_report": False,
            "mode": (
                "selective-game-analysis-report-v2-verified-publication"
                if args.write
                else "dry-run-selective-game-analysis-report-v2"
            ),
            "network_requests": 0,
            "performance_run_id": args.performance_run_id,
            "publication": {
                "output": str(output),
                "status": publication_status,
                "write_requested": args.write,
            },
            "selected_occurrence_count": audit["selected_occurrence_count"],
            "selected_occurrence_status_counts": audit[
                "occurrence_status_counts"
            ],
            "unique_assessment_count": audit["unique_assessment_count"],
        }
    )
    return 0


def _selective_analysis_multi_run_request_from_args(
    args: argparse.Namespace,
) -> SelectiveAnalysisMultiRunWorkflowRequest:
    """Build the shared retained-source request used by batch and catalog CLIs."""

    performance_store = _canonical_direct_input_path(
        args.performance_store, "performance store"
    )
    screen_store = _canonical_direct_input_path(args.screen_store, "screen store")
    deep_store = _canonical_direct_input_path(args.deep_store, "deep store")
    engine_pgn = _canonical_direct_input_path(args.engine_pgn, "engine PGN")
    clock_pgn = _canonical_direct_input_path(args.clock_pgn, "clock PGN")

    replay_bounds = PerformanceReplayBounds(
        max_games=args.max_games,
        max_positions=args.max_positions,
        max_transitions=args.max_transitions,
    )
    bounds = SelectiveAnalysisBatchBounds(
        max_engine_games=args.batch_max_engine_games,
        max_reports=args.batch_max_reports,
        max_selected_occurrences=args.batch_max_selected_occurrences,
    )
    screen_policy = EngineScreenExecutionPolicy(
        request_batch_size=args.screen_request_batch_size,
        hash_mebibytes=args.screen_hash_mebibytes,
        timeout_milliseconds=args.screen_timeout_milliseconds,
    )
    engine_batch = load_tactical_pgn(
        engine_pgn,
        source_id=validate_engine_event_source_label(args.engine_source_id),
        max_games=args.engine_max_games,
        game_offset=args.engine_game_offset,
    )
    clock_batch = load_clock_evidence_batch(
        clock_pgn,
        source_id=validate_engine_event_source_label(args.clock_source_id),
        max_games=args.clock_max_games,
        game_offset=args.clock_game_offset,
    )
    return SelectiveAnalysisMultiRunWorkflowRequest(
        performance_store_path=performance_store,
        screen_store_path=screen_store,
        deep_store_path=deep_store,
        performance_run_ids=tuple(args.performance_run_ids),
        screen_engine_contract_id=args.screen_engine_contract_id,
        deep_engine_contract_id=args.deep_engine_contract_id,
        opening_book=load_bundled_lichess_openings(),
        opening_index=load_bundled_engine_opening_prefix_index(),
        engine_source_batch=engine_batch,
        clock_batch=clock_batch,
        screen_execution_policy=screen_policy,
        replay_bounds=replay_bounds,
        bounds=bounds,
    )


def _report_selective_chess_batch_v2(args: argparse.Namespace) -> int:
    """Share one retained engine lane across a bounded Report v2 batch."""

    report_directory = _canonical_direct_directory(
        args.report_directory, "selective report directory"
    )
    request = _selective_analysis_multi_run_request_from_args(args)
    resolved = _resolve_selective_analysis_multi_run_workflow(request)

    planned_outputs = tuple(
        (
            _canonical_direct_output_path(
                report_directory
                / f"selective-game-analysis-report-v2-{item.report_id.rsplit(':', 1)[1]}.json",
                "selective report output",
            ),
            item,
        )
        for item in resolved.reports
    )
    publication_status = "not-requested"
    if args.write:
        # Prove every pre-existing destination before creating any absent file.
        for output, item in planned_outputs:
            if output.exists():
                existing = validate_selective_game_analysis_report_file_receipt(
                    output,
                    expected_sha256=item.sha256,
                    expected_byte_count=len(item.canonical_report_bytes),
                )
                if existing != item.canonical_report_bytes:
                    raise SelectiveGameReportPublicationError(
                        "selective batch preflight found conflicting report bytes"
                    )
        for output, item in planned_outputs:
            outcome = write_selective_game_analysis_report(output, item.report)
            verified = validate_selective_game_analysis_report_file_receipt(
                output,
                expected_sha256=outcome.sha256,
                expected_byte_count=outcome.byte_count,
            )
            if verified != item.canonical_report_bytes:
                raise SelectiveGameReportPublicationError(
                    "selective batch publication differs from replayed report bytes"
                )
        publication_status = (
            "verified-present" if planned_outputs else "nothing-to-publish"
        )

    _print_json(
        {
            "audit": resolved._immediate_audit_mapping(),
            "database_writes": False,
            "engine_processes": 0,
            "mode": (
                "selective-game-analysis-report-v2-batch-verified-publication"
                if args.write
                else "dry-run-selective-game-analysis-report-v2-batch"
            ),
            "network_requests": 0,
            "performance_run_ids": list(sorted(request.performance_run_ids)),
            "publication": {
                "file_names": [output.name for output, _item in planned_outputs],
                "status": publication_status,
                "write_requested": args.write,
            },
        }
    )
    return 0


def _catalog_selective_chess_reports_v1(args: argparse.Namespace) -> int:
    """Replay a bounded multi-run batch into one portable report index."""

    output = _canonical_direct_output_path(
        args.output, "selective report catalog output"
    )
    request = _selective_analysis_multi_run_request_from_args(args)
    catalog, canonical = _build_selective_game_report_catalog_and_bytes(request)
    mapping = json.loads(canonical)
    digest = hashlib.sha256(canonical).hexdigest()

    for private_path in (
        request.performance_store_path,
        request.screen_store_path,
        request.deep_store_path,
        args.engine_pgn,
        args.clock_pgn,
        output,
    ):
        if str(private_path).encode("utf-8") in canonical:
            raise DomainValidationError(
                "selective report catalog bytes expose a local path"
            )

    publication_status = "not-requested"
    if args.write:
        outcome = write_selective_game_report_catalog(output, catalog)
        verified = validate_selective_game_report_catalog_file_receipt(
            output,
            expected_sha256=outcome.sha256,
            expected_byte_count=outcome.byte_count,
        )
        if verified != canonical:
            raise SelectiveGameReportCatalogPublicationError(
                "catalog publication differs from replayed canonical bytes"
            )
        publication_status = "verified-present"

    _print_json(
        {
            "canonical_catalog": {
                "byte_count": len(canonical),
                "catalog_id": mapping["catalog_id"],
                "sha256": digest,
            },
            "database_writes": False,
            "engine_processes": 0,
            "mode": (
                "selective-game-report-catalog-v1-verified-publication"
                if args.write
                else "dry-run-selective-game-report-catalog-v1"
            ),
            "network_requests": 0,
            "performance_run_ids": list(sorted(request.performance_run_ids)),
            "publication": {
                "file_name": output.name,
                "status": publication_status,
                "write_requested": args.write,
            },
            "replayed_audit": {
                "blockers": mapping["blockers"],
                "claim_boundary": mapping["claim_boundary"],
                "coverage": mapping["coverage"],
            },
        }
    )
    return 0


def _deliver_selective_chess_analysis_v1(args: argparse.Namespace) -> int:
    """Replay once into a complete deterministic report-and-catalog delivery."""

    output_directory = _canonical_direct_directory(
        args.output_directory,
        "selective analysis delivery directory",
    )
    request = _selective_analysis_multi_run_request_from_args(args)
    _result, canonical = _deliver_selective_analysis_and_bytes(
        request,
        output_directory,
        write_output=args.write,
    )
    _print_json(json.loads(canonical))
    return 0


def _tactical_report(args: argparse.Namespace) -> int:
    _print_json(read_tactical_report(args.store, run_id=args.run))
    return 0


def _export_tactical_puzzles(args: argparse.Namespace) -> int:
    exported = read_tactical_puzzle_export(args.store, run_id=args.run)
    count = len(exported.records)
    message = (
        "no deep-validated tactical candidates; output would be empty"
        if count == 0
        else "only deep-validated tactical candidates are eligible"
    )
    if not args.write:
        _print_json(
            {
                "candidate_count": count,
                "message": message,
                "mode": "dry-run-read-only",
                "output": str(args.output),
                "provenance_mode": exported.provenance_mode,
                "run_id": exported.run_id,
                "store_writes": False,
                "would_create_output": not args.output.exists(),
                "wrote_output": False,
            }
        )
        return 0
    written = write_tactical_puzzle_jsonl(args.output, exported.records)
    _print_json(
        {
            "candidate_count": written,
            "message": message,
            "mode": "explicit-atomic-export",
            "output": str(args.output),
            "provenance_mode": exported.provenance_mode,
            "run_id": exported.run_id,
            "store_writes": False,
            "wrote_output": True,
        }
    )
    return 0


def _performance_source_selector(args: argparse.Namespace) -> PerformanceSourceSelector:
    return PerformanceSourceSelector(
        bundle_id=args.bundle,
        pgn_acquisition_id=args.pgn_acquisition,
    )


def _analyse_chesscom_performance(args: argparse.Namespace) -> int:
    """Plan read-only or explicitly run one bounded local Stockfish batch."""

    selector = _performance_source_selector(args)
    engine_config = StockfishConfig(
        engine_path=args.engine,
        node_limit=args.node_limit,
        hash_mebibytes=args.hash_mebibytes,
        timeout_seconds=args.timeout_seconds,
    )
    selected = read_validated_performance_games(
        args.store,
        username=args.username,
        acquisition_id=args.acquisition,
        source_selector=selector,
        game_offset=args.game_offset,
        max_games=args.max_games,
    )
    if not selected:
        raise DomainValidationError(
            "selected performance window contains no games; adjust --game-offset"
        )
    requested_positions = sum(len(game.uci_game.moves) + 1 for game in selected)
    if requested_positions > MAX_PERFORMANCE_BATCH_POSITIONS:
        raise DomainValidationError(
            "selected games exceed the bounded performance-position limit; "
            "reduce --max-games"
        )
    if not args.run_engine:
        _print_json(
            {
                "bundle_id": args.bundle,
                "engine_path": str(engine_config.engine_path),
                "engine_process": False,
                "game_offset": args.game_offset,
                "mode": "dry-run-read-only-performance-plan",
                "node_limit": engine_config.node_limit,
                "pgn_acquisition_id": selected[0].pgn_acquisition_id,
                "requested_positions": requested_positions,
                "selected_game_count": len(selected),
                "selected_game_ids": [game.source_game_id for game in selected],
                "store_writes": False,
                "source_network_requests": 0,
                "would_start_engine": True,
            }
        )
        return 0
    with CompleteStockfishPerformanceEngine(engine_config) as engine:
        result = run_performance_batch(
            args.store,
            username=args.username,
            acquisition_id=args.acquisition,
            source_selector=selector,
            engine=engine,
            game_offset=args.game_offset,
            max_games=args.max_games,
        )
        engine_name = engine.contract.engine_name
        engine_binary_sha256 = engine.contract.engine_binary_sha256
    _print_json(
        {
            "already_completed_count": result.already_completed_count,
            "analysed_game_count": result.analysed_game_count,
            "config_id": result.config_id,
            "engine_binary_sha256": engine_binary_sha256,
            "engine_name": engine_name,
            "inserted_player_summaries": result.inserted_player_summaries,
            "inserted_positions": result.inserted_positions,
            "inserted_run": result.inserted_run,
            "inserted_transitions": result.inserted_transitions,
            "engine_executable_network_behavior": "not_verified_by_probability_lab",
            "mode": "local-stockfish-retrospective-performance",
            "requested_positions": requested_positions,
            "run_id": result.run_id,
            "selected_game_count": result.selected_game_count,
            "source_network_requests": 0,
            "scope_note": (
                "Retrospective postgame evidence only; this run does not prove "
                "the features were available at historical game time."
            ),
        }
    )
    return 0


def _performance_status(args: argparse.Namespace) -> int:
    if not 1 <= args.max_rows <= 10_000:
        raise DomainValidationError("max-rows must be between 1 and 10000")
    selection_values = (
        tuple(args.bundle),
        tuple(args.json_acquisition),
        tuple(args.pgn_acquisition),
        tuple(args.run_id),
    )
    selection = (
        PerformanceDatasetSelection(
            bundle_ids=selection_values[0],
            json_acquisition_ids=selection_values[1],
            pgn_acquisition_ids=selection_values[2],
            run_ids=selection_values[3],
            max_rows=args.max_rows,
        )
        if any(selection_values)
        else None
    )
    value = read_performance_status(
        args.store,
        config_id=args.config,
        acquisition_id=args.acquisition,
        selection=selection,
    )
    _print_json(
        {
            **value,
            "mode": "read-only-performance-status",
            "store": str(args.store),
        }
    )
    return 0


def _derive_chess_analysis(args: argparse.Namespace) -> int:
    """Replay stored engine evidence into deterministic move/opening facts."""

    bounds = PerformanceReplayBounds(
        max_games=args.max_games,
        max_positions=args.max_positions,
        max_transitions=args.max_transitions,
    )
    requested_run_ids = tuple(args.run_id)
    book = load_bundled_lichess_openings()
    vocabulary = DEFAULT_MOVE_VOCABULARY
    if not args.write:
        persisted_runs = read_persisted_performance_runs(
            args.store,
            run_ids=requested_run_ids,
            bounds=bounds,
        )
        severity_counts: dict[str, int] = {}
        opening_status_counts: dict[str, int] = {}
        player_fact_counts: dict[str, int] = {}
        game_count = 0
        position_count = 0
        transition_count = 0
        for persisted in persisted_runs:
            for analysis in persisted.games:
                derived_at = datetime.now(timezone.utc)
                move = derive_move_game_evidence(
                    analysis,
                    source_run_id=persisted.run_id,
                    engine_contract=persisted.engine,
                    derived_at_utc=derived_at,
                    vocabulary=vocabulary,
                )
                classified = derive_game_classification_evidence(
                    analysis,
                    source_run_id=persisted.run_id,
                    engine_contract=persisted.engine,
                    book=book,
                    derived_at_utc=derived_at,
                )
                game_count += 1
                position_count += len(move.positions)
                transition_count += len(move.moves)
                opening_status = classified.opening.status
                opening_status_counts[opening_status] = (
                    opening_status_counts.get(opening_status, 0) + 1
                )
                for label in move.labels:
                    name = label.severity.value
                    severity_counts[name] = severity_counts.get(name, 0) + 1
                for fact in move.player_facts:
                    name = f"{fact.fact_kind.value}:{fact.status.value}"
                    player_fact_counts[name] = player_fact_counts.get(name, 0) + 1
        _print_json(
            {
                "engine_process_started": False,
                "game_count": game_count,
                "mode": "dry-run-read-only-derived-chess-analysis",
                "move_label_scope": "both_colors_all_moves",
                "move_severity_counts": severity_counts,
                "move_vocabulary_id": vocabulary.vocabulary_id,
                "opening_corpus_id": book.corpus_id,
                "opening_status_counts": opening_status_counts,
                "player_fact_scope": "both_colors_per_game",
                "player_fact_counts": player_fact_counts,
                "position_count": position_count,
                "requested_run_ids": requested_run_ids,
                "source_network_requests": 0,
                "store_writes": False,
                "transition_count": transition_count,
                "would_install_additive_schemas": True,
            }
        )
        return 0

    result = run_analysis_pipeline(
        args.store,
        run_ids=requested_run_ids,
        opening_book=book,
        move_vocabulary=vocabulary,
        clock=lambda: datetime.now(timezone.utc),
        replay_bounds=bounds,
    )
    game_audits = []
    for game in result.games:
        game_audits.append(
            {
                "classification": {
                    "evidence_id": game.chess_classification.evidence_id,
                    "error_message": game.chess_classification.error_message,
                    "error_type": game.chess_classification.error_type,
                    "inserted_rows": dict(
                        game.chess_classification.inserted_rows
                    ),
                    "status": game.chess_classification.status,
                },
                "move_vocabulary": {
                    "evidence_id": game.move_vocabulary.evidence_id,
                    "error_message": game.move_vocabulary.error_message,
                    "error_type": game.move_vocabulary.error_type,
                    "inserted_rows": dict(game.move_vocabulary.inserted_rows),
                    "status": game.move_vocabulary.status,
                },
                "source_game_id": game.source_game_id,
                "source_run_id": game.source_run_id,
                "status": game.status,
            }
        )
    _print_json(
        {
            "engine_process_started": False,
            "error_games": result.error_games,
            "existing_games": result.existing_games,
            "game_audits": game_audits,
            "inserted_games": result.inserted_games,
            "mode": "append-only-derived-chess-analysis",
            "move_vocabulary_id": result.move_vocabulary_id,
            "opening_corpus_id": result.opening_corpus_id,
            "requested_run_ids": result.requested_run_ids,
            "source_network_requests": 0,
            "store_writes": True,
        }
    )
    return 2 if result.error_games else 0


def _annotated_output_exists(output_path: Path) -> bool:
    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise AnnotatedReplayError("annotated replay output path must be absolute")
    try:
        parent_status = output_path.parent.lstat()
    except FileNotFoundError:
        raise AnnotatedReplayError(
            "annotated replay output directory does not exist"
        ) from None
    if stat.S_ISLNK(parent_status.st_mode) or not stat.S_ISDIR(parent_status.st_mode):
        raise AnnotatedReplayError(
            "annotated replay output directory must be direct"
        )
    try:
        output_path.lstat()
    except FileNotFoundError:
        return False
    return True


def _annotate_chess_game(args: argparse.Namespace) -> int:
    """Build one facts-first replay from an exact persisted performance game."""

    bounds = PerformanceReplayBounds(
        max_games=args.max_games,
        max_positions=args.max_positions,
        max_transitions=args.max_transitions,
    )
    persisted_runs = read_persisted_performance_runs(
        args.store,
        run_ids=(args.run_id,),
        bounds=bounds,
    )
    if len(persisted_runs) != 1 or persisted_runs[0].run_id != args.run_id:
        raise AnnotatedReplayError(
            "annotated replay requires exactly one matching performance run"
        )
    persisted = persisted_runs[0]
    selected = tuple(
        item for item in persisted.games if item.game.source_game_id == args.game_id
    )
    if len(selected) != 1:
        raise AnnotatedReplayError(
            "annotated replay game ID does not resolve exactly once in the run"
        )
    analysis = selected[0]
    book = load_bundled_lichess_openings()
    move = derive_move_game_evidence(
        analysis,
        source_run_id=persisted.run_id,
        engine_contract=persisted.engine,
        derived_at_utc=persisted.recorded_at_utc,
        vocabulary=DEFAULT_MOVE_VOCABULARY,
    )
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=persisted.run_id,
        engine_contract=persisted.engine,
        book=book,
        derived_at_utc=persisted.recorded_at_utc,
    )
    policy = AnnotatedReplayPolicy(
        minimum_variation_severity=MoveSeverity(args.minimum_variation_severity),
        displayed_variation_plies=args.variation_plies,
        maximum_variations=args.max_variations,
    )
    replay = build_annotated_game_replay(
        move,
        classified,
        engine_contract=persisted.engine,
        policy=policy,
    )
    encoded = render_annotated_game_replay_json(replay)
    output_exists = _annotated_output_exists(args.output)
    digest = hashlib.sha256(encoded).hexdigest()
    output_created = False
    if args.write:
        byte_count, digest = write_annotated_game_replay(args.output, replay)
        if byte_count != len(encoded):
            raise AnnotatedReplayError("annotated replay writer byte count changed")
        output_created = True

    authority_counts: dict[str, int] = {}
    for item in replay.moves:
        for fact in item.facts:
            authority_counts[fact.authority] = authority_counts.get(fact.authority, 0) + 1
    _print_json(
        {
            "black_username": replay.black_username,
            "database_writes": False,
            "engine_process_started": False,
            "fact_counts_by_authority": authority_counts,
            "game_id": replay.source_game_id,
            "mode": (
                "atomic-annotated-game-replay"
                if args.write
                else "dry-run-read-only-annotated-game-replay"
            ),
            "motif_count": sum(len(item.notation.motifs) for item in replay.moves),
            "move_count": len(replay.moves),
            "opening": {
                "corpus_id": replay.opening_corpus_id,
                "eco": replay.opening_eco,
                "name": replay.opening_name,
                "status": replay.opening_status,
            },
            "output": str(args.output),
            "output_already_existed": output_exists,
            "output_bytes": len(encoded),
            "output_created": output_created,
            "output_sha256": digest,
            "replay_id": replay.replay_id,
            "result": replay.result,
            "run_id": replay.source_run_id,
            "source_network_requests": 0,
            "variation_count": sum(
                item.engine_preferred_alternative is not None for item in replay.moves
            ),
            "white_username": replay.white_username,
            "would_create_output": (not args.write and not output_exists),
        }
    )
    return 0


def _game_analysis_output_exists(output_path: Path) -> bool:
    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise GameAnalysisReportError(
            "game analysis report output path must be absolute"
        )
    try:
        parent_status = output_path.parent.lstat()
    except FileNotFoundError:
        raise GameAnalysisReportError(
            "game analysis report output directory does not exist"
        ) from None
    if stat.S_ISLNK(parent_status.st_mode) or not stat.S_ISDIR(parent_status.st_mode):
        raise GameAnalysisReportError(
            "game analysis report output directory must be direct"
        )
    try:
        output_path.lstat()
    except FileNotFoundError:
        return False
    return True


def _report_chess_game(args: argparse.Namespace) -> int:
    """Join one persisted analysis with exact local PGN clock evidence."""

    bounds = PerformanceReplayBounds(
        max_games=args.max_games,
        max_positions=args.max_positions,
        max_transitions=args.max_transitions,
    )
    persisted_runs = read_persisted_performance_runs(
        args.store,
        run_ids=(args.run_id,),
        bounds=bounds,
    )
    if len(persisted_runs) != 1 or persisted_runs[0].run_id != args.run_id:
        raise GameAnalysisReportError(
            "game analysis report requires exactly one matching performance run"
        )
    persisted = persisted_runs[0]
    selected = tuple(
        item for item in persisted.games if item.game.source_game_id == args.game_id
    )
    if len(selected) != 1:
        raise GameAnalysisReportError(
            "game analysis report game ID does not resolve exactly once in the run"
        )
    analysis = selected[0]
    move = derive_move_game_evidence(
        analysis,
        source_run_id=persisted.run_id,
        engine_contract=persisted.engine,
        derived_at_utc=persisted.recorded_at_utc,
        vocabulary=DEFAULT_MOVE_VOCABULARY,
    )
    classified = derive_game_classification_evidence(
        analysis,
        source_run_id=persisted.run_id,
        engine_contract=persisted.engine,
        book=load_bundled_lichess_openings(),
        derived_at_utc=persisted.recorded_at_utc,
    )
    clock_batch = load_clock_evidence_batch(
        args.clock_pgn,
        source_id=args.clock_source_id,
        max_games=args.clock_max_games,
        game_offset=args.clock_game_offset,
    )
    replay_policy = AnnotatedReplayPolicy(
        minimum_variation_severity=MoveSeverity(args.minimum_variation_severity),
        displayed_variation_plies=args.variation_plies,
        maximum_variations=args.max_variations,
    )
    report_policy = GameAnalysisReportPolicy(
        minimum_critical_severity=MoveSeverity(args.minimum_critical_severity),
        maximum_critical_moments=args.max_critical_moments,
    )
    report = build_game_analysis_report(
        analysis.game,
        move,
        classified,
        engine_contract=persisted.engine,
        clock_batch=clock_batch,
        policy=report_policy,
        replay_policy=replay_policy,
    )
    encoded = render_game_analysis_report_json(report)
    mapping = json.loads(encoded)
    output_exists = _game_analysis_output_exists(args.output)
    digest = hashlib.sha256(encoded).hexdigest()
    output_created = False
    if args.write:
        byte_count, digest = write_game_analysis_report(args.output, report)
        if byte_count != len(encoded):
            raise GameAnalysisReportError(
                "game analysis report writer byte count changed"
            )
        output_created = True
    critical_summary = [
        {
            "elapsed_move_ms": item["clock"]["elapsed_move_ms"],
            "phase": item["clock"]["phase"],
            "player_username": item["player_username"],
            "ply": item["ply"],
            "san": item["san"],
            "selection_rank": item["selection_rank"],
            "severity": item["engine"]["severity"],
            "wdl_loss_millionths": item["engine"]["wdl_loss_millionths"],
        }
        for item in mapping["critical_moment_selection"]["selected_moments"]
    ]
    _print_json(
        {
            "clock_observed_move_count": sum(
                player["clock_summary"]["clock_observed_move_count"]
                for player in mapping["players"]
            ),
            "critical_moment_count": mapping["critical_moment_selection"][
                "selected_count"
            ],
            "critical_moments": critical_summary,
            "database_writes": False,
            "engine_process_started": False,
            "game_id": analysis.game.source_game_id,
            "mode": (
                "atomic-game-analysis-report"
                if args.write
                else "dry-run-read-only-game-analysis-report"
            ),
            "move_count": len(mapping["moves"]),
            "longest_observed_moves_by_player": [
                {
                    "player_color": player["player_color"],
                    "player_username": player["player_username"],
                    "moves": player["longest_observed_moves"],
                }
                for player in mapping["players"]
            ],
            "opening": mapping["opening"],
            "outcome_path_audit": mapping["outcome_path_audit"],
            "output": str(args.output),
            "output_already_existed": output_exists,
            "output_bytes": len(encoded),
            "output_created": output_created,
            "output_sha256": digest,
            "report_id": mapping["report_id"],
            "source_network_requests": 0,
            "would_create_output": (not args.write and not output_exists),
        }
    )
    return 0


def _plan_game_analysis(args: argparse.Namespace) -> int:
    """Resolve one exact frozen game into a no-execution readiness plan."""

    policy = GameAnalysisWorkflowPolicy(
        maximum_candidate_runs=args.max_candidate_runs,
        maximum_replay_games=args.max_games,
        maximum_replay_positions=args.max_positions,
        maximum_replay_transitions=args.max_transitions,
    )
    plan = build_game_analysis_workflow_plan(
        args.store,
        game_url=args.game_url,
        policy=policy,
    )
    encoded = render_game_analysis_workflow_plan(plan)
    mapping = json.loads(encoded)
    candidate_summaries = [
        {
            "classification_status": item["stages"]["classification_evidence"][
                "status"
            ],
            "clock_status": item["stages"]["clock_evidence"]["status"],
            "move_status": item["stages"]["move_evidence"]["status"],
            "report_id": item["stages"]["report"]["report_id"],
            "report_status": item["stages"]["report"]["status"],
            "run_id": item["lineage"]["run_id"],
            "source_game_id": item["game"]["source_game_id"],
        }
        for item in mapping["candidates"]
    ]
    _print_json(
        {
            "candidate_count": mapping["candidate_count"],
            "candidates": candidate_summaries,
            "canonical_game_url": mapping["request"]["canonical_game_url"],
            "database_writes": False,
            "engine_processes_started": 0,
            "mode": "dry-run-read-only-game-analysis-workflow-plan",
            "network_requests": 0,
            "plan_bytes": len(encoded),
            "plan_id": mapping["plan_id"],
            "plan_sha256": hashlib.sha256(encoded).hexdigest(),
            "required_actions": mapping["required_actions"],
            "selection": mapping["selection"],
            "status": mapping["status"],
            "store_path_published_in_plan": False,
        }
    )
    return 0


def _execute_game_analysis(args: argparse.Namespace) -> int:
    """Execute only the exact game-local actions explicitly authorized."""

    policy = GameAnalysisWorkflowPolicy(
        maximum_candidate_runs=args.max_candidate_runs,
        maximum_replay_games=args.max_games,
        maximum_replay_positions=args.max_positions,
        maximum_replay_transitions=args.max_transitions,
    )
    spec = build_game_analysis_execution_spec(
        game_url=args.game_url,
        workflow_policy=policy,
        pinned_performance_run_id=args.run_id,
    )
    permissions = GameAnalysisExecutionPermissions(
        allow_source_acquisition=args.allow_source_acquisition,
        allow_engine_analysis=args.allow_engine_analysis,
        allow_derived_evidence_write=args.allow_derived_writes,
        allow_report_publication=args.write_report,
    )
    result = execute_game_analysis_workflow(
        args.store,
        spec=spec,
        permissions=permissions,
        report_output_path=args.output,
    )
    _print_json(json.loads(render_game_analysis_execution_result(result)))
    return 0


def _describe_chess_analysis(args: argparse.Namespace) -> int:
    """Read exact derived evidence into a deterministic descriptive report."""

    bounds = DescriptiveAnalysisBounds(
        max_runs=args.max_runs,
        max_games=args.max_games,
        max_moves=args.max_moves,
        max_positions=args.max_positions,
        max_opening_rows=args.max_opening_rows,
        max_groups=args.max_groups,
        minimum_group_games=args.minimum_group_games,
        minimum_group_moves=args.minimum_group_moves,
    )
    opening_corpus_id = args.opening_corpus_id
    if opening_corpus_id is None:
        opening_corpus_id = load_bundled_lichess_openings().corpus_id
    report = build_descriptive_report(
        args.store,
        source_run_ids=tuple(args.run_id),
        tracked_username=args.username,
        vocabulary_id=args.vocabulary_id,
        opening_corpus_id=opening_corpus_id,
        bounds=bounds,
    )
    _print_json(
        {
            **report.identity_payload(),
            "database_writes": False,
            "engine_process_started": False,
            "mode": "read-only-descriptive-chess-analysis",
            "report_id": report.report_id,
            "source_network_requests": 0,
        }
    )
    return 0


def _profile_chess_analysis(args: argparse.Namespace) -> int:
    """Adapt exact derived evidence into bounded player-profile observations."""

    book = load_bundled_lichess_openings()
    opening_corpus_id = (
        book.corpus_id
        if args.opening_corpus_id is None
        else args.opening_corpus_id
    )
    selection = ProfileAdapterSelection(
        source_run_ids=tuple(sorted(args.run_id)),
        tracked_username=args.username.strip().casefold(),
        expected_engine_config_id=args.engine_config,
        move_vocabulary_id=args.vocabulary_id,
        opening_corpus_id=opening_corpus_id,
        expected_rated=args.expected_rated,
    )
    bounds = ProfileAdapterBounds(
        max_runs=args.max_runs,
        max_games=args.max_games,
        max_moves=args.max_moves,
        max_positions=args.max_positions,
        max_opening_rows=args.max_opening_rows,
        max_groups=args.max_groups,
    )
    batch = read_player_profile_observations(
        args.store,
        selection=selection,
        opening_book=book,
        bounds=bounds,
    )
    color_counts: dict[str, int] = {}
    control_counts: dict[str, int] = {}
    opening_status_counts: dict[str, int] = {}
    outcome_counts: dict[str, int] = {}
    measurement_status_counts: dict[str, int] = {}
    for observation in batch.observations:
        color_counts[observation.color.value] = (
            color_counts.get(observation.color.value, 0) + 1
        )
        control_counts[observation.normalized_control_id] = (
            control_counts.get(observation.normalized_control_id, 0) + 1
        )
        opening_status_counts[observation.opening.status.value] = (
            opening_status_counts.get(observation.opening.status.value, 0) + 1
        )
        outcome_counts[observation.outcome.value] = (
            outcome_counts.get(observation.outcome.value, 0) + 1
        )
        for measurement in observation.measurements:
            measurement_status_counts[measurement.status.value] = (
                measurement_status_counts.get(measurement.status.value, 0) + 1
            )
    event_starts = tuple(item.event_start_utc for item in batch.observations)
    availability_times = tuple(item.observed_at_utc for item in batch.observations)
    _print_json(
        {
            "availability_policy_version": PROFILE_AVAILABILITY_POLICY_VERSION,
            "batch_id": batch.batch_id,
            "color_counts": color_counts,
            "database_writes": False,
            "engine_config_id": batch.vocabulary.engine_config_id,
            "engine_process_started": False,
            "expected_rated": batch.selection.expected_rated,
            "excluded_game_count": batch.rated_partition.excluded_game_count,
            "first_event_start_utc": (
                utc_text(min(event_starts)) if event_starts else None
            ),
            "first_observed_at_utc": (
                utc_text(min(availability_times)) if availability_times else None
            ),
            "included_game_count": batch.rated_partition.included_game_count,
            "last_event_start_utc": (
                utc_text(max(event_starts)) if event_starts else None
            ),
            "last_observed_at_utc": (
                utc_text(max(availability_times)) if availability_times else None
            ),
            "measurement_cell_count": sum(
                len(item.measurements) for item in batch.observations
            ),
            "measurement_status_counts": measurement_status_counts,
            "metric_names": [
                item.name for item in batch.vocabulary.metric_specs
            ],
            "metric_vocabulary_id": batch.vocabulary.metric_vocabulary_id,
            "mode": "read-only-player-profile-observations",
            "move_vocabulary_id": batch.vocabulary.move_vocabulary_id,
            "normalized_control_counts": control_counts,
            "observation_count": len(batch.observations),
            "opening_corpus_id": batch.vocabulary.opening_corpus_id,
            "opening_status_counts": opening_status_counts,
            "outcome_counts": outcome_counts,
            "rating_evidence": "deliberately-absent-postgame-source-only",
            "rated_partition": batch.rated_partition.to_mapping(),
            "rated_partition_id": batch.rated_partition.partition_id,
            "requested_run_ids": batch.selection.source_run_ids,
            "selection_id": batch.selection.selection_id,
            "source_network_requests": 0,
            "tracked_username": batch.selection.tracked_username,
            "verified_game_count": batch.rated_partition.verified_game_count,
        }
    )
    return 0


def _compare_player_research(args: argparse.Namespace) -> int:
    selection = PerformanceDatasetSelection(
        run_ids=tuple(args.run_id),
        max_rows=2_000,
    )
    rows = read_chronological_player_performance(
        args.store,
        config_id=args.config,
        username=args.username,
        selection=selection,
    )
    inputs = build_player_research_inputs(rows)
    source_manifest = read_strict_source_manifest(
        args.store,
        tracked_player=args.username,
    )
    result = run_player_research(
        inputs,
        strict_source_manifest=source_manifest,
        opponent_limit=args.opponent_limit,
    )
    wrote_output = False
    byte_count = 0
    if args.write:
        byte_count = write_player_study_report(args.output, result)
        wrote_output = True
    coverage = result.report["coverage"]
    if not isinstance(coverage, Mapping):
        raise DomainValidationError("player study coverage is malformed")
    comparison = result.comparison
    _print_json(
        {
            "analysed_game_count": len(inputs.observations),
            "baseline_mean_brier_score": comparison.rating_baseline.mean_brier_score,
            "baseline_mean_log_loss": comparison.rating_baseline.mean_log_loss,
            "byte_count": byte_count,
            "claim_status": comparison.claim_status,
            "comparison_report_id": comparison.report_id,
            "coverage_status": coverage["coverage_status"],
            "dataset_id": inputs.dataset_id,
            "enriched_mean_brier_score": comparison.enriched.mean_brier_score,
            "enriched_mean_log_loss": comparison.enriched.mean_log_loss,
            "mode": (
                "explicit-atomic-player-study-report"
                if args.write
                else "dry-run-read-only-player-study"
            ),
            "output": str(args.output),
            "report_id": result.report["report_id"],
            "run_ids": list(inputs.run_ids),
            "strict_source_game_count": coverage["strict_source_game_count"],
            "wrote_output": wrote_output,
        }
    )
    return 0


def _seal_player_holdout(args: argparse.Namespace) -> int:
    selection = PerformanceDatasetSelection(
        run_ids=tuple(args.development_run_id),
        max_rows=2_000,
    )
    rows = read_chronological_player_performance(
        args.store,
        config_id=args.config,
        username=args.username,
        selection=selection,
    )
    windows = TemporalHoldoutWindows(
        args.development_start,
        args.holdout_start,
        args.holdout_end,
    )
    development, holdout = partition_player_research_rows(rows, windows)
    if holdout:
        raise DomainValidationError(
            "development run selection contains holdout games"
        )
    manifest = read_strict_bundle_game_manifest(
        args.store,
        username=args.username,
        bundle_ids=tuple(args.development_bundle_id),
    )
    seal = seal_player_holdout(
        development,
        source_manifest=manifest,
        windows=windows,
        sealed_at_utc=(args.sealed_at or datetime.now(timezone.utc)),
        selected_variant_label=args.selected_model,
    )
    wrote_output = False
    byte_count = 0
    if args.write:
        byte_count = write_player_holdout_seal(args.output, seal)
        wrote_output = True
    selected = seal.payload["selected_variant"]
    development_value = seal.payload["development"]
    assert isinstance(selected, Mapping)
    assert isinstance(development_value, Mapping)
    _print_json(
        {
            "byte_count": byte_count,
            "candidate_metrics": development_value["candidate_metrics"],
            "development_game_count": len(development),
            "mode": (
                "explicit-atomic-player-holdout-seal"
                if args.write
                else "dry-run-read-only-player-holdout-seal"
            ),
            "output": str(args.output),
            "seal_id": seal.seal_id,
            "selected_variant_label": selected["variant_label"],
            "source_manifest_id": development_value["source_manifest_id"],
            "wrote_output": wrote_output,
        }
    )
    return 0


def _evaluate_player_holdout(args: argparse.Namespace) -> int:
    seal = read_player_holdout_seal(args.seal)
    development_value = seal.payload["development"]
    if not isinstance(development_value, Mapping):
        raise DomainValidationError("holdout seal development section is malformed")
    identity = development_value["identity"]
    if not isinstance(identity, Mapping):
        raise DomainValidationError("holdout seal development identity is malformed")
    run_ids = tuple(args.development_run_id) + tuple(args.holdout_run_id)
    if len(set(run_ids)) != len(run_ids):
        raise DomainValidationError("development and holdout run IDs must be unique")
    selection = PerformanceDatasetSelection(run_ids=run_ids, max_rows=2_000)
    rows = read_chronological_player_performance(
        args.store,
        config_id=str(identity["config_id"]),
        username=str(seal.payload["tracked_player"]),
        selection=selection,
    )
    windows_value = seal.payload["windows"]
    assert isinstance(windows_value, Mapping)
    windows = TemporalHoldoutWindows(
        parse_utc_text(
            str(windows_value["development_start_utc"]),
            "development_start_utc",
        ),
        parse_utc_text(
            str(windows_value["holdout_start_utc"]), "holdout_start_utc"
        ),
        parse_utc_text(
            str(windows_value["holdout_end_utc"]), "holdout_end_utc"
        ),
    )
    development, holdout = partition_player_research_rows(rows, windows)
    sealed_source_manifest = development_value["source_manifest"]
    if not isinstance(sealed_source_manifest, Mapping):
        raise DomainValidationError(
            "holdout seal development source manifest is malformed"
        )
    sealed_development_bundle_ids = sealed_source_manifest["bundle_ids"]
    if not isinstance(sealed_development_bundle_ids, tuple):
        raise DomainValidationError(
            "holdout seal development bundle identities are malformed"
        )
    development_manifest = read_strict_bundle_game_manifest(
        args.store,
        username=str(seal.payload["tracked_player"]),
        bundle_ids=tuple(str(item) for item in sealed_development_bundle_ids),
    )
    holdout_manifest = read_strict_bundle_game_manifest(
        args.store,
        username=str(seal.payload["tracked_player"]),
        bundle_ids=tuple(args.holdout_bundle_id),
    )
    result = evaluate_player_holdout(
        rows,
        seal=seal,
        development_source_manifest=development_manifest,
        holdout_source_manifest=holdout_manifest,
        evaluated_at_utc=(args.as_of or datetime.now(timezone.utc)),
    )
    wrote_output = False
    byte_count = 0
    if args.write:
        byte_count = write_player_holdout_report(args.output, result)
        wrote_output = True
    holdout_value = result.report["holdout"]
    assert isinstance(holdout_value, Mapping)
    _print_json(
        {
            "byte_count": byte_count,
            "deltas": holdout_value["deltas"],
            "holdout_game_count": holdout_value["game_count"],
            "mode": (
                "explicit-atomic-player-holdout-report"
                if args.write
                else "dry-run-read-only-player-holdout-evaluation"
            ),
            "output": str(args.output),
            "protocol_passed": result.report["protocol_passed"],
            "report_id": result.report["report_id"],
            "seal_id": seal.seal_id,
            "status": result.report["status"],
            "wrote_output": wrote_output,
        }
    )
    return 0


def _add_selective_analysis_multi_run_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """Attach the exact shared replay pins used by batch and catalog commands."""

    parser.add_argument("--performance-store", type=Path, required=True)
    parser.add_argument(
        "--performance-run-id",
        dest="performance_run_ids",
        action="append",
        required=True,
        help="exact performance run ID; repeat to join another retained run",
    )
    parser.add_argument("--engine-pgn", type=Path, required=True)
    parser.add_argument("--engine-source-id", required=True)
    parser.add_argument("--engine-max-games", type=int, default=100)
    parser.add_argument("--engine-game-offset", type=int, default=0)
    parser.add_argument("--screen-store", type=Path, required=True)
    parser.add_argument("--screen-engine-contract-id", required=True)
    parser.add_argument("--screen-request-batch-size", type=int, default=256)
    parser.add_argument("--screen-hash-mebibytes", type=int, default=16)
    parser.add_argument(
        "--screen-timeout-milliseconds", type=int, default=30_000
    )
    parser.add_argument("--deep-store", type=Path, required=True)
    parser.add_argument("--deep-engine-contract-id", required=True)
    parser.add_argument("--clock-pgn", type=Path, required=True)
    parser.add_argument("--clock-source-id", required=True)
    parser.add_argument("--clock-max-games", type=int, default=100)
    parser.add_argument("--clock-game-offset", type=int, default=0)
    parser.add_argument("--max-games", type=int, default=100)
    parser.add_argument("--max-positions", type=int, default=100_000)
    parser.add_argument("--max-transitions", type=int, default=100_000)
    parser.add_argument("--batch-max-engine-games", type=int, default=100)
    parser.add_argument("--batch-max-reports", type=int, default=100)
    parser.add_argument(
        "--batch-max-selected-occurrences", type=int, default=10_000
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probability-lab",
        description="Offline, no-lookahead match probability research lab",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect-pgn", help="validate a local PGN without writes"
    )
    inspect_parser.add_argument("pgn", type=Path)
    inspect_parser.add_argument("--source-id")
    inspect_parser.set_defaults(handler=_inspect)

    clock_parser = subparsers.add_parser(
        "analyze-chess-clock-pgn",
        help=(
            "derive source-neutral server-accounted move timing from an exact "
            "local PGN without writes"
        ),
    )
    clock_parser.add_argument("pgn", type=Path)
    clock_parser.add_argument(
        "--source-id",
        help="optional portable source label; defaults to the exact PGN hash",
    )
    clock_parser.add_argument("--max-games", type=int, default=20)
    clock_parser.add_argument("--game-offset", type=int, default=0)
    clock_parser.set_defaults(handler=_analyze_chess_clock_pgn)

    temporal_parser = subparsers.add_parser(
        "analyze-chess-temporal-decisions",
        help=(
            "derive replay-safe raw clock, phase, and forcedness observations "
            "from an exact local PGN without writes"
        ),
    )
    temporal_parser.add_argument("pgn", type=Path)
    temporal_parser.add_argument(
        "--source-id",
        help="optional portable source label; defaults to the exact PGN hash",
    )
    temporal_parser.add_argument("--max-games", type=int, default=20)
    temporal_parser.add_argument("--game-offset", type=int, default=0)
    temporal_parser.set_defaults(handler=_analyze_chess_temporal_decisions)

    temporal_source_parser = subparsers.add_parser(
        "audit-cohort-temporal-sources",
        help=(
            "build one frozen cohort manifest replay and bind raw temporal decisions "
            "to authenticated games and source clocks without writes"
        ),
    )
    temporal_source_parser.add_argument("manifest", type=Path)
    temporal_source_parser.set_defaults(handler=_audit_cohort_temporal_sources)

    temporal_store_parser = subparsers.add_parser(
        "materialize-cohort-temporal-evidence-store",
        help=(
            "plan or explicitly publish one normalized authenticated temporal "
            "SQLite snapshot without acquisition, engine work, or modeling"
        ),
    )
    temporal_store_parser.add_argument("manifest", type=Path)
    temporal_store_parser.add_argument("output_directory", type=Path)
    temporal_store_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical mode-0600 SQLite store",
    )
    temporal_store_parser.set_defaults(
        handler=_materialize_cohort_temporal_evidence_store
    )

    temporal_readiness_parser = subparsers.add_parser(
        "audit-cohort-temporal-feature-readiness",
        help=(
            "audit strictly-prior player/control/color/phase history readiness "
            "from one authenticated temporal store replay without writes"
        ),
    )
    temporal_readiness_parser.add_argument("manifest", type=Path)
    temporal_readiness_parser.add_argument("work_directory", type=Path)
    temporal_readiness_parser.set_defaults(
        handler=_audit_cohort_temporal_feature_readiness
    )

    backtest_parser = subparsers.add_parser(
        "backtest-pgn", help="ingest and chronologically backtest a local PGN"
    )
    backtest_parser.add_argument("pgn", type=Path)
    backtest_parser.add_argument("--source-id")
    backtest_parser.add_argument("--store", type=Path, required=True)
    _add_model_arguments(backtest_parser)
    backtest_parser.set_defaults(handler=_backtest)

    report_parser = subparsers.add_parser("report", help="read deterministic metrics")
    report_parser.add_argument("--store", type=Path, required=True)
    report_parser.add_argument("--bins", type=int, default=10)
    report_parser.set_defaults(handler=_report)

    ledger_parser = subparsers.add_parser("show-ledger", help="read exact forecasts and inputs")
    ledger_parser.add_argument("--store", type=Path, required=True)
    ledger_parser.set_defaults(handler=_ledger)

    lichess_parser = subparsers.add_parser(
        "calibrate-lichess-user",
        help="plan or run one bounded public Lichess export and held-out calibration",
    )
    lichess_parser.add_argument("username")
    lichess_parser.add_argument("--store", type=Path, required=True)
    lichess_parser.add_argument("--max-games", type=int, default=200)
    lichess_parser.add_argument(
        "--perf-types", type=_csv_text, default=("blitz", "rapid", "classical")
    )
    lichess_parser.add_argument("--since", type=_utc_argument)
    lichess_parser.add_argument("--until", type=_utc_argument)
    lichess_parser.add_argument("--train-fraction", type=float, default=0.7)
    lichess_parser.add_argument(
        "--draw-grid", type=_csv_float, default=(0.2, 0.4, 0.6, 0.8)
    )
    lichess_parser.add_argument(
        "--advantage-grid", type=_csv_float, default=(0.0, 20.0, 35.0, 50.0)
    )
    lichess_parser.add_argument("--initial-rating", type=float, default=1500.0)
    lichess_parser.add_argument("--rating-scale", type=float, default=400.0)
    lichess_parser.add_argument("--k-factor", type=float, default=20.0)
    lichess_parser.add_argument("--bins", type=int, default=10)
    lichess_parser.add_argument(
        "--live", action="store_true", help="perform exactly one public Lichess request"
    )
    lichess_parser.set_defaults(handler=_calibrate_lichess)

    calibration_parser = subparsers.add_parser(
        "calibration-report", help="read one held-out calibration experiment"
    )
    calibration_parser.add_argument("--store", type=Path, required=True)
    calibration_parser.add_argument("--experiment")
    calibration_parser.add_argument("--bins", type=int, default=10)
    calibration_parser.set_defaults(handler=_calibration_report)

    acquisitions_parser = subparsers.add_parser(
        "source-acquisitions", help="read preserved source acquisition summaries"
    )
    acquisitions_parser.add_argument("--store", type=Path, required=True)
    acquisitions_parser.set_defaults(handler=_acquisitions)

    chesscom_ingest_parser = subparsers.add_parser(
        "ingest-chesscom-player",
        help="plan or serially ingest recent public Chess.com archive months",
    )
    chesscom_ingest_parser.add_argument("username")
    chesscom_ingest_parser.add_argument("--store", type=Path, required=True)
    chesscom_ingest_parser.add_argument("--months", type=int, default=1)
    chesscom_ingest_parser.add_argument(
        "--contact", help="public operator contact for the Chess.com User-Agent"
    )
    chesscom_ingest_parser.add_argument(
        "--live", action="store_true", help="perform bounded serial PubAPI requests"
    )
    chesscom_ingest_parser.set_defaults(handler=_ingest_chesscom_player)

    chesscom_subset_ingest_parser = subparsers.add_parser(
        "ingest-chesscom-standard-subset",
        help=(
            "plan or serially ingest mixed-variant months under the fixed "
            "standard-subset quarantine contract"
        ),
    )
    chesscom_subset_ingest_parser.add_argument("username")
    chesscom_subset_ingest_parser.add_argument("--store", type=Path, required=True)
    chesscom_subset_ingest_parser.add_argument("--months", type=int, default=1)
    chesscom_subset_ingest_parser.add_argument(
        "--contact", help="public operator contact for the Chess.com User-Agent"
    )
    chesscom_subset_ingest_parser.add_argument(
        "--live", action="store_true", help="perform bounded serial PubAPI requests"
    )
    chesscom_subset_ingest_parser.set_defaults(
        handler=_ingest_chesscom_standard_subset
    )

    chesscom_games_parser = subparsers.add_parser(
        "chesscom-games", help="read normalized Chess.com game versions"
    )
    chesscom_games_parser.add_argument("--store", type=Path, required=True)
    chesscom_games_parser.add_argument("--acquisition")
    chesscom_games_parser.set_defaults(handler=_chesscom_games)

    chesscom_inventory_parser = subparsers.add_parser(
        "list-chesscom-bundles",
        help="read exact trusted Chess.com monthly bundle IDs without writes",
    )
    chesscom_inventory_parser.add_argument("username")
    chesscom_inventory_parser.add_argument("--store", type=Path, required=True)
    chesscom_inventory_parser.add_argument("--year", type=int)
    chesscom_inventory_parser.add_argument("--month", type=int)
    chesscom_inventory_parser.add_argument(
        "--max-bundles", type=int, default=24
    )
    chesscom_inventory_parser.set_defaults(handler=_list_chesscom_bundles)

    cohort_parser = subparsers.add_parser(
        "automate-chess-cohort",
        help=(
            "resolve, freeze, resume, derive, and report an exact player cohort"
        ),
    )
    cohort_parser.add_argument(
        "--spec",
        type=Path,
        required=True,
        help="strict automation spec with source intent, engine, and bounds",
    )
    cohort_parser.add_argument(
        "--freeze-sources",
        action="store_true",
        help="write or reuse the resolved-source and analysis manifests",
    )
    cohort_parser.add_argument(
        "--live-source",
        action="store_true",
        help="permit bounded serial Chess.com requests; requires --freeze-sources",
    )
    cohort_parser.add_argument(
        "--contact",
        help="public operator contact for the Chess.com User-Agent",
    )
    cohort_parser.add_argument(
        "--run-engine",
        action="store_true",
        help="start the pinned local engine and append pending performance batches",
    )
    cohort_parser.add_argument(
        "--write-derived",
        action="store_true",
        help="append deterministic move and opening evidence after engine coverage",
    )
    cohort_parser.add_argument(
        "--write-reports",
        action="store_true",
        help="create or verify exact per-player and cohort report artifacts",
    )
    cohort_parser.add_argument(
        "--write-profiles",
        action="store_true",
        help=(
            "create or verify exact rated profile and pregame-rating evidence; "
            "does not score a matchup"
        ),
    )
    cohort_parser.set_defaults(handler=_automate_chess_cohort)

    cohort_matchup_parser = subparsers.add_parser(
        "prepare-chess-cohort-matchup",
        help=(
            "rebuild exactly two frozen profiles and report target/calibration "
            "readiness without fitting or scoring"
        ),
    )
    cohort_matchup_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="direct mode-0600 canonical frozen cohort manifest",
    )
    cohort_matchup_parser.add_argument(
        "--target-event",
        type=Path,
        required=True,
        help="direct mode-0600 canonical Chess.com target-event artifact",
    )
    cohort_matchup_parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "publish only the prepared-matchup and calibration-readiness "
            "artifacts without overwriting"
        ),
    )
    cohort_matchup_parser.set_defaults(handler=_prepare_chess_cohort_matchup)

    candidate_inventory_parser = subparsers.add_parser(
        "audit-chess-candidate-inventory",
        help=(
            "rebuild a dual-perspective canonical game inventory and coverage "
            "audit without fitting or scoring"
        ),
    )
    candidate_inventory_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="direct mode-0600 canonical frozen cohort manifest",
    )
    candidate_inventory_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical candidate inventory",
    )
    candidate_inventory_parser.set_defaults(
        handler=_audit_chess_candidate_inventory
    )

    candidate_expansion_parser = subparsers.add_parser(
        "plan-chess-candidate-expansion",
        help=(
            "rank outcome-blind player-month expansion units without source "
            "acquisition, engine work, fitting, or scoring"
        ),
    )
    candidate_expansion_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="direct mode-0600 canonical frozen cohort manifest",
    )
    candidate_expansion_parser.add_argument(
        "--policy",
        type=Path,
        help="optional strict candidate-expansion policy JSON",
    )
    candidate_expansion_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical expansion plan",
    )
    candidate_expansion_parser.set_defaults(
        handler=_plan_chess_candidate_expansion
    )

    source_binding_parser = subparsers.add_parser(
        "audit-chess-candidate-expansion-sources",
        help=(
            "audit exact already-frozen player-month bundles without source "
            "acquisition, resolution, fitting, or scoring"
        ),
    )
    source_binding_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen cohort manifest",
    )
    source_binding_parser.add_argument(
        "--policy",
        type=Path,
        help="optional absolute canonical direct mode-0600 source-binding policy JSON",
    )
    source_binding_parser.add_argument(
        "--store-bindings",
        type=Path,
        help=(
            "optional absolute canonical private player-to-store binding JSON; "
            "omitting it reports unbound statuses"
        ),
    )
    source_binding_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical source-binding plan",
    )
    source_binding_parser.set_defaults(
        handler=_audit_chess_candidate_expansion_sources
    )

    performance_slice_parser = subparsers.add_parser(
        "run-chess-cohort-performance-slice",
        help=(
            "replay frozen expanded sources and dry-run one bounded analysis "
            "slice; engine writes require separate explicit permission"
        ),
    )
    performance_slice_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen base cohort manifest",
    )
    performance_slice_parser.add_argument(
        "--binding-policy",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 exact source-binding policy JSON",
    )
    performance_slice_parser.add_argument(
        "--store-bindings",
        type=Path,
        required=True,
        help="absolute canonical private player-to-store binding JSON",
    )
    performance_slice_parser.add_argument(
        "--clone-root",
        type=Path,
        required=True,
        help="existing absolute canonical private analysis-clone directory",
    )
    performance_slice_parser.add_argument(
        "--window-id",
        action="append",
        default=[],
        help="exact pending window ID; repeat in canonical sorted order",
    )
    performance_slice_parser.add_argument(
        "--max-windows",
        type=int,
        default=16,
        help="deterministic pending-window cap (1 through 16; default 16)",
    )
    performance_slice_parser.add_argument(
        "--allow-engine-writes",
        action="store_true",
        help="explicitly permit Stockfish to append only selected analysis clones",
    )
    performance_slice_parser.set_defaults(handler=_run_chess_cohort_performance_slice)

    cross_host_performance_parser = subparsers.add_parser(
        "run-chess-cohort-cross-host-performance",
        help=(
            "keep accepted selection provenance while preparing, dry-running, "
            "or executing a separately pinned local engine workspace"
        ),
    )
    cross_host_performance_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute frozen base cohort manifest for selection replay",
    )
    cross_host_performance_parser.add_argument(
        "--binding-policy",
        type=Path,
        required=True,
        help="absolute exact source-binding policy JSON",
    )
    cross_host_performance_parser.add_argument(
        "--store-bindings",
        type=Path,
        required=True,
        help="absolute private player-to-origin-store binding JSON",
    )
    cross_host_performance_parser.add_argument(
        "--clone-root",
        type=Path,
        required=True,
        help="absolute existing mode-0700 analysis-clone directory",
    )
    cross_host_performance_parser.add_argument(
        "--analysis-engine",
        type=Path,
        required=True,
        help="absolute canonical executable Stockfish path on this host",
    )
    cross_host_performance_parser.add_argument(
        "--window-id",
        action="append",
        default=[],
        help="exact pending window ID; repeat in canonical sorted order",
    )
    cross_host_performance_parser.add_argument(
        "--max-windows",
        type=int,
        default=16,
        help="deterministic pending-window cap (1 through 16; default 16)",
    )
    cross_host_performance_parser.add_argument(
        "--prepare-analysis-clones",
        action="store_true",
        help="explicitly create or exactly reuse analysis clones before planning",
    )
    cross_host_performance_parser.add_argument(
        "--allow-engine-writes",
        action="store_true",
        help="explicitly let Stockfish append only the selected clone windows",
    )
    cross_host_performance_parser.set_defaults(
        handler=_run_chess_cohort_cross_host_performance
    )

    analysis_work_parser = subparsers.add_parser(
        "plan-chess-cohort-analysis-work",
        help=(
            "replay frozen expanded sources and analysis clones into a "
            "derivation-first work plan without executing or writing"
        ),
    )
    analysis_work_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen base cohort manifest",
    )
    analysis_work_parser.add_argument(
        "--binding-policy",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 exact source-binding policy JSON",
    )
    analysis_work_parser.add_argument(
        "--store-bindings",
        type=Path,
        required=True,
        help="absolute canonical private player-to-store binding JSON",
    )
    analysis_work_parser.add_argument(
        "--clone-root",
        type=Path,
        required=True,
        help="existing absolute canonical private analysis-clone directory",
    )
    analysis_work_parser.set_defaults(handler=_plan_chess_cohort_analysis_work)

    derivation_slice_parser = subparsers.add_parser(
        "derive-chess-cohort-analysis-slice",
        help=(
            "replay and plan one deterministic move/classification unit; "
            "analysis-clone writes require separate explicit permission"
        ),
    )
    derivation_slice_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen base cohort manifest",
    )
    derivation_slice_parser.add_argument(
        "--binding-policy",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 exact source-binding policy JSON",
    )
    derivation_slice_parser.add_argument(
        "--store-bindings",
        type=Path,
        required=True,
        help="absolute canonical private player-to-store binding JSON",
    )
    derivation_slice_parser.add_argument(
        "--clone-root",
        type=Path,
        required=True,
        help="existing absolute canonical private analysis-clone directory",
    )
    derivation_slice_parser.add_argument(
        "--username",
        help=(
            "exact canonical username already selected by the master work policy; "
            "default is selection rank 1"
        ),
    )
    derivation_slice_parser.add_argument(
        "--max-runs",
        type=int,
        default=DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE,
        help=(
            "maximum whole persisted runs in this content-addressed slice "
            f"(default: {DEFAULT_MAX_DERIVATION_RUNS_PER_SLICE})"
        ),
    )
    derivation_slice_parser.add_argument(
        "--max-games",
        type=int,
        default=DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE,
        help=(
            "maximum games across selected whole runs "
            f"(default: {DEFAULT_MAX_DERIVATION_GAMES_PER_SLICE})"
        ),
    )
    derivation_slice_parser.add_argument(
        "--max-positions",
        type=int,
        default=DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE,
        help=(
            "maximum replayed positions across selected whole runs "
            f"(default: {DEFAULT_MAX_DERIVATION_POSITIONS_PER_SLICE})"
        ),
    )
    derivation_slice_parser.add_argument(
        "--allow-derived-writes",
        action="store_true",
        help=(
            "explicitly permit append-only move/classification writes to the "
            "one selected analysis clone"
        ),
    )
    derivation_slice_parser.set_defaults(
        handler=_derive_chess_cohort_analysis_slice
    )

    acquisition_parser = subparsers.add_parser(
        "acquire-chess-candidate-expansion-sources",
        help=(
            "checkpoint exact fixed player-month bundles under separate "
            "source-write and network permissions; never analyze, fit, or score"
        ),
    )
    acquisition_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen cohort manifest",
    )
    acquisition_parser.add_argument(
        "--checkpoint-directory",
        type=Path,
        required=True,
        help="existing absolute canonical private directory for mode-0600 checkpoints",
    )
    acquisition_parser.add_argument(
        "--store-bindings",
        type=Path,
        help="absolute canonical private player-to-store binding JSON",
    )
    acquisition_parser.add_argument(
        "--binding-policy",
        type=Path,
        help="optional exact-bundle source-binding policy JSON",
    )
    acquisition_parser.add_argument(
        "--acquisition-policy",
        type=Path,
        help="optional fixed-month acquisition policy JSON",
    )
    acquisition_parser.add_argument(
        "--freeze-sources",
        action="store_true",
        help="create or exactly reuse fixed-month source checkpoints",
    )
    acquisition_parser.add_argument(
        "--live-source",
        action="store_true",
        help="permit missing fixed-month JSON/PGN requests; requires --freeze-sources",
    )
    acquisition_parser.add_argument(
        "--contact",
        help="public operator contact for the Chess.com User-Agent",
    )
    acquisition_parser.set_defaults(
        handler=_acquire_chess_candidate_expansion_sources
    )

    candidate_partition_parser = subparsers.add_parser(
        "audit-chess-candidate-partition",
        help=(
            "bind an outcome-blind chronological partition and dyadic "
            "dependence audit without fitting or scoring"
        ),
    )
    candidate_partition_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen cohort manifest",
    )
    candidate_partition_parser.add_argument(
        "--spec",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 partition spec JSON",
    )
    candidate_partition_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical partition planning artifact",
    )
    candidate_partition_parser.set_defaults(handler=_audit_chess_candidate_partition)

    matchup_experiment_seal_parser = subparsers.add_parser(
        "seal-chess-matchup-experiment-v1",
        help=(
            "validate or publish one outcome-free prospective matchup policy "
            "without acquisition, fitting, scoring, or holdout access"
        ),
    )
    matchup_experiment_seal_parser.add_argument(
        "--spec",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 prospective seal JSON",
    )
    matchup_experiment_seal_parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
        help="existing absolute direct directory for the content-addressed seal",
    )
    matchup_experiment_seal_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical mode-0600 seal",
    )
    matchup_experiment_seal_parser.set_defaults(
        handler=_seal_chess_matchup_experiment_v1
    )

    synthetic_matchup_parser = subparsers.add_parser(
        "simulate-chess-matchup-experiment-v1",
        help=(
            "replay one deterministic synthetic matchup corpus without source "
            "acquisition, Stockfish, fitting, scoring, or artifact writes"
        ),
    )
    synthetic_matchup_parser.add_argument(
        "--seal",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 prospective experiment seal",
    )
    synthetic_matchup_parser.add_argument(
        "--policy",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 synthetic simulation policy",
    )
    synthetic_matchup_parser.set_defaults(
        handler=_simulate_chess_matchup_experiment_v1
    )

    candidate_master_parser = subparsers.add_parser(
        "audit-chess-candidate-master",
        help=(
            "replay the frozen inventory once and emit the expansion, source-binding, "
            "acquisition-readiness, partition, and dependence dry audit without "
            "writing or executing"
        ),
    )
    candidate_master_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 frozen cohort manifest",
    )
    candidate_master_parser.add_argument(
        "--partition-spec",
        type=Path,
        required=True,
        help="absolute canonical direct mode-0600 partition spec JSON",
    )
    candidate_master_parser.add_argument(
        "--checkpoint-directory",
        type=Path,
        required=True,
        help="absolute canonical private mode-0700 acquisition checkpoint directory",
    )
    candidate_master_parser.add_argument(
        "--expansion-policy",
        type=Path,
        help="optional absolute canonical direct mode-0600 expansion policy JSON",
    )
    candidate_master_parser.add_argument(
        "--binding-policy",
        type=Path,
        help="optional absolute canonical direct mode-0600 source-binding policy JSON",
    )
    candidate_master_parser.add_argument(
        "--acquisition-policy",
        type=Path,
        help="optional absolute canonical direct mode-0600 acquisition policy JSON",
    )
    candidate_master_parser.add_argument(
        "--store-bindings",
        type=Path,
        help="optional absolute canonical private player-to-store binding JSON",
    )
    candidate_master_parser.set_defaults(handler=_audit_chess_candidate_master)

    cohort_training_parser = subparsers.add_parser(
        "build-chess-matchup-training-dataset",
        help=(
            "rebuild frozen cohort profiles into past-only matchup feature rows "
            "without fitting or scoring"
        ),
    )
    cohort_training_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="direct mode-0600 canonical frozen cohort manifest",
    )
    cohort_training_parser.add_argument(
        "--mode",
        "--chronology-mode",
        dest="chronology_mode",
        choices=tuple(item.value for item in CohortTrainingChronologyMode),
        required=True,
        help="retrospective reconstruction or actual source-availability replay",
    )
    cohort_training_parser.add_argument(
        "--time-class",
        required=True,
        help="exact casefolded Chess.com rating pool, for example blitz",
    )
    cohort_training_parser.add_argument(
        "--time-control",
        required=True,
        help="exact Chess.com control text, for example 300",
    )
    cohort_training_parser.add_argument(
        "--window-start",
        type=_utc_argument,
        required=True,
        help="inclusive UTC development-window start",
    )
    cohort_training_parser.add_argument(
        "--window-end",
        type=_utc_argument,
        required=True,
        help="exclusive UTC development-window end",
    )
    cohort_training_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical dataset artifact",
    )
    cohort_training_parser.set_defaults(
        handler=_build_chess_matchup_training_dataset
    )

    chesscom_export_parser = subparsers.add_parser(
        "export-chesscom-pgn",
        help="plan or atomically export one validated monthly PGN acquisition",
    )
    chesscom_export_parser.add_argument("--store", type=Path, required=True)
    chesscom_export_parser.add_argument("--acquisition", required=True)
    chesscom_export_parser.add_argument("--output", type=Path, required=True)
    chesscom_export_parser.add_argument(
        "--write", action="store_true", help="create the output without overwriting"
    )
    chesscom_export_parser.set_defaults(handler=_export_chesscom_pgn)

    stockfish_parser = subparsers.add_parser(
        "stockfish-lichess-user",
        help="plan or run one public move export through local Stockfish",
    )
    stockfish_parser.add_argument("username")
    stockfish_parser.add_argument("--store", type=Path, required=True)
    stockfish_parser.add_argument("--engine", type=Path, required=True)
    stockfish_parser.add_argument("--max-games", type=int, default=5)
    stockfish_parser.add_argument(
        "--perf-types", type=_csv_text, default=("blitz", "rapid", "classical")
    )
    stockfish_parser.add_argument("--since", type=_utc_argument)
    stockfish_parser.add_argument("--until", type=_utc_argument)
    stockfish_parser.add_argument("--node-limit", type=int, default=10_000)
    stockfish_parser.add_argument("--hash-mebibytes", type=int, default=16)
    stockfish_parser.add_argument("--timeout-seconds", type=float, default=30.0)
    stockfish_parser.add_argument(
        "--live-source", action="store_true", help="make one public Lichess request"
    )
    stockfish_parser.add_argument(
        "--run-engine", action="store_true", help="start the configured local engine"
    )
    stockfish_parser.set_defaults(handler=_stockfish_lichess)

    stockfish_report_parser = subparsers.add_parser(
        "stockfish-report", help="read one post-game Stockfish analysis run"
    )
    stockfish_report_parser.add_argument("--store", type=Path, required=True)
    stockfish_report_parser.add_argument("--run")
    stockfish_report_parser.set_defaults(handler=_stockfish_report)

    stockfish_replay_parser = subparsers.add_parser(
        "stockfish-replay-acquisition",
        help="rerun local Stockfish over an already validated move acquisition",
    )
    stockfish_replay_parser.add_argument("username")
    stockfish_replay_parser.add_argument("--store", type=Path, required=True)
    stockfish_replay_parser.add_argument("--acquisition", required=True)
    stockfish_replay_parser.add_argument("--engine", type=Path, required=True)
    stockfish_replay_parser.add_argument("--max-games", type=int, default=5)
    stockfish_replay_parser.add_argument(
        "--perf-types", type=_csv_text, default=("blitz", "rapid", "classical")
    )
    stockfish_replay_parser.add_argument("--since", type=_utc_argument)
    stockfish_replay_parser.add_argument("--until", type=_utc_argument)
    stockfish_replay_parser.add_argument("--node-limit", type=int, default=10_000)
    stockfish_replay_parser.add_argument("--hash-mebibytes", type=int, default=16)
    stockfish_replay_parser.add_argument("--timeout-seconds", type=float, default=30.0)
    stockfish_replay_parser.add_argument("--run-engine", action="store_true")
    stockfish_replay_parser.set_defaults(handler=_stockfish_replay)

    tactical_parser = subparsers.add_parser(
        "extract-tactical-pgn",
        help="scan a local PGN cheaply and deeply validate tactical candidates",
    )
    tactical_parser.add_argument("pgn", type=Path)
    tactical_parser.add_argument("--source-id")
    tactical_parser.add_argument("--store", type=Path, required=True)
    tactical_parser.add_argument("--engine", type=Path, required=True)
    tactical_parser.add_argument("--max-games", type=int, default=20)
    tactical_parser.add_argument("--game-offset", type=int, default=0)
    tactical_parser.add_argument("--scan-node-limit", type=int, default=2_000)
    tactical_parser.add_argument("--validation-node-limit", type=int, default=50_000)
    tactical_parser.add_argument("--scan-minimum-loss-cp", type=int, default=150)
    tactical_parser.add_argument("--validation-minimum-loss-cp", type=int, default=200)
    tactical_parser.add_argument("--max-candidates", type=int, default=100)
    tactical_parser.add_argument("--hash-mebibytes", type=int, default=16)
    tactical_parser.add_argument("--timeout-seconds", type=float, default=30.0)
    tactical_parser.add_argument(
        "--run-engine", action="store_true", help="start the configured local engine"
    )
    tactical_parser.set_defaults(handler=_extract_tactical_pgn)

    event_plan_parser = subparsers.add_parser(
        "plan-stockfish-events-pgn",
        help=(
            "replay local PGN into an exact-prefix, outcome-blind engine work plan "
            "without starting Stockfish"
        ),
    )
    event_plan_parser.add_argument("pgn", type=Path)
    event_plan_parser.add_argument("--source-id")
    event_plan_parser.add_argument("--max-games", type=int, default=100)
    event_plan_parser.add_argument("--game-offset", type=int, default=0)
    event_plan_parser.set_defaults(handler=_plan_stockfish_events_pgn)

    screen_batch_parser = subparsers.add_parser(
        "plan-stockfish-screen-batch-pgn",
        help=(
            "source-replay one deterministic shallow-screen batch without "
            "starting Stockfish"
        ),
    )
    screen_batch_parser.add_argument("pgn", type=Path)
    screen_batch_parser.add_argument("--source-id")
    screen_batch_parser.add_argument("--max-games", type=int, default=100)
    screen_batch_parser.add_argument("--game-offset", type=int, default=0)
    screen_batch_parser.add_argument("--batch-index", type=int, default=0)
    screen_batch_parser.add_argument("--request-batch-size", type=int, default=256)
    screen_batch_parser.add_argument("--hash-mebibytes", type=int, default=16)
    screen_batch_parser.add_argument(
        "--timeout-milliseconds", type=int, default=30_000
    )
    screen_batch_parser.add_argument(
        "--engine", type=Path, help="absolute local Stockfish executable"
    )
    screen_batch_parser.add_argument(
        "--store", type=Path, help="absolute dedicated screening SQLite store"
    )
    screen_batch_parser.add_argument(
        "--run-engine",
        action="store_true",
        help="explicitly start Stockfish and append this one selected batch",
    )
    screen_batch_parser.set_defaults(handler=_plan_stockfish_screen_batch_pgn)

    deep_plan_parser = subparsers.add_parser(
        "plan-stockfish-deep-requests-pgn",
        help=(
            "read one exact shallow-screen run and plan outcome-blind deep "
            "episode requests; execution requires an explicit local-engine gate"
        ),
    )
    deep_plan_parser.add_argument("pgn", type=Path)
    deep_plan_parser.add_argument("--source-id")
    deep_plan_parser.add_argument(
        "--screen-store", type=Path, required=True
    )
    deep_plan_parser.add_argument("--engine-contract-id")
    deep_plan_parser.add_argument("--max-games", type=int, default=100)
    deep_plan_parser.add_argument("--game-offset", type=int, default=0)
    deep_plan_parser.add_argument("--request-batch-size", type=int, default=256)
    deep_plan_parser.add_argument("--hash-mebibytes", type=int, default=16)
    deep_plan_parser.add_argument(
        "--timeout-milliseconds", type=int, default=30_000
    )
    deep_plan_parser.add_argument("--deep-batch-index", type=int, default=0)
    deep_plan_parser.add_argument(
        "--deep-request-batch-size", type=int, default=16
    )
    deep_plan_parser.add_argument(
        "--engine", type=Path, help="absolute local Stockfish executable"
    )
    deep_plan_parser.add_argument(
        "--deep-store", type=Path, help="absolute dedicated deep-result SQLite store"
    )
    deep_plan_parser.add_argument(
        "--run-engine",
        action="store_true",
        help="explicitly start Stockfish and append one selected deep batch",
    )
    deep_plan_parser.set_defaults(handler=_plan_stockfish_deep_requests_pgn)

    selective_report_parser = subparsers.add_parser(
        "report-selective-chess-game-v2",
        help=(
            "replay frozen performance, screen, deep, engine-PGN, and clock "
            "evidence into one selective postgame report without Stockfish"
        ),
    )
    selective_report_parser.add_argument(
        "--performance-store", type=Path, required=True
    )
    selective_report_parser.add_argument("--performance-run-id", required=True)
    selective_report_parser.add_argument("--game-id", required=True)
    selective_report_parser.add_argument(
        "--classification-evidence-id", required=True
    )
    selective_report_parser.add_argument("--engine-pgn", type=Path, required=True)
    selective_report_parser.add_argument("--engine-source-id", required=True)
    selective_report_parser.add_argument("--engine-max-games", type=int, default=100)
    selective_report_parser.add_argument("--engine-game-offset", type=int, default=0)
    selective_report_parser.add_argument("--screen-store", type=Path, required=True)
    selective_report_parser.add_argument(
        "--screen-engine-contract-id", required=True
    )
    selective_report_parser.add_argument(
        "--screen-request-batch-size", type=int, default=256
    )
    selective_report_parser.add_argument(
        "--screen-hash-mebibytes", type=int, default=16
    )
    selective_report_parser.add_argument(
        "--screen-timeout-milliseconds", type=int, default=30_000
    )
    selective_report_parser.add_argument("--deep-store", type=Path, required=True)
    selective_report_parser.add_argument(
        "--deep-engine-contract-id", required=True
    )
    selective_report_parser.add_argument("--clock-pgn", type=Path, required=True)
    selective_report_parser.add_argument("--clock-source-id", required=True)
    selective_report_parser.add_argument("--clock-max-games", type=int, default=20)
    selective_report_parser.add_argument("--clock-game-offset", type=int, default=0)
    selective_report_parser.add_argument("--output", type=Path, required=True)
    selective_report_parser.add_argument("--max-games", type=int, default=100)
    selective_report_parser.add_argument(
        "--max-positions", type=int, default=100_000
    )
    selective_report_parser.add_argument(
        "--max-transitions", type=int, default=100_000
    )
    selective_report_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical mode-0600 report",
    )
    selective_report_parser.set_defaults(handler=_report_selective_chess_game_v2)

    selective_batch_parser = subparsers.add_parser(
        "report-selective-chess-batch-v2",
        help=(
            "share one outcome-blind retained engine lane across all exactly "
            "joinable selective postgame reports; no Stockfish is started"
        ),
    )
    _add_selective_analysis_multi_run_arguments(selective_batch_parser)
    selective_batch_parser.add_argument(
        "--report-directory", type=Path, required=True
    )
    selective_batch_parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "create or exactly reuse only the individual canonical mode-0600 reports"
        ),
    )
    selective_batch_parser.set_defaults(handler=_report_selective_chess_batch_v2)

    selective_catalog_parser = subparsers.add_parser(
        "catalog-selective-chess-reports-v1",
        help=(
            "replay exact retained Report v2 sources into one portable canonical "
            "identity and coverage index"
        ),
    )
    _add_selective_analysis_multi_run_arguments(selective_catalog_parser)
    selective_catalog_parser.add_argument("--output", type=Path, required=True)
    selective_catalog_parser.add_argument(
        "--write",
        action="store_true",
        help="create or exactly reuse only the canonical mode-0600 catalog",
    )
    selective_catalog_parser.set_defaults(
        handler=_catalog_selective_chess_reports_v1
    )

    selective_delivery_parser = subparsers.add_parser(
        "deliver-selective-chess-analysis-v1",
        help=(
            "replay one exact retained multi-run lane into every Report v2 and "
            "its catalog without starting Stockfish"
        ),
    )
    _add_selective_analysis_multi_run_arguments(selective_delivery_parser)
    selective_delivery_parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
        help="existing absolute direct directory for reports and their catalog",
    )
    selective_delivery_parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "create or exactly reuse canonical mode-0600 reports and then the catalog"
        ),
    )
    selective_delivery_parser.set_defaults(
        handler=_deliver_selective_chess_analysis_v1
    )

    tactical_report_parser = subparsers.add_parser(
        "tactical-report", help="read one two-stage tactical extraction run"
    )
    tactical_report_parser.add_argument("--store", type=Path, required=True)
    tactical_report_parser.add_argument("--run")
    tactical_report_parser.set_defaults(handler=_tactical_report)

    tactical_puzzle_parser = subparsers.add_parser(
        "export-tactical-puzzles",
        help="plan or atomically export deeply validated tactics as puzzle JSONL",
    )
    tactical_puzzle_parser.add_argument("--store", type=Path, required=True)
    tactical_puzzle_parser.add_argument("--run", required=True)
    tactical_puzzle_parser.add_argument("--output", type=Path, required=True)
    tactical_puzzle_parser.add_argument(
        "--write", action="store_true", help="create the output without overwriting"
    )
    tactical_puzzle_parser.set_defaults(handler=_export_tactical_puzzles)

    performance_parser = subparsers.add_parser(
        "analyse-chesscom-performance",
        help="plan or run bounded retrospective Stockfish evidence for one exact archive",
    )
    performance_parser.add_argument("username")
    performance_parser.add_argument("--store", type=Path, required=True)
    performance_parser.add_argument("--acquisition", required=True)
    performance_parser.add_argument("--bundle", required=True)
    performance_parser.add_argument("--pgn-acquisition")
    performance_parser.add_argument("--engine", type=Path, required=True)
    performance_parser.add_argument("--game-offset", type=int, default=0)
    performance_parser.add_argument("--max-games", type=int, default=20)
    performance_parser.add_argument("--node-limit", type=int, default=1_000)
    performance_parser.add_argument("--hash-mebibytes", type=int, default=16)
    performance_parser.add_argument("--timeout-seconds", type=float, default=30.0)
    performance_parser.add_argument(
        "--run-engine",
        action="store_true",
        help="start local Stockfish and append the exact evidence",
    )
    performance_parser.set_defaults(handler=_analyse_chesscom_performance)

    performance_status_parser = subparsers.add_parser(
        "performance-status",
        help="read bounded performance-evidence counts without writes",
    )
    performance_status_parser.add_argument("--store", type=Path, required=True)
    performance_status_parser.add_argument("--config")
    performance_status_parser.add_argument("--acquisition")
    performance_status_parser.add_argument("--bundle", action="append", default=[])
    performance_status_parser.add_argument(
        "--json-acquisition", action="append", default=[]
    )
    performance_status_parser.add_argument(
        "--pgn-acquisition", action="append", default=[]
    )
    performance_status_parser.add_argument("--run-id", action="append", default=[])
    performance_status_parser.add_argument("--max-rows", type=int, default=2_000)
    performance_status_parser.set_defaults(handler=_performance_status)

    derived_analysis_parser = subparsers.add_parser(
        "derive-chess-analysis",
        help=(
            "derive deterministic move, position, and opening evidence from "
            "existing performance runs without rerunning Stockfish"
        ),
    )
    derived_analysis_parser.add_argument("--store", type=Path, required=True)
    derived_analysis_parser.add_argument(
        "--run-id",
        action="append",
        required=True,
        help="exact persisted performance run; repeat for multiple runs",
    )
    derived_analysis_parser.add_argument("--max-games", type=int, default=100)
    derived_analysis_parser.add_argument(
        "--max-positions", type=int, default=100_000
    )
    derived_analysis_parser.add_argument(
        "--max-transitions", type=int, default=100_000
    )
    derived_analysis_parser.add_argument(
        "--write",
        action="store_true",
        help="install additive schemas and append derived evidence",
    )
    derived_analysis_parser.set_defaults(handler=_derive_chess_analysis)

    annotated_replay_parser = subparsers.add_parser(
        "annotate-chess-game",
        help=(
            "build one deterministic facts-first replay with legally checked "
            "temporary engine lines"
        ),
    )
    annotated_replay_parser.add_argument("--store", type=Path, required=True)
    annotated_replay_parser.add_argument(
        "--run-id",
        required=True,
        help="exact persisted performance run containing the game",
    )
    annotated_replay_parser.add_argument(
        "--game-id",
        required=True,
        help="exact source game identity inside the pinned run",
    )
    annotated_replay_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="absolute no-overwrite JSON output path",
    )
    annotated_replay_parser.add_argument(
        "--minimum-variation-severity",
        choices=("inaccuracy", "mistake", "severe"),
        default="mistake",
        help="minimum threshold-derived severity eligible for an engine line",
    )
    annotated_replay_parser.add_argument("--variation-plies", type=int, default=8)
    annotated_replay_parser.add_argument("--max-variations", type=int, default=16)
    annotated_replay_parser.add_argument("--max-games", type=int, default=100)
    annotated_replay_parser.add_argument(
        "--max-positions", type=int, default=100_000
    )
    annotated_replay_parser.add_argument(
        "--max-transitions", type=int, default=100_000
    )
    annotated_replay_parser.add_argument(
        "--write",
        action="store_true",
        help="atomically create the replay output; never overwrite",
    )
    annotated_replay_parser.set_defaults(handler=_annotate_chess_game)

    game_analysis_parser = subparsers.add_parser(
        "report-chess-game",
        help=(
            "join one persisted game analysis with exact local PGN clock "
            "evidence into a deterministic postgame report"
        ),
    )
    game_analysis_parser.add_argument("--store", type=Path, required=True)
    game_analysis_parser.add_argument("--run-id", required=True)
    game_analysis_parser.add_argument("--game-id", required=True)
    game_analysis_parser.add_argument(
        "--clock-pgn",
        type=Path,
        required=True,
        help="exact local PGN response containing the game's canonical Link tag",
    )
    game_analysis_parser.add_argument(
        "--clock-source-id",
        help="optional portable label for the exact PGN response",
    )
    game_analysis_parser.add_argument("--clock-game-offset", type=int, default=0)
    game_analysis_parser.add_argument("--clock-max-games", type=int, default=20)
    game_analysis_parser.add_argument("--output", type=Path, required=True)
    game_analysis_parser.add_argument(
        "--minimum-critical-severity",
        choices=("inaccuracy", "mistake", "severe"),
        default="mistake",
    )
    game_analysis_parser.add_argument("--max-critical-moments", type=int, default=12)
    game_analysis_parser.add_argument(
        "--minimum-variation-severity",
        choices=("inaccuracy", "mistake", "severe"),
        default="mistake",
    )
    game_analysis_parser.add_argument("--variation-plies", type=int, default=8)
    game_analysis_parser.add_argument("--max-variations", type=int, default=16)
    game_analysis_parser.add_argument("--max-games", type=int, default=100)
    game_analysis_parser.add_argument("--max-positions", type=int, default=100_000)
    game_analysis_parser.add_argument(
        "--max-transitions", type=int, default=100_000
    )
    game_analysis_parser.add_argument(
        "--write",
        action="store_true",
        help="atomically create the canonical report; never overwrite",
    )
    game_analysis_parser.set_defaults(handler=_report_chess_game)

    game_workflow_parser = subparsers.add_parser(
        "plan-game-analysis",
        help=(
            "resolve one canonical Chess.com game from frozen local evidence "
            "and report reusable/missing stages without execution"
        ),
    )
    game_workflow_parser.add_argument(
        "--store",
        type=Path,
        required=True,
        help="absolute canonical path to the frozen read-only evidence store",
    )
    game_workflow_parser.add_argument(
        "--game-url",
        required=True,
        help="canonical Chess.com game URL to resolve",
    )
    game_workflow_parser.add_argument(
        "--max-candidate-runs",
        type=int,
        default=(
            DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_candidate_runs
        ),
    )
    game_workflow_parser.add_argument(
        "--max-games",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_replay_games,
    )
    game_workflow_parser.add_argument(
        "--max-positions",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_replay_positions,
    )
    game_workflow_parser.add_argument(
        "--max-transitions",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_replay_transitions,
    )
    game_workflow_parser.set_defaults(handler=_plan_game_analysis)

    game_execution_parser = subparsers.add_parser(
        "execute-game-analysis",
        help=(
            "replan one exact frozen game and execute only explicitly "
            "authorized game-local evidence/report actions"
        ),
    )
    game_execution_parser.add_argument(
        "--store",
        type=Path,
        required=True,
        help="absolute canonical path to the retained evidence store",
    )
    game_execution_parser.add_argument(
        "--game-url",
        required=True,
        help="canonical Chess.com game URL to resolve",
    )
    game_execution_parser.add_argument(
        "--run-id",
        help="exact persisted performance run pin required for ambiguous lineages",
    )
    game_execution_parser.add_argument(
        "--allow-source-acquisition",
        action="store_true",
        help=(
            "request source acquisition; currently remains blocked because "
            "no exact acquisition adapter is bound"
        ),
    )
    game_execution_parser.add_argument(
        "--allow-engine-analysis",
        action="store_true",
        help=(
            "request performance analysis; currently remains blocked because "
            "no exact engine adapter is bound"
        ),
    )
    game_execution_parser.add_argument(
        "--allow-derived-writes",
        action="store_true",
        help=(
            "derive and persist only the selected game's missing deterministic "
            "move/opening evidence"
        ),
    )
    game_execution_parser.add_argument(
        "--write-report",
        action="store_true",
        help="atomically create the canonical report; never overwrite",
    )
    game_execution_parser.add_argument(
        "--output",
        type=Path,
        help="absolute canonical report path; valid only with --write-report",
    )
    game_execution_parser.add_argument(
        "--max-candidate-runs",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_candidate_runs,
    )
    game_execution_parser.add_argument(
        "--max-games",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_replay_games,
    )
    game_execution_parser.add_argument(
        "--max-positions",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_replay_positions,
    )
    game_execution_parser.add_argument(
        "--max-transitions",
        type=int,
        default=DEFAULT_GAME_ANALYSIS_WORKFLOW_POLICY.maximum_replay_transitions,
    )
    game_execution_parser.set_defaults(handler=_execute_game_analysis)

    descriptive_analysis_parser = subparsers.add_parser(
        "describe-chess-analysis",
        help=(
            "read exact derived move/opening evidence into a non-predictive "
            "player report"
        ),
    )
    descriptive_analysis_parser.add_argument("username")
    descriptive_analysis_parser.add_argument("--store", type=Path, required=True)
    descriptive_analysis_parser.add_argument(
        "--run-id",
        action="append",
        required=True,
        help="exact persisted performance run; repeat for multiple runs",
    )
    descriptive_analysis_parser.add_argument(
        "--vocabulary-id",
        default=DEFAULT_MOVE_VOCABULARY.vocabulary_id,
        help="exact recorded move-vocabulary identity",
    )
    descriptive_analysis_parser.add_argument(
        "--opening-corpus-id",
        help="exact recorded opening-corpus identity; defaults to the bundled corpus",
    )
    descriptive_analysis_parser.add_argument("--max-runs", type=int, default=64)
    descriptive_analysis_parser.add_argument("--max-games", type=int, default=2_000)
    descriptive_analysis_parser.add_argument("--max-moves", type=int, default=500_000)
    descriptive_analysis_parser.add_argument(
        "--max-positions", type=int, default=500_000
    )
    descriptive_analysis_parser.add_argument(
        "--max-opening-rows", type=int, default=200_000
    )
    descriptive_analysis_parser.add_argument("--max-groups", type=int, default=50_000)
    descriptive_analysis_parser.add_argument(
        "--minimum-group-games", type=int, default=5
    )
    descriptive_analysis_parser.add_argument(
        "--minimum-group-moves", type=int, default=20
    )
    descriptive_analysis_parser.set_defaults(handler=_describe_chess_analysis)

    profile_analysis_parser = subparsers.add_parser(
        "profile-chess-analysis",
        help=(
            "adapt exact derived evidence into chronological player-profile "
            "observations without writes"
        ),
    )
    profile_analysis_parser.add_argument("username")
    profile_analysis_parser.add_argument("--store", type=Path, required=True)
    profile_analysis_parser.add_argument(
        "--run-id",
        action="append",
        required=True,
        help="exact persisted performance run; repeat for multiple runs",
    )
    profile_analysis_parser.add_argument("--engine-config", required=True)
    profile_analysis_parser.add_argument(
        "--vocabulary-id",
        default=DEFAULT_MOVE_VOCABULARY.vocabulary_id,
        help="exact recorded move-vocabulary identity",
    )
    profile_analysis_parser.add_argument(
        "--opening-corpus-id",
        help=(
            "assert the exact bundled opening-corpus identity; defaults to "
            "the bundled corpus"
        ),
    )
    rated_group = profile_analysis_parser.add_mutually_exclusive_group(
        required=True
    )
    rated_group.add_argument(
        "--rated",
        action="store_true",
        dest="expected_rated",
        help=(
            "include rated games after full verification; retain unrated games "
            "in excluded lineage"
        ),
    )
    rated_group.add_argument(
        "--unrated",
        action="store_false",
        dest="expected_rated",
        help=(
            "include unrated games after full verification; retain rated games "
            "in excluded lineage"
        ),
    )
    profile_analysis_parser.add_argument("--max-runs", type=int, default=64)
    profile_analysis_parser.add_argument("--max-games", type=int, default=2_000)
    profile_analysis_parser.add_argument("--max-moves", type=int, default=500_000)
    profile_analysis_parser.add_argument(
        "--max-positions", type=int, default=500_000
    )
    profile_analysis_parser.add_argument(
        "--max-opening-rows", type=int, default=200_000
    )
    profile_analysis_parser.add_argument("--max-groups", type=int, default=50_000)
    profile_analysis_parser.set_defaults(handler=_profile_chess_analysis)

    player_research_parser = subparsers.add_parser(
        "compare-player-research",
        help="compare leakage-safe past-only models over exact performance runs",
    )
    player_research_parser.add_argument("username")
    player_research_parser.add_argument("--store", type=Path, required=True)
    player_research_parser.add_argument("--config", required=True)
    player_research_parser.add_argument(
        "--run-id", action="append", required=True
    )
    player_research_parser.add_argument("--opponent-limit", type=int, default=20)
    player_research_parser.add_argument("--output", type=Path, required=True)
    player_research_parser.add_argument(
        "--write", action="store_true", help="atomically create the JSON report"
    )
    player_research_parser.set_defaults(handler=_compare_player_research)

    holdout_seal_parser = subparsers.add_parser(
        "seal-player-holdout",
        help="select and content-address a June-July development-only model seal",
    )
    holdout_seal_parser.add_argument("username")
    holdout_seal_parser.add_argument("--store", type=Path, required=True)
    holdout_seal_parser.add_argument("--config", required=True)
    holdout_seal_parser.add_argument(
        "--development-run-id", action="append", required=True
    )
    holdout_seal_parser.add_argument(
        "--development-bundle-id",
        action="append",
        required=True,
        help="expected validated source bundle; repeat for every development month",
    )
    holdout_seal_parser.add_argument(
        "--development-start",
        type=_utc_argument,
        default=_utc_argument("2026-06-01T00:00:00Z"),
    )
    holdout_seal_parser.add_argument(
        "--holdout-start",
        type=_utc_argument,
        default=_utc_argument("2026-08-01T00:00:00Z"),
    )
    holdout_seal_parser.add_argument(
        "--holdout-end",
        type=_utc_argument,
        default=_utc_argument("2026-09-01T00:00:00Z"),
    )
    holdout_seal_parser.add_argument(
        "--selected-model",
        help="optional explicit choice from development-only candidate metrics",
    )
    holdout_seal_parser.add_argument("--sealed-at", type=_utc_argument)
    holdout_seal_parser.add_argument("--output", type=Path, required=True)
    holdout_seal_parser.add_argument(
        "--write", action="store_true", help="atomically create the immutable seal"
    )
    holdout_seal_parser.set_defaults(handler=_seal_player_holdout)

    holdout_evaluate_parser = subparsers.add_parser(
        "evaluate-player-holdout",
        help="replay the sealed model and rating baseline, scoring only August",
    )
    holdout_evaluate_parser.add_argument("--store", type=Path, required=True)
    holdout_evaluate_parser.add_argument("--seal", type=Path, required=True)
    holdout_evaluate_parser.add_argument(
        "--development-run-id", action="append", required=True
    )
    holdout_evaluate_parser.add_argument(
        "--holdout-run-id", action="append", required=True
    )
    holdout_evaluate_parser.add_argument(
        "--holdout-bundle-id",
        action="append",
        required=True,
        help="expected validated source bundle for the locked holdout snapshot",
    )
    holdout_evaluate_parser.add_argument("--as-of", type=_utc_argument)
    holdout_evaluate_parser.add_argument("--output", type=Path, required=True)
    holdout_evaluate_parser.add_argument(
        "--write", action="store_true", help="atomically create the holdout report"
    )
    holdout_evaluate_parser.set_defaults(handler=_evaluate_player_holdout)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        AnalysisPipelineError,
        DomainValidationError,
        PgnValidationError,
        LedgerError,
        LichessError,
        ChessComError,
        StockfishError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
