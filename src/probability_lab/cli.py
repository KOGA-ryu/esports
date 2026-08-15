"""Command-line interface for offline probability research."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from probability_lab import __version__
from probability_lab.acquisition import AcquisitionStore, read_acquisition_rows
from probability_lab.backtest import ChronologicalBacktester
from probability_lab.calibration import (
    CalibrationStore,
    calibrate_models,
    read_calibration_report,
)
from probability_lab.domain import DomainValidationError, utc_text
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
    StockfishConfig,
    StockfishError,
    StockfishRunner,
    games_from_observations,
)


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _utc_argument(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timestamp must be ISO-8601 UTC") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise argparse.ArgumentTypeError("timestamp must use UTC offset Z or +00:00")
    return parsed.astimezone(timezone.utc)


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probability-lab",
        description="Offline, no-lookahead match probability research lab",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-pgn", help="validate a local PGN without writes")
    inspect_parser.add_argument("pgn", type=Path)
    inspect_parser.add_argument("--source-id")
    inspect_parser.set_defaults(handler=_inspect)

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        DomainValidationError,
        PgnValidationError,
        LedgerError,
        LichessError,
        StockfishError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
