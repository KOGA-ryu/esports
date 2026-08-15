"""Command-line interface for offline probability research."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from probability_lab import __version__
from probability_lab.backtest import ChronologicalBacktester
from probability_lab.domain import DomainValidationError, utc_text
from probability_lab.ledger import (
    LedgerError,
    ProbabilityLedger,
    read_forecast_ledger_rows,
    read_forecasts_and_outcomes,
)
from probability_lab.metrics import MetricReport, summarize_metrics
from probability_lab.model import DavidsonEloConfig, DavidsonEloModel
from probability_lab.pgn import PgnValidationError, parse_pgn_file


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (DomainValidationError, PgnValidationError, LedgerError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
