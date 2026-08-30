from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Sequence

from .acquisition import acquire_chesscom_archive
from .availability import bind_chesscom_archive, build_player_pregame_snapshot
from .corpus import intake_corpus
from .coverage import build_coverage_index
from .engine import EnginePolicy
from .incremental import run_incremental_chesscom
from .pipeline import AnalysisOptions, analyze_pgn_file
from .repair import repair_corpus
from .snapshots import build_player_event_start_snapshot, parse_cutoff_utc
from .statistics import summarize_corpus
from .storage import AnalysisStore


def _canonical_player_month(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"([0-9]{4})-(0[1-9]|1[0-2])", value)
    if match is None:
        raise argparse.ArgumentTypeError("month must use canonical YYYY-MM")
    return int(match.group(1)), int(match.group(2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chess-analysis",
        description="Analyze PGNs and compute honest descriptive chess statistics.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="analyze one or more PGN files")
    analyze.add_argument("pgn", nargs="+", type=Path)
    analyze.add_argument("--database", required=True, type=Path)
    analyze.add_argument("--stockfish", type=Path)
    analyze.add_argument("--screen-nodes", type=int, default=8_000)
    analyze.add_argument("--deep-nodes", type=int, default=80_000)
    analyze.add_argument("--multipv", type=int, default=3)
    analyze.add_argument("--minimum-loss-cp", type=int, default=50)
    analyze.add_argument("--maximum-deep-moments", type=int, default=12)
    analyze.add_argument("--replace", action="store_true")

    ingest = commands.add_parser(
        "ingest", help="inventory and resumably analyze PGN files or directories"
    )
    ingest.add_argument("input", nargs="+", type=Path)
    ingest.add_argument("--database", required=True, type=Path)
    ingest.add_argument("--stockfish", type=Path)
    ingest.add_argument("--screen-nodes", type=int, default=8_000)
    ingest.add_argument("--deep-nodes", type=int, default=80_000)
    ingest.add_argument("--multipv", type=int, default=3)
    ingest.add_argument("--minimum-loss-cp", type=int, default=50)
    ingest.add_argument("--maximum-deep-moments", type=int, default=12)
    ingest.add_argument("--no-recursive", action="store_true")
    ingest.add_argument("--dry-run", action="store_true")
    ingest.add_argument("--replace-existing", action="store_true")
    ingest.add_argument("--fail-fast", action="store_true")

    repair = commands.add_parser(
        "repair",
        help="plan or execute only unfinished and recoverable corpus work",
    )
    repair.add_argument(
        "input",
        nargs="*",
        type=Path,
        help="optional new PGN files or directories; omit to use recorded work",
    )
    repair.add_argument("--database", required=True, type=Path)
    repair.add_argument("--stockfish", type=Path)
    repair.add_argument("--screen-nodes", type=int, default=8_000)
    repair.add_argument("--deep-nodes", type=int, default=80_000)
    repair.add_argument("--multipv", type=int, default=3)
    repair.add_argument("--minimum-loss-cp", type=int, default=50)
    repair.add_argument("--maximum-deep-moments", type=int, default=12)
    repair.add_argument("--no-recursive", action="store_true")
    repair.add_argument(
        "--execute",
        action="store_true",
        help="write repairs and, when requested, start Stockfish",
    )
    repair.add_argument("--fail-fast", action="store_true")

    summary = commands.add_parser("summary", help="summarize the stored corpus")
    summary.add_argument("--database", required=True, type=Path)
    summary.add_argument("--output", type=Path)

    snapshot = commands.add_parser(
        "snapshot",
        help="build a strict-prior event-start player snapshot",
    )
    snapshot.add_argument("--database", required=True, type=Path)
    snapshot.add_argument("--player", required=True)
    snapshot.add_argument("--cutoff-utc", required=True)
    snapshot.add_argument("--output", type=Path)

    bind_chesscom = commands.add_parser(
        "bind-chesscom",
        help="bind Chess.com end-time evidence to stored games",
    )
    bind_chesscom.add_argument("archive_json", type=Path)
    bind_chesscom.add_argument("--database", required=True, type=Path)
    bind_chesscom.add_argument(
        "--execute",
        action="store_true",
        help="record matching source clocks; default is a read-only dry run",
    )

    fetch_chesscom = commands.add_parser(
        "fetch-chesscom",
        help="plan or fetch one Chess.com monthly archive over HTTPS",
    )
    fetch_chesscom.add_argument("--player", required=True)
    fetch_chesscom.add_argument("--year", required=True, type=int)
    fetch_chesscom.add_argument("--month", required=True, type=int)
    fetch_chesscom.add_argument("--archive", required=True, type=Path)
    fetch_chesscom.add_argument("--database", required=True, type=Path)
    fetch_chesscom.add_argument("--contact-email", required=True)
    fetch_chesscom.add_argument("--timeout-seconds", type=int, default=30)
    fetch_chesscom.add_argument(
        "--execute",
        action="store_true",
        help="perform one HTTPS request, preserve its bytes, and bind matches",
    )

    sync_chesscom = commands.add_parser(
        "sync-chesscom",
        help="incrementally acquire and analyze exact closed Chess.com player-months",
    )
    sync_chesscom.add_argument("--player", required=True)
    sync_chesscom.add_argument(
        "--month",
        action="append",
        required=True,
        type=_canonical_player_month,
        metavar="YYYY-MM",
    )
    sync_chesscom.add_argument("--archive-root", required=True, type=Path)
    sync_chesscom.add_argument("--database", required=True, type=Path)
    sync_chesscom.add_argument("--contact-email", required=True)
    sync_chesscom.add_argument("--timeout-seconds", type=int, default=30)
    sync_chesscom.add_argument("--stockfish", type=Path)
    sync_chesscom.add_argument("--screen-nodes", type=int, default=8_000)
    sync_chesscom.add_argument("--deep-nodes", type=int, default=80_000)
    sync_chesscom.add_argument("--multipv", type=int, default=3)
    sync_chesscom.add_argument("--minimum-loss-cp", type=int, default=50)
    sync_chesscom.add_argument("--maximum-deep-moments", type=int, default=12)
    sync_chesscom.add_argument(
        "--execute",
        action="store_true",
        help="perform serial retrieval, PGN projection, and resumable analysis",
    )

    pregame = commands.add_parser(
        "pregame-snapshot",
        help="build a strict local snapshot from prior completed games",
    )
    pregame.add_argument("--database", required=True, type=Path)
    pregame.add_argument("--player", required=True)
    pregame.add_argument("--cutoff-utc", required=True)
    pregame.add_argument("--output", type=Path)

    coverage = commands.add_parser(
        "coverage", help="show analysis, engine, opening, and intake coverage"
    )
    coverage.add_argument("--database", required=True, type=Path)
    coverage.add_argument("--output", type=Path)

    inspect = commands.add_parser("game", help="print one stored game analysis")
    inspect.add_argument("game_id")
    inspect.add_argument("--database", required=True, type=Path)
    return parser


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _options(arguments: argparse.Namespace) -> AnalysisOptions:
    return AnalysisOptions(
        stockfish_path=arguments.stockfish,
        engine_policy=EnginePolicy(
            screen_nodes=arguments.screen_nodes,
            deep_nodes=arguments.deep_nodes,
            multipv=arguments.multipv,
            minimum_loss_cp=arguments.minimum_loss_cp,
            maximum_deep_moments=arguments.maximum_deep_moments,
        ),
    )


def _analyze(arguments: argparse.Namespace) -> int:
    options = _options(arguments)
    store = AnalysisStore(arguments.database)
    statuses: dict[str, int] = {"created": 0, "replaced": 0, "reused": 0}
    games = 0
    for path in arguments.pgn:
        for analysis in analyze_pgn_file(path, options=options):
            status = store.save(analysis, replace=arguments.replace)
            statuses[status] += 1
            games += 1
    _print(
        {
            "database": str(store.path),
            "engine_used": arguments.stockfish is not None,
            "games_processed": games,
            "statuses": statuses,
            "stored_game_count": store.count(),
        }
    )
    return 0


def _ingest(arguments: argparse.Namespace) -> int:
    report = intake_corpus(
        arguments.input,
        store=AnalysisStore(arguments.database),
        options=_options(arguments),
        recursive=not arguments.no_recursive,
        dry_run=arguments.dry_run,
        replace_existing=arguments.replace_existing,
        fail_fast=arguments.fail_fast,
    )
    _print(report.to_mapping())
    return (
        0
        if not any(
            item.failed_count or item.conflict_count for item in report.files
        )
        else 1
    )


def _repair(arguments: argparse.Namespace) -> int:
    report = repair_corpus(
        arguments.input,
        store=AnalysisStore(arguments.database),
        options=_options(arguments),
        recursive=not arguments.no_recursive,
        dry_run=not arguments.execute,
        fail_fast=arguments.fail_fast,
    )
    _print(report.to_mapping())
    return 1 if report.has_failures else 0


def _summary(arguments: argparse.Namespace) -> int:
    store = AnalysisStore(arguments.database)
    value = summarize_corpus(store.analyses())
    raw = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        sys.stdout.write(raw)
    else:
        arguments.output.write_text(raw, encoding="utf-8")
    return 0


def _snapshot(arguments: argparse.Namespace) -> int:
    value = build_player_event_start_snapshot(
        AnalysisStore(arguments.database).analyses(),
        player=arguments.player,
        cutoff_utc=parse_cutoff_utc(arguments.cutoff_utc),
    ).to_mapping()
    raw = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        sys.stdout.write(raw)
    else:
        arguments.output.write_text(raw, encoding="utf-8")
    return 0


def _bind_chesscom(arguments: argparse.Namespace) -> int:
    report = bind_chesscom_archive(
        AnalysisStore(arguments.database),
        arguments.archive_json,
        dry_run=not arguments.execute,
    )
    _print(report.to_mapping())
    return 0


def _fetch_chesscom(arguments: argparse.Namespace) -> int:
    report = acquire_chesscom_archive(
        AnalysisStore(arguments.database),
        player=arguments.player,
        year=arguments.year,
        month=arguments.month,
        archive_path=arguments.archive,
        contact_email=arguments.contact_email,
        execute=arguments.execute,
        timeout_seconds=arguments.timeout_seconds,
    )
    _print(report.to_mapping())
    return 0


def _sync_chesscom(arguments: argparse.Namespace) -> int:
    report = run_incremental_chesscom(
        AnalysisStore(arguments.database),
        player=arguments.player,
        months=arguments.month,
        archive_root=arguments.archive_root,
        contact_email=arguments.contact_email,
        options=_options(arguments),
        execute=arguments.execute,
        timeout_seconds=arguments.timeout_seconds,
    )
    _print(report.to_mapping())
    return 1 if report.has_failures else 0


def _pregame_snapshot(arguments: argparse.Namespace) -> int:
    value = build_player_pregame_snapshot(
        AnalysisStore(arguments.database),
        player=arguments.player,
        cutoff_utc=parse_cutoff_utc(arguments.cutoff_utc),
    ).to_mapping()
    raw = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        sys.stdout.write(raw)
    else:
        arguments.output.write_text(raw, encoding="utf-8")
    return 0


def _coverage(arguments: argparse.Namespace) -> int:
    value = build_coverage_index(AnalysisStore(arguments.database)).to_mapping()
    raw = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        sys.stdout.write(raw)
    else:
        arguments.output.write_text(raw, encoding="utf-8")
    return 0


def _game(arguments: argparse.Namespace) -> int:
    analysis = AnalysisStore(arguments.database).load(arguments.game_id)
    if analysis is None:
        raise ValueError("game ID was not found")
    _print(analysis.to_mapping())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "analyze":
            return _analyze(arguments)
        if arguments.command == "ingest":
            return _ingest(arguments)
        if arguments.command == "repair":
            return _repair(arguments)
        if arguments.command == "summary":
            return _summary(arguments)
        if arguments.command == "snapshot":
            return _snapshot(arguments)
        if arguments.command == "bind-chesscom":
            return _bind_chesscom(arguments)
        if arguments.command == "fetch-chesscom":
            return _fetch_chesscom(arguments)
        if arguments.command == "sync-chesscom":
            return _sync_chesscom(arguments)
        if arguments.command == "pregame-snapshot":
            return _pregame_snapshot(arguments)
        if arguments.command == "coverage":
            return _coverage(arguments)
        if arguments.command == "game":
            return _game(arguments)
        raise ValueError("unknown command")
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
