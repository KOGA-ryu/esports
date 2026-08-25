#!/usr/bin/env python3
"""Build a local player-game explorer with persisted engine evidence."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from probability_lab.player_game_engine_explorer import (
    build_player_game_engine_dataset,
    write_player_game_engine_explorer_database,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Join already-persisted fixed-node engine evidence into a separate "
            "local player-game explorer. This command never starts Stockfish."
        )
    )
    parser.add_argument("--explorer", required=True, type=Path)
    parser.add_argument("--engine-manifest", required=True, type=Path)
    parser.add_argument(
        "--engine-store-directory",
        type=Path,
        help=(
            "optional cross-host directory containing every manifest store "
            "under its exact original basename; manifest identity and store "
            "evidence are still replayed"
        ),
    )
    parser.add_argument(
        "--evidence-fallback-directory",
        type=Path,
        help=(
            "optional directory containing a byte-identical store plus its "
            "complete raw evidence tree when the manifest copy lacks raw members"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    explorer_path = args.explorer.resolve(strict=True)
    engine_manifest_path = args.engine_manifest.resolve(strict=True)
    fallback_directory = (
        args.evidence_fallback_directory.resolve(strict=True)
        if args.evidence_fallback_directory is not None else None
    )
    engine_store_directory = (
        args.engine_store_directory.resolve(strict=True)
        if args.engine_store_directory is not None else None
    )
    output_path = args.output
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).absolute()
    dataset = build_player_game_engine_dataset(
        explorer_path,
        engine_manifest_path,
        evidence_fallback_directory=fallback_directory,
        engine_store_directory=engine_store_directory,
    )
    result = write_player_game_engine_explorer_database(
        explorer_path,
        dataset,
        output_path,
    )
    sys.stdout.write(
        f"created {result.output_path}\n"
        f"analyzed_games={result.analyzed_game_count} "
        f"missing_games={result.missing_game_count} "
        f"engine_moves={result.engine_move_count} "
        f"lineages={result.lineage_count} "
        f"bytes={result.byte_count} sha256={result.sha256}\n"
        "Stockfish was not started; this is a display cache of persisted evidence.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
