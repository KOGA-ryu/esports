#!/usr/bin/env python3
"""Build one local read-only player-game explorer database."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from probability_lab.player_game_explorer import (
    build_player_game_explorer_from_file,
    write_player_game_explorer_database,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the frozen cohort read-only and create a separate local "
            "SQLite player-game explorer. No engine is run."
        )
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="canonical absolute cohort analysis manifest path",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new absolute .sqlite3 output path; existing files are refused",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest_path = args.manifest.resolve(strict=True)
    output_path = args.output
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).absolute()
    source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
    dataset = build_player_game_explorer_from_file(
        manifest_path,
        source_plan=source_plan,
    )
    result = write_player_game_explorer_database(dataset, output_path)
    sys.stdout.write(
        f"created {result.output_path}\n"
        f"games={len(dataset.games)} moves={len(dataset.moves)} "
        f"bytes={result.byte_count} sha256={result.sha256}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
