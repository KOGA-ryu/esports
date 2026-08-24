#!/usr/bin/env python3
"""Build one read-only BoardStructure player-statistics view to stdout."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from probability_lab.board_structure_player_statistics import (
    build_board_structure_player_statistics_from_file,
    render_board_structure_player_statistics_for_display,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the frozen cohort read-only and write a display-only "
            "BoardStructure player-statistics JSON snapshot to stdout."
        )
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="canonical absolute cohort analysis manifest path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest_path = args.manifest.resolve(strict=True)
    source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
    summary = build_board_structure_player_statistics_from_file(
        manifest_path,
        source_plan=source_plan,
    )
    sys.stdout.write(render_board_structure_player_statistics_for_display(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
