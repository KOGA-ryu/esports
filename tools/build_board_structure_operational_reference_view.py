#!/usr/bin/env python3
"""Build the completed future-only operational reference view to stdout."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from probability_lab.board_structure_operational_acquisition_handoff import (
    build_board_structure_operational_acquisition_handoff_from_file,
)
from probability_lab.board_structure_operational_reference import (
    build_board_structure_operational_reference,
    render_board_structure_operational_reference_for_display,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay completed acquisition stores read-only and print their "
            "prospective BoardStructure reference statistics."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    manifest = arguments.manifest.resolve(strict=True)
    if not arguments.output_root.is_absolute():
        _parser().error("--output-root must be an explicit absolute path")
    source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
    handoff = build_board_structure_operational_acquisition_handoff_from_file(
        manifest,
        source_plan=source_plan,
    )
    summary = build_board_structure_operational_reference(
        handoff,
        output_root=arguments.output_root,
    )
    sys.stdout.write(
        render_board_structure_operational_reference_for_display(summary)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
