#!/usr/bin/env python3
"""Build the authenticated handoff and run at most three pending units."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from probability_lab.board_structure_operational_acquisition_handoff import (
    build_board_structure_operational_acquisition_handoff_from_file,
)
from probability_lab.board_structure_operational_acquisition_runner import (
    MAXIMUM_UNITS_PER_RUN,
    execute_board_structure_operational_acquisition_run,
)
from probability_lab.candidate_expansion_acquisition import (
    CandidateExpansionAcquisitionPermissions,
)
from probability_lab.chesscom import ChessComHttpClient
from probability_lab.chesscom_variant_quarantine import (
    ChessComStandardSubsetCollector,
    ChessComStandardSubsetEvidenceStore,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)
from probability_lab.domain import DomainValidationError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run up to three exact BoardStructure player-month acquisitions"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--maximum-units",
        type=int,
        default=MAXIMUM_UNITS_PER_RUN,
        choices=range(1, MAXIMUM_UNITS_PER_RUN + 1),
    )
    parser.add_argument("--write-sources", action="store_true")
    parser.add_argument("--live-source", action="store_true")
    parser.add_argument("--contact")
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = args.manifest.resolve(strict=True)
    if not args.output_root.is_absolute():
        raise DomainValidationError("output root must be an explicit absolute path")
    output_root = args.output_root
    permissions = CandidateExpansionAcquisitionPermissions(
        allow_source_writes=args.write_sources,
        allow_network=args.live_source,
    )
    contact = args.contact or os.environ.get("PROBABILITY_LAB_CHESSCOM_CONTACT")
    if args.live_source and not contact:
        raise DomainValidationError(
            "live Chess.com access requires --contact or "
            "PROBABILITY_LAB_CHESSCOM_CONTACT"
        )
    source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest)
    handoff = build_board_structure_operational_acquisition_handoff_from_file(
        manifest,
        source_plan=source_plan,
    )

    def collector_factory(
        player_id: str,
        store_path: Path,
    ) -> ChessComStandardSubsetCollector:
        assert contact is not None
        return ChessComStandardSubsetCollector(
            ChessComHttpClient(live=True, contact=contact),
            ChessComStandardSubsetEvidenceStore(store_path),
        )

    result = execute_board_structure_operational_acquisition_run(
        handoff,
        output_root=output_root,
        maximum_units=args.maximum_units,
        permissions=permissions,
        collector_factory=(collector_factory if args.live_source else None),
    )
    print(json.dumps(result.to_mapping(), sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
