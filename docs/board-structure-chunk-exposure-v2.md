# Four-way-authorized BoardStructure chunk exposure V2

`probability_lab.board_structure_chunk_exposure_v2` is the read-only,
engine-free consumer of one exact target chunk from a
`CohortSourceChunkPlanV2`. It bridges the accepted four-way source universe to
the frozen BoardStructure measurement contract without weakening either
boundary.

The consumer exists because SourceUniverse V2 can retain resolved,
source-asymmetric quarantine exclusions that have no event clock. Those
exclusions are authenticated source-population facts, but they are not chess
games that can be legally replayed. V2 therefore validates the complete
standard and quarantine authority before filtering, then derives rows only
from selected, clock-authenticated standard targets.

The original BoardStructure full-manifest and V1 chunk-consumer modules,
versions, mappings, semantic IDs, validation behavior, and nonzero-quarantine
refusal remain unchanged.

## Public API

The public contract is:

- `BoardStructureChunkExposureV2Error`
- `BoardStructureChunkAuthorityV2`
- `BoardStructureChunkExposureEvidenceV2`
- `build_board_structure_chunk_exposure_v2_from_file`
- `render_board_structure_chunk_exposure_v2_bytes`
- `validate_board_structure_chunk_exposure_v2_bytes`

```python
from pathlib import Path

from probability_lab.board_structure_chunk_exposure_v2 import (
    build_board_structure_chunk_exposure_v2_from_file,
    render_board_structure_chunk_exposure_v2_bytes,
    validate_board_structure_chunk_exposure_v2_bytes,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)

manifest_path = Path("/absolute/frozen/cohort.json")
source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
chunk_receipt_v2_id = source_plan.to_mapping()["chunks"][0]["chunk_receipt_id"]

evidence = build_board_structure_chunk_exposure_v2_from_file(
    manifest_path,
    source_plan=source_plan,
    chunk_receipt_v2_id=chunk_receipt_v2_id,
)
canonical = render_board_structure_chunk_exposure_v2_bytes(evidence)
replayed = validate_board_structure_chunk_exposure_v2_bytes(
    canonical,
    manifest_path=manifest_path,
    source_plan=source_plan,
)
```

Chunk selection is by one exact V2 source-bound receipt ID. The API accepts no
free-standing game list, reduced manifest, quarantine receipt, or caller-built
source projection.

## Authority and execution order

The order is fixed:

```text
explicit canonical manifest path
  -> snapshot manifest bytes and every selected store/raw generation
  -> freshly replay the quarantine resolver
  -> require ready status and zero unresolved records
  -> freshly replay every standard bundle and stable duplicate group
  -> recheck the joint manifest/source generation fence
  -> rebuild and compare the complete supplied SourceUniverse V2 plan
  -> resolve one exact V2 target-chunk receipt
  -> bind its unchanged inner V1 standard target membership
  -> select the corresponding whole standard stable-game groups and lineages
  -> legally replay those target UCI mainlines
  -> derive reciprocal BoardStructure player-game rows
  -> enforce structural, count, position, lineage, and final-byte bounds
```

No `replay_uci_positions` call may occur before complete dual-source replay,
plan comparison, and chunk resolution. A mutation in an unselected standard
game or in quarantine-only evidence invalidates the supplied plan and refuses
the selected chunk.

The target-filter stage is exactly
`after-complete-v2-plan-and-dual-source-replay-validation-v2`.

## Two universe identities, two meanings

Every V2 authority binds both:

- the full SourceUniverse V2 ID, covering target standard, replayable
  non-target standard, adapter-excluded standard, and resolved source-
  quarantine exclusions; and
- the chronological standard-universe ID, covering only standard games with
  authenticated event clocks.

These IDs are deliberately different, including when the quarantine partition
is empty. The complete V2 source ID protects population conservation. The
chronological standard ID is the only universe that a later, separately
authorized temporal consumer may use to select strictly-prior history.

The source plan and chunk are execution authorities, not temporal-history
definitions. Chunk membership cannot define reference history.

## Quarantine isolation

Resolved source-quarantine exclusions remain a separate, clockless source
partition. They:

- retain their exact source game IDs, member receipts, and bundle lineages;
- remain bound into the V2 plan, Board authority, and Board root identity;
- have `event_start_status="unavailable"`;
- contribute zero BoardStructure rows;
- contribute zero target membership;
- contribute zero UCI plies, positions, or chunk resource estimates;
- contribute no player-game identity, source clock, or lineage to a selected
  standard target; and
- cannot define retrospective or operational history.

Unsupported quarantine evidence remains fatal. Explicit JSON `pgn:null`,
PGN-only quarantine, dual-source quarantine, unknown variants, and any
unresolved resolver record block before legal board replay.

Quarantine isolation does not mean erasure. Supporting standard bundle
projections retain truthful JSON/PGN raw and quarantine counts. A nonzero
quarantine count must never be relabeled to zero merely because no quarantine
row can be derived.

## BoardStructure parity

The V2 consumer reuses the frozen BoardStructure policy, metric registry,
source-lineage DTOs, player-game DTOs, and coverage algebra. For identical
zero-quarantine standard evidence and one identical inner target chunk:

- the ordered target source game IDs are identical;
- every selected target produces exactly Black and White player-game rows;
- nested player-game mappings are byte-for-byte the same as V1;
- source lineages and the supporting bundle union are exact;
- BoardStructure policy and metric-registry identities are unchanged;
- selected-chunk measurement and exposure totals are unchanged; and
- only the outer four-way authority/root contract is new.

The V2 authority version is
`chess-board-structure-chunk-authority-v2`. The root version is
`chess-board-structure-chunk-exposure-evidence-v2`.

## Source and replay checks

For every selected standard target, the consumer requires:

- one exact representative from the private fresh-replay carrier;
- equality with the chronological standard receipt's neutral-fact hash;
- equality with its UCI-mainline hash, start/end clocks, colors, players,
  rules, rated flag, time class, time control, ply count, and position count;
- every retained standard lineage named by the target receipt;
- the exact union of supporting standard bundles named by the nested V1
  chunk; and
- successful legal UCI replay.

Missing representatives, duplicate factual conflicts, a neutral-fact or UCI
hash mismatch, illegal UCI, foreign lineage support, or a bundle-union mismatch
is fatal. No partial target, row, lineage, or position output is allowed.

## Canonical validation

Raw DTO construction is structural only. Public root identity, mapping,
rendering, and byte validation repeat the complete manifest, quarantine,
standard-source, plan, and selected-chunk replay and compare canonical bytes.

Validation refuses malformed, unknown, inner-V1, foreign, stale, or forged
chunk IDs; hostile primitive subclasses; duplicate JSON keys; floats and
nonfinite constants; oversized integers; excessive nesting; lone surrogates;
unknown or missing nested fields; noncanonical bytes; trailing data; excessive
collections; and final artifacts over the frozen bound. Byte, schema, and
collection preflight occurs before filesystem or database access when the
defect is observable from the input bytes alone.

Paths are private orchestration data. Relocating exact stores and rebuilding
the corresponding canonical manifest and plan preserves semantic output.

## Scientific claim boundary

A validated V2 artifact may claim only that one exact standard target chunk
was mechanically replayed after complete four-way source validation and that
its reciprocal rows satisfy the frozen BoardStructure descriptive contract.

Rows are postgame descriptions of observed board-state exposure. They are not:

- same-game pregame evidence;
- a player's strictly-prior history or temporal portfolio;
- style, preference, strategy, intent, psychology, skill, weakness, quality,
  or causal evidence;
- independent observations or an effective-sample-size estimate;
- evidence of statistical sufficiency, model validity, or transferability;
- operational/live evidence;
- opening classifications, engine evaluations, missed-best-move judgments, or
  outcome labels; or
- authorization to fit, calibrate, score, rank, inspect a holdout, or acquire
  more data.

The artifact projects no result or postgame rating and starts no engine. It
performs no network request, Chess.com acquisition, persisted-engine read,
subprocess, database write, store construction, migration, output publication,
or sidecar creation.

## Bounds and publication

All existing selected-chunk game, bundle, lineage, ply, position, and
conservative byte-estimator caps remain in force. The consumer independently
enforces its final canonical artifact cap and refuses rather than truncates.

There is no CLI, writer, output-directory argument, or publication receipt in
this slice. Build, render, and validate return in-memory values only. Any later
publication requires a separately authorized direct-file writer and receipt
contract.
