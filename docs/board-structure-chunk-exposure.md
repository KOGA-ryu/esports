# Chunk-authorized BoardStructure exposure

`probability_lab.board_structure_chunk_exposure` is the read-only consumer
between a complete `CohortSourceChunkPlan` and one bounded BoardStructure
derivation slice. It exists because the authenticated source universe may be
larger than the 400-game BoardStructure V1 artifact ceiling.

The consumer does not weaken that ceiling, build a reduced manifest, or use a
chunk as a player's history. It validates and reconstructs the complete source
plan first, resolves one exact target chunk second, and only then performs legal
board replay for the games in that chunk.

The original `probability_lab.board_structure_exposure` API, artifact version,
semantic IDs, and full-manifest behavior remain unchanged.

## Public API

The public contract consists of:

- `BoardStructureChunkExposureError`
- `BoardStructureChunkAuthority`
- `ChunkSupportingSourceProjection`
- `BoardStructureChunkExposureEvidence`
- `build_board_structure_chunk_exposure_from_file`
- `render_board_structure_chunk_exposure_bytes`
- `validate_board_structure_chunk_exposure_bytes`

```python
from pathlib import Path

from probability_lab.board_structure_chunk_exposure import (
    build_board_structure_chunk_exposure_from_file,
    render_board_structure_chunk_exposure_bytes,
    validate_board_structure_chunk_exposure_bytes,
)
from probability_lab.cohort_source_universe import (
    build_cohort_source_chunk_plan_from_file,
)

manifest_path = Path("/absolute/frozen/cohort.json")
source_plan = build_cohort_source_chunk_plan_from_file(manifest_path)
chunk = source_plan.chunks[0]

evidence = build_board_structure_chunk_exposure_from_file(
    manifest_path,
    source_plan=source_plan,
    chunk_receipt_id=chunk.chunk_receipt_id,
)
canonical = render_board_structure_chunk_exposure_bytes(evidence)
replayed = validate_board_structure_chunk_exposure_bytes(
    canonical,
    manifest_path=manifest_path,
    source_plan=source_plan,
)
```

Chunk selection is ID-only. A caller cannot supply a free-standing replacement
chunk or a convenient list of game IDs.

## Validation and filtering order

The construction order is frozen:

```text
original absolute manifest
  -> replay every declared trusted JSON/PGN source bundle
  -> reconstruct the complete source-universe receipt
  -> reconstruct the portable partition and every target chunk
  -> compare the supplied plan with that fresh reconstruction
  -> resolve one exact chunk_receipt_id in the validated plan
  -> select its whole stable-game groups and all their lineages
  -> legally replay only those target games into BoardStructure rows
  -> enforce the final 32 MiB canonical artifact bound
```

Malformed chunk IDs refuse before source replay. A well-formed but unknown,
foreign, stale, or forged chunk ID is resolved only against the freshly
reconstructed full plan. No board-position derivation begins before that
authority check succeeds.

An authenticated mutation to an unselected game invalidates the supplied
plan and refuses derivation of the selected chunk. This proves that filtering
does not redefine the source universe.

## Authority identity

`BoardStructureChunkAuthority` binds:

- the complete source-plan ID;
- the complete source-universe ID;
- the portable partition-decision ID;
- the selected portable chunk-membership ID;
- the selected source-bound chunk-receipt ID and index;
- the ordered stable source-game IDs in that chunk;
- the full reference-history universe ID;
- `chunk_membership_may_define_reference_history=false`; and
- `full_source_universe_validated_before_filter=true`.

The target filter stage is exactly
`after-complete-plan-and-source-replay-validation-v1`.

The source plan's private manifest path is not semantic authority. Validation
uses the explicit manifest path supplied to the consumer and compares the
complete reconstructed content. Relocating byte-identical stores and rebuilding
the corresponding manifest and plan therefore preserves semantic output.

## Supporting source projection

`ChunkSupportingSourceProjection` contains only the full source bundles that
support at least one selected target lineage. These are not reduced bundle
receipts:

- each projected bundle retains its original admitted-standard game count;
- raw acquisition IDs, hashes, retrieval clocks, parser and trust versions,
  source contract, replay strategy, and source scope remain exact;
- every embedded target lineage must resolve to one supporting full bundle;
  and
- every embedded supporting bundle must be used by at least one target
  lineage.

The projection also retains the complete manifest-tracked player set so that
the reciprocal player-game rows preserve the same tracked/opponent flags as
the legacy full-manifest BoardStructure derivation.

The projection is not a `CohortManifest`, cannot be passed off as one, and
does not change any original bundle count to match the chunk.

## Embedded coverage scope

The reused `BoardStructureCoverage` is explicitly scoped to the selected
target chunk:

- admitted and replayable game counts equal the selected stable-game count;
- player-game count is exactly twice the selected game count;
- source-game lineage count is the exact selected lineage union;
- source-bundle count is the number of supporting full bundle projections;
- population-excluded and adapter-excluded counts are zero because such games
  are never target-chunk members; and
- all move, position, exposure, transition, castling, player, pair, day, and
  concentration totals cover only the selected chunk.

Those zero exclusion counts do not claim that the full source universe had no
non-target or adapter-excluded games. Full-universe exclusion counts and typed
reasons remain in the bound `CohortSourceChunkPlan`.

## BoardStructure equivalence

For a corpus small enough for the original full-manifest BoardStructure V1
builder, the player-game mappings produced for a selected chunk are exactly
the corresponding subset of the legacy V1 player-game mappings. The new root
adds chunk authority and different coverage scope; it does not redefine any
board metric, phase, exposure denominator, transition, castling event, source
clock, or player-game identity.

The metric registry and `BoardStructureExposurePolicy` remain the frozen V1
versions. Source-plan population and resource policies must be mechanically
compatible with that policy.

## Temporal-history boundary

A chunk is a bounded derivation and serialization unit only. This consumer
does not calculate a player's historical portfolio, choose reference games,
or apply a retrospective or operational feature clock.

Every artifact binds the complete `source_universe_id` as its
`reference_history_universe_id`. A later temporal consumer must:

1. start from the complete authenticated universe and all required chunk
   outputs bound to it;
2. apply its separately frozen evidence clock;
3. require reference evidence to be strictly earlier than the target start;
4. exclude the target game itself; and
5. preserve typed incomplete history when required prior chunks are missing.

“Earlier rows in this chunk” is not a valid history definition.

## Canonical validation and construction boundary

Raw DTO construction is structural only. Public `evidence_id`, mapping,
rendering, and byte validation repeat the original-manifest and complete-plan
reconstruction and compare the entire artifact.

Validation refuses:

- a malformed, unknown, foreign, stale, or forged plan or chunk;
- altered chunk index, membership, authority, lineage, or supporting-bundle
  union;
- source mutation anywhere in the full universe, including outside the
  selected chunk;
- incompatible source-plan and BoardStructure policies;
- target games or lineages missing after replay;
- non-target games inside the requested chunk;
- illegal UCI replay;
- nonreciprocal or noncanonical player-game rows;
- coverage disagreement;
- path-bearing or forged public objects that differ from fresh replay;
- unknown root fields, duplicate JSON keys, floats, nonfinite constants,
  oversized integers, excessive JSON depth, noncanonical bytes, or trailing
  bytes; and
- a final canonical artifact larger than 32 MiB.

The planner's byte estimate is only a planning screen. This consumer enforces
the final serialized-size limit independently.

## Public claim boundary

A validated chunk artifact may claim that one exact target chunk was derived
from a freshly validated complete source plan and that its engine-free,
reciprocal BoardStructure observations reproduce the frozen V1 measurement
contract.

It may not claim:

- archive completeness beyond the original manifest;
- that chunk rows define temporal history;
- that games, positions, decisions, transitions, players, or pairs are
  independent samples;
- effective sample size or statistical sufficiency;
- style, preference, strategy, intent, psychology, skill, weakness, quality,
  or causality;
- predictive value, matchup probabilities, calibration, or model fitness;
- opening labels or opening frequencies;
- operational/live evidence availability;
- transfer to another time control, platform, event format, or identity
  authority; or
- holdout evaluation or scoring authorization.

The artifact projects no game outcome or postgame rating value and performs no
network request, engine invocation, persisted-engine read, database write,
coefficient fit, probability computation, matchup score, or holdout access.

## Quarantine and readiness stop gates

The bound source-universe planner still refuses any nonzero quarantine count.
This consumer does not relax or reinterpret that policy. A real expanded
manifest containing standard-subset bundles with quarantine evidence remains
ineligible until a separately reviewed source-universe policy represents that
evidence without silent loss.

Passing this consumer does not authorize model fitting or scoring. It only
removes the 400-game full-manifest execution bottleneck for source universes
that already satisfy the planner contract.

## Dry-run and publication semantics

The module has no CLI, writer, output-directory argument, or publication
receipt. Build, render, and validate operate in memory and leave source SQLite
and evidence files unchanged. Any later file publication requires a separate
explicit writer, canonical file receipt, collision policy, and dry-run mode.
