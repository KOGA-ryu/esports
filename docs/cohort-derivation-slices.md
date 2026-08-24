# One-player cohort derivation slices

`chess-cohort-derivation-slice-plan-v2` is the permission boundary between the
read-only cohort analysis work plan and deterministic move-vocabulary/opening
classification writes. It selects a bounded prefix of whole persisted runs
from at most one player unit that the existing `CohortAnalysisWorkPolicy` has
already ranked. It does not select new games, change the master ranking, or
authorize Stockfish.

## Exact unit and policy

`CohortDerivationSlicePolicy` contains an optional exact canonical Chess.com
username, exact run/game/position caps, and a canonical byte bound. With no
username, the slice selects rank 1 from the master plan. An exact username is
accepted only when it is currently one of the master plan's
`selected-derivation` units; the command cannot reach into deferred work or
create an ad hoc unit.

The default selects at most four whole runs, 200 games, and 20,000 positions.
Required runs are ordered by `(bundle_id, requested_game_offset, run_id)`, and
selection stops before the first run that would exceed any cap. It never skips
an earlier run to pack a later smaller one. If the first whole run cannot fit,
planning fails with the exact game/position size rather than silently exceeding
policy or splitting lineage. Operators may explicitly choose different caps;
those choices are fields in the content-addressed policy, not unaudited
execution flags.

The selected unit retains the exact player-work ID, performance run IDs,
source-game IDs, positions, transitions, and remaining run/game counts. The
executor sends all and only those whole persisted runs to the existing
`run_analysis_pipeline` boundary. Whole-run execution is intentional: it
preserves the performance-to-move-to-classification lineage and lets existing
rows be replayed idempotently.

Before derivation, the pipeline reads both current-policy evidence root tables
in one bounded, read-only SQLite snapshot. A covered root is a scheduling
selector only; the executor's final typed work-plan replay remains the complete
source-validation boundary. The pipeline constructs one baseline object per
game/layer for scheduling and clock choice; the private run verifier
independently re-derives the expected objects from a complete source replay.
Full source replay is therefore bounded by selected run and layer rather than
repeated for every game. Covered layers do not request a clock or rewrite rows,
but still pass through the established idempotent store validation so a root
selector cannot hide damaged provenance or child facts. A missing layer
retains its real availability timestamp and the existing per-game
transaction-owning writer. If any layer fails, the executor reports a bounded
list of exact run/game/layer identities plus the bounded exception type and
message before it attempts the final replay; recovery is a separate fresh
invocation, never an automatic retry.

Selection and execution use no result, W/D/L count, feature value, engine
score, future label, real-person identity inference, or holdout membership.
The rank was already frozen by the outcome-blind master work policy.

## Dry run and explicit authority

The public executor is dry-run by default:

```python
from probability_lab.cohort_derivation_slice import (
    CohortDerivationPermissions,
    build_cohort_derivation_slice_plan,
    execute_cohort_derivation_slice,
)

slice_plan = build_cohort_derivation_slice_plan(current_work_plan)
unchanged_work_plan = execute_cohort_derivation_slice(slice_plan)

current_work_plan = execute_cohort_derivation_slice(
    slice_plan,
    permissions=CohortDerivationPermissions(allow_derived_writes=True),
)
```

The write permission allows append-only move/classification evidence in the
one selected analysis clone. It does not permit origin-store writes, clone
creation, engine execution, network access, source acquisition, output
publication, fitting, scoring, or holdout use.

Before execution, the boundary replays the complete retained source/work-plan
chain and snapshots all origin stores and the entire private analysis
workspace. After execution it requires:

- exact origin fingerprints and sidecar absence;
- no change to the manifest, another player's clone, or any retained evidence
  blob;
- the target clone to keep the same direct inode, owner, and mode;
- the pipeline result to cover exactly the selected runs and games; and
- a fresh typed replay showing every target run as `validated-derived`.

The returned object is only the freshly replayed current
`CohortAnalysisWorkPlan`. Selected runs must become `validated-derived`; every
unselected run must remain exact, so a bounded slice need not finish the whole
player. There is deliberately no public `created`/`reused` writer receipt or
durable historical execution DTO. If a layer makes partial progress or any
postcondition fails, the call raises and the operator must discard the stale
slice and rebuild the current master work plan. Existing append-only rows make
that recovery idempotent.

## CLI

Plan the current rank-1 unit without writes:

```sh
python -m probability_lab derive-chess-cohort-analysis-slice \
  --manifest /ABS/base-analysis-manifest.json \
  --binding-policy /ABS/exact-source-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy \
  --max-runs 4 \
  --max-games 200 \
  --max-positions 20000
```

Select another unit already admitted by the master policy:

```sh
python -m probability_lab derive-chess-cohort-analysis-slice \
  --manifest /ABS/base-analysis-manifest.json \
  --binding-policy /ABS/exact-source-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy \
  --username exact-canonical-handle
```

Only an explicit `--allow-derived-writes` adds write authority. The command
then prints the newly replayed current work plan, not an assertion about which
historical writer branch occurred. Dry-run output reports zero requested
writes. Local store paths remain private and are excluded from plan identity.

This slice is a workflow optimization, not a scientific-readiness claim.
Player-game entries remain dependent, raw game count is not effective sample
size, and completing deterministic derivation does not unlock candidate rows,
model fitting, calibration, probabilities, matchup scoring, or holdout access.

## Same-call replay reuse

The frozen-input dry runner reuses an exact performance-source replay only
inside its own lexical call stack. Each cache key includes the complete frozen
month lineage: player, bundle, acquisition IDs, content hashes, retrieval
clocks, and admitted count. Every source store is bound through direct-file
metadata and sidecar checks before access, on cache hits, and at scope release.
The binding covers the SQLite file and the exact retained raw JSON and PGN
members. A changed inode, metadata generation, raw member, or SQLite sidecar
fails the operation closed.

One complete inventory replay now returns a private lineage receipt alongside
the validated performance bundle. Cohort routing compares that receipt to the
manifest, avoiding a second identical inventory reconstruction without
dropping the hash, acquisition, retrieval-time, or count checks. The private
orchestrator may likewise consume a single-use witness for a binding plan that
it just rebuilt; absence or mismatch falls back to the complete public replay.

Inside one public persisted-run reader call, v2 runs sharing the same complete
source lineage reuse one full source reconstruction. The cache is keyed by
player, bundle, both acquisition IDs, parser versions, and trust contract; it
rechecks the SQLite/raw generation on every hit and before return. Caller order
is unchanged. Separately, the legacy `CohortPlan` compatibility API is now
projected from the already complete routed plan, so it no longer performs one
source replay merely to choose a planner and a second replay to materialize the
same source.

This is not a persistent cache or a new evidence claim. Public DTO validation,
rendering, IDs, and callers outside the frozen-input orchestration remain
uncached and source-replayed. Reuse ends when the call returns or raises, and
no local path or store generation enters canonical plan identity.
