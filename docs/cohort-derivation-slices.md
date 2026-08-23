# One-player cohort derivation slices

`chess-cohort-derivation-slice-plan-v1` is the permission boundary between the
read-only cohort analysis work plan and deterministic move-vocabulary/opening
classification writes. It selects at most one player unit that the existing
`CohortAnalysisWorkPolicy` has already ranked. It does not select new games,
change the master ranking, or authorize Stockfish.

## Exact unit and policy

`CohortDerivationSlicePolicy` contains only an optional exact canonical
Chess.com username and a canonical byte bound. With no username, the slice
selects rank 1 from the master plan. An exact username is accepted only when it
is currently one of the master plan's `selected-derivation` units; the command
cannot reach into deferred work or create an ad hoc unit.

The selected unit retains the exact player-work ID, performance run IDs, and
source-game IDs. The executor sends all and only those whole persisted runs to
the existing `run_analysis_pipeline` boundary. Whole-run execution is
intentional: it preserves the performance-to-move-to-classification lineage
and lets existing rows be replayed idempotently.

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
`CohortAnalysisWorkPlan`. There is deliberately no public `created`/`reused`
writer receipt or durable historical execution DTO. If a layer makes partial
progress or any postcondition fails, the call raises and the operator must
discard the stale slice and rebuild the current master work plan. Existing
append-only rows make that recovery idempotent.

## CLI

Plan the current rank-1 unit without writes:

```sh
python -m probability_lab derive-chess-cohort-analysis-slice \
  --manifest /ABS/base-analysis-manifest.json \
  --binding-policy /ABS/exact-source-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy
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
