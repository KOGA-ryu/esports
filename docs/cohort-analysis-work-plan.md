# Derivation-first cohort analysis work plan

`chess-cohort-analysis-work-plan-v2` is the read-only control-plane boundary
between the current expanded analysis copies and any separately authorized
execution. It answers one operational question: which already-persisted runs
should receive deterministic move/opening derivation before another expensive
Stockfish slice is considered?

It does not execute that work. The module contains no engine, derivation, or
writer entry point.

## Exact stage partition

The planner starts from a freshly rebuilt, dry
`CohortPerformanceProductionSliceResult`. That outer receipt authenticates the
frozen source contract and current analysis-clone performance plan. The planner
then reads the analysis copies, not the acquisition origins, because only the
copies contain in-progress performance and derived rows.

For every canonical Chess.com username, exact selected games are conserved as:

```text
selected = performance-pending + performance-complete
performance-complete = validated-derived
                     + whole-runs-needing-derivation
                     + provenance-deferred
```

The derivation execution unit is a whole persisted run. If one game in a run is
missing move or classification rows, the plan retains every game in that run as
the idempotent work unit. This matches `run_analysis_pipeline`, avoids inventing
a partial-run executor, and keeps actual missing-row categories separate from
the larger work unit.

Each retained run audit also carries its source bundle, source-bound requested
game offset, requested maximum, exact game count, position count, and
transition count. Those facts are obtained during the same typed persisted-run
replay already needed to authenticate derivation coverage. The later slice
planner therefore does not perform a redundant second full position replay
merely to size work.

Fully row-present runs are not accepted by row count. They must pass the
existing descriptive typed replay across persisted performance, move evidence,
classification evidence, the frozen move vocabulary, opening corpus, and exact
game lineage. Ambiguous/repeated performance provenance is a typed blocker; it
is never mislabeled as missing derived work.

## Policy and ranking

`CohortAnalysisWorkPolicy` is content-addressed. V1 freezes:

- at most four derivation player units;
- at most 1,000 games in one player unit;
- at most 16 existing pending engine windows; and
- an 8 MiB canonical plan bound.

Eligible player units are ranked by:

```text
(whole-run derivation game count, canonical Chess.com username)
```

The policy is an API object, not a group of hidden CLI flags. Oversized units
and units beyond the cap remain in the audit with exact reason codes.

Outcomes, W/D/L counts, engine scores, move labels, feature values, future
labels, and holdout membership are not inputs to ranking or stopping. The
planner needs only source-game IDs, persisted-run lineage, row coverage, and
the frozen evidence-policy IDs. Chess.com handles remain source identities;
the planner does not infer real-person or FIDE identity.

## Engine queue and claim boundary

The existing performance slice contributes exact pending window IDs, game IDs,
and position upper bounds. While any deterministic derivation backlog exists,
these windows are labeled `queued-after-deterministic-derivation`. This is a
workflow recommendation, not an engine grant. If derivation is complete, a
window may become `ready-for-separate-engine-authorization`; the plan still
cannot start it.

Coverage reports current observed state separately from
`conditional_after_selected_derivation`. The latter is explicitly conditional
on every selected run persisting without error and passing a fresh complete
typed replay. It is not observed evidence, expected model gain, effective
sample size, or proof of independence. Player-game entries and unique stable
source games remain separate so reciprocal lineages are not silently collapsed.

Public plan IDs, mappings, and canonical rendering validate the retained
production result, replay current clone state, and compare the complete rebuilt
content. Local origin/clone paths are private and excluded from the public
mapping and portable plan identity. `object.__new__`, `dataclasses.replace`, a
stale derived state, or a forged nested work unit cannot emit a validated claim.

## API and CLI

```python
from probability_lab.cohort_analysis_work_plan import (
    build_cohort_analysis_work_plan,
    render_cohort_analysis_work_plan_bytes,
)

plan = build_cohort_analysis_work_plan(dry_production_result)
canonical_bytes = render_cohort_analysis_work_plan_bytes(plan)
```

The thin command rebuilds the frozen source boundary and existing clone state
once, then prints the canonical plan mapping:

```sh
python -m probability_lab plan-chess-cohort-analysis-work \
  --manifest /ABS/base-analysis-manifest.json \
  --binding-policy /ABS/exact-source-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy
```

There is no `--write`, `--run-engine`, or derivation permission. Feed one
selected unit to the separately permissioned
`derive-chess-cohort-analysis-slice` boundary, or an exact queued window ID to
the cohort performance runner. After any execution, this plan is stale and
must be rebuilt. See
[`cohort-derivation-slices.md`](cohort-derivation-slices.md).

No candidate inventory, feature row, coefficient, calibration artifact,
probability, matchup score, source acquisition, or holdout result is created.
