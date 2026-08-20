# Cohort performance routing

`probability_lab.cohort_performance_routing` is the additive boundary between a
frozen cohort manifest and the two persisted performance-run contracts. It does
not change `CohortManifest`, `CohortPlan`, or any legacy v1 identity.

The policy is deliberately a closed, content-addressed table:

| Source replay strategy | Persistence route | Run namespace |
| --- | --- | --- |
| `legacy-full-month-v1` | `legacy-performance-persistence-v1` | `performance-analysis-run-v1` |
| `standard-subset-quarantine-v1` | `source-replayed-performance-persistence-v2` | `performance-analysis-run-v2` |

The frozen policy ID is
`chess-cohort-performance-routing-policy-v1:b1fb28e8d593b77b336e576bfb94800a87c952f9c3d7450edd3871d3fff6ceac`.
The old registry field `performance_persistence_supported=false` on a standard
subset describes the legacy writer only. It does not override this additive v2
route.

## Planning

`build_cohort_performance_plan` performs no engine work and no write. For every
manifest source it:

1. selects the exact bundle, JSON acquisition, and PGN acquisition named by
   the manifest;
2. compares content hashes, retrieval clocks, and admitted game count with the
   trusted inventory;
3. replays the registered source adapter and its retained source evidence;
4. resolves exactly one route from the frozen table;
5. packs bounded engine windows without changing source chronology;
6. calls only that route's read-only batch planner; and
7. retains exact selected, pending, excluded, and quarantined coverage.

Corrections are never selected by recency. A format-valid but unavailable
bundle ID fails; an exact selected correction is the only one considered.
Store paths are retained privately for orchestration and omitted from the
public routing artifact.

The plan exposes two identities:

- `plan_id` binds the manifest, routing policy, source receipts, exclusions,
  and stable window selections. It does not change merely because a window
  finishes.
- `artifact_id` additionally binds the current exact pending game IDs. It is a
  read-only status snapshot and changes on successful resume.

Every public plan ID, mapping, and render performs a fresh complete source
replay and exact DTO comparison. Raw nested DTOs are structural only. The plan
claims a typed manifest and retained-store replay, not authentication of a
particular frozen manifest file.

```python
from pathlib import Path

from probability_lab.cohort import load_cohort_manifest
from probability_lab.cohort_performance_routing import (
    build_cohort_performance_plan,
    render_cohort_performance_plan_bytes,
)

manifest = load_cohort_manifest(Path("/ABS/analysis-manifest.json"))
plan = build_cohort_performance_plan(manifest)
raw = render_cohort_performance_plan_bytes(plan)
```

## Explicit execution

`execute_cohort_performance` reopens the direct mode-0600 frozen manifest on
every public result emission. Its default permission is false:

```python
result = execute_cohort_performance(
    manifest,
    frozen_manifest_path=Path("/ABS/analysis-manifest.json"),
)
assert result.mode == "dry-run-read-only"
```

Dry run starts no engine, calls no writer, and creates no file. Explicit
`CohortPerformanceExecutionPermissions(allow_engine_writes=True)` opens the
pinned engine only when a routed window is pending. Each writer independently
replays its source immediately before persistence:

- the v1 route calls `run_performance_batch` with exact JSON, bundle, and PGN
  selectors;
- the v2 route calls `run_performance_source_batch` with the exact bundle and
  frozen v2 persistence policy.

The final plan is rebuilt after all writer returns and must have zero pending
games. A second explicit call is a no-op and does not reopen the engine.
Public execution output replays every returned persisted run and binds it to the
exact routed window. It reports only the proved current state
(`persisted-runs-replayed-and-verified` or `no-pending-state-verified`); it does
not make a durable claim that a freely constructible result object invoked the
engine or created a row in a particular historical call.

## Cohort automation integration

`build_cohort_plan`, `inspect_cohort_status`, `execute_cohort`, profile evidence,
and `automate-chess-cohort` now enter this router whenever a frozen manifest
contains a standard-subset source. The router's deterministic compatibility
view preserves the established `CohortPlan` contract while the retained typed
routing plan fixes the exact persistence namespace for every source and window.

The integrated execution result replays the current typed manifest, retained
stores, routed runs, and cohort status before it can emit a public mapping. Its
`performance_routing` receipt therefore claims current source and status replay
only. It explicitly does not claim that a freely constructible result proves a
historical engine invocation or database write. An all-legacy manifest stays on
the original cohort path and does not add a routing field to its public result.

After routed performance completes, the existing move, opening, descriptive,
profile, and dual-perspective candidate-inventory phases consume the exact v1
or v2 run namespace selected for each bundle. A synthetic end-to-end regression
proves the standard-subset route reaches all of those boundaries without using
network collection or a real engine process.

## Claim boundary

This module does not acquire Chess.com data, select a correction, create
training rows, consume a holdout, fit coefficients, calibrate, or score a
matchup. Automation can invoke the routed writer only under its existing
explicit engine-write permission. Mixed v1/v2 persisted evidence remains
usable downstream without changing legacy v1 identities.
