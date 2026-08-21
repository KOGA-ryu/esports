# Immutable analysis stores and bounded performance slices

`probability_lab.cohort_performance_slices` is the execution-preparation
boundary after an expanded cohort has passed read-only analysis readiness. It
keeps acquisition stores immutable by making byte-exact, separate-inode
analysis copies, then selects a small deterministic subset of pending Stockfish
windows. It does not acquire sources, derive move/opening evidence, fit a
model, score a matchup, or consume a holdout.

## Why there are two storage forms

SQLite is the right authority for append-only performance runs and their
position/transition/player-summary rows. The adjacent content-addressed JSON
and PGN evidence files remain the replay authority for each source bundle. The
small manifest, policy, plan, and result receipts use canonical JSON because
they are bounded control-plane contracts, not the high-volume analysis store.

An analysis workspace therefore contains:

- one direct mode-0600 SQLite copy per canonical player;
- separate-inode mode-0600 copies of only the exact JSON/PGN evidence members
  named by the frozen sources;
- a canonical direct mode-0600 `analysis-manifest.json`; and
- a private mode-0700 `reports` directory for later, separately authorized
  derivation work.

The clone root must already be an absolute, canonical, direct directory owned
by the current user with mode 0700. The source stores are opened read-only,
hashed with stable file/path metadata, and rejected if a WAL, SHM, or journal
sidecar exists. The content-addressed clone policy caps every file, the total
clone bytes, and the aggregate evidence-member count before publication. Clone
publication uses a random mode-0600 staging inode, full write and fsync, a
no-overwrite hard-link publish, exact-reuse verification, parent/path rebinding
checks, and owned-inode-only staging cleanup. A clone is a copied file, never a
hard link to its acquisition source.

Clone materialization is resumable. A crash can leave already verified exact
copies; the next call reuses them byte-for-byte and finishes the remaining
members. A conflicting destination is never overwritten. The clone result is
a creation-time byte receipt. It intentionally becomes stale once performance
rows are appended to an analysis copy.

## Canonical slice planning

`build_cohort_performance_slice_plan` replays the analysis manifest, compares
every selected raw source bundle with its origin, reconstructs current routed
performance status, and sorts pending windows by:

```text
(username, month, bundle_id, game_offset, window_id)
```

The default `CohortPerformanceSlicePolicy` selects exactly one pending window.
The hard policy cap is 16 windows per invocation; each routed window is already
bounded by the performance contract to at most 100 games and 5,000 positions.
Callers may freeze exact pending window IDs, but cannot name a completed,
future, missing, or duplicate window. Results retain the exact pending game IDs
and requested position upper bound.

Dry run is the default and neither opens the engine nor writes SQLite:

```python
from pathlib import Path

from probability_lab.cohort_performance_slices import (
    CohortPerformanceSlicePermissions,
    build_cohort_analysis_store_clone_plan,
    build_cohort_performance_slice_plan,
    execute_cohort_performance_slice,
    prepare_cohort_analysis_stores,
)

clone_root = Path("/ABS/private-analysis-copy")  # existing mode 0700
clone_plan = build_cohort_analysis_store_clone_plan(runtime_manifest, clone_root)
prepare_cohort_analysis_stores(clone_plan)  # no writes

# Separate explicit authority creates or exactly reuses the copies.
prepare_cohort_analysis_stores(clone_plan, write_output=True)

slice_plan = build_cohort_performance_slice_plan(
    clone_plan,
    clone_root / "analysis-manifest.json",
)
execute_cohort_performance_slice(slice_plan)  # no engine, no DB write

# A later operator-authorized call may execute only the selected window(s).
execute_cohort_performance_slice(
    slice_plan,
    permissions=CohortPerformanceSlicePermissions(allow_engine_writes=True),
)
```

Explicit execution reconstructs the frozen `StockfishConfig`, verifies that
the runtime engine reports the exact manifest contract, and invokes only the
selected routed windows. Each existing performance writer commits one complete
window in one SQLite transaction. If a later selected window fails, earlier
completed windows remain valid and a fresh plan deterministically exposes the
remaining work. Completed game/config pairs are skipped on retry.

A slice plan is a snapshot of pending state and becomes stale after successful
execution. The execution result instead replays each returned persisted run,
checks its source bundle, route, offset, engine config, exact game IDs, row
counts, exclusions, and chronology audit, then proves the exact pending-set
delta. It may truthfully report remaining work; it never claims whole-cohort
completion merely because one slice succeeded.

## Claim boundary

Public plan/result IDs and mappings replay retained sources and reject forged
or stale DTOs. The boundary proves local retained-source equivalence and
persisted performance state. It does not authenticate who produced an upstream
manifest unless a stronger wrapper retains that receipt. The implementation
contains no network or origin-store writer, but freely constructible DTOs do
not claim to attest all historical process activity.

The exported origin-snapshot API first replays the complete clone plan,
including every retained bundle and evidence member. The production runner
uses a private origin-only observation only after it has just rebuilt that
same authority, avoiding a redundant evidence-tree hash before and after the
bounded operation without weakening the public trust boundary.

No source collection, move/classification derivation, candidate-inventory
rebuild, training-row conversion, coefficient fitting, calibration, matchup
scoring, or holdout evaluation is part of this module. Those remain later,
separately permissioned gates.

## Production runner

`probability_lab.cohort_performance_production` is the permanent thin runner
for the expanded corpus. It is deliberately not a second persistence engine.
For each invocation it rebuilds the frozen base manifest plus exact binding
policy/private store bindings, replays expanded-source readiness, derives the
runtime manifest and clone plan, then authenticates the already materialized
`analysis-manifest.json` and clones before selecting work. Missing clones are a
failure, not an implicit clone-write request.

The CLI is dry-run by default:

```text
probability-lab run-chess-cohort-performance-slice \
  --manifest /ABS/base-manifest.json \
  --binding-policy /ABS/exact-binding-policy.json \
  --store-bindings /ABS/private-store-bindings.json \
  --clone-root /ABS/private-analysis-copy
```

It deterministically selects up to 16 pending windows by the established slice
order, or accepts repeated canonical `--window-id` values for an exact pending
set. `--allow-engine-writes` is a separate explicit permission; it is the only
flag that can allow Stockfish to append performance rows, and those writes are
delegated only to the analysis clones. The runner never materializes clones,
collects sources, makes network requests, derives evidence, publishes reports,
or fits/scores a model.

Immediately before and after every invocation it hashes all origin SQLite
stores and rejects a sidecar, canonical-path rebind, inode/owner/type/mode,
size, mtime/ctime, or byte-digest change. The compact public receipt exposes
only username/digest/byte-count so private paths and low-level filesystem
identity do not leak; the complete binding is retained and compared internally.
Its bounded selection summary exposes the canonical player/month/bundle,
offset, persistence route, game count, position cap, and exact window ID for
at most 16 selected windows. It omits local paths and the potentially much
larger pending-game-ID arrays; the window ID content-addresses the complete
slice-plan entry and can be passed back through repeated `--window-id` flags.

The runner deliberately invokes the public slice executor even immediately
after planning. A compact one-use lexical witness now avoids repeating the
entire source/clone replay while preserving the executor's final TOCTOU check:
it rechecks the plan identity plus direct generation metadata for the manifest,
every origin and clone, every evidence member, and SQLite sidecar absence.

The public production result reports the requested permission and the current
verified origin/analysis-clone state. It explicitly does not attest historical
absence of network execution, clone materialization, derived-evidence writes,
report publication, fitting, or scoring. Permissions are configuration, not a
side-effect receipt.

The CLI emits a private lexical mapping captured from the exact invocation it
just completed. That avoids immediately replaying the entire corpus a second
time solely to serialize stdout. The capture accepts no preconstructed result,
is identity-bound to the returned object, and is discarded when the call
returns. Public result IDs and `to_mapping()` remain fail-closed full replays;
there is no cross-call or filesystem-state cache.

The production runner also consumes a one-use lexical witness for the slice
plan it has just built. The witness binds the plan identity and direct metadata
generation of the manifest, every origin/clone store, and every retained raw
evidence member. An ordinary caller, a second execution, a replaced DTO, or any
intervening file change falls back to complete public replay. This removes the
immediate duplicate pre-engine replay without creating a reusable validation
cache or an alternate executor.

The frozen-input wrapper likewise composes the inventory, outcome-blind
expansion, and local exact-bundle binding from their same-call lexical replay
witnesses. Its normally constructed binding result still completes one full
public replay. A second one-use, identity-bound witness lets the immediately
following expanded-source derivation reuse that proof; missing, replaced,
reused, or poisoned witnesses fall back to the public binding validator. The
expanded contract's public mapping, renderer, IDs, and ordinary readiness
entry keep their complete source replay. In the frozen-input production call,
the just-derived contract can pass one more single-use identity witness into
readiness; the subsequent exact routing, clone-plan, origin, evidence-member,
and sidecar checks remain mandatory. A detached, reused, replaced, or poisoned
contract therefore falls back to full replay and cannot act as a persistent
cache.
