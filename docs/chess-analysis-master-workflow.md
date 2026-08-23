# Chess analysis master workflow

This document defines the stage-gated workflow for the frozen-corpus chess
analysis project. It coordinates agents, source replay, planning artifacts,
tests, reviews, real acceptance, and optional publication. It does not
authorize acquisition, engine analysis, training-row construction, fitting,
calibration, scoring, or holdout consumption.

## Design goals

The workflow must make four properties simultaneously true:

1. every scientific or publication claim is backed by a complete retained
   source replay; external manifest/store-origin authentication is claimed
   only when a separate authenticated receipt proves it;
2. outcome-blind decisions never receive outcome or feature-label inputs;
3. expensive source replay and canonical serialization are not repeated when
   a single private call-stack witness can safely prove the same fact; and
4. agents do not duplicate full suites, real corpus runs, or ownership of the
   same files.

The workflow is a directed gate sequence:

```text
scope and authority
        |
        v
source and policy preflight
        |
        v
disjoint core implementation
        |
        v
focused adversarial proof
        |
        v
independent read-only review
        |
        v
one integration suite
        |
        v
one master real dry session
        |
        +------------------------+
        |                        |
        v                        v
expansion -> source binding   partition -> dependence
        |                        |
        +------------+-----------+
                     v
          optional selected-artifact write
                     |
                     v
        separate future acquisition/model gates
```

## P0: scope and authority

One lead owns the milestone contract. Before work begins it records:

- exact checkout, branch, starting revision, and dirty-worktree policy;
- source manifest and frozen store paths;
- authorized outputs and whether publication is permitted;
- explicit no-goals, including network, engine, source writes, fitting,
  scoring, and holdout consumption;
- module, test, CLI, and documentation ownership; and
- a current warning-fatal full-suite baseline, or an explicit record that the
  baseline is unknown; and
- the conditions that require user or planner direction.

No agent may broaden authority because a downstream API happens to support a
write, acquisition, or model operation.

## P1: source and policy preflight

The lead performs this once before an expensive real session:

- load the manifest through its strict public loader;
- record each SQLite store's SHA-256, size, inode, mtime, and mode;
- assert that WAL, SHM, and journal sidecars are absent;
- assert that no competing workflow process is active;
- load scientific policies/specifications from direct, canonical mode-0600
  files; and
- reject duplicate keys, non-finite values, huge integers, excess depth,
  excess collection work, ambiguous bundle selection, and noncanonical bytes
  before source replay.

Synthetic and focused tests do not need to hash the real stores. A real
acceptance or publication run always requires before-and-after fingerprints.

## P2: implementation ownership

Parallel work is allowed only for disjoint modules. Use these roles:

- **core owner**: implements one typed scientific contract and focused tests;
- **publication owner**: owns one writer/receipt boundary when writing is in
  scope;
- **integration owner**: owns shared CLI/wrapper wiring after public APIs are
  stable; and
- **lead**: owns shared inventory APIs, the full suite, and real acceptance.

Every owner sends an API/file checkpoint before editing. Two agents must not
edit the same core module, CLI, writer, or test file concurrently. Reviews
start only after the relevant patch is frozen.

## P3: focused adversarial proof

The owner runs only the focused modules affected by the patch. The proof set
must cover the relevant items below:

- deterministic input order and relocation privacy;
- outcome permutation invariance for outcome-blind decisions;
- exact chronology, color, normalized-control, and rating/history policy;
- bounds, duplicate keys, non-finite values, deep input, huge integers, and
  aggregate work limits;
- `dataclasses.replace`, `object.__new__`, fake path/manifest, and arbitrary
  file receipt forgery;
- source replay and canonical byte mismatch;
- dry-run zero writes and no network/engine invocation; and
- writer conflict, mode, symlink, parent rebind, staging poison, partial
  failure cleanup, same-inode mutation, and concurrent replacement when the
  writer changed.

Instrument root public emissions in tests. Each public mapping, ID, render,
mode, or result call may initiate exactly one complete replay. An unchecked
helper may be used only after that call's private validation witness exists;
it must never be a public claim boundary.

## P4: independent review

One read-only reviewer examines the frozen diff and the exact trust boundary.
The reviewer does not repeat the owner's entire focused suite. It runs only
targeted regressions needed to establish independence and reports either
`CLEAN` or a concrete prioritized blocker.

Review is mandatory after:

- a scientific ranking, chronology, split, or outcome-blindness change;
- a public DTO, mapping, ID, renderer, or source-replay change;
- a loader, writer, receipt, path-binding, or cleanup change;
- any P1 repair; and
- the final coherent milestone.

## P5: integration gate

Before implementation, the lead records one current warning-fatal full-suite
baseline or marks the baseline unknown. After focused proof and review are
clean, the lead runs:

1. `git diff --check` and syntax/import checks;
2. the complete repository suite with `ResourceWarning` fatal; and
3. no other full suite in parallel.

Run the full suite once per coherent cross-module increment. Run it again only
after a code fix, especially a P1 repair. Documentation-only corrections do
not require another full suite.

## P6: master real dry session

The target orchestration boundary is one master session over one frozen,
retained-source inventory replay:

```text
manifest + stores + policies
             |
             v
  private validated inventory witness
             |
      +------+------+
      |             |
      v             v
 expansion       partition
      |             |
      v             v
 source binding  dependence audit
      +------+------+
             v
      master acceptance result
```

The witness is lexical, private, non-serializable, and bound to object identity
and freshly rebuilt canonical bytes. It may carry canonical bytes, digests,
and proven IDs upward within this single call stack. It must not be stored on a
DTO, written to disk, placed in a global cache, accepted from a caller, or
reused by a later public call.

Until that master orchestrator and witness API exist, standalone wrappers may
replay independently. Do not claim the one-replay performance property for
the current standalone CLI commands.

The master dry result records:

- inventory, expansion, binding, partition, and dependence IDs;
- counts and blocker receipts;
- outcome-blind decision identities separately from outcome-sensitive source
  artifact identities;
- network, engine, acquisition, automation, database-write, fitting, scoring,
  and holdout-consumption counters; and
- source fingerprints and sidecar state before and after.

No artifact is written by default.

## P7: optional publication

Publication occurs only after the dry result has the expected IDs and the
scope explicitly authorizes one selected artifact.

The writer must use a canonical absolute path, no-follow parent traversal,
mode 0600, bounded canonical bytes, exclusive staging, file and directory
fsync, no overwrite, exact reuse, and owner-inode-only cleanup. After semantic
validation it performs a fresh direct reread, requires exact bytes and the
same initially verified inode, then immediately verifies complete
path/parent/mode/size/mtime/ctime binding. This permits benign metadata churn
during a long replay without accepting content or path replacement.

A standalone file receipt proves only current bytes and path presence. Only a
replayed result may bind those bytes to an inventory or plan. Public status is
`not-requested` or `verified-present`; `created` and `reused` remain private,
immediate writer outcomes.

After publication, perform one receipt validation and the source fingerprint
postcheck. Do not run a second full suite when no code changed. Exact-reuse
race behavior belongs in focused tests rather than a second expensive real
corpus replay.

## P8: source expansion and rebuild

Expansion ranking remains outcome-blind. Known reciprocal target games are
conditional overlap opportunities, not guaranteed archive yield or model
gain. A player-month becomes actionable only after one exact bundle is
explicitly selected. Historical fixed months never become `live_latest`.

Collection or cohort automation requires a separate authorization. After new
source evidence is frozen, restart at P1 and rebuild the inventory; never
append evidence directly to an accepted artifact.

## P9: immutable analysis workspace and bounded engine slices

Once expanded-source readiness reports one exact routable runtime manifest,
engine work still does not target the acquisition stores. The operator first
plans byte-exact, separate-inode analysis copies of each SQLite store and its
selected content-addressed JSON/PGN evidence. Dry-run clone planning writes
nothing. Explicit clone materialization requires a pre-existing private
mode-0700 root and may create or exactly reuse only mode-0600 copies plus the
analysis manifest.

Performance execution is then divided into canonical bounded slices. The
default slice contains one pending routed window, ordered by player, month,
bundle, offset, and window ID. A second explicit permission is required to
start the frozen engine and append that slice to the analysis copies. Each
window commits atomically; after failure or success, rebuild the plan from the
current stores rather than editing pending counts in place. Record origin
fingerprints and sidecar absence before and after every real slice.

The slice result may prove a persisted pending-set delta, but it does not prove
whole-cohort completion, derived move/classification completion, model
readiness, or effective sample size. See
[`cohort-performance-slices.md`](cohort-performance-slices.md).

## P9b: derivation-first master work planning

After each bounded performance slice, rebuild the read-only
`chess-cohort-analysis-work-plan-v2` boundary. It audits the analysis copies,
conserves every selected player-game entry across performance-pending,
validated-derived, whole-run derivation, and provenance-deferred states, then
ranks the cheap deterministic derivation units before any further engine
window. Ranking uses only exact coverage and lineage; outcomes and feature
values are not available to the rank key.

The default policy selects at most four player units of at most 1,000 games,
ordered by work-game count and canonical username. Existing engine windows are
retained but queued until deterministic backlog is clear. The plan does not
execute either lane. Feed exact run IDs or window IDs into their existing,
separately permissioned commands, then discard the stale plan and replay this
gate. See [`cohort-analysis-work-plan.md`](cohort-analysis-work-plan.md).

## P9c: bounded whole-run deterministic derivation slices

Execute a content-addressed prefix of whole persisted runs from at most one
already-selected derivation player unit through
`chess-cohort-derivation-slice-plan-v2`. The default is at most four runs, 200
games, and 20,000 positions. Dry run is the default; a separate
`allow_derived_writes` permission is required to append move-vocabulary and
opening-classification evidence to that player's analysis clone. The executor
rechecks every origin and workspace binding, forbids changes outside the target
clone, proves selected runs became validated while unselected runs stayed
exact, and returns only a freshly replayed current master work plan.

The slice cannot start Stockfish, acquire sources, publish an output artifact,
or unlock model work. A partial layer result may have made valid append-only
progress, but it emits no durable success receipt: discard the stale slice and
replay P9b before another attempt. See
[`cohort-derivation-slices.md`](cohort-derivation-slices.md).

## P10: partition, dependence, and model lock

Before training rows can exist, freeze content-addressed development,
embargo, holdout, estimand, and dependence policies. Retrospectively observed
outcomes cannot be relabeled as an untouched or sealed holdout. Raw candidate
count is not effective sample size, and ESS remains `not_estimated` until a
frozen estimator or resampling policy is executed.

Model fitting, calibration, matchup scoring, and holdout consumption remain a
separate future milestone. No earlier planning artifact unlocks them.

## Stop conditions and recovery

Abort without publication when any of these occurs:

- source hash/stat drift or a SQLite sidecar appears;
- policy or source correction selection is ambiguous;
- expected inventory/funnel/decision IDs change without an explained input
  change;
- a network, engine, acquisition, or unauthorized child process appears;
- a public forgery, byte replay, receipt, or path-binding test fails;
- the independent review reports a blocker;
- the warning-fatal full suite fails; or
- an explicitly frozen release performance budget is exceeded.

On writer failure, preserve conflicting or externally owned files and remove
only the writer-owned staging or published inode. Diagnose before rerunning.
After a replay/wrapper/writer P1 repair, repeat focused proof, independent
review, full suite, and one real acceptance run.

## Work and performance budgets

The provisional current-host non-regression budget is 20 minutes wall time and
700 MiB peak RSS for one frozen source-binding publication run. It is an
operational guardrail, not a scientific threshold. Freeze any replacement
budget explicitly before using it as a release gate.

The optimization targets are:

- one manifest/store rebuild per master dry session;
- one complete replay per root public emission;
- one canonical inventory encoding per private replay witness;
- one owner-focused suite plus one narrow independent review;
- one full warning-fatal suite per coherent increment; and
- one real dry acceptance, followed by at most one authorized publication.

Reject optimizations that cache trust across calls or processes, expose an
unchecked mapper publicly, treat digest/size or a file receipt as semantic
provenance, weaken source fingerprints, use outcomes in expansion priority,
or call retrospectively seen data an untouched holdout.

## Required handoff receipt

The lead's final handoff reports:

- exact changed files and owned boundaries;
- focused and full test commands/counts/timing;
- independent review result;
- real plan/artifact/result IDs and blocker counts;
- writer path, mode, byte count, digest, and receipt status when written;
- source fingerprints and sidecar state before and after;
- observed wall time and peak RSS;
- performed and forbidden actions; and
- remaining performance and scientific blockers.
