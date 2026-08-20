# Retrospective candidate partition and dyadic dependence audit

`candidate_partition` freezes an outcome-blind chronological membership
receipt over a fully replayed `GameCandidateInventory`, then reports its
player/pair/day dependence structure. It stops before row construction,
fitting, calibration, probability estimation, scoring, or holdout evaluation.

## Decision versus provenance artifact

`CandidatePartitionDecision` uses namespace
`chess-candidate-partition-decision-v1`. It binds only the source-neutral
chronology choices and the assigned stable `source_game_id` memberships. It
does **not** contain results, entry/fact IDs, acquisition lineages, inventory
IDs, feature values, or dependence counts. Consequently, a result permutation
that preserves the neutral game universe and chronology must preserve the
decision ID and membership order.

The separate source-bound `CandidatePartitionPlanningArtifact` uses namespace
`chess-candidate-partition-planning-artifact-v1`. It combines the complete
partition receipt, dependence audit, and neutral decision. Its artifact ID is
allowed to change when full provenance changes. The decision is never used to
claim source provenance; the artifact is never described as outcome-blind
solely because it retains a neutral decision.

The combined artifact is the only publication unit. It has a single combined
byte bound; independently valid partition and audit documents cannot bypass
that bound by becoming one oversize artifact.

## Honest retrospective status

The current corpus has already been observed. Its receipt is therefore
explicitly retrospective:

- `partition_status="retrospective_seen_outcomes"`;
- `untouched_holdout_proven=false`;
- `outcomes_used_for_membership=false`;
- `fit_unlock=false`.

The receipt can bind a reproducible retrospective chronology split, but cannot
turn prior inspection into a prospectively sealed untouched holdout. A genuine
future holdout needs a membership commitment that predates outcome inspection.

## Chronology policy

`CandidatePartitionPolicy` has content-addressed namespace
`chess-candidate-partition-policy-v1`. It binds one replayed source inventory,
the half-open development interval `[development_start, development_end)`, the
half-open holdout interval `[holdout_start, holdout_end)`, a nonnegative
embargo, rules/control scopes, and strict work/byte bounds.

The policy's intended estimand is
`future-games-observed-player-universe-v1`. It is not an unseen-player or
unseen-pair generalization claim.

Membership uses `event_start_utc` only:

- a development game must start in the development interval and have its
  retrospective label available strictly before `development_end`;
- a game in `[development_end, holdout_start)` is embargo/gap membership;
- a holdout game starts in the holdout interval;
- boundary equality follows the half-open intervals, so equality at a window
  end belongs to the later interval or gap;
- future/same-time information is never described as pregame evidence.

Ratings, result/W/D/L, feature values, engine values, and post-selection
audits do not determine membership. Non-eligible, out-of-rule, out-of-control,
outside-window, and late-label games remain in the typed exclusion audit.

## Partition receipt

`RetrospectiveCandidatePartitionReceipt` uses namespace
`chess-retrospective-candidate-partition-receipt-v1`. It retains canonical,
disjoint development, embargo, holdout, and exclusion memberships sorted by
`(event_start_utc, source_game_id)`. Each member binds the stable game, entry,
source-game-fact, canonical analysis lineage, all acquisition lineages,
participants, pair, control, and relevant clocks.

Its public ID, mapping, rendering, and byte validation completely replay the
retained inventory and policy. A format-valid replacement or `object.__new__`
object cannot make a public partition claim merely by carrying plausible IDs.

## Dyadic dependence policy and audit

`ChessDyadicDependencePolicy` uses namespace
`chess-dyadic-dependence-policy-v1`. It binds the partition receipt and
freezes the observed-player-universe estimand, actor membership
`(white_player_id, black_player_id)`, unordered player dyad, UTC event-day
audit block, member scope, actor/pair/day minimums, and player/pair exposure
share caps.

It names a candidate future uncertainty family,
`dyadic-cluster-robust-loss-difference-v1`, but does not execute it. Chess
games share players and pairs, so raw games are not treated as independent.

`CandidateDependenceAuditReceipt` has namespace
`chess-candidate-dependence-audit-v1` and recomputes from the selected
membership:

- game, player, unordered-pair, UTC-day, and normalized-control counts;
- player and pair exposure concentration, including largest player game share
  and largest player exposure share;
- exact rational HHI numerators/denominators;
- threshold blockers and operational-evidence availability.

It always reports:

```text
effective_sample_size_status = "not_estimated"
effective_sample_size_reason = "statistic-and-dependence-estimator-not-executed"
raw_n_is_effective_n = false
independence_claim = false
power_claim = false
fit_unlock = false
```

No scalar effective sample size, power, independence, or significance claim is
available at this planning boundary. Those require a later frozen statistic,
fitted procedure, and validated graph-aware dependence method.

## API sketch

```python
from probability_lab.candidate_partition import (
    CandidatePartitionPolicy,
    ChessDyadicDependencePolicy,
    build_retrospective_candidate_partition,
    build_candidate_dependence_audit,
)

partition = build_retrospective_candidate_partition(
    CandidatePartitionPolicy(
        source_inventory=inventory,
        development_start_utc=development_start,
        development_end_utc=development_end,
        holdout_start_utc=holdout_start,
        holdout_end_utc=holdout_end,
    )
)
audit = build_candidate_dependence_audit(
    ChessDyadicDependencePolicy(partition=partition)
)
```

Canonical renderers and byte validators are available for the partition and
dependence audit. They validate exact bytes against a full source replay; an
arbitrary file or digest is only a file fact, never evidence that it represents
the replayed receipt.

`render_candidate_partition_planning_artifact_bytes` and
`validate_candidate_partition_planning_artifact_bytes` provide the equivalent
combined-artifact boundary. `write_candidate_partition_planning_artifact`
creates a direct mode-0600 file using parent-pinned component traversal,
no-follow descriptors, private staging, hard-link publication, fsync, exact
reuse, and post-write pathname/inode revalidation. A conflict is rejected; no
existing bytes are overwritten.

The immediate writer result is private. Public cohort results expose only a
bytes-only file receipt with `status="not-requested"` or
`status="verified-present"`; neither says whether a historic writer invocation
created or reused the file. `verified-present` additionally rechecks direct
mode-0600 bytes and then binds them to the replayed combined artifact.

## Source-free cohort spec

`CohortCandidatePartitionSpec` now has a content-addressed,
source-free `cohort-candidate-partition-spec-v1` representation. Its canonical
JSON parser and direct-file loader require an absolute canonical mode-0600
file, reject symlinks, parent rebinding, duplicate keys, non-finite values,
oversized/deep input, noncanonical timestamps, and mismatched IDs. The spec
contains policy choices only: it has no manifest ID, store path, inventory ID,
result, or game evidence.

`build_cohort_candidate_partition_from_file` accepts exactly one of an
in-memory `spec` or a direct `spec_path`. The wrapper still rebuilds the
candidate inventory from the manifest. A write is explicit and publishes only
the combined planning artifact; dry run plans the exact path and writes
nothing.

## CLI

The thin CLI requires a reviewed source-free spec and absolute paths:

```sh
python -m probability_lab audit-chess-candidate-partition \
  --manifest /absolute/path/to/analysis-manifest.json \
  --spec /absolute/path/to/partition-spec.json
```

It remains dry-run by default. `--write` may create or exactly reuse only the
canonical combined planning artifact; it never constructs rows, fits, scores,
or consumes the retrospective partition.

## Non-goals

This module does not acquire Chess.com data, mutate a database, invoke an
engine, bind a live source intent, construct development or holdout rows, fit
coefficients, inspect outcomes to select a split, or consume a holdout. It is a
read-only policy and structural-audit boundary only.
