# Candidate-expansion exact source binding

`candidate_expansion_source_binding` is the read-only handoff from an
outcome-blind `CandidateExpansionPlan` to exact, already-frozen Chess.com
player-month bundles. It is a source-binding audit, not collection or cohort
automation.

## Claim boundary

The boundary can inspect an operator-supplied local SQLite store in read-only
mode. It never calls a network service, creates a source bundle, changes a
store, starts an engine, creates a manifest, constructs rows, fits a model, or
scores a matchup.

The plan does not guarantee that a requested player-month is available. A
known reciprocal-overlap target remains conditional until one exact local
bundle has been selected and later replayed. It does not prove a new game,
rating repair, history repair, operational eligibility, or model gain.

## Contracts

The public contracts are content addressed:

- `chess-candidate-expansion-source-binding-policy-v1` —
  `CandidateExpansionSourceBindingPolicy`;
- `chess-candidate-expansion-source-binding-plan-v1` —
  `CandidateExpansionSourceBindingPlan`;
- `chess-candidate-expansion-source-binding-artifact-v1` — the complete
  local-audit content identity;
- `chess-candidate-expansion-source-binding-result-v1` —
  `CandidateExpansionSourceBindingResult`.

The policy freezes the work and byte bounds and any
`ExactBundleSelection(player_id, month, bundle_id)`. A selection is always
explicit. In particular, a correction/revision ambiguity is never resolved by
bundle order, retrieval time, largest payload, or an incidental identifier.

As with the expansion planner, `plan_id` is the outcome-blind decision
identity while `artifact_id` binds complete source/replay content. A changed
outcome may change the latter's retained source receipt, but it must not change
the former's player-month decision identity.

Each selected expansion player-month creates exactly one binding unit. It
retains its expansion-unit identity, justifying stable game IDs and acquisition
lineages, known reciprocal targets, strictly-prior targets, discovered exact
bundle receipts, resolution status, and typed blockers.

The possible local-resolution statuses are:

- `store_unbound`
- `no_exact_local_bundle`
- `exact_bundle_available_unselected`
- `multiple_exact_bundles_ambiguous`
- `exact_bundle_selected`
- `selected_bundle_replay_failed`

Only `exact_bundle_selected` represents a locally replayed, policy-named
bundle. `no_exact_local_bundle` has blocker
`collection_required_not_authorized`; it is not permission to collect.

## Local-path privacy and replay

Operator store bindings are `player_id -> absolute Path` inputs. They are
canonicalized, must be direct regular files, and are retained only in an
in-memory private replay handle. They never appear in a binding policy, plan,
result mapping, or content-addressed identity. Moving an equivalent store must
not alter the portable plan identity.

That privacy does not weaken validation: before a public plan mapping, ID,
render, or exact-intent conversion is emitted, the boundary rebuilds the
source expansion plan and repeats its trusted local bundle inventory audit.
Consequently a previously built binding plan cannot keep asserting local
availability if its private store is removed, rebound, changed, or replaced.

## Exact resolver handoff

`build_exact_cohort_source_intent(plan, operator_store_bindings=...)` is the
only converter into the existing cohort resolver vocabulary. It replays the
binding plan using the supplied stores, requires every unit to be
`exact_bundle_selected`, and produces only
`CohortSourcePlayerIntent(bundle_ids=...)` values.

It deliberately never produces `live_latest_months`. A fixed historical month
is not equivalent to a time-relative “latest month” request. Unresolved units
must remain blocked until a separately authorized collection workflow creates
and selects an exact bundle.

## API sketch

```python
from probability_lab.candidate_expansion_source_binding import (
    CandidateExpansionSourceBindingPolicy,
    build_candidate_expansion_source_binding,
    build_exact_cohort_source_intent,
)

result = build_candidate_expansion_source_binding(
    expansion_plan,
    policy=CandidateExpansionSourceBindingPolicy(),
    operator_store_bindings={"canonical-handle": local_store_path},
)

# This is allowed only after every selected unit is exact_bundle_selected.
intent = build_exact_cohort_source_intent(
    result.plan,
    operator_store_bindings={"canonical-handle": local_store_path},
)
```

There is intentionally no automatic resolver execution, manifest creation, or
source publication in this API. A caller that later invokes source resolution
must remain subject to that resolver's separate permissions and replay checks.

## CLI

The CLI is dry-run by default and accepts only absolute paths. It never calls
source resolution or converts the audit to a `CohortSourceIntent`:

```sh
python -m probability_lab audit-chess-candidate-expansion-sources \
  --manifest /absolute/path/to/analysis-manifest.json \
  --store-bindings /absolute/path/to/private-store-bindings.json
```

`--store-bindings` is optional; without it every selected unit is honestly
reported as unbound. The binding file is local-only and its paths never appear
in a public plan or receipt. Use `--policy` for a reviewed strict exact-bundle
policy and `--write` only to create or exactly reuse the canonical binding
plan.

## Public-emission rules

Raw DTO construction is not evidence. The root plan/result IDs, mappings, and
canonical bytes are emitted only after complete expansion-plan and retained
local-store replay. Canonical byte validation requires exact canonical bytes;
arbitrary file bytes never establish source-binding semantics.

Input work is bounded before local inventory scans: selected units, candidate
bundles per unit, and canonical artifact bytes all have policy bounds. The
audit rejects malformed player/month/bundle identities, out-of-plan selections,
duplicate selections, unbound correction choices, truncated local inventories,
and non-direct operator stores.

## Strict local inputs and optional publication

`load_candidate_expansion_source_binding_policy(path)` reads only a direct,
mode-0600 JSON file. The policy object must have exactly the frozen bounds,
contract version, and explicit bundle-selection fields; duplicate keys,
non-finite values, excessive nesting, and oversized input are rejected before
any local store audit. Its bytes must be the exact canonical rendering from
`render_candidate_expansion_source_binding_policy_bytes`: canonical key order,
no insignificant whitespace, and exactly one trailing LF.

`load_candidate_expansion_operator_store_bindings(path)` similarly reads a
direct mode-0600 JSON mapping from canonical Chess.com handle to canonical,
absolute local SQLite path. It validates each path as an existing direct
regular file, but this mapping is operator-local: it is excluded from plan and
result mappings, IDs, canonical artifact bytes, and receipt identities. If it
is omitted, the audit is deliberately all `store_unbound`. This local file is
also required to use canonical JSON plus one trailing LF, even though it has
no semantic ID.

The optional writer is
`write_candidate_expansion_source_binding_plan(path, plan)`. It writes only
canonical plan bytes using direct-parent descriptor traversal, no-follow file
opens, a private mode-0600 staging inode, `fsync`, hard-link publication
without replacement, and final path/inode revalidation. An existing direct
mode-0600 file is reused only when its bytes exactly match a complete plan
replay. Writer `created`/`reused` state is process-local and intentionally has
no public mapping or ID.

Every final loader, writer, reuse, and receipt check reopens the canonical
parent path without following symlinks and compares that directory's device
and inode with the pinned parent descriptor. Hard-linking the same final file
inode into a replacement directory therefore cannot preserve a publication
claim.

The cohort wrapper remains dry-run by default. With explicit
`write_output=True`, it may publish only
`candidate-expansion-source-binding-plan-<artifact-hash>.json` under the
manifest output directory. The public output claim is still only
`verified-present`, never `created` or `reused`. Its standalone file receipt
contains a path, byte count, and digest only; it does not assert plan or
inventory semantics. The wrapper binds that receipt back to exact canonical
bytes and a complete source-binding replay before it can emit a result ID or
mapping.
