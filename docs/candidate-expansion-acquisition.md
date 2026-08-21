# Fixed-month candidate expansion acquisition

`candidate_expansion_acquisition` is the permission boundary between the
outcome-blind player-month expansion plan and serial public Chess.com source
collection. It requests only the exact historical `YYYY-MM` units already
selected by the plan. It never asks for “latest,” changes ranking, starts an
engine, derives features, constructs rows, consumes a holdout, fits, or scores.

## Decision and evidence identities

The acquisition policy is content addressed as
`chess-candidate-expansion-acquisition-policy-v1`. It freezes:

- the standard-subset fixed-month source contract;
- JSON followed by PGN request order;
- maximum selected units and total requests; and
- checkpoint/source-package byte, text, and JSON-depth bounds.

The acquisition `plan_id` binds only the outcome-blind expansion plan, reviewed
binding/acquisition policies, and selected `(player_id, month)` units. Outcome
permutation therefore cannot change the decision. The separate `artifact_id`
also binds the complete retained expansion/binding evidence, candidate bundle
IDs, source-unit lineage, and current checkpoints, so source-evidence changes
remain visible.

## Exact corrections and checkpoints

Each unit has one of these actions:

- `collect_fixed_month`: no exact local bundle exists;
- `freeze_available_bundle`: exactly one replayed bundle exists but is not yet
  selected by policy;
- `freeze_selected_bundle`: the policy names one replayed exact bundle;
- `checkpoint_verified`: canonical mode-0600 checkpoint bytes and the current
  source inventory agree;
- `blocked_store_unbound`: no private store was supplied; or
- `blocked_existing_store_collection_requires_absent_destination`: a live
  request was pointed at an existing store, which this boundary never appends;
  or
- `blocked_ambiguous_corrections`: multiple revisions exist and an exact
  selection is required.

Collection records the returned exact bundle and then writes a canonical,
content-addressed checkpoint. A checkpoint proves current player/month/bundle,
JSON/PGN acquisition, parser, retrieval-clock, and content-hash lineage. It does
not prove which process made a historical network request. If a bundle exists
after a crash but its checkpoint does not, a source-write-only retry can freeze
that one available bundle without refetching.

The result exposes each checkpointed bundle as
`review-and-freeze-exact-selection`. It never edits the binding policy or emits
a `CohortSourceIntent`. Multiple corrections remain blocked until an operator
names the exact bundle in the existing source-binding policy.

## CLI and permissions

The checkpoint directory must already be an absolute canonical direct private
directory with no group/other permissions. Store bindings use the existing
canonical private mapping shape and never enter portable identities. Unlike
the read-only binding audit, the acquisition loader also permits an absent
final SQLite destination when its complete parent path is direct. Dry run does
not create it. Store parents must be owned by the current operator and must not
be group/other writable; their device/inode identity is retained through the
execution so a rebound destination is rejected before collection. Only an
explicit source-write plus network request may initialize that destination.
Live responses are first recorded in an isolated mode-0700 staging package.
The content-addressed evidence tree is then replayed through pinned directory
descriptors and the mode-0600 SQLite store is published last with no overwrite.
Existing stores remain read-only here: an operator must provide a new absent
destination for a missing month rather than allowing an in-place append.

Dry run performs no network, source-store, or checkpoint write:

```sh
python -m probability_lab acquire-chess-candidate-expansion-sources \
  --manifest /absolute/path/to/analysis-manifest.json \
  --checkpoint-directory /absolute/private/checkpoints \
  --store-bindings /absolute/private/store-bindings.json
```

Checkpoint already-available exact bundles without network:

```sh
python -m probability_lab acquire-chess-candidate-expansion-sources \
  --manifest /absolute/path/to/analysis-manifest.json \
  --checkpoint-directory /absolute/private/checkpoints \
  --store-bindings /absolute/private/store-bindings.json \
  --freeze-sources
```

Permit missing fixed-month JSON/PGN collection explicitly:

```sh
export PROBABILITY_LAB_CHESSCOM_CONTACT='operator@example.com'
python -m probability_lab acquire-chess-candidate-expansion-sources \
  --manifest /absolute/path/to/analysis-manifest.json \
  --checkpoint-directory /absolute/private/checkpoints \
  --store-bindings /absolute/private/store-bindings.json \
  --freeze-sources --live-source
```

`--live-source` is invalid without `--freeze-sources`. Requests are serial and
bounded to JSON then PGN for each canonical player-month. Optional
`--binding-policy` and `--acquisition-policy` inputs must be direct mode-0600
canonical JSON plus one LF.

Public result modes are current-state claims only:

- `dry-run-read-only`;
- `source-checkpoints-verified-after-explicit-request`; or
- `source-checkpoint-progress-blocked-after-explicit-request`.

The planning master can project the same current-state readiness as a compact
aggregate by reusing its freshly built expansion and source-binding witnesses.
That route accepts existing evidence bindings only, performs no collection or
write, and deliberately has no permission flags. Absent writable-destination
planning remains here in the dedicated acquisition command.

The result explicitly declines historical network/source-write claims and
external manifest/store-origin authentication. Every public plan/result
mapping or ID reruns candidate, expansion, binding, source-inventory, and
checkpoint validation.
