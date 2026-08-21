# Expanded cohort source and readiness contract

`probability_lab.cohort_expanded_sources` is the planning boundary between an
accepted candidate-expansion source-binding plan and any future analysis run.
It does not collect sources, start Stockfish, derive evidence, write SQLite, fit
a model, or emit training rows.

## Source contract

`build_expanded_cohort_source_contract(base_manifest, binding_plan)` replays
both retained inputs and requires every selected expansion player-month to have
one explicitly selected exact local bundle. It then merges those sources with
the frozen base manifest by canonical Chess.com username and exact month.

The merge is fail-closed:

- the candidate inventory manifest, cohort account, bundle, JSON/PGN
  acquisitions, retrieval clocks, engine configuration, move vocabulary, and
  opening corpus must all match the base manifest scope;
- one player-month cannot resolve to conflicting bundle facts;
- unbound, unselected, ambiguous, or unavailable corrections are rejected;
- the declared count is a count of retained source entries, not unique games,
  training rows, or effective sample size; and
- every public mapping, ID, render, and byte validator rebuilds from the
  retained base manifest and binding plan.

The portable `contract_id` includes source facts, neutral justification game
IDs, the path-free engine policy, and the base analysis policy. It excludes
local store/output/engine paths, the path-sensitive base manifest ID, run IDs,
and acquisition lineage IDs. The `artifact_id` separately retains the exact
base manifest, engine config, binding-plan artifact, binding units, and
acquisition lineages. Relocation can therefore change the artifact receipt
without changing the portable source contract.

Neither ID authenticates the original manifest pathname. A future cohort
wrapper may make that stronger claim only by retaining and revalidating a
direct-file origin receipt.

## Read-only analysis readiness

`build_expanded_cohort_analysis_readiness(contract)` first routes each exact
source independently. An ambiguous/overlapping archive chronology or other
source-routing refusal becomes a typed `source_routing_blocked` result with the
exact portable source ID and declared entry count; it does not get mislabeled
as missing engine output, and it does not crash the whole audit.

Legacy full-month sources with overlapping/equal event intervals are not
discarded. The routing policy sends them through source-replayed persistence v2,
which preserves every exact event clock. Legacy custom-start games remain typed
source exclusions and are conserved in the v2 receipt. Both decisions use only
source structure, never outcomes or engine values.

Only when every source routes independently and the combined cohort replay
agrees does the audit derive an in-memory runtime manifest. Capacity is not an
operator guess:

- `max_total_games` equals the exact retained source-entry count;
- `max_total_positions` equals the routed selected-position count; and
- `max_runs_per_player` equals the maximum routed window count for a player.

The provisional and exact-capacity routing plans must otherwise be identical.
If any individual or cross-source routing blocker remains, the runtime manifest
and performance-plan receipts are explicitly null. No manifest or plan is
written.

For every player, readiness reports:

- routing-ready and routing-blocked source IDs, including blocked source-entry
  counts;
- selected, persisted-complete, and pending game IDs for routable sources;
- move/classification row-presence IDs and exact missing categories;
- authoritative persisted performance run IDs; and
- `validated_derived_game_ids`, which includes only complete run slices that
  pass the existing typed descriptive replay across performance, move,
  classification, vocabulary, opening corpus, and retained-source lineage.

Row presence is not called evidence validation. A player is
`analysis_evidence_complete` only when all selected games have persisted
performance and every completed game passes typed derived replay. Otherwise the
status is `source_routing_blocked`, `performance_pending`, or
`derived_pending`, with explicit blockers. Historical run retries or revisions
are audited under the hard provenance ceiling rather than the newly derived
future execution-window count. If they cannot resolve to one exact persisted
partition, the status is `performance_provenance_blocked`; affected complete
game IDs move to `derived_audit_deferred_game_ids` and are not mislabeled as
missing derived evidence.

## Claim boundary and next gate

The artifacts always assert zero network requests, zero database writes, no
engine invocation by this audit, no fitting/scoring, no training rows, and no
effective-sample-size claim. They do not authorize the missing work.

The next implementation gate is a manifest-authenticated cohort wrapper and a
thin dry-run CLI. A later, separately authorized execution milestone may use
the exact runtime manifest to run pending performance/derivation work. Any new
evidence must then rebuild this contract and the downstream candidate inventory
from source; it must never be appended to an accepted artifact in place.
