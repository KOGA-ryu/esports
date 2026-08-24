# Cohort source universe V2

`probability_lab.cohort_source_universe_v2` is the additive, read-only
planning boundary that joins two independently meaningful source lanes under
one freshness fence:

1. the chronological standard-chess source universe already authenticated by
   SourceUniverse V1; and
2. the fresh-raw quarantine resolver's source-asymmetric exclusions.

The V2 plan extends source-population conservation. It does not widen the
BoardStructure population, turn a quarantine exclusion into a playable game,
or change any V1 identity. SourceUniverse V1 and the V1 BoardStructure chunk
consumer remain frozen and continue to refuse every selected source with a
nonzero quarantine count.

This module plans only. It performs no source acquisition, network request,
Stockfish evaluation, database write, feature derivation, BoardStructure row
construction, temporal-history selection, training-row conversion, fitting,
scoring, probability calculation, or holdout inspection. It has no CLI or
writer.

## Public contract

The V2 root contracts are:

- `CohortSourceQuarantineExclusionBindingV2` / `chess-cohort-source-quarantine-exclusion-binding-v2`
- `CohortSourceUniverseCoverageV2` / `chess-cohort-source-universe-coverage-v2`
- `CohortSourceUniverseReceiptV2` / `chess-cohort-source-universe-receipt-v2`
- `CohortPortableSourcePartitionDecisionV2` / `chess-cohort-portable-source-partition-decision-v2`
- `CohortTargetChunkReceiptV2` / `chess-cohort-target-chunk-receipt-v2`
- `CohortSourceChunkPlanV2` / `chess-cohort-source-chunk-plan-v2`

The only public workflow is:

```python
from pathlib import Path

from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
    render_cohort_source_chunk_plan_v2_bytes,
    validate_cohort_source_chunk_plan_v2_bytes,
)

manifest_path = Path("/absolute/frozen/analysis-manifest.json")
plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
canonical = render_cohort_source_chunk_plan_v2_bytes(plan)
replayed = validate_cohort_source_chunk_plan_v2_bytes(
    canonical,
    manifest_path=manifest_path,
)
```

The builder takes no caller-supplied quarantine receipt. All public plan IDs,
mappings, rendering, and byte validation freshly reconstruct both source
lanes from the explicit canonical manifest path and compare identified
canonical bytes. The private path is replay authority only; it is excluded
from every mapping and semantic ID.

V2 reuses exactly two frozen policies:

- `CohortSourceChunkPolicy` for exact rated raw `blitz`/`180` target
  selection and fixed contiguous target-ordinal chunks; and
- `CohortSourceQuarantinePolicyV1` for quarantine resolution.

V2 does not introduce a new population or quarantine policy. A future policy
change requires a new reviewed contract rather than a hidden flag.

## One joint freshness fence

Freshness is a property of the joined replay, not merely of each lane in
isolation. Before either lane runs, V2 snapshots:

- the exact canonical manifest bytes;
- every selected direct SQLite source generation; and
- every selected content-addressed raw JSON and PGN member generation.

It then freshly replays the quarantine resolver and the chronological
standard lane. After both replays finish, it re-reads the manifest and every
captured generation. Any change aborts the complete build. Two receipts that
were separately fresh at different moments are not sufficient authority for
one V2 plan.

The resolver must use the exact
`chess-cohort-source-quarantine-policy-v1` contract and report both:

```text
source_universe_v2_input_status = "ready"
fatal_unresolved_record_count = 0
```

An unresolved quarantine record is fatal to V2. It is not dropped, relabeled,
or added as a fifth partition. The V1-permitted positive case remains exactly
JSON-only `nonstandard_json_rules`, normalized `bughouse`, omitted JSON `pgn`
key, complete PGN absence, canonical URL-derived game ID, validated requested-
player facts, and no admitted/quarantine collision. Explicit `"pgn": null`,
PGN-only or dual-source presence, unknown variants, conflicts, and malformed
routing evidence remain blocked.

## Exact bundle crosswalk

Every `CohortQuarantineBundleLineageV1` must resolve exactly once to one
existing V1 `CohortSourceBundleReceipt` by:

```text
(cohort_player_id, year, month, source_bundle_id)
```

The match is neither positional nor count-only. The crosswalk checks every
available shared provenance fact:

- JSON and PGN acquisition IDs;
- JSON and PGN content SHA-256 values;
- JSON and PGN retrieval clocks;
- JSON and PGN parser versions;
- trust-contract, assessor, and source-classifier versions;
- selected bundle creation clock;
- manifest-declared admitted count;
- admitted, raw, and quarantine counts; and
- exact admitted stable-game ID sets.

For each bundle, the JSON admitted set and PGN admitted set must be equal and
must exactly equal the union of that bundle's chronological standard replay
games and typed adapter exclusions. V2 rejects orphan support, foreign or
repeated support, stable-ID collisions, count drift, and admitted-set drift.
It never constructs a fake zero-quarantine bundle or rewrites the truthful
nonzero quarantine counts in an existing V1 bundle projection.

`CohortSourceQuarantineExclusionBindingV2` embeds one existing
`CohortPortableQuarantineExclusionV1` plus the exact supporting standard
source-bundle receipt IDs. The embedded exclusion already retains its exact
quarantine member-receipt and bundle-lineage support. The binding adds no
event, move, result, rating, time-control, player-game, or board fact that the
quarantine evidence does not contain.

## Four-way source authority

The V2 full source universe is the disjoint union of four partitions:

```text
full source universe
  = target replayable standard groups
  + replayable non-target standard groups
  + adapter-excluded standard groups
  + resolved source-quarantine exclusion groups
```

The first three partitions are the existing V1 chronological standard
portable partition unchanged. The fourth is a sibling tuple of portable
quarantine exclusions ordered only by stable `source_game_id`.

The V2 portable partition therefore wraps, rather than edits, the existing
`CohortPortableTargetPartitionDecision`. Its inner standard
`partition_decision_id`, ordered standard members, fixed target-chunk source
IDs, and V1 portable target-membership IDs remain intact for identical
standard evidence and policy. The outer V2 partition, full-universe, chunk,
and plan IDs additionally bind the quarantine receipt and are necessarily
distinct from V1.

V2 exposes two different universe authorities:

- `full_source_universe_id` binds all four partitions; and
- `chronological_standard_universe_id` binds only the clock-authenticated V1
  standard universe that a future strictly-prior consumer may use.

These IDs are not interchangeable. Quarantine exclusions have
`event_start_status="unavailable"`. They are never inserted into
`CohortSourceGame`, `CohortPortablePartitionMember`, target membership,
reference history, player-game identity, ply or position totals, the byte
estimator, or BoardStructure rows. A sentinel, inferred, filesystem, bundle,
retrieval, parse, or current-time event clock is forbidden.

## Conservation and duplicate lineages

V2 keeps raw records, game lineage occurrences, and unique stable groups as
separate units. The following equations are independently validated:

```text
standard lineage occurrences
  = target standard lineage occurrences
  + replayable non-target standard lineage occurrences
  + adapter-excluded standard lineage occurrences

standard unique groups
  = target standard groups
  + replayable non-target standard groups
  + adapter-excluded standard groups

full unique source groups
  = standard unique groups
  + resolved quarantine groups

full source lineage occurrences
  = standard lineage occurrences
  + resolved quarantine lineage occurrences

full duplicate occurrences
  = standard duplicate occurrences
  + quarantine duplicate occurrences
  = full source lineage occurrences - full unique source groups
```

One portable quarantine exclusion may have several acquisition lineages. It
remains one stable group and retains all of those lineages. No duplicate
lineage is silently selected, split, or counted as another game.

Raw-member conservation remains authoritative inside the unmodified
quarantine receipt:

```text
combined raw member rows = JSON raw rows + PGN raw rows
paired admitted raw rows = 2 * admitted standard lineage occurrences
combined raw member rows
  = paired admitted raw rows + quarantine member receipts
```

V2 cross-binds and surfaces these totals without renaming a JSON or PGN raw
record as a game lineage.

## Target chunks and resource accounting

V2 target chunks contain only exact rated, standard, replayable raw
`blitz`/`180` games. The standard target order, fixed contiguous ordinal
boundaries, supporting standard bundles and lineages, plies, positions, and
byte estimates must match the unchanged V1 standard-core decision.
Quarantine exclusions consume none of a target chunk's game, bundle, lineage,
ply, position, or estimated-byte capacity.

Each `CohortTargetChunkReceiptV2` binds:

- the full four-way V2 source-universe ID;
- the outer V2 portable partition ID;
- the unchanged inner V1 standard target-partition ID;
- the unchanged portable target-membership ID;
- the chronological standard/reference-history universe ID;
- the exact standard target membership and resources; and
- explicit false claims for quarantine-in-chunk,
  quarantine-defines-history, and chunk-membership-defines-history.

The inherited fixed target-chunk caps are:

| Unit | Maximum |
| --- | ---: |
| target games | 400 |
| supporting standard bundles | 400 |
| standard lineage receipts | 800 |
| replayable plies | 280,000 |
| replayable positions | 280,400 |
| estimated canonical Board artifact bytes | 32 MiB |

The inherited estimator remains a conservative planning check. It does not
prove the final Board artifact size. A future Board V2 consumer must enforce
its own direct 32 MiB canonical-byte cap.

## Bounds and refusal

V2 retains the V1 standard limits and independently refuses these V2 bounds:

| Unit | Maximum |
| --- | ---: |
| selected source bundles | 384 |
| standard lineage occurrences | 20,000 |
| standard stable groups | 20,000 |
| resolved quarantine groups | 20,000 |
| resolved quarantine lineage occurrences | 20,000 |
| combined stable groups | 40,000 |
| combined lineage occurrences | 40,000 |
| standard replayable plies | 1,000,000 |
| standard replayable positions | 1,000,000 |
| quarantine receipt bytes | 64 MiB |
| V2 plan bytes | 64 MiB |

Every cap is a refusal boundary. V2 never truncates, samples, silently raises
a limit, adaptively repacks a target chunk, or spends quarantine counts
against standard target resource caps.

## Fail-closed public replay boundary

Nested DTO construction and nested IDs are structural only. They cannot emit
a replay-validated public claim independently. A V2 root `plan_id`, public
mapping, render, or byte-validation operation:

1. validates exact DTO types and nested structure;
2. freshly reconstructs the joined dual-lane source authority from the root's
   private manifest path or the validator's explicit manifest path;
3. checks the joint freshness fence and complete crosswalk;
4. rebuilds the standard partition and fixed chunks;
5. compares the complete identified canonical bytes; and
6. refuses any mismatch.

This includes ordinary `dataclasses.replace` substitutions, `object.__new__`
bypasses, nested forgeries, stale or foreign receipts, source-generation
drift, and path/manifest substitution. Byte validation performs size, UTF-8,
depth, integer-digit, duplicate-key, float/nonfinite, schema, version, and
semantic-ID preflight before expensive source replay. Noncanonical bytes,
primitive subclasses, lone surrogates, and unsupported cross-version roots
fail closed.

V1 and V2 validators accept only their own root contract. Identical source
files relocated with a correspondingly valid canonical manifest produce the
same V2 semantic bytes because paths, output locations, engine paths, and the
path-sensitive cohort manifest ID are not public identity.

## V1 compatibility freeze

The existing zero-quarantine synthetic V1 fixture is frozen to these public
values:

| Receipt | Value |
| --- | --- |
| V1 plan ID | `chess-board-structure-source-chunk-plan-v1:406030866c9d08b95ea79e2de1a664bf2349c7218f48222722a01bc5738f73d2` |
| canonical-byte SHA-256 | `13139e4b6090a02435089e4ce0ef25fcb951c1b12eb3929b3fa3151b8c2a98e3` |
| canonical byte count | 13,833 |
| V1 source-universe ID | `chess-board-structure-source-universe-receipt-v1:ff081c7133fdaeec359a31d3832d3fec6555e4a0c9afd52c914a4a83a85dfa9b` |
| inner portable partition ID | `chess-cohort-portable-target-partition-decision-v1:51df5fe8de5c8c2db7e01816e8d28caed050c6565188533948566ebe9cde81ec` |
| target chunk ID | `chess-board-structure-target-chunk-receipt-v1:2a38a9e867d990ff9ad5b0f669438c781081c63720d66a71ff91ac3fe5a2549b` |
| portable target-membership ID | `chess-cohort-portable-target-chunk-membership-v1:c5b99a98280f629aa2a01043639e3a3747d1370d971487f3065bbebeae2a24a1` |
| policy ID | `chess-board-structure-source-chunk-policy-v1:edef977ebbdfed60a08911519692c5168a2dccd243519a917fb4b806634b419d` |

The values are identical after relocating the complete fixture into a second
temporary root. V2 must not change a V1 constant, field, mapping, public
signature, ID, byte, claim boundary, or rejection. In particular, V1 keeps
`quarantined_source_games_accepted=False` and its hard nonzero-quarantine
refusal. The existing BoardStructure V1 chunk consumer continues to accept
only exact V1 plan, universe, partition, membership, and chunk prefixes and
to replay that complete V1 authority before filtering.

## Scientific claim boundary and stop gate

A successful V2 plan proves a source-replayed four-way inventory, exact
standard/quarantine crosswalk, bounded target-chunk plan, and absence of
unresolved quarantine records at that replay moment. It does not prove:

- that the selected manifest is a complete Chess.com history;
- an event clock for a quarantine exclusion;
- operational pregame availability;
- a player-game, BoardStructure, move, opening, engine, or rating observation
  for a quarantine exclusion;
- independent observations or effective sample size;
- statistical readiness, model validity, causality, or expected gain;
- real-person or FIDE identity; or
- permission to fit, score, consume a holdout, acquire sources, or publish an
  artifact.

The next possible slice is a separately reviewed
`board_structure_chunk_exposure_v2` consumer. It remains blocked until this
planner passes synthetic, adversarial, full-suite, and immutable-source real
acceptance. That future consumer must freshly validate the V2 plan, derive
rows only from standard target games, preserve the separate chronological
standard-universe authority, prove parity with V1 rows for identical target
games, and keep all quarantine exclusions at zero Board rows.
