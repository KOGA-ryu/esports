# BoardStructure chunk collection V1

`probability_lab.board_structure_chunk_collection` is the compact,
replay-validated receipt for deriving every target chunk in one accepted
`CohortSourceChunkPlanV2` from one prepared source replay. It is an execution
and conservation boundary. It is not a dataset, temporal portfolio,
statistical aggregate, or model artifact.

The collection exists to remove the most expensive redundant work in a full
BoardStructure run. The complete manifest, all selected standard sources, and
the quarantine lane are authenticated once under the V2 freshness fence. The
resulting immutable replay carrier is then consumed in contiguous chunk-index
order. Each child remains an ordinary
`BoardStructureChunkExposureEvidenceV2`; the collection stores only compact
child identities, digests, and exact conservation counts.

## Public API

The public surface is exactly:

- `BoardStructureChunkCollectionError`
- `BoardStructureChunkCollectionPolicyV1`
- `BoardStructureChunkCollectionAuthorityV1`
- `BoardStructureChunkCollectionEntryV1`
- `BoardStructureChunkCollectionCoverageV1`
- `BoardStructureChunkCollectionReceiptV1`
- `build_board_structure_chunk_collection_from_file`
- `render_board_structure_chunk_collection_bytes`
- `validate_board_structure_chunk_collection_bytes`

```python
from pathlib import Path

from probability_lab.board_structure_chunk_collection import (
    build_board_structure_chunk_collection_from_file,
    render_board_structure_chunk_collection_bytes,
    validate_board_structure_chunk_collection_bytes,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)

manifest_path = Path("/absolute/frozen/cohort.json")
source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
receipt = build_board_structure_chunk_collection_from_file(
    manifest_path,
    source_plan=source_plan,
)
canonical = render_board_structure_chunk_collection_bytes(receipt)
validated = validate_board_structure_chunk_collection_bytes(
    canonical,
    manifest_path=manifest_path,
    source_plan=source_plan,
)
```

There is no public iterator, writer, CLI, batch publisher, reduced-manifest
adapter, or automatic continuation into statistics.

## Contracts and policy

The canonical versions are:

- `chess-board-structure-chunk-collection-policy-v1`
- `chess-board-structure-chunk-collection-authority-v1`
- `chess-board-structure-chunk-collection-entry-v1`
- `chess-board-structure-chunk-collection-coverage-v1`
- `chess-board-structure-chunk-collection-receipt-v1`

The default policy refuses rather than truncates at these bounds:

| Bound | Maximum |
| --- | ---: |
| chunks | 64 |
| target games | 5,000 |
| reciprocal player-game rows | 10,000 |
| target lineage occurrences | 20,000 |
| total plies | 1,000,000 |
| total positions | 1,000,000 |
| sum of canonical child bytes | 512 MiB |
| compact collection receipt | 1 MiB |

These limits control execution and serialization only. Satisfying them does
not establish effective sample size, independence, statistical sufficiency,
operational availability, or model readiness.

## One preparation, all chunks

Construction is fixed:

```text
canonical explicit manifest path and exact supplied V2 plan
  -> one complete V2 dual-source replay and canonical plan comparison
  -> one immutable prepared standard replay carrier
  -> contiguous outer V2 chunks in plan order, each exactly once
  -> legal board replay only for that child membership
  -> ordinary V2 child evidence and canonical child bytes
  -> compact entry for the child
  -> final source-generation recheck after the last child
  -> exact collection conservation and final byte cap
```

The authority records
`after-one-complete-v2-dual-source-replay-before-all-chunk-derivation-v1` as
its derivation stage. It requires all plan chunks to be consumed, every child
to use the same replay carrier, and the source generation to be rechecked
after the last chunk. A chunk remains an execution unit and may never define
reference history.

No complete source replay is repeated per child. No legal board replay starts
before the one prepared dual-source authority is valid. A manifest, standard
source, raw-member, or quarantine mutation before or during the child loop
invalidates the collection.

## Compact entries

Each entry binds one outer V2 chunk and its inherited standard child through:

- chunk index;
- outer and standard chunk receipt IDs;
- portable membership ID;
- child chunk-authority, evidence, projection, and coverage IDs;
- SHA-256 of the ordered member source-game IDs;
- SHA-256 of ordered player keys;
- SHA-256 and exact byte count of the canonical child;
- exact game, player-game, bundle, lineage, ply, and position counts; and
- an exact quarantine Board-row count of zero.

Member digest input is the canonical JSON representation of the ordered
source-game-ID list. Player-key digest input is canonical JSON for the ordered
sequence of `[source_game_id, player_color, structural_player_game_id]` rows.
Digest payloads use UTF-8 canonical JSON without a trailing line feed. The
canonical-child digest covers the exact rendered child bytes, including its
final line feed.

Child bodies, local paths, manifests, source plans, raw records, chess moves,
positions, outcomes, ratings, and quarantine member bodies are deliberately
absent from the compact public mapping. The explicit manifest path and exact
typed source plan remain private replay inputs.

## Conservation receipt

Coverage proves that the ordered entries are a lossless execution catalog for
the plan's target partition:

- plan chunk count equals catalog entry count;
- plan target games equal catalog target games;
- plan target lineage, ply, and position totals equal catalog totals;
- player-game rows equal twice target games;
- no source game is missing, repeated, overlapping, or added;
- ordered target-ID and ordered player-key digests are exact;
- the supporting-bundle union count and digest are exact;
- quarantine group and lineage counts remain truthful; and
- quarantine Board rows remain zero.

The only accepted conservation status is
`exact-no-missing-duplicate-or-extra-targets-v1`.

The full four-way V2 source-universe ID remains distinct from the
chronological standard-universe/reference-history ID. The collection consumes
all target chunks but does not materialize non-target or adapter-excluded
games as child rows. Those groups remain conserved in the source plan. Source
quarantine exclusions remain clockless and contribute no player identity,
history, target membership, UCI resource, child row, or operational clock.

## Canonical validation and trust boundary

Nested policy, authority, entry, and coverage objects have structural content
IDs. They do not independently prove source replay. Only the collection root's
`receipt_id`, `to_mapping`, canonical rendering, and byte validation make a
replay-backed claim. Each repeats one complete preparation, derives all plan
chunks, and compares the compact canonical receipt.

Byte validation rejects before source access when possible, including:

- wrong collection, source-plan, or child-root versions;
- missing or extra fields;
- malformed nested IDs, digests, counts, or cardinalities;
- duplicate JSON keys;
- floats and nonfinite constants;
- oversized integers;
- excessive depth, text, collections, or bytes;
- lone surrogates and invalid UTF-8;
- missing final line feed, whitespace, key-order, or trailing changes; and
- primitive-subclass input.

Fresh replay then rejects foreign or stale plans, paths, child identities,
member/player-key sequences, source generations, and compact-field forgeries.
`dataclasses.replace` and `object.__new__` cannot turn a structurally plausible
receipt into a public claim.

## Scientific claim boundary

The receipt proves authenticated, engine-free mechanical derivation and exact
execution conservation for every target chunk in one V2 plan. It does not:

- make chunk membership a history boundary;
- make a target game's postgame Board measurements pregame features for that
  same game;
- construct a temporal portfolio, training row, development split, sealed
  holdout, or statistical dataset;
- estimate independence, dependence, effective sample size, uncertainty, or
  statistical relevance;
- classify style, quality, intent, psychology, causality, or preference;
- project outcomes, postgame ratings, opening labels, or engine evaluations;
- claim operational-source availability;
- fit coefficients, probabilities, matchup scores, or models;
- read or start an engine process;
- acquire source data, use the network, mutate a database, write an output
  artifact, or publish anything; or
- authorize a subsequent statistical or model-building stage.

The frozen real acceptance currently contains six target chunks, 2,023 target
games, 4,046 reciprocal player-game rows, 2,099 target lineage occurrences,
184,335 plies, and 186,358 positions. The complete source authority also
retains 62 resolved quarantine groups and 62 quarantine lineage occurrences,
with zero unresolved records and zero quarantine Board rows. These are exact
mechanical counts, not an effective sample size.

The accepted first child remains independently reproducible as evidence ID
`chess-board-structure-chunk-exposure-evidence-v2:bc034649...`, with canonical
SHA-256 `efc596b1...`, 18,098,085 bytes, 400 games, and 800 reciprocal rows.
The full hashes are recorded by the bounded real acceptance brief; abbreviated
values here are orientation labels, not substitutes for exact validation.
