# BoardStructure descriptive chunk collection V1

`probability_lab.board_structure_descriptive_chunk_collection` is the compact,
replay-validated receipt for projecting every target chunk in one accepted
`CohortSourceChunkPlanV2` into the frozen 39-cell descriptive vocabulary from
one prepared BoardStructure replay. It is an execution and conservation
boundary. It is not a dataset, temporal portfolio, statistical aggregate, or
model artifact.

The collection removes repeated full-source replay from a complete descriptive
run. The four-way V2 source universe is authenticated once, every BoardStructure
chunk is derived from the same immutable prepared carrier, and each exact Board
child is projected once. The public collection retains compact identities,
digests, and counts; it does not embed Board or descriptive child bodies.

## Public API

The public surface is exactly:

- `BoardStructureDescriptiveChunkCollectionAuthorityV1`
- `BoardStructureDescriptiveChunkCollectionCoverageV1`
- `BoardStructureDescriptiveChunkCollectionEntryV1`
- `BoardStructureDescriptiveChunkCollectionError`
- `BoardStructureDescriptiveChunkCollectionPolicyV1`
- `BoardStructureDescriptiveChunkCollectionReceiptV1`
- `build_board_structure_descriptive_chunk_collection_from_file`
- `render_board_structure_descriptive_chunk_collection_bytes`
- `validate_board_structure_descriptive_chunk_collection_bytes`

```python
from pathlib import Path

from probability_lab.board_structure_descriptive_chunk_collection import (
    build_board_structure_descriptive_chunk_collection_from_file,
    render_board_structure_descriptive_chunk_collection_bytes,
    validate_board_structure_descriptive_chunk_collection_bytes,
)
from probability_lab.cohort_source_universe_v2 import (
    build_cohort_source_chunk_plan_v2_from_file,
)

manifest_path = Path("/absolute/frozen/cohort.json")
source_plan = build_cohort_source_chunk_plan_v2_from_file(manifest_path)
receipt = build_board_structure_descriptive_chunk_collection_from_file(
    manifest_path,
    source_plan=source_plan,
)
canonical = render_board_structure_descriptive_chunk_collection_bytes(receipt)
validated = validate_board_structure_descriptive_chunk_collection_bytes(
    canonical,
    manifest_path=manifest_path,
    source_plan=source_plan,
)
```

There is no public iterator, writer, CLI, reduced-manifest adapter, batch
publisher, or automatic continuation into statistics.

## Contracts and policy

The five canonical versions are:

- `chess-board-structure-descriptive-chunk-collection-policy-v1`
- `chess-board-structure-descriptive-chunk-collection-authority-v1`
- `chess-board-structure-descriptive-chunk-collection-entry-v1`
- `chess-board-structure-descriptive-chunk-collection-coverage-v1`
- `chess-board-structure-descriptive-chunk-collection-receipt-v1`

The private default policy refuses rather than truncates at these bounds:

| Unit | Maximum or exact value |
| --- | ---: |
| chunks | 64 |
| target games | 5,000 |
| reciprocal player-game vectors | 10,000 |
| measurements per vector | exactly 39 |
| total measurements | 390,000 |
| total canonical Board child bytes | 536,870,912 |
| total canonical descriptive child bytes | 536,870,912 |
| compact collection receipt bytes | 1,048,576 |

The canonical policy fields use the `maximum_*` names plus
`required_measurements_per_player_game`; shorter aliases are not accepted.
These limits control execution and serialization only. Satisfying them does
not establish effective sample size, independence, statistical sufficiency,
operational availability, or model readiness.

## One preparation and all projections

Construction is fixed:

```text
canonical explicit manifest path and exact supplied V2 plan
  -> one complete V2 dual-source replay and canonical plan comparison
  -> one immutable prepared BoardStructure replay carrier
  -> every outer V2 target chunk in contiguous plan order, exactly once
  -> one exact BoardStructure V2 child derivation for that membership
  -> one descriptive projection for every reciprocal Board player-game row
  -> compact entry for both canonical child commitments
  -> final source-generation recheck after the last descriptive child
  -> exact collection conservation and compact receipt byte cap
```

The authority records
`after-one-complete-v2-board-replay-before-all-descriptive-chunk-projections-v1`
as its derivation stage. It requires all plan chunks to be consumed, all Board
children to come from one replay carrier, and the source generation to be
rechecked after the final projection. Chunk membership remains an execution
unit and never defines reference history.

The collection does not call the public Board collection builder or public
single-descriptive-chunk builder. It does not call a child artifact's public
ID, mapping, renderer, or validator, because those boundaries would repeat
source replay. Child identities and canonical bytes are computed from exact
already-validated unchecked content inside the one collection operation.

## Compact entries

Each entry binds one outer V2 chunk, its exact Board child, and its exact
descriptive child through:

- chunk index, outer chunk receipt, and portable-membership IDs;
- Board child authority and evidence IDs, SHA-256, and canonical byte count;
- descriptive child authority, coverage, and evidence IDs, SHA-256, and
  canonical byte count;
- SHA-256 of ordered member source-game IDs;
- SHA-256 of ordered player-game keys;
- SHA-256 of the ordered descriptive-vector IDs;
- exact game, player-game, measurement, observed, and not-applicable counts;
- resolved quarantine-group count; and
- an exact quarantine-vector count of zero.

Member digest input is canonical JSON for the ordered source-game-ID list.
Player-key digest input is canonical JSON for ordered
`[source_game_id, player_color, structural_player_game_id]` rows. Vector digest
input is canonical JSON for the ordered descriptive-vector-ID list. Digest
payloads use UTF-8 canonical JSON without a trailing line feed. Child SHA-256
values cover the exact canonical child bytes including their final line feed.

Child bodies, paths, manifests, source plans, raw records, moves, positions,
outcomes, ratings, and quarantine member bodies are absent from the compact
public mapping. The explicit manifest path and exact typed source plan remain
private replay inputs.

## Conservation

Coverage proves that the ordered entries are a lossless descriptive execution
catalog for the plan's target partition:

- source-plan chunk count equals catalog entry count;
- plan target games equal unique catalogued target games;
- player-game vectors equal twice target games;
- measurement count equals 39 times player-game vectors;
- observed plus not-applicable measurements equals total measurements;
- ordered target, player-key, and vector-ID digests are exact;
- Board and descriptive canonical-byte totals equal entry sums;
- quarantine group and lineage counts remain truthful; and
- quarantine descriptive vectors remain zero.

The only accepted status is
`exact-no-missing-duplicate-or-extra-descriptive-targets-v1`.

The nested `BoardStructureChunkCollectionAuthorityV1` continues to bind the
complete four-way V2 source universe, chronological standard reference
universe, quarantine receipt, and exact standard target catalog. The
descriptive collection additionally binds the frozen descriptive policy and
metric registry. It does not weaken or reinterpret the nested authority.

Clockless quarantine exclusions produce no Board row, descriptive vector,
measurement, target membership, resource charge, player-game identity,
history, or operational clock. Non-target and adapter-excluded standard games
remain conserved by the source plan but do not become descriptive children.

## Canonical validation

Only the root receipt ID, public mapping, renderer, and byte validator make a
replay-backed collection claim. Nested policy, authority, entry, and coverage
IDs are structural commitments only. Each root operation repeats one complete
preparation, derives all plan chunks, projects all reciprocal rows, and compares
the compact canonical receipt.

Byte validation rejects before source access where possible, including wrong
collection or child versions, missing or extra fields, malformed IDs, hashes,
counts, or cardinalities, duplicate JSON keys, floats and nonfinite constants,
oversized integers, excessive depth or text, primitive subclasses, invalid
UTF-8, lone surrogates, noncanonical key order or whitespace, missing or extra
final bytes, and artifacts over the embedded or absolute byte cap.

Fresh replay rejects foreign or stale plans, paths, source generations, chunk
order or overlap, child identities, digest sequences, count conservation, and
private-input substitutions. `dataclasses.replace` and `object.__new__` cannot
turn forged compact content into a public claim. Relocating exact source bytes
is path-neutral because local paths are not semantic identity.

## Scientific claim boundary

This receipt proves only authenticated, engine-free mechanical projection and
exact execution conservation for every standard target chunk in one V2 plan.
It does not:

- make chunk membership a temporal or reference-history boundary;
- make a target game's postgame vector a pregame feature for that same game;
- aggregate vectors across games or construct a temporal portfolio, training
  row, development split, sealed holdout, or statistical dataset;
- estimate independence, dependence, effective sample size, uncertainty, or
  statistical relevance;
- project outcomes, W/D/L labels, opening classifications, or ratings;
- classify style, quality, skill, intent, psychology, causality, preference,
  weakness, or predictive value;
- read or run engine evaluations;
- claim operational-source availability;
- fit a coefficient, probability, matchup score, or model;
- acquire source data, use the network, mutate a database, write an output
  artifact, or publish anything; or
- authorize a subsequent statistical or model-building stage.

The preregistered read-only corpus has six target chunks, 2,023 target games,
4,046 reciprocal vectors, and 157,794 descriptive measurements. It retains 62
resolved quarantine groups and 62 quarantine lineage occurrences, with zero
unresolved records and zero quarantine vectors. The six canonical Board
children total 91,282,096 bytes. These are exact mechanical counts, not an
effective sample size.

The preregistered final child has 23 games, 46 reciprocal vectors, and 1,794
measurements: 1,560 observed and 234 not applicable. Its full content IDs and
SHA-256 are acceptance-gate values; abbreviated orientation labels such as
`454809...` and `f137...` are not substitutes for exact validation.
