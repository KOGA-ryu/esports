# Cohort source universe and bounded target chunks

`probability_lab.cohort_source_universe` is the read-only planning boundary
between one complete manifest-authenticated Chess.com source universe and
bounded BoardStructure target work. It solves the scaling problem created by
the 400-game BoardStructure artifact ceiling without weakening source replay,
dropping duplicate acquisition lineages, or treating an arbitrary shard as a
player's historical universe.

The v1 root is `CohortSourceChunkPlan`. It contains three deliberately
different things:

1. one `CohortSourceUniverseReceipt` for every admitted standard source game
   declared by the manifest, including replayable games and typed source-
   adapter exclusions;
2. one `CohortPortableTargetPartitionDecision` neutral to outcomes, observed
   postgame rating values, acquisitions, and paths; and
3. one or more `CohortTargetChunkReceipt` objects containing only the exact
   rated raw-blitz/180 replayable target games assigned to that chunk.

This is a planning artifact. It does not derive board features, create a
player portfolio, select pregame history, invoke Stockfish, fit a model, score
a matchup, inspect a holdout, acquire a source, write SQLite, or publish a
file.

## Public generic API

The public generic names are:

- `CohortSourceUniverseError`
- `CohortSourceChunkPolicy`
- `CohortSourceBundleReceipt`
- `CohortSourceLineageReceipt`
- `CohortSourceGame`
- `CohortSourceUniverseCoverage`
- `CohortSourceUniverseReceipt`
- `CohortPortablePartitionMember`
- `CohortPortableTargetPartitionDecision`
- `CohortTargetChunkReceipt`
- `CohortSourceChunkPlan`
- `DEFAULT_COHORT_SOURCE_CHUNK_POLICY`
- `estimate_chunk_canonical_bytes`
- `build_cohort_source_chunk_plan_from_file`
- `render_cohort_source_chunk_plan_bytes`
- `validate_cohort_source_chunk_plan_bytes`

The implementation also exports BoardStructure-specific compatibility names.
New integrations should use the generic `CohortSource*` names. V1 remains
scientifically specific to the exact BoardStructure target population; the
generic names do not make its population policy configurable.

```python
from pathlib import Path

from probability_lab.cohort_source_universe import (
    CohortSourceChunkPolicy,
    build_cohort_source_chunk_plan_from_file,
    render_cohort_source_chunk_plan_bytes,
    validate_cohort_source_chunk_plan_bytes,
)

policy = CohortSourceChunkPolicy(max_chunk_games=200)
plan = build_cohort_source_chunk_plan_from_file(
    Path("/absolute/frozen/analysis-manifest.json"),
    policy=policy,
)
canonical = render_cohort_source_chunk_plan_bytes(plan)
replayed = validate_cohort_source_chunk_plan_bytes(
    canonical,
    manifest_path=Path("/absolute/frozen/analysis-manifest.json"),
)
```

`max_chunk_games` is the only v1 sizing choice. It is content addressed and
must be between 1 and 400. All other population, assignment, provenance,
resource, and estimator fields are frozen.

## Source authority and complete-universe scope

The builder accepts one canonical absolute cohort-manifest path. It reloads
the direct frozen manifest, then processes every `(tracked player, year,
month, bundle)` source entry. For every entry it:

- uses the pre-engine same-call source boundary to replay the complete trusted
  Chess.com inventory and paired JSON/PGN source exactly once;
- retains that replay's private exact inventory receipt, including the selected
  bundle ID, acquisitions, content hashes, retrieval clocks, and game count;
- refuses a truncated inventory or anything other than one exact bundle-ID
  match inside that complete replay;
- reads only the already-authenticated bundle header a second time, under an
  unchanged direct-file generation, to project its creation clock and contract
  metadata; it does not reparse either raw source member;
- checks the manifest, trusted inventory, source contract, raw hashes,
  acquisitions, parsers, assessor, classifier, retrieval clocks, bundle
  creation clock, dispositions, and all bundle counts; and
- retains the original full bundle receipt. It never creates a reduced bundle
  or rewrites a bundle's game count to match a target chunk.

The historical name of the source reader does not imply that persisted
performance evidence is required. This boundary reads no performance run,
engine evaluation, move-quality row, classification row, or candidate
inventory.

The once-per-source replay rule is operational as well as semantic. A build
must not call the full trusted-inventory replay separately from the paired
source replay, because the paired boundary already authenticates and returns
the exact inventory receipt. Tests count both calls and require one of each per
manifest source.

“Complete source universe” means complete relative to the exact source entries
in the frozen manifest and the trusted admitted-standard bundle contract. It
does not claim that the manifest is a complete Chess.com archive, that every
game a player ever played is present, or that a Chess.com handle establishes a
legal-person or FIDE identity.

The source-universe receipt has
`source_scope="complete-admitted-standard-source-universe-v1"`. Any nonzero
JSON, PGN, or stable-game quarantine count refuses v1 construction. A
quarantined row is not silently omitted and is not converted into an adapter
exclusion.

## Exact bundle and lineage preservation

`CohortSourceBundleReceipt` retains the original bundle-level provenance and
counts, including:

- canonical tracked player, year, month, and source bundle;
- exact JSON and PGN acquisition IDs, SHA-256 content hashes, retrieval
  clocks, and bundle creation clock;
- registered source contract, JSON/PGN parser, trust, assessor, classifier,
  replay-strategy, and source-scope fields;
- original candidate/validated dispositions;
- manifest-declared, admitted-standard, replayable, and adapter-excluded
  lineage counts;
- JSON/PGN raw and quarantine counts; and
- chronology-overlap pair count.

The root `CohortSourceUniverseCoverage`, rather than each bundle receipt,
adds the exact target-population and replayable-non-target lineage totals
after stable games have been deduplicated and assigned a population status.

Every manifest game occurrence becomes one
`CohortSourceLineageReceipt`. Duplicate occurrences of the same stable game
are not extra games and are not discarded. Each lineage binds its full bundle
receipt, tracked archive owner, paired acquisitions and retrieval clocks, game
end, replay status, and exact
`source_available_at_utc = max(game_end, json_retrieval, pgn_retrieval)`.

The stable group key is the authenticated `chesscom-game-v1` identity derived
from the canonical Chess.com game URL. A duplicate replayable game collapses
to one `CohortSourceGame` only when its outcome-free source projection and its
private integrity projection agree exactly. The integrity comparison includes
result and observed postgame ratings solely to refuse contradictory duplicate
lineages; neither value is emitted into the scientific universe or used for
target membership. Duplicate adapter exclusions must agree on game identity,
URL, chronology, and reason. A stable ID found as both replayable and adapter-
excluded is a hard conflict.

The full receipt enforces both lineage and stable-game conservation:

```text
sum(bundle admitted-standard lineage counts)
  = target-population lineages
  + replayable non-target lineages
  + adapter-excluded lineages
  = len(all retained lineage receipts)

replayable lineages
  = target-population lineages + replayable non-target lineages

unique stable games
  = replayable stable games + adapter-excluded stable games

duplicate lineage count
  = admitted-standard lineages - unique stable games
```

Every lineage must belong to exactly one stable game, every stable game's
supporting bundle set must be exact, and every bundle's replayable/excluded
lineage counts must reproduce its original receipt.

`CohortSourceUniverseCoverage` exposes the second equation directly as
`board_population_admitted_game_lineage_count +
board_population_excluded_game_lineage_count =
replayable_game_lineage_count`; adding
`adapter_excluded_game_lineage_count` must then reproduce
`admitted_standard_game_lineage_count`.

## Three-way root partition

Every stable game appears exactly once in the portable root membership in
canonical order `(event_start_utc, source_game_id)`. The BoardStructure target
predicate is frozen to:

- replayable standard chess;
- `rated is True`;
- raw `time_class == "blitz"`; and
- raw `time_control == "180"`.

The root universe is partitioned exhaustively and disjointly:

```text
full stable-game universe
  = target replayable games
  + non-target replayable games
  + adapter-excluded games
```

The closed non-target reason vocabulary is:

- `unrated`
- `time_class_not_blitz`
- `time_control_not_exact_180`

The assignment priority is the order above: an unrated game is `unrated` even
if its control is also outside the target population. The only v1 adapter-
exclusion reason is `unsupported_nonstandard_start_position`.

An adapter-excluded game remains a real stable source member with every source
lineage preserved, but its player, control, mainline, ply count, and position
count are unavailable at this adapter boundary. Its typed representation uses
the `adapter_excluded` status with the required reason and zero structural
ply/position fields. Those zeros are not measurements of a zero-move game and
must never enter exposure denominators.

## Target-only chunk assignment

Only games with `board_structure_population_status="admitted"` enter
`CohortTargetChunkReceipt`. Non-target and adapter-excluded games remain in the
authenticated full-universe and portable partition audits; they never create
empty target rows or mixed-purpose chunks.

Target membership is ordered by `(event_start_utc, source_game_id)`, then split
into fixed contiguous ordinal groups of exactly `max_chunk_games`, except for
the final remainder. Bundle count, lineage count, plies, positions, and the
byte estimate verify those predetermined groups. They never choose group
membership and never trigger adaptive bin packing.

Consequently, changing results, observed postgame ratings, engine values,
board statistics, a matchup of interest, or later model performance cannot
move a game between chunks. Move count and source provenance may cause a fixed
group to refuse a cap, but the planner does not repack around the failure. The
operator must choose a smaller reviewed `max_chunk_games`, producing a new
policy and partition identity, and rebuild the whole plan.

A target chunk retains:

- its zero-based index and previous source-bound chunk receipt ID;
- portable membership ID;
- ordered stable-game IDs and corresponding source-bound universe-game IDs;
- the exact union of supporting full bundle-receipt and lineage-receipt IDs;
- first and last canonical ordering keys;
- exact game, lineage, bundle, ply, and position counts;
- frozen estimated canonical byte count; and
- the full reference-universe ID plus an explicit false flag for shard-defined
  history.

All duplicate lineages for one target game remain with that whole game group.
They cannot be split across chunks or counted as additional target games.
Across the plan, chunks are chronologically ordered, pairwise disjoint, and
their union must equal the exact target set. The root additionally proves that
target, non-target, and adapter-excluded sets exhaust the full universe.

## Resource caps and fail-closed sizing

The full-universe v1 bounds are:

| Quantity | Maximum |
| --- | ---: |
| manifest source bundles | 384 |
| manifest game lineages | 20,000 |
| unique stable games | 20,000 |
| replayable plies | 1,000,000 |
| replayable positions | 1,000,000 |
| plies in one replayable game | 700 |
| positions in one replayable game | 701 |
| chunks | 20,000 |
| canonical plan bytes | 64 MiB |

Each target chunk is bounded to:

| Quantity | Maximum |
| --- | ---: |
| distinct supporting full bundle receipts | 400 |
| source lineage receipts | 800 |
| target games | `max_chunk_games`, at most 400 |
| plies | 280,000 |
| positions | 280,400 |
| estimated canonical bytes | 32 MiB |

The frozen estimate is integer arithmetic:

```text
256 KiB
+ 4 KiB * distinct supporting bundles
+ 2 KiB * source lineages
+ 64 KiB * target games
+ 8 bytes * positions
```

This estimate is a conservative planning screen, not proof of the eventual
BoardStructure artifact's serialized size. The future consumer must still
render under and enforce its own final 32 MiB artifact cap. A chunk that
passes the estimate may still refuse at final rendering; a failed final render
does not authorize truncation.

Construction refuses rather than truncates when any universe, game, chunk, or
artifact bound is exceeded. It also refuses truncated or ambiguous trusted
inventory, manifest/bundle/provenance/count disagreement, nonzero quarantine,
duplicate factual conflict, replayable/excluded identity collision, lost or
repeated lineage, nonconservation, no exact target games, noncanonical order,
overlapping chunks, a target union mismatch, or any fixed ordinal group that
exceeds its resource caps.

Population and adapter reasons are typed audit outcomes. Source conflicts and
resource failures are errors; they must not be relabeled as population
exclusions, missing evidence, or zero observations.

## Full history is not chunk history

A chunk bounds target derivation and serialization only. It never defines a
player's history. Every chunk fixes:

```text
temporal_reference_scope = "full-source-universe-strictly-prior-v1"
reference_history_universe_id = source_universe_id
chunk_membership_may_define_reference_history = false
```

The planner does not materialize temporal histories and does not choose a
retrospective versus operational evidence clock. A later as-of-time consumer
must bind a separate clock policy, start from the complete authenticated
source universe rather than the target chunk, require the chosen evidence
clock to be strictly less than the target start, and exclude the target
`source_game_id` regardless of clock values. Equality is not earlier.

If a portfolio needs derived BoardStructure evidence from prior games, it must
join the complete set of required BoardStructure chunk outputs bound to this
same universe and partition. “Prior games in this shard” is not a valid
substitute. Missing or unfinished prior chunks must remain typed incomplete
history or cause refusal under the future consumer policy; they cannot be
treated as an empty history.

## Portable decisions versus source-bound receipts

V1 separates stable membership decisions from raw provenance.

`CohortPortablePartitionMember` contains only stable game ID, event start,
replay status, target status, and typed reason. It contains no result,
postgame rating, move sequence, player handle, acquisition, bundle, raw hash,
manifest ID, store path, or output path.

`CohortPortableTargetPartitionDecision` contains the content-addressed policy,
canonical portable members, and fixed ordered target chunk memberships.
`portable_membership_id` then binds only the partition decision, chunk index,
and ordered target source-game IDs. These are the outcome- and postgame-rating-
neutral membership identities.

By contrast, `source_universe_id`, each `chunk_receipt_id`, and the root
`plan_id` bind the complete source receipts. They may change when raw
acquisition provenance changes, even if the portable decision remains the
same. Raw bundle/acquisition/content IDs are integrity commitments, not
features and not proof that the labels inside those bytes were used for
membership.

Runtime paths are private replay inputs. The canonical plan omits the manifest
path, store paths, output directory, the path-sensitive cohort manifest ID,
and the path-sensitive resolved-source ID. Relocating byte-identical trusted
stores and rebuilding a correspondingly valid manifest must not change the
portable or source-bound semantic content.

The only fresh-replayed public claim is the root `CohortSourceChunkPlan`
mapping, ID, canonical rendering, and byte validator. Nested IDs are
structural commitments inside that validated root; their raw dataclass
construction alone is not an independently validated public claim.

## Canonical validation and forgery resistance

Raw DTO construction is structural only. A plausible object produced with
`dataclasses.replace`, `object.__new__`, copied nested IDs, or hand-authored
JSON cannot emit a public claim.

Root mapping, `plan_id`, rendering, and byte validation repeat the complete
manifest and trusted-source replay, rebuild the universe and every fixed
chunk, and compare the whole content. The byte validator accepts the embedded
policy only; no caller-supplied policy override can reinterpret an artifact.
It rejects unknown or missing root fields, duplicate JSON keys, floats and
nonfinite constants, excessive integer digits, depth or byte bounds,
noncanonical encoding, trailing bytes, a stale manifest/store, and any
replayed-content mismatch.

The planner never fabricates a reduced `CohortManifest`. A later chunk
consumer must accept the original full manifest together with a validated
chunk plan and exact chunk identity, replay the full source universe, and only
then select the chunk's target game IDs. Supplying a convenient reduced
manifest cannot validate against the original full-universe and plan IDs.

## Public claim boundary

A validated root plan may claim only that:

- the complete admitted-standard source universe declared by the frozen
  manifest was freshly replayed within frozen bounds;
- all exact bundle receipts and every game lineage were preserved;
- stable duplicate groups agreed or construction refused;
- target, non-target, and adapter-excluded groups were exhaustively audited;
- exact rated raw-blitz/180 target groups were assigned once to deterministic
  bounded chunks; and
- no network request, engine process, engine evaluation, database write,
  feature derivation, coefficient fit, probability, matchup score, temporal
  history, or holdout consumption occurred.

It may not claim archive completeness beyond the manifest, independent games,
effective sample size, statistical sufficiency, style, preference, strategy,
intent, skill, quality, weakness, causality, predictive value, calibrated
probabilities, live readiness, or transfer to another control, platform,
event format, or identity authority.

The byte estimate may not be described as proof that a future BoardStructure
artifact fits. The portable IDs may not be described as source provenance.
The source-bound IDs may not be described as evidence that outcomes or ratings
affected membership.

## Dry-run and chunk-consumer boundary

The v1 module has no CLI, file writer, output-path argument, or publication
receipt. Building, rendering, and validating operate in memory and are dry-run
planning operations. SQLite remains read-only source authority.

The active read-only consumer is
`probability_lab.board_structure_chunk_exposure`; see
[`docs/board-structure-chunk-exposure.md`](board-structure-chunk-exposure.md).
It is a separately versioned stage-3 boundary, not part of the stage-1 plan
identity. It accepts the original manifest path, one validated
`CohortSourceChunkPlan`, and one exact chunk receipt ID; rebuilds the complete
source universe before filtering; rejects stale or foreign authority; derives
only the exact target membership; and independently enforces the final
BoardStructure byte bound.

Neither this planner nor its active in-memory consumer authorizes a reduced
manifest, temporal-history inference, file publication, or execution beyond
the selected descriptive BoardStructure derivation. A file writer and
file-receipt contract remain separate future work.
