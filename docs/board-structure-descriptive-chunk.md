# BoardStructure descriptive chunk V1

`probability_lab.board_structure_descriptive_chunk` is the replay-backed
wrapper that projects every reciprocal player-game row in one authenticated
BoardStructure V2 target chunk into the frozen 39-cell descriptive vocabulary.
It binds the complete upstream BoardStructure artifact once, preserves its
row order and source identities, and emits one descriptive vector per upstream
row.

This boundary is deliberately narrow. It does not aggregate games, define
history, create pregame features, qualify predictors, estimate dependence,
fit a model, score a matchup, or consume a holdout.

## Public API

The public surface is exactly:

- `BoardStructureDescriptiveChunkAuthorityV1`
- `BoardStructureDescriptiveChunkCoverageV1`
- `BoardStructureDescriptiveChunkError`
- `BoardStructureDescriptiveChunkEvidenceV1`
- `BoardStructureDescriptiveChunkPolicyV1`
- `build_board_structure_descriptive_chunk_from_file`
- `render_board_structure_descriptive_chunk_bytes`
- `validate_board_structure_descriptive_chunk_bytes`

```python
from probability_lab.board_structure_descriptive_chunk import (
    build_board_structure_descriptive_chunk_from_file,
    render_board_structure_descriptive_chunk_bytes,
    validate_board_structure_descriptive_chunk_bytes,
)

evidence = build_board_structure_descriptive_chunk_from_file(
    manifest_path,
    source_plan=source_plan_v2,
    chunk_receipt_v2_id=outer_chunk_receipt_id,
)
canonical = render_board_structure_descriptive_chunk_bytes(evidence)
validated = validate_board_structure_descriptive_chunk_bytes(
    canonical,
    manifest_path=manifest_path,
    source_plan=source_plan_v2,
)
```

The canonical versions are:

- `chess-board-structure-descriptive-chunk-policy-v1`
- `chess-board-structure-descriptive-chunk-authority-v1`
- `chess-board-structure-descriptive-chunk-coverage-v1`
- `chess-board-structure-descriptive-chunk-evidence-v1`

There is no CLI, writer, collection root, portfolio compiler, statistical
aggregate, or publication operation.

## Frozen policy and bounds

The policy is content addressed and has no CLI overrides. The default limits
are:

| Unit | Maximum or exact value |
| --- | ---: |
| target games | 400 |
| reciprocal player-game vectors | 800 |
| measurements per vector | exactly 39 |
| total measurements | 31,200 |
| canonical artifact bytes | 67,108,864 |

The canonical policy field names are
`maximum_target_game_count`, `maximum_player_game_count`,
`required_measurements_per_player_game`, `maximum_measurement_count`, and
`maximum_artifact_bytes`. Earlier `max_*` spellings are not aliases and are
rejected.

Bounds refuse rather than truncate, adapt, split, repack, or silently omit
rows. Satisfying a serialization bound says nothing about effective sample
size or statistical readiness.

## Construction and replay authority

Construction is fixed:

```text
exact policy, absolute manifest path, V2 plan, and outer V2 chunk ID
  -> one public BoardStructure V2 chunk build
  -> bind the complete upstream artifact by its unchecked canonical content
  -> project every upstream player-game row in exact order
  -> prove vector identity, clocks, dependencies, receipt bindings, and order
  -> prove exactly two reciprocal vectors per target game
  -> compute exact chunk-scoped coverage
  -> enforce the final canonical byte cap
```

Each public evidence operation repeats that complete wrapper replay and exact
canonical comparison. A public operation calls the upstream BoardStructure V2
builder exactly once. It does not call the upstream artifact's public
`evidence_id`, `to_mapping()`, renderer, or byte validator, because each of
those would independently replay the same source. The upstream identity is
computed from its already validated unchecked canonical mapping inside the
same wrapper operation.

The explicit manifest path remains private replay authority and is absent
from canonical bytes. The exact V2 source plan and upstream BoardStructure
child are private typed replay inputs. An outer chunk ID, nested authority ID,
portable membership ID, caller-supplied vector, or structurally plausible DTO
is not sufficient authority by itself.

## Authority

The descriptive authority binds:

- the complete nested `BoardStructureChunkAuthorityV2`;
- the structural identity of the upstream BoardStructure V2 evidence;
- the upstream BoardStructure policy and metric-registry IDs;
- the frozen descriptive metric-registry ID; and
- projection stage
  `after-complete-board-structure-v2-target-replay-v1`.

It fixes these claims to false:

- `chunk_membership_may_define_reference_history`;
- `target_game_vectors_are_same_game_pregame_features`; and
- `quarantine_exclusions_are_descriptive_vectors`.

The nested Board authority continues to bind the full four-way source
universe, chronological standard reference universe, quarantine receipt, and
selected standard target membership. The descriptive layer does not weaken
or reinterpret it.

## Vectors and exact parity

The root embeds the unchanged frozen descriptive metric registry under
`descriptive_metric_registry` and an ordered tuple of
`BoardStructureDescriptivePlayerGameVectorV1` mappings under
`player_game_vectors`. A generic `vectors` alias is not accepted. For every
upstream `PlayerGameBoardStructureEvidence` row, projection preserves:

- structural player-game ID;
- source-game, player, opponent, and color identity;
- manifest-tracking flags;
- unordered pair and UTC-day dependence labels;
- normalized exact-control identity;
- event, retrospective, and source-availability clocks; and
- every binary, material, and castling upstream receipt binding.

Vector order is byte-for-byte deterministic from upstream row order. Every
target game appears exactly twice in reciprocal `black`, then `white` order,
matching the upstream V2 child. The descriptive layer cannot add, remove,
duplicate, reorder, or substitute a player-game row.

All 39 measurements retain their integer numerators, denominators, typed
missingness, fixed-point values, and exact metric order. This wrapper performs
no aggregation or imputation.

## Coverage

Coverage reports exact chunk-scoped counts for:

- target games, player-game vectors, and measurements;
- observed and not-applicable measurements;
- manifest-tracked focal rows and opponent-only reciprocal rows;
- games with both participants tracked;
- distinct players, unordered pairs, and UTC days;
- resolved quarantine groups; and
- quarantine vectors, which must be zero.

Observed plus not-applicable measurements equals the total measurement count.
Player-game vectors equal twice target games. Coverage is descriptive
accounting, not a sample-size, independence, or sufficiency estimate.

## Canonical validation

Byte validation performs bounded schema and canonical preflight before the
upstream Board builder can run. It rejects wrong root or nested versions,
missing or extra fields, malformed IDs, wrong cardinalities, duplicate JSON
keys, floats and nonfinite constants, oversized integers, excessive depth,
invalid UTF-8, lone surrogates, primitive subclasses, whitespace or key-order
changes, missing or extra final bytes, and artifacts above 64 MiB.

Fresh replay then rejects stale or foreign plans, paths, chunks, upstream
evidence, vector order or bindings, coverage, registry, policy, authority, and
private-input substitutions. `dataclasses.replace` and `object.__new__` cannot
turn forged content into a public evidence ID or mapping.

## Scientific claim boundary

This artifact proves only authenticated, engine-free mechanical projection of
one selected standard target chunk after complete BoardStructure V2 replay.
It explicitly does not claim that:

- chunk membership defines complete or reference history;
- a target game's vector is available before that same game;
- outcomes, W/D/L labels, opening classifications, or ratings were projected;
- engine scores, selected engine events, or persisted engine evidence were
  read;
- any measurement describes style, quality, skill, intent, psychology,
  preference, weakness, causality, or predictive value;
- rows or measurements are independent;
- raw count is effective sample size;
- operational evidence is available;
- a feature, coefficient, probability, matchup score, or model exists; or
- a development split, sealed holdout, calibration set, portfolio, or
  statistical dataset was constructed or consumed.

Resolved source-quarantine exclusions are bound by the nested authority and
coverage, but remain clockless and create zero descriptive vectors. This
module performs no acquisition, network request, engine action, database
mutation, filesystem publication, or output write.
