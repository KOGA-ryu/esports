# BoardStructure descriptive observations V1

`probability_lab.board_structure_descriptive_observations` is a pure,
engine-free projection from one exact
`PlayerGameBoardStructureEvidence` row into a frozen, neutral 39-cell
player-game vector. It gives later portfolio work an explicit vocabulary and
honest denominators without turning a chunk into history, a descriptive value
into player quality, or a postgame observation into pregame evidence.

This module does not read a manifest, SQLite database, raw source member,
network resource, engine result, collection receipt, or holdout. It does not
aggregate games, join results, openings, or ratings, determine history
eligibility, select features, estimate dependence, fit a model, or score a
matchup.

## Public API

The public surface is exactly:

- `BoardStructureDescriptiveObservationsError`
- `BoardStructureDescriptiveMetricDefinitionV1`
- `BoardStructureDescriptiveMetricRegistryV1`
- `BoardStructureDescriptiveMeasurementV1`
- `BoardStructureDescriptivePlayerGameVectorV1`
- `DEFAULT_BOARD_STRUCTURE_DESCRIPTIVE_METRIC_REGISTRY_V1`
- `project_board_structure_player_game_descriptive_v1`

```python
from probability_lab.board_structure_descriptive_observations import (
    project_board_structure_player_game_descriptive_v1,
)

# player_game is an exact, already-authenticated
# PlayerGameBoardStructureEvidence from the BoardStructure evidence lane.
vector = project_board_structure_player_game_descriptive_v1(player_game)
mapping = vector.to_mapping()
```

The version identifiers are:

- `chess-board-structure-descriptive-metric-definition-v1`
- `chess-board-structure-descriptive-metric-registry-v1`
- `chess-board-structure-descriptive-measurement-v1`
- `chess-board-structure-descriptive-player-game-vector-v1`

`definition_id`, `registry_id`, `measurement_id`, and `vector_id` are
content-addressed structural identities. Raw DTO construction and
`to_mapping()` do not independently prove source replay. Source-backed public
claims continue to belong to the existing BoardStructure replay roots.

## Frozen 39-cell registry

The registry is complete and canonically ordered. It may not be extended,
reordered, narrowed, or supplied by a caller under V1.

### Binary exposure shares: 20 cells

For every source metric in the existing `BINARY_METRIC_CODES` order, then for
every phase in `all`, `opening`, `middlegame`, `endgame` order:

```text
binary.{source_metric_code}.{phase}.share
```

The five source predicates are:

1. `both_queens_absent`
2. `own_passed_pawn_present`
3. `own_isolated_pawn_present`
4. `own_doubled_pawn_excess_present`
5. `own_two_or_more_bishops_present`

Each cell binds the exact upstream `BinaryDecisionExposure.receipt_id`.
Its numerator is `exposed_count`; its denominator is
`opportunity_count`, meaning the focal player's decision-start positions in
that phase.

### Material-relation shares: 12 cells

For each state in `ahead`, `equal`, `behind` order, then for every phase in
`all`, `opening`, `middlegame`, `endgame` order:

```text
material_relation.{state}.{phase}.share
```

Each cell binds the exact upstream `MaterialDecisionExposure.receipt_id`.
Its numerator is the corresponding `ahead_count`, `equal_count`, or
`behind_count`; its denominator is `decision_count`. For every observed phase,
the three state numerators partition that same denominator.

### Signed mechanical-material means: 4 cells

For every phase in `all`, `opening`, `middlegame`, `endgame` order:

```text
material_delta_mean.{phase}
```

The numerator is the upstream `signed_delta_sum`; the denominator is the
upstream `decision_count`; and the upstream receipt is the same exact
`MaterialDecisionExposure.receipt_id`. A positive value means more fixed
mechanical material for the focal side on average, zero means an equal signed
mean, and a negative value means less. It is not an engine evaluation or an
estimate of winning chances.

### Focal castling indicators: 3 cells

The final cells are:

```text
focal_castling.any
focal_castling.kingside
focal_castling.queenside
```

All three bind the exact upstream `CastlingCompletionEvent.receipt_id` and
use denominator one. `any` is one when the focal event is kingside or
queenside; the wing indicators are one only for their corresponding event.
An observed non-event is therefore the valid vector `(0, 0, 0)`, not missing
evidence.

Binary-transition and material-transition receipts are deliberately absent
from V1. They remain available in the upstream BoardStructure row but are not
silently promoted into this registry.

## Exact fixed-point formulas

Every numeric result is an integer in parts per million. There are no floats.

For nonnegative share numerator `n` and positive denominator `d`, half-up
rounding is:

```text
share_ppm(n, d) = floor((n * 1_000_000 + floor(d / 2)) / d)
```

For signed material numerator `n` and positive denominator `d`, half-away
from zero is:

```text
signed_mean_ppm(n, d)
  = sign(n) * floor((abs(n) * 1_000_000 + floor(d / 2)) / d)
```

Thus `-1 / 128` becomes `-7_813`, not `-7_812`. The source numerator and
denominator are retained alongside `value_ppm`; a consumer never needs to
reverse-engineer an exposure count from a rounded rate.

Vector validation also rechecks cross-cell conservation. Each binary `all`
cell equals the sum of its three phase cells. Material state counts partition
each observed phase, and each material `all` state and signed sum equals its
phase totals. All four material cells for one phase bind the same upstream
receipt. The three castling cells bind one receipt and satisfy
`any = kingside + queenside`.

## Zero and missingness

V1 has only two measurement states:

| State | Required fields | Meaning |
| --- | --- | --- |
| `observed` | positive denominator, integer numerator, exact `value_ppm`, null reason | The opportunity existed. A numerator and value of zero are real observations. |
| `not_applicable` | denominator `0`, null numerator/value, reason `no_player_decisions_in_phase` | No focal decision-start opportunity existed in that phase. |

Zero opportunity never becomes an observed zero. Conversely, a positive
denominator with zero events must remain `observed` with `numerator=0` and
`value_ppm=0`. Castling is game-level exposure with a denominator of one, so
not castling is an observed zero rather than `not_applicable`.

No imputed, neutral, unknown, ambiguous, or silently defaulted state exists in
this projection.

## Definition maturity and claim boundary

Every metric definition fixes:

```text
maturity_status = raw_descriptive
quality_orientation = none
predictive_feature_eligible = false
uses_game_outcome = false
```

The vector contains no result, W/D/L label, opening, player rating, opponent
rating, engine evaluation, selected engine event, quality direction, style
label, psychological interpretation, feature coefficient, probability, or
matchup score.

In particular, a larger exposure share does not mean better, worse, stronger,
weaker, preferred, vulnerable, causal, predictive, or statistically stable.
Those are later hypotheses requiring an as-of-time history compiler, explicit
feature qualification, dependence-aware evaluation, and untouched evidence.

## Upstream bindings and clocks

The vector copies and binds:

- the frozen descriptive metric-registry ID;
- the exact upstream `structural_player_game_id`;
- source-game, player, opponent, and color identity;
- exact `player_manifest_tracked` and `opponent_manifest_tracked` flags;
- normalized control identity;
- `unordered_pair_id` for dyadic dependence;
- `utc_day` for temporal blocking;
- `event_start_utc`;
- `retrospective_available_after_utc`; and
- `source_available_at_utc`.

The clocks remain separate. `retrospective_available_after_utc` is the first
retrospective research clock, while `source_available_at_utc` is the paired
source-reconstruction clock. Neither may be renamed as the target game's
pregame availability.

The two manifest-tracking flags preserve which side or sides belonged to the
cohort manifest that authorized the upstream row. They are exact booleans and
at least one side must be tracked. They do not assert that either player's
history is complete, that the manifest is representative, or that an
opponent-only row is eligible for a later focal-player portfolio.

The fixed history state is:

```text
history_eligibility_status = not_evaluated
history_eligibility_reason_code = target_game_and_forecast_clock_not_supplied
```

This is deliberate. The pure projector receives neither a later target game
nor a forecast clock, so it cannot decide whether this observation is strictly
prior to anything. A future history compiler must require the appropriate
clock to be strictly earlier than its target and must never use target-game
features in the target's own pregame snapshot.

`unordered_pair_id` and `utc_day` are dependence labels, not evidence that
dependence has been estimated. Player, opponent, pair, day, month, event,
opening, control, and within-game dependence remain downstream statistical
responsibilities.

## Construction and validation

Projection accepts only the exact `PlayerGameBoardStructureEvidence` type and
reruns its structural validation. It then performs only deterministic DTO
projection:

```text
exact upstream player-game row
  -> validate frozen upstream receipts and identities
  -> emit 39 cells in registry order
  -> bind every cell to its exact source receipt
  -> validate formulas, statuses, clocks, and dependence identifiers
  -> compute deterministic content IDs
```

There is no filesystem path, manifest input, source plan, chunk ID, collection
ID, source query, cache, network call, engine process, database connection,
writer, renderer, byte validator, CLI, or publication operation in this
module. Callers needing a source-backed claim must retain the authenticated
upstream BoardStructure artifact or collection receipt separately.

Exact dataclass types are required throughout. Boolean or integer subclasses,
reordered or mutated registries, missing cells, duplicate cells, altered
ratios, mismatched definition IDs, wrong receipt-kind prefixes, and malformed
identity or clocks fail structural validation. `dataclasses.replace` and
`object.__new__` cannot make malformed content emit an ID or mapping.
Cross-cell validation also requires every predicate and material cell to share
the same phase opportunity universe, requires phase totals to conserve `all`,
and rejects a signed material sum that is impossible for its ahead/equal/behind
state counts. The whole-game decision denominator must be positive, all 20
binary cells must bind distinct upstream receipts, and the four material phases
must bind four distinct receipts while sharing one receipt within each phase.

A structurally coherent caller-constructed DTO is still only structural. In
particular, the standalone vector cannot replay the source behind a
same-prefix receipt ID or independently prove that its structural ID belongs
to its copied player identity. The projector establishes those exact bindings
for its output by reading one validated upstream row; a source-backed public
claim still requires retaining and validating the upstream replay artifact.

## Downstream use

This vector is the smallest neutral foundation for later portfolio work. The
next safe boundary is a strictly-prior history compiler that consumes complete
authenticated history independently of execution chunks and reports exact
opportunity totals and typed missingness. Only after stability, support,
concentration, dependence, and simulation gates pass may a registry term be
promoted into a frozen predictive feature search.

The following claims remain forbidden at this stage:

- the 39 cells are independent observations;
- a chunk is complete player history;
- raw game count is effective sample size;
- any metric measures style, weakness, skill, intent, or causality;
- any metric improves Davidson/Elo;
- the vector is available before its own game;
- current evidence authorizes fitting, calibration, scoring, or holdout use.
