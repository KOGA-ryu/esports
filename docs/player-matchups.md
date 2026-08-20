# Chronological player profiles and matchup research

This layer turns resolved, versioned game facts into pregame-only player
profiles, then combines comparable opening evidence with a separately preserved
rating baseline. It is a research interface, not a claim of causal chess
knowledge, betting profitability, or out-of-sample calibration.

## Adapter boundary

An upstream adapter constructs `PlayerProfileObservation` records. Each record
is one game from one player's perspective and includes:

- source-record identity, source-authority identity, and the upstream canonical
  `event_id` shared by both player perspectives;
- player, opponent, UTC start, and UTC observation time;
- online/OTB environment, competition context, rated flag, normalized-control
  policy and value, color, and outcome;
- optional typed `RatingEvidence` for each subject, carrying its value, evidence
  ID, authority, rating pool, rating context, normalized-control policy and
  value, and UTC as-of time;
- `OpeningEvidence` with an explicit `classified`, `unknown`, `ambiguous`, or
  `missing` status and exact vocabulary, corpus, and classifier identities;
- one explicit `ProfileMeasurement` status for every configured metric/phase.

The adapter remains responsible for mapping Stockfish/opening-vocabulary facts
to those metric definitions. A `ProfileMetricSpec` freezes the metric vocabulary,
definition version, exact formula and formula ID, unit, denominator identity,
bounds, neutral prior, orientation, phases, and the only supported aggregation:
`arithmetic-mean-v1`. An observed measurement carries finite numerator,
positive denominator, and their exact quotient. `missing` and `not_applicable`
measurements carry a closed reason and no numeric payload. Omission is not an
implicit missing value. Unknown definitions, nonfinite values, formula/bound
violations, duplicate measurement identities, and incomplete status coverage
fail closed.

`PlayerProfileConfig` binds every evidence identity above. Observations and
targets that disagree with any binding are rejected. Pregame rating evidence
must name the correct subject and cannot have an as-of time later than the
event. Its normalized control must also equal the observation or target, so a
valid rating selected for one exact control cannot be detached and reused for
another. Two records sharing a canonical event must either be one perspective or
an exactly reciprocal pair: swapped players and ratings, opposite colors and
results, and identical event, context, timing, control, and opening facts.

Within one compilation, a reused rating `evidence_id` is accepted only when it
denotes exactly equivalent typed evidence; conflicting subjects, values,
provenance, pools, contexts, or as-of times under one ID fail closed. The same
collision guard is repeated across the two histories used for matchup scoring.

The compiler treats `observed_at_utc < target.event_start_utc` as the only
eligible history. Equality is excluded because timestamp equality alone does
not prove that an outcome was available before the forecast. Mutating a game's
result, opening, or engine measurements cannot change that game's own profile;
it may change later profiles after the observation time.

## Profile estimates

`compile_player_profile(...)` produces a `PlayerProfileSnapshot` segmented by:

- normalized control;
- player color;
- the exact classified terminal opening path;
- vocabulary phase for phase-aware engine measurements;
- overall and control/color parent contexts.

Ancestor opening nodes are not profile segments. This prevents a terminal
estimate from being silently reused for a sibling variation.

Every `SegmentMetricEstimate` carries eligible, observed, not-applicable, and
missing counts whose sorted lineages exactly partition eligibility; the exact
metric-definition ID and arithmetic-mean aggregation; raw mean when one exists;
shrunk posterior mean; parent prior and strength; shrinkage weight; bounds and
orientation; and sample standard error when at least two values exist. The
snapshot rejects duplicate segment/metric identities and exposes one immutable
lookup index, so `estimate(...)` is O(1).

The snapshot retains the exact strictly-prior observations plus separate exact
foreign-perspective and not-strictly-prior object/identity partitions. On every
construction, including
`dataclasses.replace`, it deterministically rebuilds all segment eligibility,
status partitions, opening frequencies, raw statistics, shrinkage values, and
the overall-to-specific parent-prior chain. Stored estimates and frequencies
must equal that rebuilt graph exactly, while all input/exclusion counters and
IDs must equal the retained partitions. Excluded result features do not enter
the snapshot semantic identity; only their stable routing/timing references do,
so changing a future result cannot rewrite an earlier forecast. Opening paths
are acyclic identity paths:
repeated nodes are rejected in evidence, segment keys, and frequency records.

The built-in metrics are:

- `score`: win = 1, draw = 0.5, loss = 0;
- `rating_residual`: score minus the Elo expectation computed from the two
  typed, compatible pregame ratings. This is an opponent-strength/rating
  adjustment, not a causal estimate. It is explicitly missing when either
  rating is absent and not applicable for an unrated context.

Overall estimates shrink toward their frozen neutral prior. More-specific
segments shrink toward the player's overall posterior. A segment with no
observations therefore has its parent value but a shrinkage weight of exactly
zero. Consumers must not treat the inherited value as segment evidence.

`compile_walk_forward_profiles(...)` is a convenience gate for deterministic
research replays. Because each snapshot retains explicit evidence lineage, its
output size is necessarily quadratic. It is deliberately bounded to 250
observations. Larger production studies should compile only needed tournament
cutoffs or persist a separately designed incremental lineage format.

Single-snapshot compilation bounds input iteration to 100,000 observations and
also rejects an input whose derived
segment-by-metric work would exceed 2,000,000 cells. This semantic-work bound
applies before building the aggregation maps, so a short record stream with an
extreme opening/metric cross-product cannot bypass the record-count bound.
Aggregate frequency and estimate lineage visits are independently bounded
before any lineage is flattened into a combined collection.

## Matchup probabilities

`score_player_matchup(side_a_profile, side_b_profile, config)` requires profiles
that describe reciprocal player/opponent identities, the exact same event start
and canonical `event_id`, opposite colors, the same source/environment/
competition/rated/control/opening facts, the same profile configuration, and
reciprocal typed rating evidence. Rating evidence must be timestamped, use the
expected authority/pool/context, and remain pregame.

`MatchupScoringConfig` derives the expected profile-config ID, metric
vocabulary, evidence contexts, rating identities, opening vocabulary/corpus/
classifier, normalized-control policy, and exact normalized-control value from
its fitted artifact. Its opening policy is fixed to `exact-terminal-v1`; a
config cannot be reused against a merely similar profile or another control.

The scorer first records a rating-only W/D/L baseline. The shared
`rating_only_probabilities_for_context(...)` function also exposes this exact
coefficient-free baseline to chronological dataset construction. Its expected
score is the Elo expectation; its draw share comes from frozen
`base_draw_probability` and `draw_rating_decay` parameters while remaining
mathematically feasible.

### Shared coefficient-free feature kernel

`build_matchup_feature_kernel(...)` is the only matchup feature algebra used by
both chronological training and scoring. It accepts two reciprocal strictly
prior profile snapshots, the exact ordered calibration feature definitions,
the opening prior, and a work cap. It returns a content-addressed kernel with:

- one canonical path audit for every observed opening-status/terminal-path key;
- every coefficient-free metric/path/phase component and its exact lineage;
- one receipt for every declared metric, with status `observed` or
  `no_paired_evidence`, an explicit numeric value, component IDs, and a
  deterministic receipt ID;
- the complete feature-value mapping, profile/control bindings, structural and
  lineage work, and shared-ancestor audit paths.

For metric `m`, exact terminal path `p`, and phase `h`, define normalized quality
`q` so larger is always better, segment shrinkage weight `s`, and opening
compatibility `c`. The coefficient-free formula is:

```text
component(m,p,h) = c(p) * min(s_a(m,p,h), s_b(m,p,h))
                         * (q_a(m,p,h) - q_b(m,p,h))

feature(m) = fsum(component(m,p,h) for every paired exact-terminal component)
```

Its fixed identity is `matchup-unscaled-metric-contribution-sum-v1`. A metric
without paired evidence receives a zero receipt; it is not omitted and no
fallback coefficient is inferred. Only after the kernel is complete does the
scorer multiply each component by the fitted coefficient for that metric.

The target event's declared opening is checked only to ensure that the two
target perspectives are reciprocal. It never filters historical paths,
chooses a segment, or enters the feature formula. Training therefore cannot
leak the target opening into a pregame feature row.

For each opening-status/terminal-path key observed in the target
control/color context:

1. each player's frequency receives the configured symmetric Dirichlet
   prior;
2. the two smoothed shares are geometrically pooled into a normalized
   `compatibility_weight`; this is an overlap weight, not an event probability;
3. the weight is reduced by the smaller player's comparable-history reliability;
4. compatible opening/phase estimates are normalized so higher always means
   better for that player;
5. paired evidence weight is the smaller of the two segment shrinkage weights;
6. a contribution is allowed only when both players have observed the exact
   same classified terminal path; the quality difference is multiplied by its
   compatibility weight, paired evidence weight, and externally calibrated
   logit coefficient.

Unknown, ambiguous, and missing openings stay in the compatibility audit but
never contribute. Shared ancestors of different terminal paths are listed in
`shared_ancestor_paths` and are audit-only. The scorer calculates a conservative
work estimate before any path cross-product or contribution loop and rejects
work above the explicit `max_scoring_work` cap. It separately totals every
profile, frequency, contribution, status-partition, and used-evidence lineage
visit from profile/frequency cardinalities before constructing any path audit
or contribution object. That preflight aggregate must fit the same explicit cap,
and the constructed graph must reproduce the preflight count exactly.

The summed adjustment is capped by a frozen bound and applied as:

```text
softmax(log(rating_baseline) + [adjustment, 0, -adjustment])
```

This produces finite, normalized W/D/L probabilities while preserving baseline
and adjusted W/D/L as separate objects and separate serialized fields. If the
control, exact terminal overlap, or paired metric evidence is missing, the
contribution is zero. The adjusted values then equal the baseline bit-for-bit
without aliasing the baseline object. A zero adjustment cap always emits the
explicit `adjustment_disabled_by_cap` fallback, even when compatible evidence
would otherwise move the logits.

## Calibration and audit contract

`MatchupScoringConfig` accepts exactly one
`FittedMatchupCalibrationArtifact`. Its calibration ID, per-metric scales,
identity bindings, baseline constants, priors, cap, and work limit are derived
from that artifact; the public constructor has no opaque-ID or free-coefficient
bypass. Artifact construction and loading replay the deterministic development
fit from retained chronological rows. See
[`matchup-calibration.md`](matchup-calibration.md).

A replayable development fit still is not empirical validation. The current
fit status is explicitly `development_fit_unvalidated`, and a no-holdout fit is
not production-forecast eligible. Until an untouched evaluation demonstrates
calibration, outputs must be described as **research probabilities**.

Every score retains:

- baseline and adjusted probabilities;
- both profile snapshot identities and their full eligible lineages;
- smoothed path shares, raw counts, compatibility weights, exact-match flags,
  shared ancestor audit paths, and evidence IDs;
- each metric/phase contribution, posterior values, normalized qualities,
  missing/not-applicable counts, weights, exact metric-definition ID,
  coefficient, and supporting observation IDs;
- raw and capped total adjustment;
- explicit fallback reasons, formula/policy version, scoring work and cap;
- semantic identities for the configuration and final score.

The public score and audit records are not trusted caches. They bind the exact
event, players, colors, source/environment/competition/rated context, control
policy and value, profile/config IDs, and full typed baseline rating evidence.
Construction recomputes the rating baseline from the audit evidence, then
rebuilds exact path counts and shares, prior normalization and compatibility,
eligible/status lineages, metric-definition and phase contributions, raw and
capped adjustments, adjusted W/D/L, used evidence, and fallback reasons from
the two retained snapshots. A locally self-consistent but forged audit or
contribution is therefore rejected when it disagrees with the exact profiles.

AI may explain these recorded associations, sample limitations, and fallbacks.
It must not calculate replacement statistics from prose, omit uncertainty, or
describe an association as the reason a player won.

## Integration sequence

1. Pin the opening vocabulary and metric specs.
2. Map existing move/Stockfish evidence to typed observations without rerunning
   engine work when the required facts already exist.
3. Manually verify representative opening transpositions, perspective signs,
   phase labels, and missing measurements.
4. Build chronological development profiles and fit/freeze the matchup
   coefficients there.
5. Seal tournament rosters, account identities, source cutoffs, profile config,
   and scoring config before tournament outcomes.
6. Publish pregame research probabilities and score them only after results are
   observed.
7. Treat every inspected evaluation period as spent; repairs require another
   untouched prospective period.
