# Leakage-safe probability comparison

`probability_lab.comparison` is a source-agnostic laboratory for asking a
narrow question: did numeric history available before an event improve W/D/L
probabilities over a transparent rating-only benchmark?

It is not a chess product and it does not assume that a useful chess feature
will transfer to a market. The reusable part is the evidence boundary,
forecast-first experiment, scoring, ablation, and audit trail.

## Input boundary

Adapters produce two immutable objects per event:

- `ChronologicalMatchTarget` identifies the event, competitors, optional later
  outcome, exact outcome-observation time, and optional session.
- `PregameNumericSnapshot` contains a stable ID, an `as_of_utc` no later than
  event start, and an exact numeric feature mapping.

`WalkForwardComparisonConfig.feature_specs` is an ordered allowlist. Missing,
unknown, Boolean, NaN, infinite, and out-of-bound values fail closed. Duplicate
or conflicting targets and snapshots also fail closed. Every target, including
an unresolved one, must have exactly one snapshot; a missing snapshot aborts
the whole comparison so a resolved rating update can never disappear silently.

Feature names have a strict semantic namespace. Historical aggregates use
`prior_<lowercase_tokens>`; facts independently known before the event use
`pregame_<lowercase_tokens>`. Neither namespace may contain `target`, `current`,
`postgame`, `post_game`, `result`, or `outcome`. This does not prove historical
availability, but it prevents completed-game fields from crossing the API by
accident and makes an adapter's timing claim explicit and reviewable.

Chess.com archive ratings are deliberately absent from the input contract.
The rating shown on a completed archive game may be a resulting/postgame
rating, so it cannot establish a pregame value. The baseline instead owns an
internal Davidson-Elo state, initialized explicitly and updated only after a
result's recorded observation boundary. A future adapter may define a separate
lagged-rating feature only if it independently proves when that value became
available.

The first Stockfish-derived inputs should therefore be rolling aggregates made
only from earlier, already observed games—for example prior error rate or prior
conversion rate. Per-move or per-game engine facts from the target game are
post-event evidence and cannot enter its snapshot.

## Forecast and update order

Events are ordered by `(event_start_utc, match_id)`, but `match_id` is never
used to invent information inside a timestamp tie.

For each distinct event time:

1. Apply only results with `observed_at_utc < event_start_utc`.
2. Apply equal observation times as one batch.
3. Forecast every event at the current event time from the same prior state.
4. Queue their outcomes for possible use by strictly later events.

Consequently, equal-time events cannot train on one another. Nor can an event
train on an earlier-started game that was still in progress. An outcome at
exactly the next event time is not treated as already available.

Every forecast records:

- exact fit-training and eligible-outcome prefix counts and lineage IDs;
- fixed model/configuration ID and exact state ID;
- exact internal side-A and side-B ratings used by the rating offset;
- stable active-feature order;
- raw and prediction-time standardized feature values;
- normalized probability vector and content-derived forecast ID.

The report stores the ordered training lineage once. Each entry binds its match,
outcome-observation time, outcome, simultaneous-observation batch, previous
lineage ID, and new lineage ID. A forecast's count and lineage ID therefore
identify the exact prefix without copying and rehashing every earlier match ID
into every later forecast. Rating state uses its own incremental hash chain.
Storage and identity work are linear in games (and linear in games times active
features), rather than quadratic in games.

This is a retrospective walk-forward simulation. It proves the implementation
respects the supplied availability times; it does not prove that a historical
source was actually captured at those times.

## Models

### Rating-only baseline

The baseline is the existing transparent Davidson W/D/L construction over
internal Elo-like ratings:

```text
d = internal_rating_A - internal_rating_B + side_A_advantage
x = ln(10) * d / (2 * rating_scale)
weights = exp(x), 2 * draw_parameter, exp(-x)
```

Ratings receive the fixed zero-sum update only when the result becomes
eligible. Configuration includes initial rating, rating scale, update factor,
advantage, draw parameter, and logit bound.

### Enriched online model

The enriched model uses the rating-only log probabilities as offsets and learns
a three-class residual multinomial logistic model. Its behavior is fixed by
configuration:

- pure-Python softmax with bounded logits and parameters;
- fixed learning rate and L2 regularization;
- stable declared feature order;
- running sample mean/variance learned only from prior eligible labeled rows;
- clipped standardized values and a fixed raw-value bound;
- forecast residuals frozen at prediction time and updated in observation-time
  batches.

The full model is accompanied by one run per feature family with that family
removed. Coefficients and metric differences are labeled **predictive
association, not causal effect**.

## Reports and interpretation

Each run reports multiclass Brier score, log loss, fixed-width one-vs-rest
calibration bins, input/forecast/evaluation/unresolved counts, terminal
outcomes unused because no later forecast needed them, and deterministic
summaries by UTC day and declared session.

`report_id` binds every complete target field, every complete snapshot field
and numeric value, the empty skipped-target set (missing snapshots fail before
a report), training lineage IDs, model IDs, and forecast IDs. Changing an
outcome, competitor, session, timestamp, snapshot boundary, or feature value
therefore changes the report identity.

The comparison convention is:

```text
metric change = comparison model metric - reference model metric
```

Negative Brier or log-loss change is descriptively better. Accuracy is omitted
because a class-imbalanced corpus can appear impressive by predicting the
dominant result. In the current Hikaru corpus, blitz and bullet dominate while
rapid has only a tiny sample; no inference should be made from a rapid subgroup
without much more data.

All reports carry
`descriptive_only_no_generalization_or_significance_claim`. Better historical
scores are not proof of generalization, statistical significance, causality,
profitability, or transfer to markets. Day/session summaries are supplied so a
later milestone can add a deterministic block bootstrap without falsely
treating 1,476 correlated games as 1,476 independent observations.

## Minimal API example

```python
from probability_lab.comparison import (
    ChronologicalMatchTarget,
    NumericFeatureSpec,
    PregameNumericSnapshot,
    WalkForwardComparisonConfig,
    compare_walk_forward_models,
)

config = WalkForwardComparisonConfig(
    feature_specs=(
        NumericFeatureSpec("prior_50_error_rate", "engine_history"),
        NumericFeatureSpec("prior_50_conversion_rate", "engine_history"),
        NumericFeatureSpec("prior_20_form_score", "form"),
    )
)

report = compare_walk_forward_models(targets, snapshots, config)
```

The adapter—not this module—must prove each rolling feature was calculated only
from source and engine evidence observed before that target's event.
