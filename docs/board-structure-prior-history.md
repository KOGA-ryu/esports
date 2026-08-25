# BoardStructure strictly-prior history

`board_structure_prior_history.py` is the first temporal calculation over the
complete 2,023-game exact-rated 3+0 BoardStructure union. It consumes all fixed
target chunks through one replay carrier, then treats chunk boundaries as
execution details. It neither fits a model nor creates outcome-labelled
training rows.

For every reciprocal player-game side, the engine evaluates rolling windows of
10, 50 and 200 prior games under three scopes:

- exact 3+0 control, both colors;
- exact 3+0 control, same player color; and
- exact 3+0 control, same opponent.

Each scope is calculated twice. The retrospective clock uses the prior game's
end-derived availability. The operational clock uses authenticated source
availability. A history member is admitted only when both its event start and
the selected availability are strictly earlier than the target start. Equality,
future evidence and the target game itself are excluded.

## Metric calculation

Every selected history retains its exact source game, structural player-game
and descriptive-vector identities. For each of the frozen 39 measurements, the
engine sums raw numerators and denominators across the selected history and
only then computes integer parts-per-million. It never averages per-game ppm.

The aggregate states remain typed:

- `observed`: at least one selected prior row has a positive opportunity;
- `not_applicable`: prior history exists, but the metric has no opportunity in
  any selected row; and
- `missing_history`: no strictly-prior row exists in that clock/scope.

A positive-opportunity zero therefore remains an observed numeric zero. It is
never collapsed into missingness or not-applicability.

Rows are streamed so a complete calculation does not retain roughly 2.8
million metric aggregates in memory. The summary keeps only conservation and
readiness coverage for each clock/scope/window and each metric.

The plain mapping is intentionally non-authenticating. The from-file builder
performs the complete replay, while a summary built from caller-supplied rows
claims only that the supplied reciprocal population was consumed. A plan ID in
the display mapping is not, by itself, proof of source replay.

## Claim boundary

These are raw descriptive histories, not qualified predictive features. The
engine uses no result, rating, opening, engine score or future label. It makes
no claim about independence, effective sample size, player style, skill,
quality, causality, model usefulness, probability or holdout readiness. The
summary reports those unresolved scientific gates as blockers instead of
silently treating raw game counts as effective sample size.
