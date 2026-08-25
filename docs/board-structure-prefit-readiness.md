# BoardStructure pre-fit readiness

`board_structure_prefit_readiness.py` freezes the structural dependence and
future uncertainty policy that sits between the outcome-blind chronological
diagnostic and any feature-transformation work. It does not fit a statistic or
unlock a model.

## Declared methods

The primary future uncertainty family is
`dyadic-cluster-robust-loss-difference-v1`: two games are potentially dependent
when they share either player. The sensitivity family is
`paired-utc-day-block-bootstrap-v1`, with fixed 1-, 3-, and 7-day blocks and
10,000 future replicates. Planned influence checks leave out one player and
one unordered pair at a time. These names and parameters are declarations;
this module has no loss values and executes none of the methods.

The default structural policy requires:

- at least 1,000 development games and 250 evaluation games;
- at least 32 players and 40 unordered pairs in each segment;
- at least eight observed UTC days in each segment;
- no player above 50% game share in the complete, development, or evaluation
  populations;
- no unordered pair above 10% game share in development or evaluation;
- at least 50% of evaluation player-sides represented in development;
- at least 40% of evaluation games with both players represented in
  development and 10% with the pair represented;
- retrospective evaluation-history coverage of 50% for any history and 40%
  for a complete 10-game window; and
- operational evaluation-history coverage of 40% for any history and 20% for
  a complete 10-game window.

The replay-backed pre-fit builder uses a compatible outcome-blind split of the
last eight observed UTC days for evaluation, the immediately preceding day for
embargo, and all earlier observed days for development. The original four-day
split diagnostic remains unchanged and can still be evaluated explicitly; it
correctly fails the eight-day pre-fit floor.

These are transparent planning guardrails, not statistical significance,
power, effective sample size, or predictive-value thresholds. Meeting every
guardrail permits only development-only transformation design. It does not
seal a holdout or authorize fitting.

## Outcomes and clocks

The evaluator consumes only the accepted outcome-blind split summary. It does
not read results or ratings. Retrospective and operational history coverage
remain separate, and evaluation history remains frozen to development games.
No embargo or evaluation game can become history for another evaluation game.

## Honest statuses

`blocked-structural-thresholds-not-met` names every failed threshold and
recommends either more chronological evidence or broader player/pair/history
coverage. `structural-thresholds-met-not-fit-authorized` means only that the
declared structural guardrails passed. Both statuses retain blockers for an
unsealed holdout, unexecuted uncertainty methods, unestimated effective sample
size, and unfrozen feature transformations.

The deterministic display mapping is an in-memory operator view. It is not a
source-authenticating receipt, output artifact, or publication boundary.

## Current read-only observation

For the authenticated 2,023-game August corpus, the compatible eight-day split
contains 1,380 development games, 45 embargo games, and 598 evaluation games.
All volume, player/pair diversity, day, concentration, pair-overlap, and
retrospective-history guardrails pass. Three structural checks remain blocked:

- 237/598 evaluation games have both players represented in development
  (39.6321%, versus the 40% floor);
- 394/1,196 evaluation player-sides have operationally available development
  history (32.9431%, versus 40%); and
- 211/1,196 have a complete operational 10-game window (17.6421%, versus 20%).

The prescribed next action is outcome-blind expansion of earlier player,
opponent, and operational-history coverage. The observed near-boundary result
does not authorize lowering the preregistered threshold after inspection.
