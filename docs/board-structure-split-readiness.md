# BoardStructure split readiness

`board_structure_split_readiness.py` is the first outcome-blind diagnostic over
the complete BoardStructure descriptive corpus. It prepares the authenticated
source replay once, derives every fixed target chunk once, and evaluates one
explicit chronological development/embargo/evaluation proposal in memory.

The default diagnostic reserves the final four observed UTC days for
evaluation and the immediately preceding UTC day as an embargo. Earlier days
form development. This is a visible planning policy, not a sealed holdout. The
evaluation histories are frozen to strictly-prior development games only;
embargo and evaluation games cannot become evaluation history. Retrospective
and operational availability clocks remain separate.

The summary reports:

- exact game, player-game, player, unordered-pair, and UTC-day populations;
- largest-cluster shares and HHI concentration for players, pairs, and days;
- player and pair overlap between development and evaluation;
- strictly-prior history availability for the selected rolling window;
- observed, not-applicable, and missing-history support for all 39 raw
  BoardStructure measurements; and
- raw observed-value variation inside development and evaluation.

Measurement values are calculated from summed numerators and denominators by
the existing prior-history implementation. Per-game ppm values are never
averaged. Positive-opportunity zero remains an observed zero; absence of metric
opportunity remains typed `not_applicable`; absence of strictly-prior history
remains `missing_history`.

The concentration-equivalent cluster count is the reciprocal of the reported
HHI, expressed in thousandths. It is a descriptive concentration transform,
not an effective sample size and not evidence of independence.

This module does not use outcomes or ratings, qualify features, estimate an
effective sample size, freeze a dependence estimator, seal a holdout, fit a
model, emit probabilities, or score a matchup. Its display mapping is a plain
deterministic calculation result and does not independently authenticate the
source replay or act as a publication format.
