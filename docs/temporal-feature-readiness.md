# Temporal Feature Readiness v1

`chess-temporal-feature-readiness-audit-v1` is a read-only structural audit of
the canonical temporal SQLite store. It establishes which player-relative
decision histories are strictly prior and observable. It does not construct
feature vectors, training rows, a development/holdout split, or a model.

## Fixed policy

The default policy aligns with the existing
`chronological-player-features-v1` rolling windows of 10, 50, and 200 prior
games. Same-normalized-control/same-color and same-opponent readiness limits
are explicit policy fields, both defaulting to 200 games. They are
content-addressed scientific choices, not hidden CLI flags.

Retrospective history requires the prior game to end strictly before the
target game starts. Operational history additionally requires the prior
game end and one retained lineage's authenticated temporal and move evidence
to all be available strictly before the target
start. Equality and future evidence are excluded. Earlier decisions from the
target game are not counted as pregame player history.

## Audit output

The audit reports:

- exact game, lineage, decision, player, pair, control, color, phase, and clock
  coverage;
- target-side counts with any prior history and each 10/50/200-game
  window, separately for all-history and same-control/same-color history;
- separate retrospective and operational counts;
- same-opponent and same-control/same-color policy-limit coverage;
- chronology days plus player/pair concentration and HHI; and
- blockers for dependence policy, effective sample size, transformations,
  normalization, sealed holdout binding, and training-row construction.

The store schema contains no results, ratings, engine evaluations, move-quality
values, probabilities, or holdout membership. The query engine does not read
or recreate any of them. Raw decision count is explicitly not effective sample
size, and the audit can never unlock fitting or a split.

## CLI

```sh
python -m probability_lab audit-cohort-temporal-feature-readiness \
  /absolute/path/to/analysis-manifest.json \
  /absolute/private/mode-0700-work-directory
```

The work directory is only a pinned authority carried by the in-memory store
plan. The command performs one authenticated source/store replay and writes no
SQLite or JSON artifact. Public audit IDs, mappings, and canonical rendering
perform a fresh complete replay and reject forged DTOs.
