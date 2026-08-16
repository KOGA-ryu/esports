# Locked retrospective player holdout

This workflow uses June and July 2026 as development data and August 2026 as a
chronological holdout. It is a **retrospective** lock: the content-addressed
seal proves which inputs and protocol this program used after the seal was
created, but it cannot prove that a human had never seen August results.

## Seal boundary

`seal-player-holdout` reads exact performance run IDs and requires analyzed
June--July game IDs to equal the complete member set of their explicitly
selected, validated Chess.com v3 bundles. Missing games, extra games, a changed
bundle, acquisition, engine configuration, feature snapshot, outcome, rating,
analysis time, or source-code digest fails closed.

The seal contains:

- half-open UTC windows `[2026-06-01, 2026-08-01)` and
  `[2026-08-01, 2026-09-01)`;
- every development game, observation, snapshot, run, bundle, and acquisition
  identity;
- exact engine and compiler provenance plus SHA-256 digests of the relevant
  implementation files;
- all development-only candidate metrics and the selected feature variant;
- both the development-only terminal-unapplied boundary and the expected
  fully eligible lineage at the first August game;
- the fixed metric/pass protocol and 10,000-replicate paired UTC-day bootstrap.

It contains no August game IDs, outcomes, forecasts, or scores. The seal ID is
a SHA-256 semantic identity over every field except the ID itself. `--write`
creates a mode-`0600` JSON file atomically and refuses overwrite.

```sh
probability-lab seal-player-holdout hikaru \
  --store work/hikaru.sqlite3 --config CONFIG_ID \
  --development-run-id JUNE_RUN_ID \
  --development-run-id JULY_RUN_ID \
  --development-bundle-id JUNE_BUNDLE_ID \
  --development-bundle-id JULY_BUNDLE_ID \
  --selected-model 'ablation_without:opponent_history' \
  --output work/hikaru-june-july-seal.json
```

The command is read-only by default. Add `--write` only after reviewing the
prospective seal ID and development candidate table. Repeat
`--development-run-id` for every exact batch; abbreviated examples above do
not imply that only two batches are sufficient. Repeat
`--development-bundle-id` for every declared development month; the seal
fails if those independent source bundles do not cover the complete window.

## Evaluation boundary

`evaluate-player-holdout` first reconstructs June--July and requires exact
agreement with the seal. It then compiles June through August together so the
first August forecast sees every eligible June--July result, while later
August forecasts may learn only from earlier completed August games. Equal-time
games cannot update each other.

Only two models run during this replay:

1. the fixed rating-only Davidson baseline;
2. the exact feature variant named by the seal.

No August ablation is computed. Reported Brier score, log loss, calibration,
forecasts, paired deltas, and bootstrap intervals contain August members only.
`--holdout-bundle-id` independently declares the exact August source snapshot;
it is never inferred from whichever analysis runs happened to be selected.

```sh
probability-lab evaluate-player-holdout \
  --store work/hikaru.sqlite3 \
  --seal work/hikaru-june-july-seal.json \
  --development-run-id DEVELOPMENT_RUN_ID \
  --holdout-run-id AUGUST_RUN_ID \
  --holdout-bundle-id AUGUST_BUNDLE_ID \
  --as-of 2026-08-16T00:00:00Z \
  --output work/hikaru-august-interim.json
```

Before `2026-09-01T00:00:00Z`, or without source evidence retrieved after that
boundary, the result is always `locked_retrospective_interim`. It cannot claim
a completed August holdout. An exact source snapshot may nevertheless have
complete analysis coverage for every August game available in that snapshot.

## Bootstrap and pass protocol

The paired bootstrap groups all games from one UTC day into an indivisible
block. It samples the observed number of days with replacement 10,000 times.
SHA-256 counter sampling is seeded by the seal ID and exact holdout evidence
identity; it does not use Python's ambient random generator. Fewer than two
days produces an explicit unavailable result.

The predeclared protocol requires at least 100 holdout games, exact source
coverage, better observed log loss, non-worse observed Brier score, and an
upper 95% bootstrapped log-loss-delta bound below zero. Interim reports can
show the checks but are never final evidence. All interpretations remain
descriptive; there is no significance, generalization, causal, betting, or
trading-edge claim.
