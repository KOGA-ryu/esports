# Retrospective player probability study

This lane asks one bounded research question: do numeric facts derived from a
player's completed games improve retrospective W/D/L probabilities over a
transparent rating-only baseline? Hikaru Nakamura's public Chess.com archive is
the initial corpus. The reusable result is the evidence, chronology, modeling,
and evaluation workflow—not a chess-playing feature or a trading strategy.

## Evidence boundary

Every game must come from one exact, validated Chess.com strict-v3 month
bundle. A selected lineage retains the bundle ID, JSON and PGN acquisition IDs,
both source-retrieval times, parser and trust-contract versions, stable source
game ID, canonical URL, normalized mainline, and content-addressed raw hashes.
The JSON and PGN views must agree before the game can authorize analysis.

Corrections never replace earlier evidence. If a month has corrected or
re-observed members, the operator must select the intended `bundle_id`,
`json_acquisition_id`, or `pgn_acquisition_id` explicitly. Ambiguous lineages
fail closed; a study cannot silently move to a newer version.

Stockfish runs locally and only after the complete selected JSON/PGN evidence
has been revalidated. The fixed engine contract records the executable path and
SHA-256, engine identity, adapter version, one-thread setting, node and hash
budgets, WDL thresholds, and winning threshold. For an N-ply game, the engine
must preserve all N+1 positions and all N move transitions. A batch is rejected
before engine startup when it would exceed 5,000 requested positions.

Engine output is post-game measurement evidence. It does not become a
forecast, explanation, or chess vocabulary by itself.

## Time and leakage boundary

Chess.com archive ratings are treated as resulting/postgame observations. The
target game's archive rating and Stockfish measurements must never predict that
same game. They may contribute only to a strictly later game whose start is
after their observation boundary.

Chronological snapshots are compiled from past-only history. The initial study
uses pregame color plus lagged same-time-class form and engine-performance
aggregates, including score, WDL loss, severe-error rate, missed-win rate, and
shrunk head-to-head history. Missing history remains explicit. Equal-time or
still-in-progress games cannot train one another.

Two availability timestamps remain distinct:

- `retrospective_features_eligible_at_utc` is the completed game's end time,
  the earliest counterfactual time at which its post-game facts could exist.
- `features_available_at_utc` is the actual later local analysis time and must
  not precede either source retrieval.

The walk-forward experiment uses the first timestamp to test a clearly labeled
counterfactual historical workflow. It does not claim that the archive or
Stockfish evidence was actually captured at that time.

## Models and selection

The baseline is an internal Davidson draw-aware Elo model. Its ratings start
from declared priors and update only after an observed result becomes eligible;
Chess.com archive ratings do not enter the same-game baseline.

The enriched model is an online three-class softmax residual model over the
baseline log probabilities. It standardizes and learns from prior eligible
rows only. Forecasts are created before each outcome update, and feature-family
ablations use the same chronology.

Research reads require exact `run_id` selection through
`PerformanceDatasetSelection`. Selected run IDs bind the strict source lineage,
Stockfish configuration, games, positions, transitions, and recording time.
The adapter caps one player study at 2,000 rows; larger investigations must be
partitioned deliberately rather than consumed implicitly.

## Practical command sequence

Commands are read-only or dry-run by default. First plan a bounded engine batch
without starting Stockfish or writing evidence:

```sh
probability-lab analyse-chesscom-performance hikaru \
  --store work/hikaru.sqlite3 \
  --acquisition JSON_ACQUISITION_ID \
  --bundle BUNDLE_ID \
  --engine /absolute/path/to/stockfish \
  --game-offset 0 --max-games 50
```

Run that exact batch only with the explicit engine-write switch, then inspect
the returned configuration and run identities:

```sh
probability-lab analyse-chesscom-performance hikaru \
  --store work/hikaru.sqlite3 \
  --acquisition JSON_ACQUISITION_ID \
  --bundle BUNDLE_ID \
  --engine /absolute/path/to/stockfish \
  --game-offset 0 --max-games 50 --run-engine

probability-lab performance-status \
  --store work/hikaru.sqlite3 --config CONFIG_ID --run-id RUN_ID
```

Compare only explicitly selected evidence. Printing the comparison remains
read-only; creating an artifact requires `--write` and refuses overwrite:

```sh
probability-lab compare-player-research hikaru \
  --store work/hikaru.sqlite3 \
  --config CONFIG_ID --run-id RUN_ID \
  --output work/hikaru-player-study.json

probability-lab compare-player-research hikaru \
  --store work/hikaru.sqlite3 \
  --config CONFIG_ID --run-id RUN_ID \
  --output work/hikaru-player-study.json --write
```

Repeat `--run-id` only when intentionally combining exact batches. For a
corrected month, rerun with its newly selected lineage and keep the earlier
report; do not reinterpret an old run as if it used the correction.

## Interpretation

Reports are descriptive and predictive diagnostics: W/D/L forecasts, Brier
score, log loss, calibration summaries, chronological blocks, ablations,
coverage, and exact lineage. A lower retrospective loss may justify another
predeclared validation experiment. It does not establish causality,
independence, statistical significance, live availability, generalization,
profitability, a market edge, or transfer to stock data.
