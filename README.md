# Esports Probability Lab

An offline, evidence-first probability research project. Milestone 1 uses chess
as a clean calibration test bed while keeping the domain, model interface,
forecast ledger, evaluation, and CLI reusable for later esports adapters.

This is research and education software, **not gambling advice**. The included
synthetic games demonstrate mechanics only. They do not establish predictive
quality, profitability, or an edge over any market.

## What works

- Strict Python 3.11+ typed domain objects for competitors, events, immutable
  pre-match snapshots, W/D/L forecasts, and outcomes.
- A documented forecast-before-update boundary with UTC-only timestamps.
- A configurable Davidson draw-aware Elo baseline. Initial rating, rating
  scale, update factor, white/side-A advantage, and draw parameter are explicit.
- Chronological backtesting from local PGN files. Internal ratings use only
  earlier resolved matches; declared PGN Elo is retained as evidence but does
  not silently enter the baseline model.
- An append-only SQLite authority for source observations, exact feature
  snapshots, forecasts, outcomes, and individual evaluation records.
- Deterministic multiclass Brier score, bounded log loss, accuracy, and
  fixed-bin one-vs-rest calibration summaries.
- Read-only PGN inspection, report, and forecast-ledger commands.
- Network-free deterministic tests and a freely authored synthetic fixture.

## Quick start

No runtime dependency beyond Python 3.11 is required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
probability-lab inspect-pgn tests/fixtures/synthetic_games.pgn \
  --source-id synthetic-fixture-v1
```

Run an offline backtest into an explicit store:

```sh
probability-lab backtest-pgn tests/fixtures/synthetic_games.pgn \
  --source-id synthetic-fixture-v1 \
  --store work/chess-lab.sqlite3 \
  --initial-rating 1500 \
  --rating-scale 400 \
  --k-factor 20 \
  --side-a-advantage 35 \
  --draw-parameter 0.6
```

Read the derived report and exact forecast ledger:

```sh
probability-lab report --store work/chess-lab.sqlite3 --bins 10
probability-lab show-ledger --store work/chess-lab.sqlite3
```

`inspect-pgn`, `report`, and `show-ledger` do not create a database. A missing
read-only store is an error. Replaying the identical backtest is idempotent;
redefining an existing identity with different evidence fails closed.

Run the deterministic gate:

```sh
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -v
git diff --check
```

## PGN input contract

Milestone 1 intentionally accepts a narrow local format. Each game must contain
non-empty `Event`, `Site`, `Round`, `White`, `Black`, `WhiteElo`, `BlackElo`,
`Result`, `UTCDate`, and `UTCTime` headers. Dates and times must be exact UTC
values (`YYYY.MM.DD` and `HH:MM:SS`); unknown components are rejected. Only
resolved `1-0`, `1/2-1/2`, and `0-1` results are accepted.

Because ordinary PGN does not provide a trustworthy result-publication time,
the strict fallback records the outcome at the event timestamp but enforces a
same-event **forecast first, outcome second** sequence. Different games sharing
one timestamp are rejected rather than guessed into an order. This is a
retrospective simulation contract, not proof that a forecast existed live.

See [architecture](docs/architecture.md), the
[no-lookahead contract](docs/no-lookahead.md), and the
[model card](docs/model-card.md). A read-only review of the user's existing
ParlAWL chess application is recorded in
[ParlAWL integration notes](docs/parlawl-integration-notes.md); no code, cache,
credential, or live service was imported.

## Deliberate non-goals

No live odds, wagering, money movement, market comparison, Discord alerts,
esports API, AI analysis, crawling, UI, roster/map/patch features, or downloaded
chess corpus is included. Market probabilities, when introduced in a future
milestone, must remain separate from model probabilities.
