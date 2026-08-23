# Deterministic synthetic matchup experiment

`synthetic-matchup-experiment-corpus-v1` lets the prospective matchup workflow
be exercised now without claiming that future games occurred. It consumes one
validated `ProspectiveMatchupExperimentSeal` and one explicit,
content-addressed `SyntheticMatchupSimulationPolicy`. It reads no Chess.com
source, PGN, engine output, SQLite store, model artifact, or holdout.

The emulator is deliberately positioned at the pregame feature boundary. It
does not generate fake move trees or run Stockfish to rediscover invented
features. A small legal-PGN integration fixture can test the source adapter
separately; thousands of synthetic statistical rows do not need that expense.

## What is generated

For each sealed player, a SHA-256-derived latent rating and one latent trait per
sealed feature are fixed by the simulation policy. Development and evaluation
games then use a balanced, hash-ordered round robin. Colors alternate within a
pair, and event starts are placed at unique interior seconds of the exact
sealed UTC windows.

Each row retains:

- exact synthetic game, event, player, and unordered-pair identities;
- event start, game end, label time, and strictly earlier pregame availability;
- latent ratings, separately nullable observed ratings, and typed
  observed/missing rating states;
- compact rolling player-history identities and exact prior player/pair counts;
- typed observed, insufficient-history, and synthetic-missing history states;
- latent and observable fixed-point feature values;
- latent rating-only baselines, separately nullable observable baselines, and
  full-oracle W/D/L probabilities in integer ppm;
- one outcome sampled by a versioned SHA-256 inverse-CDF rule.

Development history carries forward into evaluation, and earlier evaluation
games may contribute to later pregame history. Same-time and future evidence
never qualifies as pregame. The generator accepts no external outcome input,
so labels cannot alter scheduling, colors, features, or missingness.

All arithmetic retained in canonical output is integer/fixed-point. The
standard 28-player rehearsal with 1,000 development and 500 evaluation games
produces a roughly 4.6 MB canonical corpus and covers all 378 possible
unordered pairs. On the acceptance machine it builds and validates in about a
second; the CLI emits only a small coverage/hash summary and writes nothing.

## Claim boundary

The corpus contains synthetic evaluation outcomes in plain view. Therefore it
is neither a sealed holdout nor empirical validation. Its mapping explicitly
reports:

- `artifact_is_synthetic: true`;
- `real_match_outcome_evidence_retained: false`;
- `holdout_validation_receipt_retained: false`;
- `model_fit_artifact_retained: false`;
- `production_forecast_eligible: false`;
- `synthetic_truth_may_not_be_reported_as_empirical_evidence: true`.

Coverage includes raw row counts, W/D/L counts, missing rating/history sides,
players, pairs, event days, largest player/pair shares, and player/pair HHI.
Raw N is never relabeled effective N. A separate rehearsal-readiness mapping
recomputes the seal's player, pair, event-day, concentration, and feature
availability thresholds against the synthetic development split. Its status
remains `synthetic-rehearsal-only` even when every structural gate passes, and
it always retains the visible-outcome, no-real-evidence, and unknown-effective-N
scientific blockers.

The purpose of known latent truth is later software validation: a synthetic
fitter adapter can check coefficient recovery, calibration, power, missing-data
behavior, and dependence corrections against a known data-generating process.
Those results will remain synthetic even if the recovery is excellent.

## Typed API

```python
import hashlib

from probability_lab.synthetic_matchup_experiment import (
    build_synthetic_matchup_experiment_result,
    default_synthetic_matchup_simulation_policy,
)

policy = default_synthetic_matchup_simulation_policy(
    prospective_seal,
    seed_sha256=hashlib.sha256(b"reviewed-rehearsal-v1").hexdigest(),
    development_game_count=1_000,
    evaluation_game_count=500,
)
result = build_synthetic_matchup_experiment_result(prospective_seal, policy)
```

The default factory merely constructs a complete typed policy; its seed,
counts, probabilities, missingness rates, feature coefficients, schedule, and
sampler are all serialized into the policy ID. Callers may instead construct a
reviewed policy directly.

Every public corpus ID, mapping, render, parser, and result performs complete
deterministic replay from the retained seal and simulation policy. Unknown
fields, changed outcomes, changed coverage, forged DTOs, duplicate keys,
floats, nonfinite values, oversized integers, deep JSON, and noncanonical bytes
fail closed.

## CLI

Both inputs must be canonical, direct, single-link, mode-`0600` files:

```sh
python -m probability_lab simulate-chess-matchup-experiment-v1 \
  --seal /absolute/private/prospective-matchup-seal.json \
  --policy /absolute/private/synthetic-simulation-policy.json
```

There is intentionally no `--write`, `--fit`, `--score`, engine, database, or
network switch. The command prints a path-private dry-run summary containing
the replayed corpus ID, SHA-256, byte count, features, coverage, and synthetic
claim boundary.
