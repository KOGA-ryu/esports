# Chronological player-feature contract

This module turns resolved per-player game observations into supervised feature
rows for later probability models. It does not fit a model, run Stockfish, read
Chess.com, or claim that retrospective evidence was available live.

The public library seam is
`probability_lab.chronological_features`:

- `PlayerGameObservation` is the immutable upstream input.
- `FeatureCompilerConfig` freezes the performance vocabulary, rating policy,
  windows, and head-to-head prior.
- `compile_chronological_snapshots(...)` produces deterministic pregame rows.
- `model_feature_rows(...)` exposes immutable numeric and categorical inputs
  with the resolved label kept in a separate field.
- strict observation/snapshot JSONL readers and writers preserve the contract.
- `write_snapshot_parquet(...)` is an optional, fixed-schema export.

## Observation semantics

One `PlayerGameObservation` represents one game from one tracked player's
perspective. Its required facts are:

```text
source_game_id
tracked_player / opponent
color
event_start_utc
observed_at_utc
postgame_rating / opponent_postgame_rating
time_class / time_control
win / draw / loss
post-event numeric performance measurements
```

The source ratings are deliberately named `postgame_rating`. Chess.com archive
ratings appear to be the resulting ratings and are not evidence of a pregame
rating. The target game's source ratings are therefore never copied into its
own snapshot. A pregame rating is derived from the latest strictly eligible
observed rating, preferring the target time class. If none exists, the compiler
uses its versioned same-class internal Elo prior and replay policy.

Changing a target game's source ratings or Stockfish measurements cannot change
that game's feature values. Once that game is observed, those changes may
legitimately change later snapshots.

Performance measurement names are declared in `FeatureCompilerConfig` before
compilation. Undeclared metrics fail closed. A missing metric is not treated as
zero: every aggregate has a metric count and missing flag, while the placeholder
mean is zero only when the missing flag is one.

## Availability boundary

For target game `T`, an observation `H` is eligible exactly when:

```text
H.tracked_player == T.tracked_player
and H is not T
and H.observed_at_utc < T.event_start_utc
```

The strict inequality excludes a game whose result becomes available exactly
at the target start. A game that started earlier but was still in progress is
also excluded. Equal-start games are forecast independently and cannot update
one another. A later row may use both after both are observed.

Completion-time ties involving one player are rejected because “most recent”
source rating and rolling-window membership would otherwise require an invented
order. Duplicate logical observations, conflicting revisions, and inconsistent
two-player perspectives of one source game are also rejected.

History is ordered by observed time, event start, source game identity, and
versioned observation identity. The final two keys only stabilize order after
the ambiguity checks; they never resolve a same-player availability tie.

## Feature vocabulary

Target information contains:

- derived tracked-player and opponent pregame ratings;
- rating difference and Elo expected score;
- rating-history counts and source/fallback indicators;
- color as a numeric white indicator;
- color, time class, and time control as categorical model inputs.

History contains exact 10-, 50-, and 200-game windows with:

- count and explicit missing flag;
- mean score plus win, draw, and loss rates;
- mean residual from the historical game's own leakage-safe rating baseline;
- count, missing flag, and mean for every configured performance metric.

The same aggregates are built for target-time-class history and direct-opponent
history with configurable bounded windows. Head-to-head residual signal uses a
zero-centred prior:

```text
shrunk residual = sum(actual score - baseline expected score)
                  / (head-to-head count + prior strength)
```

The row records the count, prior strength, shrinkage weight, and shrunk value.
This keeps a two-game matchup from receiving the same weight as a large sample.

Every numeric output must be finite. Empty-history means use a finite zero
placeholder only alongside `missing = 1` and `count = 0`. Sparse classes such
as rapid remain visibly sparse rather than being silently pooled with blitz or
bullet.

## Identity and interchange

Observation, compiler, and snapshot identities are SHA-256 semantic identities
whose prefixes and payloads include their v1 contract. A snapshot commits to:

- the target observation identity and separated outcome label;
- the exact compiler configuration;
- ordered eligible-history observation identities;
- the source-rating/internal-replay observation identities used for the derived
  pregame ratings;
- the complete numeric feature mapping.

JSONL parsing rejects duplicate keys at every nesting level, non-finite JSON,
unsafe integer magnitude, unsupported or missing fields, excessive lines,
records, or total bytes, duplicate logical records, and identity mismatches.
Exports are deterministic and refuse to overwrite an existing path.

Parquet is not a core dependency. The optional writer imports PyArrow only when
called and creates no output if PyArrow is absent. It refuses mixed compiler
identities and writes one fixed v1 schema containing scalar audit fields, a
history-identity list, and a string-to-float feature map. It also refuses to
overwrite an existing path.

## Limitations

- Source adapters must prove what `observed_at_utc` means; this compiler cannot.
- Historical archive timestamps do not prove a forecast existed in real time.
- The internal Elo fallback is a declared reproducible prior, not ground truth.
- Source postgame ratings can reflect platform-specific rating rules and pools.
- Performance measurements remain numeric upstream facts; no chess vocabulary
  or language-model interpretation is introduced here.
- Rows are correlated within players, sessions, opponents, and time classes.
  Downstream confidence intervals and validation splits must respect that.
- Severe time-class imbalance must be reported by the modeling lane rather than
  repaired here with implicit resampling or pooling.
