# Move-analysis vocabulary v1

## Scope and trust boundary

This layer translates one complete `PerformanceGameAnalysis` into reproducible
move facts. It is retrospective, postgame evidence. It is never eligible for a
forecast issued before the source game ended, both Chess.com observations were
retrieved, and the upstream Stockfish analysis was recorded.

The adapter does not run Stockfish or parse PGN. The authority remains the
strict Chess.com JSON/PGN bundle and complete fixed-node performance analysis.
The adapter re-derives the upstream transitions under the supplied
`PerformanceEngineContract` before accepting them.

The current vocabulary does **not** claim to identify an opening, game phase,
pawn structure, time pressure, tactical difficulty, or intent. Those require
separately versioned classifiers or additional source evidence.

## Versioned parameters

`MoveVocabularyParameters` is content-addressed as a `move-vocabulary-v1` ID.
Its defaults are:

| Parameter | Default | Exact use |
| --- | ---: | --- |
| inaccuracy WDL loss | 25,000 | Lower bound of `inaccuracy` |
| mistake WDL loss | 50,000 | Lower bound of `mistake` |
| severe WDL loss | 100,000 | Lower bound of `severe` |
| first-error WDL loss | 100,000 | Qualifying threshold for the first-error fact |
| winning expectation | 750,000 | Conversion and punishment opportunity threshold |
| losing expectation | 250,000 | Recovery opportunity threshold |
| recovered expectation | 500,000 | Recovery resolution threshold |
| punishment error loss | 100,000 | Opponent error threshold |

All probability-like integers are millionths. Winning and losing thresholds
must be symmetric, and the recovery threshold must lie strictly between them.
Changing any parameter creates a new vocabulary and a new evidence set. It does
not rewrite an old label.

## Player perspective

For a position with Stockfish WDL per-mille values `win`, `draw`, and `loss`, a
player's expected score is:

```text
(2 * player_win + draw) * 500 millionths
```

For Black, `player_win` is Stockfish's White-loss component. A move's WDL loss
is exactly:

```text
max(0, expected_before - expected_after)
```

An improving move therefore has zero loss; it never receives a negative error.
The adapter preserves the upstream expected scores and loss rather than
recomputing engine evaluations.

## Raw move facts and missing values

Each move retains its source game, ply, full-move number, mover, exact player and
opponent usernames, UCI move, before/after position identities, expected scores,
WDL loss, centipawn loss, and upstream missed-advantage/mate flags. Each raw
position retains the exact FEN, WDL, score kind, centipawn or mate score, engine
counters, best move, and PV.

Centipawn loss is present when both adjacent positions carry numeric centipawn
scores. This includes Stockfish's exact terminal-draw score of zero. If either
side is a mate score without centipawns, the value is null and the closed
missing reason is `non_centipawn_transition`. Null is never converted to zero.
A future unavailable fact must use the distinct
`source_fact_unavailable` reason and `missing` status; strict v1 derivation has
complete WDL evidence and does not manufacture such rows.

## Derived move labels

Severity intervals are closed on the lower bound:

```text
none        [0, 25,000)
inaccuracy  [25,000, 50,000)
mistake     [50,000, 100,000)
severe      [100,000, 1,000,000]
```

`first_error_eligible=true` means exactly: this move crosses the configured
first-error threshold and no earlier move by that same player in the complete
game crossed it. It does not mean “first move outside opening preparation.”

`played_engine_best_move` compares the played UCI move with the fixed-node best
move from the immediately preceding position. It is descriptive evidence under
that engine configuration, not a claim that the move is uniquely best.

## Player-game facts

Every game produces one row for each of three fact kinds and each color. Status
is `success`, `failure`, or `not_applicable`; null trigger fields under
`not_applicable` are semantically different from zero.

### Advantage conversion

- Eligible at the earliest non-terminal evaluated position where the player's
  expected score is at least the winning threshold.
- Success when that player ultimately wins the resolved game; otherwise
  failure.
- A terminal mate/draw position is an outcome, not a new opportunity. A final
  non-terminal board after resignation, timeout, or draw agreement remains an
  evaluated opportunity.

### Recovery

- Eligible at the earliest non-terminal evaluated position where the player's
  expected score is at or below the losing threshold.
- Success at the first later evaluated position, including a terminal
  position, where expectation reaches the recovered threshold.
- Failure resolves at the final position if no such recovery occurs.

### Punishment

- Eligible at the earliest opponent move whose WDL loss crosses the punishment
  error threshold and after which the player's expectation reaches the winning
  threshold.
- Success when the player ultimately wins; otherwise failure.

These are deterministic operational definitions. They do not establish a
causal explanation for a result.

## Append-only storage

`MoveEvidenceStore` adds migration
`2026-08-16-move-analysis-evidence-v1` to an existing performance evidence
database. It creates separate append-only tables for:

- vocabulary configurations;
- evidence-set provenance;
- exact raw positions;
- exact raw moves;
- derived move labels; and
- player-game facts.

Before any insert, `record()` starts one write transaction and exactly compares
the complete source run, game fingerprint, source identities, engine config,
analysis time, every position, and every transition with the current upstream
performance tables. Missing or changed upstream rows abort the transaction with
zero partial fact rows. Each consumed performance-v1 row must also reproduce its
original `performance-row-v1` content hash. The engine row is reconstructed as a
full `PerformanceEngineContract`, and its semantic `config_id` must match; a
rehashed redefinition is rejected. The maximum materialized game is 700 plies
and 701 positions.

Every integer in the public move objects is an exact Python `int`; booleans and
integral floats are rejected before semantic hashing or SQLite insertion.

Identical replay is idempotent. `evidence_id` excludes the operational
derivation timestamp, while the stored row hash commits to the first recorded
timestamp. A corrected source run or different vocabulary receives a new
identity and is stored alongside the old evidence.

`read_move_game_evidence()` verifies all locally preserved row hashes,
content-addressed identities, row counts, null semantics, and deterministic
derivations. It returns the append-only snapshot; it does not claim that the
separately stored upstream tables still exist unchanged after recording.

## Library seam

No CLI or automation policy is implied by this milestone. A later orchestrator
can use the typed seam directly:

```python
evidence = derive_move_game_evidence(
    performance_game_analysis,
    source_run_id=performance_run_id,
    engine_contract=performance_engine_contract,
    derived_at_utc=analysis_completed_at,
)
counts = MoveEvidenceStore(database_path).record(evidence)
```

The analysis-completion clock supplied to `derived_at_utc` must not predate the
upstream run's recorded time or either source retrieval.
