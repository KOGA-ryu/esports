# Persisted evidence to player profiles

## Scope

`probability_lab.profile_adapter` is the read-only boundary between the
persisted performance/move/classification ledgers and
`PlayerProfileObservation`. It emits the selected run owner's perspective
only. An opponent named in one row is not presented as having a complete
profile; build that player's history from exact runs collected for that player.

The adapter does not run Stockfish, classify new games, migrate a database,
write an output store, select a newest row, fit a model, or predict a result.
The `profile-chess-analysis` CLI exposes a compact read-only batch summary; it
does not serialize or persist the full observation objects.

## Public API

```python
batch = read_player_profile_observations(
    database_path,
    selection=ProfileAdapterSelection(
        source_run_ids=tuple(sorted(run_ids)),
        tracked_username="player-name",  # stripped and casefolded
        expected_engine_config_id=engine_config_id,
        move_vocabulary_id=move_vocabulary_id,
        opening_corpus_id=opening_corpus_id,
        expected_rated=True,
    ),
    opening_book=exact_opening_book,
    bounds=ProfileAdapterBounds(
        max_runs=4,
        max_games=400,
        max_moves=50_000,
        max_positions=60_000,
        max_opening_rows=20_000,
        max_groups=10_000,
    ),
)
```

The result contains the exact selection, versioned metric vocabulary, a v2
game-level rated partition, the complete verified lineage, the admitted
lineage, and chronological observations. It is directly consumable by
`compile_player_profile` with a matching `PlayerProfileConfig`.

The compact command-line seam is:

```sh
probability-lab profile-chess-analysis player-name \
  --store work/player.sqlite3 \
  --run-id EXACT_RUN_ID \
  --engine-config EXACT_ENGINE_CONFIG_ID \
  --rated
```

Use `--unrated` instead of `--rated` to admit explicitly unrated games. Both
are deliberate and mutually exclusive. A source run may contain both statuses;
the output observations contain only the requested status while the partition
retains every verified include/exclude decision.

## Admission contract

Admission proceeds fail-closed:

1. The existing descriptive auditor reconstructs the exact selected source,
   performance, move, and classification rows in one read transaction.
2. The performance migration and both move/classification v1 schemas and v2
   insert-guard migrations must be recorded.
3. All selected games must use the caller-pinned single engine, move
   vocabulary, opening corpus, and tracked player. Rated status is evaluated
   per game only after complete verification.
4. Every performance game must resolve to exactly one move-evidence row and one
   classification-evidence row. Duplicate games across selected runs fail.
5. The exact opening book must reproduce the stored positions, classification,
   paths, and record snapshots.
6. Performance positions/transitions, move facts/labels, classification
   positions, source identities, fingerprints, and semantic IDs must agree.
7. Move and classification derivation must be at or after both complete source
   retrieval and the selected performance run's recording timestamp.
8. Only after steps 1-7 succeed for every game does
   `fully-verified-game-rated-partition-v2` include games whose exact `rated`
   value matches `expected_rated` and exclude the rest.

The adapter uses SQLite read-only/query-only transactions. It creates no
database, migration, journal, report, or work artifact.

## Exact rated partition

`ProfileObservationBatch.rated_partition` is an immutable
`ProfileGameRatedPartition`. It records:

- the exact selection and whole-run descriptive `verification_report_id`;
- every selected run ID;
- exact verified, included, and excluded counts;
- exact included and excluded game IDs; and
- one canonical entry per verified game with run ID, game ID and fingerprint,
  complete verified-lineage ID, actual/expected rated booleans, and the closed
  decision status `included-rated-status-match` or
  `excluded-rated-status-mismatch`.

`verified_lineage` contains every partition game, including excluded games.
The backwards-facing `lineage` and `observations` contain only included games.
The batch validator requires the partition to cover the complete verified
lineage and the admitted lineage to equal its inclusion set, so dropping an
excluded entry or substituting a forged lineage fails closed. A run with zero
matching games can therefore return an honest empty observation tuple while
retaining its full verified exclusion ledger.

`partition_id` and each `entry_id` bind all of these decisions. Public
`to_mapping()` methods return complete deterministic JSON-compatible records;
artifact writers do not need to inspect private fields or reconstruct IDs.

## Operational availability and leakage

Every observation is postgame evidence. Its `observed_at_utc` is the exact
maximum of:

- game end;
- JSON source retrieval;
- PGN source retrieval;
- performance-run recording;
- move-evidence derivation; and
- classification-evidence derivation.

All six inputs, the computed maximum, and
`all-postgame-inputs-observed-v1` are bound into the profile lineage,
source-record ID, and batch ID. Identical chess facts that became operationally
available at different times therefore remain different profile records.

Downstream compilation must retain the strict rule
`observation.observed_at_utc < target.event_start_utc`. Equality is excluded.
Compiler v2 first places every observation whose `event_id` equals the target
event into an immutable same-event exclusion partition, regardless of the
supplied target timestamp. Its exact count, IDs, and objects are validated in
the snapshot, so shifting the target start time cannot admit the target game's
own result, opening, or engine facts into its pregame profile. The snapshot ID
deliberately binds only the safe excluded-row reference, not excluded postgame
outcomes or metrics; changing an excluded outcome changes its observation ID
but does not turn it into model input or change the pregame snapshot identity.

Chess.com's persisted rating fields are named and validated as postgame
observations. V1 emits no `RatingEvidence`: it cannot honestly claim those
values existed before the game. A future lagged-rating adapter needs separately
persisted operational provenance and a new versioned contract.

## Metric vocabulary

Every numeric cell uses `numerator-over-denominator-v1`, the literal formula
`numerator / denominator`, and `arithmetic-mean-v1` in the profile compiler.
The v1 priors are uncalibrated range midpoints (`0.5`), not empirical claims.
Changing priors, formulas, engine, move vocabulary, opening corpus, buckets, or
status policy produces a new metric-vocabulary ID.

| Metric | Numerator | Denominator | Unit | Direction |
|---|---|---|---|---|
| `mean_wdl_loss` | sum of mover-perspective WDL loss millionths | player moves × 1,000,000 | WDL expectation-loss share | lower is better |
| `inaccuracy_rate` | moves labelled exactly `inaccuracy` | eligible player moves | events per eligible move | lower is better |
| `mistake_rate` | moves labelled exactly `mistake` | eligible player moves | events per eligible move | lower is better |
| `severe_error_rate` | moves labelled exactly `severe` | eligible player moves | events per eligible move | lower is better |
| `best_move_agreement_rate` | played moves equal to the stored engine best move | eligible player moves | events per eligible move | higher is better |
| `missed_winning_advantage_rate` | moves whose persisted flag is true | eligible player moves | events per eligible move | lower is better |
| `missed_forced_mate_rate` | moves whose persisted flag is true | eligible player moves | events per eligible move | lower is better |
| `advantage_conversion_rate` | one for success, zero for failure | one eligible player-game opportunity | successes per eligible game | higher is better |
| `recovery_rate` | one for success, zero for failure | one eligible player-game opportunity | successes per eligible game | higher is better |
| `punishment_rate` | one for success, zero for failure | one eligible player-game opportunity | successes per eligible game | higher is better |

First-error timing, centipawn loss, percentiles such as P90, and distribution
summaries are deliberately excluded from the initial profile vocabulary.

### Buckets

The seven phase tokens are distinct:

- `board-opening`, `board-middlegame`, `board-endgame` use the deterministic
  classification of the position before the move;
- `moves-1-10`, `moves-11-20`, `moves-21-40`, `moves-41-plus` use the persisted
  full-move number, where `move_number = (ply + 1) // 2`.

Each player move contributes once to a board-phase cell and once to a
move-range cell. Those two views are intentionally correlated, not independent
features. Later calibration may select only board phases or otherwise reduce
the correlated set; doing so requires a new model/config identity, not a silent
vocabulary edit.

### Missing and not applicable

Numeric zero is emitted only for an observed numerator of zero with a positive
denominator. It is never substituted for missing or inapplicable evidence.

- A bucket with no player moves is `NOT_APPLICABLE` with
  `bucket-has-no-player-moves` and no numeric fields.
- A bucket containing any move without a stored engine best move makes its
  complete best-move-agreement cell `MISSING` with
  `one-or-more-engine-best-moves-unavailable`; available moves are not silently
  used as a partial denominator.
- WDL, severity, missed-advantage, missed-mate, label, or phase misalignment is
  corrupt evidence and fails the adapter. Those facts are mandatory in the v1
  persisted contracts, so the adapter does not invent a missing value.
- An opportunity success or failure is `OBSERVED` over denominator one.
- An opportunity that was not triggered is `NOT_APPLICABLE` with
  `opportunity-not-triggered`.
- A persisted missing opportunity is `MISSING` with its closed upstream reason,
  currently `source_fact_unavailable`.

The profile compiler aggregates these as an arithmetic mean of per-game
quotients. It does **not** pool move numerators and denominators across games;
long games and short games therefore receive equal game-level weight. A pooled
move estimator would be a different aggregation contract.

## Opening evidence

Opening is typed categorical evidence, not a numeric metric.

- `classified` retains a cross-game-stable path of semantic nodes, each binding
  the exact classified position and its exact opening-record IDs;
- `unknown` carries `opening-classification-unknown` and no path; and
- `ambiguous` carries `opening-classification-ambiguous` and no chosen path.

The opening-vocabulary ID binds the exact corpus, classifier, and terminal-path
policy. No ambiguous label is guessed and no unknown opening is mapped to a
default category.

## Bounds and identity

Run, game, move-shaped row, position, opening-row, and descriptive-group limits
are caller-selected under fixed hard ceilings and checked before large result
allocation. Per-game evidence retains the upstream 700-ply ceiling. Public
selection, vocabulary, lineage, and batch dataclasses validate their own exact
shape and semantic identities; repeated games, events, measurement cells, or
path nodes fail closed.

The exact opening corpus is indexed once per selected batch. Each game's
classification is still replayed and checked against that exact book, while
record lookup is linear in corpus size plus the selected evidence rather than
rebuilding the full corpus index for every game.

`ProfileObservationBatch.batch_id` binds the selection, bounds, metric
vocabulary, v2 rated-partition ID, complete verified operational lineage IDs,
admitted lineage IDs, and resulting observation IDs. The established
`profile-observation-batch-v1` prefix remains for consumer compatibility; its
identity payload now also binds the explicit v2 sub-contract.

## Local acceptance

On 2026-08-16, a disposable copy of the existing Hikaru evidence store derived
and adapted the first exact 50-game performance run. The result contained
2,600 metric cells, 40 wins, 6 draws, 4 losses, 24 White games, and 26 Black
games. Repeating the profile command left the copied SQLite bytes, size, and
mtime unchanged. The authoritative store remained byte-identical at SHA-256
`e53308c734eb31313ef5b18bd2bbde894464e231b68463015302c4ab90ee5b69`.
That acceptance predates the v2 rated-partition identity addition, so its old
batch ID is intentionally not presented as the current partition-bound ID.

The operational availability window began in August when the derived evidence
was actually recorded, not at the June game dates. This acceptance therefore
proves exact replay and adapter behavior; it is not a claim that these features
were available for historical June forecasts.
