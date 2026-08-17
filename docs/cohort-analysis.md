# Automated chess cohort analysis

`automate-chess-cohort` is the bounded, resumable operator for analyzing one or
more public Chess.com players under one exact Stockfish and vocabulary contract.
It replaces manual copying of bundle IDs, game offsets, run IDs, and derived
evidence commands.

The command is dry-run by default. It advances only the phases whose explicit
permission flags are present:

1. resolve exact source months;
2. freeze the resolved source manifest;
3. freeze the analysis manifest;
4. resume pending complete-position Stockfish batches;
5. derive move and opening evidence;
6. create per-player descriptive reports and one cohort coverage report.

The source and analysis manifests are written before Stockfish starts. Live
resolution first fsyncs the exact archive acquisition and ordered month list,
then fsyncs one verified month checkpoint before advancing to the next month.
After the archive-selection checkpoint exists, a retry never asks which
corrected month is now “latest” and never refetches a completed month.

## Automation spec

The editable spec has exact top-level keys:

```json
{
  "contract_version": "chess-cohort-automation-spec-v1",
  "cohort_key": "hikaru-magnus",
  "resolved_sources_path": "/ABS/work/hikaru-magnus-sources.json",
  "frozen_manifest_path": "/ABS/work/hikaru-magnus-analysis.json",
  "output_directory": "/ABS/work/reports",
  "source_intent": {
    "contract_version": "chess-cohort-source-intent-v1",
    "players": [
      {
        "username": "hikaru",
        "store_locator": "/ABS/work/hikaru.sqlite3",
        "live_latest_months": 3
      },
      {
        "username": "magnuscarlsen",
        "store_locator": "/ABS/work/magnus.sqlite3",
        "bundle_ids": ["chesscom-month-bundle-v2:EXACT_64_HEX_DIGEST"]
      }
    ]
  },
  "engine": {
    "adapter_version": "stockfish-complete-position-v1",
    "config_id": "performance-engine-config-v1:EXACT_64_HEX_DIGEST",
    "contract_version": "chess-performance-evidence-v1",
    "engine_author": "the Stockfish developers",
    "engine_binary_sha256": "EXACT_64_HEX_DIGEST",
    "engine_name": "Stockfish 18",
    "engine_resolved_path": "/ABS/PATH/TO/stockfish",
    "hash_mebibytes": 16,
    "node_limit": 1000,
    "threads": 1,
    "timeout_seconds": 30.0,
    "wdl_loss_thresholds": [25000, 50000, 100000],
    "winning_expectation_millionths": 750000
  },
  "analysis": {
    "batch_games": 50,
    "max_runs_per_player": 64,
    "max_total_games": 4000,
    "max_total_positions": 400000,
    "minimum_group_games": 5,
    "minimum_group_moves": 20,
    "move_vocabulary_id": "move-vocabulary-v1:e3ce98b4bc7099bf8094329bb061f2d7c366e326870ac927d7917c552cab4723",
    "opening_corpus_id": "opening-corpus-v1:ecdadc881c8ac4c8c86c8080833edc7032b97a1e117f8e950cd102ac572a94ea"
  }
}
```

The engine block is a pinned assertion, not a request to use whatever binary
currently occupies a path. The runtime handshake must reproduce every field
and the computed `config_id` before the first performance write. A changed
binary or setting is a new analysis version.

`bundle_ids` means “use these exact retained corrections.”
`live_latest_months` permits the collector to fetch at most 24 latest archive
months, then freezes the exact bundle/JSON/PGN identities returned by that
collection. The two policies are mutually exclusive for each player.

## Run it

Inspect the required actions with no writes, network, or engine process:

```sh
probability-lab automate-chess-cohort --spec /ABS/cohort-spec.json
```

Freeze already-captured exact bundles without network or Stockfish:

```sh
probability-lab automate-chess-cohort --spec /ABS/cohort-spec.json \
  --freeze-sources
```

Permit the complete pipeline in one invocation:

```sh
export PROBABILITY_LAB_CHESSCOM_CONTACT='operator@example.com'
probability-lab automate-chess-cohort --spec /ABS/cohort-spec.json \
  --freeze-sources --live-source --run-engine \
  --write-derived --write-reports
```

Each permission is independent. For example, after a crash the same command
reuses complete game/config pairs and analyzes only pending games. Source
resolution exposes whether it still needs to freeze “latest,” is resuming a
frozen month list, can assemble completed checkpoints without network, or is
validating the final source artifact.

The pre-freeze boundary is deliberately precise: if the archive request fails
or the process stops before its selection checkpoint is durable, that one
archive request may repeat and no cohort source identity yet exists. No month
request or Stockfish work starts before the selection checkpoint. Afterward,
only the single in-flight, not-yet-checkpointed month may repeat; completed
months and earlier players are verified from their exact checkpoints. The
portable resolved manifest binds the archive acquisition/hash, selection ID,
ordered selected months, and every exact bundle/JSON/PGN identity.

## Bounds and failure behavior

- at most 16 analyzed players and 24 months per player;
- every Stockfish window contains at most 100 games and 5,000 positions;
- the per-position engine timeout must be from 2 through 120 seconds;
- the greedy source-order packing is deterministic;
- at most 64 authoritative run IDs per player;
- downstream replay/report hard limits remain in force;
- source corrections are never collapsed or selected implicitly;
- duplicate logical games inside one player selection fail;
- engine, derivation, and final-report phases stop when prior coverage is not
  exact;
- any per-game derivation error withholds final reports;
- outputs are direct, mode-`0600`, no-overwrite files; an exact existing report
  is reusable, while conflicting bytes fail.

Spec paths are canonicalized before work starts. A symlinked spec, source
artifact, analysis manifest, report destination, or user-controlled parent is
rejected; the standard macOS top-level `/var` and `/tmp` aliases are normalized
to their direct targets before those checks.

Partial source and engine evidence stays append-only and can be resumed. A
partially processed cohort is not called complete.

## What the cohort report means

Version 1 finishes retrospective descriptive analysis: exact openings, move
quality, opportunity/conversion/recovery/punishment facts, outcomes, colors,
opponents, controls, and missingness for each player, plus a cohort coverage
index.

It deliberately reports the profile and player-vs-player probability stages as
`unsupported` today. The current profile adapter cannot select 1,475 rated
Hikaru games without either admitting one unrated game or dropping 18 valid
rated games from a mixed run. More importantly, Chess.com archive ratings here
are postgame observations, not trustworthy tournament pregame ratings, and the
matchup coefficients are not externally fitted. Automation does not turn those
gaps into a prediction.

The next milestone is a game-level rated partition and full profile artifact;
then a tournament target/pregame-rating adapter and frozen calibrated matchup
model can consume the same manifests without changing the source or engine
pipeline.
