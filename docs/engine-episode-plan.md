# Outcome-blind engine episode planning

`probability_lab.engine_episode_plan` is the interpretation boundary after
shallow screening. It converts one exact `EngineScreenEvidenceSet` into
mover-perspective WDL-loss facts, bounded per-game episodes, and a deterministic
deep-search request plan. It does not start Stockfish, write a file, read a
game result, or authorize the planned searches.

## Evidence boundary

An `EngineScreenEvidenceSet` combines disjoint resumed batches only when they
retain the same source-replayed work-plan object and exact engine contract.
Observations are reordered by the canonical work request order and each must
bind the request ID, node, position, FEN, side to move, and engine contract.
Its public mapping is compact: observation IDs content-address the full values,
while ordered observation and missing-request digests bind coverage.

The dedicated SQLite reader selects one exact work-plan/engine-contract run,
replays the schema and row hashes, reconstructs every observation, and returns
the same typed evidence set. If one work plan has multiple engine contracts,
the caller must select an exact `engine_contract_id`; observations from
different binaries are never mixed.

Engine origin remains honestly unauthenticated. The contract proves which
binary hash and structurally valid values are bound, not that an unsupervised
historical process truly produced them.

## WDL swing rule

For mover (m), Stockfish WDL values are converted to exact expectation:

```text
expectation_millionths = (2 * mover_wins + draws) * 500
wdl_loss_millionths = max(0, expectation_before - expectation_after)
```

Values remain normalized to White in the stored observation and are converted
only for the mover of the recorded transition. Stalemate is mechanically
500,000. A checkmating terminal board is mechanically 1,000,000 for the mover
who delivered mate. No final PGN result participates.

One non-forced transition qualifies under the v1 default policy when:

1. both shallow endpoints are present, or the child is mechanically terminal;
2. the recorded move differs from the shallow best move; and
3. mover expectation falls by at least 100,000 millionths.

Every non-forced transition lands in exactly one audit category:
`missing_before_screen`, `missing_after_screen`,
`screen_best_matches_played`, `wdl_loss_below_threshold`, or
`qualifying_wdl_loss`.

## Episode coalescing and concentration caps

Qualifying transitions are expanded to every retained game lineage. Within one
game, events join an episode when the next event is at most two plies away,
the full episode spans at most six plies, and the episode contains at most
eight events. Its representative is the greatest WDL loss, then the earliest
ply, then semantic ID.

Episodes rank by descending representative loss, game ID, start ply, and
episode ID. The default policy allows:

- at most three selected episodes per game;
- at most 128 selected episodes overall; and
- at most 64 unique deep transitions.

These are workload/concentration controls, not effective-sample-size claims.
Shared exact-prefix transitions retain every selected episode/game ID but
produce one request pair. Coverage reports the resulting search reuse without
calling it statistical independence or model gain.

## Deep request roles

Each unique selected transition emits exactly two planned searches from the
same pre-move FEN:

- `root_multipv_alternatives`: unrestricted MultiPV 3, which includes the
  best line and bounded alternatives;
- `root_played_move`: MultiPV 1 constrained to the recorded move.

Both use 50,000 nodes, one thread, 16 MiB hash, WDL enabled, a 60-second
timeout, and hash reset between requests. Those choices are frozen in the
content-addressed `EngineEpisodePolicy`. The separate
[`engine_deep_execution`](engine-deep-execution.md) boundary now implements and
validates those roles; this plan itself still does not run them.

Episode construction and request selection are globally disabled until the
exact shallow work plan is complete. Partial evidence may expose already
observed atomic swings, but the plan reports `screening_incomplete` and emits
zero episodes and zero deep requests.

## Dry CLI

```sh
probability-lab plan-stockfish-deep-requests-pgn work/games.pgn \
  --source-id local-games-v1 \
  --screen-store /absolute/path/to/screening.sqlite3
```

The command rebuilds the event/work plan from the local PGN and bundled
opening corpus, opens the dedicated screening store read-only, and prints the
canonical episode plan. It performs zero network requests, starts zero engine
processes, writes nothing, and does not publish either local path.

The screen execution policy must match the stored work identity. Its
`--request-batch-size`, `--hash-mebibytes`, and
`--timeout-milliseconds` options describe that already executed shallow
contract, not deep scientific thresholds. If the store contains multiple
matching engine contracts, pass `--engine-contract-id` explicitly.

The same command remains dry unless `--run-engine` is present. Explicit deep
execution additionally requires absolute `--engine` and `--deep-store` paths;
the operational `--deep-request-batch-size` changes only restart shape, not the
scientific search policy.

## Claim boundary

The plan is a deterministic deep-work proposal only. It does not claim a
blunder is confirmed, deep analysis occurred, a puzzle is sound, observations
are independent, effective sample size is known, a model improved, or any
engine work is authorized. Public plan IDs, mappings, rendering, and byte
validation replay retained event/work/evidence sources before emitting claims.
