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
7. create a separate rated-only profile-evidence artifact for each fully derived
   player, including both retrospective and operational pregame-rating lineage.

The source and analysis manifests are written before Stockfish starts. Live
resolution first fsyncs the exact archive acquisition and ordered month list,
then fsyncs one verified month checkpoint before advancing to the next month.
After the archive-selection checkpoint exists, a retry never asks which
corrected month is now “latest” and never refetches a completed month.

The performance phase resolves each exact source through the frozen,
content-addressed routing policy. Legacy full-month bundles use only the v1
performance writer; standard-subset quarantine bundles use only the
source-replayed v2 writer. Mixed manifests retain that route per bundle and
downstream move, opening, profile, and candidate-inventory readers select only
the corresponding run namespace. This routing does not weaken the independent
engine-write permission or trigger acquisition during a local exact-bundle
resume.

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
  --write-derived --write-reports --write-profiles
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
- profile publication has its own explicit permission; the independently
  content-addressed profile mapping is capped at 256 MiB and its cohort wrapper
  has a 257 MiB publication cap. It never runs before complete derived evidence;
- a dry run computes profile identity and exact counts read-only once derived
  evidence is complete, but does not create the artifact. A profile
  construction/serialization failure is isolated as profile state `error` with
  reason `profile_evidence_verification_failed`; it does not change descriptive
  report readiness or completion;
- each profile is published as
  `<username>-<manifest-hash>-profile-evidence.json`; exact mode-`0600` bytes are
  reusable and any byte, type, symlink, or mode conflict fails closed. The
  publication embeds the exact `cohort_manifest_id` alongside the independently
  content-addressed profile `artifact_id`.
- report-only execution remains available when profile construction fails.
  Explicit `--write-profiles` publication reruns exact construction and
  escalates that failure instead of publishing partial evidence;
- exact reuse reopens and rebinds the final pathname after reading; replacing a
  report or profile path during verification fails even when the replacement
  has the same bytes and size.

Spec paths are canonicalized before work starts. A symlinked spec, source
artifact, analysis manifest, report destination, or user-controlled parent is
rejected; the standard macOS top-level `/var` and `/tmp` aliases are normalized
to their direct targets before those checks.

Partial source and engine evidence stays append-only and can be resumed. A
partially processed cohort is not called complete.

## What the cohort outputs mean

Version 1 finishes retrospective descriptive analysis: exact openings, move
quality, opportunity/conversion/recovery/punishment facts, outcomes, colors,
opponents, controls, and missingness for each player, plus a cohort coverage
index.

The companion profile artifact now solves the mixed-run selection problem at
the game boundary. Every selected game is fully replayed and verified first.
The immutable partition then records whether that exact game matches the
fixed `rated=true` policy. Included games become profile observations; excluded
games remain visible in verified lineage and exact counts instead of being
silently dropped.

Chess.com ratings remain postgame source facts. The artifact therefore records
two non-interchangeable walk-forward views for every included game's two
participants: retrospective reconstruction admits a strictly prior compatible
game after it ended, while operational evidence additionally requires both
exact source acquisitions to have been retrieved before the target game. A
missing prior rating remains explicit; there is no fallback or rating copied
from the target game itself.

Profile status is `blocked` until derived evidence is complete, `ready` when
the deterministic artifact is absent, `complete` only when the exact
mode-`0600` artifact exists, and `error` when the profile candidate cannot be
constructed or serialized. Per-player and aggregate status expose verified,
included, excluded, selected-rating, missing-rating, and indexed-work counts,
plus the artifact ID and path when available. Descriptive report completion
remains independent from profile publication. Unsafe or conflicting existing
profile files are not downgraded to status: they still fail closed.

The immutable version-1 cohort coverage report is intentionally not rewritten;
its embedded profile `unsupported` marker is a legacy snapshot of that report
contract. Current cohort status and the separately content-addressed profile
artifacts are authoritative for profile readiness and completion.

Player-vs-player probability is still `unsupported`. The remaining blocker is
an exact target-event identity/context plus an externally fitted, frozen
calibration. Neither retrospective nor operational online Chess.com rating
evidence is silently relabeled as over-the-board tournament evidence, and the
automation does not invent matchup coefficients.

## Bounded real profile acceptance

On 2026-08-17, profile-only execution against the frozen exact-bundle cohort
`chess-cohort-manifest-v1:23967ce008a802f54c59f39d6141d3c7f5cad8827e8d7d6958d3d1750325d128`
completed without network, Stockfish, derived-store, or descriptive-report
writes:

- Hikaru: 179 games fully verified, 178 rated games included, one unrated game
  retained in excluded lineage; artifact
  `player-profile-evidence-artifact-v1:871fd57586865403a562298bc4de2b317314d9619255e8ac911c2c0c2fa7484e`;
- Magnus (`magnuscarlsen`): 50 games fully verified and included; artifact
  `player-profile-evidence-artifact-v1:832fa0f17e57f298f083f8588c12c3371a3d5306f6d859735acbc3e41d29a852`;
- retrospective ratings selected 290 of 356 Hikaru targets and 72 of 100
  Magnus targets; operational ratings selected zero because these historical
  archive acquisitions occurred after the games, so all operational gaps stay
  explicit rather than being backdated;
- the canonical mode-`0600` files are 6,794,412 and 1,855,220 bytes, with
  SHA-256 `1271b22310dfd067f0644a2ff5d1a6b9685902cf2e31ff06c09aafbf43046084`
  and `e2bf805d58b3aa16b1b4bece7062248fc1f7372a7fb72cb73a2b7390d6d324dd`;
- an identical second invocation returned both artifacts as complete while
  preserving each file's inode, mode, size, modification time, and hash; and
- both source SQLite files retained their original sizes, modification times,
  and SHA-256 values (`83714b34...9cc3` for Hikaru and
  `c4511fe9...5c3` for Magnus), with no journal or staging residue.

This is a profile-evidence pipeline acceptance, not a scheduled matchup or a
calibrated probability forecast.
