# Temporal Evidence Store v1

`chess-temporal-evidence-store-v1` is the normalized persistence boundary for
the authenticated, outcome-free temporal adapter. It is a derived immutable
snapshot, not an origin authority and not a model artifact.

## Stored structure

The SQLite snapshot contains five strict normalized tables:

- one store/source receipt;
- one row per canonical game;
- one row per retained acquisition lineage;
- one row per `(source_game_id, ply)` decision;
- exact decision-to-lineage and move-evidence identity bindings.

The schema deliberately excludes PGN bodies, FENs, game results, ratings,
engine evaluations, move-quality values, fitted coefficients, probabilities,
and holdout membership. Source content hashes remain opaque integrity
commitments, not projected features.

Clock coverage keeps three distinct facts: elapsed time observed, elapsed time
missing, and the stricter complete start/after/elapsed clock triplet count.
Observed elapsed plus missing elapsed partitions decisions; a valid `%emt`-only
observation is not mislabeled or rejected merely because `%clk` is absent.

Every table rejects update and delete. Insert guards also reject
`INSERT OR REPLACE` key collisions. The published file is treated as an
immutable snapshot even though the SQL guards use append-only terminology.

## Identity and replay

The logical store ID binds the complete authenticated adapter ID, adapter and
store policies, exact schema fingerprints, SQLite runtime version, source
inventory, coverage identity, and row counts. The file SHA-256 and byte count
are separate receipts because a logical dataset identity is not the same claim
as a particular SQLite byte encoding.

Public plan IDs, mappings, rendering, validation, and result mappings rebuild
the temporal adapter from its frozen manifest and stores. Raw dataclass
construction is structural only. A SQLite file cannot authenticate itself.

## CLI

Dry run is the default and creates nothing:

```sh
python -m probability_lab materialize-cohort-temporal-evidence-store \
  /absolute/path/to/analysis-manifest.json \
  /absolute/private/output-directory
```

Explicit publication is limited to the canonical store:

```sh
python -m probability_lab materialize-cohort-temporal-evidence-store \
  /absolute/path/to/analysis-manifest.json \
  /absolute/private/output-directory \
  --write
```

The output directory must be direct mode `0700`. Publication creates or exactly
reuses one direct, single-link, mode-`0600` file using a pinned parent and
bounded staging inode. An explicit publication performs a second complete
source replay after linking and removes a newly created file if that
postcondition fails. Public results report only `not-requested` or
`verified-present`; they do not claim whether a freely constructible caller
historically created or reused the file.

The `maximum_store_bytes` policy bounds the serialized artifact, not total
process memory. Construction intentionally holds an in-memory SQLite database
and canonical byte image, then deserializes those bytes for an independent
verification pass. Peak working memory can therefore materially exceed the
artifact size; the accepted 20,124-decision corpus produces a roughly 37 MB
image, while larger policy-bounded corpora require proportionally more headroom.

No command in this boundary performs acquisition, starts Stockfish, constructs
training rows, estimates effective sample size, fits coefficients, scores a
matchup, or consumes a holdout.
