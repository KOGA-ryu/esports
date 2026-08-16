# Trusted Chess.com bundle inventory

The inventory is a read-only routing seam for choosing monthly Chess.com
evidence that is already in an evidence store. It does not contact Chess.com,
create a database, apply migrations, analyze games, or assign probabilities.

## Stable Python API

```python
from pathlib import Path

from probability_lab.chesscom_inventory import (
    read_trusted_chesscom_bundle_inventory,
)

inventory = read_trusted_chesscom_bundle_inventory(
    Path("/absolute/path/to/evidence.sqlite3"),
    username="magnuscarlsen",
    year=2025,       # optional
    month=7,         # optional; requires year
    max_bundles=24,
)
```

The result is an immutable `TrustedChessComBundleInventory`. Each immutable
`TrustedChessComMonthBundle` exposes:

- canonical username, year, and month;
- strict-v3 bundle ID and JSON/PGN source-observation IDs;
- JSON/PGN content hashes and parser versions;
- trust-contract, source-classifier, and bundle-assessor versions;
- bundle creation and both source retrieval timestamps;
- exact nonzero game count;
- exact bundle, JSON-source, and PGN-source dispositions; and
- deterministic inventory-row and inventory semantic IDs.

`to_mapping()` returns JSON-compatible values. Its timestamps use canonical
UTC `Z` text, its dispositions are arrays, and all identities are derived with
the repository's canonical compact/sorted JSON contract.

## Selection contract

Username is required and is validated by the Chess.com request contract before
SQLite is opened. It is compared to the stored canonical username exactly.
The optional year is bounded to 2007 through 9999. Month is bounded to 1
through 12 and cannot be supplied without a year.

The default row bound is 24 and the hard bound is 64. Results retain every
trusted corrected/re-observed bundle; they are not collapsed by month. Ordering
is deterministic: year, month, parsed UTC creation time, and bundle ID, all
descending. The reader scans at most 2,000 in-scope bundle headers, parses and
canonicalizes every creation timestamp, sorts in memory, and only then applies
the result bound. This avoids relying on variable-width ISO timestamp text at a
correction boundary. The reader fully verifies one row beyond the requested
bound before setting `truncated=True`.

An empty month cannot satisfy the pinned JSON/PGN parser pair, so every exposed
bundle has at least one game and can be considered for a later performance
batch. That later batch still applies its own source and game bounds.

## Admission and read-only boundary

The database argument must name a direct regular SQLite file. A missing path,
directory, or final symlink fails without creating anything. The reader opens
the resolved file with SQLite `mode=ro`, lowers SQLite's value-size limit,
enables `query_only`, and performs all schema checks, selection, and validation
inside one explicit transaction. It never constructs a writable evidence-store
class.

Every exposed bundle must have the current parser and strict-pair contracts, a
current validated assessment, and no divergent assessment. Before returning a
row, the reader also:

1. recomputes the bundle semantic identity;
2. checks the exact source-observation identities and source assessments;
3. opens both content-addressed raw files once without following directory or
   file links, retains those exact descriptors, admits their actual sizes to the
   aggregate byte cap, then reads and checks SHA-256 from those same descriptors;
4. reparses the exact JSON and PGN bytes under their pinned parser versions;
5. exactly reconstructs both parsed summaries and every normalized JSON/PGN
   game row, including their contract-specific semantic hashes;
6. exactly reconstructs every strict-v3 bundle-game row and its mainline hashes;
7. requires the exact candidate-plus-validated source and bundle assessment
   sets, including assessor, reason, detail, and timestamp; and
8. requires the bundle creation timestamp to be no earlier than either source
   retrieval.

Any inconsistency fails the whole call; the API never returns a partially
verified inventory. The aggregate raw-byte cap is enforced over the exact
retained descriptors before any raw body is read. The aggregate game cap uses
the reparsed JSON/PGN cardinality, never the stored summary count, and is
enforced before normalized row reconstruction. Each pinned parser also retains
its own hard per-month game bound. Callers can narrow year, month, or row count
if a broad request exceeds a cap.

The downstream performance reader remains the final engine-admission boundary
and independently repeats strict source validation. The inventory only selects
which captured bundle a later command should use.

## Command-line seam

The read-only command maps directly to the same stable API:

```sh
probability-lab list-chesscom-bundles magnuscarlsen \
  --store /absolute/path/to/evidence.sqlite3 \
  --year 2025 --month 7 --max-bundles 24
```

Its output adds only `mode`, `database_writes: false`, and
`source_network_requests: 0` to `inventory.to_mapping()`. It has no live or
write switch.
