# Selective analysis delivery

`chess-selective-analysis-delivery-v1` is the production boundary for a
bounded set of Selective Game Analysis Report v2 files and their canonical
catalog. It composes the existing multi-run workflow and catalog builder from
one retained-source resolution. This avoids the earlier operational pattern of
replaying the full engine, performance, clock, and classification graph once
for reports and again for the catalog.

It does not acquire games, start Stockfish, make a network request, write a
database, fit or score a model, consume a holdout, or claim effective sample
size.

## Typed API

```python
from probability_lab.selective_analysis_delivery import (
    deliver_selective_analysis,
    render_selective_analysis_delivery_bytes,
    validate_selective_analysis_delivery_bytes,
)

result = deliver_selective_analysis(
    request,
    output_directory,
    write_output=False,
)
canonical = render_selective_analysis_delivery_bytes(result)
validated = validate_selective_analysis_delivery_bytes(
    canonical,
    workflow_request=request,
    output_directory=output_directory,
    write_requested=False,
)
```

`request` is an exact `SelectiveAnalysisMultiRunWorkflowRequest` and
`output_directory` must be an existing absolute direct directory. Dry run is
the default. It derives the same report names, report bytes, catalog bytes,
coverage, and blockers as write mode but creates nothing.

The canonical result contains:

- a delivery ID and contract version;
- exact sorted performance-run IDs;
- each report ID, source/engine/run lineage, start time, occurrence count,
  byte hash, byte count, and deterministic filename;
- the catalog ID, hash, byte count, and deterministic filename;
- the catalog's structural coverage and blockers; and
- a narrow claim boundary and current file-presence status.

Local output, SQLite, and PGN paths are orchestration-only inputs. They are not
published or hashed, so relocating identical retained sources and exact output
files does not change the delivery identity.

## Complete replay boundary

Normal construction validates retained sources. Every public `delivery_id`,
mapping, renderer, and byte validator repeats the full multi-run replay.
`object.__new__`, `dataclasses.replace`, missing or rebound stores, a forged
write flag, and missing/conflicting publication files therefore cannot emit a
validated claim.

Canonical input is bounded at 2 MiB. Validation rejects empty/oversized bytes,
duplicate keys, non-finite values, excessive integer literals, malformed or
deep JSON, non-canonical encoding, and any source-replay mismatch. SQLite
source identities and sidecar absence remain protected by the underlying
workflow.

The immediate `deliver_selective_analysis` call performs exactly one shared
source replay. A later public result emission deliberately replays again so a
long-lived object cannot act as a stale cache or trust receipt.

## Direct file-set semantics

With `write_output=True`, the delivery first verifies every existing report
and catalog destination. A conflict, symlink, hard link, wrong mode, or
unexpected bytes fails before any absent destination is created. It then uses
the established crash-safe, no-overwrite/exact-reuse writer. Every writer call
must reopen the same directory device/inode captured before source replay, so
a renamed or replaced output directory cannot receive bytes:

1. write or exactly reuse all Report v2 files;
2. process the catalog destination after every report; and
3. verify the complete current file set byte-for-byte as direct single-link
   mode-0600 files.

Catalog-last processing avoids advertising a newly delivered catalog before
its reports. If an exact catalog already exists, it may be reused without a
physical write and no write order is claimed. The file set is not claimed to
be transactionally atomic: a crash may leave an exact report subset, and the
next identical run safely reuses it.
Public status is only `not-requested` or `verified-present`; it never claims
which invocation created or reused a file.

## CLI

```sh
probability-lab deliver-selective-chess-analysis-v1 \
  --performance-store /absolute/performance.sqlite3 \
  --performance-run-id '<performance-run-id>' \
  --performance-run-id '<another-performance-run-id>' \
  --engine-pgn /absolute/frozen-engine-source.pgn \
  --engine-source-id portable-engine-source \
  --engine-max-games 100 --engine-game-offset 0 \
  --screen-store /absolute/screen.sqlite3 \
  --screen-engine-contract-id '<screen-contract-id>' \
  --deep-store /absolute/deep.sqlite3 \
  --deep-engine-contract-id '<deep-contract-id>' \
  --clock-pgn /absolute/frozen-clock-source.pgn \
  --clock-source-id portable-clock-source \
  --clock-max-games 100 --clock-game-offset 0 \
  --output-directory /absolute/existing/private/delivery
```

Add `--write` only when the exact reports and catalog should be made present.
The command does not replace the separate permission-gated acquisition,
screening, or deep-engine commands. Existing report-only and catalog-only
commands remain available for narrow consumers.
