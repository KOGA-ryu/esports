# Selective game report catalog

`chess-selective-game-report-catalog-v1` is a small portable index over one
bounded, source-replayed multi-run Report v2 workflow. It exists so automation
can enumerate exact reports and audit structural coverage without carrying or
trusting previously exported report JSON.

The catalog does not collect games, run Stockfish, write a database, fit a
model, score a matchup, build training rows, consume a holdout, or claim an
effective sample size.

## Canonical contract

Each report entry is sorted by `(start_time_utc, source_game_id)` and contains
only:

- `report_id`, canonical byte count, and SHA-256;
- exact source-game, engine-game, and performance-run IDs;
- target start time; and
- selected occurrence count.

Report bodies are not embedded. Result, W/D/L, player/color fields, ratings,
opening labels, clocks, feature values, engine evaluations, and probabilities
are not catalog fields and do not participate in catalog inclusion or order.
The opaque report ID and byte hash necessarily commit to the full referenced
postgame report, which does contain postgame context; the catalog says this
explicitly rather than claiming the hashes are outcome-independent.

Coverage records the engine, performance, screen, deep, report, occurrence,
exclusion, and interpretation-status counts produced by the same replay. It is
descriptive selected-candidate coverage only. Raw report or occurrence count is
not effective sample size, split readiness, model validity, or independence.

The source receipt binds the sorted exact performance runs, raw PGN content
hash and slice, clock batch, opening corpus/index, engine contracts, all policy
IDs, replay/work bounds, and the event, screen-work, screen-evidence, episode,
deep-evidence, and interpretation IDs. Local store and PGN paths are private
orchestration inputs and never enter canonical identity.

## Public replay boundary

```python
from probability_lab.selective_game_report_catalog import (
    build_selective_game_report_catalog,
    render_selective_game_report_catalog_bytes,
    validate_selective_game_report_catalog_bytes,
)

catalog = build_selective_game_report_catalog(request)
canonical = render_selective_game_report_catalog_bytes(catalog)
validated = validate_selective_game_report_catalog_bytes(
    canonical,
    workflow_request=request,
)
```

`request` is the existing `SelectiveAnalysisMultiRunWorkflowRequest`. A catalog
retains that structural request privately; it does not retain caller-supplied
entries or coverage. Every public catalog ID, mapping, renderer, validator, and
writer repeats complete retained-source replay. Thus `object.__new__`,
`dataclasses.replace`, a fake path, a changed run pin, or a source-store rebind
cannot emit a validated catalog claim.

Canonical input is bounded at 2 MiB. JSON validation rejects duplicate keys,
non-finite values, excessive integer literals, malformed/deep input, oversized
bytes, non-canonical encoding, and any byte/source-replay mismatch.

## CLI and file semantics

```sh
probability-lab catalog-selective-chess-reports-v1 \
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
  --output /absolute/private/report-catalog.json
```

Dry run is the default and writes nothing. `--write` may create or exactly
reuse only the canonical catalog through the pinned-parent, direct single-link,
mode-0600, crash-safe writer. Conflicting bytes, symlinks, parent rebinding,
wrong modes, hard links, and poisoned staging names fail closed. The public CLI
status is only `not-requested` or `verified-present`; it never asserts whether
an invocation historically created or reused the file. A standalone file
receipt proves current bytes only. Catalog semantics remain bound by the
replayed catalog result.
