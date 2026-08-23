# Cohort temporal source adapter v1

`chess-cohort-temporal-source-adapter-v1` is the authenticated join between
raw temporal decision evidence and the frozen, game-centered cohort inventory.
It is descriptive evidence infrastructure, not a statistical fit or matchup
forecast.

## Source authority

The public builder accepts one absolute frozen-manifest path. It reloads the
direct mode-0600 manifest, rebuilds the candidate inventory from the selected
read-only SQLite stores, reloads every exact paired PGN acquisition, and then
replays the temporal evidence. Previously exported candidate or temporal JSON
is never accepted as origin authority.

Each retained acquisition lineage binds:

- the manifest, bundle, paired JSON/PGN acquisitions, parser versions, and raw
  content hashes;
- one authenticated `chesscom-game-v1` identity and canonical URL;
- the raw PGN temporal-game identity;
- the exact move-evidence identity;
- event start/end, JSON retrieval, PGN retrieval, bundle-recording,
  source-temporal availability, authenticated-temporal availability, and
  move-evidence availability clocks.

The clocks remain separate. In particular, move/classification completion is
not substituted for source availability, and equality with a later target
start is never represented as strictly-prior evidence.

## Duplicate games

Every acquisition lineage remains in the adapter. A game seen through two
monthly sources may collapse to one stable game only when its outcome-free
temporal projection is byte-identical across the sources. A clock annotation,
move, control, participant, phase, forcedness, or typed-missingness difference
is a hard conflict; no lineage is silently preferred.

The raw PGN `Link` header is only a locator at the lower temporal boundary. It
becomes a stable-game binding here only after agreement with the independently
replayed paired JSON/PGN candidate source.

## Claim boundary

The compact public manifest contains lineage bindings, per-game decision
counts, and a SHA-256 commitment to each complete ordered decision projection.
It does not embed the full decision collection. The in-memory typed API retains
those rows for bounded paging or a later dedicated artifact store.

No public projection contains game results, ratings, engine evaluations,
centipawn/WDL losses, severity labels, fitted coefficients, probabilities,
psychological labels, effective-sample-size claims, or real-person identity
inference. Raw source hashes and evidence IDs may commit opaquely to underlying
bytes that include labels; those identifiers are integrity commitments, not
projected features or outcome-invariant identities.

## API

```python
from probability_lab.cohort_temporal_source_adapter import (
    build_cohort_temporal_source_adapter_from_file,
    render_cohort_temporal_source_adapter_manifest_bytes,
)

adapter = build_cohort_temporal_source_adapter_from_file(
    absolute_frozen_manifest_path,
)
compact_manifest = render_cohort_temporal_source_adapter_manifest_bytes(adapter)
decisions = tuple(adapter.iter_validated_decisions())
```

Every public adapter ID, mapping, renderer, byte validator, and validated
decision iterator performs a fresh complete manifest/store replay. Raw nested
DTOs are structural only and expose no public serialization boundary.

## CLI

```sh
python -m probability_lab audit-cohort-temporal-sources \
  /absolute/path/to/analysis-manifest.json
```

The command performs one authenticated build and prints a compact
ID/claim/coverage audit only. Public DTO mapping, rendering, and iteration still
perform their independent complete replay. The command has no writer or write
flag, makes no network request, starts no engine, and modifies no source or
derived database.

## Scaling and next research layer

Full raw monthly temporal JSON is already tens of megabytes. Expansion should
therefore use an append-only derived SQLite artifact with separate run,
lineage, game, and `(source_game_id, ply)` decision tables. It should reference
existing raw acquisitions and move-evidence IDs rather than duplicate PGNs,
FENs, legal branches, candidate inventories, or engine rows. The source SQLite
stores remain immutable.

Only after broader player-month coverage and a frozen dependence policy should
a separate development-only layer define player-relative timing baselines and
descriptive investment, carry, reinvestment, and recovery episodes.
