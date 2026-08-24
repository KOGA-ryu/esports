# Cross-host cohort performance

`run-chess-cohort-cross-host-performance` is the supported control seam for
running bounded cohort Stockfish work on another machine. It deliberately keeps
two contracts separate:

- The frozen manifest and source-binding files rebuild the accepted selection
  provenance. Do not replace their engine path or hash merely because the work
  is moving to Linux.
- `--analysis-engine` pins the executable on the current machine by canonical
  path and SHA-256. Only the independent analysis-clone manifest receives this
  engine binding.

This matters because existing Mac performance evidence can justify which games
belong to the cohort even though Linux must produce a homogeneous set of new
performance runs under its own Stockfish binary.

## Linux workflow

Create the private workspace once:

```sh
install -d -m 0700 /absolute/path/to/analysis-clones
```

Prepare or exactly reuse the clones without running Stockfish:

```sh
probability-lab run-chess-cohort-cross-host-performance \
  --manifest /absolute/path/to/analysis-manifest.json \
  --binding-policy /absolute/path/to/exact-bundles.json \
  --store-bindings /absolute/path/to/store-bindings.json \
  --clone-root /absolute/path/to/analysis-clones \
  --analysis-engine /absolute/path/to/stockfish \
  --prepare-analysis-clones
```

Once clones exist, omit both permission flags for a strictly read-only dry run.
The default selects at most 16 canonical pending windows. Use repeated sorted
`--window-id` arguments when the controller needs exact windows.

Only the following explicit flag starts Stockfish and permits performance rows
to be appended to the analysis copies:

```sh
  --allow-engine-writes
```

One invocation authenticates the source/clone state once, selects up to 16
windows, and uses one Stockfish process for those windows. Origin stores remain
read-only and are checked before and after the session. The compact JSON output
is an operational same-call summary, not a published evidence artifact.

The command performs no acquisition, network request, fitting, scoring,
holdout use, report publication, or writes to the frozen origin stores.
