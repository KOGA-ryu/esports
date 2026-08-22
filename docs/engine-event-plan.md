# Exact-prefix engine event planning

`probability_lab.engine_event_plan` is the outcome-blind planning boundary for
the next Stockfish workflow.  It starts no process, performs no network
request, writes no database or artifact, and does not identify a blunder.  It
turns bounded, legally replayed `UciGame` values into:

- one exact move-prefix graph;
- mechanical event candidates;
- the unique position nodes required to shallow-screen every recorded
  non-forced decision; and
- exact coverage and reuse receipts.

The accepted complete-position performance lane remains unchanged.  This is a
new planning seam, not a reinterpretation of persisted v1/v2 engine evidence.

## Exact-prefix identity

The standard starting node has one fixed identity.  Every child is identified
from the exact parent node ID and played UCI move:

```text
node_id = H(parent_node_id, played_move_uci)
```

Two games therefore share a node only when their complete move prefixes are
identical.  A common starting or opening line is replayed and later evaluated
once, then linked to every game occurrence.

The planner deliberately does not merge transpositions.  Equal EPD or FEN is
not enough to prove equal repetition history.  A future history-aware position
DAG requires a separate versioned contract.

## Legal decisions and engine closure

`chess_classification.legal_uci_moves` enumerates exact legal moves from the
already validated `PositionFacts`, including castling, promotion, en passant,
pins, and king safety.  It is deterministic and bounded by the known
standard-chess maximum of 218 legal moves.

For a recorded move from position `p` to `p+1`:

- one legal move marks the transition `forced_single_legal_move` and excludes
  decision-quality scoring for that transition;
- two or more legal moves selects both endpoints for shallow screening; and
- zero legal moves resolves checkmate or stalemate mechanically without
  Stockfish.

Endpoint closure is occurrence-aware.  Adjacent selected transitions share
their common position, and identical prefix nodes across games share one
future engine request.

## Mechanical event vocabulary

The current planner can tag:

- capture and queen removal;
- promotion;
- decision while in check and move giving check;
- castling-right changes;
- passed-pawn-count changes;
- phase transition;
- first exit from an exact pinned opening-record UCI prefix;
- repeated position;
- single-legal-move and high-choice-count decisions; and
- exact checkmate or stalemate.

These are candidate-selection facts only.  The plan contains no result, W/D/L,
centipawn score, engine WDL, best move, final label, or target outcome.

## Explicit policy

`EngineEventPolicy` freezes:

- the shallow Stockfish search-node budget **per selected position**;
- the later deep-validation search-node budget **per selected position**;
- later MultiPV width;
- before/after event context; and
- the mechanical high-choice threshold.

The default is 1,000 search nodes per selected screening position and 50,000
search nodes per later deep-validation position with `MultiPV=3`. These are
per-request engine limits, not caps on how many positions the planner may
select. The planner records these future resource choices but does not execute
them. Changing any value changes the policy and plan identities.

## Coverage

`EnginePlanCoverage` reports exact integer counts for:

- games, plies, and position occurrences;
- unique and shared prefix nodes;
- searches avoided by exact-prefix reuse;
- forced and non-forced transition occurrences;
- raw non-forced transition endpoints and terminal endpoints resolved without
  an engine;
- screen-eligible game-position occurrences and unique screen nodes;
- searches avoided separately by same-game endpoint closure and cross-game
  exact-prefix sharing, plus their conserved total;
- terminal positions;
- exact-opening-prefix positions and exits; and
- event candidates and tag occurrences.

The reuse rate is reported in millionths.  It is a compute-reuse measure, not
an effective-sample-size or model-validity claim.

## Compact canonical receipt

The in-memory typed plan retains complete games, graph nodes, event candidates,
and an `EngineOpeningPrefixIndex`.  Every public plan ID, mapping, and renderer
rebuilds the complete graph from those retained inputs and compares all derived
fields.  `dataclasses.replace` and `object.__new__` cannot emit a validated
mapping without passing replay.

The CLI index loader authenticates the exact bundled TSV SHA-256, parses only
its bounded UCI column, and retains the source bytes so every public claim can
reparse them.  It deliberately skips thousands of redundant UCI-to-EPD
opening-label replays: this planner needs exact move prefixes, not ECO labels or
endpoint names.  An index derived from a caller-supplied `OpeningBook` remains
usable, but is reported as an unattributed prefix set and does not claim source
authentication.

The canonical JSON is intentionally a compact receipt.  It publishes game
contracts, graph/event/screening IDs, counts, policy, and claim boundary rather
than serializing every FEN and game-node occurrence.  Execution must replay the
same source games and policy; the receipt alone is not an engine command list.
Local paths are rejected as IDs and are not included in public identity.
The API also rejects more than 400,000 total plies before graph construction,
and every public mapping, ID, renderer, and same-call CLI emission enforces the
8 MiB canonical receipt cap.

`validate_engine_event_plan_bytes` takes canonical bytes plus typed games,
policy, and exactly one opening book or prefix index, rebuilds the plan, and
requires exact bytes.  It does not trust or interpret caller-supplied JSON
fields.

## Dry-run CLI

```sh
python -m probability_lab plan-stockfish-events-pgn \
  /absolute/path/to/games.pgn \
  --source-id frozen-local-pgn \
  --max-games 100 \
  --game-offset 0
```

The command uses the strict local standard-start PGN parser and pinned bundled
opening corpus.  It prints a compact source-neutral receipt to stdout.  There
is no engine, store, output, write, or network option.

The source wrapper reports exact PGN content hash, byte count, parser version,
and selected slice.  It does not publish the local path or upgrade a PGN header
URL into authenticated source provenance.
`--source-id`, when supplied, must be bounded opaque non-path text; the local
PGN pathname is never accepted as that label.

## Next execution gate

Before corpus execution, the next adapter must:

1. bind each selected node to one canonical source occurrence;
2. run the pinned one-thread engine once per unique screen node;
3. retain node/config/source receipts;
4. derive shallow WDL-change candidates without using final results;
5. coalesce adjacent tags into bounded critical episodes;
6. issue bounded best/played/alternative deep branch requests; and
7. compare a deterministic audit sample against the existing complete-position
   reference lane.

No bulk engine run is authorized merely by constructing this plan.
