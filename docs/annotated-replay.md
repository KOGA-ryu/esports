# Annotated Game Replay v1

Annotated Game Replay v1 turns one already-persisted performance-analysis game
into a deterministic, facts-first JSON replay. It does not acquire games, run
Stockfish, call an LLM, or change the evidence store. The replay remains a
derived view over an exact source game, its validated move evidence, its
opening classification, and one recorded fixed-node engine configuration.

## Facts before prose

Every narrated line cites structured fact IDs from the same move. Facts carry
an explicit authority, status, canonical details, and supporting evidence IDs.
The v1 authorities are:

- `source`: an exact fact supplied by the validated source lineage;
- `mechanical_board`: a fact proved by legal board replay, such as the moving
  piece, squares, capture, castling, promotion, check, or checkmate;
- `mechanical_geometry`: a narrowly defined geometric motif;
- `opening_corpus`: an exact-position match in the pinned opening corpus;
- `engine_reported`: a result reported by the recorded engine run;
- `threshold_derived`: a deterministic label derived from recorded values and
  the pinned move-vocabulary thresholds;
- `unknown`: an explicit unresolved fact rather than a guessed explanation.

The narration is generated from fixed templates and cites the facts supporting
it. It cannot add an uncited chess claim. The replay identity is
content-addressed from the source run and game, engine configuration, move and
classification evidence, opening classification, policy, and per-move
annotation identities.

## Mainline notation and mechanical facts

The actual game is immutable and is replayed from the standard initial
position. Every UCI move must be legal, every pre- and post-move FEN must agree
with the persisted position stream, and the generated SAN sequence must
strictly round-trip to the original UCI mainline. Each move records exact FEN,
position ID, and replay-state ID checkpoints before and after the move.

SAN describes only the move that occurred. It includes legal disambiguation,
captures and en passant, castling, promotion, check, and checkmate. It is not an
evaluation of move quality.

The mechanical motif vocabulary is intentionally small:

- `geometric_fork`: the piece that just moved geometrically attacks at least
  two enemy non-pawn pieces in the resulting position;
- `absolute_pin`: the bishop, rook, or queen that just moved has an exact ray
  through one enemy interposed piece to the enemy king, and capturing the
  interposed piece is legal for the attacking side.

These names describe board geometry only. They do not assert that a tactic
works, wins material, was intended, caused the result, or is strategically
important.

## Recorded engine evidence

Move loss, expected-score change, severity, missed-win indicators, and an
alternative line are claims about one recorded fixed-node engine run. The JSON
retains the engine name, author, binary SHA-256, configuration ID, node limit,
root score, WDL, depth, selective depth, and actual node count where applicable.
It does not silently upgrade a small fixed budget into an objective chess
verdict.

The alternative policy defaults to severity `mistake`, eight displayed plies,
and at most 16 variations. The minimum severity may be `inaccuracy`, `mistake`,
or `severe`. A move below the threshold is `not_eligible`; a move that equals
the recorded best move is `played_reported_best`; and exhaustion of the policy
cap is `variation_limit_reached`. Missing, malformed, excessive, inconsistent,
or illegal engine PV evidence becomes a typed `unavailable` result rather than
a fabricated branch.

## Temporary line and exact restoration

An available engine line is labelled `engine line, not played`. Before it can
be shown, the complete stored PV must:

1. contain valid UCI moves and begin with the recorded best move;
2. contain between two and 64 plies and no more than 4 KiB of text;
3. legally replay from the actual move's exact pre-move FEN, position ID, and
   replay-state ID;
4. remain within the standard 700-ply replay bound.

Only the policy-selected prefix is displayed, but validation covers the whole
stored PV. The branch has its own SAN, checkpoints, and identities. It never
replaces or splices into the mainline. Its record explicitly restores the
actual played UCI move and that move's exact post-move FEN, position ID, and
replay-state ID before the replay continues.

## Command

The command selects one exact game from one exact persisted performance run:

```sh
probability-lab annotate-chess-game \
  --store /ABSOLUTE/PATH/TO/evidence.sqlite3 \
  --run-id performance-analysis-run-v1:... \
  --game-id chesscom-game-v1:... \
  --output /ABSOLUTE/PATH/TO/replay.json \
  --minimum-variation-severity mistake \
  --variation-plies 8 \
  --max-variations 16
```

The default is a read-only dry plan. It reports the replay identity, selected
lineage, counts, output byte count and SHA-256, and whether the output would be
created. It does not start an engine, access the network, write the database,
or create the output file.

Add `--write` to create the JSON artifact. The output path must be absolute,
its direct parent directory must already exist and must not be a symlink, and
the target must not already exist. Creation is atomic, the file mode is `0600`,
and an existing file is never overwritten. The evidence store remains
read-only even when `--write` is used.

## Hard bounds

- exactly one game per replay;
- 2 to 700 mainline plies;
- at most 64 variations, with a default policy cap of 16;
- 2 to 64 displayed plies per variation, with a default of 8;
- at most 4 KiB and 64 plies in a stored PV;
- at most 32 structured facts and 1 KiB of narration per move;
- at most 1 MiB of narration across the replay;
- at most 4 MiB in the canonical UTF-8 JSON artifact.

The serialized result is canonical JSON with a trailing newline. Identical
inputs and policy produce identical bytes, replay identity, byte count, and
SHA-256.

## Deliberate limitations

V1 contains no LLM-generated text and makes no claim about intent, plan,
causality, practical difficulty, tactical soundness, or strategic meaning. It
does not call a move “brilliant,” infer a sacrifice, or turn geometry into a
story. It does not prove that the engine's recorded line is objectively best;
it reports what that pinned fixed-budget run recorded. It also does not create
lessons, puzzles, player profiles, forecasts, or transferable market signals.
Those are separate future layers that must consume this evidence without
weakening its authority boundaries.
