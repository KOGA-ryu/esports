# Local Stockfish contract

Reviewed 2026-08-15 against the official
[Stockfish repository](https://github.com/official-stockfish/Stockfish),
[developer integration guidance](https://official-stockfish.github.io/docs/stockfish-wiki/Developers.html),
and [Stockfish terminology](https://official-stockfish.github.io/docs/stockfish-wiki/Terminology.html).

## Boundary

Stockfish is a separately installed local executable. This repository does not
bundle, download, modify, or redistribute the engine or its NNUE networks. The
official project distributes Stockfish under GPL v3; operators remain
responsible for the engine installation they select.

The application starts exactly one subprocess with an absolute executable path
and no shell. The engine must identify itself with a name containing
`Stockfish`, provide a non-empty author, and advertise these UCI options:

- `Threads`
- `Hash`
- `Clear Hash`
- `UCI_ShowWDL`

The executable's resolved path, engine name and author, and full binary
SHA-256 are recorded in every run. No ParlAWL code, token, cache, or process is
used.

## Move replay

The Lichess source is requested with `moves=true` and returns SAN text. The
versioned dependency-free replay adapter converts that SAN to UCI coordinate
moves while enforcing piece motion, obstruction, captures, castling rights and
attacked transit squares, promotion, en passant, disambiguation, friendly
occupancy, check markers, and king safety.

Before each search, the complete UCI prefix is sent with `position startpos
moves ...`. Stockfish's diagnostic `Fen:` response must encode exactly the
expected ply count and side to move. If Stockfish ignored or truncated any
token, the run stops before persistence.

## Search contract

Every position is independent:

1. `Clear Hash` is sent.
2. `isready`/`readyok` completes.
3. The move prefix and diagnostic FEN are validated.
4. `go nodes N` runs with `Threads=1`, `Hash=16` MiB by default, and
   `UCI_ShowWDL=true`.
5. The latest exact score is selected. `lowerbound` and `upperbound` lines are
   not exact values and are skipped; a search with no exact scored line fails.

The default node count is 10,000 and the accepted range is 1,000 through
1,000,000. The hash range is 1 through 1,024 MiB. One run is hard-capped at
5,000 analysed positions. Each response has a bounded timeout and the process
has an aggregate output-byte ceiling. SIGKILL is used only as a final
subprocess cleanup after graceful `quit` and terminate fail.

Fixed nodes, one thread, and cleared hash produced byte-identical derived rows
on the repeated Stockfish 18 acceptance run. That is empirical repeatability
for the pinned binary, not a promise that another engine build or platform will
produce the same evaluation.

## Score and feature semantics

UCI scores and WDL values are normalized from side-to-move into White's
perspective. Each non-mate transition compares the mover's pre-move evaluation
with the next position and assigns:

- normal: less than 50 centipawns lost;
- inaccuracy: 50 through 99;
- mistake: 100 through 199;
- blunder: at least 200.

Those thresholds are explicit research labels, not universal chess truths.
When either side of a transition is a mate score, centipawn loss and swing are
left null and the transition is counted separately as `mate_transition`.

Only positions before recorded moves are analysed. Therefore a game with `P`
plies produces `P` position evaluations and `P - 1` move transitions; the final
played move has no following non-terminal pre-move position in this contract.

## Persistence and replay

All engine run, game, position, transition, and aggregate tables are append-only
and content-hashed. SQLite requires the source acquisition to be validated and
not blocked. Repeating an identical run is a no-op; redefining its semantic
identity with different engine output fails.

If the source was already preserved and validated, `stockfish-replay-acquisition`
runs the derived engine stage with zero network requests. This is the supported
repair path after an engine protocol or parser failure.

## No-lookahead boundary

Stockfish analysis is post-game evidence. It never enters the current
pre-match snapshot or probability model. Historical engine aggregates would
become eligible for a future forecasting experiment only after a separate
time-window contract proves they were computed solely from games completed
before each forecast.
