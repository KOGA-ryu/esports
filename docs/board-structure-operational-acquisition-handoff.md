# BoardStructure operational acquisition handoff

`board_structure_operational_acquisition_handoff.py` converts the selected
future-baseline player-months into a portable Linux-worker schedule. It is a
dry run: constructing or rendering it performs no network request, creates no
checkpoint or database, and binds no local path.

Each unit retains the complete source expansion unit, including the exact
target side IDs, known overlap games, opponents, unordered pairs, source
lineages, and supporting bundles. It schedules exactly two canonical Chess.com
requests in rank order: monthly JSON and then monthly PGN. The request URL,
content type, and request identity come from `ChessComRequest`; the handoff
does not duplicate endpoint construction.

The portable `store_binding_key` is only a join key. A Linux operator must bind
it to a direct source store and checkpoint directory in a later, explicitly
authorized execution step. Those machine-local paths are deliberately absent
from the handoff identity and display mapping.

## Clock and source limits

Acquiring a player-month now cannot repair operational evidence for games that
already happened. Every unit therefore keeps historical repairs at zero. It
can support a future target only when that target starts strictly after both
source retrievals and the required analysis have completed. The handoff does
not invent that cutoff.

Archive yield remains `unknown-not-estimated`, and source revision remains
`exact-bundle-selection-required`. A known reciprocal game justifies the
request; it does not prove the counterpart archive still contains a usable
standard game or that a correction should be selected.

## Claim boundary

The handoff is an operator schedule, not an authenticated source artifact. Its
ID and mapping are deterministic structural conveniences. Only the file
builder freshly rebuilds the upstream operational expansion plan, and the
returned mapping does not claim durable replay authentication.

No outcome, opening, rating, engine result, feature value, real-person/FIDE
identity, effective sample size, fit, probability, score, or holdout is used.
The handoff grants no network or write permission and executes nothing.
