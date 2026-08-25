# BoardStructure operational-history expansion

`board_structure_operational_expansion.py` turns the outcome-blind eight-day
pre-fit diagnostic into an exact player-month planning queue. It performs one
authenticated replay, derives all six BoardStructure descriptive chunks once,
and writes nothing.

## The clock boundary

Operational evidence for a historical target must have been retrieved and
analyzed strictly before that target started. A bundle downloaded today cannot
repair a game that already happened. The plan therefore preserves three exact
historical deficit sets and always reports zero historical repairs:

- evaluation sides whose player was absent from development;
- evaluation sides with no operationally available development history; and
- evaluation sides without a complete operational 10-game window.

Equality is excluded. A prior game whose source availability equals the target
start is not operational history.

## What a planned unit means

One unit is an exact Chess.com handle and the calendar month of its observed
evaluation game. It retains the target side IDs, stable source-game IDs,
opponents, unordered pairs, and every supporting source lineage and bundle
receipt. An existing exact player-month is listed separately and is never
reacquired.

Non-frozen units are ranked by:

1. player absent from development;
2. no operational history;
3. incomplete operational window;
4. known target-game and pair coverage;
5. earliest target time; and
6. canonical player ID and month.

The default policy selects at most 32 units from at most 512 ranked units.
Selection is an operator planning batch, not an acquisition command.

The observed game is only a known reciprocal-overlap opportunity. The
counterpart archive may have changed or may require correction resolution, so
archive presence and yield remain `unknown-not-estimated` until an exact bundle
is selected. No real-person or FIDE identity is inferred from a handle.

## Future use only

A selected month can support operational evidence only for a future target
whose start is strictly later than exact bundle retrieval and analysis
completion. The plan does not invent that future cutoff and does not claim a
September game exists.

The deterministic plan ID and display mapping are structural conveniences, not
source-authenticating publication receipts. The builder is the replay-backed
operation. No network request, Chess.com acquisition, Stockfish process,
database write, feature transformation, effective-sample-size estimate,
holdout use, fit, probability, or score occurs here.

## Current read-only observation

The authenticated August corpus produces 304 non-frozen candidate
player-months and 10 already-frozen deficit baselines across 314 affected
players. The first 32 conditional units cover 169 exact evaluation sides and
169 known reciprocal-game opportunities. Historical repair remains zero.

The first ten handles are `emdash_123`, `xueshanbaolong`, `reality-stone`,
`varunkrishnanchess`, `theredking89`, `rapidman01`, `imaster_01`,
`psaronidrone`, `anujshrivatri21`, and `arush2404`. Every one is absent from
development for its retained evaluation games and has no operationally
available history there. These are exact Chess.com identifiers only; the plan
makes no claim about real-person identity.

Current structural identities:

- policy: `chess-board-structure-operational-expansion-policy-v1:91d601f4366e6e637a5b2b11085ef0b1ae029ebe1f621d9b4123cc7203ad1bbf`
- plan: `chess-board-structure-operational-expansion-plan-v1:39717e9c57485c3ba28f971f70f23aaea3e99e01108e5d1585aff204a1a814d9`
