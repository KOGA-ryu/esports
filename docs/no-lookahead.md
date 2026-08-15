# No-lookahead contract

The lab distinguishes an event time, an evidence availability time, a forecast
`as_of_utc`, and an outcome observation time. Every timestamp is timezone-aware
UTC.

## Rules

1. A forecast is constructed with an immutable `as_of_utc` no later than its
   event start.
2. Its feature snapshot records the exact ratings and model parameters used.
3. Internal ratings start from an explicit model prior and change only after a
   preceding outcome has been resolved.
4. A preceding outcome must be observed **strictly before** the next event. If
   not, the run fails closed instead of using it.
5. Different matches at one timestamp are rejected because their update order
   would be ambiguous.
6. For one PGN game, where no completion timestamp exists, prediction is
   recorded first at the event timestamp and its outcome is resolved second.
7. Declared `WhiteElo` and `BlackElo` values are preserved in source metadata
   but are not baseline inputs. A resolved PGN obtained after the event cannot
   establish that those ratings were available to this system beforehand.
8. Forecasting happens before the model update in code and in the ledger.

Sorting source rows by event time is allowed; inventing an order for timestamp
ties is not. A future live system will need independently captured availability
timestamps and cannot reuse the PGN fallback as proof of live publication.

## Lichess timestamps and retrospective availability

For a validated Lichess game, `createdAt` is the event start and `lastMoveAt` is
the earliest outcome-observation time accepted by this adapter. The export is
sorted oldest first. The chronological model requires each preceding result to
be observed strictly before the next event starts. Equal-time or overlapping
games remain in the preserved response but are deterministically excluded from
the sequential calibration sample instead of receiving a guessed update order.
The exclusion count is explicit in the live command output and acquisition
assessment.

The acquisition itself occurs when this program downloads the historical
export, often long after every game. Therefore a backtest snapshot at
`createdAt` means “features whose semantics describe the pre-match state,” not
proof the program actually possessed those bytes then. Every Lichess snapshot
labels its source rating as retrospective, and reports repeat that no historical
forecast is claimed to have existed live.

Parameter selection uses only the chronological training partition. Held-out
outcomes are unavailable to selection. Once parameters are fixed, test games
are forecast in order; a result can affect a later test forecast only after its
recorded `lastMoveAt` boundary.

## Stockfish is post-game evidence

Every Stockfish position depends on moves that occurred after the game began.
Its evaluations, move-loss categories, mate transitions, volatility, and game
aggregates are therefore stored in a separate post-game evidence class. They do
not receive a forecast `as_of_utc`, do not enter a `PreMatchFeatureSnapshot`,
and cannot be joined into the current pre-match Davidson-Elo model.

These features can later describe historical player tendencies only after a
new experiment defines a strictly earlier training window and freezes aggregates
before each forecasted game. This milestone does not make that inference.

## What the boundary proves

It proves that this implementation does not update its internal rating state
with a match result before forecasting that match, and that earlier results used
for a later forecast satisfy the declared chronology. It does not prove that a
historical PGN, rating, roster, market quote, or news item was available in real
time. That requires separately preserved acquisition evidence.
