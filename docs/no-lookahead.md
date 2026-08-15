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

## What the boundary proves

It proves that this implementation does not update its internal rating state
with a match result before forecasting that match, and that earlier results used
for a later forecast satisfy the declared chronology. It does not prove that a
historical PGN, rating, roster, market quote, or news item was available in real
time. That requires separately preserved acquisition evidence.
