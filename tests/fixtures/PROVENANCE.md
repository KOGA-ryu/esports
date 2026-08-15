# Fixture provenance

`synthetic_games.pgn` was freely authored for this repository on 2026-08-15.
Its people, games, ratings, events, sites, and moves are synthetic. It is small
by design and proves deterministic mechanics only; it cannot validate model
quality or real-world calibration.

`lichess_user_games.ndjson` is also freely authored synthetic data. Its object
shape follows the public Lichess `GameJson` schema reviewed on 2026-08-15, but
its game IDs, usernames, ratings, timestamps, and outcomes are invented. It was
not downloaded from Lichess and makes no claim about a real account.

`lichess_engine_games.ndjson` is a freely authored two-game synthetic move
fixture. It uses legal SAN move sequences for Fool's Mate and Scholar's Mate,
with invented IDs, users, ratings, and timestamps. It was not downloaded from
Lichess and contains no engine output.
