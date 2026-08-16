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

`puzzle_candidates_v1.jsonl` is a freely authored structural fixture for the
versioned puzzle interchange. Its game, position, acquisition, engine, theme,
and validation references are invented. The candidate and engine-validated
lines deliberately describe the same syntactic position and solution to prove
the two-identity lifecycle. No engine was run, and the fixture makes no claim
that the line is a useful or legally validated chess puzzle.

`chesscom_archive_index.json`, `chesscom_month_2025_01.json`, and
`chesscom_month_2025_01.pgn` were freely authored on 2026-08-15 from the
published Chess.com PubAPI field and PGN contracts. Every game URL, UUID,
rating, timestamp, result, and move record is invented. `hikaru-fixture` is a
synthetic test identifier, not a capture of Hikaru Nakamura or any Chess.com
account. No Chess.com endpoint was contacted to create these fixtures.

`tactical_games.pgn` is a freely authored synthetic standard-start PGN. Its
comment, NAG, and side variation exercise mainline-only tactical import without
representing a historical game.
