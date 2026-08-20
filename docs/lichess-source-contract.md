# Lichess source contract

Reviewed 2026-08-15 against Lichess's official
[user-game export specification](https://lichess.org/api#tag/Games/operation/apiGamesUser),
[OpenAPI source](https://github.com/lichess-org/api/blob/master/doc/specs/tags/games/api-games-user-username.yaml),
and [API usage guidance](https://lichess.org/page/api-tips).

## Request

The only live route is:

```text
GET https://lichess.org/api/games/user/{username}
Accept: application/x-ndjson
```

The URL explicitly requests `rated=true`, `finished=true`, `ongoing=false`,
`sort=dateAsc`, selected `perfType` values, and a bounded `max`. Moves, clocks,
evaluations, accuracy, opening, division, FEN, PGN embedding, tags, and literate
annotations are disabled because pre-match calibration does not need them.

The post-game Stockfish command uses the same route and trust boundary but sets
`moves=true`. Lichess supplies SAN move text. That source text stays in the
exact preserved NDJSON and is converted to UCI only by the separately versioned
strict replay adapter. Lichess-provided engine evaluations remain disabled.

The client is anonymous: it has no token setting, Authorization header, OAuth
flow, or ParlAWL credential bridge. The configured maximum is 1,000 games and
the response byte ceiling is 32 MiB. Network use requires the explicit `--live`
flag; dry-run prints the public request and creates nothing.

The requested `max` is also enforced locally. A live acceptance response
slightly exceeded the requested count, so the adapter now validates all NDJSON
objects up to a separate hard response ceiling of 1,100 objects, then selects
only the earliest requested number for research. The exact overshooting body
remains preserved; extra valid records are not promoted or linked.

## Rate and failure behavior

Lichess documents streamed anonymous exports at 20 games per second, but the
program makes only one request and does not control server-side stream pacing.
It never opens concurrent requests and never retries. Lichess's guidance says
that after HTTP 429 clients should wait a full minute. A 429 body is preserved,
marked blocked, and returned as an instruction to wait; the program does not
sleep and retry behind the operator's back.

Every returned HTTP body is preserved before classification. Non-200 status,
unexpected final host/path/query, or non-NDJSON content is blocked and never
parsed or linked. Transport failure before any response creates no fabricated
acquisition.

## Accepted game semantics

Each NDJSON object must be a finished rated standard game, match the requested
performance filter, contain the requested registered user, contain both stable
user IDs and integer ratings, and have a supported resolved winner/draw state.
`createdAt` becomes event start; `lastMoveAt` becomes result observation time.
Duplicate IDs, wrong ordering, ambiguous outcomes, anonymous/AI players,
malformed JSON, and filter violations make the preserved acquisition a parser
error with zero match links. Historical eight-character game IDs containing
letters, digits, `_`, or `-` are accepted because those shapes occurred in the
official live response.

After the local sample cap, a game is eligible for the sequential backtest only
when the preceding selected game's `lastMoveAt` is strictly earlier than its
`createdAt`. Equal or overlapping starts are retained in raw evidence but
excluded from calibration and match links. Response, capped, excluded, and
promoted counts are all reported.

Lichess's `players.*.rating` is treated as a rating declared for that historical
game. It is useful as a retrospective pre-match feature but the current
acquisition time is not rewritten to the game date. The project does not claim
these forecasts existed live.

## Licensing boundary

This adapter requests public game records and retains their source URL and
exact bytes for reproducibility. No live response or generated evidence store is
committed to this repository. Deterministic tests use freely authored synthetic
NDJSON only. Lichess separately publishes bulk database exports under CC0, but
This project does not download or redistribute that corpus.
