# Chess.com PubAPI source contract

Reviewed 2026-08-15 against Chess.com's official
[Published-Data API](https://www.chess.com/news/view/published-data-api) and
[PubAPI help](https://support.chess.com/en/articles/9650547-what-is-the-pubapi-and-how-do-i-use-it).

## Public endpoints

This adapter uses only these read-only public routes:

```text
GET https://api.chess.com/pub/player/{username}/games/archives
GET https://api.chess.com/pub/player/{username}/games/{YYYY}/{MM}
GET https://api.chess.com/pub/player/{username}/games/{YYYY}/{MM}/pgn
```

The first response must contain canonical monthly URLs in ascending order. A
bounded number of latest entries is selected from that validated index. The
monthly JSON route must return games in ascending game-end-time order. The PGN
route must return standard multi-game PGN. JSON and PGN are separate exact
observations. Their canonical game identities, player identities, and resolved
results must agree in a persisted month-bundle assessment before either member
is eligible for downstream use.

The implementation accepts the documented PGN media type
`application/x-chess-pgn` and the deployed vendor form
`application/vnd.chess-pgn`. JSON accepts only JSON/JSON-LD media types. A
redirect to a different host/path, a query addition, an unexpected media type,
or a non-200 response is preserved and blocked before parsing. Final response
URLs also reject user information, explicit ports (including 443), and malformed
ports rather than laundering them through hostname normalization.

## Identification, access, and retry

No token, cookie, login, API key, Authorization header, scraper, browser, or
parallel request mechanism exists in this adapter. Live access requires both
`--live` and contact text supplied through `--contact` or
`PROBABILITY_LAB_CHESSCOM_CONTACT`. The contact appears only in a recognizable
header shaped like:

```text
User-Agent: esports-probability-lab/VERSION (public archive research; contact: CONTACT)
```

It is not part of the canonical endpoint, request ID, response object,
acquisition metadata, SQLite, diagnostics, or command output.

Chess.com documents serial access as unlimited and warns that parallel access
may receive HTTP 429. The collector makes one request at a time. When it
receives 429, it preserves and terminally blocks those exact bytes, waits the
server's `Retry-After` value with a one-to-60-second bound (five seconds when
missing or malformed), and makes exactly one more serial attempt. A second 429
stops. Other status codes and transport failures are not retried.

The byte ceiling is 64 MiB per response, the archive-index ceiling is 2,000
months, and the per-month ceiling is 100,000 games. These are defensive parser
limits, not claims about a player's actual history. JSON nesting is separately
capped at 64 levels before decoding so a small deeply nested ignored field
cannot escape into an uncaught decoder recursion failure.

## Normalized game contract

Each monthly JSON game must:

- identify one canonical `https://www.chess.com/game/live|daily/NUMBER` URL;
- include the requested player as White or Black;
- include known Chess.com result, rules, and time-class values;
- include integer ratings, a boolean rated flag, and a UTC epoch end time in
  the requested archive month;
- include a complete PGN whose `Link`, White, and Black identities match the
  JSON object, whose header and movetext contain the same resolved result, and
  whose player result codes map to that result;
- appear in nondecreasing game-end-time order without a duplicate game URL.

Game URLs may use the bare `chess.com` host, which is normalized to
`www.chess.com`. Their authority may not contain user information or any
explicit port, including port 443; malformed ports fail before canonicalization.

`source_game_id` hashes only the canonical game URL. It stays stable when a
rating, result detail, PGN annotation, or other monthly content is corrected.
The optional source UUID is retained but is not required for identity. Full PGN
and movetext are retained as normalized source fields.

The monthly PGN parser requires one or more well-formed Event-led records,
complete identity/result headers, a supported canonical Link URL, the requested
player, and a resolved result that agrees between the Result header and the
terminal movetext marker. It exposes the same stable `source_game_id` and full
record text. It does not perform chess legality or Stockfish analysis.

Result validation tokenizes only the PGN mainline. Balanced brace comments and
recursive-annotation variations are ignored, as are semicolon comments through
their newline. They cannot supply a result. Exactly one resolved mainline result
must match the header; after it, only comments or numeric NAG tokens are
allowed. Unterminated comments/variations and post-result move text fail closed.

## Evidence and version behavior

Every HTTP body is content-addressed and appended before response or parser
classification. Chess.com uses the additive `source-observations-v2` identity,
which includes request/source identity, status, final URL, normalized media
type, and content hash. This prevents identical bytes advertised once as HTML
and once as JSON or PGN from sharing a blocked/validated trust record. The
original Content-Type, Content-Length, and Retry-After remain evidence fields;
only the normalized media type is trust-identifying, while length and retry
timing are deliberately non-identifying. Existing v1 acquisition rows and
tables are retained without rewriting or automatic promotion.

Identical bytes with the same v2 trust metadata replay to the original
observation and original retrieval time. Changed bytes or changed
trust-relevant metadata create a new observation; normalized rows are keyed by
observation plus parser version, so corrections remain visible instead of
overwriting history.

Candidate, parser-error, blocked, and validated assessments reuse the common
append-only source authority. A database trigger prevents Chess.com
normalization from referencing anything except a validated, non-blocked
observation. Independently parsed JSON and PGN members remain preserved but are
not trusted output. Active `chesscom_month_bundles_v3` rows link one same-player,
same-month JSON/PGN pair and pin both parser versions plus the strict trust
contract version. Per-game `chesscom_month_bundle_games_v3` evidence records
the JSON and PGN normalized-mainline hashes, JSON rules, and each PGN's evaluated
variant semantics. The normalized mainline is the complete token sequence after
balanced comments and recursive variations are removed and whitespace is
canonicalized; changed moves therefore cannot inherit an official game identity.

Append-only v3 assessments record `candidate` then either `validated` or
`divergent`. Both application logic and database triggers require matching game
identities, player identities, resolved results, and normalized mainlines for
the bundle's exact parser versions. Under this legacy full-month contract, the
current Stockfish boundary additionally
requires JSON `rules=chess`; an absent PGN `Variant` is the standard default and
`Variant "Standard"` is an explicit compatible declaration. Any other Variant
or Chess.com rules value is preserved but makes the entire pair divergent.
A later parser's rows remain invisible until that exact parser pair has its own
strict v3 validation. Divergent or unpaired members are not returned by
`read_chesscom_game_rows` and cannot be loaded or exported as PGN. Existing v1
and v2 bundles and assessments remain auditable, but the additive v3 migration
does not copy their trust forward.

`load_validated_chesscom_pgn_read_only` opens the existing SQLite file with URI
`mode=ro` and `query_only`, rechecks the individual observation, exact parser
version, raw content hash, content-addressed path, and persisted validated
bundle, then reads the already-existing evidence bytes. It never constructs a
store, applies migrations, creates paths, or changes permissions. A legacy exact
validated PGN with no active strict v3 bundle fails closed and is left
byte-for-byte unchanged; it never silently inherits the new trust state.
`export-chesscom-pgn` validates and hashes the acquisition in dry-run mode by
default through that read-only path. `--write` uses the same read-only source
path plus an atomic destination create, requires the destination directory to
exist, and refuses to overwrite any path. Only ingestion performs source-ledger
migrations or writes.

Mixed-variant months have a separate additive boundary documented in
[`chesscom-variant-quarantine.md`](chesscom-variant-quarantine.md). Its pinned
parser pair accounts for every raw record, retains nonstandard records in
content-addressed typed quarantine receipts, and may trust only an exact,
nonempty standard JSON/PGN set. It never relabels that subset as a complete
month and does not alter the legacy parser or any existing bundle identity.

## Acceptance state and licensing boundary

Automated acceptance remains network-free and uses freely authored fixtures
with invented accounts, URLs, UUIDs, ratings, timestamps, and games. A later
isolated, operator-approved acceptance made exactly three serial requests
(index, JSON, and PGN) for the official `magnuscarlsen` August 2026 archive,
validated a 50-game strict v3 bundle, and retained it only in an ignored local
store. No real source response or bulk corpus is committed.

The PubAPI republishes public game data and is read-only. This project retains
only operator-requested evidence in local ignored stores. It does not reproduce
Chess.com board palettes, piece designs, sounds, move-classification glyphs, or
other branded presentation assets.
