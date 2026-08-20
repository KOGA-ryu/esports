# Chess.com mixed-variant quarantine contract

`chesscom-exact-standard-subset-with-quarantine-v1` is an additive source
contract for a Chess.com archive month that contains standard chess and one or
more unsupported variants. It does not reinterpret the legacy all-record
parser, and it does not claim that its admitted games are a complete month.

## Atomic classification

The JSON parser accounts for every element of the bounded `games` array.
Records with `rules=chess` must satisfy the existing complete JSON/embedded-PGN
contract. A record with another known Chess.com rules value must still have a
canonical URL, unique stable source-game ID, requested-player participation,
bounded player/rating/result/control fields, valid month chronology, and a
content-addressed canonical raw-record hash. It is then recorded as
`nonstandard_json_rules`; its missing embedded PGN cannot poison standard
records.

The monthly PGN parser similarly accounts for every Event-led record. A PGN
whose exact `Variant` declaration is neither absent nor `Standard` is routed by
its canonical Link and player identities, content-addressed, and recorded as
`nonstandard_pgn_variant` without interpreting its variant movetext as standard
chess. A default/declared-standard PGN must pass the full strict parser.

Malformed routing identity, duplicate game identity, unknown rules, a missing
standard embedded PGN, a JSON `rules=chess`/nonstandard-PGN contradiction, or
an unclassified record remains a hard parser error. Quarantine is never a
generic exception catcher.

## Pair trust

The independently admitted standard JSON and PGN identity sets must be equal,
nonempty, and agree exactly on canonical URL, White/Black identities, resolved
result, and normalized-mainline hash. The bundle uses the existing routable
`chesscom-month-bundle-v2` identity namespace, but its semantic input pins the
new JSON parser, PGN parser, and quarantine contract versions. Legacy bundle
IDs and inventory row IDs are unchanged.

Append-only v4 receipts retain:

- raw, admitted, and quarantined counts for each source member;
- every quarantined record number, source-game ID, canonical URL, typed reason,
  variant detail, and raw-record SHA-256;
- admitted bundle count and the union count of quarantined source-game IDs.

The trusted inventory reopens and hashes both exact raw observations, reparses
them under the pinned subset parsers, reconstructs normalized games and all
quarantine/coverage rows, checks source and bundle assessment clocks, and only
then emits the bundle. Public subset coverage explicitly carries
`full_month_completeness_claimed=false`.

## CLI and authority

Dry run is the default and creates nothing:

```sh
python -m probability_lab ingest-chesscom-standard-subset PLAYER \
  --store /absolute/path/to/player.sqlite3
```

Live access remains serial, explicitly authorized, and contact-identified:

```sh
python -m probability_lab ingest-chesscom-standard-subset PLAYER \
  --store /absolute/path/to/player.sqlite3 \
  --months 1 --live --contact CONTACT
```

The command is deliberately separate from `ingest-chesscom-player`; existing
operators do not silently change parser contracts. It performs source
acquisition and trust recording only. It does not run Stockfish, create
performance evidence, construct training rows, fit, score, or consume a
holdout. Downstream engine replay remains blocked until its own source adapter
explicitly supports this contract.
