# BoardStructure operational acquisition runner

The runner consumes the authenticated operational handoff and advances at most
three pending player-month units per invocation. Dry run is the default. Live
collection requires both `--write-sources` and `--live-source`, plus a public
Chess.com contact supplied by `--contact` or
`PROBABILITY_LAB_CHESSCOM_CONTACT`.

Each unit is collected serially as monthly JSON followed by monthly PGN using
the existing standard-subset collector. Collection occurs in a private staging
directory. Only an exact, raw-replayable trusted bundle is published to a new
dedicated mode-0600 SQLite store.

The store is the crash-safe unit checkpoint. On resume, the runner replays each
existing store read-only. Exactly one trusted bundle for the planned canonical
player and month is required; otherwise the run stops. Completed stores are
skipped and the next pending units are selected. The result reports the exact
bundle plus JSON and PGN acquisition IDs. Accepted/frozen corpus stores are
never destinations.

The output directory must already exist as a direct operator-owned mode-0700
directory. Store filenames are deterministic and contain the handoff sequence,
canonical Chess.com handle, and month. The contact value is used only in the
HTTP User-Agent and does not enter the result mapping.

This operation acquires source evidence only. It performs no BoardStructure
analysis, engine work, historical availability repair, fitting, scoring, or
holdout use.
