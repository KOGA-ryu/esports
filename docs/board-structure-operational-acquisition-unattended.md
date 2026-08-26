# Unattended operational acquisition

`tools/run_board_structure_operational_acquisition_unattended.py` lets the
Linux machine execute one bounded acquisition batch without an open terminal or
continuous Codex monitoring. It is a thin operator wrapper around the accepted
BoardStructure operational acquisition runner.

It does not introduce another evidence format. The trusted mode-0600 source
store remains the resumable unit checkpoint, and the existing runner remains
responsible for exact JSON/PGN replay and bundle verification.

## What it checks

Before launch, the wrapper requires:

- Linux and a clean, pinned Git checkout;
- canonical direct manifest, output, and state paths;
- mode-0700 output and state directories;
- no manually launched acquisition runner;
- no other active unattended run;
- both network and source-write permission for live operation;
- worst-case free space for the requested one-to-three units.

The detached worker then:

1. consumes and deletes the temporary mode-0600 Chess.com contact file;
2. records the exact Git revision;
3. snapshots the manifest and every frozen source-store/raw-member generation;
4. invokes the existing source-plan, handoff, and bounded runner exactly once;
5. snapshots the frozen sources again and refuses a changed generation;
6. records elapsed time, CPU time, peak RSS, and the existing runner result;
7. writes a private terminal state of `completed` or `failed-closed`.

The worker never retries a network request or starts another batch on its own.
An interrupted unit is not accepted. A later invocation exact-replays existing
verified stores, skips completed units, and resumes at the next pending unit.
If a prior tmux session disappeared, the next start marks it
`interrupted-resumable` only after confirming that no worker lock remains.

## Linux setup

Create one private status directory next to the already private store root:

```sh
install -d -m 700 /absolute/private/acquisition-state
```

Dry run is the default and performs no network or source write:

```sh
python3 tools/run_board_structure_operational_acquisition_unattended.py start \
  --manifest /absolute/private/analysis-manifest.json \
  --output-root /absolute/private/stores \
  --state-root /absolute/private/acquisition-state \
  --maximum-units 3
```

Live execution requires both explicit permissions. Supply the public contact
through the environment so it does not appear in the process command:

```sh
PROBABILITY_LAB_CHESSCOM_CONTACT='operator-contact' \
python3 tools/run_board_structure_operational_acquisition_unattended.py start \
  --manifest /absolute/private/analysis-manifest.json \
  --output-root /absolute/private/stores \
  --state-root /absolute/private/acquisition-state \
  --maximum-units 3 \
  --write-sources \
  --live-source
```

`start` returns after creating the detached tmux worker. Closing the controlling
Mac task or terminal does not stop it. Read the current state later without any
source replay:

```sh
python3 tools/run_board_structure_operational_acquisition_unattended.py status \
  --state-root /absolute/private/acquisition-state
```

The private result is operational bookkeeping only. It does not authenticate a
chess artifact, replace source replay, claim statistical readiness, or run
Stockfish, fitting, scoring, or holdout work.
