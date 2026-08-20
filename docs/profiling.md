# Local profiling setup

`tools/profile_chess_pipeline.py` is an operator-only wrapper around one fixed
read-only action: `audit-chess-candidate-expansion-sources`. It cannot select a
network collector, engine, acquisition action, arbitrary module, arbitrary
script, or `--write` publication. Its default is a redacted dry plan with no
subprocesses and no filesystem writes. The wrapper is strictly
unprivileged-only: every `--execute` invocation refuses effective root before
profiler discovery, version probing, or output creation.

Profile captures are private local diagnostics, not portable research
artifacts. They can contain filenames and call stacks, so keep their dedicated
directory out of source control and do not upload them without review.

## One-time developer tooling

Keep optional profilers out of the runtime dependency manifest. The wrapper
looks first in this ignored venv and then on `PATH`; it does not activate the
venv or install anything itself.

```sh
cd /Users/kogaryu/Documents/ChatGPT/esports
.venv/bin/python -m venv work/profiling-tools-venv
work/profiling-tools-venv/bin/python -m pip install memray scalene line_profiler
brew install py-spy
```

Run `--help` or a plan first. A dry plan does not run a version command, so its
availability value is only an executable discovery result. An execute run
performs a bounded `--version` probe and reports the exact version.

## Synthetic smoke capture

This proves setup without reading a manifest or replaying the corpus. The
output directory is newly created as mode `0700`, and the capture is required
to be a direct mode `0600` regular file.

```sh
.venv/bin/python tools/profile_chess_pipeline.py \
  --mode cprofile --smoke --execute --create-output-dir \
  --output-dir /private/tmp/esports-profile-smoke
```

Replace `cprofile` with `memray` or `scalene` to validate each optional tool
after installation. On non-macOS hosts, `py-spy` is also available through the
wrapper. The wrapper never uses a shell.

The fixed smoke target keeps one CPU-heavy Python frame active for two seconds.
That is long enough for py-spy's 100 Hz sampler and Scalene's line sampler to
emit a capture, while remaining a bounded local setup check.

On macOS, py-spy requires an elevated tracer even when it launches the child
itself. This wrapper deliberately refuses py-spy on macOS, including when it
is started through `sudo`: it does not execute third-party profiler discovery,
environment handling, or output ownership handoff as root. For a separately
authorized manual smoke capture, audit and run this explicit command outside
the wrapper, then inspect its root-owned output with the same elevated account:

```sh
sudo /opt/homebrew/bin/py-spy record --output /private/tmp/esports-pyspy-manual.svg \
  --duration 15 --rate 100 -- \
  /Users/kogaryu/Documents/ChatGPT/esports/.venv/bin/python \
  /Users/kogaryu/Documents/ChatGPT/esports/tools/profile_smoke_target.py
```

Memray attachment injects through a debugger and can crash or deadlock its
target. This wrapper intentionally supports neither attachment route: it
always launches a disposable profiling process under the selected tool.

## Bounded frozen-manifest capture

First choose a small, already frozen local fixture; do not use an acceptance
run as the first profile. The timeout must be between 1 and 900 seconds (120
seconds by default). The manifest must be an absolute, direct, singly-linked
regular file; the wrapper snapshots its identity and rejects a changed or
rebound file after profiling. The output root must be an absolute, direct mode
`0700` directory.

```sh
.venv/bin/python tools/profile_chess_pipeline.py \
  --mode cprofile --execute --timeout-seconds 120 \
  --manifest /absolute/path/to/small-frozen-analysis-manifest.json \
  --output-dir /absolute/path/to/existing-profile-output
```

For an empty output root, add `--create-output-dir`. Each execution creates an
unpredictably named private mode-`0700` run directory below it. The underlying
command is fixed to the source-binding audit with no output-write flag.

Use `cprofile` for exact call counts on small fixtures, Memray for allocation
captures, and Scalene for its JSON CPU/memory report. On non-macOS hosts,
`py-spy` provides sampled CPU flame graphs through this wrapper. Compare
captures only when using the same manifest, mode, and timeout.
