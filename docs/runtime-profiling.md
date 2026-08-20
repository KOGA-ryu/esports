# Opt-in runtime profiling

`probability_lab.runtime_metrics` is a development-only, context-local counter
layer. It is disabled by default and never enters a DTO, semantic ID,
canonical research artifact, source receipt, or scientific decision.

Use one lexical session around a bounded representative invocation:

```python
from probability_lab.runtime_metrics import RuntimeMetricsSession, render_runtime_metrics_bytes

with RuntimeMetricsSession() as metrics:
    # Call an inventory, expansion, binding, or partition public API here.
    result = run_representative_work()

assert metrics.report is not None
report_bytes = render_runtime_metrics_bytes(metrics.report)
```

The module intentionally has no writer. A caller that persists `report_bytes`
must select a non-source-store destination and create it explicitly with mode
0600. The report is diagnostic data, not proof about the run it observed.

Counters count attempted instrumented operations. Rebuild counters count each
physical DTO reconstruction. Their phase interval follows the instrumented
reconstruction boundary: inventory, expansion, and binding include their
source checks, while partition/dependence can reuse a source replay completed
immediately beforehand in the enclosing validation phase. Validation and
render counters count calls to their public boundaries. `canonical_encodes`
counts `canonical_json` calls; its paired `canonical_bytes` counts the UTF-8
JSON payload only, excluding later trailing newlines.
`content_mapping_materializations` counts retained-source root content mappings
for the inventory, expansion plan, source-binding plan, partition receipt,
dependence audit, partition decision, and combined planning artifact. It
deliberately does not count every nested DTO mapping.

Phase rows aggregate wall, user CPU, system CPU, and process high-water RSS
for inventory rebuild, expansion rebuild, source binding rebuild, partition and
dependence rebuild, validation, and rendering. Sessions are context-local:
nested sessions suspend their parent recorder, and independent threads start
disabled unless they explicitly enter their own session. Async child contexts
created during an active session intentionally aggregate into that session;
copied contexts cannot mutate a recorder after its lexical session closes.

## Reproducible candidate-pipeline benchmark

`tools/benchmark_candidate_pipeline.py` is the fixed synthetic benchmark for
optimization work. It never accepts a manifest, source store, arbitrary module,
command, network collector, or engine process. Dry run is the default and
performs no subprocess or filesystem write:

```sh
cd /Users/kogaryu/Documents/ChatGPT/esports
.venv/bin/python -B tools/benchmark_candidate_pipeline.py \
  --fixture micro \
  --output-dir /private/tmp/candidate-pipeline-benchmark
```

Explicit execution launches fresh Python worker processes. Each worker builds
the same two-game synthetic evidence fixture in a private temporary directory,
runs one untimed warmup, and then executes the fixed inventory, expansion,
source-binding, and partition render/replay path. Timing workers run with
runtime metrics disabled; a separate worker records deterministic counters.

```sh
.venv/bin/python -B tools/benchmark_candidate_pipeline.py \
  --fixture micro --execute --create-output-dir \
  --output-dir /private/tmp/candidate-pipeline-benchmark
```

`micro` measures five fresh processes with one pipeline iteration each.
`medium` measures seven fresh processes with five iterations each. These fixed
workloads are benchmark sizes, not scientific sample sizes. Every worker must
agree on the exact inventory, expansion, binding, and partition IDs, hashes,
and bytes before a report is written. The output root and per-run directory are
mode 0700; the bounded canonical diagnostic report is mode 0600. Reports are
performance diagnostics only and cannot authenticate a source corpus or unlock
training, scoring, calibration, or a holdout.
