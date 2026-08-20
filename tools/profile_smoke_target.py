"""Small deterministic CPU target for validating external profiler setup."""

from __future__ import annotations

import time


SMOKE_CPU_SECONDS = 2.0


def main() -> None:
    total = 0
    deadline = time.perf_counter() + SMOKE_CPU_SECONDS
    value = 0
    while time.perf_counter() < deadline:
        total += (value * value) % 97
        value += 1
    if total <= 0:
        raise RuntimeError("synthetic profiler target did not run")


if __name__ == "__main__":
    main()
