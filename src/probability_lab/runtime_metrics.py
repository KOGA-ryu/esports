"""Opt-in, context-local runtime metrics for development profiling.

This module records process behavior only. Its report is never accepted as a
source receipt and is not consulted by semantic contracts.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import wraps
import json
import math
import resource
import sys
from time import perf_counter
from typing import Callable, Iterator, ParamSpec, TypeVar


RUNTIME_METRICS_VERSION = "probability-lab-runtime-metrics-v1"
MAX_RUNTIME_METRICS_BYTES = 65_536
_MAX_PHASES = 16
_COUNTERS = (
    "binding_rebuilds", "canonical_bytes", "canonical_encodes",
    "content_mapping_materializations", "dependence_rebuilds",
    "expansion_rebuilds", "inventory_rebuilds", "partition_rebuilds",
    "render_calls", "validate_calls",
)
_PHASES = (
    "binding_rebuild", "dependence_rebuild", "expansion_rebuild",
    "inventory_rebuild", "partition_rebuild", "render", "validate",
)
P = ParamSpec("P")
T = TypeVar("T")


class RuntimeMetricsError(ValueError):
    """Raised when a metrics report or output destination is not safe."""


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


@dataclass(frozen=True, slots=True)
class RuntimePhaseMetrics:
    calls: int
    wall_seconds: float
    user_seconds: float
    system_seconds: float
    peak_rss_bytes: int

    def __post_init__(self) -> None:
        if type(self.calls) is not int or not 0 <= self.calls <= 1_000_000_000:
            raise RuntimeMetricsError("phase calls are outside the bounded range")
        if any(not isinstance(item, float) or not math.isfinite(item) or item < 0.0 for item in (
            self.wall_seconds, self.user_seconds, self.system_seconds
        )):
            raise RuntimeMetricsError("phase durations must be nonnegative floats")
        if type(self.peak_rss_bytes) is not int or self.peak_rss_bytes < 0:
            raise RuntimeMetricsError("phase peak RSS must be a nonnegative integer")

    def to_mapping(self) -> dict[str, object]:
        return {"calls": self.calls, "peak_rss_bytes": self.peak_rss_bytes,
                "system_seconds": self.system_seconds, "user_seconds": self.user_seconds,
                "wall_seconds": self.wall_seconds}


@dataclass(frozen=True, slots=True)
class RuntimeMetricsReport:
    counters: tuple[tuple[str, int], ...]
    phases: tuple[tuple[str, RuntimePhaseMetrics], ...]
    contract_version: str = RUNTIME_METRICS_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != RUNTIME_METRICS_VERSION:
            raise RuntimeMetricsError("runtime metrics contract version is unsupported")
        if type(self.counters) is not tuple or len(self.counters) != len(_COUNTERS):
            raise RuntimeMetricsError("runtime metrics counters are incomplete")
        if tuple(name for name, _ in self.counters) != _COUNTERS:
            raise RuntimeMetricsError("runtime metrics counters are not canonical")
        for _, count in self.counters:
            if type(count) is not int or not 0 <= count <= 1_000_000_000_000:
                raise RuntimeMetricsError("runtime metrics counter is outside its bound")
        if type(self.phases) is not tuple or len(self.phases) > _MAX_PHASES:
            raise RuntimeMetricsError("runtime metrics phases exceed their bound")
        if tuple(name for name, _ in self.phases) != tuple(sorted(name for name, _ in self.phases)):
            raise RuntimeMetricsError("runtime metrics phases are not canonical")
        for name, phase in self.phases:
            if name not in _PHASES or not isinstance(phase, RuntimePhaseMetrics):
                raise RuntimeMetricsError("runtime metrics phase is unsupported")
            phase.__post_init__()

    def to_mapping(self) -> dict[str, object]:
        return {"contract_version": self.contract_version, "counters": dict(self.counters),
                "phases": {name: value.to_mapping() for name, value in self.phases}}


class _Recorder:
    __slots__ = ("closed", "counters", "phases")

    def __init__(self) -> None:
        self.closed = False
        self.counters = {name: 0 for name in _COUNTERS}
        self.phases: dict[str, list[float | int]] = {}

    def count(self, name: str, amount: int = 1) -> None:
        if not self.closed:
            self.counters[name] += amount

    def complete_phase(self, name: str, wall: float, usage: resource.struct_rusage) -> None:
        if self.closed:
            return
        end = resource.getrusage(resource.RUSAGE_SELF)
        row = self.phases.setdefault(name, [0, 0.0, 0.0, 0.0, 0])
        row[0] = int(row[0]) + 1
        row[1] = float(row[1]) + max(0.0, perf_counter() - wall)
        row[2] = float(row[2]) + max(0.0, end.ru_utime - usage.ru_utime)
        row[3] = float(row[3]) + max(0.0, end.ru_stime - usage.ru_stime)
        row[4] = max(int(row[4]), _rss_bytes())

    def snapshot(self) -> RuntimeMetricsReport:
        return RuntimeMetricsReport(
            counters=tuple((name, self.counters[name]) for name in _COUNTERS),
            phases=tuple((name, RuntimePhaseMetrics(*row)) for name, row in sorted(self.phases.items())),
        )


_CURRENT: ContextVar[_Recorder | None] = ContextVar("probability_lab_runtime_metrics", default=None)


class RuntimeMetricsSession:
    """A context-local collection session; instrumentation is inert otherwise."""

    __slots__ = ("_recorder", "_token", "report")

    def __init__(self) -> None:
        self._recorder = _Recorder()
        self._token: Token[_Recorder | None] | None = None
        self.report: RuntimeMetricsReport | None = None

    def __enter__(self) -> RuntimeMetricsSession:
        if self._token is not None:
            raise RuntimeMetricsError("runtime metrics session cannot be re-entered")
        self._token = _CURRENT.set(self._recorder)
        return self

    def __exit__(self, *_: object) -> None:
        if self._token is None:
            raise RuntimeMetricsError("runtime metrics session was not entered")
        self._recorder.closed = True
        self.report = self._recorder.snapshot()
        _CURRENT.reset(self._token)
        self._token = None

    def snapshot(self) -> RuntimeMetricsReport:
        if self.report is not None:
            return self.report
        return self._recorder.snapshot()


def active_runtime_metrics() -> bool:
    recorder = _CURRENT.get()
    return recorder is not None and not recorder.closed


def record_counter(name: str, amount: int = 1) -> None:
    recorder = _CURRENT.get()
    if recorder is None or recorder.closed:
        return
    if name not in _COUNTERS or type(amount) is not int or amount < 0:
        raise RuntimeMetricsError("runtime metrics counter request is unsupported")
    recorder.count(name, amount)


def record_content_mapping_materialization() -> None:
    record_counter("content_mapping_materializations")


def record_canonical_encode(value: str) -> None:
    """Observe one UTF-8 canonical payload without changing serialization errors."""
    recorder = _CURRENT.get()
    if recorder is None or recorder.closed:
        return
    try:
        byte_count = len(value.encode("utf-8"))
    except UnicodeError:
        # ``canonical_json`` historically permits returning this string.  The
        # observer must not turn a later caller-owned encoding failure into a
        # different serialization failure here.
        return
    recorder.count("canonical_encodes")
    recorder.count("canonical_bytes", byte_count)


@contextmanager
def runtime_phase(name: str) -> Iterator[None]:
    recorder = _CURRENT.get()
    if recorder is None or recorder.closed:
        yield
        return
    if name not in _PHASES:
        raise RuntimeMetricsError("runtime metrics phase is unsupported")
    try:
        started, usage = perf_counter(), resource.getrusage(resource.RUSAGE_SELF)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            recorder.complete_phase(name, started, usage)
        except Exception:
            pass


def runtime_operation(phase_name: str, counter_name: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorate an operation without changing its inputs, results, or errors."""
    if phase_name not in _PHASES or counter_name not in _COUNTERS:
        raise RuntimeMetricsError("runtime metrics operation is unsupported")

    def decorate(function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            recorder = _CURRENT.get()
            if recorder is None or recorder.closed:
                return function(*args, **kwargs)
            recorder.count(counter_name)
            with runtime_phase(phase_name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def render_runtime_metrics_bytes(value: RuntimeMetricsReport) -> bytes:
    if not isinstance(value, RuntimeMetricsReport):
        raise RuntimeMetricsError("runtime metrics report must be typed")
    try:
        value.__post_init__()
        raw = (json.dumps(value.to_mapping(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    except RuntimeMetricsError:
        raise
    except (AttributeError, TypeError, ValueError, UnicodeError) as exc:
        raise RuntimeMetricsError("runtime metrics report is structurally forged") from exc
    if len(raw) > MAX_RUNTIME_METRICS_BYTES:
        raise RuntimeMetricsError("runtime metrics output exceeds its byte bound")
    return raw
