"""Shared identity contract for persisted performance-analysis runs.

Recognizing a run ID is deliberately weaker than trusting its evidence.  The
helpers here only classify the two frozen namespaces; downstream consumers
must still call :func:`read_persisted_performance_runs` before making a source
or semantic claim.
"""

from __future__ import annotations

import re
from typing import Final, Literal

from probability_lab.domain import DomainValidationError


PERFORMANCE_RUN_V1_NAMESPACE: Final = "performance-analysis-run-v1"
PERFORMANCE_RUN_V2_NAMESPACE: Final = "performance-analysis-run-v2"
SUPPORTED_PERFORMANCE_RUN_NAMESPACES: Final = (
    PERFORMANCE_RUN_V1_NAMESPACE,
    PERFORMANCE_RUN_V2_NAMESPACE,
)
PERFORMANCE_RUN_ID_RE: Final = re.compile(
    r"^performance-analysis-run-v(?:1|2):[0-9a-f]{64}$",
    re.ASCII,
)


class PerformanceRunContractError(DomainValidationError):
    """A persisted performance run identity is malformed or unsupported."""


def performance_run_version(run_id: object) -> Literal[1, 2]:
    """Return the frozen identity version without claiming evidence validity."""

    if not isinstance(run_id, str) or PERFORMANCE_RUN_ID_RE.fullmatch(run_id) is None:
        raise PerformanceRunContractError("performance run identity is malformed")
    return 1 if run_id.startswith(f"{PERFORMANCE_RUN_V1_NAMESPACE}:") else 2


def is_supported_performance_run_id(run_id: object) -> bool:
    """Return whether *run_id* belongs to one frozen persisted-run namespace."""

    return isinstance(run_id, str) and PERFORMANCE_RUN_ID_RE.fullmatch(run_id) is not None


__all__ = [
    "PERFORMANCE_RUN_ID_RE",
    "PERFORMANCE_RUN_V1_NAMESPACE",
    "PERFORMANCE_RUN_V2_NAMESPACE",
    "SUPPORTED_PERFORMANCE_RUN_NAMESPACES",
    "PerformanceRunContractError",
    "is_supported_performance_run_id",
    "performance_run_version",
]
