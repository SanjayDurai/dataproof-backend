"""Core result types for the DQ platform.

Every check (built-in or AI-generated) returns Findings. A run aggregates them
into a scored report consumed by the API and UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class Status(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


# The six canonical data quality dimensions every project gets for free.
class Dimension(str, Enum):
    COMPLETENESS = "completeness"   # nulls / blanks / missing
    UNIQUENESS = "uniqueness"       # duplicates
    VALIDITY = "validity"           # type / format / range conformance
    CONSISTENCY = "consistency"     # cross-field / cross-source agreement
    TIMELINESS = "timeliness"       # freshness / recency
    INTEGRITY = "integrity"         # referential / relational
    CUSTOM = "custom"               # project-specific (AI or rule driven)


SEVERITY_WEIGHT = {
    Severity.CRITICAL: 30, Severity.HIGH: 15,
    Severity.MEDIUM: 7, Severity.LOW: 2, Severity.INFO: 0,
}


@dataclass
class Finding:
    dimension: Dimension
    severity: Severity
    status: Status
    column: str | None
    message: str
    metric: float | None = None         # e.g. null rate, dup count
    sample: list[Any] = field(default_factory=list)   # example offending values
    suggested_fix: str | None = None
    rule_source: str = "built-in"       # "built-in" | "custom" | "ai"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dimension"] = self.dimension.value
        d["severity"] = self.severity.value
        d["status"] = self.status.value
        return d


@dataclass
class CheckResult:
    check_id: str
    name: str
    dimension: Dimension
    status: Status
    findings: list[Finding] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id, "name": self.name,
            "dimension": self.dimension.value, "status": self.status.value,
            "findings": [f.to_dict() for f in self.findings],
            "summary": self.summary, "error": self.error,
        }


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    total: int
    nulls: int
    distinct: int
    sample_values: list[Any] = field(default_factory=list)
    numeric_stats: dict[str, float] | None = None  # min/max/mean/std/q1/q3

    @property
    def null_rate(self) -> float:
        return self.nulls / self.total if self.total else 0.0

    @property
    def distinct_rate(self) -> float:
        return self.distinct / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["null_rate"] = self.null_rate
        d["distinct_rate"] = self.distinct_rate
        return d


@dataclass
class RunReport:
    run_id: str
    project: str
    source_label: str          # "PostgreSQL:public.orders" or "upload:sales.xlsx"
    started_at: str
    finished_at: str = ""
    row_count: int = 0
    column_count: int = 0
    profiles: list[ColumnProfile] = field(default_factory=list)
    results: list[CheckResult] = field(default_factory=list)
    quality_score: int = 100
    overall_status: Status = Status.PASS
    dimension_scores: dict[str, int] = field(default_factory=dict)
    ai_report: str | None = None

    @classmethod
    def new(cls, project: str, source_label: str) -> "RunReport":
        ts = datetime.now(timezone.utc)
        return cls(
            run_id=ts.strftime("run_%Y%m%d_%H%M%S_") + project.lower().replace(" ", "-")[:12],
            project=project, source_label=source_label,
            started_at=ts.isoformat(),
        )

    def finalize(self) -> "RunReport":
        self.finished_at = datetime.now(timezone.utc).isoformat()
        penalty = sum(SEVERITY_WEIGHT.get(f.severity, 0)
                      for r in self.results for f in r.findings)
        self.quality_score = max(0, min(100, 100 - penalty))

        # Per-dimension score so the UI can show a breakdown.
        by_dim: dict[str, int] = {}
        for r in self.results:
            dim = r.dimension.value
            p = sum(SEVERITY_WEIGHT.get(f.severity, 0) for f in r.findings)
            by_dim[dim] = max(0, min(100, 100 - p - by_dim.get(dim, 0) + by_dim.get(dim, 100) - 100)) \
                if dim in by_dim else max(0, 100 - p)
        # simpler: recompute cleanly
        by_dim = {}
        for r in self.results:
            dim = r.dimension.value
            by_dim.setdefault(dim, 100)
            by_dim[dim] -= sum(SEVERITY_WEIGHT.get(f.severity, 0) for f in r.findings)
        self.dimension_scores = {k: max(0, min(100, v)) for k, v in by_dim.items()}

        if any(f.status == Status.FAIL for r in self.results for f in r.findings):
            self.overall_status = Status.FAIL
        elif any(f.status == Status.WARN for r in self.results for f in r.findings):
            self.overall_status = Status.WARN
        else:
            self.overall_status = Status.PASS
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "project": self.project,
            "source_label": self.source_label,
            "started_at": self.started_at, "finished_at": self.finished_at,
            "row_count": self.row_count, "column_count": self.column_count,
            "quality_score": self.quality_score,
            "overall_status": self.overall_status.value,
            "dimension_scores": self.dimension_scores,
            "profiles": [p.to_dict() for p in self.profiles],
            "results": [r.to_dict() for r in self.results],
            "ai_report": self.ai_report,
        }
