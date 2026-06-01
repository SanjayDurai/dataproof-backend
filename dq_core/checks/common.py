"""Built-in common checks — run automatically for EVERY project, no rules needed.

Covers the six canonical dimensions: completeness, uniqueness, validity,
consistency, timeliness, integrity. These are deterministic and fast, designed
to scale to big data (operate on a DataFrame the connector may have sampled).

Thresholds are sensible defaults; a project can tune them via config later.
"""
from __future__ import annotations

import re

import pandas as pd

from ..profiler import _is_missing
from ..results import CheckResult, Dimension, Finding, Severity, Status

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DATE_HINTS = ("date", "_at", "_ts", "time", "timestamp", "dt")
ID_HINTS = ("id", "_key", "code", "uuid", "guid")
NONNEG_HINTS = ("amount", "price", "qty", "quantity", "count", "age", "revenue",
                "cost", "fee", "balance", "total", "weight", "height", "score", "rate")


def _status_for(sev: Severity) -> Status:
    return Status.FAIL if sev in (Severity.CRITICAL, Severity.HIGH) else (
        Status.WARN if sev in (Severity.MEDIUM, Severity.LOW) else Status.PASS)


def _result(check_id, name, dim, findings) -> CheckResult:
    if any(f.status == Status.FAIL for f in findings):
        st = Status.FAIL
    elif any(f.status == Status.WARN for f in findings):
        st = Status.WARN
    else:
        st = Status.PASS
    return CheckResult(check_id, name, dim, st, findings)


def check_completeness(df: pd.DataFrame) -> CheckResult:
    findings = []
    n = len(df)
    for col in df.columns:
        miss = int(_is_missing(df[col]).sum())
        if miss == 0:
            continue
        rate = miss / n if n else 0
        sev = (Severity.CRITICAL if rate > 0.5 else Severity.HIGH if rate > 0.2
               else Severity.MEDIUM if rate > 0.02 else Severity.LOW)
        findings.append(Finding(
            dimension=Dimension.COMPLETENESS, severity=sev, status=_status_for(sev),
            column=str(col), metric=round(rate, 4),
            message=f'"{col}" has {miss} missing values ({rate*100:.1f}%)',
            suggested_fix="Investigate source extraction; backfill or flag missing rows.",
        ))
    return _result("completeness", "Completeness (no missing values)",
                   Dimension.COMPLETENESS, findings)


def check_uniqueness(df: pd.DataFrame) -> CheckResult:
    findings = []
    n = len(df)
    # full-row duplicates
    dup_rows = int(df.duplicated().sum())
    if dup_rows:
        rate = dup_rows / n if n else 0
        sev = Severity.HIGH if rate > 0.05 else Severity.MEDIUM
        findings.append(Finding(
            dimension=Dimension.UNIQUENESS, severity=sev, status=_status_for(sev),
            column=None, metric=round(rate, 4),
            message=f"{dup_rows} fully duplicate rows ({rate*100:.1f}%)",
            suggested_fix="De-duplicate; check ETL for double loads.",
        ))
    # likely-key columns that aren't unique
    for col in df.columns:
        cl = str(col).lower()
        if any(h in cl for h in ID_HINTS):
            nonnull = df[col].dropna()
            if len(nonnull) and nonnull.nunique() < len(nonnull):
                dups = len(nonnull) - nonnull.nunique()
                findings.append(Finding(
                    dimension=Dimension.UNIQUENESS, severity=Severity.HIGH,
                    status=Status.FAIL, column=str(col), metric=float(dups),
                    message=f'Key-like column "{col}" has {dups} duplicate values',
                    suggested_fix=f"Verify primary key; GROUP BY {col} HAVING COUNT(*)>1.",
                ))
    return _result("uniqueness", "Uniqueness (no duplicates)",
                   Dimension.UNIQUENESS, findings)


def check_validity(df: pd.DataFrame) -> CheckResult:
    findings = []
    for col in df.columns:
        cl = str(col).lower()
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        # email format
        if "email" in cl:
            bad = s[~s.str.match(EMAIL_RE)]
            if len(bad):
                findings.append(Finding(
                    dimension=Dimension.VALIDITY, severity=Severity.MEDIUM,
                    status=Status.WARN, column=str(col), metric=float(len(bad)),
                    message=f'"{col}": {len(bad)} values are not valid emails',
                    sample=bad.head(3).tolist(),
                    suggested_fix="Validate email format at ingestion.",
                ))
        # negative values where non-negative expected
        if any(h in cl for h in NONNEG_HINTS):
            num = pd.to_numeric(df[col], errors="coerce")
            neg = int((num < 0).sum())
            if neg:
                findings.append(Finding(
                    dimension=Dimension.VALIDITY, severity=Severity.HIGH,
                    status=Status.FAIL, column=str(col), metric=float(neg),
                    message=f'"{col}": {neg} unexpected negative values',
                    suggested_fix="Check for ETL sign-flip; business metrics shouldn't be negative.",
                ))
        # statistical outliers (IQR) on numeric columns
        num = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(num) > 20:
            q1, q3 = num.quantile(0.25), num.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                out = num[(num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)]
                rate = len(out) / len(num)
                if rate > 0.01:
                    sev = Severity.MEDIUM if rate > 0.1 else Severity.LOW
                    findings.append(Finding(
                        dimension=Dimension.VALIDITY, severity=sev, status=_status_for(sev),
                        column=str(col), metric=round(rate, 4),
                        message=f'"{col}": {len(out)} statistical outliers ({rate*100:.1f}%)',
                        sample=[round(float(x), 2) for x in out.head(3).tolist()],
                        suggested_fix="Review outliers for data-entry or pipeline errors.",
                    ))
    return _result("validity", "Validity (formats, ranges, outliers)",
                   Dimension.VALIDITY, findings)


def check_consistency(df: pd.DataFrame) -> CheckResult:
    findings = []
    for col in df.columns:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        # mixed casing in categorical-like columns (low cardinality)
        if s.nunique() < max(2, len(s) * 0.3):
            lowered = s.str.strip().str.lower()
            if lowered.nunique() < s.nunique():
                collapsed = s.nunique() - lowered.nunique()
                findings.append(Finding(
                    dimension=Dimension.CONSISTENCY, severity=Severity.LOW,
                    status=Status.WARN, column=str(col), metric=float(collapsed),
                    message=f'"{col}": inconsistent casing/whitespace collapses '
                            f"{s.nunique()} values into {lowered.nunique()}",
                    suggested_fix="Standardize casing/trimming at ingestion.",
                ))
    return _result("consistency", "Consistency (standard formats)",
                   Dimension.CONSISTENCY, findings)


def check_timeliness(df: pd.DataFrame) -> CheckResult:
    findings = []
    now = pd.Timestamp.now(tz=None)
    for col in df.columns:
        cl = str(col).lower()
        if not any(h in cl for h in DATE_HINTS):
            continue
        dt = pd.to_datetime(df[col], errors="coerce")
        valid = dt.dropna()
        if valid.empty:
            continue
        latest = valid.max()
        try:
            age_days = (now - latest.tz_localize(None)).days if latest.tzinfo else (now - latest).days
        except Exception:
            age_days = (now - pd.Timestamp(latest)).days
        if age_days > 30:
            sev = Severity.MEDIUM if age_days > 90 else Severity.LOW
            findings.append(Finding(
                dimension=Dimension.TIMELINESS, severity=sev, status=_status_for(sev),
                column=str(col), metric=float(age_days),
                message=f'"{col}": most recent value is {age_days} days old (latest {latest.date()})',
                suggested_fix="Check pipeline freshness / load cadence.",
            ))
        # future dates
        future = int((valid.tz_localize(None) if valid.dt.tz is not None else valid > now).sum()) \
            if hasattr(valid, "dt") else 0
        if future:
            findings.append(Finding(
                dimension=Dimension.TIMELINESS, severity=Severity.MEDIUM, status=Status.WARN,
                column=str(col), metric=float(future),
                message=f'"{col}": {future} future-dated values',
                suggested_fix="Future dates often indicate timezone or entry errors.",
            ))
    return _result("timeliness", "Timeliness (freshness)",
                   Dimension.TIMELINESS, findings)


def check_integrity(df: pd.DataFrame) -> CheckResult:
    findings = []
    # zero-variance columns (often ETL default-fill or truncation)
    for col in df.columns:
        nonnull = df[col].dropna()
        if len(nonnull) > 50 and nonnull.nunique() == 1:
            findings.append(Finding(
                dimension=Dimension.INTEGRITY, severity=Severity.MEDIUM, status=Status.WARN,
                column=str(col), metric=1.0,
                message=f'"{col}" is constant across all {len(nonnull)} rows (single value)',
                suggested_fix="Possible default-fill or truncated load; verify with source.",
            ))
    return _result("integrity", "Integrity (structural)",
                   Dimension.INTEGRITY, findings)


COMMON_CHECKS = [
    check_completeness, check_uniqueness, check_validity,
    check_consistency, check_timeliness, check_integrity,
]


def run_common_checks(df: pd.DataFrame) -> list[CheckResult]:
    results = []
    for fn in COMMON_CHECKS:
        try:
            results.append(fn(df))
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult(
                check_id=fn.__name__, name=fn.__name__, dimension=Dimension.CUSTOM,
                status=Status.FAIL, error=f"{type(exc).__name__}: {exc}"))
    return results
