"""Custom rules — the project-specific layer.

Request #2: each project types plain-English rules into an instructions field.
We do NOT let the AI run arbitrary code on the data. Instead, the AI TRANSLATES
each instruction into a structured, whitelisted "check spec" (JSON). Our code
then executes those specs deterministically. This is safe, auditable, and scales
(the heavy work is pandas, not the LLM).

Supported spec operations (the whitelist):
  not_null            {column}
  unique              {column}
  range               {column, min?, max?}
  allowed_values      {column, values: [...]}
  regex               {column, pattern}
  date_not_future     {column}
  max_null_rate       {column, threshold}        (0-1)
  cross_field_compare {column, op, other}        op: > >= < <= == !=
  freshness_days      {column, max_days}

If the AI cannot map an instruction to the whitelist, it returns kind="unsupported"
with a reason, which we surface to the user instead of silently ignoring it.
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

from .common import _is_missing, _status_for
from ..results import CheckResult, Dimension, Finding, Severity, Status

# Map each op to the dimension it most naturally reports under.
_OP_DIMENSION = {
    "not_null": Dimension.COMPLETENESS,
    "max_null_rate": Dimension.COMPLETENESS,
    "unique": Dimension.UNIQUENESS,
    "range": Dimension.VALIDITY,
    "allowed_values": Dimension.VALIDITY,
    "regex": Dimension.VALIDITY,
    "date_not_future": Dimension.TIMELINESS,
    "freshness_days": Dimension.TIMELINESS,
    "cross_field_compare": Dimension.CONSISTENCY,
}

_TRANSLATE_SYSTEM = """You translate a data analyst's plain-English data quality \
rules into a strict JSON array of check specifications. You never invent columns; \
only use columns from the provided schema. Output ONLY valid JSON, no prose.

Each element must be one of these shapes (kind = operation):
{"kind":"not_null","column":"<col>","severity":"CRITICAL|HIGH|MEDIUM|LOW","label":"<short>"}
{"kind":"unique","column":"<col>","severity":...,"label":...}
{"kind":"range","column":"<col>","min":<number|null>,"max":<number|null>,"severity":...,"label":...}
{"kind":"allowed_values","column":"<col>","values":["a","b"],"severity":...,"label":...}
{"kind":"regex","column":"<col>","pattern":"<regex>","severity":...,"label":...}
{"kind":"date_not_future","column":"<col>","severity":...,"label":...}
{"kind":"max_null_rate","column":"<col>","threshold":<0..1>,"severity":...,"label":...}
{"kind":"freshness_days","column":"<col>","max_days":<int>,"severity":...,"label":...}
{"kind":"cross_field_compare","column":"<col>","op":">|>=|<|<=|==|!=","other":"<col>","severity":...,"label":...}
{"kind":"unsupported","reason":"<why this rule can't be expressed>","label":"<original rule>"}

Pick a sensible severity. Use the exact column names from the schema."""


def translate_rules(instructions: str, columns: list[str], model: str,
                    api_key_env: str = "GROQ_API_KEY") -> list[dict]:
    """Use Groq to convert free-text instructions into check specs."""
    instructions = (instructions or "").strip()
    if not instructions:
        return []
    try:
        from groq import Groq
    except ImportError:
        return [{"kind": "unsupported", "reason": "groq SDK not installed",
                 "label": instructions[:80]}]
    api_key = os.environ.get(api_key_env)
    if not api_key:
        return [{"kind": "unsupported", "reason": f"{api_key_env} not set",
                 "label": instructions[:80]}]

    client = Groq(api_key=api_key)
    user = (f"SCHEMA (available columns): {', '.join(columns)}\n\n"
            f"RULES:\n{instructions}\n\nReturn the JSON array.")
    resp = client.chat.completions.create(
        model=model, max_tokens=1500,
        messages=[{"role": "system", "content": _TRANSLATE_SYSTEM},
                  {"role": "user", "content": user}],
    )
    text = "".join((resp.choices[0].message.content or "")).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        specs = json.loads(text)
        return specs if isinstance(specs, list) else [specs]
    except json.JSONDecodeError:
        return [{"kind": "unsupported", "reason": "AI returned unparseable spec",
                 "label": instructions[:80]}]


# ── Executor: run a validated spec against the DataFrame (deterministic) ──

def _sev(spec) -> Severity:
    try:
        return Severity(spec.get("severity", "MEDIUM"))
    except ValueError:
        return Severity.MEDIUM


def _finding(spec, column, message, metric=None, sample=None) -> Finding:
    sev = _sev(spec)
    dim = _OP_DIMENSION.get(spec.get("kind"), Dimension.CUSTOM)
    return Finding(dimension=dim, severity=sev, status=_status_for(sev),
                   column=column, message=message, metric=metric,
                   sample=sample or [], rule_source="custom")


def execute_specs(df: pd.DataFrame, specs: list[dict]) -> CheckResult:
    findings: list[Finding] = []
    cols = set(df.columns.astype(str))
    n = len(df)

    for spec in specs:
        kind = spec.get("kind")
        label = spec.get("label", kind)
        col = spec.get("column")

        if kind == "unsupported":
            findings.append(Finding(
                dimension=Dimension.CUSTOM, severity=Severity.INFO, status=Status.WARN,
                column=None, rule_source="custom",
                message=f"Rule not auto-checkable: {label} — {spec.get('reason','')}",
                suggested_fix="Refine the rule or add a dedicated check.",
            ))
            continue

        if col is not None and str(col) not in cols:
            findings.append(Finding(
                dimension=Dimension.CUSTOM, severity=Severity.LOW, status=Status.WARN,
                column=str(col), rule_source="custom",
                message=f'Rule "{label}" references unknown column "{col}"'))
            continue

        try:
            if kind == "not_null":
                miss = int(_is_missing(df[col]).sum())
                if miss:
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" has {miss} null/blank values', float(miss)))

            elif kind == "max_null_rate":
                thr = float(spec.get("threshold", 0.05))
                rate = int(_is_missing(df[col]).sum()) / n if n else 0
                if rate > thr:
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" null rate {rate*100:.1f}% exceeds {thr*100:.0f}%',
                        round(rate, 4)))

            elif kind == "unique":
                nonnull = df[col].dropna()
                dups = len(nonnull) - nonnull.nunique()
                if dups:
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" has {dups} duplicate values', float(dups)))

            elif kind == "range":
                num = pd.to_numeric(df[col], errors="coerce")
                lo, hi = spec.get("min"), spec.get("max")
                bad = pd.Series(False, index=num.index)
                if lo is not None:
                    bad |= num < float(lo)
                if hi is not None:
                    bad |= num > float(hi)
                cnt = int(bad.sum())
                if cnt:
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" has {cnt} values outside [{lo}, {hi}]',
                        float(cnt), [round(float(x),2) for x in num[bad].head(3).tolist()]))

            elif kind == "allowed_values":
                allowed = {str(v).strip().lower() for v in spec.get("values", [])}
                vals = df[col].dropna().astype(str).str.strip().str.lower()
                bad = vals[~vals.isin(allowed)]
                if len(bad):
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" has {len(bad)} values outside allowed set',
                        float(len(bad)), df[col].dropna().astype(str)[~vals.isin(allowed)].head(3).tolist()))

            elif kind == "regex":
                pat = re.compile(spec["pattern"])
                vals = df[col].dropna().astype(str)
                bad = vals[~vals.str.match(pat)]
                if len(bad):
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" has {len(bad)} values not matching /{spec["pattern"]}/',
                        float(len(bad)), bad.head(3).tolist()))

            elif kind == "date_not_future":
                dt = pd.to_datetime(df[col], errors="coerce")
                now = pd.Timestamp.now()
                fut = int((dt > now).sum())
                if fut:
                    findings.append(_finding(spec, col,
                        f'[{label}] "{col}" has {fut} future-dated values', float(fut)))

            elif kind == "freshness_days":
                dt = pd.to_datetime(df[col], errors="coerce").dropna()
                if not dt.empty:
                    age = (pd.Timestamp.now() - dt.max()).days
                    if age > int(spec.get("max_days", 30)):
                        findings.append(_finding(spec, col,
                            f'[{label}] "{col}" latest value {age} days old', float(age)))

            elif kind == "cross_field_compare":
                other = spec.get("other")
                if str(other) not in cols:
                    findings.append(_finding(spec, col,
                        f'[{label}] comparison column "{other}" not found'))
                else:
                    a = pd.to_numeric(df[col], errors="coerce")
                    b = pd.to_numeric(df[other], errors="coerce")
                    op = spec.get("op", "<=")
                    ops = {">": a > b, ">=": a >= b, "<": a < b,
                           "<=": a <= b, "==": a == b, "!=": a != b}
                    ok = ops.get(op)
                    if ok is not None:
                        viol = int((~ok & a.notna() & b.notna()).sum())
                        if viol:
                            findings.append(_finding(spec, col,
                                f'[{label}] {viol} rows violate {col} {op} {other}', float(viol)))
            else:
                findings.append(Finding(
                    dimension=Dimension.CUSTOM, severity=Severity.INFO, status=Status.WARN,
                    column=None, rule_source="custom",
                    message=f"Unknown rule kind '{kind}' for: {label}"))

        except Exception as exc:  # noqa: BLE001
            findings.append(Finding(
                dimension=Dimension.CUSTOM, severity=Severity.LOW, status=Status.WARN,
                column=col if isinstance(col, str) else None, rule_source="custom",
                message=f'Rule "{label}" failed to execute: {exc}'))

    if any(f.status == Status.FAIL for f in findings):
        st = Status.FAIL
    elif any(f.status == Status.WARN for f in findings):
        st = Status.WARN
    else:
        st = Status.PASS
    return CheckResult("custom_rules", "Custom Project Rules",
                       Dimension.CUSTOM, st, findings,
                       summary={"specs_evaluated": len(specs)})
