"""Orchestrator — the single entry point a project's scan goes through.

Flow:
  load data (DB sample or Excel) -> profile -> run common checks ->
  translate custom rules (AI) -> execute custom specs -> score ->
  generate AI report.
"""
from __future__ import annotations

import pandas as pd

from ..ai import generate_report
from ..checks.common import run_common_checks
from ..checks.custom import execute_specs, translate_rules
from ..profiler import profile_dataframe
from ..results import RunReport


def run_scan(df: pd.DataFrame, project: str, source_label: str,
             instructions: str = "", *, exact_row_count: int | None = None,
             ai_model: str = "llama-3.3-70b-versatile", ai_enabled: bool = True,
             api_key_env: str = "GROQ_API_KEY") -> RunReport:
    report = RunReport.new(project, source_label)
    report.row_count = exact_row_count if exact_row_count is not None else len(df)
    report.column_count = len(df.columns)

    # 1. Profile
    report.profiles = profile_dataframe(df)

    # 2. Common built-in checks (always run)
    report.results.extend(run_common_checks(df))

    # 3. Custom project rules (AI-translated, code-executed)
    if instructions.strip():
        specs = []
        if ai_enabled:
            try:
                specs = translate_rules(instructions, [str(c) for c in df.columns],
                                        ai_model, api_key_env)
            except Exception as exc:  # noqa: BLE001
                specs = [{"kind": "unsupported",
                          "reason": f"rule translation failed: {exc}",
                          "label": instructions[:80]}]
        report.results.append(execute_specs(df, specs))

    # 4. Score + gate
    report.finalize()

    # 5. AI narrative report
    if ai_enabled:
        try:
            report.ai_report = generate_report(report.to_dict(), ai_model, api_key_env)
        except Exception as exc:  # noqa: BLE001
            report.ai_report = f"(AI report unavailable: {exc})"

    return report
