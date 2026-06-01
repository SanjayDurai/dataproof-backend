"""AI interpretation layer (request #4).

Turns the deterministic findings into a report a human analyst would write:
plain-language assessment, what's most urgent, likely root causes, and what to
do. Also answers ad-hoc questions about a run.
"""
from __future__ import annotations

import json
import os

_REPORT_SYSTEM = """You are a meticulous senior data quality analyst. You are \
given the structured results of an automated data quality scan (profiles + \
findings across completeness, uniqueness, validity, consistency, timeliness, \
integrity, and any custom project rules). Write the assessment a human expert \
would write for the dataset's owner.

Use these exact section headers:
[VERDICT]            One paragraph: is this data fit for use? How confident?
[TOP CONCERNS]       The 3-5 issues that matter most, ranked, with the numbers.
[LIKELY ROOT CAUSES] Concrete hypotheses tied to specific columns/findings.
[RECOMMENDED ACTIONS] Prioritized, specific, actionable steps.
[WHAT LOOKS GOOD]    Briefly acknowledge dimensions that passed cleanly.

Be specific and quantitative. Reference real column names and numbers from the \
input. Do not invent data. Keep it tight and useful, not generic."""

_QA_SYSTEM = """You are a data quality analyst assistant. Answer the question \
about this scan precisely using the numbers in the JSON. Be direct and brief. \
If the data doesn't contain the answer, say so."""

def _compact(report_dict: dict) -> dict:
    """Trim the report to what the model needs — keeps token cost predictable."""
    return {
        "project": report_dict["project"],
        "source": report_dict["source_label"],
        "rows": report_dict["row_count"],
        "columns": report_dict["column_count"],
        "quality_score": report_dict["quality_score"],
        "overall_status": report_dict["overall_status"],
        "dimension_scores": report_dict["dimension_scores"],
        "profiles": [
            {"column": p["name"], "dtype": p["dtype"],
             "null_rate": round(p["null_rate"], 3), "distinct": p["distinct"]}
            for p in report_dict["profiles"][:40]
        ],
        "findings": [
            {"dimension": f["dimension"], "severity": f["severity"],
             "status": f["status"], "column": f["column"],
             "message": f["message"], "source": f["rule_source"]}
            for r in report_dict["results"] for f in r["findings"]
        ][:80],
    }

def _client(api_key_env: str):
    from groq import Groq
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"{api_key_env} not set")
    return Groq(api_key=api_key)


def _chat(client, model, system, user, max_tokens):
    resp = client.chat.completions.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content


def generate_report(report_dict: dict, model: str,
                    api_key_env: str = "GROQ_API_KEY", max_tokens: int = 2000) -> str:
    client = _client(api_key_env)
    payload = json.dumps(_compact(report_dict), indent=2, default=str)
    return _chat(client, model, _REPORT_SYSTEM,
                 f"Scan results:\n\n{payload}\n\nWrite the assessment.", max_tokens)


def answer_question(report_dict: dict, question: str, model: str,
                    api_key_env: str = "GROQ_API_KEY") -> str:
    client = _client(api_key_env)
    payload = json.dumps(_compact(report_dict), indent=2, default=str)
    return _chat(client, model, _QA_SYSTEM,
                 f"Scan JSON:\n{payload}\n\nQ: {question}", 800)