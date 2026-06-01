import pandas as pd
from dq_core.engine import run_scan

df = pd.DataFrame({
    "order_id": ["O1", "O2", "O3", "O1"],          # duplicate
    "email":    ["a@b.com", "bad", None, "c@d.com"], # null + invalid
    "amount":   [100, -50, 200, 150],               # negative
})

report = run_scan(df, "Smoke Test", "local", instructions="", ai_enabled=False)
print("Score:", report.quality_score, "| Status:", report.overall_status.value)
for r in report.results:
    for f in r.findings:
        print(f"  [{f.severity.value}] {f.message}")