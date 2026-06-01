"""FastAPI backend for the DQ platform.

Endpoints:
  GET  /api/health
  POST /api/scan/file     multipart: file + project + instructions
  POST /api/scan/db       json: url, table/query, project, instructions
  POST /api/ask           json: run_id + question
  GET  /api/runs          list recent runs (in-memory store)
  GET  /api/runs/{id}     fetch a stored run

Runs are kept in an in-memory dict for the demo. Swap _STORE for Postgres/Redis
in production (the to_dict() payloads are JSON-ready).
"""
from __future__ import annotations

import os
import tempfile

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dq_core.ai import answer_question
from dq_core.connectors import DatabaseConnector, FileConnector
from dq_core.engine import run_scan
from dq_core.store import init_store, save_run, get_run as store_get_run, list_runs as store_list_runs

app = FastAPI(title="DataQuality AI Platform", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

AI_MODEL = os.environ.get("DQ_AI_MODEL", "llama-3.3-70b-versatile")
AI_ENABLED = bool(os.environ.get("GROQ_API_KEY"))
init_store()


@app.get("/api/health")
def health():
    return {"status": "ok", "ai_enabled": AI_ENABLED, "model": AI_MODEL}


@app.post("/api/scan/file")
async def scan_file(
    file: UploadFile = File(...),
    project: str = Form("Untitled Project"),
    instructions: str = Form(""),
):
    suffix = os.path.splitext(file.filename or "data.csv")[1] or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        df, meta = FileConnector(tmp_path).load()
        report = run_scan(df, project, f"upload:{file.filename}", instructions,
                          exact_row_count=meta.exact_row_count,
                          ai_model=AI_MODEL, ai_enabled=AI_ENABLED)
        payload = report.to_dict()
        save_run(payload)
        return payload
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Scan failed: {exc}")
    finally:
        os.unlink(tmp_path)


class DBScanRequest(BaseModel):
    url: str
    table: str | None = None
    query: str | None = None
    project: str = "Untitled Project"
    instructions: str = ""
    sample_cap: int = 100_000


@app.post("/api/scan/db")
def scan_db(req: DBScanRequest):
    try:
        df, meta = DatabaseConnector(
            req.url, table=req.table, query=req.query, sample_cap=req.sample_cap
        ).load()
        report = run_scan(df, req.project, meta.label, req.instructions,
                          exact_row_count=meta.exact_row_count,
                          ai_model=AI_MODEL, ai_enabled=AI_ENABLED)
        payload = report.to_dict()
        payload["_meta"] = {"sampled": meta.sampled, "sample_size": meta.sample_size}
        save_run(payload)
        return payload
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"DB scan failed: {exc}")


class AskRequest(BaseModel):
    run_id: str
    question: str


@app.post("/api/ask")
def ask(req: AskRequest):
    stored = store_get_run(req.run_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Run not found")
    if not AI_ENABLED:
        raise HTTPException(status_code=400, detail="AI disabled (API key not set)")
    try:
        answer = answer_question(stored, req.question, AI_MODEL)
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/runs")
def get_runs():
    return [
        {"run_id": r["run_id"], "project": r["project"],
         "source_label": r["source_label"], "score": r["quality_score"],
         "status": r["status"], "started_at": r["started_at"]}
        for r in store_list_runs()
    ]


@app.get("/api/runs/{run_id}")
def fetch_run(run_id: str):
    stored = store_get_run(run_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return stored