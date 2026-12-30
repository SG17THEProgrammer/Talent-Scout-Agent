"""Run history in SQLite (one file, default .data/scout.db; override with the DB_PATH env var).

Tables
  runs            one row per run: input, status, request, brief, markdown, signals, metrics, pending questions, error
  events          the step-by-step walkthrough, one row per step (appended as the run progresses)
  clarifications  the questions the agent asked and the user's answers
  postings        every relevant posting the run kept (so evidence ids in the brief can be resolved later)
  extractions     the LLM's per-posting output (skills, seniority, work mode)

Public functions keep the same names and dict shapes as the old JSON version, so app.py / cli.py are unchanged.
NOTE: on Streamlit Community Cloud the disk is reset when the container is replaced, so history is local-only there.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created TEXT, updated TEXT, status TEXT,
  role TEXT, location TEXT, country_hint TEXT, details TEXT, country_name TEXT,
  outlook TEXT, confidence TEXT, postings_analysed INTEGER, error TEXT,
  pending_json TEXT, request_json TEXT, brief_json TEXT, markdown TEXT, signals_json TEXT, metrics_json TEXT);
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT, seq INTEGER, node TEXT, event_json TEXT, PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS clarifications (
  run_id TEXT, seq INTEGER, round INTEGER, question TEXT, answer TEXT, PRIMARY KEY (run_id, seq));
CREATE TABLE IF NOT EXISTS postings (
  run_id TEXT, posting_id TEXT, data_json TEXT, PRIMARY KEY (run_id, posting_id));
CREATE TABLE IF NOT EXISTS extractions (
  run_id TEXT, posting_id TEXT, data_json TEXT, PRIMARY KEY (run_id, posting_id));
CREATE TABLE IF NOT EXISTS raw_postings (
  run_id TEXT, posting_id TEXT, data_json TEXT, PRIMARY KEY (run_id, posting_id));
CREATE TABLE IF NOT EXISTS quota_usage (day TEXT PRIMARY KEY, calls INTEGER);
CREATE TABLE IF NOT EXISTS employer_map (
  run_id TEXT, raw_name TEXT, canonical TEXT, PRIMARY KEY (run_id, raw_name));
CREATE TABLE IF NOT EXISTS dropped_titles (
  run_id TEXT, title TEXT, n INTEGER, verdict TEXT, PRIMARY KEY (run_id, title));
CREATE TABLE IF NOT EXISTS extraction_cache (posting_id TEXT PRIMARY KEY, data_json TEXT);
"""
_ready: set[str] = set()


def _path() -> str:
    return os.getenv("DB_PATH", ".data/scout.db")


@contextmanager
def _db():
    path = _path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        if path not in _ready:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            _ready.add(path)
        yield c
        c.commit()
    finally:
        c.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _j(x):
    return json.dumps(x, ensure_ascii=False, default=str)


def _l(s):
    return json.loads(s) if s else None


def save(rec: dict):
    """Upserts the run row and appends any steps not stored yet. Safe to call after every step."""
    rec["updated"] = _now()
    inp, req, brief = rec.get("input") or {}, rec.get("request") or {}, rec.get("brief") or {}
    o, n = brief.get("hiring_outlook") or {}, brief.get("run_notes") or {}
    with _db() as c:
        c.execute("""INSERT OR REPLACE INTO runs (id, created, updated, status, role, location, country_hint, details, country_name,
                     outlook, confidence, postings_analysed, error, pending_json, request_json, brief_json, markdown, signals_json, metrics_json)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (rec["id"], rec["created"], rec["updated"], rec["status"], inp.get("role", ""), inp.get("location", ""),
                   inp.get("country_hint", ""), inp.get("details", ""), req.get("country_name", ""),
                   o.get("label"), o.get("confidence"), n.get("postings_analysed"), rec.get("error"),
                   _j(rec["pending"]) if rec.get("pending") else None, _j(rec["request"]) if rec.get("request") else None,
                   _j(brief) if brief else None, rec.get("markdown", ""),
                   _j(rec["signals"]) if rec.get("signals") else None, _j(rec["metrics"]) if rec.get("metrics") else None))
        done = c.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (rec["id"],)).fetchone()[0]
        c.executemany("INSERT INTO events (run_id, seq, node, event_json) VALUES (?,?,?,?)",
                      [(rec["id"], i, ev.get("node", ""), _j(ev)) for i, ev in enumerate(rec.get("events", [])) if i >= done])


def new_record(rid, role, location, country_hint, details) -> dict:
    rec = {"id": rid, "created": _now(), "updated": _now(), "status": "running",
           "input": {"role": role, "location": location, "country_hint": country_hint, "details": details},
           "request": None, "events": [], "brief": None, "markdown": "", "signals": None, "metrics": None,
           "pending": None, "error": None}
    save(rec)
    return rec


def load(rid: str) -> dict | None:
    try:
        with _db() as c:
            r = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
            if not r:
                return None
            ev = c.execute("SELECT event_json FROM events WHERE run_id=? ORDER BY seq", (rid,)).fetchall()
    except sqlite3.Error:
        return None
    return {"id": r["id"], "created": r["created"], "updated": r["updated"], "status": r["status"],
            "input": {"role": r["role"], "location": r["location"], "country_hint": r["country_hint"], "details": r["details"]},
            "request": _l(r["request_json"]), "events": [json.loads(e[0]) for e in ev], "brief": _l(r["brief_json"]),
            "markdown": r["markdown"] or "", "signals": _l(r["signals_json"]), "metrics": _l(r["metrics_json"]),
            "pending": _l(r["pending_json"]), "error": r["error"]}


def list_runs(limit: int = 50) -> list[dict]:
    try:
        with _db() as c:
            rows = c.execute("SELECT * FROM runs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    except sqlite3.Error:
        return []
    return [{"id": r["id"], "created": r["created"], "status": r["status"], "role": r["role"], "location": r["location"],
             "country": r["country_name"] or "", "outlook": r["outlook"] or "", "confidence": r["confidence"] or "",
             "postings": r["postings_analysed"]} for r in rows]


def mark_running(rec: dict):
    rec["status"], rec["pending"] = "running", None
    save(rec)


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def quota_status() -> dict:
    with _db() as c:
        r = c.execute("SELECT calls FROM quota_usage WHERE day=?", (_today(),)).fetchone()
    used = r["calls"] if r else 0
    return {"used": used, "limit": config.ADZUNA_DAILY_QUOTA, "reached": used >= config.ADZUNA_DAILY_QUOTA}


def quota_add(n: int = 1):
    with _db() as c:
        c.execute("INSERT INTO quota_usage (day, calls) VALUES (?, ?) "
                  "ON CONFLICT(day) DO UPDATE SET calls = calls + excluded.calls", (_today(), n))


def save_raw(run_id: str, postings: list[dict]):
    """Untouched copy of every Adzuna field, per run."""
    with _db() as c:
        c.executemany("INSERT OR REPLACE INTO raw_postings VALUES (?,?,?)",
                      [(run_id, p["id"], _j(p.get("raw") or p)) for p in postings if p.get("id")])


def cache_get(ids: list[str]) -> dict:
    if not ids:
        return {}
    with _db() as c:
        out = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            rows = c.execute(f"SELECT posting_id, data_json FROM extraction_cache WHERE posting_id IN ({','.join('?' * len(chunk))})",
                             chunk).fetchall()
            out.update({r["posting_id"]: json.loads(r["data_json"]) for r in rows})
    return out


def cache_put(items: list[dict]):
    with _db() as c:
        c.executemany("INSERT OR REPLACE INTO extraction_cache VALUES (?,?)", [(e["id"], _j(e)) for e in items])

def _save_evidence(rid: str, vals: dict):
    """The raw material behind the brief: Q&A, kept postings, LLM extractions, employer map, dropped titles."""
    with _db() as c:
        for t in ("clarifications", "postings", "extractions", "employer_map", "dropped_titles"):
            c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
        c.executemany("INSERT INTO clarifications VALUES (?,?,?,?,?)",
                      [(rid, i, q.get("round", 0), q["question"], q["answer"]) for i, q in enumerate(vals.get("clarifications") or [])])
        c.executemany("INSERT OR REPLACE INTO postings VALUES (?,?,?)",
                      [(rid, p["id"], _j({k: v for k, v in p.items() if k != "raw"})) for p in vals.get("postings") or []])
        c.executemany("INSERT OR REPLACE INTO extractions VALUES (?,?,?)", [(rid, e["id"], _j(e)) for e in vals.get("extractions") or []])
        c.executemany("INSERT OR REPLACE INTO employer_map VALUES (?,?,?)",
                      [(rid, k, v) for k, v in (vals.get("employer_map") or {}).items()])
        c.executemany("INSERT OR REPLACE INTO dropped_titles VALUES (?,?,?,?)",
                      [(rid, d["title"], d["count"], d["verdict"]) for d in vals.get("dropped_titles") or []])


def finish(rec: dict, vals: dict, pending: dict | None):
    rec["request"] = vals.get("request")
    rec["metrics"] = vals.get("metrics")
    if pending:
        rec["status"], rec["pending"] = "paused", pending
    else:
        rec["status"], rec["pending"] = "finished", None
        rec["brief"], rec["markdown"] = vals.get("brief"), vals.get("markdown", "")
        rec["signals"] = (vals.get("metrics") or {}).get("signals")
    save(rec)
    _save_evidence(rec["id"], vals)


def fail(rec: dict, exc: Exception):
    rec["status"], rec["error"] = "error", f"{type(exc).__name__}: {exc}"
    save(rec)