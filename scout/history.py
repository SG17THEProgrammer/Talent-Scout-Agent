"""Run history AND caches in ONE SQLite file (default .data/scout.db; override with the DB_PATH env var).

Per run (small, deleted with the run)
  runs, events, clarifications, employer_map, dropped_titles
Shared (stored once, reused by every run)
  job_postings      each Adzuna posting, raw record, stored once
  run_postings      links only: which run fetched / kept which posting
  extraction_cache  LLM reading of a posting, keyed by posting id
  api_cache         Adzuna page responses (zlib), expire after CACHE_TTL_HOURS
  quota_usage       Adzuna calls per UTC day
purge() deletes old runs and everything nothing refers to any more.
NOTE: on Streamlit Community Cloud the disk is reset when the container is replaced, so this is local-only there.
"""
import json
import os
import sqlite3
import time
import zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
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
CREATE TABLE IF NOT EXISTS employer_map (
  run_id TEXT, raw_name TEXT, canonical TEXT, PRIMARY KEY (run_id, raw_name));
CREATE TABLE IF NOT EXISTS dropped_titles (
  run_id TEXT, title TEXT, n INTEGER, verdict TEXT, PRIMARY KEY (run_id, title));
CREATE TABLE IF NOT EXISTS job_postings (
  posting_id TEXT PRIMARY KEY, data_json TEXT, first_seen TEXT, last_seen TEXT);
CREATE TABLE IF NOT EXISTS run_postings (
  run_id TEXT, posting_id TEXT, kept INTEGER DEFAULT 0, PRIMARY KEY (run_id, posting_id));
CREATE INDEX IF NOT EXISTS idx_run_postings_posting ON run_postings(posting_id);
CREATE TABLE IF NOT EXISTS extraction_cache (posting_id TEXT PRIMARY KEY, data_json TEXT);
CREATE TABLE IF NOT EXISTS api_cache (key TEXT PRIMARY KEY, created REAL, data BLOB);
CREATE TABLE IF NOT EXISTS quota_usage (day TEXT PRIMARY KEY, calls INTEGER);
DROP TABLE IF EXISTS postings;
DROP TABLE IF EXISTS raw_postings;
DROP TABLE IF EXISTS extractions;
"""
RUN_TABLES = ("events", "clarifications", "employer_map", "dropped_titles", "run_postings")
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


# ------------------------------------------------------------------ runs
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


# ------------------------------------------------------------------ Adzuna quota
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


# ------------------------------------------------------------------ Adzuna page cache (one table, compressed, expires)
def api_cache_get(key: str):
    with _db() as c:
        r = c.execute("SELECT created, data FROM api_cache WHERE key=?", (key,)).fetchone()
    if not r or time.time() - r["created"] > config.CACHE_TTL_HOURS * 3600:
        return None
    try:
        return json.loads(zlib.decompress(r["data"]).decode("utf-8"))
    except (zlib.error, ValueError):
        return None


def api_cache_put(key: str, data: dict):
    blob = zlib.compress(json.dumps(data, ensure_ascii=False).encode("utf-8"))
    with _db() as c:
        c.execute("INSERT OR REPLACE INTO api_cache (key, created, data) VALUES (?,?,?)", (key, time.time(), blob))


def clear_api_cache() -> int:
    with _db() as c:
        n = c.execute("SELECT COUNT(*) FROM api_cache").fetchone()[0]
        c.execute("DELETE FROM api_cache")
    return n


# ------------------------------------------------------------------ postings (stored once) + extraction cache
def save_raw(run_id: str, postings: list[dict]):
    """Untouched Adzuna record of every fetched posting, stored ONCE in job_postings; the run only keeps a link."""
    now = _now()
    rows = [(p["id"], _j(p.get("raw") or p), now, now) for p in postings if p.get("id")]
    with _db() as c:
        c.executemany("INSERT INTO job_postings (posting_id, data_json, first_seen, last_seen) VALUES (?,?,?,?) "
                      "ON CONFLICT(posting_id) DO UPDATE SET data_json=excluded.data_json, last_seen=excluded.last_seen", rows)
        c.executemany("INSERT OR IGNORE INTO run_postings (run_id, posting_id, kept) VALUES (?,?,0)", [(run_id, r[0]) for r in rows])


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


# ------------------------------------------------------------------ finishing a run
def _save_evidence(rid: str, vals: dict):
    """Small per-run evidence (Q&A, employer map, dropped titles) + links to the postings the run kept."""
    kept = [p for p in vals.get("postings") or [] if p.get("id")]
    now = _now()
    with _db() as c:
        for t in ("clarifications", "employer_map", "dropped_titles"):
            c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
        c.executemany("INSERT INTO clarifications VALUES (?,?,?,?,?)",
                      [(rid, i, q.get("round", 0), q["question"], q["answer"]) for i, q in enumerate(vals.get("clarifications") or [])])
        c.executemany("INSERT OR REPLACE INTO employer_map VALUES (?,?,?)",
                      [(rid, k, v) for k, v in (vals.get("employer_map") or {}).items()])
        c.executemany("INSERT OR REPLACE INTO dropped_titles VALUES (?,?,?,?)",
                      [(rid, d["title"], d["count"], d["verdict"]) for d in vals.get("dropped_titles") or []])
        c.executemany("INSERT OR IGNORE INTO job_postings (posting_id, data_json, first_seen, last_seen) VALUES (?,?,?,?)",
                      [(p["id"], _j({k: v for k, v in p.items() if k != "raw"}), now, now) for p in kept])
        c.executemany("INSERT INTO run_postings (run_id, posting_id, kept) VALUES (?,?,1) "
                      "ON CONFLICT(run_id, posting_id) DO UPDATE SET kept=1", [(rid, p["id"]) for p in kept])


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


# ------------------------------------------------------------------ housekeeping
def _gc(c):
    """Remove everything nothing refers to any more."""
    c.execute("DELETE FROM api_cache WHERE created < ?", (time.time() - config.CACHE_TTL_HOURS * 3600,))
    c.execute("DELETE FROM job_postings WHERE posting_id NOT IN (SELECT posting_id FROM run_postings)")
    c.execute("DELETE FROM extraction_cache WHERE posting_id NOT IN (SELECT posting_id FROM job_postings)")
    c.execute("DELETE FROM quota_usage WHERE day < ?", ((datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d"),))


def _delete_runs(c, ids: list[str]):
    for rid in ids:
        for t in RUN_TABLES:
            c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
        c.execute("DELETE FROM runs WHERE id=?", (rid,))


def delete_run(rid: str):
    with _db() as c:
        _delete_runs(c, [rid])
        _gc(c)


def purge(days: int | None = None) -> int:
    """Deletes runs older than `days` (default RETENTION_DAYS; 0 = keep runs) plus all orphaned data. Returns runs deleted."""
    days = config.RETENTION_DAYS if days is None else days
    deleted = 0
    with _db() as c:
        if days and days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
            old = [r[0] for r in c.execute("SELECT id FROM runs WHERE created < ?", (cutoff,)).fetchall()]
            _delete_runs(c, old)
            deleted = len(old)
        _gc(c)
    return deleted


def vacuum():
    """Gives freed space back to the disk (cannot run inside a transaction, so it uses its own connection)."""
    with _db():
        pass
    c = sqlite3.connect(_path(), timeout=30, isolation_level=None)
    try:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.execute("VACUUM")
    finally:
        c.close()


def stats() -> dict:
    path = _path()
    size = sum(os.path.getsize(f) for f in (path, path + "-wal") if os.path.exists(f))
    with _db() as c:
        counts = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("runs", "job_postings", "extraction_cache", "api_cache")}
    return {"size_mb": round(size / 1e6, 2), **counts}