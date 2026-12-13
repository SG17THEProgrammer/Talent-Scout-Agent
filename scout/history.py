"""Persists every run to disk (runs/<id>.json) so nothing is lost on refresh, restart or crash.

A record is saved when the run starts and updated after every step, so even a run that dies half-way
keeps the steps it completed. NOTE: on Streamlit Community Cloud the disk is reset when the app restarts.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def _dir() -> Path:
    d = Path(os.getenv("RUNS_DIR", "runs"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(rec: dict):
    rec["updated"] = _now()
    path = _dir() / f"{rec['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a crash can never leave a half-written file


def new_record(rid, role, location, country_hint, details) -> dict:
    rec = {"id": rid, "created": _now(), "updated": _now(), "status": "running",
           "input": {"role": role, "location": location, "country_hint": country_hint, "details": details},
           "request": None, "events": [], "brief": None, "markdown": "", "signals": None, "pending": None, "error": None}
    save(rec)
    return rec


def load(rid: str) -> dict | None:
    try:
        return json.loads((_dir() / f"{rid}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_runs(limit: int = 50) -> list[dict]:
    rows = []
    for p in _dir().glob("*.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        b = r.get("brief") or {}
        o = b.get("hiring_outlook") or {}
        rows.append({"id": r["id"], "created": r.get("created", ""), "status": r.get("status", "?"),
                     "role": (r.get("input") or {}).get("role", ""), "location": (r.get("input") or {}).get("location", ""),
                     "country": (r.get("request") or {}).get("country_name", ""), "outlook": o.get("label", ""),
                     "confidence": o.get("confidence", ""), "postings": (b.get("run_notes") or {}).get("postings_analysed")})
    return sorted(rows, key=lambda x: x["created"], reverse=True)[:limit]


def mark_running(rec: dict):
    rec["status"], rec["pending"] = "running", None
    save(rec)


def finish(rec: dict, vals: dict, pending: dict | None):
    rec["request"] = vals.get("request")
    if pending:
        rec["status"], rec["pending"] = "paused", pending
    else:
        rec["status"], rec["pending"] = "finished", None
        rec["brief"], rec["markdown"] = vals.get("brief"), vals.get("markdown", "")
        rec["signals"] = (vals.get("metrics") or {}).get("signals")
    save(rec)


def fail(rec: dict, exc: Exception):
    rec["status"], rec["error"] = "error", f"{type(exc).__name__}: {exc}"
    save(rec)