"""LLM extraction as a map-reduce: analyse (plan) -> analyse_batch x N (Send) -> collect_analysis."""
import hashlib
import json
import random
import sqlite3

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from . import config
from .history import _db
from .llm import LLMUnavailable, invoke_structured
from .nodes import _ev, _progress
from .schemas import BatchExtraction

EXTRACT_SYSTEM = """You extract structured facts from job-posting snippets. For EVERY posting id given, return one item.
- relevant: true if this is the requested job or a seniority variant of it (Junior, Senior, Lead, Graduate, Intern). false if it is a different discipline, or a people-management role (Manager, Director, Supervisor) when an individual-contributor role was requested.
- skills: concrete tools/technologies/skills named in the text (e.g. SQL, Power BI, Python). No soft skills. Max 12.
- seniority/work_mode: only if stated; otherwise 'unspecified'. Do not guess."""

TABLE = "CREATE TABLE IF NOT EXISTS extraction_cache (key TEXT PRIMARY KEY, data_json TEXT)"


def _key(p: dict, role: str) -> str:
    # role, prompt and text are part of the key: change any of them and the posting is read again
    raw = json.dumps([p["id"], role.lower(), p["title"], p["description"][:600], EXTRACT_SYSTEM])
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(keys: list[str]) -> dict:
    if not config.EXTRACT_CACHE:
        return {}
    found = {}
    try:
        with _db() as c:
            c.execute(TABLE)
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                marks = ",".join("?" * len(part))
                for r in c.execute(f"SELECT key, data_json FROM extraction_cache WHERE key IN ({marks})", part):
                    found[r[0]] = json.loads(r[1])
    except sqlite3.Error:
        pass  # cache is best-effort
    return found


def _cache_put(rows: list[tuple[str, dict]]):
    if not config.EXTRACT_CACHE or not rows:
        return
    try:
        with _db() as c:
            c.execute(TABLE)
            c.executemany("INSERT OR REPLACE INTO extraction_cache VALUES (?,?)",
                          [(k, json.dumps(v)) for k, v in rows])
    except sqlite3.Error:
        pass


def analyse(state):
    """Choose what the LLM must read, skip what is cached, split the rest into batches."""
    role, postings = state["request"]["role"], state.get("postings", [])
    selected, warnings = postings, []
    cap = config.MAX_POSTINGS_ANALYSED
    if len(postings) > cap:
        selected = random.Random(42).sample(postings, cap)
        warnings.append(f"{len(postings)} relevant postings found; the LLM read a random sample of {cap} "
                        f"(free-tier limit). Pay and demand figures use all of them.")
    keys = {p["id"]: _key(p, role) for p in selected}
    found = _cache_get(list(keys.values()))
    cached = [found[k] for k in keys.values() if k in found]
    todo = [{"id": p["id"], "title": p["title"], "text": p["description"][:600], "key": keys[p["id"]]}
            for p in selected if keys[p["id"]] not in found]
    size = config.BATCH_SIZE
    batches = [todo[i:i + size] for i in range(0, len(todo), size)]
    return {"batches": batches, "cached_extractions": cached, "warnings": warnings,
            "trace": [f"{len(selected)} postings to analyse: {len(cached)} cached, {len(todo)} in {len(batches)} batch(es)"]}


def fan_out(state):
    batches = state.get("batches", [])
    if not batches:
        return "collect_analysis"
    role = state["request"]["role"]
    return [Send("analyse_batch", {"role": role, "batch": b, "number": i, "total": len(batches)})
            for i, b in enumerate(batches, 1)]


def analyse_batch(task):
    """One worker. Gets only its own payload, not the whole graph state."""
    batch = task["batch"]
    payload = [{k: p[k] for k in ("id", "title", "text")} for p in batch]
    msg = [SystemMessage(EXTRACT_SYSTEM),
           HumanMessage(f"Requested role: {task['role']}\nPostings:\n{json.dumps(payload)}")]
    label = f"Batch {task['number']}/{task['total']}"
    try:
        res, model = invoke_structured(BatchExtraction, msg)
    except LLMUnavailable as exc:
        return {"warnings": [f"{label} failed ({str(exc)[:90]}); run again to read those {len(batch)} postings."]}
    keys = {p["id"]: p["key"] for p in batch}
    items = {it.id: it.model_dump() for it in res.items if it.id in keys}
    _cache_put([(keys[i], v) for i, v in items.items()])  # saved at once, so an interrupted run keeps it
    _progress(f"{label}: read {len(items)}/{len(batch)} postings ({model})")
    warnings = [] if len(items) == len(batch) else [f"{label}: model returned {len(items)} of {len(batch)} postings."]
    return {"batch_results": list(items.values()), "models_used": [model], "warnings": warnings}


def collect_analysis(state):
    """Runs once, after every worker has finished."""
    merged = {e["id"]: e for e in state.get("cached_extractions", []) + state.get("batch_results", [])}
    by_id = {p["id"]: p for p in state.get("postings", [])}
    cached_n = len(state.get("cached_extractions", []))
    sample = [{"posting": by_id[i]["title"] + " - " + by_id[i]["company"], "relevant?": e["relevant"],
               "skills found in text": ", ".join(e["skills"]) or "(none in the snippet)",
               "seniority": e["seniority"], "work mode": e["work_mode"]}
              for i, e in list(merged.items())[:8] if i in by_id]
    return {"extractions": list(merged.values()), "analysed_ids": list(merged),
            "trace": [f"Analysed {len(merged)} of {len(by_id)} postings"],
            "events": [_ev("analyse", "Reading postings with the LLM", f"Analysed {len(merged)} of {len(by_id)} postings",
                           {"Postings available": len(by_id), "From cache": cached_n,
                            "New LLM batches": len(state.get("batches", [])),
                            "Flagged as a different job": sum(1 for e in merged.values() if not e["relevant"])},
                           tables=[("Sample of what the LLM extracted", sample)],
                           why="Batches run in parallel (LangGraph Send) under a shared rate limiter. Cached postings are not re-read.")]}