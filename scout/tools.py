"""The jobs API exposed as a LangChain tool (Adzuna).

Design notes
- The tool NEVER raises for API problems; it returns {"error": ...} so the agent can adapt.
- Order of checks: cache (SQLite api_cache) -> daily quota (SQLite) -> per-minute throttle -> network.
- Every normalised posting keeps the untouched Adzuna record under "raw".
"""
import hashlib
import json
import os
import threading
import time
from collections import deque

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from . import config, history

BASE = "https://api.adzuna.com/v1/api/jobs"


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title keywords, e.g. 'data analyst'. One title variant per call.")
    where: str = Field(default="", description="City or region, e.g. 'Bangalore'. Empty string = whole country.")
    country: str = Field(default="us", description="Adzuna country code, e.g. 'us', 'in', 'gb'.")
    max_days_old: int = Field(default=14, description="Only postings newer than this many days.")
    page: int = Field(default=1, description="Result page, starting at 1.")
    results_per_page: int = Field(default=50, description="Max 50.")
    sort_by: str = Field(default="date", description="'date' (newest first), 'relevance' or 'salary'.")
    title_only: str = Field(default="", description="Optional words that must appear in the job title.")
    what_and: str = Field(default="", description="Optional words that must ALL appear in the ad.")


# ---------------------------------------------------------------- per-minute throttle
_calls: deque = deque()
_lock = threading.Lock()


def _throttle():
    while True:
        with _lock:
            now = time.monotonic()
            while _calls and now - _calls[0] >= 60:
                _calls.popleft()
            if len(_calls) < config.ADZUNA_PER_MINUTE:
                _calls.append(now)
                return
            wait = 60 - (now - _calls[0])
        time.sleep(max(wait, 0.2))


# ---------------------------------------------------------------- cache (lives in the SQLite database)
def _cache_key(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def _cache_get(key: str):
    try:
        return history.api_cache_get(key)
    except Exception:  # noqa: BLE001 - the cache is best-effort
        return None


def _cache_set(key: str, data: dict):
    try:
        history.api_cache_put(key, data)
    except Exception:  # noqa: BLE001
        pass


def _normalise(r: dict, query: str) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": (r.get("title") or "").strip(),
        "company": ((r.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": ((r.get("location") or {}).get("display_name") or "").strip(),
        "description": (r.get("description") or "").strip(),
        "url": r.get("redirect_url") or "",
        "created": r.get("created") or "",
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "contract_type": r.get("contract_type") or "",
        "contract_time": r.get("contract_time") or "",
        "category": ((r.get("category") or {}).get("label") or ""),
        "query": query,
        "raw": r,                                   # every Adzuna field, untouched
    }


def _quota_add():
    try:
        history.quota_add()
    except Exception:  # noqa: BLE001 - tracking must never break a search
        pass


@tool(args_schema=SearchJobsInput)
def search_jobs(what: str, where: str = "", country: str = "us", max_days_old: int = 14, page: int = 1,
                results_per_page: int = 50, sort_by: str = "date", title_only: str = "", what_and: str = "") -> dict:
    """Search real job postings on Adzuna. Returns {'postings': [...], 'total_available': int}
    or {'error': str}. total_available is Adzuna's own match count, so the caller can page until it is covered."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"error": "ADZUNA_APP_ID / ADZUNA_APP_KEY not set", "fatal": True, "postings": []}

    params = {
        "what": what, "where": where, "max_days_old": max(1, int(max_days_old)),
        "results_per_page": min(max(1, int(results_per_page)), 50),
        "sort_by": sort_by, "title_only": title_only, "what_and": what_and,
        "content-type": "application/json",
    }
    params = {k: v for k, v in params.items() if v != ""}
    country = (country or "us").lower()
    cache_params = {**params, "country": country, "page": page}
    cache_params["what"] = cache_params["what"].strip().lower()
    if "where" in cache_params:
        cache_params["where"] = cache_params["where"].strip().lower()
    ckey = _cache_key(cache_params)

    cached = _cache_get(ckey)
    if cached is not None:
        return {"postings": [_normalise(r, what) for r in cached["results"]],
                "total_available": cached["count"], "from_cache": True}

    try:
        q = history.quota_status()
        if q["reached"]:
            return {"quota_reached": True, "postings": [],
                    "error": f"Adzuna daily quota reached ({q['used']}/{q['limit']} calls today). Free tier: try again tomorrow."}
    except Exception:  # noqa: BLE001
        pass

    url = f"{BASE}/{country}/search/{max(1, int(page))}"
    last_err = ""
    for attempt in range(3):
        try:
            _throttle()
            resp = requests.get(url, params={**params, "app_id": app_id, "app_key": app_key}, timeout=20)
            _quota_add()
            if resp.status_code in (401, 403):
                return {"error": f"Adzuna auth error ({resp.status_code}) - check keys", "fatal": True, "postings": []}
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(min(float(resp.headers.get("Retry-After", 2 ** (attempt + 1))), 15))
                continue
            if resp.status_code != 200:
                return {"error": f"HTTP {resp.status_code}: {resp.text[:120]}", "postings": []}
            data = resp.json()
            results = data.get("results", [])
            out = {"postings": [_normalise(r, what) for r in results], "total_available": int(data.get("count", 0))}
            if results:
                _cache_set(ckey, {"results": results, "count": out["total_available"]})   # raw results only
            return {**out, "from_cache": False}
        except requests.Timeout:
            last_err = "timeout"
            time.sleep(2 ** attempt)
        except (requests.RequestException, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:100]}"
            time.sleep(2 ** attempt)
    if last_err == "HTTP 429":
        return {"quota_reached": True, "postings": [],
                "error": "Adzuna keeps answering 429 (rate or quota limit reached). Free tier: try again later."}
    return {"error": f"Adzuna failed after retries ({last_err})", "postings": []}