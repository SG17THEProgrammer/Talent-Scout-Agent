"""The real Adzuna tool, with HTTP mocked: normalisation, retry on 429, auth failure, cache."""
from scout import config, tools


class Resp:
    def __init__(self, code, body=None, headers=None):
        self.status_code, self._b, self.headers, self.text = code, body or {}, headers or {}, str(body)

    def json(self):
        return self._b


RESULT = {"count": 1, "results": [{"id": 1, "title": "Data Analyst", "company": {"display_name": "Acme"},
          "location": {"display_name": "Bengaluru"}, "description": "SQL", "redirect_url": "http://x", "created": "2026-12-01T00:00:00Z",
          "salary_min": 500000, "salary_max": 700000, "salary_is_predicted": "1", "contract_type": "permanent"}]}


def test_retries_on_429_then_succeeds(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tools.time, "sleep", lambda *_: None)
    seq = iter([Resp(429), Resp(200, RESULT)])
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: next(seq))
    out = tools.search_jobs.invoke({"what": "data analyst", "country": "in"})
    assert out["postings"][0]["company"] == "Acme" and out["postings"][0]["salary_predicted"] is True


def test_cache_prevents_second_call(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    n = {"c": 0}

    def get(*a, **k):
        n["c"] += 1
        return Resp(200, RESULT)
    monkeypatch.setattr(tools.requests, "get", get)
    tools.search_jobs.invoke({"what": "x", "country": "in"})
    second = tools.search_jobs.invoke({"what": "x", "country": "in"})
    assert n["c"] == 1 and second["from_cache"] is True


def test_auth_error_is_fatal_not_exception(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: Resp(401))
    out = tools.search_jobs.invoke({"what": "x", "country": "in"})
    assert out["fatal"] and out["postings"] == []


def test_quota_reached_stops_before_network(monkeypatch, tmp_path):
    from scout import history
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(history, "quota_status", lambda: {"used": 500, "limit": 500, "reached": True})
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    assert tools.search_jobs.invoke({"what": "x", "country": "in"})["quota_reached"] is True