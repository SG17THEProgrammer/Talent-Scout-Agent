import pytest
from langgraph.checkpoint.memory import MemorySaver

from types import SimpleNamespace

from scout import config, llm, nodes, runner
from scout.graph import build_graph
from tests.fakes import FailingProvider, FakeProvider, make_postings


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    for lim in llm._limiters.values():
        lim.gap = 0
    llm.set_test_providers([("fake", FakeProvider())])
    yield
    llm.set_test_providers(None)


def fake_search(posts):
    calls = {"n": 0}
    def _invoke(args):
        calls["n"] += 1
        p = args.get("page", 1)
        return {"postings": posts[(p - 1) * 50: p * 50], "total_available": len(posts), "from_cache": False}
    return _invoke, calls


def run_all(graph, tid, role, loc, answers=None):
    ran = [n for n, _ in runner.start(graph, tid, role, loc)]
    q = runner.pending_questions(graph, tid)
    if q and answers is not None:
        ran += [n for n, _ in runner.resume(graph, tid, answers)]
    return ran, runner.final_values(graph, tid)


def test_clear_request_skips_pause(monkeypatch):
    inv, _ = fake_search(make_postings(60))
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    ran, st = run_all(g, "t1", "Data Analyst", "Bangalore")
    assert "clarify" not in ran and runner.pending_questions(g, "t1") is None
    b = st["brief"]
    assert b["hiring_outlook"]["label"] in ("Favourable", "Competitive", "Hard to fill")
    assert b["run_notes"]["postings_analysed"] > 0 and b["insights"] and st["markdown"].startswith("# Talent Market Brief")
    # LLM tried to cite a made-up signal and a made-up skill; both must have been dropped
    assert all(d["signal"] != "not_a_real_signal" for d in b["hiring_outlook"]["drivers"])
    assert "Made Up Skill" not in b["recommendations"]["top_skills"]
    # every insight evidence id resolves to a real source
    assert all(i in b["sources"] for ins in b["insights"] for i in ins["evidence_ids"])


def test_ambiguous_request_pauses_and_resumes_on_same_thread(monkeypatch):
    inv, _ = fake_search(make_postings(60, role="Software Engineer"))
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    ran, _ = run_all(g, "t2", "Engineer", "Texas")
    q = runner.pending_questions(g, "t2")
    assert q and len(q["questions"]) == 2 and "run_tools" not in ran  # paused before any fetching
    ran2, st = run_all(g, "t2", "Engineer", "Texas", answers=["Software", "Austin"])
    assert runner.pending_questions(g, "t2") is None
    assert st["brief"]["run_notes"]["questions_asked"][0]["answer"] == "Software"


def test_too_few_postings_broadens_at_most_twice(monkeypatch):
    inv, calls = fake_search(make_postings(5))  # always returns the same 5
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    ran, st = run_all(g, "t3", "Data Analyst", "Bangalore")
    assert st["retry_count"] == 2 and ran.count("broaden") == 2
    assert any("broadened" in a.lower() for a in st["brief"]["run_notes"]["assumptions"])


def test_zero_postings_still_produces_a_brief(monkeypatch):
    inv, _ = fake_search([])
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    _, st = run_all(g, "t4", "Data Analyst", "Bangalore")
    assert st["brief"]["hiring_outlook"]["confidence"] == "Low" and st["brief"]["run_notes"]["postings_analysed"] == 0


def test_quota_hit_marks_partial(monkeypatch):
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=lambda a: {"quota_reached": True, "error": "quota", "postings": []}))
    g = build_graph(MemorySaver())
    _, st = run_all(g, "t5", "Data Analyst", "Bangalore")
    assert st["partial"] and st["brief"]["run_notes"]["partial"]
    assert any("daily limit" in c for c in st["brief"]["caveats"])

def test_all_postings_read_no_sampling(monkeypatch):
    monkeypatch.setattr(config, "BATCH_SIZE", 15)
    inv, _ = fake_search(make_postings(120))
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    _, st = run_all(g, "t9", "Data Analyst", "Bangalore")
    assert st["brief"]["run_notes"]["postings_analysed"] == st["brief"]["run_notes"]["postings_relevant"] == 120


def test_all_llms_down_degrades_gracefully(monkeypatch):
    llm.set_test_providers([("dead", FailingProvider())])
    inv, _ = fake_search(make_postings(40))
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    _, st = run_all(g, "t6", "Data Analyst", "Bangalore")
    b = st["brief"]
    assert b["hiring_outlook"]["label"] in ("Favourable", "Competitive", "Hard to fill")
    assert b["run_notes"]["warnings"]  # failures are reported, not hidden


def test_jobs_api_error_does_not_crash(monkeypatch):
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=lambda a: {"error": "HTTP 500", "postings": []}))
    g = build_graph(MemorySaver())
    _, st = run_all(g, "t7", "Data Analyst", "Bangalore")
    assert any("HTTP 500" in w for w in st["brief"]["run_notes"]["warnings"])


def test_plan_approval_pause_and_edit(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_PLAN_APPROVAL", True)
    inv, _ = fake_search(make_postings(60))
    monkeypatch.setattr(nodes, "search_jobs", SimpleNamespace(invoke=inv))
    g = build_graph(MemorySaver())
    ran = [n for n, _ in runner.start(g, "t8", "Data Analyst", "Bangalore")]
    q = runner.pending_questions(g, "t8")
    assert q["kind"] == "plan" and "fetch_agent" not in ran          # paused BEFORE any fetching
    [n for n, _ in runner.resume(g, "t8", {"title_variants": ["Data Analyst", "BI Analyst"], "max_days_old": 15})]
    st = runner.final_values(g, "t8")
    print("retry_count:", st.get("retry_count"), "| kept:", len(st["postings"]), "| MIN:", config.MIN_POSTINGS)
    # the user's edits must come first; a later broaden step may only APPEND synonyms
    assert st["search_plan"]["title_variants"][:2] == ["Data Analyst", "BI Analyst"]
    assert st["search_plan"]["max_days_old"] == 15      # window is never widened, even if broaden ran
    assert runner.pending_questions(g, "t8") is None
    assert any("edited" in a for a in st["brief"]["run_notes"]["assumptions"])