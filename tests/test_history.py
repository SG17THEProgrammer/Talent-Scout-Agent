from scout import history


def test_roundtrip_and_no_duplicate_events(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    rec = history.new_record("r1", "Data Analyst", "Bangalore", "", "")
    rec["events"].append({"node": "intake", "title": "t", "decision": "d", "why": "", "facts": {}, "tables": []})
    history.save(rec)
    history.save(rec)  # saving again must not duplicate steps
    vals = {"request": {"country_name": "India"}, "metrics": {"signals": {"posting_count": 1}},
            "postings": [{"id": "p1"}], "extractions": [{"id": "p1", "skills": []}],
            "clarifications": [{"question": "q", "answer": "a", "round": 1}],
            "brief": {"role": "Data Analyst", "hiring_outlook": {"label": "Competitive", "confidence": "Low"},
                      "run_notes": {"postings_analysed": 1}},
            "markdown": "# brief"}
    history.finish(rec, vals, None)
    got = history.load("r1")
    assert got["status"] == "finished" and len(got["events"]) == 1 and got["signals"] == {"posting_count": 1}
    assert history.list_runs()[0]["outlook"] == "Competitive"
    with history._db() as c:
        assert c.execute("SELECT COUNT(*) FROM job_postings").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM run_postings WHERE kept=1").fetchone()[0] == 1