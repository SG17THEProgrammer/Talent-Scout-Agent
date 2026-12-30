from scout import history


def test_postings_stored_once_and_purged_with_their_run():
    history.save_raw("r1", [{"id": "p1", "raw": {"id": "p1"}}])
    history.save_raw("r2", [{"id": "p1", "raw": {"id": "p1"}}])     # same posting, second run
    with history._db() as c:
        assert c.execute("SELECT COUNT(*) FROM job_postings").fetchone()[0] == 1   # stored once
    rec = history.new_record("r1", "a", "b", "", "")
    history.delete_run("r1")
    with history._db() as c:
        assert c.execute("SELECT COUNT(*) FROM job_postings").fetchone()[0] == 1   # r2 still uses it
    history.delete_run("r2")
    with history._db() as c:
        assert c.execute("SELECT COUNT(*) FROM job_postings").fetchone()[0] == 0   # nothing refers to it now