import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("ADZUNA_APP_ID", "test")
os.environ.setdefault("ADZUNA_APP_KEY", "test")
os.environ["CACHE_DIR"] = ".cache/test"
os.environ["DB_PATH"] = ".cache/test/scout.db"
os.environ["REQUIRE_PLAN_APPROVAL"] = "0"
os.environ["EXTRACT_CACHE"] = "0"


@pytest.fixture(autouse=True)
def _isolated_db(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
