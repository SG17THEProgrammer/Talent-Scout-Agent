import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("ADZUNA_APP_ID", "test")
os.environ.setdefault("ADZUNA_APP_KEY", "test")
os.environ["CACHE_DIR"] = ".cache/test"
os.environ["DB_PATH"] = ".cache/test/scout.db"
os.environ["REQUIRE_PLAN_APPROVAL"] = "0"
os.environ["EXTRACT_CACHE"] = "0"
