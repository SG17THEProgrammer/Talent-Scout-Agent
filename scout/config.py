"""Central settings. Everything tunable lives here (and can be overridden by env vars)."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- models -----------------------------------------------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_RPM = _int("GEMINI_RPM", 10)
GROQ_RPM = _int("GROQ_RPM", 20)
GEMINI_TPM = _int("GEMINI_TPM", 250_000)
GROQ_TPM = _int("GROQ_TPM", 8_000)
LLM_ATTEMPTS = _int("LLM_ATTEMPTS", 3)
LLM_CONCURRENCY = _int("LLM_CONCURRENCY", 3)

# --- Adzuna quota + window (check the real numbers on your Adzuna dashboard) --
ADZUNA_DAILY_QUOTA = _int("ADZUNA_DAILY_QUOTA", 500)    # calls per UTC day, tracked in SQLite
ADZUNA_PER_MINUTE = _int("ADZUNA_PER_MINUTE", 25)       # in-process throttle
MAX_DAYS_OLD = _int("MAX_DAYS_OLD", 15)                 # default window; never widened on broaden
MAX_DAYS_OLD_CEILING = _int("MAX_DAYS_OLD_CEILING", 20) # the user may raise it to this at most
MAX_POSTINGS_CEILING = _int("MAX_POSTINGS_CEILING", 2500)  # safety ceiling (per title for paging, overall for analysis)

# --- agent behaviour ----------------------------------------------------------
BATCH_SIZE = _int("BATCH_SIZE", 30)           # postings per LLM extraction call (tune against token limits)
MIN_POSTINGS = _int("MIN_POSTINGS", 30)       # below this -> broaden the search (tune on test runs)
MAX_BROADEN_RETRIES = 2                       # assessment rule
FETCH_LOOP_SAFETY = 3                         # only stops a model that never says "done"
MAX_CLARIFY_ROUNDS = 2
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "in")
REQUIRE_PLAN_APPROVAL = os.getenv("REQUIRE_PLAN_APPROVAL", "1").strip().lower() not in ("0", "false", "no")

ADMIN_MODE = os.getenv("ADMIN_MODE", "0").strip().lower() in ("1", "true", "yes")   # local-only controls (storage, delete, save sample)

# --- Adzuna cache ---------------------------------------------------------------
# CACHE_DIR = os.getenv("CACHE_DIR", ".cache/adzuna")
CACHE_TTL_HOURS = _int("CACHE_TTL_HOURS", 24)
RETENTION_DAYS = _int("RETENTION_DAYS", 30)   # runs older than this are deleted at startup (0 = keep forever)

COUNTRIES = {
    "us": ("United States", "USD"), "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"), "au": ("Australia", "AUD"), "ca": ("Canada", "CAD"),
    "de": ("Germany", "EUR"), "fr": ("France", "EUR"), "nl": ("Netherlands", "EUR"),
    "it": ("Italy", "EUR"), "es": ("Spain", "EUR"), "at": ("Austria", "EUR"),
    "be": ("Belgium", "EUR"), "ch": ("Switzerland", "CHF"), "pl": ("Poland", "PLN"),
    "nz": ("New Zealand", "NZD"), "sg": ("Singapore", "SGD"), "za": ("South Africa", "ZAR"),
    "br": ("Brazil", "BRL"), "mx": ("Mexico", "MXN"),
}