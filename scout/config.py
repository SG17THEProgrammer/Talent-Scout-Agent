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
GEMINI_RPM = _int("GEMINI_RPM", 10)   # free-tier pacing (min seconds between calls = 60/RPM)
GROQ_RPM = _int("GROQ_RPM", 20)
GEMINI_TPM = _int("GEMINI_TPM", 250_000)
GROQ_TPM = _int("GROQ_TPM", 8_000)
LLM_ATTEMPTS = _int("LLM_ATTEMPTS", 3)  # attempts per provider before falling back

# --- agent budget (protects the free tiers) ---------------------------------
ADZUNA_RPM = _int("ADZUNA_RPM", 24)
LLM_CONCURRENCY = _int("LLM_CONCURRENCY", 4)
EXTRACT_CACHE = os.getenv("EXTRACT_CACHE", "1") != "0"
MAX_POSTINGS_ANALYSED = _int("MAX_POSTINGS_ANALYSED", 1000)  # hard cap sent to the LLM
BATCH_SIZE = _int("BATCH_SIZE", 30)           # postings per LLM extraction call
MIN_POSTINGS = _int("MIN_POSTINGS", 30)       # below this -> broaden the search
MAX_BROADEN_RETRIES = 2                       # spec: at most 2 retries
MAX_API_CALLS = _int("MAX_API_CALLS", 60)     # Adzuna calls per run (whole run)
PAGES_PER_VARIANT = _int("PAGES_PER_VARIANT", 40)   # NEW: up to 100 postings per title variant
MAX_FETCH_ROUNDS = 4                          # agent<->tool loops per fetch phase
MAX_CLARIFY_ROUNDS = 2                        # clarification rounds before proceeding with assumptions
DEFAULT_COUNTRY = os.getenv("DEFAULT_COUNTRY", "in")
REQUIRE_PLAN_APPROVAL = os.getenv("REQUIRE_PLAN_APPROVAL", "1").strip().lower() not in ("0", "false", "no")

# --- Adzuna ------------------------------------------------------------------
CACHE_DIR = os.getenv("CACHE_DIR", ".cache/adzuna")
CACHE_TTL_HOURS = _int("CACHE_TTL_HOURS", 24)

# country code -> (name, currency). These are the markets Adzuna covers.
COUNTRIES = {
    "us": ("United States", "USD"), "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"), "au": ("Australia", "AUD"), "ca": ("Canada", "CAD"),
    "de": ("Germany", "EUR"), "fr": ("France", "EUR"), "nl": ("Netherlands", "EUR"),
    "it": ("Italy", "EUR"), "es": ("Spain", "EUR"), "at": ("Austria", "EUR"),
    "be": ("Belgium", "EUR"), "ch": ("Switzerland", "CHF"), "pl": ("Poland", "PLN"),
    "nz": ("New Zealand", "NZD"), "sg": ("Singapore", "SGD"), "za": ("South Africa", "ZAR"),
    "br": ("Brazil", "BRL"), "mx": ("Mexico", "MXN"),
}