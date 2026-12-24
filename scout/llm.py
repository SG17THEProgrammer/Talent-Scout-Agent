"""LLM access: primary Gemini, fallback Groq, with pacing and retries.

Why a helper instead of `.with_fallbacks()`?  `with_structured_output` / `bind_tools` must be
applied to each provider separately, and we also want free-tier pacing (a minimum gap between
calls) and clear backoff on 429s. So we loop over providers ourselves.
"""
import os
import time
from functools import lru_cache
from langchain_core.messages import HumanMessage
import threading
from collections import deque
from . import config


class LLMUnavailable(Exception):
    """All providers failed. Nodes catch this and degrade gracefully."""


class _Limiter:
    """Thread-safe pacing for requests per minute and (optionally) tokens per minute."""

    def __init__(self, rpm: int, tpm: int = 0):
        self.gap = 60.0 / max(rpm, 1)
        self.tpm = tpm
        self.next_slot = 0.0
        self.used = deque()  # (start_time, tokens) within the last minute
        self.lock = threading.Lock()

    def wait(self, tokens: int = 0):
        while True:
            with self.lock:
                now = time.monotonic()
                while self.used and now - self.used[0][0] >= 60:
                    self.used.popleft()
                if not self.tpm or not self.used or sum(t for _, t in self.used) + tokens <= self.tpm:
                    start = max(now, self.next_slot)
                    self.next_slot = start + self.gap
                    self.used.append((start, tokens))
                    break
                delay = 60 - (now - self.used[0][0])
            time.sleep(max(delay, 0.1))  # sleep outside the lock
        time.sleep(max(start - time.monotonic(), 0))


_limiters = {"gemini": _Limiter(config.GEMINI_RPM, config.GEMINI_TPM),
             "groq": _Limiter(config.GROQ_RPM, config.GROQ_TPM)}

_OVERRIDE: list | None = None 

def set_test_providers(providers):
    global _OVERRIDE
    _OVERRIDE = providers


@lru_cache(maxsize=1)
def _real_providers():
    providers = []
    gkey = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if gkey:
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Gemini 3 models work best at their default temperature, so we don't set one.
        providers.append(("gemini", ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL, google_api_key=gkey, max_retries=1, timeout=90)))
    qkey = os.getenv("GROQ_API_KEY")
    if qkey:
        from langchain_groq import ChatGroq
        providers.append(("groq", ChatGroq(
            model=config.GROQ_MODEL, api_key=qkey, temperature=0, max_retries=1, timeout=90)))
    return providers


def providers():
    return _OVERRIDE if _OVERRIDE is not None else _real_providers()


def _is_rate_limit(exc: Exception) -> bool:
    s = f"{type(exc).__name__} {exc}".lower()
    return any(k in s for k in ("429", "rate limit", "ratelimit", "resource_exhausted", "quota"))


def _is_auth(exc: Exception) -> bool:
    s = f"{type(exc).__name__} {exc}".lower()
    return any(k in s for k in ("401", "403", "api key", "permission", "unauthenticated", "invalid_argument"))


def _call(build, messages, validate=None):
    """Try each provider in order; on failure retry (with backoff), then fall back.
    `validate` (optional) runs INSIDE the attempt loop, so malformed output is retried like any other failure."""
    provs = providers()
    if not provs:
        raise LLMUnavailable("No LLM key configured (set GOOGLE_API_KEY and/or GROQ_API_KEY).")
    errors = []
    for name, model in provs:
        try:
            runnable = build(model)
        except Exception as exc:  # noqa: BLE001 - e.g. model can't do tools / structured output
            errors.append(f"{name}: build failed: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        # rough estimate: 4 characters per token, plus room for the reply
        tokens = sum(len(str(getattr(m, "content", m))) for m in messages) // 4 + 1500
        limiter = _limiters.get(name) or _Limiter(30)
        if limiter.tpm and tokens > limiter.tpm:
            errors.append(f"{name}: request (~{tokens} tokens) is over its {limiter.tpm} tokens/minute limit")
            continue
        msgs = list(messages)
        for attempt in range(config.LLM_ATTEMPTS):
            limiter.wait(tokens)
            try:
                out = runnable.invoke(msgs)
                if out is None:
                    raise ValueError("empty model output")
                if validate:
                    out = validate(out)   # Pydantic errors land in the except below
                return out, name
            except Exception as exc:  # noqa: BLE001 - we classify below
                errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:160]}")
                if _is_auth(exc) and not _is_rate_limit(exc):
                    break  # retrying won't fix a bad key / bad request -> next provider
                if _is_rate_limit(exc):
                    time.sleep(min(5 * 2 ** attempt, 40))
                elif len(msgs) == len(messages):  # malformed output: tell the model once, then retry
                    msgs.append(HumanMessage("Your previous reply was empty or did not match the required schema. "
                                             "Reply again with ONLY valid output that follows the schema exactly."))
    raise LLMUnavailable("; ".join(errors[-4:]))


def invoke_structured(schema, messages):
    """Returns (pydantic_instance, provider_name). Malformed output is retried, then falls back to the next provider."""
    def build(model):
        return model.with_structured_output(schema)

    def validate(out):
        return schema(**out) if isinstance(out, dict) else out

    return _call(build, messages, validate)


def invoke_with_tools(messages, tools):
    """Returns (AIMessage, provider_name). The model decides which tool calls to make."""
    def build(model):
        return model.bind_tools(tools)

    return _call(build, messages)
