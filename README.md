# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request (e.g. *"Data Analyst, Bangalore"*) into an
evidence-backed **talent market brief**: how many jobs are open, what they pay, which skills employers want, and how hard
the role will be to hire. Every number is computed in Python from real job postings and links back to the postings behind it.

- Jobs data: [Adzuna API](https://www.adzuna.com) (free key)
- LLMs: Google Gemini (primary) with Groq as automatic fallback (both free tier)
- UI: Streamlit, plus a command-line runner
- One-page write-up: [WRITEUP.md](WRITEUP.md)
- Sample runs: [`samples/`](samples/)

---

## Table of contents

1. [What it does](#1-what-it-does)
2. [How it works](#2-how-it-works)
3. [Setup (step by step)](#3-setup-step-by-step)
4. [Run it](#4-run-it)
5. [Configuration](#5-configuration)
6. [Project structure](#6-project-structure)
7. [Confidence tags and hiring outlook](#7-confidence-tags-and-hiring-outlook)
8. [Edge cases](#8-edge-cases)
9. [Run history and caching](#9-run-history-and-caching)
10. [Deploy on Streamlit Community Cloud](#10-deploy-on-streamlit-community-cloud)
11. [Tests](#11-tests)
12. [Known limitations](#12-known-limitations)
13. [Assessment checklist](#13-assessment-checklist)

---

## 1. What it does

Input: a **role**, a **location** and optional details (seniority, remote/on-site, country).

Output: a **market brief** as JSON and Markdown containing:

| Section | Content |
|---|---|
| Summary | 2-3 sentences on the market for this role and location |
| Insights | Findings (demand, top employers, pay, skills, work mode, seniority), each with a **confidence tag** and the **number of postings** behind it |
| Recommendations | Suggested job title, salary band, top skills to lead the job description with |
| Hiring outlook | Exactly one of **Favourable / Competitive / Hard to fill**, with a one-line reason |
| Run notes | Questions asked and answers given, postings fetched / analysed, assumptions, warnings, limitations |

---

## 2. How it works

```mermaid
flowchart TD
    A([START]) --> B[intake]
    B --> C{Request clear?}
    C -- no --> D[/"clarify<br/>PAUSE 1: ask 1-3 questions"/]
    D --> B
    C -- yes --> E[plan_search]
    E --> F[/"approve_plan<br/>PAUSE 2: approve or edit plan"/]
    F --> G[fetch_agent]
    G -- tool calls --> H[run_tools]
    H --> G
    G -- no more calls --> I[dedupe]
    I --> J{Enough postings?}
    J -- "no, retries left (max 2)" --> K[broaden]
    K --> G
    J -- "yes, or retries used up" --> L[analyse]
    L --> M[compute_metrics]
    M --> N[assess_outlook]
    N --> O[write_brief]
    O --> P([END])
```

**The two routing decisions are conditional edges in the graph:**

1. **Request clear?** If not, the graph pauses with `interrupt()`, shows 1-3 targeted questions, and resumes with `Command(resume=answers)` on the same thread. If the request is clear, the pause is skipped.
2. **Enough postings?** Fewer than `MIN_POSTINGS` (30) relevant postings: broaden the search and fetch again, at most **2** times. After that the run continues with what it has and says so in the brief.

**Key design points**

| Topic | What the code does |
|---|---|
| Typed state | `ScoutState` (`scout/state.py`), every field documented; list fields use reducers (`operator.add`, `add_messages`) |
| Human-in-the-loop | Two pauses with `interrupt()`: clarifying questions (Pause 1) and search-plan approval (Pause 2, switch off with `REQUIRE_PLAN_APPROVAL=0`) |
| Checkpointer | `MemorySaver`, so a paused run resumes on the same `thread_id` |
| Tool calling | `search_jobs` is a LangChain `@tool` bound to the model; the model chooses title variants and queries. Python enforces country, date window, page size and call budget |
| Structured output | Every LLM output is a Pydantic model; the final brief is a Pydantic `MarketBrief`, never parsed from free text |
| LLM does language, Python does maths | The LLM reads postings (skills, seniority, work mode, relevance) and judges the outlook from a Python-built signal panel. Medians, quartiles, counts and shares are computed in `scout/analytics.py` |
| Malformed output | Pydantic validation runs **inside** the retry loop: bad output is retried with a hint, then falls back to the next provider (Gemini to Groq), then degrades with a warning |
| Evidence tracing | Every insight carries posting IDs; the brief JSON has a `sources` map and the UI shows clickable links |

---

## 3. Setup (step by step)

**Prerequisites:** Python 3.10+ and Git.

**1. Clone the repo**

```bash
git clone https://github.com/SG17THEProgrammer/Talent-Scout-Agent
cd talent-scout-agent
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Get your free API keys**

| Key | Where | Used for |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | https://developer.adzuna.com | Job postings |
| `GOOGLE_API_KEY` | https://aistudio.google.com/apikey | Gemini (primary LLM) |
| `GROQ_API_KEY` | https://console.groq.com/keys | Groq (fallback LLM) |

At least one LLM key is needed. Having both enables automatic fallback.

**5. Create your `.env` file**

```bash
cp .env.example .env               # Windows: copy .env.example .env
```

Open `.env` and fill in your keys. Check the exact Gemini model ID in AI Studio and set `GEMINI_MODEL` if you want  different. 

---

## 4. Run it

**Web UI (recommended)**

```bash
streamlit run app.py
```

1. Enter a role, a location and optionally a country and details in the sidebar, then click **Run agent**.
2. If the request is vague, the agent pauses and shows a form with questions. Answer and click **Submit answers & resume**.
3. The agent then shows its search plan. Edit the titles, location or date window if you like, then click **Approve plan & fetch postings**.
4. Watch the live steps. When it finishes you get the brief, a step-by-step walkthrough, an evidence tab with links to the real postings, and JSON/Markdown downloads.
5. Use **Save as sample in samples/ folder** to store a run (saved as `role-location-1`, `-2`, and so on, never overwritten).

**Command line (used to produce the sample runs)**

```bash
# Clear request: goes straight through (you only approve the plan)
python -m scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear-data-analyst-bangalore

# Ambiguous request: triggers the clarifying pause
python -m scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous-engineer-texas
```

The CLI prints each step, asks the clarifying questions and the plan approval in the terminal, and writes `brief.json`, `brief.md` and `questions.json` to `--out`.

---

## 5. Configuration

All settings live in `scout/config.py` and can be overridden with environment variables (`.env` locally, **Secrets** on Streamlit Cloud).

| Variable | Default | Meaning |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | none | Adzuna credentials (required) |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | none | Gemini key |
| `GROQ_API_KEY` | none | Groq key |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Primary model |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Fallback model |
| `GEMINI_RPM`, `GROQ_RPM` | 10, 20 | Free-tier pacing (requests per minute) |
| `LLM_ATTEMPTS` | 3 | Attempts per provider before falling back |
| `MAX_POSTINGS_ANALYSED` | 300 | Cap on postings sent to the LLM (random sample above it) |
| `BATCH_SIZE` | 40 | Postings per LLM extraction call |
| `MIN_POSTINGS` | 35 | Below this the search is broadened |
| `MAX_API_CALLS` | 15 | Adzuna calls per run |
| `PAGES_PER_VARIANT` | 3 | Pages (50 postings each) fetched per title variant |
| `REQUIRE_PLAN_APPROVAL` | 1 | `0` skips the second pause |
| `DEFAULT_COUNTRY` | `in` | Country used when none is stated |
| `CACHE_TTL_HOURS` | 24 | How long Adzuna responses are cached |
| `CACHE_DIR`, `DB_PATH` | `.cache/adzuna`, `.data/scout.db` | Cache and run-history locations |

Hard-coded by the assessment: at most **2** broaden retries (`MAX_BROADEN_RETRIES`).

---

## 6. Project structure

```
app.py                 Streamlit UI (pauses, live steps, brief, evidence, history)
scout/
  graph.py             StateGraph: nodes, edges, the two conditional routing decisions
  state.py             Typed graph state (ScoutState), field by field
  nodes.py             All nodes: intake, clarify, plan_search, approve_plan, fetch_agent,
                       run_tools, dedupe, broaden, analyse, compute_metrics, assess_outlook, write_brief
  tools.py             search_jobs: the Adzuna @tool (retries, cache, normalisation)
  llm.py               Gemini -> Groq fallback, pacing, retries, validated structured output
  schemas.py           Pydantic models (LLM-facing schemas and the final MarketBrief)
  analytics.py         Pure-Python statistics, confidence rules, signal panel, baseline outlook
  render.py            MarketBrief -> Markdown
  runner.py            Stream / pause-detect / resume helpers shared by CLI and UI
  history.py           SQLite run history
  cli.py               Command-line runner
  config.py            All settings
tests/                 Offline tests (fake LLM, mocked HTTP), no keys needed
samples/               Saved sample runs (brief.json, brief.md, questions.json)
WRITEUP.md             One-page write-up
```

---

## 7. Confidence tags and hiring outlook

**Insight confidence** (set in `scout/analytics.py`):

| Type of claim | High | Medium | Low |
|---|---|---|---|
| Estimates (median pay, mixes) | 30 or more postings | 10-29 | fewer than 10 |
| Shares ("X in N postings") | N >= 40 and X >= 15 | everything in between | N < 15 or X < 5 |

An estimate is downgraded one level when more than 30% of the pay figures needed a guessed period (hourly/monthly to yearly). Shares resting on fewer than 10 postings are reported as null and ignored.

**Hiring outlook** is a single label. The LLM weighs a Python-built signal panel (posting volume, freshness, stale and reposted ads, employer spread, pay spread, senior share, skill-stack size). A transparent rule-based baseline is shown as a cross-check. Outlook confidence is **never High**, because only demand (job ads) is measured, not candidate supply. **Medium** needs at least 30 postings and the LLM agreeing with the baseline; otherwise **Low**.

---

## 8. Edge cases

| Case | How it is handled |
|---|---|
| **More than 200 postings** | Fetching is paged and budgeted (`PAGES_PER_VARIANT`, `MAX_API_CALLS`). If more than `MAX_POSTINGS_ANALYSED` (200) relevant postings are found, a **random sample** (fixed seed, not the first N) is analysed. The LLM reads them in batches of `BATCH_SIZE` and Python merges the results. All statistics use the same sample. The brief states Adzuna's total matches, how many were fetched and how many were analysed |
| **Niche role / small location** | Fewer than 30 relevant postings: broaden up to 2 times (retry 1: 90-day window and spelling/word-order variants of the same title; retry 2: whole country), then continue and say so. If Adzuna returns 0 for a place name, alternate spellings (e.g. Gurugram to Gurgaon) are tried automatically. Small samples make signals null, confidence drops to Low, and no salary band is given with fewer than 5 pay figures |
| **Vague request or vague answer** | An LLM clarity check plus deterministic guards (empty role or location). Up to 2 clarify rounds, then it proceeds with the best interpretation and records the assumption |
| **Missing or inconsistent pay** | Hourly and monthly figures are converted to yearly with a documented heuristic, Adzuna's *predicted* salaries are excluded, IQR trimming removes outliers, and the disclosure rate is reported. Zero pay data gives no band and a note |
| **API limits, timeouts, errors** | Adzuna: retry with backoff and `Retry-After` on 429/5xx, stop on 401/403, per-run call budget, 24h disk cache, errors returned to the agent as data (never raised). LLM: pacing, retry with backoff, Gemini to Groq fallback, malformed output retried, and if every provider fails the run degrades to rule-based results with warnings |
| **No postings at all** | A brief is still produced: Low confidence, placeholder outlook clearly marked as not evidence-based |

---

## 9. Run history and caching

- **Run history:** every run (steps, brief, metrics, kept postings, per-posting LLM extractions, Q&A, status) is saved to a local SQLite file (`.data/scout.db`) and survives restarts. The Streamlit home page lists past runs. A run paused for questions cannot be resumed after the app restarts (the checkpointer is in memory); it is shown as such.
- **Adzuna cache:** responses are cached on disk in `.cache/adzuna/` for 24h, keyed by title, location, date window, page and country (case-insensitive). Repeating a request costs no Adzuna calls. LLM calls are not cached.
- **Cloud note:** on Streamlit Community Cloud the disk is reset when the container is replaced, so history and cache are not permanent there.

---

## 10. Deploy on Streamlit Community Cloud

1. Push the repo to GitHub (public). Confirm `.env` is **not** committed.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and branch, and set the main file to `app.py`.
3. Open **Advanced settings, Secrets** and paste:

   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   GROQ_API_KEY = "..."
   ```

4. Click **Deploy**. Secrets are exposed to the app as environment variables.

Live app: [_add your link here_](https://talent-scout-agent-shray-gupta.streamlit.app/)

---

## 11. Tests

```bash
pytest -q
```

All tests run **offline** (no keys, no network): a fake LLM and mocked HTTP cover the full graph, the clarify pause and resume on the same thread, the plan-approval pause, broadening (at most twice), the 200+ cap and batching, all-LLMs-down degradation, API errors, malformed LLM output, the Adzuna tool (429 retry, auth failure, cache), analytics and run history.

---

## 12. Known limitations

- Adzuna returns **truncated descriptions**, so skills come from snippets; many postings name no skill and are excluded from skill shares (the brief says how many).
- Many postings hide pay, and Adzuna-predicted salaries are excluded, so pay statistics often rest on few postings. Period conversion (hourly/monthly to yearly) is a heuristic.
- The hiring outlook is **demand-side only**; candidate supply is not measured. A rule-based baseline is shown as a cross-check.
- Large markets are analysed as a **sample of the most relevant** postings (Adzuna returns the best matches first), not a random draw of the whole market. The brief states the coverage.
- Broadened searches can drift from the requested location or role; this is flagged in assumptions.
- The LLM relevance judgement can mark a valid neighbouring title as a different job; it is visible in the analyse step.
- Gemini is not deterministic, so wording and sometimes search choices differ between runs.
- Batches are analysed sequentially (the free-tier RPM limit makes parallelism of little use).
- The checkpointer is in memory: a paused run cannot be resumed after a server restart.

---

## 13. Agent Checklist

| Requirement | Where |
|---|---|
| StateGraph with typed state | `scout/state.py`, `scout/graph.py` |
| `interrupt()` + `Command(resume=...)` | `clarify`, `approve_plan` in `scout/nodes.py`; `scout/runner.py` |
| Checkpointer, resume on same thread | `MemorySaver` in `graph.py`, `app.py`, `cli.py` |
| Conditional edges for both decisions | `route_after_intake`, `route_enough` |
| Jobs API as a bound `@tool` | `scout/tools.py`, `invoke_with_tools` in `llm.py` |
| Pydantic structured output | `scout/schemas.py` |
| Minimal web UI handling the pause | `app.py` |
| Deployed app | see section 10 |
| Second pause (plan approval) | `approve_plan` |
| Retries / fallback for malformed output | `scout/llm.py` |
| Two sample runs | `samples/` |

Not implemented: parallel batch analysis with the `Send` API, and long-term memory (LangGraph Store). See the write-up for why.

Job data: [Adzuna API](https://www.adzuna.com)