# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request (for example *"Data Analyst, Bangalore"*) into an
evidence-backed **talent market brief**: how many jobs are open, what they pay, which skills and experience employers ask for,
and how much employers are competing for the same talent. Every number is computed in Python from real Adzuna postings
and links back to the postings behind it.

| | |
|---|---|
| Live app | https://talent-scout-agent-shray-gupta.streamlit.app/ |
| Code | https://github.com/SG17THEProgrammer/Talent-Scout-Agent |
| Write-up (1 page) | [WRITEUP.md](WRITEUP.md) |
| Every design decision, with the alternative rejected | [Key_Decisions.md](Key_Decisions.md) |
| Sample runs | [`samples/`](samples/) |
| Jobs data | [Adzuna API](https://www.adzuna.com) (free key) |
| LLMs | Google Gemini (primary), Groq (automatic fallback), both free tier |
| UI | Streamlit, plus a command-line runner |

---

## Table of contents

1. [What it does](#1-what-it-does)
2. [Architecture](#2-architecture)
3. [Who does what: LLM vs Python](#3-who-does-what-llm-vs-python)
4. [State](#4-state)
5. [Human-in-the-loop](#5-human-in-the-loop)
6. [How the data flows](#6-how-the-data-flows)
7. [Confidence tags and competition for talent](#7-confidence-tags-and-competition-for-talent)
8. [Failure handling](#8-failure-handling)
9. [Storage](#9-storage)
10. [Setup](#10-setup)
11. [Run it](#11-run-it)
12. [Configuration](#12-configuration)
13. [Project structure](#13-project-structure)
14. [Edge cases](#14-edge-cases)
15. [Tests](#15-tests)
16. [Deploy](#16-deploy)
17. [Known limitations](#17-known-limitations)
18. [Assessment checklist](#18-assessment-checklist)

---

## 1. What it does

```mermaid
flowchart LR
    A["Hiring request<br/>role + location"] --> B["Clarify<br/>pause if vague"]
    B --> C["Plan + approve<br/>pause to edit"]
    C --> D["Fetch ALL postings<br/>Adzuna, last 14 days"]
    D --> E["Clean<br/>dedupe + title relevance"]
    E --> F["Read<br/>LLM, parallel batches"]
    F --> G["Count<br/>pure Python"]
    G --> H["Brief<br/>JSON + Markdown + UI"]
```

**Input:** a role, a location and optional details (seniority, remote or on-site, country).

**Output:** a market brief as JSON, Markdown and an answer-first web page:

| Section | Content |
|---|---|
| Verdict | **Competition for talent**: Favourable / Competitive / Hard to fill, one-line reason, confidence |
| Headline numbers | Relevant postings, employers hiring, share posted in the last 7 days, typical pay (middle 50%) |
| Charts | Top skills, experience asked (0-2, 3-5, 6+ years), top hiring employers |
| Recommendations | Job title, salary band, experience to ask for, skills to lead with, **sample job description** |
| Caveats | Plain-language limits to read before sharing |
| Insights | Each finding with a **confidence tag**, the **number of postings** behind it and links to those postings |
| Run notes | Questions asked and answered, postings funnel, assumptions, warnings, models used |

> The agent has **no candidate-supply data**. "Competition for talent" is judged from job ads only, and the brief says so.

---

## 2. Architecture

```mermaid
flowchart TD
    start(["START"]) --> intake["intake<br/>LLM clarity check"]
    intake --> clear{"Request clear?"}
    clear -- "no" --> clarify[/"clarify<br/>PAUSE 1: 1-3 questions"/]
    clarify --> intake
    clear -- "yes" --> plan["plan_search<br/>LLM: titles, location, region"]
    plan --> approve[/"approve_plan<br/>PAUSE 2: approve or edit"/]
    approve --> agent["fetch_agent<br/>LLM picks searches, tool calling"]
    agent -- "tool calls" --> tools["run_tools<br/>Python pages through ALL results"]
    tools -- "titles still pending" --> agent
    tools -- "all titles done or quota stop" --> store
    agent -- "no calls left" --> store
    store["store_raw<br/>untouched Adzuna copy"] --> dedupe["dedupe<br/>strict rules"]
    dedupe --> relevance["relevance<br/>LLM judges unique titles"]
    relevance --> enough{"Enough postings?"}
    enough -- "no, retries left, max 2" --> broaden["broaden<br/>synonyms, then wider place"]
    broaden --> agent
    enough -- "yes, or retries used, or quota hit" --> dispatch["extract_dispatch"]
    dispatch ==> batch["extract_batch x N<br/>parallel, LangGraph Send"]
    batch --> employers["merge_employers"]
    employers --> metrics["compute_metrics<br/>pure Python, ALL postings"]
    metrics --> outlook["assess_outlook<br/>LLM judges, rules only flag"]
    outlook --> brief["write_brief<br/>Pydantic MarketBrief"]
    brief --> done(["END"])

    classDef pause fill:#fde68a,stroke:#b45309,color:#000
    classDef llm fill:#c7d2fe,stroke:#4338ca,color:#000
    classDef py fill:#bbf7d0,stroke:#15803d,color:#000
    class clarify,approve pause
    class intake,plan,agent,relevance,batch,outlook llm
    class tools,store,dedupe,metrics,dispatch py
```

Yellow = human pause. Blue = LLM does the work. Green = plain Python.

**The two routing decisions are conditional edges in the graph (not buried in node code):**

| Decision | Edge function | Yes | No |
|---|---|---|---|
| Request clear? | `route_after_intake` | plan | pause and ask, then re-check (max 2 rounds) |
| Enough postings? (at least `MIN_POSTINGS`) | `route_enough` | analyse | broaden and fetch again, **at most 2 times**, then continue and say so |

Two more conditional edges drive the fetch loop (`route_after_agent`, `route_after_tools`) and one fans out the parallel reading (`fan_out_extract`).

| Node | Type | What it does |
|---|---|---|
| `intake` | LLM + guards | Reads the request, decides clear or ambiguous, defaults the country to India |
| `clarify` | **pause 1** | `interrupt()` with 1-3 questions, resumes with the answers |
| `plan_search` | LLM | 2-4 title variants, location, spelling alternates, wider region |
| `approve_plan` | **pause 2** | User edits titles, location or window (1-20 days) before any API call |
| `fetch_agent` | LLM tool calling | The model chooses the searches by calling the `search_jobs` tool |
| `run_tools` | Python | Forces country, place and window, reads Adzuna's `count`, fetches every page |
| `store_raw` | Python | Saves every Adzuna field untouched |
| `dedupe` | Python | Removes true duplicates only |
| `relevance` | LLM | Judges each unique title as same / adjacent / unrelated |
| `broaden` | LLM + Python | Title synonyms, then city to region to country. Never widens the date window |
| `extract_dispatch` / `extract_batch` | LLM, parallel | Reads **every** kept posting in batches: skills, years of experience, seniority, work mode |
| `merge_employers` | Python + LLM | Merges employer name variants |
| `compute_metrics` | Python | All statistics, signal panel, coverage |
| `assess_outlook` | LLM + rules | Label from the signal panel; rule check only flags disagreement |
| `write_brief` | Python + LLM | Assembles the validated brief; LLM writes summary, title and sample job description text |

---

## 3. Who does what: LLM vs Python

```mermaid
flowchart LR
    subgraph LLM["LLM reads and judges language"]
        L1["Is the request clear?"]
        L2["Plan titles and place"]
        L3["Choose searches (tool calling)"]
        L4["Title relevance"]
        L5["Skills, years, level, work mode per posting"]
        L6["Merge employer names (top 20)"]
        L7["Competition label + reason"]
        L8["Summary, title, sample JD wording"]
    end
    subgraph PY["Python counts and enforces"]
        P1["Paging, quota, window, country"]
        P2["Dedupe"]
        P3["Counts, shares, freshness"]
        P4["Pay: yearly conversion, quartiles"]
        P5["Skill counting once per posting"]
        P6["Confidence tags"]
        P7["Validate LLM output against computed lists"]
        P8["Every number in the JD and brief"]
    end
    LLM --> PY
```

Rule of thumb: **the LLM reads text; Python does all the maths.** The LLM never produces a number that ends up in the brief.

---

## 4. State

`ScoutState` (`scout/state.py`) is a typed dict. Nodes return **partial updates**. Fields marked with a reducer append instead of overwrite.

| Group | Fields |
|---|---|
| Input | `role`, `location`, `details`, `country_hint` |
| Clarify loop | `assessment`, `clarification_round`, `clarifications`*, `request` |
| Plan + fetch loop | `search_plan`, `messages`*, `raw_postings`*, `raw_postings_stored`, `api_calls`, `adzuna_totals`*, `searched`*, `fetch_rounds`, `retry_count`, `quota_status`, `partial` |
| Cleaned set | `postings`, `counts`, `title_verdicts`, `dropped_titles`, `preview` |
| Analysis | `extractions`*, `employer_map`, `metrics`, `outlook` |
| Output | `brief`, `markdown` |
| Bookkeeping | `assumptions`*, `warnings`*, `models_used`*, `trace`*, `events`* |

\* reducer fields (`operator.add`, or `add_messages` for `messages`). Parallel `extract_batch` branches all append to `extractions` safely because of this.

---

## 5. Human-in-the-loop

```mermaid
sequenceDiagram
    participant U as User / UI
    participant G as Graph (thread_id = T)
    participant CP as MemorySaver
    U->>G: invoke(role, location)
    G->>G: intake: is the request clear?
    G-->>CP: interrupt(questions) saves state
    CP-->>U: PAUSE 1: show 1-3 questions
    U->>G: Command(resume=answers), same thread T
    G->>G: intake re-checks, then plan_search
    G-->>CP: interrupt(plan) saves state
    CP-->>U: PAUSE 2: show the search plan
    U->>G: Command(resume=edited plan), same thread T
    G->>G: fetch, clean, read, count, brief
    G-->>U: final brief
```

| Pause | When | You can | Skipped when |
|---|---|---|---|
| **1. Clarify** | Request is vague ("Engineer, Texas") | Answer 1-3 questions. A vague answer is re-checked (max 2 rounds), then the agent proceeds with a recorded assumption | Request is clear |
| **2. Approve plan** | Before any Jobs API call | Edit titles, location, window (1-20 days) | `REQUIRE_PLAN_APPROVAL=0` |

**How resume works:** `interrupt()` stores its payload in the checkpoint and halts. `Command(resume=value)` on the **same `thread_id`** re-enters that node and `interrupt()` returns `value`. The node re-runs from its first line, so nothing before `interrupt()` has side effects.

```mermaid
stateDiagram-v2
    [*] --> running
    running --> paused: interrupt()
    paused --> running: Command(resume)
    running --> finished: brief written
    running --> error: exception (steps so far are kept)
    finished --> [*]
```

---

## 6. How the data flows

### 6.1 Fetching: count-driven, quota-aware

```mermaid
flowchart TD
    A["Tool call for title X"] --> B["Page 1: read Adzuna count"]
    B --> C{"0 results and a location was set?"}
    C -- "yes" --> D["Try alternate spellings, e.g. Gurugram to Gurgaon"] --> E
    C -- "no" --> E{"All pages fetched? pages = ceil of count / 50"}
    E -- "no" --> F{"Daily quota or safety ceiling hit?"}
    F -- "no" --> G["Fetch next page"] --> E
    F -- "yes" --> H["Stop, keep what we have, mark run PARTIAL"]
    E -- "yes" --> I["Title done"]
```

The model picks **which titles** to search. Python decides country, place, window, sort order and paging, so the model cannot skip pages or widen the window.

### 6.2 Broaden ladder (at most twice, window never widened)

```mermaid
flowchart LR
    S["Search: city, last 14 days"] --> Q{"Relevant postings >= 30?"}
    Q -- "yes" --> OK["Continue"]
    Q -- "no" --> R1["Retry 1: LLM title synonyms + city to region"]
    R1 --> Q2{"Enough now?"}
    Q2 -- "yes" --> OK
    Q2 -- "no" --> R2["Retry 2: whole country"]
    R2 --> OK2["Continue with what we have, say so in the brief"]
```

### 6.3 Postings funnel (real numbers from the Data Analyst, Bangalore sample)

```mermaid
flowchart LR
    A["1,200 fetched<br/>all pages, 3 titles"] --> B["739 unique<br/>after dedupe"] --> C["569 relevant<br/>after title verdicts"] --> D["569 read by the LLM<br/>no sampling"]
```

### 6.4 Dedupe: strict on purpose

```mermaid
flowchart TD
    P["Posting"] --> A{"Same Adzuna id as one already kept?"}
    A -- "yes" --> X["Duplicate: removed"]
    A -- "no" --> B{"Same title + employer + location + posting DATE<br/>and near-identical text?"}
    B -- "yes" --> X
    B -- "no" --> K["Kept"]
    K --> R{"Same title + employer + location on a different date?"}
    R -- "yes" --> RP["Kept and counted as a repost"]
```

Genuine multiple openings are never collapsed.

### 6.5 Skills, counted once per posting

```mermaid
flowchart LR
    A["LLM names skills<br/>per posting"] --> B["Python merges spellings<br/>Postgres = PostgreSQL"]
    B --> C["Vocabulary:<br/>skills named by 2+ postings"]
    C --> D["Python scans ALL analysed texts<br/>for each vocabulary skill"]
    D --> E["Count once per posting"]
```

### 6.6 Pay

```mermaid
flowchart TD
    A["Posting salary_min / salary_max"] --> B{"Site-estimated (predicted)?"}
    B -- "yes" --> X["Excluded, counted separately"]
    B -- "no" --> C["Mid-point to a yearly figure<br/>hourly x 2080, monthly x 12 (heuristic)"]
    C --> D{"8 or more figures?"}
    D -- "yes" --> E["Drop outliers (IQR rule)"] --> F
    D -- "no" --> F["Typical range = 25th-75th percentile, median, full spread"]
    F --> G{"5 or more figures?"}
    G -- "yes" --> H["Salary band recommended"]
    G -- "no" --> I["No band, note says why"]
```

---

## 7. Confidence tags and competition for talent

### 7.1 Insight confidence (set in `scout/analytics.py`)

```mermaid
flowchart TD
    N["n postings behind the number"] --> M{"95% margin of error"}
    M -- "within 10 points<br/>about 97+ postings" --> H["High"]
    M -- "within 20 points<br/>about 25+ postings" --> Me["Medium"]
    M -- "wider" --> L["Low"]
    H --> C{"Coverage below 50%?"}
    Me --> C
    C -- "yes" --> D["Lower one level"]
    C -- "no" --> K["Keep"]
```

| Type of claim | Rule |
|---|---|
| Estimate (median pay, mixes) | Margin of error for *k* postings, lowered one level if coverage is under 50%. Lowered again if more than 30% of pay figures needed a guessed period |
| Share ("X of N postings") | Low if N is under 10 or X is under 3; otherwise margin of error for that share |
| Volume (counts) | By how much of Adzuna's match count we fetched: 90%+ High, 50%+ Medium, else Low |

The cutoffs are chosen, stated here, and meant to be tuned on test runs.

### 7.2 Competition for talent (the "hiring outlook")

```mermaid
flowchart LR
    M["Python metrics over ALL postings"] --> SP["Signal panel<br/>26 signals, null if too little data"]
    SP --> L["LLM: pick label, reason, cite signals"]
    SP --> R["Rule check:<br/>competition points + scarcity points"]
    L --> C{"Same label?"}
    R --> C
    C -- "yes" --> K["Confidence from the evidence"]
    C -- "no" --> W["Warning shown, confidence lowered one level<br/>LLM label stands"]
```

Rule check (flag only, never decides):

| Points | One point each |
|---|---|
| Competition | 100 or more postings; 40 or more employers; 50% or more posted in the last 7 days |
| Scarcity | 40%+ stale; 30%+ reposted; 30%+ heavy skill stacks (6+ skills); 40%+ senior or 6+ years; pay spread 0.6+ |

Label: scarcity 3+ = Hard to fill; else competition 2+ or scarcity 2+ = Competitive; else Favourable.

Outlook confidence starts from the margin of error for the posting count, then drops one level for each weakness: coverage under 50%, little usable text, search widened to the whole country, LLM and rule check disagree.

---

## 8. Failure handling

```mermaid
flowchart TD
    A["Any LLM call"] --> B{"Provider 1: Gemini"}
    B -- "valid structured output" --> Z["Return"]
    B -- "empty or malformed" --> C["Retry once with a hint, up to LLM_ATTEMPTS"]
    C --> B
    B -- "429 rate limit" --> W["Back off, retry"] --> B
    B -- "auth error or attempts used" --> D{"Provider 2: Groq"}
    D -- "valid" --> Z
    D -- "fails" --> E["LLMUnavailable"]
    E --> F["The node degrades with a warning,<br/>the run keeps going"]
```

Pydantic validation runs **inside** the retry loop, so malformed output is retried like any other failure. A shared, thread-safe limiter paces requests per minute and tokens per minute for both providers, including the parallel batches.

| If this fails | The run still produces |
|---|---|
| Intake LLM | The request as typed |
| Plan LLM | A default plan (your role, your location) |
| Tool-calling LLM | The planned searches, run directly |
| Relevance LLM | All titles kept, unfiltered |
| An extraction batch | Pay and demand numbers for those postings (no skills) |
| Employer merge LLM | Spelling and fuzzy matching only |
| Outlook LLM | The rule-based label |
| Narrative LLM | A template summary and the most common title |
| Sample JD LLM | Skills, experience and pay lines only |
| Adzuna error | Error returned to the agent as data, shown in warnings |
| Adzuna quota | Partial results, labelled partial |
| Zero postings | A Low-confidence brief with a placeholder label clearly marked as not evidence-based |

---

## 9. Storage

One SQLite file, `.data/scout.db`, holds history and all caches. Each posting is stored **once**; runs only link to it.

```mermaid
erDiagram
    runs ||--o{ events : "steps"
    runs ||--o{ clarifications : "questions + answers"
    runs ||--o{ employer_map : "name merges"
    runs ||--o{ dropped_titles : "unrelated titles"
    runs ||--o{ run_postings : "fetched / kept"
    job_postings ||--o{ run_postings : "stored once"
    job_postings ||--o| extraction_cache : "read once"
    runs {
        text id PK
        text status
        text brief_json
    }
    job_postings {
        text posting_id PK
        text data_json
    }
    run_postings {
        text run_id
        text posting_id
        int kept
    }
    extraction_cache {
        text posting_id PK
        text data_json
    }
    api_cache {
        text key PK
        blob data
    }
    quota_usage {
        text day PK
        int calls
    }
```

| Table | What it holds | Cleanup |
|---|---|---|
| `runs`, `events`, `clarifications`, `employer_map`, `dropped_titles` | One run (small) | Deleted with the run |
| `job_postings` | Raw Adzuna record, **once per posting** | Removed when no run uses it |
| `run_postings` | Links only: which run fetched or kept which posting | Deleted with the run |
| `extraction_cache` | The LLM's reading of a posting, reused across runs | Removed with its posting |
| `api_cache` | Adzuna pages (compressed raw results), 24h | Expires after `CACHE_TTL_HOURS` |
| `quota_usage` | Adzuna calls per UTC day | Kept 7 days |

```mermaid
flowchart LR
    A["App starts"] --> B["Delete runs older than RETENTION_DAYS<br/>(0 = keep forever)"]
    B --> C["Delete expired api_cache,<br/>postings no run uses,<br/>orphan extraction cache,<br/>old quota rows"]
```

### Admin-only controls

Storage tools, run delete buttons and "Save as sample" are for the developer only. They are shown **only when `ADMIN_MODE=1`**, which you set in your **local** `.env` and never on the deployed app.

```mermaid
flowchart LR
    E["ADMIN_MODE"] -- "1 (local .env)" --> A["Storage panel, delete runs, save sample"]
    E -- "unset (deployed)" --> V["Visitor view: run, history, open, download"]
```

---

## 10. Setup

**Prerequisites:** Python 3.10+ and Git.

```bash
git clone https://github.com/SG17THEProgrammer/Talent-Scout-Agent
cd Talent-Scout-Agent

python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows

pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

Get free keys and put them in `.env`:

| Key | Where | Used for |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | https://developer.adzuna.com | Job postings |
| `GOOGLE_API_KEY` | https://aistudio.google.com/apikey | Gemini (primary LLM) |
| `GROQ_API_KEY` | https://console.groq.com/keys | Groq (fallback LLM) |

At least one LLM key is needed. Both together enable automatic fallback. Check the exact Gemini model name in AI Studio and set `GEMINI_MODEL` if you want a different one. Keys live in `.env` and are never committed.

---

## 11. Run it

**Web UI**

```bash
streamlit run app.py
```

```mermaid
flowchart LR
    A["Sidebar: role, location,<br/>country, details"] --> B["Run agent"]
    B --> C{"Vague?"}
    C -- "yes" --> D["Answer questions<br/>Submit and resume"]
    C -- "no" --> E
    D --> E["Review plan<br/>Approve and fetch"]
    E --> F["Live steps + progress<br/>Reading postings 120 of 569"]
    F --> G["Answer-first brief"]
    G --> H["Collapsed: confidence, insights,<br/>dropped titles, trace, evidence, downloads"]
```

The history page lists past runs with IST time first and UTC underneath. Open a run to see its brief, or download `brief.json` and `brief.md`.

**Command line** (used for the sample runs)

```bash
# Clear request: goes straight through (you only approve the plan)
python -m scout.cli --role "Data Analyst" --location "Bangalore" --out samples/data-analyst-bangalore-1

# Ambiguous request: triggers the clarifying pause
python -m scout.cli --role "Engineer" --location "Texas" --out samples/engineer-texas-1
```

The CLI prints each step, asks the clarifying questions and the plan approval in the terminal, and writes `brief.json`, `brief.md` and `questions.json`.

**Troubleshooting**

| Symptom | Cause and fix |
|---|---|
| Admin controls show even though `.env` says off | A stale `ADMIN_MODE` in your terminal or Windows environment overrides `.env` (`load_dotenv` never overrides existing variables). Clear it, open a **new** terminal, run again |
| "Adzuna daily limit reached" | Free-tier quota. The brief is labelled partial. Try again tomorrow, or raise `ADZUNA_DAILY_QUOTA` if your plan allows |
| Run paused, then the app restarted | The checkpointer is in memory, so the paused run cannot be resumed. Start it again |
| Big runs take minutes | Free-tier LLM request limits pace the parallel batches. Progress is shown live |

---

## 12. Configuration

All settings live in `scout/config.py` and can be overridden with environment variables (`.env` locally, **Secrets** on Streamlit Cloud).

| Variable | Default | Meaning |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | none | Adzuna credentials (required) |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY`, `GROQ_API_KEY` | none | LLM keys |
| `GEMINI_MODEL`, `GROQ_MODEL` | `gemini-3.1-flash-lite`, `openai/gpt-oss-120b` | Primary and fallback models |
| `GEMINI_RPM`, `GROQ_RPM` | 10, 20 | Requests per minute (free-tier pacing) |
| `GEMINI_TPM`, `GROQ_TPM` | 250000, 8000 | Tokens per minute |
| `LLM_ATTEMPTS` | 3 | Attempts per provider before falling back |
| `LLM_CONCURRENCY` | 3 | Parallel branches allowed at once |
| `ADZUNA_DAILY_QUOTA` | 500 | Calls per UTC day, tracked in SQLite. Set from your dashboard |
| `ADZUNA_PER_MINUTE` | 25 | In-process throttle |
| `MAX_DAYS_OLD` | 14 | Default date window. Never widened on broaden |
| `MAX_DAYS_OLD_CEILING` | 20 | The most the user may raise the window to |
| `MAX_POSTINGS_CEILING` | 3000 | Safety ceiling. When hit, the brief is labelled partial |
| `BATCH_SIZE` | 30 | Postings per LLM reading call. Raise to 40-60 if you only rely on Gemini |
| `MIN_POSTINGS` | 30 | Below this the search is broadened |
| `REQUIRE_PLAN_APPROVAL` | 1 | `0` skips the second pause |
| `DEFAULT_COUNTRY` | `in` | Country used when none is stated |
| `CACHE_TTL_HOURS` | 24 | How long Adzuna pages are cached |
| `RETENTION_DAYS` | 30 | Runs older than this are deleted at startup (0 = keep) |
| `ADMIN_MODE` | 0 | `1` shows storage, delete and save-sample controls. **Local `.env` only** |
| `DB_PATH` | `.data/scout.db` | The SQLite file |

Fixed by the assessment: at most **2** broaden retries (`MAX_BROADEN_RETRIES`).

---

## 13. Project structure

```
app.py                  Streamlit UI (pauses, live steps, answer-first brief, evidence, history)
check_cache.py          Quick manual check that the Adzuna cache works
scout/
  graph.py              StateGraph: nodes, edges, the conditional routing decisions
  state.py              Typed graph state (ScoutState), field by field
  nodes.py              All nodes: intake ... write_brief
  tools.py              search_jobs: the Adzuna @tool (retries, cache, quota, normalisation)
  llm.py                Gemini -> Groq fallback, pacing, retries, validated structured output
  schemas.py            Pydantic models (LLM-facing schemas and the final MarketBrief)
  analytics.py          Pure-Python statistics, confidence rules, signal panel, rule-based baseline
  render.py             MarketBrief -> Markdown
  runner.py             Stream / pause-detect / resume helpers shared by CLI and UI
  history.py            SQLite: run history, postings, caches, quota
  cli.py                Command-line runner
  config.py             All settings
tests/                  Offline tests (fake LLM, mocked HTTP), no keys needed
samples/                Saved sample runs (brief.json, brief.md, questions.json)
README.md  Key_Decisions.md  WRITEUP.md  .env.example  requirements.txt
```

---

## 14. Edge cases

| Case | How it is handled |
|---|---|
| **More than 200 postings** | Every posting is fetched (all pages) and **every** kept posting is read, in parallel batches of `BATCH_SIZE`. No sampling. A safety ceiling (`MAX_POSTINGS_CEILING`) flags the brief as partial |
| **Niche role / small location** | Under `MIN_POSTINGS` relevant postings: broaden up to 2 times (synonyms and region, then whole country), then continue and say so. Alternate place spellings (Gurugram to Gurgaon) are tried when a place returns 0. Small samples give null signals and Low confidence |
| **Vague request or vague answer** | LLM clarity check plus guards (empty role or location). Up to 2 clarify rounds, then proceed with the best interpretation and record the assumption |
| **Missing or inconsistent pay** | Predicted salaries excluded, hourly and monthly converted to yearly with a documented heuristic, IQR outlier trim, disclosure rate always shown. No band with fewer than 5 figures |
| **API limits, timeouts, errors** | Retry with backoff and `Retry-After` on 429 and 5xx, stop on 401/403, daily quota tracker, cache, errors returned to the agent as data. Quota hit gives a partial brief |
| **LLM failures or malformed output** | Retry with a hint, fall back to the next provider, then degrade (see section 8) |
| **No postings at all** | A brief is still produced: Low confidence and a placeholder label marked not evidence-based |

---

## 15. Tests

```bash
pytest -q
```

All tests run **offline** (fake LLM, mocked HTTP, a throw-away database per test, test settings pinned in `tests/conftest.py`):

| Area | Covered |
|---|---|
| Graph | Clear request skips the pause; ambiguous request pauses and resumes on the same thread; plan-approval pause and edit; broaden at most twice; zero postings still gives a brief; quota hit marks partial; all postings read, no sampling; all LLMs down degrades; Jobs API error does not crash |
| LLM layer | Malformed output retried, then fallback provider, then `LLMUnavailable` |
| Tool | Retry on 429, auth failure is fatal data not an exception, cache prevents a second call, quota stops before the network |
| Analytics | Skill spelling merge, once per posting, pay normalisation and predicted excluded, confidence margins, employer name merge, demand stats |
| Storage | Run history round trip, postings stored once and purged with their run |

---

## 16. Deploy

Streamlit Community Cloud:

1. Push the repo to GitHub (public). Confirm `.env` is **not** committed.
2. https://share.streamlit.io, **New app**, pick the repo, main file `app.py`.
3. **Advanced settings, Secrets**:

   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   GROQ_API_KEY = "..."
   ```

   Do **not** add `ADMIN_MODE`. It defaults to off, so visitors never see admin controls.
4. Deploy. Secrets are exposed as environment variables.

Cloud notes: the disk is reset when the container is replaced, so history and cache are not permanent there. All visitors share one run history.

---

## 17. Known limitations

- Adzuna returns **truncated descriptions**, so skills and experience are minimums. Many postings name none, and the brief says how many.
- Most ads hide pay (3% in one sample, 12% in another). Pay statistics often rest on few postings, and period conversion (hourly or monthly to yearly) is a heuristic.
- **Competition for talent is demand-side only.** Candidate supply is not measured, and the rule check is a flag, not a measurement.
- Relevance is judged from the **title only**, so it can drop a valid neighbouring title or keep an adjacent one. Dropped titles are visible in the UI.
- Broadened searches can drift from the requested place (the Gurugram sample widened to all of India). This is flagged in the brief.
- Skill names are noisy: generic terms such as "AI" and "cloud" can appear as skills, and non-alias spellings are case-sensitive (`cloud` and `Cloud` can appear separately).
- Adzuna's real page depth and free-tier daily limit are configured, not verified for every account. If they differ, results are labelled partial.
- Gemini is not deterministic, so wording and sometimes search choices differ between runs. The approved plan and the caches reduce this.
- The checkpointer is in memory: a paused run cannot be resumed after a server restart.
- On the deployed app, history is shared by all visitors and the disk is not permanent.

---

## 18. Assessment checklist

| Requirement | Where |
|---|---|
| LangGraph `StateGraph` with typed state | `scout/state.py`, `scout/graph.py` |
| `interrupt()` + `Command(resume=...)` | `clarify`, `approve_plan` in `scout/nodes.py`; `scout/runner.py` |
| Checkpointer, resume on the same thread | `MemorySaver` in `graph.py`, `app.py`, `cli.py` |
| Conditional edges for both decisions | `route_after_intake`, `route_enough` |
| Jobs API as a bound `@tool` | `scout/tools.py`, `invoke_with_tools` in `llm.py` |
| Pydantic structured output | `scout/schemas.py` |
| Minimal web UI handling the pause | `app.py` |
| Deployed app | section 16 and the link at the top |
| Second pause (approve or edit the plan) | `approve_plan` |
| Parallel batch analysis with `Send` | `fan_out_extract`, `extract_batch` |
| Retries or fallback for malformed output | `scout/llm.py` |
| Samples: clear and ambiguous | `samples/data-analyst-bangalore-1/`, `samples/full-stack-dev-gurugram-1/`, `samples/engineer-texas-1/` |
| Write-up | [WRITEUP.md](WRITEUP.md) |

Not implemented (stretch): long-term memory with a LangGraph `Store`.

Job data: [Adzuna API](https://www.adzuna.com)