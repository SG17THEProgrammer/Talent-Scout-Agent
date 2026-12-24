# Talent Market Scout Agent: One-Page Write-up

**One line:** a LangGraph agent that turns "role + location" into an evidence-backed market brief. The **LLM reads text; Python does all the maths**, so every number traces back to real postings.

---

## 1. Architecture

```mermaid
flowchart LR
    I[intake] --> C{clear?}
    C -- no --> P1[/"PAUSE 1<br/>questions"/] --> I
    C -- yes --> PL[plan_search] --> P2[/"PAUSE 2<br/>approve plan"/]
    P2 --> F[fetch_agent]
    F <--> T[run_tools<br/>Adzuna @tool]
    F --> D[dedupe] --> E{enough?}
    E -- "no (max 2x)" --> B[broaden] --> F
    E -- yes --> A[analyse<br/>LLM batches] --> M[compute_metrics<br/>pure Python] --> O[assess_outlook] --> W[write_brief]
```

| Layer | Who does it | Why |
|---|---|---|
| Understanding, planning, tool choice | LLM | Language tasks |
| Reading each posting (skills, seniority, relevance) | LLM, in batches | Needs text understanding |
| Medians, quartiles, shares, counts, confidence | **Python** (`analytics.py`) | No made-up numbers; every figure maps to posting IDs |
| Outlook label | LLM judges a Python **signal panel**; rule-based baseline cross-checks | Judgement with a safety net |
| Summary, title, lead skills | LLM, **validated** against computed lists | Invented skills are dropped |

**State** (`ScoutState`, typed) in 5 groups:

| Group | Fields |
|---|---|
| Input | `role`, `location`, `details`, `country_hint` |
| Clarify loop | `assessment`, `clarification_round`, `clarifications`*, `request` |
| Fetch loop | `search_plan`, `messages`*, `raw_postings`*, `api_calls`, `fetch_rounds`, `retry_count` |
| Analysis | `postings`, `counts`, `extractions`, `analysed_ids`, `metrics`, `outlook` |
| Output + log | `brief`, `markdown`, `warnings`*, `assumptions`*, `events`*, `trace`* |

\* append-only fields with reducers (`operator.add` / `add_messages`), so nodes return partial updates.

**Why this shape:** both routing decisions are conditional edges (visible in the graph, not buried in code); the fetch loop is agent <-> tool, so the model really chooses the calls; analysis is split into small nodes so each step can be shown, tested and explained.

---

## 2. Human-in-the-loop

```mermaid
sequenceDiagram
    participant U as User / UI
    participant G as Graph (thread_id = T)
    participant CP as MemorySaver
    U->>G: invoke(role, location)
    G->>G: intake: ambiguous?
    G-->>CP: interrupt(questions) saves state
    CP-->>U: paused: show 1-3 questions
    U->>G: Command(resume=answers), same thread T
    G->>G: intake re-checks, plan_search
    G-->>CP: interrupt(plan) saves state
    U->>G: Command(resume=edited plan)
    G->>G: fetch, analyse, brief
    G-->>U: final brief
```

| Pause | When | What you can do | Skipped when |
|---|---|---|---|
| **1. Clarify** | Request is vague ("Engineer, Texas") | Answer 1-3 questions | Request is clear |
| **2. Approve plan** | Before any Jobs API call | Edit titles, location, date window | `REQUIRE_PLAN_APPROVAL=0` |

**How resume works:** `interrupt()` stores a payload in the checkpoint and halts. `Command(resume=value)` on the **same `thread_id`** re-enters that node, and `interrupt()` now returns `value`. The node re-runs from its first line, so nothing before `interrupt()` has side effects. Vague answers are re-checked, with at most 2 rounds before proceeding with a recorded assumption.

---

## 3. Failure modes (honest)

| What goes wrong | Why | Mitigation / status |
|---|---|---|
| Few skills per posting | Adzuna returns **truncated** snippets | Shares computed only over postings that name a skill; counts shown. Not solvable with this API |
| Pay stats rest on few postings | Most ads hide pay; predicted salaries excluded | Disclosure rate shown; no band under 5 figures; confidence drops |
| Sample is not the whole market | Free-tier caps; Adzuna returns best matches first | Brief states total matches vs fetched vs analysed |
| Broaden can drift | Model may pick a neighbouring role or wider area | Prompt forbids role drift; drift is flagged in assumptions |
| LLM drops valid titles | Relevance judged from title + short snippet | Visible in the analyse step; loose pre-filter before it |
| Outlook is demand-side only | Candidate supply is not in the data | Confidence is based on demand ; baseline cross-check shown |
| Run-to-run variation | Gemini is non-deterministic | Approved plan fixes location and dates; Adzuna responses cached 24h |
| Paused run lost on restart | `MemorySaver` lives in memory | Documented; swap for SQLite/Postgres checkpointer |
| Period guess for pay (hourly vs yearly) | Heuristic thresholds | Count of guessed figures reported; confidence downgraded |

---

## 4. What's next

| Priority | Item | Benefit |
|---|---|---|
| 1 | Persistent checkpointer (SQLite/Postgres) | Resume paused runs after restart; real deployment |
| 2 | Full job descriptions (a source without truncation) | Reliable skill shares |
| 3 | Parallel batch analysis with `Send` | Faster on paid tiers; skipped now because free-tier RPM makes it pointless |
| 4 | Long-term memory (LangGraph Store) | Remember currency, country, past plans |
| 5 | Supply-side signal (candidate counts) | Outlook with real confidence |
| 6 | Evaluation set (labelled postings) | Measure relevance and skill-extraction accuracy |