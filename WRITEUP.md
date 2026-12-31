# Talent Market Scout Agent: One-Page Write-up

**One line:** a LangGraph agent that turns "role + location" into an evidence-backed market brief. The **LLM reads text; Python does all the maths**, so every number traces back to real postings.

Code: https://github.com/SG17THEProgrammer/Talent-Scout-Agent · Live: https://talent-scout-agent-shray-gupta.streamlit.app/ · Details: [Key_Decisions.md](Key_Decisions.md), [README.md](README.md)

---

## 1. Architecture

```mermaid
flowchart LR
    I["intake<br/>LLM"] --> C{"clear?"}
    C -- "no" --> P1[/"PAUSE 1<br/>questions"/] --> I
    C -- "yes" --> PL["plan_search<br/>LLM"] --> P2[/"PAUSE 2<br/>approve plan"/]
    P2 --> F["fetch_agent<br/>LLM tool calling"]
    F <--> T["run_tools<br/>Python, all pages"]
    F --> D["store_raw + dedupe<br/>+ relevance"]
    D --> E{"enough?"}
    E -- "no, max 2x" --> B["broaden"] --> F
    E -- "yes" --> X["extract_batch x N<br/>parallel Send"]
    X --> M["compute_metrics<br/>pure Python"] --> O["assess_outlook<br/>LLM + rule flag"] --> W["write_brief<br/>Pydantic"]

    classDef pause fill:#fde68a,stroke:#b45309,color:#000
    class P1,P2 pause
```

| Layer | Who | Why |
|---|---|---|
| Understanding, planning, tool choice | LLM | Language tasks |
| Title relevance, reading each posting (skills, years, level, work mode) | LLM, in parallel batches | Needs text understanding |
| Counts, shares, medians, quartiles, freshness, confidence tags | **Python** (`analytics.py`) | No made-up numbers; each maps to posting IDs |
| Competition-for-talent label | LLM judges a Python **signal panel**; a rule check only flags disagreement | Judgement with a safety net |
| Summary, title, sample job description | LLM wording, **validated** against computed lists; Python adds all numbers | Invented skills and figures are dropped |

**State** (`ScoutState`, typed), 7 groups: input, clarify loop, plan and fetch loop, cleaned set, analysis, output, bookkeeping. List fields use reducers (`operator.add`, `add_messages`), so nodes return partial updates and parallel branches append safely.

**Why this shape:** both routing decisions are conditional edges you can see in the graph; fetching is a real agent and tool loop, so the model chooses the searches while Python enforces country, place, window and paging; small nodes mean each step can be shown, tested and explained.

**What makes the numbers trustworthy:** every Adzuna page is fetched by Adzuna's own count (no cap, no sampling), every kept posting is read, duplicates are removed only on a strict rule, and the brief shows the funnel (fetched, unique, relevant, read).

---

## 2. Human-in-the-loop

```mermaid
sequenceDiagram
    participant U as User / UI
    participant G as Graph (thread T)
    participant CP as MemorySaver
    U->>G: invoke(role, location)
    G-->>CP: interrupt(questions)
    CP-->>U: PAUSE 1: 1-3 questions
    U->>G: Command(resume=answers)
    G-->>CP: interrupt(plan)
    CP-->>U: PAUSE 2: approve or edit plan
    U->>G: Command(resume=edited plan)
    G-->>U: brief
```

| Pause | When | You can | Skipped when |
|---|---|---|---|
| **1. Clarify** | Vague request ("Engineer, Texas") | Answer 1-3 questions; vague answers are re-checked, max 2 rounds | Request is clear |
| **2. Approve plan** | Before any Jobs API call | Edit titles, location, window | `REQUIRE_PLAN_APPROVAL=0` |

**Resume:** `interrupt()` saves a payload in the checkpoint and halts. `Command(resume=value)` on the **same `thread_id`** re-enters that node and `interrupt()` returns `value`. The node re-runs from its first line, so nothing before `interrupt()` has side effects.

---

## 3. Failure modes (honest)

| What goes wrong | Why | Status |
|---|---|---|
| Few skills per posting | Adzuna returns **truncated** text | Shares are computed only over postings that name a skill, and the counts are shown. Not solvable with this API |
| Pay figures rest on few postings (3% and 12% disclosure in the two samples) | Most ads hide pay; predicted salaries are excluded | Disclosure rate shown, no band under 5 figures, confidence drops |
| Competition for talent is demand-side only | No candidate-supply data in job ads | Stated in the verdict and the caveats; rule check is a flag, not evidence |
| Relevance judged from the **title only** | Cheap and consistent, but blind to context | Dropped titles are visible so the user can disagree |
| Broadening can drift | Whole-country search in the sample runs | Flagged in assumptions; confidence lowered |
| Noisy skill names | Generic terms ("AI", "cloud") and case variants (`cloud` and `Cloud`) | Known gap; alias merging is only for tool names |
| Pay period is guessed (hourly vs yearly) | Heuristic thresholds | Number of guessed figures reported; confidence downgraded |
| Adzuna depth and daily limit not verified for every account | Free-tier details can differ | Quota stop gives a clearly labelled **partial** brief |
| Run-to-run variation | Gemini is not deterministic | Approved plan fixes place and window; pages and readings are cached |
| Big runs take minutes | Free-tier LLM request limits | Shared limiter, live progress shown |
| Paused run lost on restart | `MemorySaver` is in memory | Documented; swap for a SQLite or Postgres checkpointer |
| Deployed history is shared and not permanent | No login; ephemeral disk | Admin tools hidden by `ADMIN_MODE`; documented |

---

## 4. What's next

| Priority | Item | Benefit |
|---|---|---|
| 1 | Persistent checkpointer (SQLite or Postgres) | Resume paused runs after a restart; real deployment |
| 2 | Compare repeat runs to see which ads disappeared | A real hard-to-fill signal (raw postings are already stored) |
| 3 | Full job descriptions from a source without truncation | Reliable skill and experience shares |
| 4 | Supply-side signal (candidate counts) | Competition measured on both sides |
| 5 | Evaluation set of labelled postings | Measure relevance and extraction accuracy; tune `MIN_POSTINGS` and cutoffs |
| 6 | Case-insensitive skill merging | Cleaner skill charts |
| 7 | Long-term memory (LangGraph `Store`) | Remember currency, country and past plans |
| 8 | Per-visitor history and login | Safe multi-user deployment |