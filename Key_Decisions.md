# Key Decisions

Every important choice in the Talent Market Scout, with **why**, the **alternative rejected** and the **cost**.
Diagrams first, tables for the detail. Companion files: [README.md](README.md), [WRITEUP.md](WRITEUP.md).

---

## 0. The one principle behind everything

```mermaid
flowchart LR
    T["Raw job postings"] --> LLM["LLM reads language<br/>what does this ad ask for?"]
    LLM --> PY["Python counts<br/>how many, how much, how sure?"]
    PY --> B["Brief<br/>every number traces to posting IDs"]
```

**The LLM reads text. Python does all the maths.** A number the LLM wrote itself cannot be traced to postings, so no such number reaches the brief.

---

## 1. What changed from v1 to v2

```mermaid
flowchart LR
    V1["v1<br/>sample + cap + fixed rules"] --> R["Redesign plan v2<br/>brainstorm"] --> V2["v2<br/>everything read, quota-aware, evidence-first"]
```

| Area | v1 | v2 (now) | Why it changed |
|---|---|---|---|
| Fetching | Fixed 15 calls, 2-3 pages per title | Page by Adzuna's own `count` until covered; daily quota tracker | The cap hid most of the market and made numbers depend on the cap |
| Analysis scope | Random sample above 200 postings | **Every** kept posting is read; no sampling | A sample made every statistic approximate |
| LLM reading | Sequential batches | Parallel `Send` fan-out under a shared rate limiter | Faster, and shows real LangGraph parallelism |
| Dedupe | Loose title/company match | Strict: same id, or title + employer + place + **date** + near-identical text | Never collapse genuine repeated openings |
| Relevance | Per-posting LLM flag inside extraction | LLM judges **unique titles** once, with counts; only "unrelated" is dropped; drops are visible | Cheaper, consistent, and the user can disagree |
| Broaden | Widened the date window too | Synonyms, then city to region to country. **Date window never widened** | Keeps every posting recent |
| Window | 30 / 15 days varied | 14 days default, 20 max | One clear freshness rule |
| Pay | Median and a band | p25-p75, median, min-max, disclosure rate, predicted excluded | Shows the spread, not just one number |
| Employers | Alias list idea | Normalise, then fuzzy, then one LLM check on the top 20 | No hand-written alias lists |
| Confidence | Fixed counts (30 / 10) | Margin of error from n, downgraded by coverage and data quality | Thresholds now have a reason |
| Outlook | "Hiring outlook / difficulty" | **Competition for talent**, judged by the LLM from a signal panel; rules only flag | We only see demand, so we must not claim difficulty |
| Brief | Insights table first | **Answer first**; trace and evidence collapsed | Reader gets the answer in seconds |
| Storage | Per-page JSON files plus per-run copies of every posting | One SQLite file, each posting stored once, retention cleanup | Clean, small, easy to manage |
| Admin tools | Visible to everyone | Behind `ADMIN_MODE` (local only) | Public app must not expose delete or storage |

---

## 2. Graph and routing

```mermaid
flowchart TD
    A["Explicit StateGraph<br/>typed state"] --> B["Decision 1: request clear?<br/>conditional edge"]
    A --> C["Decision 2: enough postings?<br/>conditional edge"]
    A --> D["Fetch loop: agent and tools<br/>conditional edge"]
    A --> E["Fan-out: one branch per batch<br/>Send"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 2.1 | Explicit `StateGraph`, routing as **conditional edges** | The two decisions are visible in the graph, testable and explainable | A single big function with if-statements | More wiring code |
| 2.2 | Fetching is a real **agent and tool loop** | The model genuinely chooses the searches (tool calling requirement) | Python-only fetch | A model that makes no calls needs a forced fallback (included) |
| 2.3 | Python forces country, place, window, sort and paging | The model cannot skip pages or widen the window | Trust the model's arguments | Model has less freedom, which is the point |
| 2.4 | Fetch loop ends when every planned title is searched | Loop is deterministic, not "when the model feels done" | Let the model decide when it is done | A safety counter still stops a looping model |
| 2.5 | Broaden capped at **2** | Assessment rule; also bounds cost | Unlimited widening | Niche roles may end with few postings, and the brief says so |
| 2.6 | Parallel reading with **`Send`** | One branch per batch, joins at `merge_employers` | Sequential loop | Needs a shared rate limiter so branches do not trip free-tier limits |
| 2.7 | Small nodes (store, dedupe, relevance, metrics, outlook, brief) | Each step is shown, tested and explained on its own | Fewer, larger nodes | More events to show in the UI |

---

## 3. State

```mermaid
flowchart LR
    I["Input"] --> CL["Clarify loop"] --> PF["Plan + fetch"] --> CS["Cleaned set"] --> AN["Analysis"] --> OUT["Output"]
    BK["Bookkeeping<br/>assumptions, warnings, models, trace, events"] -.- PF
    BK -.- AN
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 3.1 | Reducers (`operator.add`, `add_messages`) on list fields | Parallel branches and loops append safely; nodes return partial updates | Overwrite-style state | Must remember which fields are append-only |
| 3.2 | `title_verdicts` kept in state | A broaden round does not re-ask the LLM about titles already judged | Re-judge every round | A little more state |
| 3.3 | `adzuna_totals` kept per title and retry | Coverage (fetched / Adzuna count) is computed from real counts | Estimate coverage | None |
| 3.4 | `events` list per node with "what happened and why" | Powers the UI trace and the live view | Only log lines | More data per run |

---

## 4. Human-in-the-loop

```mermaid
flowchart LR
    A["Vague request"] --> P1["PAUSE 1<br/>clarify, max 2 rounds"]
    P1 --> B["Plan"]
    B --> P2["PAUSE 2<br/>approve or edit plan"]
    P2 --> C["First API call"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 4.1 | Pause 1 asks 1-3 targeted questions and **re-checks** the answers | A vague answer is as bad as a vague request | Accept any answer | Up to 2 rounds, then proceed with a recorded assumption |
| 4.2 | Pause 2 before **any** Adzuna call | The user edits titles, place and window; nothing is spent first | Plan silently | One extra click (can be switched off) |
| 4.3 | Resume with `Command(resume=...)` on the **same `thread_id`** | The graph continues exactly where it stopped | Start a new run with the answers | Needs a checkpointer |
| 4.4 | `MemorySaver` | Simple, enough for the assessment | SQLite or Postgres checkpointer | A paused run is lost on server restart (documented) |
| 4.5 | No side effects before `interrupt()` | The node re-runs from line 1 on resume | Side effects first | Discipline when editing those nodes |
| 4.6 | Python re-validates edits at pause 2 (window 1-20 days) | The user cannot push the window past the ceiling | Trust the form | None |

---

## 5. Collecting data

```mermaid
flowchart TD
    A["Plan"] --> B["Page 1 per title:<br/>read Adzuna count"]
    B --> C["Fetch pages until count covered"]
    C --> D{"Quota or ceiling hit?"}
    D -- "yes" --> E["Partial brief, said plainly"]
    D -- "no" --> F["Store untouched raw copy"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 5.1 | **Count-driven paging** (pages = ceil(count / 50)) | The market is covered, not an arbitrary slice | Fixed page counts | More API calls on big markets |
| 5.2 | **Daily quota tracker** in SQLite | The free tier is the real limit; stop cleanly and label partial | Hard per-run cap | Counter is local, so it can drift from Adzuna's own |
| 5.3 | Window **14 days**, ceiling 20, never widened | One freshness rule across all runs | Widen when few postings | Niche roles may stay thin |
| 5.4 | Sort by date, newest first | Safety ceiling then drops the oldest | Relevance sort | Adzuna relevance order is lost |
| 5.5 | Alternate place spellings when 0 results | "Gurugram" returns nothing, "Gurgaon" works | Report zero | One extra call |
| 5.6 | Errors returned as **data**, never raised | The agent and graph adapt instead of crashing | Exceptions | Callers must check fields |
| 5.7 | Adzuna pages cached 24h in SQLite (compressed raw results) | Repeating a request costs no calls | No cache, or a file per page | Up to 24h-old data on repeats |
| 5.8 | Store **every Adzuna field untouched** | Any number can be re-checked later | Keep only normalised fields | Storage (kept small, stored once per posting) |
| 5.9 | Default country India | The target market for the assessment | Always ask | A one-line assumption is recorded |

---

## 6. Cleaning

```mermaid
flowchart LR
    R["Raw postings"] --> D["Dedupe<br/>strict"] --> T["Relevance<br/>LLM on unique titles"] --> K["Kept postings"]
    T --> X["Dropped titles<br/>shown in the UI"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 6.1 | A duplicate needs the same id, or same title + employer + place + **posted date** + near-identical text | Employers really do repost and open several seats | Collapse anything similar | Some true duplicates remain |
| 6.2 | Same title + employer + place on another date is **kept** and counted as a repost | Reposting is a hard-to-fill signal | Drop reposts | Repost share depends on the rule |
| 6.3 | LLM judges **unique titles** (with counts) as same / adjacent / unrelated | One cheap call instead of one per posting; consistent | Per-posting flag | Title-only judgement misses context |
| 6.4 | Only **unrelated** is dropped; adjacent stays and is disclosed | Employers compete across neighbouring titles | Strict "same only" | Counts include adjacent titles (caveat shown) |
| 6.5 | Dropped titles shown to the user | The user can disagree and rerun with a sharper role | Hide drops | A longer UI |

---

## 7. Analysis

```mermaid
flowchart TD
    A["Kept postings"] --> B["LLM reads text<br/>skills, years, level, work mode"]
    A --> C["Python: pay, demand, freshness, employers"]
    B --> D["Python: skill counts, experience bands, mixes"]
    C --> E["Signal panel"]
    D --> E
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 7.1 | **No sampling**: every kept posting is read; Python metrics also use all | Statistics describe the market we fetched | Random sample | More LLM calls (cached, parallel) |
| 7.2 | Extraction cache keyed by **posting id** | A posting is read once, across runs | Re-read each run | Stale if the prompt changes (clear the cache) |
| 7.3 | Skills: LLM names them, those named by 2+ postings form a vocabulary, Python scans all texts for them, **counted once per posting** | Catches skills the LLM missed in some batches; no double counting | LLM counts only | Vocabulary depends on the LLM's naming |
| 7.4 | Skill spellings merged with a small alias map | PostgreSQL = Postgres | Raw strings | A hand-written map (unlike employers) |
| 7.5 | Experience in bands: 0-2, 3-5, 6+ years, plus "not stated" | Readable, and shows how many state it | Raw years | Boundaries are a choice |
| 7.6 | Employers: normalise, then fuzzy match (0.9), then one LLM check on the top 20 | No alias lists; catches "JPMorgan Chase" = "JPMorganChase" | Alias dictionary | Rare false merges are possible |
| 7.7 | Pay: yearly conversion heuristic, predicted salaries excluded, IQR trim at 8+ figures | Mixed hourly, monthly, yearly ads become comparable | Use Adzuna's value as is | Guesses are counted and downgrade confidence |
| 7.8 | Show p25-p75, median **and** min-max, plus disclosure rate | Spread matters to a hiring manager | Median only | More numbers on screen |
| 7.9 | No salary band below 5 figures | Avoid false precision | Always show a band | Many niche roles show no band |

---

## 8. Confidence and competition for talent

```mermaid
flowchart TD
    S["26-signal panel from Python"] --> L["LLM judges label and reason"]
    S --> R["Rule check"]
    L --> C{"Agree?"}
    R --> C
    C -- "yes" --> K["Confidence from evidence"]
    C -- "no" --> W["Flag + lower confidence one level"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 8.1 | Confidence from the **margin of error** (10 / 20 points), lowered one level for coverage under 50% | Cutoffs have a statistical reason and are easy to defend | Fixed counts (30 / 10) | High needs about 97 postings for a 50/50 share |
| 8.2 | Volume confidence follows **fetch coverage** (90% / 50%) | A count is only as good as how much we fetched | Same rule as estimates | None |
| 8.3 | Renamed to **competition for talent**, three required labels kept | Job ads show demand, not candidate supply | "Difficulty to hire" | Less dramatic wording |
| 8.4 | LLM judges from a signal panel; it may cite only real signal keys | Judgement with a trace; invented drivers are dropped | Pure rules, or free text | LLM label can vary |
| 8.5 | Rule check **only flags** and lowers confidence | A safety net that never overrides | Rules decide | Disagreement shows as a warning |
| 8.6 | Signals with too few postings become `null` and are ignored | Avoid leaning on tiny samples | Show them anyway | Fewer drivers on thin data |
| 8.7 | Outlook confidence also drops when the search was widened to the country, text is thin or coverage is low | These really weaken the claim | Ignore | Often ends Low or Medium |

---

## 9. Structured output and resilience

```mermaid
flowchart LR
    A["Prompt"] --> B["Gemini + schema"] --> V{"Valid?"}
    V -- "yes" --> OK["Use"]
    V -- "no" --> R["Retry with hint"] --> B
    V -- "still no" --> G["Groq + schema"] --> V2{"Valid?"}
    V2 -- "yes" --> OK
    V2 -- "no" --> D["Degrade with a warning"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 9.1 | **Every** LLM output is a Pydantic model; the brief is a `MarketBrief` | Never parse free text | Regex or JSON parsing | Schemas must stay simple (no dict fields for the LLM) |
| 9.2 | Validation inside the retry loop | Malformed output is retried like any failure | Validate after | A few extra calls |
| 9.3 | Own provider loop instead of `.with_fallbacks()` | `with_structured_output` and `bind_tools` must be applied per provider, plus pacing | LangChain fallbacks | More code in `llm.py` |
| 9.4 | Thread-safe limiter for RPM **and** TPM across all branches | Parallel `Send` must not trip free-tier limits | Per-call sleeps | Big runs take minutes |
| 9.5 | Every node degrades instead of crashing | A brief is always produced, with warnings | Fail the run | Degraded output is less rich (and labelled) |
| 9.6 | LLM summary, title and lead skills are **validated against computed lists** | Invented skills are dropped | Trust the text | Occasional fallback to the top skills |
| 9.7 | Sample JD: LLM writes wording, Python inserts pay and experience | No invented numbers in the JD | Let the LLM write everything | A plainer JD |

---

## 10. Storage

```mermaid
flowchart LR
    subgraph Before
        F1["JSON file per Adzuna page"]
        F2["Copy of every posting per run<br/>raw, kept, extracted"]
    end
    subgraph After
        S1["One SQLite file"]
        S2["Each posting stored once<br/>runs link to it"]
        S3["Retention cleanup at startup"]
    end
    Before --> After
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 10.1 | **One SQLite file** for history, caches and quota | One thing to back up, clear or ship | Files plus a database | Single writer (fine here) |
| 10.2 | Postings stored **once**, runs keep links | Many runs hit the same postings | A copy per run | Joins instead of copies |
| 10.3 | Adzuna pages cached as **compressed raw results**, rebuilt on read | Half the size of storing normalised copies | Store normalised too | A little CPU on read |
| 10.4 | `RETENTION_DAYS` (30) and a cleanup of anything unreferenced | Storage never grows without bound | Manual cleanup only | Old runs disappear (0 keeps all) |
| 10.5 | Old duplicate tables dropped on first start | Clean migration | Keep both | Old runs lose their per-run evidence copies; their briefs still open |
| 10.6 | Evidence links come from the brief, not the database | Old runs keep working after cleanup | Re-query postings | Briefs carry their own sources |

---

## 11. UI, admin and deployment

```mermaid
flowchart LR
    A["Answer first"] --> B["Verdict, headline cards, charts, recommendations, caveats"]
    A --> C["Collapsed: confidence, insights, dropped titles, trace, evidence, notes"]
    D["ADMIN_MODE"] -- "local .env" --> E["Storage, delete, save sample"]
    D -- "deployed" --> F["Visitor view only"]
```

| # | Decision | Why | Rejected | Cost |
|---|---|---|---|---|
| 11.1 | **Answer-first** brief; trace and evidence collapsed | A CSM wants the verdict, not the plumbing | Trace first | The reasoning is one click away |
| 11.2 | Show Python-only numbers as an "early look" while the LLM reads | The user is not staring at a spinner | Wait for everything | One extra status line |
| 11.3 | Plain progress ("Reading postings 120 of 569") | Reassures during long runs | Silent spinner | None |
| 11.4 | Times in **IST first, UTC underneath** | The audience is in India | UTC only | Two lines per card |
| 11.5 | No run id in the UI | It means nothing to a reader | Show ids | None |
| 11.6 | Admin tools (storage panel, delete, save sample) behind `ADMIN_MODE`, off by default | A public app must not expose them; Cloud never sets it | Hide with a hidden URL | One extra flag; a stale shell variable can override `.env` (documented) |
| 11.7 | Streamlit Community Cloud | Free, simple, matches the assessment | Custom hosting | Ephemeral disk; shared history |
| 11.8 | Keys only in `.env` / Secrets | Never committed | Config files | None |

---

## 12. Deliberately not done

| Item | Reason |
|---|---|
| Long-term memory (LangGraph `Store`) | Stretch goal; focus went to correctness and evidence |
| Candidate-supply data | Not available from job ads; the brief says so instead of guessing |
| Scraping other sites | Terms of use; Adzuna API only |
| Full job descriptions | Adzuna truncates them; no clean source |
| Persistent checkpointer | In-memory is enough for the assessment; documented limit |
| Per-visitor history and login | Out of scope; documented limit on the deployed app |
| Off-the-shelf salary or labour-market product | Forbidden by the assessment; all logic is built here |

---

## 13. Open items to verify and ideas

| Item | Note |
|---|---|
| Adzuna real daily and per-minute limits, and maximum page depth | Configured values, not verified for every account |
| Do `what_and` counts reflect full-text matches? | Matters for any count-based skill idea |
| Aggregate endpoints (top companies, salary histogram) | Could cross-check our own numbers |
| Tune `MIN_POSTINGS` and confidence on 10-20 role/location pairs | Cutoffs are stated and meant to be tuned |
| Compare repeat runs to see which ads disappeared | A real hard-to-fill signal; the stored raw postings make it possible |
| Case-insensitive skill merging (`cloud` and `Cloud`, `.NET`) | Known small gap in skill normalisation |