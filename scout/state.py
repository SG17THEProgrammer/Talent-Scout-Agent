"""The typed graph state. Every field is explained here, one by one.

Reducers: fields annotated with `operator.add` APPEND what a node returns instead of
overwriting. `messages` uses LangGraph's `add_messages` (append + merge by id).
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ScoutState(TypedDict, total=False):
    # ---- 1. user input (set once, at invoke time)
    role: str                 # e.g. "Engineer"
    location: str             # e.g. "Texas"
    details: str              # optional free text: seniority, remote, currency...
    country_hint: str         # optional explicit country code chosen in the UI (beats auto-detection)

    # ---- 2. clarification loop
    assessment: dict          # latest RequestAssessment (is_clear, questions, ...)
    clarification_round: int  # how many pauses so far (capped by MAX_CLARIFY_ROUNDS)
    clarifications: Annotated[list[dict], operator.add]  # [{question, answer}] appended per pause
    request: dict             # resolved request: role, location, country, currency, ...

    # ---- 3. planning + fetching
    search_plan: dict         # SearchPlan as dict
    messages: Annotated[list, add_messages]  # conversation with the fetch agent (tool calling)
    raw_postings: Annotated[list[dict], operator.add]  # everything the tool returned
    api_calls: int            # Adzuna calls made this run (budget)
    adzuna_totals: Annotated[list[dict], operator.add]  # [{what, total}] Adzuna's own match counts per title searched    
    fetch_rounds: int         # agent<->tool loops in the CURRENT fetch phase
    retry_count: int          # broaden retries used (max 2)

    # ---- 4. cleaned set
    postings: list[dict]      # deduped + relevance-filtered, in relevance order
    counts: dict              # raw / unique / relevant counts

    # ---- 5. analysis
    extractions: list[dict]   # per-posting LLM extraction (skills, seniority, work mode)
    analysed_ids: list[str]   # ids actually sent to the LLM (after the cap)
    batches: list[dict]       # postings still to be read, split into batches
    cached_extractions: list[dict]
    batch_results: Annotated[list[dict], operator.add]  # filled by parallel workers
    metrics: dict             # Python-computed stats + signal panel
    outlook: dict             # final hiring outlook

    # ---- 6. outputs
    brief: dict               # MarketBrief as dict
    markdown: str             # readable version

    # ---- 7. bookkeeping appended by many nodes
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    models_used: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]   # human-readable progress lines for the UI
    events: Annotated[list[dict], operator.add]  # rich 'what happened + why' records per step (UI walkthrough)