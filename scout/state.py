"""The typed graph state. Every field is explained here, one by one.

Reducers: fields annotated with `operator.add` APPEND what a node returns instead of overwriting.
`messages` uses LangGraph's `add_messages` (append + merge by id).
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ScoutState(TypedDict, total=False):
    # ---- 1. user input (set once, at invoke time)
    role: str
    location: str
    details: str
    country_hint: str

    # ---- 2. clarification loop
    assessment: dict
    clarification_round: int
    clarifications: Annotated[list[dict], operator.add]
    request: dict

    # ---- 3. planning + fetching
    search_plan: dict         # titles, location, location_alternates, region_query, max_days_old (15, max 20)
    messages: Annotated[list, add_messages]   # conversation with the fetch agent (tool calling)
    raw_postings: Annotated[list[dict], operator.add]   # everything Adzuna returned (each keeps its untouched "raw" record)
    raw_postings_stored: int  # how many raw records were written to the DB
    api_calls: int            # network calls made this run
    adzuna_totals: Annotated[list[dict], operator.add]  # [{what, total, fetched, retry}] per title searched
    searched: Annotated[list[str], operator.add]        # "retry|title" keys already searched (ends the fetch loop)
    fetch_rounds: int         # agent<->tool loops in the CURRENT fetch phase (safety only)
    retry_count: int          # broaden retries used (max 2)
    quota_status: dict        # {used, limit, reached, stopped}
    partial: bool             # True when results are incomplete (quota hit / safety ceiling)

    # ---- 4. cleaned set
    postings: list[dict]      # deduped + relevance-filtered
    counts: dict              # raw / unique / reposted / relevant / adjacent / dropped
    title_verdicts: dict      # lowercase title -> same | adjacent | unrelated (LLM, cached across broaden rounds)
    dropped_titles: list[dict]   # [{title, count, verdict}] shown in the UI
    preview: dict             # quick Python-only numbers shown while the LLM is still reading

    # ---- 5. analysis
    extractions: Annotated[list[dict], operator.add]   # per-posting LLM extraction (parallel Send branches append)
    employer_map: dict        # raw employer name -> canonical name
    metrics: dict             # Python-computed stats + signal panel + coverage
    outlook: dict             # competition-for-talent label + confidence

    # ---- 6. outputs
    brief: dict
    markdown: str

    # ---- 7. bookkeeping appended by many nodes
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    models_used: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    events: Annotated[list[dict], operator.add]