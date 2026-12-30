"""All graph nodes (v2). Each node takes the state and returns a PARTIAL state update.

  trace  - one-line progress strings;  events - rich 'what happened + why' records for the UI walkthrough.
Resilience rule: every LLM call is wrapped so a failure degrades the result (with a warning) instead of crashing.
LLM = reads and judges text. Python = counts, dedupes, pages, and does all the maths.
"""
import difflib
import json
import math
import re
import threading
from collections import Counter
from datetime import datetime, timezone
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Send, interrupt

from . import analytics as A
from . import config, history
from .llm import LLMUnavailable, invoke_structured, invoke_with_tools
from .schemas import (BatchExtraction, BroadenPlan, DriverValue, DroppedTitle, EmployerMerge, ExperienceBand, Headline,
                      HiringOutlook, Insight, MarketBrief, NarrativeDraft, OutlookAssessment, QA, Recommendations,
                      RequestAssessment, RunNotes, SalaryBand, SearchPlan, SkillStat, SourcePosting, TitleRelevance, JobAdDraft, EmployerStat)
from .tools import search_jobs

COUNTRY_LIST = ", ".join(f"{k}={v[0]}" for k, v in config.COUNTRIES.items())

SIGNAL_GLOSSARY = {
    "posting_count": "Unique, relevant postings analysed (the sample size behind everything).",
    "recent_7d_share": "Share of postings published in the last 7 days - high = fresh, active demand.",
    "stale_share": "Share of postings older than 70% of the search window - still open after days, a sign roles may be hard to close.",
    "distinct_employers": "Number of different companies hiring - more employers = more competition for the same candidates.",
    "top5_employer_share": "Share of postings from the 5 biggest employers - high = demand concentrated in a few firms.",
    "repost_share": "Share of postings whose title+employer appears more than once - reposting hints at roles that are hard to fill.",
    "pay_disclosure_rate": "Share of postings that state a salary (low = pay is hidden, so pay stats are thin).",
    "pay_known_n": "How many postings state pay - the sample size behind pay numbers.",
    "pay_median_annual": "Median advertised yearly pay (null when fewer than 5 postings state pay).",
    "pay_spread_ratio": "(75th - 25th percentile) / median pay - high = very wide pay range (null when fewer than 8 state pay).",
    "predicted_pay_share": "Share of postings with only a site-estimated salary - excluded from all pay stats.",
    "skills_known_n": "Postings whose (partial) text names at least one skill - the sample size behind skill numbers.",
    "avg_skills_per_posting": "Average number of skills named, among postings that name any (null if fewer than 10).",
    "heavy_stack_share": "Share of those postings asking for 6 or more skills - high = demanding profile.",
    "exp_known_n": "Postings that state years of experience - sample size behind exp_6plus_share.",
    "exp_6plus_share": "Share of postings (that state years) asking for 6+ years - high = experienced talent is scarcer.",
    "seniority_known_n": "Postings that state a seniority level.",
    "senior_share": "Share of postings (that state a level) asking for senior/lead people.",
    "work_mode_known_n": "Postings that state remote/hybrid/on-site.",
    "remote_share": "Share of postings (stating a work mode) that are remote.",
    "hybrid_share": "Share of postings (stating a work mode) that are hybrid.",
    "onsite_share": "Share of postings (stating a work mode) that are on-site.",
    "contract_known_n": "Postings that state permanent vs contract.",
    "permanent_share": "Share of postings (stating a contract type) that are permanent roles.",
    "fetch_coverage": "Share of the postings Adzuna lists for the searched titles that we actually fetched.",
    "text_share": "Share of postings with usable text (Adzuna text is partial).",
}


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _ev(node, title, decision, facts=None, tables=None, why=""):
    return {"node": node, "title": title, "decision": decision, "why": why, "facts": facts or {},
            "tables": [{"label": label, "rows": rows} for label, rows in (tables or []) if rows]}


def _row(p: dict) -> dict:
    lo, hi = p.get("salary_min"), p.get("salary_max")
    sal = "-"
    if lo or hi:
        sal = f"{int(lo or hi):,} - {int(hi or lo):,}" + (" (site estimate)" if p.get("salary_predicted") else "")
    return {"title": p["title"], "company": p["company"], "location": p["location"],
            "posted": (p.get("created") or "")[:10], "salary": sal}


def _progress(line: str):
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"progress": line})
    except Exception:  # noqa: BLE001 - cosmetic
        pass


# =========================================================== 1. intake (+ clarity decision)
INTAKE_SYSTEM = f"""You read a hiring request and decide if it is specific enough to search real job postings.
Supported markets (Adzuna country codes): {COUNTRY_LIST}.
DEFAULT COUNTRY IS INDIA (country_code 'in'): if the country is not stated, assume India unless the location clearly belongs
to another country (e.g. 'Texas' -> us, 'London' -> gb). Never ask a question just because the country is not stated.
Mark is_clear=false when: the role is a vague umbrella ("Engineer", "Manager", "Developer" with no field),
the location is missing or ambiguous (a state vs a city), or a clarifying answer was itself vague.
Ask 1-3 SHORT, targeted questions (each answerable in a few words).
If is_clear=true, fill role, location, country_code, and list any assumptions you made."""


def intake(state):
    role, location, details = state.get("role", ""), state.get("location", ""), state.get("details", "")
    qa, rnd = state.get("clarifications", []), state.get("clarification_round", 0)
    text = f"Role: {role}\nLocation: {location}\nDetails: {details or '(none)'}\n"
    if qa:
        text += "Clarifications so far:\n" + "\n".join(f"Q: {x['question']}\nA: {x['answer'] or '(no answer)'}" for x in qa)
    models, warnings = [], []
    try:
        a, model = invoke_structured(RequestAssessment, [SystemMessage(INTAKE_SYSTEM), HumanMessage(text)])
        models.append(model)
    except LLMUnavailable as exc:
        a = RequestAssessment(is_clear=bool(role and location), role=role, location=location, country_code="",
                              assumptions=["LLM unavailable during intake; used the request as typed."])
        warnings.append(f"Intake LLM unavailable ({str(exc)[:80]}); request used as typed.")

    assumptions = list(a.assumptions)
    hint = (state.get("country_hint") or "").lower().strip()
    a.country_code = a.country_code.lower().strip()
    if hint in config.COUNTRIES:
        a.country_code = hint
    elif a.country_code not in config.COUNTRIES:
        a.country_code = config.DEFAULT_COUNTRY
        assumptions.append(f"Country not stated; assumed {config.COUNTRIES[config.DEFAULT_COUNTRY][0]}.")
    a.questions = [q.strip() for q in a.questions if q.strip()][:3]
    if not (a.role or role).strip():
        a.is_clear, a.questions = False, a.questions or ["Which job role are you hiring for?"]
    if not (a.location or location).strip():
        a.is_clear, a.questions = False, a.questions or ["Which city or region is the role in?"]
    if not a.is_clear and not a.questions:
        a.questions = ["Could you be more specific about the role and location?"]
    if not a.is_clear and rnd >= config.MAX_CLARIFY_ROUNDS:
        a.is_clear = True
        assumptions.append("Request stayed vague after clarification; proceeded with the best interpretation.")

    update = {"assessment": a.model_dump(), "models_used": models, "warnings": warnings}
    facts = {"You typed": f"role = '{role}', location = '{location}', details = '{details or '-'}'"}
    if qa:
        facts["Your earlier answers"] = [f"{x['question']} -> {x['answer'] or '(no answer)'}" for x in qa]
    if a.is_clear:
        country = a.country_code
        req = {"role": (a.role or role).strip(), "location": (a.location or location).strip(), "country": country,
               "country_name": config.COUNTRIES[country][0], "currency": config.COUNTRIES[country][1], "period": "year",
               "seniority": a.seniority, "work_mode": a.work_mode, "details": details}
        update["request"], update["assumptions"] = req, assumptions
        facts["Understood as"] = f"{req['role']} in {req['location']}"
        facts["Country searched"] = f"{req['country_name']} ({country}), pay shown in {req['currency']} per year"
        if assumptions:
            facts["Assumptions"] = assumptions
        decision = "Request is clear enough to search"
        trace = f"Request understood: {req['role']} in {req['location']} ({country.upper()})"
    else:
        facts["Questions to ask you"] = a.questions
        decision = f"Request is ambiguous - pausing to ask {len(a.questions)} question(s)"
        trace = f"Request is ambiguous - need {len(a.questions)} clarification(s)"
    update["trace"] = [trace]
    update["events"] = [_ev("intake", "Understanding the request", decision, facts,
                            why="A request is 'clear' when the role is a specific job title and the location a specific place. "
                                "Country defaults to India unless the location clearly belongs elsewhere or you pick a country.")]
    return update


def route_after_intake(state):
    return "plan_search" if state["assessment"]["is_clear"] else "clarify"


# =========================================================== 2. clarify (human-in-the-loop pause 1)
def clarify(state):
    """interrupt() returns whatever the caller passes via Command(resume=...). On resume this node re-runs from line 1,
    so nothing before interrupt() may have side effects."""
    questions = state["assessment"]["questions"]
    answers = interrupt({"questions": questions, "round": state.get("clarification_round", 0) + 1})
    if isinstance(answers, dict):
        answers = [answers.get(q, "") for q in questions]
    answers = list(answers or [])
    rnd = state.get("clarification_round", 0) + 1
    pairs = [{"question": q, "answer": (answers[i] if i < len(answers) else "").strip(), "round": rnd} for i, q in enumerate(questions)]
    return {"clarifications": pairs, "clarification_round": rnd,
            "trace": [f"Received {sum(bool(p['answer']) for p in pairs)} answer(s) from the user"],
            "events": [_ev("clarify", "You answered the clarifying questions", "Answers added to the request; re-checking clarity",
                           {"Q&A": [f"{p['question']} -> {p['answer'] or '(no answer)'}" for p in pairs]},
                           why="The graph was paused with interrupt() and resumed on the same thread with your answers.")]}


# =========================================================== 3. plan the search
PLAN_SYSTEM = """You plan a job-postings search. Give 2-4 title variants (most important first; include common synonyms and spelling forms used for
the SAME job (e.g. for 'Software Engineer': 'Software Developer'), never a different role) and a location string for the API.
Also give location_alternates: other spellings or older names of the location that job sites might use (e.g. Gurugram -> Gurgaon,
Bengaluru -> Bangalore); empty if none. Give region_query: the state/region that contains the location (e.g. 'Karnataka' for
Bangalore, 'Haryana' for Gurugram); empty if the location is already a state, region or country."""


def plan_search(state):
    req = state["request"]
    ctx = (f"Role: {req['role']}\nLocation: {req['location']}\nCountry: {req['country_name']}\n"
           f"Seniority: {req['seniority'] or 'any'}\nDetails: {req['details'] or 'none'}")
    models, warnings = [], []
    try:
        plan, m = invoke_structured(SearchPlan, [SystemMessage(PLAN_SYSTEM), HumanMessage(ctx)])
        models.append(m)
        source = f"LLM ({m})"
    except LLMUnavailable as exc:
        plan = SearchPlan(title_variants=[req["role"]], location_query=req["location"])
        warnings.append(f"Planner LLM unavailable ({str(exc)[:80]}); used a default search plan.")
        source = "default plan (LLM unavailable)"
    variants = list(dict.fromkeys([req["role"]] + [v.strip() for v in plan.title_variants if v.strip()]))[:4]
    plan_d = {"title_variants": variants, "location_alternates": [a.strip() for a in plan.location_alternates if a.strip()][:3],
              "location_query": plan.location_query or req["location"], "region_query": (plan.region_query or "").strip(),
              "max_days_old": config.MAX_DAYS_OLD, "notes": plan.notes}
    return {"search_plan": plan_d, "models_used": models, "warnings": warnings,
            "trace": [f"Search plan: {len(variants)} title variants {variants}, '{plan_d['location_query']}', last {plan_d['max_days_old']} days"],
            "events": [_ev("plan_search", "Planning the search", f"Will search {len(variants)} title variants",
                           {"Planned by": source, "Title variants": variants, "Location sent to API": plan_d["location_query"],
                            "Region (used if the search must be widened)": plan_d["region_query"] or "-",
                            "Country": req["country_name"], "Only postings newer than": f"{plan_d['max_days_old']} days"},
                           why="Window is fixed at 15 days (you can raise it to 20). Python then fetches EVERY page Adzuna reports for each title.")]}


# =========================================================== 3b. approve the plan (human-in-the-loop pause 2)
def approve_plan(state):
    """Second pause: the user approves or edits the plan before any API call. Re-runs from line 1 on resume."""
    req, plan = state["request"], dict(state["search_plan"])
    edits = []
    if config.REQUIRE_PLAN_APPROVAL:
        reply = interrupt({"kind": "plan", "plan": plan})
        if isinstance(reply, dict):
            variants = list(dict.fromkeys(str(v).strip() for v in (reply.get("title_variants") or []) if str(v).strip()))[:6]
            if variants and variants != plan["title_variants"]:
                edits.append(f"title variants -> {variants}")
                plan["title_variants"] = variants
            if "location_query" in reply and str(reply["location_query"]).strip() != plan["location_query"]:
                plan["location_query"] = str(reply["location_query"]).strip()
                edits.append(f"location -> '{plan['location_query'] or 'whole country'}'")
            try:
                days = min(max(int(reply["max_days_old"]), 1), config.MAX_DAYS_OLD_CEILING) if "max_days_old" in reply else plan["max_days_old"]
            except (TypeError, ValueError):
                days = plan["max_days_old"]
            if days != plan["max_days_old"]:
                edits.append(f"max_days_old -> {days}")
                plan["max_days_old"] = days
        decision = "You edited the plan: " + "; ".join(edits) if edits else "You approved the plan as proposed"
    else:
        decision = "Plan approval is switched off (REQUIRE_PLAN_APPROVAL=0) - using the plan as proposed"

    system = SystemMessage(
        "You are a job-search agent. Use the search_jobs tool to collect real postings. Call it once per title variant "
        f"(country='{req['country']}'). Python pages through all results, so ask for page 1 only. "
        "Do NOT judge whether there are enough postings: the graph checks that. Stop when every title variant has been searched; "
        "then reply with one short sentence. Tool results are summaries; full postings are stored for you.")
    human = HumanMessage(f"Approved search plan: {json.dumps(plan)}")
    return {"search_plan": plan, "messages": [system, human], "fetch_rounds": 0,
            "assumptions": [f"Search plan edited by the user: {'; '.join(edits)}."] if edits else [],
            "trace": [decision],
            "events": [_ev("approve_plan", "Approving the search plan", decision,
                           {"Title variants": plan["title_variants"], "Location sent to API": plan["location_query"] or "(whole country)",
                            "Only postings newer than": f"{plan['max_days_old']} days"},
                           why="Second human-in-the-loop point: the graph is paused with interrupt() before any Jobs API call. "
                               f"Python re-validates your edits (window 1-{config.MAX_DAYS_OLD_CEILING} days).")]}


# =========================================================== 4. fetch: agent <-> tools loop (count-driven paging)
def _planned_calls(state, prefix):
    plan, req = state["search_plan"], state["request"]
    return [{"name": "search_jobs", "id": f"{prefix}-{i}", "type": "tool_call",
             "args": {"what": v, "where": plan["location_query"], "country": req["country"], "max_days_old": plan["max_days_old"]}}
            for i, v in enumerate(plan["title_variants"])]


def fetch_agent(state):
    try:
        ai, model = invoke_with_tools(state["messages"], [search_jobs])
    except LLMUnavailable as exc:
        calls = _planned_calls(state, "fallback") if state.get("fetch_rounds", 0) == 0 else []
        ai = AIMessage(content="(fallback: planned searches executed directly)", tool_calls=calls)
        return {"messages": [ai], "fetch_rounds": state.get("fetch_rounds", 0) + 1,
                "warnings": [f"Tool-calling LLM unavailable ({str(exc)[:80]}); ran the planned searches directly."],
                "trace": ["Agent: LLM unavailable, running planned searches directly"],
                "events": [_ev("fetch_agent", "Agent choosing searches", "LLM unavailable - running the planned searches directly",
                               why="Fallback so the run still completes.")]}
    calls = list(getattr(ai, "tool_calls", []) or [])
    if not calls and state.get("fetch_rounds", 0) == 0:
        calls = _planned_calls(state, "forced")
        ai = AIMessage(content="(model made no searches; running the planned ones)", tool_calls=calls)
    rows = [{"search for": c["args"].get("what"), "where": state["search_plan"]["location_query"] or "(whole country)",
             "days": state["search_plan"]["max_days_old"]} for c in calls]
    decision = (f"The model decided to call the jobs tool {len(calls)}x" if calls
                else "The model finished its searches; the graph now stores and cleans the postings")
    return {"messages": [ai], "fetch_rounds": state.get("fetch_rounds", 0) + 1, "models_used": [model],
            "trace": [f"Agent decided to call the jobs tool {len(calls)}x" if calls else "Agent finished searching"],
            "events": [_ev("fetch_agent", "Agent choosing searches", decision, {"Model": model},
                           tables=[("Searches the model asked for (tool calls)", rows)],
                           why="Real tool calling: the model picks the title variants; Python forces country, location, date window and sort order, and does the paging.")]}


def route_after_agent(state):
    return "run_tools" if getattr(state["messages"][-1], "tool_calls", None) else "store_raw"


def _location_fallbacks(where: str, alternates: list[str]) -> list[str]:
    out = [a for a in alternates if a and a.lower() != where.lower()]
    head = where.split(",")[0].strip()
    if head and head.lower() != where.lower():
        out.append(head)
    return list(dict.fromkeys(out))


def run_tools(state):
    """Runs every tool call. The model picks the title; Python enforces country/location/window and pages through ALL results
    (pages = ceil(Adzuna count / 50)). Quota hit -> stop, keep what we have, flag the run as partial."""
    last, req, plan = state["messages"][-1], state["request"], state["search_plan"]
    retry = state.get("retry_count", 0)
    done = set(state.get("searched", []))
    calls = state.get("api_calls", 0)
    page_cap = max(1, math.ceil(config.MAX_POSTINGS_CEILING / 50))
    new, out_msgs, trace, warnings, events, coverage, totals, searched = [], [], [], [], [], [], [], []
    stopped, partial = bool((state.get("quota_status") or {}).get("stopped")), False

    for tc in last.tool_calls:
        title = str(tc["args"].get("what", "")).strip()
        if tc["name"] != "search_jobs" or not title:
            out_msgs.append(ToolMessage(json.dumps({"error": "unknown tool or empty title"}), tool_call_id=tc["id"]))
            continue
        key = f"{retry}|{title.lower()}"
        if key in done or key in searched:
            out_msgs.append(ToolMessage(json.dumps({"note": "already searched, skip"}), tool_call_id=tc["id"]))
            continue
        if stopped:
            out_msgs.append(ToolMessage(json.dumps({"error": "Adzuna quota reached or fatal error; do not search more"}), tool_call_id=tc["id"]))
            continue
        base = {"what": title, "where": plan["location_query"], "country": req["country"], "results_per_page": 50,
                "max_days_old": plan["max_days_old"], "sort_by": "date"}
        got, total, err, page, pages_seen = [], None, None, 1, 0
        while True:
            args = {**base, "page": page}
            _progress(f"Searching Adzuna: '{title}' in '{args.get('where') or 'whole country'}' (page {page}" +
                      (f" of {math.ceil(total / 50)})..." if total else ")..."))
            res = search_jobs.invoke(args)
            calls += 0 if res.get("from_cache") else 1
            if res.get("quota_reached"):
                stopped = partial = True
                warnings.append(f"Adzuna free-tier daily limit reached while fetching '{title}' - results are partial, try again tomorrow.")
                break
            if page == 1 and not res.get("error") and not res.get("postings") and args.get("where"):
                for alt in _location_fallbacks(args["where"], plan.get("location_alternates", [])):
                    _progress(f"0 results for '{args['where']}' - retrying with '{alt}'...")
                    res2 = search_jobs.invoke({**args, "where": alt})
                    calls += 0 if res2.get("from_cache") else 1
                    if res2.get("postings"):
                        coverage.append(f"Location '{args['where']}' returned 0 postings on Adzuna; used '{alt}' instead.")
                        res, base = res2, {**base, "where": alt}
                        break
            if res.get("error"):
                err = res["error"]
                warnings.append(f"Jobs API: {err} (query '{title}')")
                if res.get("fatal"):
                    stopped = True
                break
            posts = res["postings"]
            got.extend(posts)
            pages_seen += 1
            total = res.get("total_available", total)
            needed = math.ceil((total or 0) / 50)
            if not posts or page >= needed:
                break
            if page >= page_cap:
                partial = True
                warnings.append(f"Safety ceiling reached for '{title}': fetched {len(got):,} of {total:,} postings.")
                break
            page += 1
        searched.append(key)
        new.extend(got)
        if total is not None:
            totals.append({"what": title, "total": total, "fetched": len(got), "retry": retry})
        if total and len(got) < total and not err:
            coverage.append(f"Coverage: Adzuna reports {total:,} postings matching '{title}'; fetched {len(got):,}.")
        trace.append(f"'{title}': fetched {len(got)} of {total if total is not None else '?'} postings in {pages_seen} page(s)" + (f" - {err}" if err else ""))
        events.append(_ev("run_tools", f"Jobs API: '{title}' in '{base.get('where') or 'whole country'}'",
                          f"Fetched {len(got)} of {total if total is not None else '?'} postings ({pages_seen} page(s))" if not err else f"FAILED - {err}",
                          {"Matching on Adzuna in total": total, "Fetched": len(got), "Pages": pages_seen,
                           "Window": f"{plan['max_days_old']} days, newest first", "Network calls so far": calls},
                          tables=[(f"First {min(5, len(got))} postings", [_row(p) for p in got[:5]])],
                          why="Python reads Adzuna's own count from page 1 and fetches every page (50 per page) until it is covered. "
                              "Every Adzuna field is stored untouched in the database."))
        payload = {"returned": len(got), "total_available": total, "sample_titles": [p["title"] for p in got[:4]]}
        if err:
            payload["error"] = err
        if not got and not err:
            payload["note"] = "0 postings. Do NOT conclude there are none; the graph decides whether to broaden."
        out_msgs.append(ToolMessage(json.dumps(payload), tool_call_id=tc["id"]))

    try:
        quota = {**history.quota_status(), "stopped": stopped}
    except Exception:  # noqa: BLE001
        quota = {"used": calls, "limit": config.ADZUNA_DAILY_QUOTA, "reached": stopped, "stopped": stopped}
    out = {"messages": out_msgs, "raw_postings": new, "api_calls": calls, "warnings": warnings, "adzuna_totals": totals,
           "searched": searched, "assumptions": coverage, "quota_status": quota, "trace": trace, "events": events}
    if partial:
        out["partial"] = True
    return out


def route_after_tools(state):
    """The fetch loop ends when every planned title has been searched in this round (or quota/safety stops it)."""
    if (state.get("quota_status") or {}).get("stopped") or state.get("fetch_rounds", 0) >= config.FETCH_LOOP_SAFETY:
        return "store_raw"
    retry, done = state.get("retry_count", 0), set(state.get("searched", []))
    pending = [v for v in state["search_plan"]["title_variants"] if f"{retry}|{v.lower()}" not in done]
    return "fetch_agent" if pending else "store_raw"


# =========================================================== 5. store raw -> dedupe -> relevance
def store_raw(state, config: RunnableConfig):   # the parameter MUST be called `config` for LangGraph to inject it
    rid = (config.get("configurable") or {}).get("thread_id", "")
    raw, warnings = state.get("raw_postings", []), []
    try:
        history.save_raw(rid, raw)
    except Exception as exc:  # noqa: BLE001 - storage problems must not stop the run
        warnings.append(f"Could not store raw postings ({type(exc).__name__}).")
    return {"raw_postings_stored": len(raw), "warnings": warnings,
            "trace": [f"Stored {len(raw)} untouched Adzuna records"],
            "events": [_ev("store_raw", "Saving the raw postings", f"{len(raw)} postings stored with every Adzuna field",
                           why="An untouched copy of each Adzuna record is kept per run, so any number in the brief can be re-checked later.")]}


def _similar(a: str, b: str) -> bool:
    a, b = (a or "")[:300], (b or "")[:300]
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


def dedupe(state):
    """A posting is a duplicate only if title + company + location + created DATE all match AND the text is near-identical
    (or it has the same Adzuna id). Anything else stays: genuine repeated openings are not collapsed."""
    raw = state.get("raw_postings", [])
    by_id, groups, uniq, dup_rows = {}, {}, [], []
    for p in raw:
        if not p["id"]:
            continue
        key = (p["title"].lower(), p["company"].lower(), p["location"].lower(), (p.get("created") or "")[:10])
        orig, why = by_id.get(p["id"]), "same Adzuna id (returned by more than one search)"
        if orig is None:
            why = "same title + company + location + date and near-identical text"
            orig = next((q for q in groups.get(key, []) if _similar(p["description"], q["description"])), None)
        if orig is not None:
            if len(dup_rows) < 3:
                dup_rows.append({"removed copy": f"{p['title']} - {p['company']} ({p['created'][:10]})", "why removed": why,
                                 "kept instead": f"{orig['title']} - {orig['company']} ({orig['created'][:10]})"})
            continue
        by_id[p["id"]] = p
        groups.setdefault(key, []).append(p)
        uniq.append(p)
    k3 = Counter((p["title"].lower(), p["company"].lower(), p["location"].lower()) for p in uniq)
    reposted = sum(1 for p in uniq if k3[(p["title"].lower(), p["company"].lower(), p["location"].lower())] >= 2)
    counts = {"raw": len(raw), "unique": len(uniq), "reposted": reposted}
    return {"postings": uniq, "counts": counts,
            "trace": [f"Dedupe: {len(raw)} fetched -> {len(uniq)} unique"],
            "events": [_ev("dedupe", "Removing true duplicates", f"{len(raw)} fetched -> {len(uniq)} unique",
                           {"Duplicates removed": len(raw) - len(uniq),
                            "Same title+employer+place on different dates (kept, counted as reposts)": reposted},
                           tables=[("Examples of duplicates removed", dup_rows)],
                           why="Strict rule: only an exact match on title, employer, location AND posting date with near-identical text is removed.")]}


REL_SYSTEM = """You classify job-posting titles against a requested role. For each numbered title give a verdict:
same = the requested job or a variant of it (seniority such as Junior/Senior/Lead/II, spelling, a team or domain suffix).
adjacent = a closely related job that employers hiring for the requested role would also compete for.
unrelated = a different job or discipline, or a people-management role when an individual-contributor role was requested.
Judge from the title only and return every number."""


def relevance(state):
    req, postings = state["request"], state.get("postings", [])
    verdicts, warnings, models = dict(state.get("title_verdicts") or {}), [], []
    disp, cnt = {}, Counter()
    for p in postings:
        t = p["title"].strip().lower()
        disp.setdefault(t, p["title"].strip())
        cnt[t] += 1
    unseen = [t for t in disp if t not in verdicts]
    for chunk in _chunks(unseen, 150):
        payload = [{"i": i, "title": disp[t], "n": cnt[t]} for i, t in enumerate(chunk)]
        try:
            res, m = invoke_structured(TitleRelevance, [SystemMessage(REL_SYSTEM), HumanMessage(
                f"Requested role: {req['role']}\nDetails: {req['details'] or 'none'}\nTitles:\n{json.dumps(payload)}")])
            models.append(m)
            for it in res.items:
                if 0 <= it.i < len(chunk):
                    verdicts[chunk[it.i]] = it.verdict
        except LLMUnavailable as exc:
            warnings.append(f"Relevance LLM unavailable ({str(exc)[:80]}); kept {len(chunk)} titles unfiltered.")
    for t in unseen:
        verdicts.setdefault(t, "same")          # unknown or failed -> keep
    kept = [p for p in postings if verdicts.get(p["title"].strip().lower(), "same") != "unrelated"]
    dropped = [{"title": disp[t], "count": cnt[t], "verdict": "unrelated"} for t in disp if verdicts.get(t) == "unrelated"]
    dropped.sort(key=lambda d: -d["count"])
    adjacent = sum(1 for p in kept if verdicts.get(p["title"].strip().lower()) == "adjacent")
    counts = {**state.get("counts", {}), "relevant": len(kept), "adjacent": adjacent, "dropped": len(postings) - len(kept)}
    now = datetime.now(timezone.utc)
    dm, sm = A.demand_stats(kept, now, state["search_plan"]["max_days_old"]), A.salary_stats(kept, req["currency"])
    preview = {"postings": len(kept), "employers": dm["distinct_employers"], "recent_7d_share": dm["recent_7d_share"],
               "median_pay": sm.get("median"), "currency": req["currency"], "pay_n": sm["disclosed_n"]}
    n, k = len(kept), state.get("retry_count", 0)
    if n >= config.MIN_POSTINGS:
        decision = f"Enough postings ({n} >= {config.MIN_POSTINGS}) -> go analyse"
    elif (state.get("quota_status") or {}).get("stopped"):
        decision = f"Only {n} postings and Adzuna's quota is used up -> continue with what we have (flagged as partial)"
    elif k < config.MAX_BROADEN_RETRIES:
        decision = f"Too few postings ({n} < {config.MIN_POSTINGS}) -> broaden the search (retry {k + 1} of {config.MAX_BROADEN_RETRIES})"
    else:
        decision = f"Only {n} postings but retries are used up -> continue with what we have (flagged in the brief)"
    return {"postings": kept, "counts": counts, "title_verdicts": verdicts, "dropped_titles": dropped, "preview": preview,
            "models_used": models, "warnings": warnings,
            "trace": [f"Relevance: {len(postings)} unique -> {len(kept)} kept ({adjacent} adjacent titles), {len(postings) - len(kept)} dropped"],
            "events": [_ev("relevance", "Judging title relevance (LLM on unique titles)", decision,
                           {"Unique titles judged": len(disp), "Postings kept": len(kept), "Of which adjacent titles": adjacent,
                            "Postings dropped as unrelated": len(postings) - len(kept)},
                           tables=[("Titles dropped as unrelated (visible so you can disagree)", dropped[:15])],
                           why="The LLM judges each UNIQUE title once (with its count). Only 'unrelated' is dropped; 'same' and 'adjacent' stay.")]}


def route_enough(state):
    """DECISION 2: enough postings? no -> broaden (max 2) and fetch again; else extract."""
    if len(state.get("postings", [])) >= config.MIN_POSTINGS or (state.get("quota_status") or {}).get("stopped"):
        return "extract_dispatch"
    return "broaden" if state.get("retry_count", 0) < config.MAX_BROADEN_RETRIES else "extract_dispatch"


# =========================================================== 6. broaden (never widens the date window)
BROADEN_SYSTEM = ("You suggest 2-4 more spellings, word orders or abbreviations of the SAME job title. "
                  "Never suggest a different or broader role (no generic 'Engineer', no other specialisation).")


def broaden(state):
    k, n = state.get("retry_count", 0) + 1, len(state.get("postings", []))
    plan, req, warnings, models = dict(state["search_plan"]), state["request"], [], []
    if k == 1:
        try:
            bp, m = invoke_structured(BroadenPlan, [SystemMessage(BROADEN_SYSTEM), HumanMessage(
                f"Requested role: {req['role']}\nTitles already searched: {plan['title_variants']}")])
            models.append(m)
            extra = [t.strip() for t in bp.extra_titles if t.strip()]
        except LLMUnavailable as exc:
            extra = []
            warnings.append(f"Broaden LLM unavailable ({str(exc)[:80]}); only the location was widened.")
        plan["title_variants"] = list(dict.fromkeys(plan["title_variants"] + extra))[:8]
        region = plan.get("region_query", "")
        if region and region.lower() != plan["location_query"].lower():
            plan["location_query"], plan["location_alternates"] = region, []
            where_txt = f"location widened to the region '{region}'"
        else:
            where_txt = "location unchanged (no wider region known)"
        note = f"Search broadened (retry 1): {len(extra)} title synonyms added, {where_txt}; date window kept at {plan['max_days_old']} days (only {n} relevant postings)."
    else:
        plan["location_query"], plan["location_alternates"] = "", []
        note = (f"Search broadened (retry 2): location widened to the whole country, date window kept at {plan['max_days_old']} days "
                f"(only {n} relevant postings) - results may not be location-specific.")
    msg = HumanMessage(f"The search plan was widened. Call search_jobs once per title variant: {plan['title_variants']} "
                       f"(location '{plan['location_query'] or 'whole country'}').")
    return {"retry_count": k, "fetch_rounds": 0, "messages": [msg], "assumptions": [note], "search_plan": plan,
            "models_used": models, "warnings": warnings,
            "trace": [f"Only {n} relevant postings (< {config.MIN_POSTINGS}) - broadening search (retry {k}/{config.MAX_BROADEN_RETRIES})"],
            "events": [_ev("broaden", f"Broadening the search (retry {k} of {config.MAX_BROADEN_RETRIES})", note,
                           {"Title variants now": plan["title_variants"], "Location now": plan["location_query"] or "(whole country)"},
                           why="Ladder: retry 1 = title synonyms + city -> region; retry 2 = whole country. The date window is never widened, "
                               "so every posting stays recent.")]}


# =========================================================== 7. extraction: parallel Send fan-out
_PROG = {"done": 0}
_PROG_LOCK = threading.Lock()

EXTRACT_SYSTEM = """You extract structured facts from job-posting snippets. For EVERY posting id given, return one item.
- skills: concrete tools/technologies/skills named in the text (e.g. SQL, Power BI, Python). No soft skills. Max 12.
- years_min / years_max: years of experience the text asks for ('3-5 years' -> 3 and 5; '5+ years' -> 5 and null). null if not stated. Never guess from the title.
- seniority / work_mode: only if stated; otherwise 'unspecified'.
The text is a truncated snippet, so many postings state little: leave fields empty rather than guessing."""


class BatchPayload(TypedDict):
    batch: list[dict]
    role: str
    no: int
    of: int
    total: int


def extract_dispatch(state):
    posts = list(state.get("postings", []))
    update = {}
    warnings = []
    if len(posts) > config.MAX_POSTINGS_CEILING:
        posts.sort(key=lambda p: p.get("created", ""), reverse=True)
        update["postings"] = posts[:config.MAX_POSTINGS_CEILING]
        update["partial"] = True
        warnings.append(f"Safety ceiling: {len(posts):,} relevant postings found; analysing the newest {config.MAX_POSTINGS_CEILING:,}.")
        posts = update["postings"]
    with _PROG_LOCK:
        _PROG["done"] = 0
    nb = math.ceil(len(posts) / config.BATCH_SIZE) if posts else 0
    return {**update, "warnings": warnings, "trace": [f"Reading {len(posts)} postings in {nb} parallel batch(es)"],
            "events": [_ev("extract_dispatch", "Preparing to read every posting", f"{len(posts)} postings -> {nb} batches of up to {config.BATCH_SIZE}",
                           why="Every kept posting is read (no sampling). Batches run in parallel with LangGraph Send, sharing one rate limiter. "
                               "Postings already read in an earlier run come from the extraction cache.")]}


def fan_out_extract(state):
    posts = state.get("postings", [])
    if not posts:
        return "merge_employers"
    batches = list(_chunks(posts, config.BATCH_SIZE))
    role = state["request"]["role"]
    return [Send("extract_batch", {"batch": [{"id": p["id"], "title": p["title"], "text": p["description"][:600]} for p in b],
                                   "role": role, "no": i, "of": len(batches), "total": len(posts)})
            for i, b in enumerate(batches, 1)]


def extract_batch(payload: BatchPayload):
    batch = payload["batch"]
    results, warnings, models = [], [], []
    try:
        cached = history.cache_get([x["id"] for x in batch])
    except Exception:  # noqa: BLE001
        cached = {}
    results.extend(cached.values())
    todo = [x for x in batch if x["id"] not in cached]
    if todo:
        try:
            res, m = invoke_structured(BatchExtraction, [SystemMessage(EXTRACT_SYSTEM), HumanMessage(
                f"Requested role: {payload['role']}\nPostings:\n{json.dumps(todo)}")])
            models.append(m)
            valid = {x["id"] for x in todo}
            got = [it.model_dump() for it in res.items if it.id in valid]
            results.extend(got)
            try:
                history.cache_put(got)
            except Exception:  # noqa: BLE001
                pass
            if len(got) < len(todo):
                warnings.append(f"Batch {payload['no']}: model returned {len(got)} of {len(todo)} postings.")
        except LLMUnavailable as exc:
            warnings.append(f"Batch {payload['no']}/{payload['of']} failed ({str(exc)[:90]}); {len(todo)} postings used for pay/demand only.")
    with _PROG_LOCK:
        _PROG["done"] += len(batch)
        done = _PROG["done"]
    _progress(f"Reading postings {done} of {payload['total']}")
    return {"extractions": results, "warnings": warnings, "models_used": models,
            "trace": [f"Batch {payload['no']}/{payload['of']}: {len(results)} of {len(batch)} postings read ({len(cached)} from cache)"]}


# =========================================================== 8. employers: normalise + fuzzy (Python), merge check (LLM, top names)
EMP_SYSTEM = ("You get numbered employer names. Return groups of numbers whose names are clearly the SAME employer "
              "(spelling, spacing, punctuation, legal suffix differences, e.g. 'JPMorgan Chase' and 'JPMorganChase'). "
              "Do NOT merge parent and subsidiary, or different companies with similar names. Leave unmatched names out.")


def merge_employers(state):
    postings, models, warnings = state.get("postings", []), [], []
    names = [p["company"] for p in postings if p["company"] and p["company"] != "Unknown"]
    emap = A.group_employers(names)
    counts = Counter(emap[n] for n in names)
    top = [c for c, _ in counts.most_common(20)]
    merged = []
    if len(top) >= 2:
        try:
            res, m = invoke_structured(EmployerMerge, [SystemMessage(EMP_SYSTEM), HumanMessage(
                json.dumps([{"i": i, "name": c, "postings": counts[c]} for i, c in enumerate(top)]))])
            models.append(m)
            remap = {}
            for grp in res.groups:
                idx = [i for i in dict.fromkeys(grp) if 0 <= i < len(top)]
                if len(idx) >= 2:
                    target = top[max(idx, key=lambda i: counts[top[i]])]
                    for i in idx:
                        remap[top[i]] = target
                    merged.append([top[i] for i in idx])
            emap = {raw: remap.get(canon, canon) for raw, canon in emap.items()}
        except LLMUnavailable as exc:
            warnings.append(f"Employer merge check unavailable ({str(exc)[:80]}); used spelling/fuzzy matching only.")
    ex = {e["id"]: e for e in state.get("extractions", [])}
    with_sk = sum(1 for e in ex.values() if e.get("skills"))
    with_y = sum(1 for e in ex.values() if e.get("years_min") is not None or e.get("years_max") is not None)
    changed = sum(1 for k, v in emap.items() if k != v)
    return {"employer_map": emap, "models_used": models, "warnings": warnings,
            "trace": [f"Read {len(ex)} of {len(postings)} postings; {changed} employer names merged"],
            "events": [_ev("merge_employers", "Reading done; normalising employer names",
                           f"{len(ex)} of {len(postings)} postings read; {changed} name variants merged",
                           {"Postings whose snippet names >= 1 skill": with_sk, "Postings that state years of experience": with_y,
                            "Merged by the LLM check (top names)": [" = ".join(g) for g in merged] or "none"},
                           why="Layer 1 normalises case/punctuation, layer 2 fuzzy-matches, layer 3 asks the LLM once about the top ~20 names. No alias lists.")]}


# =========================================================== 9. metrics (pure Python over ALL postings)
def compute_metrics(state):
    req, now = state["request"], datetime.now(timezone.utc)
    postings = state.get("postings", [])
    ex = {e["id"]: e for e in state.get("extractions", [])}
    emap = state.get("employer_map") or {}
    read = [p for p in postings if p["id"] in ex]
    demand = A.demand_stats(postings, now, state["search_plan"]["max_days_old"], emap)
    salary = A.salary_stats(postings, req["currency"])
    skills = A.skill_stats(read, ex)
    mix = A.mix_stats(read, ex)
    exp = A.experience_stats(read, ex)
    cov = A.coverage_stats(state.get("adzuna_totals", []), postings, len(read))
    signals = A.build_signals(demand, salary, skills, mix, exp, cov)
    base_label, base_pts = A.baseline_outlook(signals)
    metrics = {"final_ids": [p["id"] for p in postings], "read_n": len(read), "demand": demand, "salary": salary, "skills": skills,
               "mix": mix, "experience": exp, "coverage": cov, "signals": signals, "baseline": {"label": base_label, **base_pts}}
    pay_rows = []
    for p in postings:
        nums = [float(x) for x in (p.get("salary_min"), p.get("salary_max")) if x not in (None, "", 0)]
        if not nums or p.get("salary_predicted"):
            continue
        raw = sum(nums) / len(nums)
        annual, inferred = A.to_annual(raw, req["currency"])
        pay_rows.append({"posting": p["title"] + " - " + p["company"], "advertised (mid)": round(raw), "per year": round(annual),
                         "period guessed?": "yes (hourly/monthly)" if inferred else "no"})
        if len(pay_rows) >= 6:
            break
    cur = req["currency"]
    pay_facts = {"Postings": salary["postings"], "State a salary": salary["disclosed_n"],
                 "Only a site-estimated salary (excluded)": salary["predicted_n"],
                 "Needed hourly/monthly -> yearly conversion": salary["inferred_period_n"], "Outliers dropped (IQR rule)": salary["outliers_dropped"]}
    if salary["disclosed_n"]:
        pay_facts["Typical (middle 50%) / median / full spread"] = (
            f"{cur} {salary['p25']:,} - {salary['p75']:,} / {salary['median']:,} / {salary['min']:,} - {salary['max']:,} per year")
    return {"metrics": metrics,
            "trace": [f"Metrics computed over {len(postings)} postings ({len(read)} read by the LLM)"],
            "events": [_ev("compute_metrics", "Computing the numbers (pure Python, no LLM)", f"Statistics over {len(postings)} postings",
                           {"Demand": {"Last 7 days": f"{demand['recent_7d_share']:.0%}", "Distinct employers": demand["distinct_employers"]},
                            "Pay": pay_facts,
                            "Skills": f"{skills['with_skills_n']} of {skills['base_n']} read postings name a skill ({skills['keyword_added']} extra hits from the Python keyword pass)",
                            "Experience": f"{exp['known_n']} of {exp['base_n']} state years",
                            "Coverage": f"{cov['fetch_coverage']:.0%} of Adzuna's matches fetched, {cov['read_share']:.0%} of kept postings read"},
                           tables=[("Pay - how advertised figures became yearly numbers (sample)", pay_rows),
                                   ("Top employers (names merged)", [{"employer": e["employer"], "postings": e["postings"]} for e in demand["top_employers"]]),
                                   ("Top skills (once per posting; spelling variants merged)",
                                    [{"skill": t["skill"], "postings": t["postings"], "share": f"{t['share']:.0%}"} for t in skills["top"][:8]])],
                           why="Pay, demand and employers use ALL postings. Skills, experience and work mode use the postings the LLM read. No sampling anywhere.")]}


# =========================================================== 10. competition for talent (LLM judges, rules only flag)
OUTLOOK_SYSTEM = """You judge COMPETITION FOR TALENT for a role, using ONLY the numeric signal panel provided (from job postings).
Labels: Favourable = plenty of talent relative to demand, standard pay is competitive.
Competitive = many employers chasing the same profile; pay and ad quality matter.
Hard to fill = scarce talent or high demand; expect long time-to-hire or premium pay.
Weigh ALL signals, not just volume: stale/reposted ads, heavy skill stacks and a high 6+ years share suggest scarcity; many fresh ads from
many employers suggest competition; wide pay spread and high senior share suggest premium pay. Cite the drivers by exact signal key.
A null value means too little data: ignore it. The *_known_n keys are sample sizes; do not lean on signals with a small sample.
Mention only things that appear in the panel. You only see demand-side evidence (job ads); never claim anything about candidate supply."""

BASELINE_RULES = ("Competition points (1 each): >= 100 postings; >= 40 distinct employers; >= 50% posted in the last 7 days. "
                  "Scarcity points (1 each): >= 40% stale; >= 30% reposted; >= 30% heavy skill stacks; >= 40% senior or 6+ years; pay spread >= 0.6. "
                  "Label: scarcity >= 3 -> Hard to fill; else competition >= 2 or scarcity >= 2 -> Competitive; else Favourable. "
                  "This rule only FLAGS a disagreement; it never decides the label.")


def assess_outlook(state):
    m = state["metrics"]
    sig, n, cov = m["signals"], m["signals"]["posting_count"], m["coverage"]
    base, warnings, models = m["baseline"]["label"], [], []
    panel_rows = [{"signal": k, "value": v, "what it means": SIGNAL_GLOSSARY.get(k, "")} for k, v in sig.items()]
    if n == 0:
        out = {"label": "Competitive", "reason": "No usable postings were found, so this label is a placeholder, not evidence-based.",
               "drivers": [], "caveats": ["No postings analysed"], "confidence": "Low", "baseline_label": base}
        return {"outlook": out, "trace": ["Outlook: no data, placeholder label"], "warnings": ["No postings -> outlook is a placeholder."],
                "events": [_ev("assess_outlook", "Judging competition for talent", "No data - placeholder label", why="Zero postings means nothing to judge.")]}
    source = "LLM"
    try:
        res, mdl = invoke_structured(OutlookAssessment, [SystemMessage(OUTLOOK_SYSTEM), HumanMessage(f"Signal panel:\n{json.dumps(sig)}")])
        models.append(mdl)
        drivers = [DriverValue(signal=k, value=sig[k]).model_dump() for k in res.drivers if k in sig]
        if not drivers:
            warnings.append("Outlook model cited no valid signals; drivers filled from the rule-based check.")
            drivers = [DriverValue(signal=k, value=sig[k]).model_dump() for k in ("posting_count", "stale_share", "distinct_employers")]
        out = {"label": res.label, "reason": res.reason.strip(), "drivers": drivers, "caveats": res.caveats}
        source = f"LLM ({mdl})"
    except LLMUnavailable as exc:
        warnings.append(f"Outlook LLM unavailable ({str(exc)[:80]}); used the rule-based label.")
        out = {"label": base, "reason": f"Rule-based assessment: {m['baseline']['competition_points']} competition and "
                                         f"{m['baseline']['scarcity_points']} scarcity indicators.",
               "drivers": [DriverValue(signal=k, value=sig[k]).model_dump() for k in ("posting_count", "stale_share", "repost_share")],
               "caveats": []}
        source = "rule-based (LLM unavailable)"
    agrees = out["label"] == base
    if not agrees:
        warnings.append(f"Outlook cross-check: model said '{out['label']}', rule-based check says '{base}' (flag only; the model label stands).")
    level, reasons = A.outlook_confidence(sig, agrees, cov, state.get("retry_count", 0) >= 2)
    out.update(confidence=level, confidence_reasons=reasons, baseline_label=base)
    return {"outlook": out, "models_used": models, "warnings": warnings, "trace": [f"Competition for talent: {out['label']} (rule check: {base})"],
            "events": [_ev("assess_outlook", "Judging competition for talent", f"{out['label']} ({out['confidence']} confidence)",
                           {"Judged by": source, "Reason given": out["reason"], "Signals it cited": [d["signal"] for d in out["drivers"]],
                            "Rule-based cross-check says": f"{base} ({m['baseline']['competition_points']} competition pts, {m['baseline']['scarcity_points']} scarcity pts)",
                            "Do the two agree?": "yes" if agrees else "NO - flagged, confidence lowered one level",
                            "Why not higher confidence": reasons or "nothing - evidence is strong",
                            "Rules": BASELINE_RULES},
                           tables=[("The signal panel the judgement was based on (null = too little data, ignored)", panel_rows)],
                           why="Python builds the panel; the LLM weighs it. Confidence reflects job-ad evidence only; candidate supply is not measured.")]}


# =========================================================== 11. write the structured brief
NARRATIVE_SYSTEM = """Write a market brief narrative from the metrics provided. Rules: summary = 2-3 sentences using ONLY numbers
present in the metrics; write shares as whole-number percentages and money with thousand separators; mention the time window.
suggested_title = a clear job title to advertise (max 6 words), chosen from the common titles list; lead_skills = 3-6 skills
copied from the provided top-skills list. If median_pay is null, do not mention any pay figure. If partial is true, say the figures
are partial. If adzuna_total_matches is greater than postings, say the figures cover the postings we could analyse out of that many matches.
You only know job ads: never claim anything about candidate supply."""


def _fmt_money(v, cur):
    return f"{cur} {v:,.0f}"


def _ids(ids, cap=40):
    return list(dict.fromkeys(ids))[:cap]


def build_insights(m: dict, req: dict, cov: dict) -> list[Insight]:
    d, s, sk, mix, ex = m["demand"], m["salary"], m["skills"], m["mix"], m["experience"]
    cur, out, n = req["currency"], [], d["n"]
    if n == 0:
        return out
    fc, oc = cov["fetch_coverage"], cov["overall"]
    scope = f"; Adzuna lists {cov['market_total']:,} for the biggest title search" if cov["market_total"] > n else ""
    out.append(Insight(finding=(f"{n} unique relevant postings from the last {d['window_days']} days ({d['recent_7d_share']:.0%} in the last 7 days) "
                                f"from {d['distinct_employers']} employers{scope}; {cov['fetch_coverage']:.0%} of Adzuna's matches were fetched."),
                       confidence=A.conf_census(fc), n_postings=n, metric="demand", evidence_ids=_ids(m["final_ids"])))
    if d["top_employers"]:
        ids = [i for e in d["top_employers"] for i in d["top_employer_ids"][e["employer"]]]
        out.append(Insight(finding="Top hiring employers: " + ", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"]) +
                                   f" - together {d['top5_share']:.0%} of postings.",
                           confidence=A.conf_census(fc), n_postings=len(ids), metric="top_employers", evidence_ids=_ids(ids)))
    out.append(Insight(finding=f"{s['disclosure_rate']:.0%} of postings state pay ({s['disclosed_n']} of {s['postings']})"
                               + (f"; another {s['predicted_n']} carry only a site-estimated salary, which was excluded." if s["predicted_n"] else "."),
                       confidence=A.conf_share(s["disclosed_n"], s["postings"], fc), n_postings=s["postings"], metric="pay_disclosure",
                       evidence_ids=_ids(s["evidence_ids"])))
    if s["disclosed_n"] >= 3:
        c = A.conf_estimate(s["disclosed_n"], fc)
        if s["inferred_period_n"] / s["disclosed_n"] > 0.3:
            c = A.downgrade(c)
        out.append(Insight(finding=(f"Typical pay (middle 50%) is {_fmt_money(s['p25'], cur)} - {_fmt_money(s['p75'], cur)} per year, median "
                                    f"{_fmt_money(s['median'], cur)}; full spread {_fmt_money(s['min'], cur)} - {_fmt_money(s['max'], cur)}; "
                                    f"based on {s['disclosed_n']} postings that state pay"
                                    + (f" ({s['inferred_period_n']} needed hourly/monthly conversion)." if s["inferred_period_n"] else ".")),
                           confidence=c, n_postings=s["disclosed_n"], metric="pay", evidence_ids=_ids(s["evidence_ids"])))
    for t in sk["top"][:5]:
        out.append(Insight(finding=f"{t['skill']} is named in {t['postings']} of the {sk['with_skills_n']} postings whose partial text names a skill "
                                   f"({t['share']:.0%}); Adzuna's text is truncated, so real demand is likely higher.",
                           confidence=A.conf_share(t["postings"], sk["with_skills_n"], oc), n_postings=t["postings"],
                           metric=f"skill:{t['skill']}", evidence_ids=_ids(t["evidence_ids"])))
    if ex["known_n"] >= 5:
        bands = ", ".join(f"{b['band']} {b['share']:.0%}" for b in ex["bands"])
        ids = [i for b in ex["bands"] for i in b["evidence_ids"]]
        out.append(Insight(finding=f"Of {ex['known_n']} postings that state years of experience ({ex['stated_share']:.0%} of those read): {bands}.",
                           confidence=A.conf_estimate(ex["known_n"], oc), n_postings=ex["known_n"], metric="experience", evidence_ids=_ids(ids)))
    if mix["work_mode_n"] >= 5:
        ids = [i for v in mix["work_mode_ids"].values() for i in v]
        out.append(Insight(finding=f"Among {mix['work_mode_n']} postings that state a work mode: {mix['onsite_share']:.0%} on-site, "
                                   f"{mix['hybrid_share']:.0%} hybrid, {mix['remote_share']:.0%} remote.",
                           confidence=A.conf_estimate(mix["work_mode_n"], oc), n_postings=mix["work_mode_n"], metric="work_mode", evidence_ids=_ids(ids)))
    if mix["seniority_n"] >= 10:
        out.append(Insight(finding=f"{mix['senior_share']:.0%} of the {mix['seniority_n']} postings that state a level ask for senior/lead profiles "
                                   f"(the other {sk['base_n'] - mix['seniority_n']} state none, so this over-represents senior roles).",
                           confidence=A.conf_estimate(mix["seniority_n"], oc), n_postings=mix["seniority_n"], metric="seniority",
                           evidence_ids=_ids(mix["senior_ids"])))
    return out


def _final_questions(clarifications):
    last = max((c.get("round", 0) for c in clarifications), default=0)
    return [QA(question=c["question"], answer=c["answer"]) for c in clarifications if c["answer"] or c.get("round", 0) == last]

JD_SYSTEM = """You draft a short, realistic SAMPLE job description for the given job title, as a reference for a hiring manager.
about_role: 2-3 sentences. responsibilities: 5-6 bullets of typical day-to-day work, each starting with a verb.
nice_to_have: 2-3 optional extras.
Rules: no company name, no salary, no years of experience, no numbers at all (the system adds pay and experience from market data).
Stay within the given title, location and skills. Never say anything about candidates or candidate supply."""


def build_sample_jd(title, location, skills, band, exp_ask, draft) -> str:
    """Words come from the LLM; every number (pay, experience) is added here from the computed market data."""
    L = [f"### {title}", f"**Location:** {location}", ""]
    if draft and draft.about_role.strip():
        L += ["**About the role**", draft.about_role.strip(), ""]
    resp = [x.strip() for x in (draft.responsibilities if draft else []) if x.strip()][:6]
    if resp:
        L += ["**What you will do**"] + [f"- {x}" for x in resp] + [""]
    L.append("**What we are looking for**")
    if exp_ask:
        L.append(f"- Experience: {exp_ask.split(' (')[0]}")
    if skills:
        L.append(f"- Skills: {', '.join(skills)}")
    L.append("")
    nice = [x.strip() for x in (draft.nice_to_have if draft else []) if x.strip()][:3]
    if nice:
        L += ["**Nice to have**"] + [f"- {x}" for x in nice] + [""]
    if band:
        L += ["**Compensation**", f"- {band.currency} {band.low:,.0f} - {band.high:,.0f} per {band.period} "
                                  f"(market range from {band.based_on_postings} postings that state pay)", ""]
    if not draft:
        L.append("_Role description not generated (LLM unavailable); skills, experience and pay come from the market data._")
    L.append("_Sample only: review and adapt before publishing._")
    return "\n".join(L)


def write_brief(state):
    req, m, out = state["request"], state["metrics"], state["outlook"]
    s, sk, d, exp, cov = m["salary"], m["skills"], m["demand"], m["experience"], m["coverage"]
    partial = bool(state.get("partial"))
    stopped = bool((state.get("quota_status") or {}).get("stopped"))
    loc_label = req["location"] + (f" (widened to all of {req['country_name']})" if state.get("retry_count", 0) >= 2 else "")
    by_id = {p["id"]: p for p in state.get("postings", [])}
    insights = build_insights(m, req, cov)
    top_skill_names = [t["skill"] for t in sk["top"]]
    title_counts = Counter(by_id[i]["title"] for i in m["final_ids"] if i in by_id)
    common_titles = [t for t, _ in title_counts.most_common(8)]
    models, warnings = [], []

    summary, title, lead, rejected, narrator = None, None, None, [], "template (no LLM)"
    if d["n"] > 0:
        pay_ok = s["disclosed_n"] >= 5
        digest = {"role": req["role"], "location": loc_label, "window_days": d["window_days"], "postings": d["n"], "partial": partial,
                  "recent_7d_share": d["recent_7d_share"], "adzuna_total_matches": cov["market_total"], "employers": d["distinct_employers"],
                  "top_employers": d["top_employers"][:3], "median_pay": s.get("median") if pay_ok else None,
                  "pay_range_middle_50": [s.get("p25"), s.get("p75")] if pay_ok else None, "currency": s["currency"],
                  "pay_disclosure_rate": s["disclosure_rate"], "top_skills": top_skill_names[:10], "common_titles": common_titles,
                  "competition_for_talent": out["label"]}
        try:
            nd, mdl = invoke_structured(NarrativeDraft, [SystemMessage(NARRATIVE_SYSTEM), HumanMessage(json.dumps(digest))])
            models.append(mdl)
            narrator = f"LLM ({mdl})"
            summary, title = nd.summary.strip(), nd.suggested_title.strip()
            low = {x.lower(): x for x in top_skill_names}
            lead = [low[x.lower()] for x in nd.lead_skills if x.lower() in low][:6]
            rejected = [x for x in nd.lead_skills if x.lower() not in low]
        except LLMUnavailable as exc:
            warnings.append(f"Narrative LLM unavailable ({str(exc)[:80]}); used a template summary.")
    if not summary:
        summary = (f"Found {d['n']} relevant postings for {req['role']} in {loc_label} over the last {d['window_days']} days." if d["n"]
                   else f"No usable postings were found for {req['role']} in {loc_label}.")
    if not title or len(title.split()) > 6:
        title = common_titles[0] if common_titles else req["role"]
    if not lead:
        lead = top_skill_names[:5]

    band, note = None, ""
    if s["disclosed_n"] >= 5:
        band = SalaryBand(low=s["p25"], high=s["p75"], median=s["median"], currency=s["currency"], period="year", based_on_postings=s["disclosed_n"])
        if s["disclosed_n"] < 10:
            note = "Few postings state pay - treat the band as directional."
    else:
        note = f"Only {s['disclosed_n']} postings state pay - not enough to recommend a salary band."
    exp_ask = ""
    if exp["known_n"] >= 5:
        best = max(exp["bands"], key=lambda b: b["postings"])
        exp_ask = f"{best['band']} (asked in {best['share']:.0%} of the {exp['known_n']} postings that state it)"

    draft = None
    if d["n"] > 0:
        try:
            draft, mdl_jd = invoke_structured(JobAdDraft, [SystemMessage(JD_SYSTEM), HumanMessage(json.dumps(
                {"job_title": title, "location": loc_label, "skills": lead, "other_titles_seen": common_titles[:5]}))])
            models.append(mdl_jd)
        except LLMUnavailable as exc:
            warnings.append(f"Sample job description LLM unavailable ({str(exc)[:80]}); skills, experience and pay only.")

    sample_jd = build_sample_jd(title, loc_label, lead, band, exp_ask, draft)

    headline = Headline(postings=d["n"], employers=d["distinct_employers"], recent_7d_share=d["recent_7d_share"], window_days=d["window_days"],
                        pay_n=s["disclosed_n"], pay_disclosure_rate=s["disclosure_rate"], pay_median=s.get("median"), pay_p25=s.get("p25"),
                        pay_p75=s.get("p75"), pay_min=s.get("min"), pay_max=s.get("max"), currency=s["currency"],
                        market_total=cov["market_total"], fetched=cov["fetched"], fetch_coverage=cov["fetch_coverage"])
    counts = state.get("counts", {})
    caveats = ["Based on job ads only: candidate supply is not measured, so 'competition for talent' reflects employer demand, not how many candidates exist.",
               "Adzuna provides only part of each ad's text, so skills and experience are minimums; many ads name none."]
    if partial:
        caveats.insert(0, ("PARTIAL RESULTS: Adzuna's free daily limit was reached while fetching. This brief uses what was collected; try again tomorrow for the full set."
                           if stopped else f"PARTIAL RESULTS: a safety ceiling of {config.MAX_POSTINGS_CEILING:,} postings applied."))
    elif cov["fetch_coverage"] < 0.98:
        caveats.append(f"Fetched {cov['fetched']:,} of the postings Adzuna lists for the searched titles ({cov['fetch_coverage']:.0%}).")
    if s["disclosure_rate"] < 0.3:
        caveats.append(f"Only {s['disclosure_rate']:.0%} of ads state pay; pay figures describe those ads only (site-estimated pay is excluded).")
    if state.get("retry_count", 0) >= 1:
        caveats.append("The search was broadened (see run notes); results may include nearby places or synonym titles.")
    if counts.get("adjacent"):
        caveats.append(f"{counts['adjacent']} postings have adjacent (closely related) titles and are included.")

    notes = RunNotes(
        questions_asked=_final_questions(state.get("clarifications", [])), postings_found=counts.get("raw", 0),
        postings_after_dedupe=counts.get("unique", 0), postings_relevant=counts.get("relevant", d["n"]), postings_analysed=m["read_n"],
        broaden_retries_used=state.get("retry_count", 0), api_calls=state.get("api_calls", 0),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))), warnings=list(dict.fromkeys(state.get("warnings", []) + warnings)),
        limitations=["Adzuna returns truncated descriptions, so skills and experience reflect the snippet, not the full ad.",
                     "Competition for talent uses demand-side evidence only; candidate supply is not measured.",
                     "Site-estimated (predicted) salaries are excluded from pay statistics.",
                     "Adzuna's free daily quota can truncate fetching; the brief is then labelled partial."],
        models_used=sorted(set(state.get("models_used", []) + models)), partial=partial, coverage=cov["overall"])
    cited = {i for ins in insights for i in ins.evidence_ids}
    sources = {i: SourcePosting(title=by_id[i]["title"], company=by_id[i]["company"], url=by_id[i]["url"], created=by_id[i]["created"])
               for i in cited if i in by_id}
    brief = MarketBrief(
        role=req["role"], location=loc_label, country=req["country_name"], summary=summary, headline=headline, top_employers=[EmployerStat(**e) for e in d["top_employers_10"]],
        skills=[SkillStat(skill=t["skill"], postings=t["postings"], share=t["share"]) for t in sk["top"][:10]],
        experience=[ExperienceBand(band=b["band"], postings=b["postings"], share=b["share"]) for b in exp["bands"]],
        caveats=caveats, dropped_titles=[DroppedTitle(**x) for x in (state.get("dropped_titles") or [])[:15]],
        insights=insights, recommendations=Recommendations(suggested_title=title, salary_band=band, salary_note=note, experience_ask=exp_ask, top_skills=lead,sample_jd=sample_jd),
        hiring_outlook=HiringOutlook(**out), run_notes=notes, sources=sources)
    from .render import to_markdown
    facts = {"Insights": f"{len(insights)} findings built in Python, each with a confidence tag and posting IDs",
             "Summary / title / skills written by": narrator,
             "Skills the LLM suggested that were NOT in the computed list (dropped)": rejected or "none",
             "Salary band": (f"{band.currency} {band.low:,.0f} - {band.high:,.0f} (25th-75th percentile of {band.based_on_postings} postings)" if band else note)}
    return {"brief": brief.model_dump(), "markdown": to_markdown(brief), "models_used": models,
            "trace": ["Brief written (JSON + Markdown)"],
            "events": [_ev("write_brief", "Writing the brief", "Brief assembled", facts,
                           why="Numbers come from Python. The LLM only writes the summary and picks a title and lead skills, validated against the computed lists.")]}