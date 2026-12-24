"""All graph nodes. Each node: takes the state, returns a PARTIAL state update (a dict).

Two kinds of progress output:
  * `trace`  - one-line progress strings (live status)
  * `events` - rich records {title, decision, why, facts, tables} that the UI renders as a walkthrough
               ("what did the agent see, what did it decide, and why").

Resilience rule: every LLM call is wrapped so a failure degrades the result (with a warning in
the run notes) instead of crashing the run.
"""
import json
import re
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from . import analytics as A
from . import config
from .llm import LLMUnavailable, invoke_structured, invoke_with_tools
from .schemas import (BatchExtraction, DriverValue, HiringOutlook, Insight, MarketBrief, NarrativeDraft,
                      OutlookAssessment, QA, Recommendations, RequestAssessment, RunNotes, SalaryBand,
                      SearchPlan, SourcePosting)
from .tools import search_jobs

COUNTRY_LIST = ", ".join(f"{k}={v[0]}" for k, v in config.COUNTRIES.items())

# One-line meaning of every number the outlook is judged on (shown in the UI next to each value).
SIGNAL_GLOSSARY = {
    "posting_count": "Relevant, de-duplicated postings analysed (the sample size behind everything).",
    "recent_14d_share": "Share of postings published in the last 14 days - high = fresh, active demand.",
    "stale_share": "Share of postings older than 70% of the search window - still open after weeks, a sign roles may be hard to close.",
    "distinct_employers": "Number of different companies hiring - more employers = more competition for the same candidates.",
    "top5_employer_share": "Share of postings that come from the 5 biggest employers - high = demand concentrated in a few firms.",
    "repost_share": "Share of postings whose title+company appears more than once - reposting hints at roles that are hard to fill.",
    "pay_disclosure_rate": "Share of postings that state a salary (low = pay is hidden, so pay stats are thin).",
    "pay_known_n": "How many postings state pay - the sample size behind pay numbers.",
    "pay_median_annual": "Median advertised yearly pay (null when fewer than 5 postings state pay).",
    "pay_spread_ratio": "(75th - 25th percentile) / median pay - high = very wide pay range, often premium pay for some profiles (null when fewer than 8 postings state pay).",
    "predicted_pay_share": "Share of postings with only a site-estimated salary - these are excluded from all pay stats.",
    "skills_known_n": "Postings whose (truncated) text names at least one skill - the sample size behind skill numbers.",
    "avg_skills_per_posting": "Average number of skills named, among postings that name any (null if fewer than 10 such postings).",
    "heavy_stack_share": "Share of those postings asking for 6 or more skills - high = demanding profile, harder to match.",
    "seniority_known_n": "Postings that state a seniority level - sample size behind senior_share.",
    "senior_share": "Share of postings (that state a level) asking for senior/lead people - high = experienced talent is scarcer.",
    "work_mode_known_n": "Postings that state remote/hybrid/on-site.",
    "remote_share": "Share of postings (stating a work mode) that are remote.",
    "hybrid_share": "Share of postings (stating a work mode) that are hybrid.",
    "onsite_share": "Share of postings (stating a work mode) that are on-site.",
    "contract_known_n": "Postings that state permanent vs contract.",
    "permanent_share": "Share of postings (stating a contract type) that are permanent roles.",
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
    if hint in config.COUNTRIES:                       # explicit user choice always wins
        a.country_code = hint
    elif a.country_code not in config.COUNTRIES:       # not stated -> default market, don't pester the user
        a.country_code = config.DEFAULT_COUNTRY
        assumptions.append(f"Country not stated; assumed {config.COUNTRIES[config.DEFAULT_COUNTRY][0]}.")
    a.questions = [q.strip() for q in a.questions if q.strip()][:3]
    # --- deterministic guards on top of the LLM's opinion
    if not (a.role or role).strip():
        a.is_clear, a.questions = False, a.questions or ["Which job role are you hiring for?"]
    if not (a.location or location).strip():
        a.is_clear, a.questions = False, a.questions or ["Which city or region is the role in?"]
    if not a.is_clear and not a.questions:
        a.questions = ["Could you be more specific about the role and location?"]
    if not a.is_clear and rnd >= config.MAX_CLARIFY_ROUNDS:
        a.is_clear = True  # vague answers after the max rounds: stop asking, proceed and say so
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


# =========================================================== 2. clarify (human-in-the-loop pause)
def clarify(state):
    """Pauses the graph. interrupt() returns whatever the caller passes via Command(resume=...).
    NOTE: on resume LangGraph re-runs this node from its first line, so nothing before
    interrupt() may have side effects."""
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
PLAN_SYSTEM = """You plan a job-postings search. Give 2-4 title variants (most important first; include common synonyms and spelling forms used for the SAME job (e.g. for 'Software Engineer': 'Software Developer') , never a different role), a location string for the API, max_days_old (usually 30), and a target
number of postings (60-120).Also give location_alternates: other spellings or older names of the location that job sites might use (e.g. Gurugram -> Gurgaon, Bengaluru -> Bangalore); empty if none."""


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
        plan = SearchPlan(title_variants=[req["role"]], location_query=req["location"], max_days_old=30, target_postings=80)
        warnings.append(f"Planner LLM unavailable ({str(exc)[:80]}); used a default search plan.")
        source = "default plan (LLM unavailable)"
    variants = list(dict.fromkeys([req["role"]] + [v.strip() for v in plan.title_variants if v.strip()]))[:4]
    plan_d = {"title_variants": variants, "location_alternates": [a.strip() for a in plan.location_alternates if a.strip()][:3], "location_query": plan.location_query or req["location"],
              "max_days_old": min(max(plan.max_days_old, 7), 180),
              "target_postings": min(max(plan.target_postings, 30), config.MAX_POSTINGS_ANALYSED), "notes": plan.notes}
    # system = SystemMessage(
    #     "You are a job-search agent. Use the search_jobs tool to collect real postings. Call it once per title variant "
    #     f"(country='{req['country']}')."
    #     "Stop calling tools when you have enough postings or the plan is covered; then reply with one short sentence. "
    #     "Tool results are summaries; full postings are stored for you.")
    # human = HumanMessage(f"Search plan: {json.dumps(plan_d)}")
    return {"search_plan": plan_d, 
            # "messages": [system, human], "fetch_rounds": 0, 
            "models_used": models, "warnings": warnings,
            "trace": [f"Search plan: {len(variants)} title variants {variants}, '{plan_d['location_query']}', last {plan_d['max_days_old']} days"],
            "events": [_ev("plan_search", "Planning the search", f"Will search {len(variants)} title variants",
                           {"Planned by": source, "Title variants": variants, "Location sent to API": plan_d["location_query"],
                            "Country": req["country_name"], "Only postings newer than": f"{plan_d['max_days_old']} days",
                            "Target postings": plan_d["target_postings"]},
                           why="The plan is a suggestion: Python clamps the date window (7-180 days) and always keeps your original title first.")]}



# =========================================================== 3b. approve the plan (second human-in-the-loop pause)
def approve_plan(state):
    """Second pause: the user approves or edits the search plan before any API call is made.
    NOTE: on resume LangGraph re-runs this node from its first line, so nothing before interrupt() has side effects."""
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
            for key, lo, hi in (("max_days_old", 7, 180), ("target_postings", 30, config.MAX_POSTINGS_ANALYSED)):
                try:
                    val = min(max(int(reply[key]), lo), hi) if key in reply else plan[key]
                except (TypeError, ValueError):
                    val = plan[key]
                if val != plan[key]:
                    edits.append(f"{key} -> {val}")
                    plan[key] = val
        decision = "You edited the plan: " + "; ".join(edits) if edits else "You approved the plan as proposed"
    else:
        decision = "Plan approval is switched off (REQUIRE_PLAN_APPROVAL=0) - using the plan as proposed"

    system = SystemMessage(
        "You are a job-search agent. Use the search_jobs tool to collect real postings. Call it once per title variant "
        f"(country='{req['country']}'). "
        "Do NOT judge whether there are enough postings: the graph checks that. Stop when every title variant has been searched; then reply with one short sentence. "
        "Tool results are summaries; full postings are stored for you.")
    human = HumanMessage(f"Approved search plan: {json.dumps(plan)}")
    return {"search_plan": plan, "messages": [system, human], "fetch_rounds": 0,
            "assumptions": [f"Search plan edited by the user: {'; '.join(edits)}."] if edits else [],
            "trace": [decision],
            "events": [_ev("approve_plan", "Approving the search plan", decision,
                           {"Title variants": plan["title_variants"], "Location sent to API": plan["location_query"] or "(whole country)",
                            "Only postings newer than": f"{plan['max_days_old']} days", "Target postings": plan["target_postings"]},
                           why="Second human-in-the-loop point: the graph is paused with interrupt() before any Jobs API call, so you can fix "
                               "a bad title variant or date window. Python re-validates your edits (dates clamped to 7-180 days).")]}


# =========================================================== 4. fetch: agent <-> tools loop
def fetch_agent(state):
    try:
        ai, model = invoke_with_tools(state["messages"], [search_jobs])
    except LLMUnavailable as exc:
        # Fallback: no tool-calling model -> issue the planned searches ourselves (still via the same tool).
        plan, req = state["search_plan"], state["request"]
        calls = [{"name": "search_jobs", "id": f"fallback-{i}", "type": "tool_call",
                  "args": {"what": v, "where": plan["location_query"], "country": req["country"], "max_days_old": plan["max_days_old"]}}
                 for i, v in enumerate(plan["title_variants"]) if state.get("fetch_rounds", 0) == 0]
        ai = AIMessage(content="(fallback: planned searches executed directly)", tool_calls=calls)
        return {"messages": [ai], "fetch_rounds": state.get("fetch_rounds", 0) + 1,
                "warnings": [f"Tool-calling LLM unavailable ({str(exc)[:80]}); ran the planned searches directly."],
                "trace": ["Agent: LLM unavailable, running planned searches directly"],
                "events": [_ev("fetch_agent", "Agent choosing searches", "LLM unavailable - running the planned searches directly",
                               why="Fallback so the run still completes.")]}
    calls = list(getattr(ai, "tool_calls", []) or [])
    if not calls and state.get("fetch_rounds", 0) == 0:   # model skipped searching entirely -> run the plan ourselves
        plan, req = state["search_plan"], state["request"]
        calls = [{"name": "search_jobs", "id": f"forced-{i}", "type": "tool_call",
                  "args": {"what": v, "where": plan["location_query"], "country": req["country"], "max_days_old": plan["max_days_old"]}}
                 for i, v in enumerate(plan["title_variants"])]
        ai = AIMessage(content="(model made no searches; running the planned ones)", tool_calls=calls)
    rows = [{"search for": c["args"].get("what"), "where": c["args"].get("where") or "(whole country)",
             "days": c["args"].get("max_days_old"), "page": c["args"].get("page", 1)} for c in calls]
    decision = (f"The model decided to call the jobs tool {len(calls)}x" if calls
                else "The model finished its searches; the graph now checks whether there are enough postings")
    return {"messages": [ai], "fetch_rounds": state.get("fetch_rounds", 0) + 1, "models_used": [model],
            "trace": [f"Agent decided to call the jobs tool {len(calls)}x" if calls else "Agent finished searching"],
            "events": [_ev("fetch_agent", "Agent choosing searches", decision, {"Model": model},
                           tables=[("Searches the model asked for (tool calls)", rows)],
                           why="This is real tool calling: the model picks the arguments; Python only enforces the country and the call budget.")]}


def route_after_agent(state):
    last = state["messages"][-1]
    return "run_tools" if getattr(last, "tool_calls", None) else "dedupe"


def _location_fallbacks(where: str, alternates: list[str]) -> list[str]:
    out = [a for a in alternates if a and a.lower() != where.lower()]
    head = where.split(",")[0].strip()          # "Gurugram, India" -> "Gurugram"
    if head and head.lower() != where.lower():
        out.append(head)
    return list(dict.fromkeys(out))


def _progress(line: str):
    """Pushes a live progress line to the UI/CLI while a long node is still running."""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"progress": line})
    except Exception:  # noqa: BLE001 - progress is cosmetic; never break the run
        pass


def run_tools(state):
    """Executes every tool call (ALWAYS answers each one). The model picks the query; Python pages through results.
    Guardrails: country forced; 50 results/page forced; total API calls budgeted; 0 hits -> retry location spellings."""
    last, req = state["messages"][-1], state["request"]
    alternates = (state.get("search_plan") or {}).get("location_alternates", [])
    calls, out_msgs, new, trace, warnings, events, coverage, totals = state.get("api_calls", 0), [], [], [], [], [], [], []
    for tc in last.tool_calls:
        if tc["name"] != "search_jobs":
            out_msgs.append(ToolMessage(json.dumps({"error": "unknown tool"}), tool_call_id=tc["id"]))
            continue
        if calls >= config.MAX_API_CALLS:
            out_msgs.append(ToolMessage(json.dumps({"error": "API call budget reached; do not search more"}), tool_call_id=tc["id"]))
            events.append(_ev("run_tools", "Jobs API call skipped", "API call budget reached",
                              {"Budget": f"{config.MAX_API_CALLS} calls per run"}))
            continue
        # results_per_page is forced to 50: if the model picks 30, the "short page = last page" check would stop paging early
        plan = state["search_plan"]
        base = {**tc["args"], "country": req["country"], "results_per_page": 50,
                "max_days_old": plan["max_days_old"]}
        if tc["args"].get("where") and tc["args"]["where"].lower() != plan["location_query"].lower() and state.get("retry_count", 0) < 2:
            base["where"] = plan["location_query"]   # the user-approved location wins over the model's spelling
        first = int(base.get("page", 1) or 1)
        got, total, err = [], None, None
        for page in range(first, first + config.PAGES_PER_VARIANT):
            if calls >= config.MAX_API_CALLS:
                break
            args = {**base, "page": page}
            _progress(f"Searching Adzuna: '{args.get('what')}' in '{args.get('where') or 'whole country'}' (page {page})...")
            res = search_jobs.invoke(args)
            calls += 0 if res.get("from_cache") else 1
            if page == first and not res.get("error") and not res.get("postings") and args.get("where"):
                for alt in _location_fallbacks(args["where"], alternates):   # 0 hits: maybe Adzuna spells the place differently
                    if calls >= config.MAX_API_CALLS:
                        break
                    _progress(f"0 results for '{args['where']}' - retrying with '{alt}'...")
                    res2 = search_jobs.invoke({**args, "where": alt})
                    calls += 0 if res2.get("from_cache") else 1
                    if res2.get("postings"):
                        coverage.append(f"Location '{args['where']}' returned 0 postings on Adzuna; used '{alt}' instead.")
                        res, args, base = res2, {**args, "where": alt}, {**base, "where": alt}
                        break
            label = f"Jobs API call: '{args.get('what')}' in '{args.get('where') or 'whole country'}' (page {page})"
            if res.get("error"):
                err = res["error"]
                warnings.append(f"Jobs API: {err} (query '{args.get('what')}')")
                trace.append(f"Jobs API error for '{args.get('what')}': {err}")
                events.append(_ev("run_tools", label, "FAILED - the agent continues without this page", {"Error": err, "Query sent": args}))
                if res.get("fatal"):
                    calls = config.MAX_API_CALLS  # bad credentials: stop retrying
                break
            posts = res["postings"]
            got.extend(posts)
            total = res.get("total_available", total)
            _progress(f"Got {len(posts)} postings for '{args.get('what')}' page {page} ({total if total is not None else '?'} match on Adzuna)")
            trace.append(f"Fetched {len(posts)} postings for '{args.get('what')}' page {page} "
                         f"({total if total is not None else '?'} exist{', cached' if res.get('from_cache') else ''})")
            events.append(_ev("run_tools", label, f"Got {len(posts)} postings ({total if total is not None else '?'} match on Adzuna)",
                              {"Query sent": args, "Matching on Adzuna in total": total, "Returned in this call": len(posts),
                               "Served from local cache": bool(res.get("from_cache")),
                               "API calls used so far": f"{calls} of {config.MAX_API_CALLS}"},
                              tables=[(f"First {min(5, len(posts))} of {len(posts)} returned postings", [_row(p) for p in posts[:5]])] if page == first else [],
                              why="Adzuna returns at most 50 postings per page, most relevant first. Python keeps paging (up to "
                                  f"{config.PAGES_PER_VARIANT} pages per title) until the results run out or the API budget is hit."))
            if len(posts) < 50 or len(got) >= (total or 0):
                break
        new.extend(got)
        if total:
            totals.append({"what": base.get("what"), "total": total, "fetched": len(got)})
        if err and not got:
            out_msgs.append(ToolMessage(json.dumps({"error": err}), tool_call_id=tc["id"]))
        else:
            payload = {"returned": len(got), "total_available": total, "sample_titles": [p["title"] for p in got[:4]]}
            if not got:
                payload["note"] = ("0 postings. The location may be spelled differently on Adzuna or be too narrow. "
                                   "Do NOT conclude there are none: try an alternate spelling or where='' before stopping.")
            out_msgs.append(ToolMessage(json.dumps(payload), tool_call_id=tc["id"]))
            if total and len(got) < total:
                coverage.append(f"Coverage: Adzuna reports {total} postings matching '{base.get('what')}'; fetched the {len(got)} "
                                f"most relevant (API budget / page limit).")
    return {"messages": out_msgs, "raw_postings": new, "api_calls": calls, "warnings": warnings, "adzuna_totals": totals,
            "assumptions": coverage, "trace": trace, "events": events}


def route_after_tools(state):
    done = state.get("fetch_rounds", 0) >= config.MAX_FETCH_ROUNDS or state.get("api_calls", 0) >= config.MAX_API_CALLS
    return "dedupe" if done else "fetch_agent"


# =========================================================== 5. dedupe + relevance
_STOP = {"and", "the", "of", "for", "a", "an", "in", "at", "to", "-", "/", "&"}
import snowballstemmer
_stem = snowballstemmer.stemmer("english").stemWord

def _tokens(s):
    return {_stem(t) for t in re.findall(r"[a-z0-9\+#\.]+", s.lower()) if t not in _STOP}


def is_relevant(title: str, role: str, variants: list[str]) -> bool:
    """LOOSE pre-filter: stems, plus compound spellings ('full stack' ~ 'fullstack'). Only removes clearly unrelated titles;
    the LLM makes the final semantic call in the analyse step."""
    tt = _tokens(title)
    compact = re.sub(r"[^a-z0-9]", "", title.lower())
    for v in [role] + variants:
        vt = _tokens(v)
        if not vt:
            continue
        matched = sum(1 for w in vt if w in tt or (len(w) >= 4 and w in compact))
        score = matched / len(vt)
        if score >= 0.3 or (len(vt) == 1 and score == 1):
            return True
    return False


def dedupe(state):
    raw, req, plan = state.get("raw_postings", []), state["request"], state["search_plan"]
    kept_id, kept_key, uniq, dup_rows, irrelevant = {}, {}, [], [], []
    for p in raw:
        key = (p["title"].lower(), p["company"].lower(), p["location"].lower())
        orig, why = None, ""
        if not p["id"]:
            why = "no posting id"
        elif p["id"] in kept_id:
            orig, why = kept_id[p["id"]], "same posting id (returned by more than one search)"
        elif key in kept_key:
            orig, why = kept_key[key], "same title + company + location"
        if why:
            if len(dup_rows) < 3:
                dup_rows.append({"removed copy": f"{p['title']} - {p['company']} ({p['location']}, {p['created'][:10]})",
                                 "why removed": why,
                                 "kept instead": f"{orig['title']} - {orig['company']} ({orig['location']}, {orig['created'][:10]})" if orig else "-"})
            continue
        kept_id[p["id"]] = kept_key[key] = p
        uniq.append(p)
    rel = []
    for p in uniq:
        if is_relevant(p["title"], req["role"], plan["title_variants"]):
            rel.append(p)
        elif len(irrelevant) < 6:
            irrelevant.append({"title": p["title"], "company": p["company"], "why removed": f"no meaningful overlap with '{req['role']}'"})
    counts = {"raw": len(raw), "unique": len(uniq), "relevant": len(rel)}
    n, k = len(rel), state.get("retry_count", 0)
    if n >= config.MIN_POSTINGS:
        decision = f"Enough postings ({n} >= {config.MIN_POSTINGS}) -> go analyse"
    elif k < config.MAX_BROADEN_RETRIES:
        decision = f"Too few postings ({n} < {config.MIN_POSTINGS}) -> broaden the search (retry {k + 1} of {config.MAX_BROADEN_RETRIES})"
    else:
        decision = f"Only {n} postings but retries are used up -> continue with what we have (flagged in the brief)"
    return {"postings": rel, "counts": counts,
            "trace": [f"Dedupe: {len(raw)} fetched -> {len(uniq)} unique -> {len(rel)} pass the title pre-filter for '{req['role']}'"],
            "events": [_ev("dedupe", "Cleaning and de-duplicating", decision,
                           {"Fetched in total": len(raw), "After removing duplicates": len(uniq), "Passed the title pre-filter": len(rel),
                            "Duplicates removed": len(raw) - len(uniq), "Dropped as clearly unrelated": len(uniq) - len(rel)},
                           tables=[("Examples of duplicates removed (with the posting that was kept)", dup_rows),
                                   ("Examples dropped as clearly unrelated", irrelevant),
                                   (f"First {min(5, len(rel))} postings kept", [_row(p) for p in rel[:5]])],
                           why="Duplicates = same id or same title+company+location. The title pre-filter is deliberately loose (word stems and synonyms such as "
                               "engineering/engineer/developer). The LLM then judges relevance from title + snippet in the analyse step.")]}

def route_enough(state):
    n = len(state.get("postings", []))
    if n >= config.MIN_POSTINGS:
        return "analyse"
    return "broaden" if state.get("retry_count", 0) < config.MAX_BROADEN_RETRIES else "analyse"


def broaden(state):
    k = state.get("retry_count", 0) + 1
    n = len(state.get("postings", []))
    if k == 1:
        instr = ("Too few relevant postings. Broaden: use max_days_old=90 and search 2-3 more spellings, word orders or abbreviations of the SAME "
                 "job title as before. Do NOT switch to a broader or neighbouring role (e.g. a generic 'Software Engineer' or a "
                 "'Frontend'/'Backend' specialisation when the request is a different specialisation).")
        note = f"Search broadened (retry 1): date range widened to 90 days and synonyms added (only {n} relevant postings)."
    else:
        instr = ("Still too few. Broaden the location: call search_jobs with where='' (whole country) and max_days_old=90 "
                 "for the main title variants.")
        note = f"Search broadened (retry 2): location widened to country level (only {n} relevant postings) - results may not be location-specific."
    return {"retry_count": k, "fetch_rounds": 0, "messages": [HumanMessage(instr)], "assumptions": [note], "search_plan": {**state["search_plan"], "max_days_old": 90},
            "trace": [f"Only {n} relevant postings (< {config.MIN_POSTINGS}) - broadening search (retry {k}/{config.MAX_BROADEN_RETRIES})"],
            "events": [_ev("broaden", f"Broadening the search (retry {k} of {config.MAX_BROADEN_RETRIES})", note,
                           {"Instruction given to the agent": instr},
                           why="The spec allows at most 2 retries. Each retry widens the search; the brief records it as an assumption.")]}


# =========================================================== 6. analyse in batches (LLM extraction)
EXTRACT_SYSTEM = """You extract structured facts from job-posting snippets. For EVERY posting id given, return one item.
- relevant: true if this is the requested job or a seniority variant of it (Junior, Senior, Lead, Graduate, Intern). false if it is a different discipline, or a people-management role (Manager, Director, Supervisor) when an individual-contributor role was requested.\n - skills: concrete tools/technologies/skills named in the text (e.g. SQL, Power BI, Python). No soft skills. Max 12.
- seniority/work_mode: only if stated; otherwise 'unspecified'. Do not guess."""


def analyse(state):
    req, postings = state["request"], state.get("postings", [])
    selected = postings
    if len(postings) > config.MAX_POSTINGS_ANALYSED:
        import random
        keep = {p["id"] for p in random.Random(42).sample(postings, config.MAX_POSTINGS_ANALYSED)}
        selected = [p for p in postings if p["id"] in keep]   # random sample, not first-N (avoids bias to the first variant)
    warnings, models, trace, extractions = [], [], [], {}
    if len(postings) > config.MAX_POSTINGS_ANALYSED:
        warnings.append(f"{len(postings)} relevant postings found; analysed a random sample of {config.MAX_POSTINGS_ANALYSED} "
                        f"to stay within free-tier Adzuna/LLM limits (all statistics use this sample).")
    batches = list(_chunks(selected, config.BATCH_SIZE))
    for i, batch in enumerate(batches, 1):
        payload = [{"id": p["id"], "title": p["title"], "text": p["description"][:600]} for p in batch]
        msg = [SystemMessage(EXTRACT_SYSTEM), HumanMessage(f"Requested role: {req['role']}\nPostings:\n{json.dumps(payload)}")]
        try:
            res, m = invoke_structured(BatchExtraction, msg)
            models.append(m)
            valid, got = {p["id"] for p in batch}, 0
            for it in res.items:
                if it.id in valid:
                    extractions[it.id] = it.model_dump()
                    got += 1
            trace.append(f"Batch {i}/{len(batches)}: analysed {got}/{len(batch)} postings ({m})")
            if got < len(batch):
                warnings.append(f"Batch {i}: model returned {got} of {len(batch)} postings.")
        except LLMUnavailable as exc:
            warnings.append(f"Batch {i}/{len(batches)} failed ({str(exc)[:90]}); {len(batch)} postings used for pay/demand only.")
            trace.append(f"Batch {i}/{len(batches)} failed - continuing without skills for those postings")
    if not batches:
        trace.append("No postings to analyse")
    by_id = {p["id"]: p for p in selected}
    sample = [{"posting": by_id[i]["title"] + " - " + by_id[i]["company"], "relevant?": e["relevant"],
               "skills found in text": ", ".join(e["skills"]) or "(none in the snippet)", "seniority": e["seniority"], "work mode": e["work_mode"]}
              for i, e in list(extractions.items())[:8]]
    with_skills = sum(1 for e in extractions.values() if e["skills"])
    flagged = sum(1 for e in extractions.values() if not e["relevant"])
    capped = len(postings) > config.MAX_POSTINGS_ANALYSED
    return {"extractions": list(extractions.values()), "analysed_ids": [p["id"] for p in selected],
            "models_used": models, "warnings": warnings, "trace": trace,
            "events": [_ev("analyse", "Reading postings with the LLM", f"Analysed {len(extractions)} of {len(selected)} postings in {len(batches)} batch(es)",
                           {"Postings available": len(postings), "Sent to the LLM": len(selected),
                           "Cap (free-tier protection)": f"{config.MAX_POSTINGS_ANALYSED} postings" + (" - CAP HIT, rest skipped" if capped else " - not hit"),
                            "Batch size": config.BATCH_SIZE, "Batches": trace,
                            "Postings whose snippet names >= 1 skill": with_skills,
                            "Flagged by the LLM as a different job": flagged},
                           tables=[("Sample of what the LLM extracted", sample)],
                           why="Per posting the LLM sees only the title and the first 600 characters of Adzuna's snippet and returns skills, seniority and work mode - "
                               "only if stated (it must not guess). It does no counting or maths; that happens in Python in the next step.")]}


# =========================================================== 7. metrics (pure Python)
def compute_metrics(state):
    req = state["request"]
    now = datetime.now(timezone.utc)
    ex = {e["id"]: e for e in state.get("extractions", [])}
    # all_rel = state.get("postings", [])
    # analysed_ids = set(state.get("analysed_ids", []))
    # final = [p for p in all_rel if ex.get(p["id"], {}).get("relevant", True)]   # LLM-flagged different jobs removed
    # dropped = len(all_rel) - len(final)
    # analysed = [p for p in final if p["id"] in analysed_ids]
    # demand = A.demand_stats(final, now, state["search_plan"]["max_days_old"])   # all relevant postings (no LLM needed)
    # salary = A.salary_stats(final, req["currency"])                              # all relevant postings
    # skills = A.skill_stats(analysed, ex)                                         # LLM-read sample
    # mix = A.mix_stats(analysed, ex)
    analysed_ids = set(state.get("analysed_ids", []))
    sample = [p for p in state.get("postings", []) if p["id"] in analysed_ids]   # the vetted, capped sample
    final = [p for p in sample if ex.get(p["id"], {}).get("relevant", True)]      # LLM-flagged different jobs removed
    dropped = len(sample) - len(final)
    demand = A.demand_stats(final, now, state["search_plan"]["max_days_old"])
    salary = A.salary_stats(final, req["currency"])
    skills = A.skill_stats(final, ex)
    mix = A.mix_stats(final, ex)
    signals = A.build_signals(demand, salary, skills, mix)
    base_label, base_pts = A.baseline_outlook(signals)
    metrics = {"final_ids": [p["id"] for p in final], "demand": demand, "salary": salary, "skills": skills, "mix": mix,
               "signals": signals, "baseline": {"label": base_label, **base_pts}, "llm_irrelevant_dropped": dropped}
    pay_rows = []
    for p in final:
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
    pay_facts = {"Postings analysed": salary["postings"], "State a salary": salary["disclosed_n"],
                 "Only a site-estimated salary (excluded)": salary["predicted_n"],
                 "Needed hourly/monthly -> yearly conversion": salary["inferred_period_n"],
                 "Outliers dropped (IQR rule)": salary["outliers_dropped"]}
    if salary["disclosed_n"]:
        pay_facts["Median / middle 50%"] = f"{cur} {salary['median']:,} / {salary['p25']:,} - {salary['p75']:,} per year"
    demand_facts = {"Recent (last 14 days)": f"{demand['recent_14d_share']:.0%}", f"Older than {demand['stale_after_days']} days": f"{demand['stale_share']:.0%}",
                    "Distinct employers": demand["distinct_employers"], "Dropped by LLM as a different job": dropped}
    return {"metrics": metrics,
            "trace": [f"Metrics computed over {len(final)} postings (median pay: {salary.get('median', 'n/a')}, "
                      f"top skill: {skills['top'][0]['skill'] if skills['top'] else 'n/a'})"],
            "events": [_ev("compute_metrics", "Computing the numbers (pure Python, no LLM)", f"Statistics computed over {len(final)} postings",
                           {"Demand": demand_facts, "Pay": pay_facts,
                            "Skills": f"{skills['with_skills_n']} of {skills['base_n']} postings name at least one skill; shares are computed over those"},
                           tables=[("Pay - how advertised figures became yearly numbers (sample)", pay_rows),
                                   ("Top employers", [{"employer": e["employer"], "postings": e["postings"]} for e in demand["top_employers"]]),
                                   ("Top skills (each posting counts once; spelling variants merged)",
                                    [{"skill": t["skill"], "postings": t["postings"], "share of postings that name skills": f"{t['share']:.0%}"} for t in skills["top"][:8]])],
                           why="Every number is computed from the posting records, never by the LLM, so each one can be traced to posting IDs. "
                               "Hourly/monthly pay is converted with a documented heuristic, predicted pay is excluded, outliers are trimmed.")]}


# =========================================================== 8. hiring outlook (LLM judges a Python signal panel)
OUTLOOK_SYSTEM = """You judge how hard a role will be to hire, using ONLY the numeric signal panel provided (from job postings).
Labels: Favourable = plenty of talent relative to demand, standard pay is competitive.
Competitive = many employers chasing the same profile; pay and ad quality matter.
Hard to fill = scarce talent or high demand; expect long time-to-hire or premium pay.
Weigh ALL signals, not just volume: stale/reposted ads and heavy skill stacks suggest scarcity; many recent ads from many employers
suggest competition; wide pay spread and high senior share suggest premium pay. Cite the drivers by exact signal key.
A null value means there was too little data to measure that signal: ignore it, never infer from it. The *_known_n keys
are sample sizes; do not lean on signals whose sample is small. Mention only things that appear in the panel (do not
describe work mode, contract type or seniority unless those signals are present and non-null).
You only see demand-side evidence; do not claim anything about candidate supply you cannot see."""

BASELINE_RULES = ("Competition points (1 each): >= 100 postings; >= 40 distinct employers; >= 60% posted in the last 14 days. "
                  "Scarcity points (1 each): >= 40% stale; >= 30% reposted; >= 30% heavy skill stacks; >= 40% senior; pay spread >= 0.6. "
                  "Label: scarcity >= 3 -> Hard to fill; else competition >= 2 or scarcity >= 2 -> Competitive; else Favourable.")


def assess_outlook(state):
    m = state["metrics"]
    sig, n = m["signals"], m["signals"]["posting_count"]
    base = m["baseline"]["label"]
    warnings, models = [], []
    panel_rows = [{"signal": k, "value": v, "what it means": SIGNAL_GLOSSARY.get(k, "")} for k, v in sig.items()]
    if n == 0:
        out = {"label": "Competitive", "reason": "No usable postings were found, so this label is a placeholder, not evidence-based.",
               "drivers": [], "caveats": ["No postings analysed"], "confidence": "Low", "baseline_label": base}
        return {"outlook": out, "trace": ["Outlook: no data, placeholder label"], "warnings": ["No postings -> outlook is a placeholder."],
                "events": [_ev("assess_outlook", "Judging the hiring outlook", "No data - placeholder label", why="Zero postings means nothing to judge.")]}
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
        warnings.append(f"Outlook cross-check: model said '{out['label']}', rule-based baseline says '{base}'.")
    fetched = {t["what"].lower(): t for t in state.get("adzuna_totals", [])}  # latest entry per title
    total = sum(t["total"] for t in fetched.values())
    got = sum(t.get("fetched", 0) for t in fetched.values())
    read = len(state.get("analysed_ids", [])) / max(len(state.get("postings", [])), 1)
    coverage = min(got / total, 1.0) * read if total else 0.0
    level, reasons = A.outlook_confidence(sig, agrees, coverage, state.get("retry_count", 0) >= 2)
    out.update(confidence=level, confidence_reasons=reasons, baseline_label=base)
    return {"outlook": out, "models_used": models, "warnings": warnings, "trace": [f"Hiring outlook: {out['label']} (baseline: {base})"],
            "events": [_ev("assess_outlook", "Judging the hiring outlook", f"{out['label']} ({out['confidence']} confidence)",
                           {"Judged by": source, "Reason given": out["reason"], "Signals it cited": [d["signal"] for d in out["drivers"]],
                            "Rule-based cross-check says": f"{base} ({m['baseline']['competition_points']} competition pts, {m['baseline']['scarcity_points']} scarcity pts)",
                            "Do the two agree?": "yes" if agrees else "NO - confidence lowered to Low and a warning added",
                            "Rule-based rules": BASELINE_RULES},
                           tables=[("The signal panel the judgement was based on (null = too little data, ignored)", panel_rows)],
                           why="Python builds the panel; the LLM weighs all signals together. Citing a signal that is not in the panel is rejected. "
                               "Confidence describes the demand evidence only; candidate supply is not measured.")]}


# =========================================================== 9. write the structured brief
NARRATIVE_SYSTEM = """Write a market brief narrative from the metrics provided. Rules: summary = 2-3 sentences using ONLY numbers
present in the metrics; write shares as whole-number percentages and money with thousand separators; suggested_title = a clear
job title to advertise (max 6 words), chosen from the common titles list; lead_skills = 3-6 skills copied from the provided
top-skills list. If median_pay is null, do not mention any pay figure.
If adzuna_total_matches is greater than postings, say the figures describe a sample of the most relevant postings out of that many matches.
"""


def _fmt_money(v, cur):
    return f"{cur} {v:,.0f}"


def _ids(ids, cap=40):
    return list(dict.fromkeys(ids))[:cap]


def build_insights(m: dict, req: dict, market_total: int = 0) -> list[Insight]:
    d, s, sk, mix = m["demand"], m["salary"], m["skills"], m["mix"]
    cur, out = req["currency"], []
    n = d["n"]
    if n == 0:
        return out
    scope = f" (a sample; Adzuna lists {market_total:,}+ matches)" if market_total > n else ""
    out.append(Insight(
        finding=(f"{n} relevant postings{scope}: {d['recent_14d_share']:.0%} posted in the last 14 days, "
                 f"{d['stale_share']:.0%} older than {d['stale_after_days']} days, from {d['distinct_employers']} employers."),
        confidence=A.conf_estimate(n), n_postings=n, metric="demand", evidence_ids=_ids(m["final_ids"])))
    if d["top_employers"]:
        te = d["top_employers"]
        ids = [i for e in te for i in d["top_employer_ids"][e["employer"]]]
        out.append(Insight(finding="Top hiring employers: " + ", ".join(f"{e['employer']} ({e['postings']})" for e in te) +
                                   f" - together {d['top5_share']:.0%} of postings.",
                           confidence=A.conf_estimate(len(ids)), n_postings=len(ids), metric="top_employers", evidence_ids=_ids(ids)))
    out.append(Insight(finding=f"Only {s['disclosure_rate']:.0%} of postings state pay ({s['disclosed_n']} of {s['postings']})"
                               + (f"; another {s['predicted_n']} carry only a site-estimated salary, which was excluded." if s["predicted_n"] else "."),
                       confidence=A.conf_estimate(n), n_postings=n, metric="pay_disclosure", evidence_ids=_ids(s["evidence_ids"])))
    if s["disclosed_n"] >= 3:
        c = A.conf_estimate(s["disclosed_n"])
        if s["disclosed_n"] and s["inferred_period_n"] / s["disclosed_n"] > 0.3:
            c = A.downgrade(c)  # many figures needed a guessed pay period
        out.append(Insight(finding=f"Median pay is {_fmt_money(s['median'], cur)} per year (middle 50%: {_fmt_money(s['p25'], cur)} - "
                                   f"{_fmt_money(s['p75'], cur)}), based on {s['disclosed_n']} postings that state pay"
                                   + (f"; {s['inferred_period_n']} needed hourly/monthly conversion." if s["inferred_period_n"] else "."),
                           confidence=c, n_postings=s["disclosed_n"], metric="pay", evidence_ids=_ids(s["evidence_ids"])))
    for t in sk["top"][:5]:
        out.append(Insight(finding=f"{t['skill']} is named in {t['postings']} of the {sk['with_skills_n']} postings whose text lists skills "
                                   f"({t['share']:.0%}); {sk['base_n'] - sk['with_skills_n']} truncated snippets named none.",
                           confidence=A.conf_share(t["postings"], sk["with_skills_n"]), n_postings=t["postings"], metric=f"skill:{t['skill']}",
                           evidence_ids=_ids(t["evidence_ids"])))
    if mix["work_mode_n"] >= 5:
        ids = [i for v in mix["work_mode_ids"].values() for i in v]
        out.append(Insight(finding=f"Among {mix['work_mode_n']} postings that state a work mode: {mix['onsite_share']:.0%} on-site, "
                                   f"{mix['hybrid_share']:.0%} hybrid, {mix['remote_share']:.0%} remote.",
                           confidence=A.conf_estimate(mix["work_mode_n"]), n_postings=mix["work_mode_n"], metric="work_mode", evidence_ids=_ids(ids)))
    if mix["seniority_n"] >= 10:
        out.append(Insight(finding=f"{mix['senior_share']:.0%} of the {mix['seniority_n']} postings that state a level ask for senior/lead profiles "
                                   f"(the other {d['n'] - mix['seniority_n']} state none, so this over-represents senior roles).",
                           confidence=A.conf_estimate(mix["seniority_n"]), n_postings=mix["seniority_n"], metric="seniority",
                           evidence_ids=_ids(mix["senior_ids"])))
    return out


def _final_questions(clarifications):
    """Unanswered questions that were asked again in a later round are dropped, so the notes show no duplicates."""
    last = max((c.get("round", 0) for c in clarifications), default=0)
    return [QA(question=c["question"], answer=c["answer"]) for c in clarifications if c["answer"] or c.get("round", 0) == last]

def write_brief(state):
    req, m, out = state["request"], state["metrics"], state["outlook"]
    s, sk, d = m["salary"], m["skills"], m["demand"]
    loc_label = req["location"] + (f" (widened to all of {req['country_name']})" if state.get("retry_count", 0) >= 2 else "")
    postings_by_id = {p["id"]: p for p in state.get("postings", [])}
    # insights = build_insights(m, req)
    market_total = max((t["total"] for t in state.get("adzuna_totals", []) if t.get("total")), default=0)
    insights = build_insights(m, req, market_total)
    top_skill_names = [t["skill"] for t in sk["top"]]
    title_counts = {}
    for pid in m["final_ids"]:
        t = postings_by_id[pid]["title"]
        title_counts[t] = title_counts.get(t, 0) + 1
    common_titles = sorted(title_counts, key=title_counts.get, reverse=True)[:8]
    models, warnings = [], []

    summary, title, lead, rejected_skills, narrator = None, None, None, [], "template (no LLM)"
    if d["n"] > 0:
        pay_ok = s["disclosed_n"] >= 5   # same threshold as the salary band
        digest = {"role": req["role"], "location": loc_label, "postings": d["n"], "recent_14d_share": d["recent_14d_share"], "adzuna_total_matches": market_total,
                  "employers": d["distinct_employers"], "top_employers": d["top_employers"][:3], "median_pay": s.get("median") if pay_ok else None,
                  "pay_range_middle_50": [s.get("p25"), s.get("p75")] if pay_ok else None, "currency": s["currency"], "pay_disclosure_rate": s["disclosure_rate"],
                  "top_skills": top_skill_names[:10], "common_titles": common_titles, "outlook": out["label"]}
        try:
            nd, mdl = invoke_structured(NarrativeDraft, [SystemMessage(NARRATIVE_SYSTEM), HumanMessage(json.dumps(digest))])
            models.append(mdl)
            narrator = f"LLM ({mdl})"
            summary, title = nd.summary.strip(), nd.suggested_title.strip()
            low = {x.lower(): x for x in top_skill_names}
            lead = [low[x.lower()] for x in nd.lead_skills if x.lower() in low][:6]  # must come from computed skills
            rejected_skills = [x for x in nd.lead_skills if x.lower() not in low]
        except LLMUnavailable as exc:
            warnings.append(f"Narrative LLM unavailable ({str(exc)[:80]}); used a template summary.")
    if not summary:
        summary = (f"Found {d['n']} relevant postings for {req['role']} in {loc_label}." if d["n"]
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

    counts = state.get("counts", {})
    notes = RunNotes(
        questions_asked=_final_questions(state.get("clarifications", [])),        postings_found=counts.get("raw", 0), postings_after_dedupe=counts.get("unique", 0), postings_relevant=counts.get("relevant", 0),
        postings_analysed=len(state.get("analysed_ids", [])), broaden_retries_used=state.get("retry_count", 0), api_calls=state.get("api_calls", 0),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))), warnings=list(dict.fromkeys(state.get("warnings", []) + warnings)),
        limitations=["Adzuna returns truncated descriptions, so skills reflect the snippet, not the full ad.",
                     "Hiring outlook uses demand-side evidence only; candidate supply is not measured.",
                     "Site-estimated (predicted) salaries are excluded from pay statistics.",
                     "Free-tier caps limit the number of postings analysed; see warnings."],
        models_used=sorted(set(state.get("models_used", []) + models)))
    cited = {i for ins in insights for i in ins.evidence_ids}
    sources = {i: SourcePosting(title=postings_by_id[i]["title"], company=postings_by_id[i]["company"], url=postings_by_id[i]["url"],
                                created=postings_by_id[i]["created"]) for i in cited if i in postings_by_id}
    brief = MarketBrief(
        role=req["role"], location=loc_label, country=req["country_name"], summary=summary, insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band, salary_note=note, top_skills=lead),
        hiring_outlook=HiringOutlook(**out), run_notes=notes, sources=sources)
    from .render import to_markdown
    facts = {"Insights": f"{len(insights)} findings built in Python, each with a confidence tag and the posting IDs behind it",
             "Summary / title / skills written by": narrator,
             "Skills the LLM suggested that were NOT in the computed list (dropped)": rejected_skills or "none",
             "Salary band": (f"{band.currency} {band.low:,.0f} - {band.high:,.0f} (25th-75th percentile of {band.based_on_postings} postings)"
                             if band else note)}
    return {"brief": brief.model_dump(), "markdown": to_markdown(brief), "models_used": models,
            "trace": ["Brief written (JSON + Markdown)"],
            "events": [_ev("write_brief", "Writing the brief", "Brief assembled", facts,
                           why="Findings and numbers come from Python. The LLM only writes the summary sentence and picks a title and lead skills - "
                               "and its picks are validated against the computed lists. Salary band needs at least 5 postings that state pay.")]}