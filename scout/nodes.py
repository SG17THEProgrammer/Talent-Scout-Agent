"""All graph nodes. Each node: takes the state, returns a PARTIAL state update (a dict).

Resilience rule: every LLM call is wrapped so a failure degrades the result (with a warning in
the run notes) instead of crashing the run.
"""
import json
import re
import time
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


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# =========================================================== 1. intake (+ clarity decision)
INTAKE_SYSTEM = f"""You read a hiring request and decide if it is specific enough to search real job postings.
Supported markets (Adzuna country codes): {COUNTRY_LIST}.
Mark is_clear=false when: the role is a vague umbrella ("Engineer", "Manager", "Developer" with no field),
the location is missing/ambiguous (a state vs a city, or a place name in several countries), or a clarifying answer
was itself vague. Ask 1-3 SHORT, targeted questions (each answerable in a few words).
If is_clear=true, fill role, location, country_code, and list any assumptions you made. Never invent a country."""


def intake(state):
    role, location, details = state.get("role", ""), state.get("location", ""), state.get("details", "")
    qa = state.get("clarifications", [])
    rnd = state.get("clarification_round", 0)
    text = f"Role: {role}\nLocation: {location}\nDetails: {details or '(none)'}\n"
    if qa:
        text += "Clarifications so far:\n" + "\n".join(f"Q: {x['question']}\nA: {x['answer'] or '(no answer)'}" for x in qa)
    trace, models, warnings = [], [], []
    try:
        a, model = invoke_structured(RequestAssessment, [SystemMessage(INTAKE_SYSTEM), HumanMessage(text)])
        models.append(model)
    except LLMUnavailable as exc:
        # Degrade: trust the raw input and let the search proceed.
        a = RequestAssessment(is_clear=bool(role and location), role=role, location=location,
                              country_code=config.DEFAULT_COUNTRY,
                              assumptions=[f"LLM unavailable during intake; used the request as typed and assumed country '{config.DEFAULT_COUNTRY}'."])
        warnings.append(f"Intake LLM unavailable ({str(exc)[:80]}); request used as typed.")

    a.country_code = a.country_code.lower().strip()
    a.questions = [q.strip() for q in a.questions if q.strip()][:3]
    # --- deterministic guards on top of the LLM's opinion
    if not (a.role or role).strip():
        a.is_clear, a.questions = False, a.questions or ["Which job role are you hiring for?"]
    if not (a.location or location).strip():
        a.is_clear, a.questions = False, a.questions or ["Which city or region is the role in?"]
    if a.country_code not in config.COUNTRIES and rnd < config.MAX_CLARIFY_ROUNDS:
        a.is_clear = False
        if not any("country" in q.lower() for q in a.questions):
            a.questions = (a.questions + ["Which country is this role in?"])[:3]
    if not a.is_clear and not a.questions:
        a.questions = ["Could you be more specific about the role and location?"]
    assumptions = list(a.assumptions)
    if not a.is_clear and rnd >= config.MAX_CLARIFY_ROUNDS:
        # Vague answers after the max rounds: stop asking, proceed and say so in the brief.
        a.is_clear = True
        if a.country_code not in config.COUNTRIES:
            a.country_code = config.DEFAULT_COUNTRY
            assumptions.append(f"Country unclear after clarification; defaulted to '{config.DEFAULT_COUNTRY}'.")
        assumptions.append("Request stayed vague after clarification; proceeded with best interpretation.")

    update = {"assessment": a.model_dump(), "models_used": models, "warnings": warnings}
    if a.is_clear:
        country = a.country_code if a.country_code in config.COUNTRIES else config.DEFAULT_COUNTRY
        update["request"] = {
            "role": (a.role or role).strip(), "location": (a.location or location).strip(), "country": country,
            "country_name": config.COUNTRIES[country][0], "currency": config.COUNTRIES[country][1], "period": "year",
            "seniority": a.seniority, "work_mode": a.work_mode, "details": details,
        }
        update["assumptions"] = assumptions
        trace.append(f"Request understood: {update['request']['role']} in {update['request']['location']} ({country.upper()})")
    else:
        trace.append(f"Request is ambiguous - need {len(a.questions)} clarification(s)")
    update["trace"] = trace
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
    pairs = [{"question": q, "answer": (answers[i] if i < len(answers) else "").strip()} for i, q in enumerate(questions)]
    return {"clarifications": pairs, "clarification_round": state.get("clarification_round", 0) + 1,
            "trace": [f"Received {sum(bool(p['answer']) for p in pairs)} answer(s) from the user"]}


# =========================================================== 3. plan the search
PLAN_SYSTEM = """You plan a job-postings search. Give 2-4 title variants (most important first; include common synonyms),
a location string for the API, max_days_old (usually 30), and a target number of postings (60-120)."""


def plan_search(state):
    req = state["request"]
    ctx = f"Role: {req['role']}\nLocation: {req['location']}\nCountry: {req['country_name']}\nSeniority: {req['seniority'] or 'any'}\nDetails: {req['details'] or 'none'}"
    models, warnings = [], []
    try:
        plan, m = invoke_structured(SearchPlan, [SystemMessage(PLAN_SYSTEM), HumanMessage(ctx)])
        models.append(m)
    except LLMUnavailable as exc:
        plan = SearchPlan(title_variants=[req["role"]], location_query=req["location"], max_days_old=30, target_postings=80)
        warnings.append(f"Planner LLM unavailable ({str(exc)[:80]}); used a default search plan.")
    variants = list(dict.fromkeys([req["role"]] + [v.strip() for v in plan.title_variants if v.strip()]))[:4]
    plan_d = {"title_variants": variants, "location_query": plan.location_query or req["location"],
              "max_days_old": min(max(plan.max_days_old, 7), 180), "target_postings": min(max(plan.target_postings, 30), config.MAX_POSTINGS_ANALYSED),
              "notes": plan.notes}
    system = SystemMessage(
        "You are a job-search agent. Use the search_jobs tool to collect real postings. Call it once per title variant "
        f"(country='{req['country']}'). Request page 2 only if a variant returned a full page and more are needed. "
        "Stop calling tools when you have enough postings or the plan is covered; then reply with one short sentence. "
        "Tool results are summaries; full postings are stored for you.")
    human = HumanMessage(f"Search plan: {json.dumps(plan_d)}")
    return {"search_plan": plan_d, "messages": [system, human], "fetch_rounds": 0, "models_used": models, "warnings": warnings,
            "trace": [f"Search plan: {len(variants)} title variants {variants}, '{plan_d['location_query']}', last {plan_d['max_days_old']} days"]}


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
        ai, model = AIMessage(content="(fallback: planned searches executed directly)", tool_calls=calls), "none"
        return {"messages": [ai], "fetch_rounds": state.get("fetch_rounds", 0) + 1,
                "warnings": [f"Tool-calling LLM unavailable ({str(exc)[:80]}); ran the planned searches directly."],
                "trace": ["Agent: LLM unavailable, running planned searches directly"]}
    n = len(getattr(ai, "tool_calls", []) or [])
    return {"messages": [ai], "fetch_rounds": state.get("fetch_rounds", 0) + 1, "models_used": [model],
            "trace": [f"Agent decided to call the jobs tool {n}x" if n else "Agent finished searching"]}


def route_after_agent(state):
    last = state["messages"][-1]
    return "run_tools" if getattr(last, "tool_calls", None) else "dedupe"


def run_tools(state):
    """Executes every tool call (ALWAYS answers each one, so the message history stays valid).
    Guardrails: country is forced to the resolved country; total API calls are budgeted."""
    last, req = state["messages"][-1], state["request"]
    calls, out_msgs, new, trace, warnings = state.get("api_calls", 0), [], [], [], []
    for tc in last.tool_calls:
        if tc["name"] != "search_jobs":
            out_msgs.append(ToolMessage(json.dumps({"error": "unknown tool"}), tool_call_id=tc["id"]))
            continue
        if calls >= config.MAX_API_CALLS:
            out_msgs.append(ToolMessage(json.dumps({"error": "API call budget reached; do not search more"}), tool_call_id=tc["id"]))
            continue
        args = {**tc["args"], "country": req["country"]}
        res = search_jobs.invoke(args)
        calls += 1
        if res.get("error"):
            warnings.append(f"Jobs API: {res['error']} (query '{args.get('what')}')")
            trace.append(f"Jobs API error for '{args.get('what')}': {res['error']}")
            out_msgs.append(ToolMessage(json.dumps({"error": res["error"]}), tool_call_id=tc["id"]))
            if res.get("fatal"):
                calls = config.MAX_API_CALLS  # no point retrying with bad credentials
            continue
        posts = res["postings"]
        new.extend(posts)
        trace.append(f"Fetched {len(posts)} postings for '{args.get('what')}' in '{args.get('where') or 'country-wide'}' "
                     f"({res.get('total_available', '?')} exist{', cached' if res.get('from_cache') else ''})")
        summary = {"returned": len(posts), "total_available": res.get("total_available"),
                   "sample_titles": [p["title"] for p in posts[:4]]}
        out_msgs.append(ToolMessage(json.dumps(summary), tool_call_id=tc["id"]))
    return {"messages": out_msgs, "raw_postings": new, "api_calls": calls, "warnings": warnings, "trace": trace}


def route_after_tools(state):
    done = state.get("fetch_rounds", 0) >= config.MAX_FETCH_ROUNDS or state.get("api_calls", 0) >= config.MAX_API_CALLS
    return "dedupe" if done else "fetch_agent"


# =========================================================== 5. dedupe + relevance
_STOP = {"and", "the", "of", "for", "a", "an", "in", "at", "to", "-", "/", "&"}


def _tokens(s):
    return {t.rstrip("s") for t in re.findall(r"[a-z0-9\+#\.]+", s.lower()) if t not in _STOP}


def is_relevant(title: str, role: str, variants: list[str]) -> bool:
    tt = _tokens(title)
    for v in [role] + variants:
        vt = _tokens(v)
        if vt and vt <= tt:
            return True
    rt = _tokens(role)
    return bool(rt) and len(rt & tt) / len(rt) >= 0.6


def dedupe(state):
    raw, req, plan = state.get("raw_postings", []), state["request"], state["search_plan"]
    seen_id, seen_key, uniq = set(), set(), []
    for p in raw:
        key = (p["title"].lower(), p["company"].lower(), p["location"].lower())
        if not p["id"] or p["id"] in seen_id or key in seen_key:
            continue
        seen_id.add(p["id"])
        seen_key.add(key)
        uniq.append(p)
    rel = [p for p in uniq if is_relevant(p["title"], req["role"], plan["title_variants"])]
    counts = {"raw": len(raw), "unique": len(uniq), "relevant": len(rel)}
    return {"postings": rel, "counts": counts,
            "trace": [f"Dedupe: {len(raw)} fetched -> {len(uniq)} unique -> {len(rel)} relevant to '{req['role']}'"]}


def route_enough(state):
    n = len(state.get("postings", []))
    if n >= config.MIN_POSTINGS:
        return "analyse"
    return "broaden" if state.get("retry_count", 0) < config.MAX_BROADEN_RETRIES else "analyse"


def broaden(state):
    k = state.get("retry_count", 0) + 1
    n = len(state.get("postings", []))
    if k == 1:
        instr = ("Too few relevant postings. Broaden: use max_days_old=90 and search 2-3 additional close title synonyms "
                 "(keep the same location).")
        note = f"Search broadened (retry 1): date range widened to 90 days and synonyms added (only {n} relevant postings)."
    else:
        instr = ("Still too few. Broaden the location: call search_jobs with where='' (whole country) and max_days_old=90 "
                 "for the main title variants.")
        note = f"Search broadened (retry 2): location widened to country level (only {n} relevant postings) - results may not be location-specific."
    return {"retry_count": k, "fetch_rounds": 0, "messages": [HumanMessage(instr)], "assumptions": [note],
            "trace": [f"Only {n} relevant postings (< {config.MIN_POSTINGS}) - broadening search (retry {k}/{config.MAX_BROADEN_RETRIES})"]}


# =========================================================== 6. analyse in batches (LLM extraction)
EXTRACT_SYSTEM = """You extract structured facts from job-posting snippets. For EVERY posting id given, return one item.
- relevant: false if the posting is a different job than the requested role.
- skills: concrete tools/technologies/skills named in the text (e.g. SQL, Power BI, Python). No soft skills. Max 12.
- seniority/work_mode: only if stated; otherwise 'unspecified'. Do not guess."""


def analyse(state):
    req, postings = state["request"], state.get("postings", [])
    selected = postings[:config.MAX_POSTINGS_ANALYSED]
    warnings, models, trace, extractions = [], [], [], {}
    if len(postings) > config.MAX_POSTINGS_ANALYSED:
        warnings.append(f"{len(postings)} relevant postings found; analysed the top {config.MAX_POSTINGS_ANALYSED} by search "
                        f"relevance to stay within free-tier limits.")
    batches = list(_chunks(selected, config.BATCH_SIZE))
    for i, batch in enumerate(batches, 1):
        payload = [{"id": p["id"], "title": p["title"], "text": p["description"][:600]} for p in batch]
        msg = [SystemMessage(EXTRACT_SYSTEM), HumanMessage(f"Requested role: {req['role']}\nPostings:\n{json.dumps(payload)}")]
        try:
            res, m = invoke_structured(BatchExtraction, msg)
            models.append(m)
            valid = {p["id"] for p in batch}
            got = 0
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
    return {"extractions": list(extractions.values()), "analysed_ids": [p["id"] for p in selected],
            "models_used": models, "warnings": warnings, "trace": trace}


# =========================================================== 7. metrics (pure Python)
def compute_metrics(state):
    req = state["request"]
    now = datetime.now(timezone.utc)
    ex = {e["id"]: e for e in state.get("extractions", [])}
    selected = [p for p in state.get("postings", []) if p["id"] in set(state.get("analysed_ids", []))]
    final = [p for p in selected if ex.get(p["id"], {}).get("relevant", True)]  # drop posts the LLM flagged as another job
    dropped = len(selected) - len(final)
    demand = A.demand_stats(final, now, state["search_plan"]["max_days_old"])
    salary = A.salary_stats(final, req["currency"])
    skills = A.skill_stats(final, ex)
    mix = A.mix_stats(final, ex)
    signals = A.build_signals(demand, salary, skills, mix)
    base_label, base_pts = A.baseline_outlook(signals)
    metrics = {"final_ids": [p["id"] for p in final], "demand": demand, "salary": salary, "skills": skills, "mix": mix,
               "signals": signals, "baseline": {"label": base_label, **base_pts}, "llm_irrelevant_dropped": dropped}
    return {"metrics": metrics, "trace": [f"Metrics computed over {len(final)} postings (median pay: "
                                         f"{salary.get('median', 'n/a')}, top skill: {skills['top'][0]['skill'] if skills['top'] else 'n/a'})"]}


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


def assess_outlook(state):
    m = state["metrics"]
    sig, n = m["signals"], m["signals"]["posting_count"]
    base = m["baseline"]["label"]
    warnings, models, notes = [], [], []
    if n == 0:
        out = {"label": "Competitive", "reason": "No usable postings were found, so this label is a placeholder, not evidence-based.",
               "drivers": [], "caveats": ["No postings analysed"], "confidence": "Low", "baseline_label": base}
        return {"outlook": out, "trace": ["Outlook: no data, placeholder label"], "warnings": ["No postings -> outlook is a placeholder."]}
    try:
        res, mdl = invoke_structured(OutlookAssessment, [SystemMessage(OUTLOOK_SYSTEM),
                                     HumanMessage(f"Signal panel:\n{json.dumps(sig)}")])
        models.append(mdl)
        drivers = [DriverValue(signal=k, value=sig[k]).model_dump() for k in res.drivers if k in sig]
        if not drivers:
            warnings.append("Outlook model cited no valid signals; drivers filled from the rule-based check.")
            drivers = [DriverValue(signal=k, value=sig[k]).model_dump() for k in ("posting_count", "stale_share", "distinct_employers")]
        out = {"label": res.label, "reason": res.reason.strip(), "drivers": drivers, "caveats": res.caveats}
    except LLMUnavailable as exc:
        warnings.append(f"Outlook LLM unavailable ({str(exc)[:80]}); used the rule-based label.")
        out = {"label": base, "reason": f"Rule-based assessment: {m['baseline']['competition_points']} competition and "
                                         f"{m['baseline']['scarcity_points']} scarcity indicators.",
               "drivers": [DriverValue(signal=k, value=sig[k]).model_dump() for k in ("posting_count", "stale_share", "repost_share")],
               "caveats": []}
    if out["label"] != base:
        warnings.append(f"Outlook cross-check: model said '{out['label']}', rule-based baseline says '{base}'.")
    out.update(confidence=A.outlook_confidence(sig, out["label"] == base), baseline_label=base)
    return {"outlook": out, "models_used": models, "warnings": warnings, "trace": [f"Hiring outlook: {out['label']} (baseline: {base})"]}


# =========================================================== 9. write the structured brief
NARRATIVE_SYSTEM = """Write a market brief narrative from the metrics provided. Rules: summary = 2-3 sentences using ONLY numbers
present in the metrics; suggested_title = a clear job title to advertise (max 6 words), chosen from the common titles list;
lead_skills = 3-6 skills copied from the provided top-skills list. Write shares as whole-number percentages and money with thousand separators.
"""


def _fmt_money(v, cur):
    return f"{cur} {v:,.0f}"


def _ids(ids, cap=40):
    return list(dict.fromkeys(ids))[:cap]


def build_insights(m: dict, req: dict) -> list[Insight]:
    d, s, sk, mix = m["demand"], m["salary"], m["skills"], m["mix"]
    cur, out = req["currency"], []
    n = d["n"]
    if n == 0:
        return out
    out.append(Insight(finding=f"{n} relevant postings analysed; {d['recent_14d_share']:.0%} posted in the last 14 days and "
                               f"{d['stale_share']:.0%} older than {d['stale_after_days']} days, from {d['distinct_employers']} employers.",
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


def write_brief(state):
    req, m, out = state["request"], state["metrics"], state["outlook"]
    s, sk, d = m["salary"], m["skills"], m["demand"]
    loc_label = req["location"] + (f" (widened to all of {req['country_name']})" if state.get("retry_count", 0) >= 2 else "")
    postings_by_id = {p["id"]: p for p in state.get("postings", [])}
    insights = build_insights(m, req)
    top_skill_names = [t["skill"] for t in sk["top"]]
    title_counts = {}
    for pid in m["final_ids"]:
        t = postings_by_id[pid]["title"]
        title_counts[t] = title_counts.get(t, 0) + 1
    common_titles = sorted(title_counts, key=title_counts.get, reverse=True)[:8]
    models, warnings = [], []

    summary, title, lead = None, None, None
    if d["n"] > 0:
        digest = {"role": req["role"], "location": loc_label, "postings": d["n"], "recent_14d_share": d["recent_14d_share"],
                  "employers": d["distinct_employers"], "top_employers": d["top_employers"][:3], "median_pay": s.get("median"),
                  "pay_range_middle_50": [s.get("p25"), s.get("p75")], "currency": s["currency"], "pay_disclosure_rate": s["disclosure_rate"],
                  "top_skills": top_skill_names[:10], "common_titles": common_titles, "outlook": out["label"]}
        try:
            nd, mdl = invoke_structured(NarrativeDraft, [SystemMessage(NARRATIVE_SYSTEM), HumanMessage(json.dumps(digest))])
            models.append(mdl)
            summary, title = nd.summary.strip(), nd.suggested_title.strip()
            low = {x.lower(): x for x in top_skill_names}
            lead = [low[x.lower()] for x in nd.lead_skills if x.lower() in low][:6]  # must come from computed skills
        except LLMUnavailable as exc:
            warnings.append(f"Narrative LLM unavailable ({str(exc)[:80]}); used a template summary.")
    if not summary:
        summary = (f"Found {d['n']} relevant postings for {req['role']} in {req['location']}." if d["n"]
                   else f"No usable postings were found for {req['role']} in {req['location']}.")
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
        questions_asked=[QA(**q) for q in state.get("clarifications", [])],
        postings_found=counts.get("raw", 0), postings_after_dedupe=counts.get("unique", 0), postings_relevant=counts.get("relevant", 0),
        postings_analysed=d["n"], broaden_retries_used=state.get("retry_count", 0), api_calls=state.get("api_calls", 0),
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
    return {"brief": brief.model_dump(), "markdown": to_markdown(brief), "models_used": models,
            "trace": ["Brief written (JSON + Markdown)"]}
