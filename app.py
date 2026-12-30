"""Streamlit UI (v2): answer-first brief; the agent trace and evidence sit collapsed underneath."""
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from scout import config, history, runner
from scout.graph import build_graph
from scout.nodes import SIGNAL_GLOSSARY

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

NODE_LABEL = {"intake": "Understanding the request", "clarify": "Asking you for details", "plan_search": "Planning the search",
              "approve_plan": "Plan approved - fetching postings (can take a while)", "fetch_agent": "Agent choosing searches",
              "run_tools": "Fetching job postings", "store_raw": "Saving raw postings", "dedupe": "Removing duplicates",
              "relevance": "Judging which titles are relevant", "broaden": "Broadening the search",
              "extract_dispatch": "Preparing to read postings", "extract_batch": "Reading postings",
              "merge_employers": "Normalising employer names", "compute_metrics": "Computing statistics",
              "assess_outlook": "Judging competition for talent", "write_brief": "Writing the brief"}
STEP_ICON = {"intake": "1️⃣", "clarify": "🙋", "plan_search": "🗺️", "approve_plan": "✅", "fetch_agent": "🤖", "run_tools": "🌐",
             "store_raw": "💾", "dedupe": "🧹", "relevance": "🎯", "broaden": "↔️", "extract_dispatch": "📦", "extract_batch": "🔍",
             "merge_employers": "🏢", "compute_metrics": "🧮", "assess_outlook": "⚖️", "write_brief": "📝"}
CONF_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
OUTLOOK_ICON = {"Favourable": "✅", "Competitive": "⚔️", "Hard to fill": "🧗"}
STATUS_ICON = {"finished": "✅", "paused": "⏸️", "running": "⏳", "error": "❌"}

st.markdown("""<style>
.kpi-row{display:flex;gap:12px;flex-wrap:wrap;margin:6px 0 14px}
.kpi{flex:1 1 170px;border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:10px 14px}
.kpi .l{font-size:.75rem;opacity:.7}
.kpi .v{font-size:1.1rem;font-weight:600}
</style>""", unsafe_allow_html=True)


def _code_version() -> str:
    return "|".join(str(p.stat().st_mtime_ns) for p in sorted(Path("scout").glob("*.py")))


@st.cache_resource
def get_graph(code_version: str):
    return build_graph(MemorySaver())


def kpis(items):
    cells = "".join(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>' for label, value in items)
    st.markdown(f'<div class="kpi-row">{cells}</div>', unsafe_allow_html=True)


def _show_value(v):
    if isinstance(v, list):
        for x in v:
            st.markdown(f"- {x}")
    elif isinstance(v, dict):
        for k, x in v.items():
            st.markdown(f"- {k}: `{x}`")
    else:
        st.markdown(str(v))


def render_event_body(ev):
    if ev.get("why"):
        st.caption("ℹ️ " + ev["why"])
    for k, v in ev["facts"].items():
        if isinstance(v, (list, dict)):
            st.markdown(f"**{k}**")
            _show_value(v)
        else:
            st.markdown(f"**{k}:** {v}")
    for t in ev["tables"]:
        st.markdown(f"**{t['label']}**")
        st.dataframe(t["rows"], hide_index=True)


def render_event(ev, expander=True):
    head = f"{STEP_ICON.get(ev['node'], '•')} {ev['title']} - {ev['decision']}"
    if expander:
        with st.expander(head):
            render_event_body(ev)
    else:
        with st.container(border=True):
            st.markdown(f"**{head}**")
            render_event_body(ev)


graph = get_graph(_code_version())
ss = st.session_state
ss.setdefault("tid", None)
ss.setdefault("view", None)

COUNTRY_CHOICES = {"India (Default)": ""}
COUNTRY_CHOICES.update({f"{name} ({code})": code for code, (name, _) in sorted(config.COUNTRIES.items(), key=lambda kv: kv[1][0])})


def run_stream(stream, rec):
    """Shows each step live, saving the run after every step. Never raises: errors are saved and shown."""
    try:
        with st.status("Agent is working...", expanded=True) as status:
            for node, upd in stream:
                if node == "progress":
                    status.write("⏳ " + upd["trace"][0])
                    continue
                status.update(label=NODE_LABEL.get(node, node) + "...")
                for ev in upd.get("events", []):
                    rec["events"].append(ev)
                    render_event(ev, expander=False)
                pv = upd.get("preview")
                if pv:   # Python-only numbers, shown while the LLM is still reading
                    pay = f", median pay {pv['currency']} {pv['median_pay']:,}" if pv.get("median_pay") else ""
                    status.write(f"📊 Early look: {pv['postings']} postings, {pv['employers']} employers, "
                                 f"{pv['recent_7d_share']:.0%} posted in the last 7 days{pay}. Reading the postings now...")
                history.save(rec)
            pending = runner.pending_questions(graph, rec["id"])
            status.update(label="Paused - waiting for your answers" if pending else "Finished", state="complete")
        history.finish(rec, runner.final_values(graph, rec["id"]), pending)
    except Exception as exc:  # noqa: BLE001
        history.fail(rec, exc)
        st.error(f"The run stopped with an error: {type(exc).__name__}: {exc}. The steps completed so far are saved in the run history.")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role", "Data Analyst")
    location = st.text_input("Location", "Bangalore")
    country_label = st.selectbox("Country", list(COUNTRY_CHOICES), help="Leave on the default to let the agent infer it (default: India).")
    details = st.text_area("Optional details", placeholder="Seniority, remote/on-site, etc...")
    go = st.button("Run agent", type="primary", width="stretch")
    if st.button("🏠 Home / run history", width="stretch"):
        ss.view = None
        st.rerun()

st.title("🧭 Talent Market Scout")
st.caption("Live job-market intelligence from Adzuna postings for the hiring side: how competitive a role is, what to pay, what to ask for. "
           "Job ads only - candidate supply is not measured.")

if go:
    rid = runner.new_thread_id()
    ss.tid, ss.view = rid, rid
    rec = history.new_record(rid, role, location, COUNTRY_CHOICES[country_label], details)
    run_stream(runner.start(graph, rid, role, location, details, COUNTRY_CHOICES[country_label]), rec)
    st.rerun()

# ----------------------------------------------------------------------------- home: run history
if ss.view is None:
    st.subheader("Run history")
    runs = history.list_runs()
    if not runs:
        st.info("No runs yet. Enter a role and location in the sidebar and click **Run agent**.")
    st.caption("Every run is saved to a local database, including runs that were paused or failed.")
    for r in runs:
        with st.container(border=True):
            c1, c2 = st.columns([8, 1])
            outlook = f" · {OUTLOOK_ICON.get(r['outlook'], '')} {r['outlook']} ({r['confidence']} confidence)" if r["outlook"] else ""
            c1.markdown(f"**{r['role']} - {r['location']}** · {STATUS_ICON.get(r['status'], '')} {r['status']}{outlook}")
            c1.caption(f"{r['created'].replace('T', ' ')} UTC · {r['country'] or 'country pending'}"
                       + (f" · {r['postings']} postings read" if r["postings"] is not None else ""))
            if c2.button("Open", key=f"open_{r['id']}"):
                ss.view = r["id"]
                st.rerun()
    st.stop()

# ----------------------------------------------------------------------------- one run
rec = history.load(ss.view)
if rec is None:
    st.error("This run could not be found.")
    st.stop()

top1, top2 = st.columns([6, 1])
top1.caption(f"Run {rec['id']} · started {rec['created'].replace('T', ' ')} UTC · "
             f"{STATUS_ICON.get(rec['status'], '')} {rec['status']} · input: {rec['input']['role']} / {rec['input']['location']}")
if top2.button("← History"):
    ss.view = None
    st.rerun()

pending = runner.pending_questions(graph, rec["id"]) if rec["id"] == ss.tid else None
if rec["status"] == "paused" and pending and pending.get("kind") == "plan":
    plan = pending["plan"]
    st.subheader("🗺️ Review the search plan")
    st.caption("Second pause (LangGraph interrupt): nothing has been fetched yet. Approve as is, or edit and resume on the same thread.")
    with st.form(f"plan_{rec['id']}"):
        variants = st.text_area("Job titles to search (one per line)", "\n".join(plan["title_variants"]), height=110)
        loc = st.text_input("Location sent to the jobs API (empty = whole country)", plan["location_query"])
        days = st.number_input(f"Only postings newer than (days, max {config.MAX_DAYS_OLD_CEILING})", min_value=1,
                               max_value=config.MAX_DAYS_OLD_CEILING, value=min(int(plan["max_days_old"]), config.MAX_DAYS_OLD_CEILING))
        ok = st.form_submit_button("Approve plan & fetch postings")
    if ok:
        history.mark_running(rec)
        run_stream(runner.resume(graph, rec["id"], {"title_variants": variants.splitlines(), "location_query": loc,
                                                    "max_days_old": int(days)}), rec)
        st.rerun()
    if rec["events"]:
        with st.expander("Steps so far"):
            for ev in rec["events"]:
                render_event(ev, expander=False)
    st.stop()

if rec["status"] == "paused" and pending:
    st.subheader("🙋 The agent needs a bit more information")
    st.caption("The graph is paused (LangGraph interrupt). Your answers resume it on the same thread.")
    rnd = pending.get("round", 0)
    with st.form(f"clarify_{rnd}"):
        answers = [st.text_area(q, key=f"ans_{rec['id']}_{rnd}_{i}", height=68) for i, q in enumerate(pending["questions"])]
        submitted = st.form_submit_button("Submit answers & resume")
    if submitted:
        blanks = [q for q, a in zip(pending["questions"], answers) if not a.strip()]
        warned_key = (rnd, tuple(pending["questions"]))
        if blanks and ss.get("blank_warned") != warned_key:
            ss.blank_warned = warned_key
            st.warning(f"{len(blanks)} question(s) are still empty. Fill them in, or press submit again to continue without them.")
        else:
            ss.blank_warned = None
            history.mark_running(rec)
            run_stream(runner.resume(graph, rec["id"], answers), rec)
            st.rerun()
    if rec["events"]:
        with st.expander("Steps so far"):
            for ev in rec["events"]:
                render_event(ev, expander=False)
    st.stop()

if rec["status"] == "paused":
    st.info("This run was waiting for your answers, but the app was restarted so it can no longer be resumed. Start it again from the sidebar.")
if rec["status"] == "error":
    st.error(f"This run stopped with an error: {rec['error']}")

brief = rec.get("brief")
if not brief:
    st.subheader("Steps completed")
    for ev in rec["events"]:
        render_event(ev)
    st.stop()

# ----------------------------------------------------------------------------- ANSWER FIRST
o, r, notes = brief["hiring_outlook"], brief["recommendations"], brief["run_notes"]
h, sb = brief.get("headline"), r.get("salary_band")
st.header(f"{brief['role']} - {brief['location']}, {brief['country']}")

if notes.get("partial"):
    st.warning(next((c for c in brief.get("caveats", []) if c.startswith("PARTIAL")), "Partial results."))

banner = {"Favourable": st.success, "Competitive": st.warning, "Hard to fill": st.error}[o["label"]]
banner(f"**{OUTLOOK_ICON[o['label']]} Competition for talent: {o['label']}** ({CONF_ICON[o['confidence']]} {o['confidence']} confidence)\n\n{o['reason']}")
st.markdown(brief["summary"])

if h:
    pay_txt = (f"{h['currency']} {h['pay_p25']:,.0f} - {h['pay_p75']:,.0f}" if h.get("pay_median") else "not enough ads state pay")
    kpis([("Relevant postings", f"{h['postings']:,}"), ("Employers hiring", f"{h['employers']:,}"),
          (f"Posted in last 7 of {h['window_days']} days", f"{h['recent_7d_share']:.0%}"),
          ("Typical pay / year (middle 50%)", pay_txt)])
    if h.get("pay_median"):
        st.markdown(f"**Pay:** median {h['currency']} {h['pay_median']:,.0f}; full spread {h['currency']} {h['pay_min']:,.0f} - {h['pay_max']:,.0f}; "
                    f"{h['pay_disclosure_rate']:.0%} of ads state pay ({h['pay_n']} postings; site-estimated pay excluded).")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Skills employers ask for")
        if brief.get("skills"):
            st.bar_chart(pd.DataFrame({"postings": [s["postings"] for s in brief["skills"]]}, index=[s["skill"] for s in brief["skills"]]))
        else:
            st.caption("No skills named in the available text.")
    with c2:
        st.subheader("Experience asked")
        if any(e["postings"] for e in brief.get("experience", [])):
            st.bar_chart(pd.DataFrame({"postings": [e["postings"] for e in brief["experience"]]}, index=[e["band"] for e in brief["experience"]]))
        else:
            st.caption("Too few ads state years of experience.")
else:
    st.info("This run was made with the previous version of the app, so the new answer-first sections are not available.")

st.subheader("Recommendations for the job ad")
st.markdown(f"- **Job title:** {r['suggested_title']}")
if sb:
    st.markdown(f"- **Salary band:** {sb['currency']} {sb['low']:,.0f} - {sb['high']:,.0f} per {sb['period']} (median {sb['median']:,.0f}, from {sb['based_on_postings']} postings)")
if r.get("salary_note"):
    st.caption(r["salary_note"])
if r.get("experience_ask"):
    st.markdown(f"- **Experience to ask for:** {r['experience_ask']}")
st.markdown("- **Lead the description with:** " + (", ".join(r["top_skills"]) or "n/a"))

if brief.get("caveats"):
    st.subheader("Read this before sharing")
    for c in brief["caveats"]:
        st.markdown(f"- ⚠️ {c}")

# ----------------------------------------------------------------------------- details, collapsed
with st.expander("How confident, and why"):
    if o.get("confidence_reasons"):
        st.caption("Why not higher confidence: " + "; ".join(o["confidence_reasons"]))
    if o["drivers"]:
        st.dataframe([{"signal": d["signal"], "value": d["value"], "what it means": SIGNAL_GLOSSARY.get(d["signal"], "")} for d in o["drivers"]], hide_index=True)
    for cv in o["caveats"]:
        st.markdown(f"- ⚠️ {cv}")
    st.caption(f"{o['basis']} The rule-based check (flag only) said: **{o['baseline_label']}**.")
    st.markdown("**Confidence cutoffs:** 🟢 High = 95% margin of error within 10 points (about 100 postings for a 50/50 split); "
                "🟡 Medium = within 20 points (about 25 postings); 🔴 Low = wider. One level lower when under half of the matching postings "
                "were fetched and read, or the search was widened. Volume counts: 🟢 90%+ fetched, 🟡 50%+, 🔴 below.")

with st.expander("Insights table"):
    st.dataframe([{"finding": i["finding"], "confidence": f"{CONF_ICON[i['confidence']]} {i['confidence']}", "postings": i["n_postings"]}
                  for i in brief["insights"]], hide_index=True)

if brief.get("dropped_titles"):
    with st.expander("Titles dropped as unrelated"):
        st.caption("Only titles the LLM judged 'unrelated' are removed. Disagree? Rerun with a more specific role.")
        st.dataframe(brief["dropped_titles"], hide_index=True)

with st.expander("How the agent got here (trace)"):
    if not rec["events"]:
        st.warning("No step records found for this run.")
    for ev in rec["events"]:
        render_event(ev)

with st.expander("Evidence: the postings behind each insight"):
    for ins in brief["insights"]:
        st.markdown(f"**{CONF_ICON[ins['confidence']]} {ins['finding']}** ({ins['n_postings']} postings)")
        for pid in ins["evidence_ids"][:10]:
            s = brief["sources"].get(pid)
            if s:
                st.markdown(f"- [{s['title']} - {s['company']}]({s['url']})")
        if len(ins["evidence_ids"]) > 10:
            st.caption(f"+{len(ins['evidence_ids']) - 10} more in the JSON")

with st.expander("Numbers explained"):
    if rec.get("signals"):
        st.dataframe([{"signal": k, "value": v, "what it means": SIGNAL_GLOSSARY.get(k, "")} for k, v in rec["signals"].items()], hide_index=True)
    st.markdown("**Known limits**")
    for lim in notes["limitations"]:
        st.markdown(f"- {lim}")

with st.expander("Run notes & downloads"):
    st.markdown("**Funnel:** " + f"{notes['postings_found']} fetched -> {notes['postings_after_dedupe']} unique -> "
                f"{notes['postings_relevant']} relevant -> {notes['postings_analysed']} read by the LLM | "
                f"{notes['api_calls']} Adzuna calls | {notes['broaden_retries_used']} broaden retries | models: {', '.join(notes['models_used']) or 'none'}")
    for a in notes["assumptions"]:
        st.markdown(f"- Assumption: {a}")
    for w in notes["warnings"]:
        st.markdown(f"- ⚠️ {w}")
    for q in notes["questions_asked"]:
        st.markdown(f"- Q: {q['question']} -> A: {q['answer'] or '(no answer)'}")
    js = json.dumps(brief, indent=2, ensure_ascii=False)
    st.download_button("Download brief.json", js, "brief.json", "application/json")
    st.download_button("Download brief.md", rec["markdown"], "brief.md", "text/markdown")
    if st.button("Save as sample in samples/ folder"):
        slug = re.sub(r"[^a-z0-9]+", "-", f"{rec['input']['role']}-{rec['input']['location']}".lower()).strip("-")
        k = 1                                         # was `n`, which overwrote the run notes and broke n["questions_asked"]
        while (Path("samples") / f"{slug}-{k}").exists():
            k += 1
        out_dir = Path("samples") / f"{slug}-{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(js, encoding="utf-8")
        (out_dir / "brief.md").write_text(rec["markdown"], encoding="utf-8")
        (out_dir / "questions.json").write_text(json.dumps(notes["questions_asked"], indent=2), encoding="utf-8")
        st.success(f"Saved to {out_dir}/")
    st.code(js, language="json")