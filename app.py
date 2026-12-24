"""Streamlit UI.

Home page = run history (every run is saved to disk). Run page = live steps while the agent works,
then the brief + hiring outlook, and a full walkthrough of what every step saw, decided and why.
"""
import re
import json
from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from scout import config, history, runner
from scout.graph import build_graph
from scout.nodes import SIGNAL_GLOSSARY

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

NODE_LABEL = {"intake": "Understanding the request", "clarify": "Asking you for details", "plan_search": "Planning the search", "approve_plan": "Plan approved - fetching postings (can take a while)",
              "fetch_agent": "Agent choosing searches", "run_tools": "Fetching job postings", "dedupe": "Cleaning & de-duplicating",
              "broaden": "Broadening the search", "analyse": "Reading postings with the LLM", "compute_metrics": "Computing statistics",
              "assess_outlook": "Judging hiring outlook", "write_brief": "Writing the brief" , "analyse_batch": "Reading postings in parallel", "collect_analysis": "Merging results",}
STEP_ICON = {"intake": "1️⃣", "clarify": "🙋", "plan_search": "🗺️", "approve_plan": "✅" , "fetch_agent": "🤖", "run_tools": "🌐", "dedupe": "🧹",
             "broaden": "↔️", "analyse": "🔍", "compute_metrics": "🧮", "assess_outlook": "⚖️", "write_brief": "📝"}
CONF_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
OUTLOOK_ICON = {"Favourable": "✅", "Competitive": "⚔️", "Hard to fill": "🧗"}
STATUS_ICON = {"finished": "✅", "paused": "⏸️", "running": "⏳", "error": "❌"}

st.markdown("""<style>
.kpi-row{display:flex;gap:12px;flex-wrap:wrap;margin:6px 0 14px}
.kpi{flex:1 1 160px;border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:10px 14px}
.kpi .l{font-size:.75rem;opacity:.7}
.kpi .v{font-size:1.1rem;font-weight:600;white-space:nowrap}
</style>""", unsafe_allow_html=True)


def _code_version() -> str:
    """Changes whenever any scout/*.py file changes, so a stale cached graph is never reused."""
    return "|".join(str(p.stat().st_mtime_ns) for p in sorted(Path("scout").glob("*.py")))


# get_graph() function is cached using Streamlit's st.cache_resource, the graph does not  rebuilt on every UI rerun
@st.cache_resource
def get_graph(code_version: str):
    # One MemorySaver for the whole server process: a paused run survives Streamlit reruns.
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
    else:  # inside st.status we cannot nest expanders
        with st.container(border=True):
            st.markdown(f"**{head}**")
            render_event_body(ev)


graph = get_graph(_code_version())
ss = st.session_state
ss.setdefault("tid", None)    # the run currently held by the graph (can be paused)
ss.setdefault("view", None)   # which saved run is on screen (None = home / history)

COUNTRY_CHOICES = {"India (Default)": ""}
COUNTRY_CHOICES.update({f"{name} ({code})": code for code, (name, _) in sorted(config.COUNTRIES.items(), key=lambda kv: kv[1][0])})


def run_stream(stream, rec):
    """Show each step live, saving the run after every step. Never raises: errors are saved and shown."""
    try:
        with st.status("Agent is working...", expanded=True) as status:
            for node, upd in stream:
                if node == "progress":
                    status.update(label="Working...")
                    status.write("⏳ " + upd["trace"][0])
                    continue
                status.update(label=NODE_LABEL.get(node, node) + "...")
                for ev in upd.get("events", []):
                    rec["events"].append(ev)
                    render_event(ev, expander=False)
                    # rec["metrics"] = vals.get("metrics")
                    # rec["postings"] = vals.get("postings")
                    # rec["extractions"] = vals.get("extractions")
                history.save(rec)
            pending = runner.pending_questions(graph, rec["id"])
            status.update(label="Paused - waiting for your answers" if pending else "Finished", state="complete")
        history.finish(rec, runner.final_values(graph, rec["id"]), pending)
    except Exception as exc:  # noqa: BLE001 - keep whatever was collected and show the failure
        history.fail(rec, exc)
        st.error(f"The run stopped with an error: {type(exc).__name__}: {exc}. The steps completed so far are saved in the run history.")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role", "Data Analyst")
    location = st.text_input("Location", "Bangalore")
    country_label = st.selectbox("Country", list(COUNTRY_CHOICES), help="Leave on Auto to let the agent infer it (default: India).")
    details = st.text_area("Optional details", placeholder="Seniority, remote/on-site, etc...")
    go = st.button("Run agent", type="primary", width="stretch")
    if st.button("🏠 Home / run history", width="stretch"):
        ss.view = None
        st.rerun()

st.title("🧭 Talent Market Scout")
st.caption("A human-in-the-loop LangGraph agent: Hiring request (via form filling) -> Evidence-backed market brief. Job data API: The Adzuna API.")

if go:
    rid = runner.new_thread_id() # generate new thread id 
    ss.tid, ss.view = rid, rid
    rec = history.new_record(rid, role, location, COUNTRY_CHOICES[country_label], details)
    # run_stream : consumes the graph's execution updates.
    run_stream(runner.start(graph, rid, role, location, details, COUNTRY_CHOICES[country_label]), rec) # runner.start : initializes the graph with the user's input
    st.rerun()

# ----------------------------------------------------------------------------- home: run history
if ss.view is None:
    st.subheader("Run history")
    runs = history.list_runs()
    if not runs:
        st.info("No runs yet. Enter a role and location in the sidebar and click **Run agent**. Every run is saved here.")
    st.caption("Every run is saved to a database, including runs that were paused or failed.")
    for r in runs:
        with st.container(border=True):
            c1, c2 = st.columns([8, 1])
            outlook = f" · {OUTLOOK_ICON.get(r['outlook'], '')} {r['outlook']} ({r['confidence']} confidence)" if r["outlook"] else ""
            c1.markdown(f"**{r['role']} - {r['location']}** · {STATUS_ICON.get(r['status'], '')} {r['status']}{outlook}")
            c1.caption(f"{r['created'].replace('T', ' ')} UTC · {r['country'] or 'country pending'}"
                       + (f" · {r['postings']} postings analysed" if r["postings"] is not None else ""))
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
        days = st.number_input("Only postings newer than (days)", min_value=7, max_value=180, value=int(plan["max_days_old"]))
        target = st.number_input("Target number of postings", min_value=30,
                                 max_value=max(config.MAX_POSTINGS_ANALYSED, int(plan["target_postings"])), value=int(plan["target_postings"]))
        ok = st.form_submit_button("Approve plan & fetch postings")
    if ok:
        history.mark_running(rec)
        run_stream(runner.resume(graph, rec["id"], {"title_variants": variants.splitlines(), "location_query": loc,
                                                    "max_days_old": int(days), "target_postings": int(target)}), rec)
        st.rerun()
    if rec["events"]:
        with st.expander("Steps so far"):
            for ev in rec["events"]:
                render_event(ev, expander=False)
    st.stop()

if rec["status"] == "paused" and pending:
    st.subheader("🙋 The agent needs a bit more information")
    st.caption("The graph is paused (LangGraph interrupt). Your answers resume it on the same thread. "
               "Press Ctrl+Enter inside a box or click the button when ALL answers are filled in.")
    rnd = pending.get("round", 0)
    with st.form(f"clarify_{rnd}"):
        answers = [st.text_area(q, key=f"ans_{rec['id']}_{rnd}_{i}", height=68) for i, q in enumerate(pending["questions"])]
        submitted = st.form_submit_button("Submit answers & resume")
    if submitted:
        blanks = [q for q, a in zip(pending["questions"], answers) if not a.strip()]
        warned_key = (rnd, tuple(pending["questions"]))
        if blanks and ss.get("blank_warned") != warned_key:
            ss.blank_warned = warned_key
            st.warning(f"{len(blanks)} question(s) are still empty. Fill them in, or press submit again to continue without them "
                       "(the agent may ask again).")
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

o, r, n = brief["hiring_outlook"], brief["recommendations"], brief["run_notes"]
sb = r.get("salary_band")
st.header(f"{brief['role']} - {brief['location']}, {brief['country']}")
st.markdown(brief["summary"])
banner = {"Favourable": st.success, "Competitive": st.warning, "Hard to fill": st.error}[o["label"]]
banner(f"**{OUTLOOK_ICON[o['label']]} Hiring outlook: {o['label']}** ({CONF_ICON[o['confidence']]} {o['confidence']} confidence)\n\n{o['reason']}")
kpis([("Relevant postings counted", rec["signals"]["posting_count"] if rec.get("signals") else n["postings_analysed"]), ("Employers hiring", rec["signals"]["distinct_employers"] if rec.get("signals") else "n/a"),
      ("Median pay / year", f"{sb['currency']} {sb['median']:,.0f}" if sb else "n/a"),
      ("Pay stated in", f"{rec['signals']['pay_disclosure_rate']:.0%} of postings" if rec.get("signals") else "n/a")])
with st.expander("What drove this call, and how far to trust it"):
    if o["drivers"]:
        st.dataframe([{"signal": d["signal"], "value": d["value"], "what it means": SIGNAL_GLOSSARY.get(d["signal"], "")}
                      for d in o["drivers"]], hide_index=True)
    for cv in o["caveats"]:
        if o.get("confidence_reasons"):
            st.caption("Why not higher confidence: " + "; ".join(o["confidence_reasons"]))
        st.markdown(f"- ⚠️ {cv}")
    st.caption(f"{o['basis']} The independent rule-based cross-check said: **{o['baseline_label']}**.")
if n["warnings"]:
    with st.expander(f"⚠️ {len(n['warnings'])} warning(s) from this run"):
        for w in n["warnings"]:
            st.markdown(f"- {w}")

tabs = st.tabs(["Recommendations & insights", "How the agent got here", "Evidence", "Numbers explained", "Run notes & JSON"])
with tabs[0]:
    st.markdown(f"**Suggested job title:** {r['suggested_title']}")
    if sb:
        st.markdown(f"**Salary band:** {sb['currency']} {sb['low']:,.0f} - {sb['high']:,.0f} per {sb['period']} "
                    f"(median {sb['median']:,.0f}, from {sb['based_on_postings']} postings that state pay)")
    if r["salary_note"]:
        st.caption(r["salary_note"])
    st.markdown("**Lead the job description with:** " + (", ".join(r["top_skills"]) or "n/a"))
    st.markdown("**Insights** (confidence = how much evidence is behind each finding)")
    st.dataframe([{"finding": i["finding"], "confidence": f"{CONF_ICON[i['confidence']]} {i['confidence']}", "postings": i["n_postings"]}
                  for i in brief["insights"]], hide_index=True)
with tabs[1]:
    st.caption("Every step the agent took: what it saw, what it decided, and why. Open any step to verify it.")
    if not rec["events"]:
        st.warning("No step records found. Stop Streamlit (Ctrl+C), make sure scout/state.py and scout/nodes.py are the new versions, and start it again.")
    for ev in rec["events"]:
        render_event(ev)
with tabs[2]:
    st.caption("Every insight links to the real postings behind it.")
    for ins in brief["insights"]:
        with st.expander(f"{CONF_ICON[ins['confidence']]} {ins['finding']} ({ins['n_postings']} postings)"):
            for pid in ins["evidence_ids"][:15]:
                s = brief["sources"].get(pid)
                if s:
                    st.markdown(f"- [{s['title']} - {s['company']}]({s['url']})")
            if len(ins["evidence_ids"]) > 15:
                st.caption(f"+{len(ins['evidence_ids']) - 15} more in the JSON")
with tabs[3]:
    st.markdown("**Signals the outlook is judged on**")
    if rec.get("signals"):
        st.dataframe([{"signal": k, "value": v, "what it means": SIGNAL_GLOSSARY.get(k, "")} for k, v in rec["signals"].items()], hide_index=True)
    st.markdown("**How confidence tags are set**")
    st.markdown("- Estimates (median pay, mixes): 🟢 High >= 30 postings, 🟡 Medium 10-29, 🔴 Low < 10 (one level lower if many pay figures needed a guessed period)\n"
                "- Shares (\"X in N postings\"): 🟢 High if N >= 40 and X >= 15; 🔴 Low if N < 15 or X < 5; otherwise 🟡 Medium\n"
                "- Demand is measured); 🟡 Medium needs >= 30 postings and the LLM agreeing with the rule-based check")
    st.markdown("**Known limits**")
    for lim in n["limitations"]:
        st.markdown(f"- {lim}")
with tabs[4]:
    st.markdown("**Funnel:** " + f"{n['postings_found']} fetched -> {n['postings_after_dedupe']} unique -> "
                f"{n['postings_relevant']} relevant -> {n['postings_analysed']} analysed | "
                f"{n['api_calls']} Adzuna calls | {n['broaden_retries_used']} broaden retries | models: {', '.join(n['models_used']) or 'none'}")
    for a in n["assumptions"]:
        st.markdown(f"- Assumption: {a}")
    for q in n["questions_asked"]:
        st.markdown(f"- Q: {q['question']} -> A: {q['answer'] or '(no answer)'}")
    js = json.dumps(brief, indent=2, ensure_ascii=False)
    st.download_button("Download brief.json", js, "brief.json", "application/json")
    st.download_button("Download brief.md", rec["markdown"], "brief.md", "text/markdown")
    if st.button("Save as sample in samples/ folder"):
        slug = re.sub(r"[^a-z0-9]+", "-", f"{rec['input']['role']}-{rec['input']['location']}".lower()).strip("-")
        n = 1
        while (Path("samples") / f"{slug}-{n}").exists():
            n += 1
        out = Path("samples") / f"{slug}-{n}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(js, encoding="utf-8")
        (out / "brief.md").write_text(rec["markdown"], encoding="utf-8")
        (out / "questions.json").write_text(json.dumps(n["questions_asked"], indent=2), encoding="utf-8")
        st.success(f"Saved to {out}/")
    st.code(js, language="json")