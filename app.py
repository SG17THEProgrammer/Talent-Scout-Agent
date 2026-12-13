"""Streamlit UI.

Shows (1) live steps while the agent runs, (2) the brief + hiring outlook when done, and
(3) a full walkthrough: what each step saw, what it decided and why - so every number can be verified.
"""
import json

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from scout import config, runner
from scout.graph import build_graph
from scout.nodes import SIGNAL_GLOSSARY

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

NODE_LABEL = {"intake": "Understanding the request", "clarify": "Asking you for details", "plan_search": "Planning the search",
              "fetch_agent": "Agent choosing searches", "run_tools": "Fetching job postings", "dedupe": "Cleaning & de-duplicating",
              "broaden": "Broadening the search", "analyse": "Reading postings with the LLM", "compute_metrics": "Computing statistics",
              "assess_outlook": "Judging hiring outlook", "write_brief": "Writing the brief"}
STEP_ICON = {"intake": "1️⃣", "clarify": "🙋", "plan_search": "🗺️", "fetch_agent": "🤖", "run_tools": "🌐", "dedupe": "🧹",
             "broaden": "↔️", "analyse": "🔍", "compute_metrics": "🧮", "assess_outlook": "⚖️", "write_brief": "📝"}
CONF_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
OUTLOOK_ICON = {"Favourable": "✅", "Competitive": "⚔️", "Hard to fill": "🧗"}


@st.cache_resource
def get_graph():
    # One MemorySaver for the whole server process: a paused run survives Streamlit reruns.
    return build_graph(MemorySaver())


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


graph = get_graph()
ss = st.session_state
ss.setdefault("tid", None)

COUNTRY_CHOICES = {"India (Default)": ""}
COUNTRY_CHOICES.update({f"{name} ({code})": code for code, (name, _) in sorted(config.COUNTRIES.items(), key=lambda kv: kv[1][0])})


def run_stream(stream):
    """Consume graph updates and show each step live. Returns True if the run finished (not paused)."""
    with st.status("Agent is working...", expanded=True) as status:
        for node, upd in stream:
            status.update(label=NODE_LABEL.get(node, node) + "...")
            for ev in upd.get("events", []):
                render_event(ev, expander=False)
        paused = runner.pending_questions(graph, ss.tid) is not None
        status.update(label="Paused - waiting for your answers" if paused else "Finished", state="complete")
    return not paused


st.title("🧭 Talent Market Scout")
st.caption("A human-in-the-loop LangGraph agent: hiring request -> evidence-backed market brief. Job data: The Adzuna API.")

with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role", "Data Analyst")
    location = st.text_input("Location", "Bangalore")
    country_label = st.selectbox("Country", list(COUNTRY_CHOICES), help="Leave on Auto to let the agent infer it (default: India).")
    details = st.text_area("Optional details", placeholder="Seniority, Remote/on-site, etc...")
    go = st.button("Run agent", type="primary")
    if st.button("Reset"):
        ss.tid = None
        st.rerun()

if go:
    ss.tid = runner.new_thread_id()
    if run_stream(runner.start(graph, ss.tid, role, location, details, COUNTRY_CHOICES[country_label])):
        st.rerun()

paused = runner.pending_questions(graph, ss.tid) if ss.tid else None
if paused:
    st.subheader("🙋 The agent needs a bit more information")
    st.caption("The graph is paused (LangGraph interrupt). Your answers resume it on the same thread.")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"ans{i}") for i, q in enumerate(paused["questions"])]
        if st.form_submit_button("Submit answers & resume"):
            if run_stream(runner.resume(graph, ss.tid, answers)):
                st.rerun()
            else:
                st.rerun()

if ss.tid and not paused:
    vals = runner.final_values(graph, ss.tid)
    brief = vals.get("brief")
    if brief:
        o, r, n = brief["hiring_outlook"], brief["recommendations"], brief["run_notes"]
        st.header(f"{brief['role']} - {brief['location']}, {brief['country']}")
        st.markdown(brief["summary"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hiring outlook", f"{OUTLOOK_ICON[o['label']]} {o['label']}")
        c2.metric("Outlook confidence", f"{CONF_ICON[o['confidence']]} {o['confidence']}")
        c3.metric("Postings analysed", n["postings_analysed"])
        sb = r.get("salary_band")
        c4.metric("Median pay / yr", f"{sb['currency']} {sb['median']:,.0f}" if sb else "n/a")
        st.info(f"**Why {o['label']}:** {o['reason']}")
        if o["drivers"]:
            st.markdown("**What drove this call** (hover the table for meanings)")
            st.dataframe([{"signal": d["signal"], "value": d["value"], "what it means": SIGNAL_GLOSSARY.get(d["signal"], "")}
                          for d in o["drivers"]], hide_index=True)
        for cv in o["caveats"]:
            st.caption(f"⚠️ {cv}")
        st.caption(f"ℹ️ {o['basis']} Rule-based cross-check said: **{o['baseline_label']}**.")
        for w in n["warnings"]:
            st.warning(w)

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
            for ev in vals.get("events", []):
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
            sig = vals["metrics"]["signals"]
            st.dataframe([{"signal": k, "value": v, "what it means": SIGNAL_GLOSSARY.get(k, "")} for k, v in sig.items()],
                         hide_index=True)
            st.markdown("**How confidence tags are set**")
            st.markdown("- Estimates (median pay, mixes): 🟢 High >= 30 postings, 🟡 Medium 10-29, 🔴 Low < 10 (one level lower if many pay figures needed a guessed period)\n"
                        "- Shares (\"X in N postings\"): 🟢 High if N >= 40 and X >= 15; 🔴 Low if N < 15 or X < 5; otherwise 🟡 Medium\n"
                        "- Outlook: never High (only demand is measured); 🟡 Medium needs >= 30 postings and the LLM agreeing with the rule-based check")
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
            st.download_button("Download brief.md", vals["markdown"], "brief.md", "text/markdown")
            st.code(js, language="json")