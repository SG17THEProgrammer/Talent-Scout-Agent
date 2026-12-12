"""Streamlit UI: shows every step the agent takes, handles the clarification pause, and lets you
inspect the evidence (posting links) behind each insight."""
import json

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

from scout import runner
from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

NODE_LABEL = {"intake": "Understanding the request", "clarify": "Asking you for details", "plan_search": "Planning the search",
              "fetch_agent": "Agent choosing searches", "run_tools": "Fetching job postings", "dedupe": "Cleaning & de-duplicating",
              "broaden": "Broadening the search", "analyse": "Analysing postings with the LLM", "compute_metrics": "Computing statistics",
              "assess_outlook": "Judging hiring outlook", "write_brief": "Writing the brief"}
ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


@st.cache_resource
def get_graph():
    # One MemorySaver for the whole server process: a paused run survives Streamlit reruns.
    return build_graph(MemorySaver())


graph = get_graph()
ss = st.session_state
ss.setdefault("tid", None)
ss.setdefault("trace", [])
ss.setdefault("done", False)


def run_stream(stream):
    """Consume graph updates, showing live progress. Returns when the run finishes or pauses."""
    with st.status("Agent is working...", expanded=True) as status:
        for node, upd in stream:
            status.update(label=NODE_LABEL.get(node, node) + "...")
            for line in upd.get("trace", []):
                ss.trace.append((node, line))
                st.write(f"**{NODE_LABEL.get(node, node)}** - {line}")
        status.update(label="Paused - waiting for your answers" if runner.pending_questions(graph, ss.tid) else "Finished", state="complete")
    ss.done = runner.pending_questions(graph, ss.tid) is None


st.title("🧭 Talent Market Scout")
st.caption("Human-in-the-loop LangGraph agent: hiring request -> evidence-backed market brief. Job data: The Adzuna API.")

with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role", "Data Analyst")
    location = st.text_input("Location", "Bangalore")
    details = st.text_area("Optional details", placeholder="seniority, remote/on-site, currency...")
    go = st.button("Run agent", type="primary", use_container_width=True)
    if st.button("Reset", use_container_width=True):
        ss.tid, ss.trace, ss.done = None, [], False
        st.rerun()

if go:
    ss.tid, ss.trace, ss.done = runner.new_thread_id(), [], False
    run_stream(runner.start(graph, ss.tid, role, location, details))

paused = runner.pending_questions(graph, ss.tid) if ss.tid else None
if paused:
    st.subheader("The agent needs a bit more information")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"ans{i}") for i, q in enumerate(paused["questions"])]
        if st.form_submit_button("Submit answers & resume"):
            run_stream(runner.resume(graph, ss.tid, answers))
            st.rerun()

if ss.tid and not paused:
    vals = runner.final_values(graph, ss.tid)
    brief = vals.get("brief")
    if brief:
        tab1, tab2, tab3, tab4 = st.tabs(["Brief", "Evidence", "JSON", "Run trace"])
        with tab1:
            st.markdown(vals["markdown"])
        with tab2:
            st.caption("Every insight links to the postings behind it.")
            for ins in brief["insights"]:
                with st.expander(f"{ICON[ins['confidence']]} {ins['finding']}  ({ins['n_postings']} postings)"):
                    for pid in ins["evidence_ids"][:15]:
                        s = brief["sources"].get(pid)
                        if s:
                            st.markdown(f"- [{s['title']} - {s['company']}]({s['url']})")
                    if len(ins["evidence_ids"]) > 15:
                        st.caption(f"+{len(ins['evidence_ids']) - 15} more in the JSON")
        with tab3:
            js = json.dumps(brief, indent=2)
            st.download_button("Download brief.json", js, "brief.json", "application/json")
            st.download_button("Download brief.md", vals["markdown"], "brief.md", "text/markdown")
            st.code(js, language="json")
        with tab4:
            for node, line in ss.trace:
                st.write(f"`{node}` {line}")
