"""Assembles the StateGraph. The ROUTING decisions live here as conditional edges."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as N
from .state import ScoutState
from . import extraction as X

def build_graph(checkpointer=None):
    g = StateGraph(ScoutState) # LangGraph workflow using your typed state schema
    for name in ("intake", "clarify", "plan_search","approve_plan", "fetch_agent", "run_tools", "dedupe", "broaden",
                  "compute_metrics", "assess_outlook", "write_brief"):
        g.add_node(name, getattr(N, name))
    
    g.add_node("analyse", X.analyse)
    g.add_node("analyse_batch", X.analyse_batch)
    g.add_node("collect_analysis", X.collect_analysis)
    g.add_edge(START, "intake")
    # DECISION 1: is the request clear?  no -> pause and ask; yes -> plan
    g.add_conditional_edges("intake", N.route_after_intake, {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "intake")          # re-assess with the user's answers
    g.add_edge("plan_search", "approve_plan")      # PAUSE 2: user approves/edits the plan
    g.add_edge("approve_plan", "fetch_agent")
    # tool-calling loop
    g.add_conditional_edges("fetch_agent", N.route_after_agent, {"run_tools": "run_tools", "dedupe": "dedupe"})
    g.add_conditional_edges("run_tools", N.route_after_tools, {"fetch_agent": "fetch_agent", "dedupe": "dedupe"})
    # DECISION 2: enough postings?  no (and retries left) -> broaden + fetch again; else analyse
    g.add_conditional_edges("dedupe", N.route_enough, {"broaden": "broaden", "analyse": "analyse"})
    g.add_edge("broaden", "fetch_agent")
    g.add_conditional_edges("analyse", X.fan_out, ["analyse_batch", "collect_analysis"])
    g.add_edge("analyse_batch", "collect_analysis")
    g.add_edge("collect_analysis", "compute_metrics")
    g.add_edge("compute_metrics", "assess_outlook")
    g.add_edge("assess_outlook", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
