"""Assembles the StateGraph. The ROUTING decisions live here as conditional edges."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as N
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "clarify", "plan_search", "approve_plan", "fetch_agent", "run_tools", "store_raw", "dedupe",
                 "relevance", "broaden", "extract_dispatch", "extract_batch", "merge_employers", "compute_metrics",
                 "assess_outlook", "write_brief"):
        g.add_node(name, getattr(N, name))

    g.add_edge(START, "intake")
    # DECISION 1: is the request clear?  no -> pause and ask; yes -> plan
    g.add_conditional_edges("intake", N.route_after_intake, {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "intake")
    g.add_edge("plan_search", "approve_plan")            # PAUSE 2: approve / edit the plan
    g.add_edge("approve_plan", "fetch_agent")
    # tool-calling loop; ends when every title is searched (or quota / safety stops it)
    g.add_conditional_edges("fetch_agent", N.route_after_agent, {"run_tools": "run_tools", "store_raw": "store_raw"})
    g.add_conditional_edges("run_tools", N.route_after_tools, {"fetch_agent": "fetch_agent", "store_raw": "store_raw"})
    g.add_edge("store_raw", "dedupe")
    g.add_edge("dedupe", "relevance")
    # DECISION 2: enough postings?  no (and retries left, quota ok) -> broaden + fetch again
    g.add_conditional_edges("relevance", N.route_enough, {"broaden": "broaden", "extract_dispatch": "extract_dispatch"})
    g.add_edge("broaden", "fetch_agent")
    # parallel extraction (Send): one branch per batch; all join at merge_employers
    g.add_conditional_edges("extract_dispatch", N.fan_out_extract, ["extract_batch", "merge_employers"])
    g.add_edge("extract_batch", "merge_employers")
    g.add_edge("merge_employers", "compute_metrics")
    g.add_edge("compute_metrics", "assess_outlook")
    g.add_edge("assess_outlook", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())