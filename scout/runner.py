"""Thin helpers shared by the CLI and the Streamlit app: stream a run, detect a pause, resume it."""
import uuid

from langgraph.types import Command

from .graph import build_graph

from . import config

def new_thread_id() -> str:
    return uuid.uuid4().hex[:12]


def _cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": config.LLM_CONCURRENCY}


def start(graph, thread_id, role, location, details="", country_hint=""):
    """Yields (node_name, update_dict) as each node finishes."""
    yield from _stream(graph, thread_id, {"role": role, "location": location, "details": details, "country_hint": country_hint})


def resume(graph, thread_id, answers):
    """Continue a paused run on the SAME thread with the user's answers."""
    yield from _stream(graph, thread_id, Command(resume=answers))


def _stream(graph, thread_id, payload):
    for mode, chunk in graph.stream(payload, _cfg(thread_id), stream_mode=["updates", "custom"]):
        if mode == "custom":                      # live progress lines from long nodes
            yield "progress", {"trace": [chunk.get("progress", "")]}
            continue
        for node, update in chunk.items():
            if node != "__interrupt__":
                yield node, (update or {})


def pending_questions(graph, thread_id):
    """Returns the interrupt payload ({'questions': [...]}) if the run is paused, else None."""
    st = graph.get_state(_cfg(thread_id))
    for task in st.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def final_values(graph, thread_id) -> dict:
    return graph.get_state(_cfg(thread_id)).values