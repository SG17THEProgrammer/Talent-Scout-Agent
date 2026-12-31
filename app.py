"""Streamlit UI (v2.1): compact answer-first brief; the agent trace and evidence sit collapsed underneath."""
import html
import json
import re
from datetime import datetime, timedelta, timezone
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
OUTLOOK_CLS = {"Favourable": "b-ok", "Competitive": "b-warn", "Hard to fill": "b-err"}
STATUS_ICON = {"finished": "✅", "paused": "⏸️", "running": "⏳", "error": "❌"}
STATUS_CLS = {"finished": "b-ok", "paused": "b-warn", "running": "b-info", "error": "b-err"}

IST = timezone(timedelta(hours=5, minutes=30))
esc = html.escape

st.markdown("""<style>
/* ---- tighter page: less empty space at the top ---- */
.block-container{padding-top:2.1rem !important;padding-bottom:2rem !important}
header[data-testid="stHeader"]{background:transparent}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:.5rem}
[data-testid="stSidebarHeader"]{padding-bottom:0;height:0rem}
[data-testid="stSidebarHeader"] button{
  margin-top: 40px !important;
  opacity: .85;
}
/* ---- titles ---- */
.app-title{font-size:1.75rem;font-weight:700;line-height:1.2;margin:0 0 .2rem}
.run-title{font-size:1.5rem;font-weight:700;line-height:1.25;margin:.5rem 0 .6rem}
/* ---- KPI cards ---- */
.kpi-row{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0 16px}
.kpi{position:relative;overflow:hidden;flex:1 1 200px;border-radius:14px;padding:14px 16px;color:#fff;
     box-shadow:0 4px 14px rgba(0,0,0,.35);transition:transform .15s ease, box-shadow .15s ease}
.kpi:hover{transform:translateY(-3px);box-shadow:0 8px 20px rgba(0,0,0,.45)}
.kpi .i{position:absolute;right:12px;top:8px;font-size:1rem;opacity:.9}
.kpi .l{font-size:.72rem;opacity:.9;text-transform:uppercase;letter-spacing:.05em}
.kpi .v{font-size:1.5rem;font-weight:700;margin-top:2px}
.k1{background:linear-gradient(135deg,#6366f1,#8b5cf6)}
.k2{background:linear-gradient(135deg,#0ea5e9,#22d3ee)}
.k3{background:linear-gradient(135deg,#f59e0b,#f97316)}
.k4{background:linear-gradient(135deg,#10b981,#14b8a6)}
/* ---- run history header & cards ---- */
.history-bar{display:flex;align-items:center;gap:10px;margin:0;margin-bottom:10px}
.history-title{font-size:1.4rem;font-weight:700;margin:0;line-height:1.2;letter-spacing:-0.01em}
.history-pill{font-size:.74rem;font-weight:600;padding:2px 9px;border-radius:999px;
              background:rgba(99,102,241,.16);color:#a5b4fc;border:1px solid rgba(99,102,241,.32)}
/* Give bordered containers generous, non-clipping internal padding */
div[data-testid="stVerticalBlockBorderWrapper"]{
    border-radius:12px !important;
    border:1px solid rgba(255,255,255,.10) !important;
    border-left:3px solid rgba(99,102,241,.65) !important;
    background:rgba(255,255,255,.025) !important;
    margin-bottom:10px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] > div{
    padding:14px 18px !important;
    overflow:visible !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover{
    border-color:rgba(129,140,248,.38) !important;
    border-left-color:#818cf8 !important;
    background:rgba(255,255,255,.04) !important;
}
.rc-main{display:flex;flex-direction:column;gap:5px;padding:2px 0;line-height:1.35;margin-bottom:20px}
.rc-title{font-size:1.05rem;font-weight:650;line-height:1.3;margin:0}
.rc-meta{font-size:.82rem;color:rgba(255,255,255,.68);display:flex;align-items:center;gap:6px;flex-wrap:wrap;line-height:1.3}
.rc-badges{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:4px}
.rc-time-box{text-align:left;line-height:1.4;padding:2px 0 2px 14px;border-left:1px solid rgba(255,255,255,.10)}
.rc-time{font-size:.88rem;font-weight:600;color:rgba(255,255,255,.92)}
.rc-sub{font-size:.76rem;color:rgba(255,255,255,.55)}
.badge{display:inline-flex;align-items:center;gap:4px;padding:3px 9px;border-radius:999px;font-size:.72rem;font-weight:600;border:1px solid transparent;line-height:1.25}
.b-ok{background:rgba(34,197,94,.12);color:#4ade80;border-color:rgba(34,197,94,.28)}
.b-warn{background:rgba(245,158,11,.12);color:#fbbf24;border-color:rgba(245,158,11,.28)}
.b-err{background:rgba(244,63,94,.12);color:#fda4af;border-color:rgba(244,63,94,.28)}
.b-info{background:rgba(59,130,246,.12);color:#93c5fd;border-color:rgba(59,130,246,.28)}
.b-muted{background:rgba(148,163,184,.12);color:#cbd5e1;border-color:rgba(148,163,184,.24)}
/* ---- clean indigo Open button inside history cards ---- */
div[data-testid="stVerticalBlockBorderWrapper"] button[kind="primary"]{
    background:#4f46e5 !important;
    border-color:#6366f1 !important;
    color:#fff !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] button[kind="primary"]:hover{
    background:#4338ca !important;
    border-color:#818cf8 !important;
}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def _startup_cleanup():
    """Once per server start: expire old cache entries and delete runs older than RETENTION_DAYS."""
    try:
        history.purge()
    except Exception:  # noqa: BLE001 - housekeeping must never stop the app
        pass
    return True


_startup_cleanup()


def when(iso: str):
    """'2026-12-30T10:35:39+00:00' -> ('30 Dec 2026, 4:05 PM IST', '10:35 AM UTC')."""
    try:
        dt = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return iso or "", ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    i, u = dt.astimezone(IST), dt.astimezone(timezone.utc)
    t = lambda x: x.strftime("%I:%M %p").lstrip("0")  # noqa: E731
    return f"{i:%d %b %Y}, {t(i)} IST", f"{t(u)} UTC"


def _code_version() -> str:
    return "|".join(str(p.stat().st_mtime_ns) for p in sorted(Path("scout").glob("*.py")))


@st.cache_resource
def get_graph(code_version: str):
    return build_graph(MemorySaver())


def kpis(items):
    """items: (icon, label, value, css class)"""
    cells = "".join(f'<div class="kpi {cls}"><div class="i">{icon}</div><div class="l">{label}</div><div class="v">{value}</div></div>'
                    for icon, label, value, cls in items)
    st.markdown(f'<div class="kpi-row">{cells}</div>', unsafe_allow_html=True)


def bar(rows, x, y, ordered=False, horizontal=True):
    """Bar chart that keeps the biggest bar first (or the given order when ordered=True)."""
    st.bar_chart(pd.DataFrame(rows), x=x, y=y, sort=False if ordered else f"-{y}", horizontal=horizontal)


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
    if config.ADMIN_MODE:
        with st.expander("🗄️ Storage"):
            s = history.stats()
            st.caption(f"{s['size_mb']} MB · {s['runs']} runs · {s['job_postings']:,} postings · {s['api_cache']} cached Adzuna pages")
            st.caption(f"Runs older than {config.RETENTION_DAYS or '∞'} days are removed automatically at startup.")
            if st.button("Clear Adzuna cache", width="stretch"):
                st.toast(f"Cleared {history.clear_api_cache()} cached pages")
                st.rerun()
            days = st.number_input("Delete runs older than (days)", min_value=1, max_value=365, value=config.RETENTION_DAYS or 30)
            if st.button("Delete old runs", width="stretch"):
                st.toast(f"Deleted {history.purge(int(days))} runs")
                st.rerun()
            if st.button("Compact database", width="stretch"):
                history.vacuum()
                st.toast("Database compacted")
                st.rerun()

st.markdown('<div class="app-title">🧭 Talent Market Scout</div>', unsafe_allow_html=True)
st.caption("Live job-market intelligence from real-time postings for the hiring side: how competitive a role is, what to pay, what to ask for and many more.\n"
"Job ads taken in to account - candidate supply is not measured.")

if go:
    rid = runner.new_thread_id()
    ss.tid, ss.view = rid, rid
    rec = history.new_record(rid, role, location, COUNTRY_CHOICES[country_label], details)
    run_stream(runner.start(graph, rid, role, location, details, COUNTRY_CHOICES[country_label]), rec)
    st.rerun()

# ----------------------------------------------------------------------------- home: run history
if ss.view is None:
    runs = history.list_runs()

    hdr_l, hdr_r = st.columns([2.2, 1.3], vertical_alignment="center")
    with hdr_l:
        count_txt = f"{len(runs)} run{'s' if len(runs) != 1 else ''}"
        st.markdown(
            f'<div class="history-bar">'
            f'  <span class="history-title">Run history</span>'
            f'  <span class="history-pill">{count_txt}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    search_q = ""
    with hdr_r:
        if runs:
            search_q = st.text_input(
                "Filter runs",
                placeholder="Search role, location, status...",
                label_visibility="collapsed",
            ).strip().lower()

    if not runs:
        st.info("No runs yet. Enter a role and location in the sidebar and click **Run agent**.")
    else:
        filtered = [
            r for r in runs
            if not search_q
            or search_q in (r.get("role") or "").lower()
            or search_q in (r.get("location") or "").lower()
            or search_q in (r.get("country") or "").lower()
            or search_q in (r.get("status") or "").lower()
        ]
        if not filtered:
            st.caption(f"No runs match **{search_q}**.")
        for r in filtered:
            ist, utc = when(r["created"])
            badges = (
                f'<span class="badge {STATUS_CLS.get(r["status"], "b-info")}">'
                f'{STATUS_ICON.get(r["status"], "")} {esc(r["status"])}</span>'
            )
            if r["outlook"]:
                badges += (
                    f'<span class="badge {OUTLOOK_CLS.get(r["outlook"], "b-info")}">'
                    f'{OUTLOOK_ICON.get(r["outlook"], "")} {esc(r["outlook"])}</span>'
                    f'<span class="badge b-muted">'
                    f'{CONF_ICON.get(r["confidence"], "")} {esc(r["confidence"])} confidence</span>'
                )
            postings_meta = (
                f'<span>·</span><span>{r["postings"]:,} postings read</span>'
                if r["postings"] is not None else ""
            )
            with st.container(border=True):
                c1, c2, c3 = st.columns([2.1, 1.35, 1.15], vertical_alignment="center", gap="medium")
                with c1:
                    st.markdown(
                        f'<div class="rc-main">'
                        f'  <div class="rc-title">{esc(r["role"])} <span style="opacity:.45">·</span> {esc(r["location"])}</div>'
                        f'  <div class="rc-meta"><span>{esc(r["country"] or "country pending")}</span>{postings_meta}</div>'
                        f'  <div class="rc-badges">{badges}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f'<div class="rc-time-box">'
                        f'  <div class="rc-time">{ist}</div>'
                        f'  <div class="rc-sub">{utc}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c3:
                    a_open, a_del = st.columns([1.0, 1.0], gap="small")
                    if a_open.button("Open", key=f"open_{r['id']}", type="primary", use_container_width=True):
                        ss.view = r["id"]
                        st.rerun()
                    if config.ADMIN_MODE:    
                        with a_del.popover("Delete", use_container_width=True):
                            st.caption("Delete this run permanently?")
                            if st.button("Yes, delete", key=f"del_{r['id']}", type="primary", use_container_width=True):
                                history.delete_run(r["id"])
                                if ss.tid == r["id"]:
                                    ss.tid = None
                                st.rerun()
    st.stop()

# ----------------------------------------------------------------------------- one run
rec = history.load(ss.view)
if rec is None:
    st.error("This run could not be found.")
    st.stop()

top1, top2 = st.columns([8, 1], vertical_alignment="center")
ist, utc = when(rec["created"])
top1.caption(f"🕒 {ist} ({utc}) · {STATUS_ICON.get(rec['status'], '')} {rec['status']} · "
             f"input: {rec['input']['role']} / {rec['input']['location']}")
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
st.markdown(f'<div class="run-title">{esc(brief["role"])} · {esc(brief["location"])}, {esc(brief["country"])}</div>', unsafe_allow_html=True)

if notes.get("partial"):
    st.warning(next((c for c in brief.get("caveats", []) if c.startswith("PARTIAL")), "Partial results."))

banner = {"Favourable": st.success, "Competitive": st.warning, "Hard to fill": st.error}[o["label"]]
banner(f"**{OUTLOOK_ICON[o['label']]} Competition for talent: {o['label']}** ({CONF_ICON[o['confidence']]} {o['confidence']} confidence)\n\n{o['reason']}")
st.markdown(brief["summary"])

if h:
    pay_txt = (f"{h['currency']} {h['pay_p25']:,.0f} - {h['pay_p75']:,.0f}" if h.get("pay_median") else "not enough ads state pay")
    kpis([("📌", "Relevant postings", f"{h['postings']:,}", "k1"),
          ("🏢", "Employers hiring", f"{h['employers']:,}", "k2"),
          ("⚡", f"Posted in last 7 of {h['window_days']} days", f"{h['recent_7d_share']:.0%}", "k3"),
          ("💰", "Typical pay / year (middle 50%)", pay_txt, "k4")])
    if h.get("pay_median"):
        st.markdown(f"**Pay:** median {h['currency']} {h['pay_median']:,.0f}; full spread {h['currency']} {h['pay_min']:,.0f} - {h['pay_max']:,.0f}; "
                    f"{h['pay_disclosure_rate']:.0%} of ads state pay ({h['pay_n']} postings; site-estimated pay excluded).")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Skills employers ask for")
        if brief.get("skills"):
            bar(
                [{"skill": s, "postings": p} for s, p in {
                    (s["skill"].lower().capitalize(), s["postings"])
                    for s in brief["skills"]
                }],
                "skill",
                "postings"
            )
        else:
            st.caption("No skills named in the available text.")
    with c2:
        st.subheader("Experience required")
        if any(e["postings"] for e in brief.get("experience", [])):
            bar([{"band": e["band"], "postings": e["postings"]} for e in brief["experience"]], "band", "postings",
                ordered=True, horizontal=False)
        else:
            st.caption("Too few ads state years of experience.")
    st.subheader("Top hiring employers")
    emps = brief.get("top_employers") or []
    if emps:
        e1, e2 = st.columns(2)
        with e1:
            bar([{"employer": e["employer"], "postings": e["postings"]} for e in emps], "employer", "postings")
        with e2:
            st.dataframe([{"Employer": e["employer"], "Postings": e["postings"], "Share": round(e["share"] * 100, 1)} for e in emps],
                         hide_index=True, width="stretch",
                         column_config={"Share": st.column_config.ProgressColumn("Share of postings", format="%.1f%%",
                                                                                 min_value=0, max_value=100)})
    else:
        st.caption("Employer breakdown not available for this run (made with an earlier version).")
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
if r.get("sample_jd"):
    with st.expander("📄 Sample job description (for reference)", expanded=True):
        t_view, t_copy = st.tabs(["Preview", "Copy text"])
        t_view.markdown(r["sample_jd"])
        t_copy.code(r["sample_jd"], language="markdown")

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
    if config.ADMIN_MODE and st.button("Save as sample in samples/ folder"):
        slug = re.sub(r"[^a-z0-9]+", "-", f"{rec['input']['role']}-{rec['input']['location']}".lower()).strip("-")
        k = 1
        while (Path("samples") / f"{slug}-{k}").exists():
            k += 1
        out_dir = Path("samples") / f"{slug}-{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(js, encoding="utf-8")
        (out_dir / "brief.md").write_text(rec["markdown"], encoding="utf-8")
        (out_dir / "questions.json").write_text(json.dumps(notes["questions_asked"], indent=2), encoding="utf-8")
        st.success(f"Saved to {out_dir}/")
    st.code(js, language="json")