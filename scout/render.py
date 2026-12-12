"""MarketBrief -> readable Markdown."""
from .schemas import MarketBrief

_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


def to_markdown(b: MarketBrief) -> str:
    o, r, n = b.hiring_outlook, b.recommendations, b.run_notes
    L = [f"# Talent Market Brief: {b.role} - {b.location}, {b.country}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{o.label}** ({_ICON[o.confidence]} {o.confidence} confidence)", o.reason, ""]
    if o.drivers:
        L.append("Drivers: " + "; ".join(f"`{d.signal}` = {d.value}" for d in o.drivers))
    for c in o.caveats:
        L.append(f"- Caveat: {c}")
    L += [f"_{o.basis}_", "", "## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        sb = r.salary_band
        L.append(f"- **Salary band:** {sb.currency} {sb.low:,.0f} - {sb.high:,.0f} per {sb.period} (median {sb.median:,.0f}; {sb.based_on_postings} postings)")
    if r.salary_note:
        L.append(f"- Salary note: {r.salary_note}")
    L += [f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}", "", "## Insights",
          "| Finding | Confidence | Postings |", "|---|---|---|"]
    for i in b.insights:
        L.append(f"| {i.finding} | {_ICON[i.confidence]} {i.confidence} | {i.n_postings} |")
    L += ["", "## Run notes"]
    if n.questions_asked:
        L.append("**Clarifying questions:**")
        L += [f"- Q: {q.question} -> A: {q.answer or '(no answer)'}" for q in n.questions_asked]
    L.append(f"- Postings: {n.postings_found} fetched -> {n.postings_after_dedupe} unique -> {n.postings_relevant} relevant -> {n.postings_analysed} analysed")
    L.append(f"- Search retries used: {n.broaden_retries_used}; Adzuna calls: {n.api_calls}; models: {', '.join(n.models_used) or 'none'}")
    for t, items in (("Assumptions", n.assumptions), ("Warnings", n.warnings), ("Limitations", n.limitations)):
        if items:
            L.append(f"**{t}:**")
            L += [f"- {x}" for x in items]
    L += ["", f"_{b.attribution}_"]
    return "\n".join(L)
