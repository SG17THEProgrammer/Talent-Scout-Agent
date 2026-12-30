"""MarketBrief -> readable Markdown (answer first, details after)."""
from .schemas import MarketBrief

_ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


def to_markdown(b: MarketBrief) -> str:
    o, r, n, h = b.hiring_outlook, b.recommendations, b.run_notes, b.headline
    L = [f"# Talent Market Brief: {b.role} - {b.location}, {b.country}", ""]
    if n.partial:
        L += ["> **PARTIAL RESULTS** - see caveats below.", ""]
    L += [f"## Verdict: competition for talent is **{o.label}** ({_ICON[o.confidence]} {o.confidence} confidence)", o.reason,
          f"_{o.basis}_", "", b.summary, ""]
    if h:
        L += ["## Headline numbers",
              f"- **{h.postings:,} unique relevant postings** from the last {h.window_days} days, from **{h.employers:,} employers** "
              f"({h.recent_7d_share:.0%} posted in the last 7 days)"]
        if h.pay_median:
            L.append(f"- **Pay ({h.currency}/year):** typical {h.pay_p25:,.0f} - {h.pay_p75:,.0f} (median {h.pay_median:,.0f}); "
                     f"full spread {h.pay_min:,.0f} - {h.pay_max:,.0f}; {h.pay_disclosure_rate:.0%} of ads state pay ({h.pay_n} postings)")
        else:
            L.append(f"- **Pay:** only {h.pay_disclosure_rate:.0%} of ads state pay - not enough for a range")
        L += [f"- **Coverage:** fetched {h.fetched:,} postings ({h.fetch_coverage:.0%} of what Adzuna lists for the searched titles)", ""]
    if b.skills:
        L += ["## Skills employers ask for (partial ad text)", "| Skill | Postings | Share of ads naming skills |", "|---|---|---|"]
        L += [f"| {s.skill} | {s.postings} | {s.share:.0%} |" for s in b.skills]
        L.append("")
    if b.top_employers:
        L += ["## Top hiring employers", "| Employer | Postings | Share |", "|---|---|---|"]
        L += [f"| {e.employer} | {e.postings} | {e.share:.0%} |" for e in b.top_employers]
        L.append("")
    if any(e.postings for e in b.experience):
        L += ["## Experience asked", "| Band | Postings | Share of ads stating it |", "|---|---|---|"]
        L += [f"| {e.band} | {e.postings} | {e.share:.0%} |" for e in b.experience]
        L.append("")
    L += ["## Recommendations for the job ad", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        sb = r.salary_band
        L.append(f"- **Salary band:** {sb.currency} {sb.low:,.0f} - {sb.high:,.0f} per {sb.period} (median {sb.median:,.0f}; {sb.based_on_postings} postings)")
    if r.salary_note:
        L.append(f"- Salary note: {r.salary_note}")
    if r.experience_ask:
        L.append(f"- **Experience to ask for:** {r.experience_ask}")
    L += [f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}", ""]
    if r.sample_jd:
        L += ["## Sample job description (for reference)", r.sample_jd, ""]
    if b.caveats:
        L += ["## Caveats"] + [f"- {c}" for c in b.caveats] + [""]
    L += ["## Insights", "| Finding | Confidence | Postings |", "|---|---|---|"]
    L += [f"| {i.finding} | {_ICON[i.confidence]} {i.confidence} | {i.n_postings} |" for i in b.insights]
    if o.confidence_reasons:
        L += ["", "Why not higher confidence: " + "; ".join(o.confidence_reasons)]
    if b.dropped_titles:
        L += ["", "## Titles dropped as unrelated", "| Title | Postings |", "|---|---|"] + [f"| {d.title} | {d.count} |" for d in b.dropped_titles]
    L += ["", "## Run notes"]
    if n.questions_asked:
        L.append("**Clarifying questions:**")
        L += [f"- Q: {q.question} -> A: {q.answer or '(no answer)'}" for q in n.questions_asked]
    L.append(f"- Postings: {n.postings_found} fetched -> {n.postings_after_dedupe} unique -> {n.postings_relevant} relevant -> {n.postings_analysed} read by the LLM")
    L.append(f"- Search retries used: {n.broaden_retries_used}; Adzuna calls: {n.api_calls}; models: {', '.join(n.models_used) or 'none'}")
    for t, items in (("Assumptions", n.assumptions), ("Warnings", n.warnings), ("Limitations", n.limitations)):
        if items:
            L.append(f"**{t}:**")
            L += [f"- {x}" for x in items]
    L += ["", f"_{b.attribution}_"]
    return "\n".join(L)