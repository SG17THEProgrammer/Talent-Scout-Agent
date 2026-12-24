"""Pure-Python analytics. NO LLM here: every number in the brief is computed in this file
from real postings, so each one can be traced back to posting IDs.
"""
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

# ------------------------------------------------------------------ skills
# Spelling variants merged to one canonical name (lowercase key -> display name).
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "mysql": "MySQL", "ms sql": "SQL Server", "sql server": "SQL Server", "mssql": "SQL Server",
    "js": "JavaScript", "javascript": "JavaScript", "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "ts": "TypeScript", "typescript": "TypeScript", "reactjs": "React", "react.js": "React", "react": "React",
    "powerbi": "Power BI", "power bi": "Power BI", "ms power bi": "Power BI",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "py": "Python", "python3": "Python", "python": "Python",
    "sql": "SQL", "tableau": "Tableau", "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP", "azure": "Azure", "microsoft azure": "Azure",
    "ml": "Machine Learning", "machine learning": "Machine Learning", "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "golang": "Go", "c sharp": "C#", "c#": "C#", "cpp": "C++", "c++": "C++",
    "pyspark": "PySpark", "spark": "Spark", "apache spark": "Spark", "looker studio": "Looker Studio",
    "google data studio": "Looker Studio", "gen ai": "Generative AI", "genai": "Generative AI", "generative ai": "Generative AI",
}


# Umbrella phrases that describe the job, not a skill an employer screens for.
GENERIC_SKILLS = {"data analysis", "analysis", "analytics", "data analytics", "reporting", "data science", "data",
                  "business intelligence", "bi", "problem solving", "communication", "analytical skills", "data management"}


def canon_skill(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().strip(".,;:()[]")).lower()
    if not s or s in GENERIC_SKILLS:
        return ""
    if s in SKILL_ALIASES:
        return SKILL_ALIASES[s]
    return raw.strip().strip(".,;:()[]")[:40]  # keep original casing for unknown skills


# ------------------------------------------------------------------ helpers
def _dt(s: str):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _age_days(p: dict, now: datetime):
    d = _dt(p.get("created", ""))
    if d is None:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return max((now - d).total_seconds() / 86400, 0)


def _share(a, b):
    return round(a / b, 3) if b else 0.0


# ------------------------------------------------------------------ confidence
def conf_estimate(k: int) -> str:
    """Confidence for an ESTIMATE (median, mix) resting on k postings.
    High >= 30, Medium 10-29, Low < 10."""
    return "High" if k >= 30 else "Medium" if k >= 10 else "Low"


def conf_share(count: int, base: int) -> str:
    """Confidence for 'X appears in count of base postings'.
    High: base >= 40 and count >= 15; Low: base < 15 or count < 5; else Medium."""
    if base < 15 or count < 5:
        return "Low"
    return "High" if base >= 40 and count >= 15 else "Medium"


def downgrade(level: str) -> str:
    return {"High": "Medium", "Medium": "Low", "Low": "Low"}[level]


# ------------------------------------------------------------------ demand
def demand_stats(postings: list[dict], now: datetime, window_days: int = 30) -> dict:
    """Staleness is relative to the search window: a posting older than 70% of the window is 'stale'.
    (A fixed 30-day rule can never fire when the search itself only returns the last 30 days.)"""
    n = len(postings)
    stale_after = round(0.7 * window_days)
    ages = [a for a in (_age_days(p, now) for p in postings) if a is not None]
    companies = Counter(p["company"] for p in postings if p["company"] != "Unknown")
    tc = Counter((p["title"].lower(), p["company"].lower()) for p in postings)
    reposted = sum(1 for p in postings if tc[(p["title"].lower(), p["company"].lower())] >= 2)
    top5 = companies.most_common(5)
    return {
        "n": n,
        "dated_n": len(ages),
        "recent_14d_share": _share(sum(a <= 14 for a in ages), len(ages)),
        "stale_after_days": stale_after,
        "stale_share": _share(sum(a > stale_after for a in ages), len(ages)),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "distinct_employers": len(companies),
        "top_employers": [{"employer": c, "postings": k} for c, k in top5],
        "top5_share": _share(sum(k for _, k in top5), n),
        "repost_share": _share(reposted, n),
        "top_employer_ids": {c: [p["id"] for p in postings if p["company"] == c] for c, _ in top5},
    }


# ------------------------------------------------------------------ salary
ANNUAL_FLOOR = {"INR": 100_000, "USD": 12_000, "GBP": 10_000, "EUR": 10_000, "AUD": 15_000, "CAD": 15_000,
                "SGD": 10_000, "BRL": 12_000, "MXN": 40_000, "ZAR": 50_000, "NZD": 15_000, "PLN": 20_000, "CHF": 15_000}
HOURLY_CEIL = {"INR": 3_000}  # default for other currencies is 300
HOURS_PER_YEAR = 2080


def to_annual(value: float, currency: str):
    """Heuristic period normalisation -> (annual_value, was_inferred)."""
    hourly_ceil = HOURLY_CEIL.get(currency, 300)
    floor = ANNUAL_FLOOR.get(currency, 10_000)
    if value < hourly_ceil:
        return value * HOURS_PER_YEAR, True
    if value < floor:
        return value * 12, True
    return value, False


def _quartiles(vals: list[float]):
    if len(vals) >= 4:
        q = statistics.quantiles(vals, n=4, method="inclusive")
        return q[0], q[1], q[2]
    m = statistics.median(vals)
    return min(vals), m, max(vals)


def salary_stats(postings: list[dict], currency: str) -> dict:
    n = len(postings)
    vals, ids, inferred, predicted = [], [], 0, 0
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        nums = [float(x) for x in (lo, hi) if x not in (None, "", 0)]
        if not nums:
            continue
        if p.get("salary_predicted"):
            predicted += 1  # Adzuna's estimate, not an employer-stated figure -> excluded
            continue
        v, inf = to_annual(sum(nums) / len(nums), currency)
        inferred += inf
        vals.append(v)
        ids.append(p["id"])
    dropped = 0
    if len(vals) >= 8:  # IQR fences remove obvious data errors
        q1, _, q3 = _quartiles(vals)
        lo_f, hi_f = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        keep = [(v, i) for v, i in zip(vals, ids) if lo_f <= v <= hi_f]
        dropped = len(vals) - len(keep)
        vals, ids = [k[0] for k in keep], [k[1] for k in keep]
    out = {"postings": n, "disclosed_n": len(vals), "disclosure_rate": _share(len(vals), n),
           "predicted_n": predicted, "predicted_share": _share(predicted, n),
           "inferred_period_n": inferred, "outliers_dropped": dropped,
           "currency": currency, "period": "year", "evidence_ids": ids}
    if vals:
        q1, med, q3 = _quartiles(vals)
        out.update(median=round(med), p25=round(q1), p75=round(q3), min=round(min(vals)), max=round(max(vals)),
                   spread_ratio=round((q3 - q1) / med, 3) if med else None)
    return out


# ------------------------------------------------------------------ skills
def skill_stats(postings: list[dict], extractions: dict[str, dict], top_k: int = 15) -> dict:
    counts, ids = Counter(), defaultdict(list)
    base, per_posting = 0, []  # base = analysed postings; per_posting = skill counts of those naming >= 1 skill
    for p in postings:
        ex = extractions.get(p["id"])
        if not ex:
            continue
        base += 1
        found = {canon_skill(s) for s in ex.get("skills", [])}
        found.discard("")
        if found:
            per_posting.append(len(found))
        for s in found:  # a set -> each skill counted ONCE per posting
            counts[s] += 1
            ids[s].append(p["id"])
    with_skills = len(per_posting)  # snippets are truncated, so many postings name no skill at all
    top = [{"skill": s, "postings": c, "share": _share(c, with_skills), "evidence_ids": ids[s]} for s, c in counts.most_common(top_k)]
    return {"base_n": base, "with_skills_n": with_skills, "top": top, "avg_skills_per_posting": round(statistics.mean(per_posting), 2) if per_posting else 0,
            "heavy_stack_share": _share(sum(x >= 6 for x in per_posting), len(per_posting))}


# ------------------------------------------------------------------ mix (seniority / work mode / contract)
def mix_stats(postings: list[dict], extractions: dict[str, dict]) -> dict:
    wm, sen = Counter(), Counter()
    wm_ids, sen_ids = defaultdict(list), defaultdict(list)
    for p in postings:
        ex = extractions.get(p["id"])
        if not ex:
            continue
        if ex.get("work_mode", "unspecified") != "unspecified":
            wm[ex["work_mode"]] += 1
            wm_ids[ex["work_mode"]].append(p["id"])
        if ex.get("seniority", "unspecified") != "unspecified":
            sen[ex["seniority"]] += 1
            sen_ids[ex["seniority"]].append(p["id"])
    ct = Counter(p["contract_type"] for p in postings if p.get("contract_type"))
    wm_n, sen_n, ct_n = sum(wm.values()), sum(sen.values()), sum(ct.values())
    senior = sen["senior"] + sen["lead"]
    return {
        "work_mode_n": wm_n, "work_mode": dict(wm), "work_mode_ids": dict(wm_ids),
        "remote_share": _share(wm["remote"], wm_n), "hybrid_share": _share(wm["hybrid"], wm_n), "onsite_share": _share(wm["onsite"], wm_n),
        "seniority_n": sen_n, "seniority": dict(sen), "senior_share": _share(senior, sen_n),
        "senior_ids": sen_ids["senior"] + sen_ids["lead"],
        "contract_n": ct_n, "permanent_share": _share(ct["permanent"], ct_n), "contract_share": _share(ct["contract"], ct_n),
    }


# ------------------------------------------------------------------ signal panel + baseline outlook
MIN_BASE = 10  # a share computed on fewer postings than this is reported as None (insufficient data)


def _ok(value, base, minimum=MIN_BASE):
    return value if base >= minimum else None


def build_signals(demand: dict, salary: dict, skills: dict, mix: dict) -> dict:
    """Flat panel of numeric signals the outlook is judged on. Keys here are the ONLY keys
    the LLM may cite as 'drivers'. Shares resting on a tiny base are None, and the *_known_n keys
    expose each base so nothing is judged on thin evidence."""
    return {
        "posting_count": demand["n"],
        "recent_14d_share": demand["recent_14d_share"],
        "stale_share": demand["stale_share"],
        "distinct_employers": demand["distinct_employers"],
        "top5_employer_share": demand["top5_share"],
        "repost_share": demand["repost_share"],
        "pay_disclosure_rate": salary["disclosure_rate"],
        "pay_known_n": salary["disclosed_n"],
        "pay_median_annual": _ok(salary.get("median"), salary["disclosed_n"], 5),
        "pay_spread_ratio": _ok(salary.get("spread_ratio"), salary["disclosed_n"], 8),
        "predicted_pay_share": salary["predicted_share"],
        "skills_known_n": skills["with_skills_n"],
        "avg_skills_per_posting": _ok(skills["avg_skills_per_posting"], skills["with_skills_n"]),
        "heavy_stack_share": _ok(skills["heavy_stack_share"], skills["with_skills_n"]),
        "seniority_known_n": mix["seniority_n"],
        "senior_share": _ok(mix["senior_share"], mix["seniority_n"]),
        "work_mode_known_n": mix["work_mode_n"],
        "remote_share": _ok(mix["remote_share"], mix["work_mode_n"]),
        "hybrid_share": _ok(mix["hybrid_share"], mix["work_mode_n"]),
        "onsite_share": _ok(mix["onsite_share"], mix["work_mode_n"]),
        "contract_known_n": mix["contract_n"],
        "permanent_share": _ok(mix["permanent_share"], mix["contract_n"]),
    }


def baseline_outlook(sig: dict) -> tuple[str, dict]:
    """Transparent rule-based cross-check for the LLM's judgement.
    competition = many employers chasing the same profile; scarcity = signs roles are hard to close."""
    comp = sum([sig["posting_count"] >= 100, sig["distinct_employers"] >= 40, sig["recent_14d_share"] >= 0.6])
    z = lambda k: sig[k] or 0  # None (insufficient data) counts as "no signal"
    scar = sum([z("stale_share") >= 0.4, z("repost_share") >= 0.3, z("heavy_stack_share") >= 0.3,
                z("senior_share") >= 0.4, z("pay_spread_ratio") >= 0.6])
    label = "Hard to fill" if scar >= 3 else "Competitive" if (comp >= 2 or scar >= 2) else "Favourable"
    return label, {"competition_points": comp, "scarcity_points": scar}


def outlook_confidence(sig: dict, agrees_with_baseline: bool, coverage: float, widened: bool) -> tuple[str, list[str]]:
    """Confidence in the DEMAND-side evidence behind the label (candidate supply is not measured).
    Returns (level, reasons why it is not higher).
    Low: fewer than 30 postings, or the LLM disagrees with the rule-based check.
    High: also >= 100 postings, >= 60% of matches analysed, >= 30 employers, location not widened."""
    n = sig["posting_count"]
    low = []
    if n < 30:
        low.append(f"only {n} postings (need 30)")
    if not agrees_with_baseline:
        low.append("LLM and rule-based check disagree")
    if low:
        return "Low", low
    gaps = []
    if n < 100:
        gaps.append(f"{n} postings (High needs 100)")
    if coverage < 0.6:
        gaps.append(f"about {coverage:.0%} of matching postings analysed (High needs 60%)")
    if sig["distinct_employers"] < 30:
        gaps.append(f"{sig['distinct_employers']} employers (High needs 30)")
    if widened:
        gaps.append("search was widened to the whole country")
    return ("Medium" if gaps else "High"), gaps
