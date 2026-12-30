"""Pure-Python analytics. NO LLM here: every number in the brief is computed in this file
from real postings, so each one can be traced back to posting IDs.
"""
import difflib
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

# ------------------------------------------------------------------ skills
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

GENERIC_SKILLS = {"data analysis", "analysis", "analytics", "data analytics", "reporting", "data science", "data",
                  "business intelligence", "bi", "problem solving", "communication", "analytical skills", "data management"}


def canon_skill(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().strip(".,;:()[]")).lower()
    if not s or s in GENERIC_SKILLS:
        return ""
    if s in SKILL_ALIASES:
        return SKILL_ALIASES[s]
    return raw.strip().strip(".,;:()[]")[:40]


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


# ------------------------------------------------------------------ confidence (margin-of-error based)
# Cutoffs (stated in the README): 95% margin of error <= 10 points -> High, <= 20 -> Medium, else Low.
# For a 50/50 share that is about 97+ postings for High and 25+ for Medium.
# Coverage below 50% (we saw less than half of what exists / was readable) lowers the level by one.
def _margin(n: int, p: float = 0.5) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / n) if n > 0 else 1.0


def _level(margin: float) -> str:
    return "High" if margin <= 0.10 else "Medium" if margin <= 0.20 else "Low"


def downgrade(level: str) -> str:
    return {"High": "Medium", "Medium": "Low", "Low": "Low"}[level]


def conf_estimate(k: int, coverage: float = 1.0) -> str:
    """Confidence for an estimate (median, mix) resting on k postings."""
    lvl = _level(_margin(k))
    return downgrade(lvl) if coverage < 0.5 else lvl


def conf_share(count: int, base: int, coverage: float = 1.0) -> str:
    """Confidence for 'count of base postings do X'."""
    if base < 10 or count < 3:
        return "Low"
    lvl = _level(_margin(base, min(max(count / base, 0.05), 0.95)))
    return downgrade(lvl) if coverage < 0.5 else lvl


def conf_census(coverage: float) -> str:
    """Confidence for a COUNT (volume): it is only as good as the share of Adzuna's matches we fetched."""
    return "High" if coverage >= 0.9 else "Medium" if coverage >= 0.5 else "Low"


# ------------------------------------------------------------------ employers (no hardcoded alias lists)
def _compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower()) or name.lower()


def group_employers(names: list[str]) -> dict[str, str]:
    """raw name -> canonical name. Layer 1: normalise (case, punctuation, spacing). Layer 2: fuzzy match
    (difflib ratio >= 0.9 on the compact form). The caller adds a layer 3: an LLM merge check on the top names."""
    freq = Counter(names)
    by_key = defaultdict(list)
    for n in freq:
        by_key[_compact(n)].append(n)
    keys = list(by_key)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    buckets = defaultdict(list)
    for k in keys:
        buckets[k[:3]].append(k)
    for ks in buckets.values():
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                if abs(len(a) - len(b)) <= 3 and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9:
                    parent[find(a)] = find(b)
    groups = defaultdict(list)
    for k in keys:
        groups[find(k)].extend(by_key[k])
    emap = {}
    for members in groups.values():
        canon = max(members, key=lambda n: freq[n])
        for m in members:
            emap[m] = canon
    return emap


# ------------------------------------------------------------------ demand
def demand_stats(postings: list[dict], now: datetime, window_days: int = 15, emap: dict | None = None) -> dict:
    """Freshness is measured inside the search window (15 days by default): recent = last 7 days;
    stale = older than 70% of the window."""
    emap = emap or {}
    comp = lambda p: emap.get(p["company"], p["company"])  # noqa: E731
    n = len(postings)
    stale_after = max(1, round(0.7 * window_days))
    ages = [a for a in (_age_days(p, now) for p in postings) if a is not None]
    companies = Counter(comp(p) for p in postings if p["company"] != "Unknown")
    tc = Counter((p["title"].lower(), comp(p).lower()) for p in postings)
    reposted = sum(1 for p in postings if tc[(p["title"].lower(), comp(p).lower())] >= 2)
    top5 = companies.most_common(5)
    top10 = companies.most_common(10)
    return {
        "n": n, "window_days": window_days, "dated_n": len(ages),
        "recent_7d_share": _share(sum(a <= 7 for a in ages), len(ages)),
        "stale_after_days": stale_after,
        "stale_share": _share(sum(a > stale_after for a in ages), len(ages)),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "distinct_employers": len(companies),
        "top_employers": [{"employer": c, "postings": k} for c, k in top5],
        "top5_share": _share(sum(k for _, k in top5), n),
        "repost_share": _share(reposted, n),
        "top_employer_ids": {c: [p["id"] for p in postings if comp(p) == c] for c, _ in top5},
        "top_employers_10": [{"employer": c, "postings": k, "share": _share(k, n)} for c, k in top10],
    }


# ------------------------------------------------------------------ salary
ANNUAL_FLOOR = {"INR": 100_000, "USD": 12_000, "GBP": 10_000, "EUR": 10_000, "AUD": 15_000, "CAD": 15_000,
                "SGD": 10_000, "BRL": 12_000, "MXN": 40_000, "ZAR": 50_000, "NZD": 15_000, "PLN": 20_000, "CHF": 15_000}
HOURLY_CEIL = {"INR": 3_000}
HOURS_PER_YEAR = 2080


def to_annual(value: float, currency: str):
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
            predicted += 1
            continue
        v, inf = to_annual(sum(nums) / len(nums), currency)
        inferred += inf
        vals.append(v)
        ids.append(p["id"])
    dropped = 0
    if len(vals) >= 8:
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


# ------------------------------------------------------------------ skills (LLM vocabulary + Python keyword counting)
def _skill_pattern(skill: str):
    terms = {skill.lower()} | {k for k, v in SKILL_ALIASES.items() if v == skill}
    terms = sorted((t for t in terms if len(t) >= 3), key=len, reverse=True)   # short aliases ('js', 'ts') are too risky
    if not terms:
        return None
    return re.compile(r"(?<![a-z0-9+#])(?:" + "|".join(re.escape(t) for t in terms) + r")(?![a-z0-9+#])")


def skill_stats(postings: list[dict], extractions: dict[str, dict], top_k: int = 15) -> dict:
    """1) the LLM names skills per posting; 2) skills named by >= 2 postings form the vocabulary;
    3) Python scans every analysed posting's text for each vocabulary skill (adds what the LLM missed).
    Each skill counts once per posting."""
    found_by = {}
    for p in postings:
        ex = extractions.get(p["id"])
        if ex is None:
            continue
        s = {canon_skill(x) for x in ex.get("skills", [])}
        s.discard("")
        found_by[p["id"]] = s
    vocab_counts = Counter(s for f in found_by.values() for s in f)
    vocab = [s for s, c in vocab_counts.most_common(60) if c >= 2 and len(s) >= 3]
    patterns = {s: pat for s in vocab if (pat := _skill_pattern(s))}
    added = 0
    for p in postings:
        if p["id"] not in found_by:
            continue
        text = f"{p['title']} {p.get('description', '')}".lower()
        for s, pat in patterns.items():
            if s not in found_by[p["id"]] and pat.search(text):
                found_by[p["id"]].add(s)
                added += 1
    counts, ids, per_posting = Counter(), defaultdict(list), []
    for pid, found in found_by.items():
        if found:
            per_posting.append(len(found))
        for s in found:
            counts[s] += 1
            ids[s].append(pid)
    with_skills = len(per_posting)
    top = [{"skill": s, "postings": c, "share": _share(c, with_skills), "evidence_ids": ids[s]} for s, c in counts.most_common(top_k)]
    return {"base_n": len(found_by), "with_skills_n": with_skills, "top": top, "keyword_added": added,
            "avg_skills_per_posting": round(statistics.mean(per_posting), 2) if per_posting else 0,
            "heavy_stack_share": _share(sum(x >= 6 for x in per_posting), len(per_posting))}


# ------------------------------------------------------------------ experience
BANDS = ("0-2 years", "3-5 years", "6+ years")


def experience_stats(postings: list[dict], extractions: dict[str, dict]) -> dict:
    c, ids, base = Counter(), defaultdict(list), 0
    for p in postings:
        ex = extractions.get(p["id"])
        if ex is None:
            continue
        base += 1
        y = ex.get("years_min")
        y = ex.get("years_max") if y is None else y
        if y is None or y < 0 or y > 40:
            continue
        band = BANDS[0] if y <= 2 else BANDS[1] if y <= 5 else BANDS[2]
        c[band] += 1
        ids[band].append(p["id"])
    known = sum(c.values())
    return {"base_n": base, "known_n": known, "not_stated_n": base - known, "stated_share": _share(known, base),
            "bands": [{"band": b, "postings": c[b], "share": _share(c[b], known), "evidence_ids": ids[b]} for b in BANDS],
            "six_plus_share": _share(c[BANDS[2]], known)}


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


# ------------------------------------------------------------------ coverage + data usability
def coverage_stats(totals: list[dict], postings: list[dict], n_read: int) -> dict:
    """fetch_coverage = fetched / what Adzuna says matches (summed over every title searched, overlaps cancel).
    read_share = postings the LLM could read / postings kept. text_share = postings with usable text.
    overall = fetch_coverage x read_share."""
    tot = sum(t.get("total", 0) for t in totals)
    got = sum(t.get("fetched", 0) for t in totals)
    n = len(postings)
    fetch_cov = min(got / tot, 1.0) if tot else (1.0 if n else 0.0)
    read = n_read / n if n else 0.0
    text = sum(1 for p in postings if len(p.get("description", "")) >= 40) / n if n else 0.0
    return {"market_total": max((t.get("total", 0) for t in totals), default=0), "adzuna_total_all_titles": tot, "fetched": got,
            "fetch_coverage": round(fetch_cov, 3), "read_share": round(read, 3), "text_share": round(text, 3),
            "overall": round(fetch_cov * read, 3)}


# ------------------------------------------------------------------ signal panel + baseline outlook
MIN_BASE = 10


def _ok(value, base, minimum=MIN_BASE):
    return value if base >= minimum else None


def build_signals(demand: dict, salary: dict, skills: dict, mix: dict, exp: dict, cov: dict) -> dict:
    return {
        "posting_count": demand["n"],
        "recent_7d_share": demand["recent_7d_share"],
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
        "exp_known_n": exp["known_n"],
        "exp_6plus_share": _ok(exp["six_plus_share"], exp["known_n"]),
        "seniority_known_n": mix["seniority_n"],
        "senior_share": _ok(mix["senior_share"], mix["seniority_n"]),
        "work_mode_known_n": mix["work_mode_n"],
        "remote_share": _ok(mix["remote_share"], mix["work_mode_n"]),
        "hybrid_share": _ok(mix["hybrid_share"], mix["work_mode_n"]),
        "onsite_share": _ok(mix["onsite_share"], mix["work_mode_n"]),
        "contract_known_n": mix["contract_n"],
        "permanent_share": _ok(mix["permanent_share"], mix["contract_n"]),
        "fetch_coverage": cov["fetch_coverage"],
        "text_share": cov["text_share"],
    }


def baseline_outlook(sig: dict) -> tuple[str, dict]:
    """Transparent rule-based check. It only FLAGS contradictions with the LLM; it never decides the label."""
    comp = sum([sig["posting_count"] >= 100, sig["distinct_employers"] >= 40, sig["recent_7d_share"] >= 0.5])
    z = lambda k: sig[k] or 0  # noqa: E731
    scar = sum([z("stale_share") >= 0.4, z("repost_share") >= 0.3, z("heavy_stack_share") >= 0.3,
                z("senior_share") >= 0.4 or z("exp_6plus_share") >= 0.4, z("pay_spread_ratio") >= 0.6])
    label = "Hard to fill" if scar >= 3 else "Competitive" if (comp >= 2 or scar >= 2) else "Favourable"
    return label, {"competition_points": comp, "scarcity_points": scar}


def outlook_confidence(sig: dict, agrees_with_baseline: bool, cov: dict, widened: bool) -> tuple[str, list[str]]:
    """Confidence in the DEMAND-side evidence (candidate supply is never measured).
    Start from the margin of error for n postings, then lower one level for each weakness."""
    n = sig["posting_count"]
    lvl, reasons = (_level(_margin(n)) if n else "Low"), []
    if n < 25:
        reasons.append(f"only {n} postings (margin of error above 20 points)")
    elif lvl != "High":
        reasons.append(f"{n} postings (margin of error about {_margin(n):.0%}; High needs about 100)")
    if cov["overall"] < 0.5:
        lvl = downgrade(lvl)
        reasons.append(f"only about {cov['overall']:.0%} of matching postings were fetched and read")
    if cov["text_share"] < 0.5:
        lvl = downgrade(lvl)
        reasons.append("most postings have little usable text")
    if widened:
        lvl = downgrade(lvl)
        reasons.append("the search was widened to the whole country")
    if not agrees_with_baseline:
        lvl = downgrade(lvl)
        reasons.append("the LLM label and the rule-based check disagree")
    return lvl, reasons