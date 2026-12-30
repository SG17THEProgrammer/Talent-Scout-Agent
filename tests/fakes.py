"""Offline fakes so the whole graph can be tested with no API keys and no network."""
import random
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage

from scout.schemas import (BatchExtraction, BroadenPlan, EmployerMerge, NarrativeDraft, OutlookAssessment, PostingExtraction, RequestAssessment, SearchPlan, TitleRelevance, TitleVerdict,JobAdDraft)

SKILLS = ["SQL", "Python", "Power BI", "Excel", "Tableau", "Postgres", "PostgreSQL"]


def make_postings(n, role="Data Analyst", start=0, salaries=True):
    rnd, now, out = random.Random(7), datetime.now(timezone.utc), []
    for i in range(start, start + n):
        out.append({"id": f"id{i}", "title": role if i % 3 else f"Senior {role}", "company": f"Company {i % 9}",
                    "location": f"Area {i}, Bengaluru", "description": "Need SQL and Python, Power BI. Hybrid.",
                    "url": f"https://example.com/{i}", "created": (now - timedelta(days=i % 40)).isoformat(),
                    "salary_min": (600000 + i * 10000) if salaries and i % 2 == 0 else None,
                    "salary_max": (900000 + i * 10000) if salaries and i % 2 == 0 else None,
                    "salary_predicted": salaries and i % 5 == 0, "contract_type": "permanent", "contract_time": "full_time",
                    "category": "IT Jobs", "query": role})
    return out


class FakeStructured:
    def __init__(self, schema, ambiguous_first=True):
        self.schema, self.amb = schema, ambiguous_first

    def invoke(self, messages):
        s, text = self.schema, "\n".join(str(getattr(m, "content", m)) for m in messages)
        if s is RequestAssessment:
            if "Role: Engineer" in text and "Clarifications so far" not in text:
                return RequestAssessment(is_clear=False, role="Engineer", location="Texas", country_code="us",
                                         questions=["Which kind of engineer (software, civil, mechanical)?", "Whole state or a city?"])
            if "Clarifications so far" in text:
                return RequestAssessment(is_clear=True, role="Software Engineer", location="Austin", country_code="us")
            return RequestAssessment(is_clear=True, role="Data Analyst", location="Bangalore", country_code="in", assumptions=["Assumed on-site or hybrid"])
        if s is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst", "Business Analyst"], location_query="Bangalore", region_query="Karnataka")
        if s is TitleRelevance:
            import re
            items = re.findall(r'"i": (\d+), "title": "([^"]+)"', text)
            return TitleRelevance(items=[TitleVerdict(i=int(i), verdict="unrelated" if "Janitor" in t else "same") for i, t in items])
        if s is EmployerMerge:
            return EmployerMerge(groups=[])
        if s is BroadenPlan:
            return BroadenPlan(extra_titles=["Data Analytics Specialist"])
        if s is BatchExtraction:
            import re
            ids = re.findall(r'"id": "([^"]+)"', text)
            return BatchExtraction(items=[PostingExtraction(id=i, skills=random.Random(i).sample(SKILLS, 3), years_min=3, years_max=5,
                                                            seniority="senior" if "Senior" in text else "mid", work_mode="hybrid") for i in ids])
        if s is OutlookAssessment:
            return OutlookAssessment(label="Competitive", reason="Many employers post recently while pay varies widely.",
                                     drivers=["distinct_employers", "recent_15d_share", "not_a_real_signal"], caveats=["Demand only"])
        if s is NarrativeDraft:
            return NarrativeDraft(summary="Steady demand for this role.", suggested_title="Data Analyst", lead_skills=["sql", "Python", "Made Up Skill"])
        if s is JobAdDraft:
            return JobAdDraft(about_role="Join the analytics team.", responsibilities=["Build dashboards", "Clean data"],
                              nice_to_have=["Storytelling"])
        raise AssertionError(f"unexpected schema {s}")


class FakeToolModel:
    """First call -> emits a tool call per variant; after tool results -> plain finish."""
    def __init__(self, variants=("Data Analyst",)):
        self.variants = variants

    def invoke(self, messages):
        if any(type(m).__name__ == "ToolMessage" for m in messages[-4:]):
            return AIMessage(content="done")
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": f"c{i}", "type": "tool_call",
                                                  "args": {"what": v, "where": "Bangalore", "country": "us", "max_days_old": 15}}
                                                 for i, v in enumerate(self.variants)])


class FakeProvider:
    def __init__(self, variants=("Data Analyst",)):
        self.variants = variants

    def with_structured_output(self, schema):
        return FakeStructured(schema)

    def bind_tools(self, tools):
        return FakeToolModel(self.variants)


class FailingProvider:
    def with_structured_output(self, schema):
        raise RuntimeError("429 rate limit exceeded")

    def bind_tools(self, tools):
        raise RuntimeError("429 rate limit exceeded")
