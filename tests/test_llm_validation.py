import itertools

import pytest

from scout import llm
from scout.schemas import OutlookAssessment

GOOD = {"label": "Competitive", "reason": "ok", "drivers": ["posting_count"], "caveats": []}
BAD = {"label": "Not a real label"}   # fails Pydantic validation


class Scripted:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        return next(self.outputs)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    for lim in llm._limiters.values():
        lim.gap = 0
    yield
    llm.set_test_providers(None)


def test_malformed_then_valid_retries_same_provider():
    llm.set_test_providers([("a", Scripted([BAD, GOOD]))])
    out, name = llm.invoke_structured(OutlookAssessment, ["x"])
    assert name == "a" and out.label == "Competitive"


def test_always_malformed_falls_back_to_next_provider():
    llm.set_test_providers([("a", Scripted(itertools.repeat(BAD))), ("b", Scripted([GOOD]))])
    out, name = llm.invoke_structured(OutlookAssessment, ["x"])
    assert name == "b"


def test_all_malformed_raises_llm_unavailable_not_validation_error():
    llm.set_test_providers([("a", Scripted(itertools.repeat(BAD)))])
    with pytest.raises(llm.LLMUnavailable):
        llm.invoke_structured(OutlookAssessment, ["x"])