# Key Decisions

## 1. Core principle
- LLM reads text. Python does all the maths.
- Every number traces back to posting IDs.

## 2. Graph design
- Explicit LangGraph `StateGraph`, typed state
- Two decisions are **conditional edges**: request clear? / enough postings?
- Broaden retries capped at **2**
- Fetching is an agent <-> tool loop

## 3. State
- Reducers (`operator.add`, `add_messages`) on list fields
- Nodes return partial updates only

## 4. Human-in-the-loop
- Pause 1: clarifying questions (`interrupt()`)
- Pause 2: approve / edit search plan
- Resume = `Command(resume=...)` on the **same thread_id**
- `MemorySaver` checkpointer
- Max 2 clarify rounds, then proceed with a recorded assumption

## 5. Tool calling
- `search_jobs` = LangChain `@tool`, bound to the model
- Model chooses the searches
- Python guardrails: country, date window, page size, call budget
- Zero results -> try alternate location spellings
- Errors returned as data, never raised
- 24h disk cache, backoff on 429/5xx

## 6. Structured output
- Every LLM output is a Pydantic model
- Final brief is a Pydantic `MarketBrief`
- Validation runs inside the retry loop
- Fallback: Gemini -> Groq -> rule-based degradation

## 7. Analytics (no LLM)
- Skills counted once per posting, spelling variants merged
- Pay: hourly/monthly -> yearly heuristic, predicted salaries excluded, IQR outlier trim
- Confidence thresholds: High >= 30 / Medium 10-29 / Low < 10 postings

## 8. Hiring outlook
- LLM judges a Python signal panel
- Rule-based baseline as cross-check
- Confidence never High (demand side only)
- LLM may cite only signals that exist

## 9. Trust and honesty
- Insights carry posting IDs and a sources map
- Brief states total matches vs fetched vs analysed
- Warnings and assumptions in run notes
- Invented skills dropped by validation

## 10. Next phase
- `Send` parallel analysis: free-tier RPM makes it pointless
- Long-term memory (Store)

## 11. Known limits
- Truncated job descriptions
- Few postings disclose pay
- Sample is the most relevant postings, not the whole market
- In-memory checkpointer: paused runs lost on restart