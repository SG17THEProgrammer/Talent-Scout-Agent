# Talent Market Scout Agent
A human-in-the-loop **LangGraph** agent that turns a hiring request (e.g. *"Data Analyst, Bangalore"*) into an
evidence-backed **talent market brief**: demand, pay, in-demand skills, and a hiring outlook. Every number is computed in
Python from real job postings and links back to the postings behind it.
Data: [The Adzuna API](https://www.adzuna.com). 100% free-tier friendly (Gemini + Groq + Adzuna).

# How it works
```
START -> intake -> [clear?] --no--> clarify (interrupt: asks 1-3 questions) --> back to intake
                       | yes
                       v
   plan_search -> fetch_agent <-> run_tools (LLM tool-calls the Adzuna @tool)
                       v
                    dedupe -> [enough?] --no, retries<2--> broaden -> fetch_agent
                       | yes / retries used up
                       v
   analyse (batched LLM extraction) -> compute_metrics (pure Python) -> assess_outlook -> write_brief -> END
```
* **Typed state** (`scout/state.py`), `StateGraph`, `MemorySaver` checkpointer.
* **Pause/resume:** `interrupt()` in `clarify`, resumed with `Command(resume=answers)` on the same `thread_id`.
* **Two routing decisions** are conditional edges: *request clear?* and *enough postings?* (max 2 broaden retries).
* **Tool calling:** `search_jobs` is a LangChain `@tool` bound to the model, which decides the calls.
* **Structured output:** all LLM outputs and the final brief are Pydantic models.
* **LLM does language, Python does maths:** the LLM extracts skills per posting and judges the outlook from a Python-built
  signal panel; medians, quartiles, counts and shares are computed in `analytics.py`.
* **Free-tier safety:** pages per title are capped (`PAGES_PER_VARIANT`) and analysis is capped at `MAX_POSTINGS_ANALYSED` (default 200, random sample, not first-N), batched, paced to your RPM, retried with backoff, with Groq as fallback. All statistics use the same vetted sample. The brief states how many postings Adzuna reports vs how many were fetched and analysed.
* **Run history:** every run (steps, brief, metrics, postings, LLM extractions, Q&A) is saved to a local SQLite file (`.data/scout.db`) and survives restarts. Adzuna responses are cached separately in `.cache/` for 24h. On Streamlit Cloud the disk resets when the container is replaced, so history is local-only there.
* **Relevance:** a loose stemmed title pre-filter using the planner's synonym variants (no hardcoded synonym lists), then an LLM relevance judgement per posting.
* **Evidence tracing:** each insight carries posting IDs; the brief JSON has a `sources` map and the UI shows clickable links.
# Setup
```bash
python -m venv .venv && source .venv/bin/activate      Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   then fill in your keys
```
Keys needed (all free): Adzuna (developer.adzuna.com), Gemini (aistudio.google.com), Groq (console.groq.com).
Check the exact Gemini model ID in AI Studio and set `GEMINI_MODEL` if it differs.
 Run
```bash
streamlit run app.py                                              web UI
python -m scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear-data-analyst-bangalore
python -m scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous-engineer-texas
pytest -q                                                         offline tests, no keys needed
```
 Deploy (free): Streamlit Community Cloud
Push to a public GitHub repo, create the app from `app.py`, and paste the keys from `.env` into the app's **Secrets**
(`ADZUNA_APP_ID = "..."` etc.). Secrets are exposed as environment variables.
 Confidence tags
Estimates (median, mix) : **High** >= 30 postings, **Medium** 10-29, **Low** < 10 (one level lower if many pay figures needed
a guessed period). Shares ("X in N postings"): **High** base >= 40 and count >= 15; **Low** base < 15 or count < 5; else **Medium**.
**Outlook confidence** is never High (supply is unmeasured): Medium needs >= 30 postings and the LLM agreeing with the rule-based
cross-check; otherwise Low. Signals resting on fewer than 10 postings are reported as null and ignored.
 # Known limitations
* Adzuna returns truncated descriptions, so skills come from snippets, not full ads.
* Many postings hide pay; Adzuna-predicted salaries are excluded. Hourly/monthly figures are converted by a documented heuristic.
* Hiring outlook is **demand-side only** (candidate supply is not measured); a rule-based baseline is shown as a cross-check.
* Broadened searches can drift from the requested location (flagged in assumptions).
* Free-tier caps limit how many postings are analysed.
* Large markets are analysed as a random sample (default 200); skills come only from postings whose truncated snippet names one.

## Edge cases 
| Case | Handling |
|---|---|
| 200+ postings | Auto-paginated fetch, random sample capped at 200, LLM extraction in batches, merged in Python. The brief states Adzuna's total vs fetched vs analysed. |
| Niche role / small location | Under 30 relevant postings: broaden up to 2 times (wider dates and synonyms, then whole country), then continue and say so. Signals on tiny bases become null, confidence drops to Low, and no salary band is given with fewer than 5 pay figures. |
| Vague request or answer | LLM clarity check plus deterministic guards; up to 2 clarify rounds, then proceed with the assumption recorded. |
| Missing / inconsistent pay | Hourly/monthly converted to yearly by a documented heuristic, site-predicted salaries excluded, IQR outlier trimming, disclosure rate reported. |
| API limits / errors | Retry with backoff and Retry-After on 429/5xx, fatal stop on 401/403, per-run call budget, 24h disk cache, Gemini to Groq fallback, rule-based degradation if all LLMs fail; failures appear as warnings. |