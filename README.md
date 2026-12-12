# # Talent Market Scout Agent
#
# A human-in-the-loop **LangGraph** agent that turns a hiring request (e.g. *"Data Analyst, Bangalore"*) into an
# evidence-backed **talent market brief**: demand, pay, in-demand skills, and a hiring outlook. Every number is computed in
# Python from real job postings and links back to the postings behind it.
#
# Data: [The Adzuna API](https://www.adzuna.com). 100% free-tier friendly (Gemini + Groq + Adzuna).
#
# ## How it works
#
# ```
# START -> intake -> [clear?] --no--> clarify (interrupt: asks 1-3 questions) --> back to intake
#                        | yes
#                        v
#    plan_search -> fetch_agent <-> run_tools (LLM tool-calls the Adzuna @tool)
#                        v
#                     dedupe -> [enough?] --no, retries<2--> broaden -> fetch_agent
#                        | yes / retries used up
#                        v
#    analyse (batched LLM extraction) -> compute_metrics (pure Python) -> assess_outlook -> write_brief -> END
# ```
#
# * **Typed state** (`scout/state.py`), `StateGraph`, `MemorySaver` checkpointer.
# * **Pause/resume:** `interrupt()` in `clarify`, resumed with `Command(resume=answers)` on the same `thread_id`.
# * **Two routing decisions** are conditional edges: *request clear?* and *enough postings?* (max 2 broaden retries).
# * **Tool calling:** `search_jobs` is a LangChain `@tool` bound to the model, which decides the calls.
# * **Structured output:** all LLM outputs and the final brief are Pydantic models.
# * **LLM does language, Python does maths:** the LLM extracts skills per posting and judges the outlook from a Python-built
#   signal panel; medians, quartiles, counts and shares are computed in `analytics.py`.
# * **Free-tier safety:** analysis is capped (`MAX_POSTINGS_ANALYSED`, default 120, closest matches first), batched, paced to
#   your RPM, retried with backoff, with Groq as fallback. Anything capped or degraded is flagged in the brief's run notes.
# * **Evidence tracing:** each insight carries posting IDs; the brief JSON has a `sources` map and the UI shows clickable links.
#
# ## Setup
#
# ```bash
# python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# pip install -r requirements.txt
# cp .env.example .env                                   # then fill in your keys
# ```
# Keys needed (all free): Adzuna (developer.adzuna.com), Gemini (aistudio.google.com), Groq (console.groq.com).
# Check the exact Gemini model ID in AI Studio and set `GEMINI_MODEL` if it differs.
#
# ## Run
#
# ```bash
# streamlit run app.py                                              # web UI
# python -m scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear-data-analyst-bangalore
# python -m scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous-engineer-texas
# pytest -q                                                         # offline tests, no keys needed
# ```
#
# ## Deploy (free): Streamlit Community Cloud
# Push to a public GitHub repo, create the app from `app.py`, and paste the keys from `.env` into the app's **Secrets**
# (`ADZUNA_APP_ID = "..."` etc.). Secrets are exposed as environment variables.
#
# ## Confidence tags
# Estimates (median, mix) : **High** >= 30 postings, **Medium** 10-29, **Low** < 10 (one level lower if many pay figures needed
# a guessed period). Shares ("X in N postings"): **High** base >= 40 and count >= 15; **Low** base < 15 or count < 5; else **Medium**.
#
# **Outlook confidence** is never High (supply is unmeasured): Medium needs >= 30 postings and the LLM agreeing with the rule-based
# cross-check; otherwise Low. Signals resting on fewer than 10 postings are reported as null and ignored.
#
# ## Known limitations
# * Adzuna returns truncated descriptions, so skills come from snippets, not full ads.
# * Many postings hide pay; Adzuna-predicted salaries are excluded. Hourly/monthly figures are converted by a documented heuristic.
# * Hiring outlook is **demand-side only** (candidate supply is not measured); a rule-based baseline is shown as a cross-check.
# * Broadened searches can drift from the requested location (flagged in assumptions).
# * Free-tier caps limit how many postings are analysed.