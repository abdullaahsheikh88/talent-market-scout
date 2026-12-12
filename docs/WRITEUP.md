# Talent Market Scout: one-page write-up

## Architecture

The agent is a LangGraph `StateGraph` over one typed state (`scout/state.py`). The state is
split three ways: input (`request_text`, `request`, `answers`), working (`clarity`,
`questions`, `plan`, `postings`, `batch_extractions`, `stats`) and output (`brief`,
`brief_markdown`). Every node writes only its own keys, and three keys carry reducers so
repeated or parallel writes accumulate instead of overwriting: `api_errors`, `log` and
`batch_extractions`.

Eleven nodes, in three stages:

1. **Understand the request.** `intake` parses free text into a `HiringRequest` and asks
   the model a second, narrower question: is this specific enough to search? That answer is
   a `ClarityCheck`. If it is not clear, `clarify` pauses, `refine` merges the answers back
   into the request. `plan` drafts a `SearchPlan` of title variants, place and date window.
2. **Gather.** `fetch` hands the model one tool (`search_jobs`) and lets it choose the
   queries, while the node owns the mechanical parts: forcing the plan's country, capping
   recency, deduping on posting id, and summarising tool results back to the model instead
   of dumping 50 job descriptions into the context window. `broaden` widens the search when
   the haul is thin.
3. **Analyse and write.** `analyse` fans out with `Send`, one `extract_batch` node per 20
   postings, each naming the skills in its batch. `aggregate` computes every statistic the
   brief may quote, in Python. `write_brief` produces a Pydantic `BriefBody`, which is
   checked against the confidence thresholds and then rendered to Markdown from the model,
   so the JSON and the Markdown cannot disagree.

The split between model and code is the main design decision. The model reads postings and
writes prose. It never counts, averages or annualises anything, because those are the
numbers a client will act on, and a model that sums salaries will eventually be wrong in a
way nobody can see. Percentiles, pay disclosure, employer counts and skill counts are all
plain Python, reproducible from `postings.jsonl`.

## Human-in-the-loop

The pause is at `clarify`, after intake and before any API call is spent, using
`interrupt(payload)`. The payload carries the questions plus the parsed request. The graph
is compiled with `MemorySaver` and every run gets a `thread_id`, so the paused run is
checkpointed: `Command(resume=answers)` resumes at the same node with the state as it was.

Three details make it behave:

- **Skipped when not needed.** `route_after_intake` sends a specific request straight to
  `plan`. A clear request never pays for the pause.
- **Answers are merged, not appended.** `refine` updates the request through the same
  Pydantic model, so a vague answer ("not sure") becomes a concrete choice that is recorded
  in the run notes rather than a sentence buried in a prompt.
- **A second, optional pause.** With `SCOUT_PLAN_APPROVAL=1`, `approve_plan` interrupts
  with the drafted plan so the user can edit it before any postings are fetched.

## Failure modes

> **WRITE THIS SECTION YOURSELF.** The assessment asks what the agent gets wrong and why,
> honestly. Notes from the build, for you to check, cut down and put in your own words:
>
> - The hiring outlook is a rule of thumb (demand volume plus pay spread). There is no
>   candidate-side data, so "Hard to fill" can be wrong. The rule is written down in
>   `confidence.py` and the model is allowed to disagree, and when it does the run notes say so.
> - Pay disclosure is often thin, so a salary band can rest on a handful of postings. The
>   brief reports the disclosure share for exactly that reason.
> - Skill extraction is a model reading of the description: the same skill named differently
>   in two postings can still split, and a skill implied by the title is not counted.
> - Broadening the second time drops the city filter, which quietly changes the question
>   from "Bangalore" to "India". The brief says it broadened, but a reader can miss it.
> - Agency reposts of one job count as separate postings, so demand can be overstated.
> - Adzuna returns pay without a currency or period field. Assuming annual and local
>   currency is right almost always, and wrong quietly when it is not.

## What's next

> **WRITE THIS SECTION YOURSELF.** What you would build with more time, in your own words.
> Candidates from the build, if you agree with any of them:
>
> - A `Store` for long-term memory so a user's currency and seniority preferences carry
>   across runs (the stretch goal in the brief).
> - A small web UI over the same graph, so the pause is a form rather than a terminal prompt.
> - A second jobs source, to compare coverage and to keep working when one API rate-limits.
> - An evaluation set: a handful of role-and-place pairs with hand-checked numbers, so
>   changes to the prompts can be measured instead of eyeballed.
> - A salary model that separates contract rates from annual salaries instead of
>   annualising both into one median.
