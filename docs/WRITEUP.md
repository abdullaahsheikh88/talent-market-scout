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

The hiring outlook is the weakest thing in the brief. I built it as a rule over the two
numbers I actually have: how many postings there are, and how widely pay varies. I have no
data on how many candidates are out there, so "Hard to fill" really means "employers are
paying a wide range", which is not the same thing. The rule sits in `confidence.py` so it
can be argued with, and when the model overrules it the run notes say so.

Pay disclosure is thin, and thin disclosure makes a salary band unreliable. On the keyless
remote boards most postings state no pay at all, so a band can rest on three or four
postings. The brief prints the disclosure share next to the band for that reason: I would
rather show a weak band with its sample size than a confident one without.

Skills are the model's reading of the description. It is told to count a skill once per
posting, and variants are merged in code, so Postgres and PostgreSQL are one skill. But the
same skill written two different ways can still split, and a skill the title implies but the
ad never writes is not counted at all.

The second broadening step drops the city and searches the country. That is a real change to
the question, and a reader skimming the brief can miss it. The run notes say "broadened";
it should probably say it louder.

Dedupe is on the posting id, so the same job reposted by two agencies counts twice. I chose
that over deduping on title plus company, because the other way silently merges two genuine
openings at one employer into one and undercounts demand.

Adzuna sends pay with no currency and no period, so I read it as annual pay in the local
currency. That is right nearly always, and quietly wrong when it is not. I do exclude
Adzuna's own estimated salaries from the disclosure count, because an estimate is not a
disclosure.

## What's next

In the order I would do them:

A second paid source beside Adzuna, and a small comparison between the two. Coverage is the
real weakness today: five keyless boards still give a thin sample, and for some roles almost
no pay data.

An evaluation set: ten role-and-place pairs where I have hand-checked the numbers, so a
change to a prompt can be measured instead of eyeballed. Right now I judge output quality by
reading it, which is exactly how a subtle regression gets in.

A web UI over the same graph, so the clarifying pause is a form rather than a terminal
prompt and a customer success manager could actually use it. The graph already pauses and
resumes; what is missing is the surface.

Long-term memory, the stretch goal in the brief: a LangGraph Store keyed by user, so the
currency and seniority someone chose once are remembered instead of asked again.

Contract rates separated from annual salaries. Today an hourly rate is annualised at 2,080
hours and mixed into the same median, which is the wrong comparison in a contract-heavy
market.
