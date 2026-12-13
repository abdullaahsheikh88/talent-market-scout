# Talent Market Scout

An agent that takes a hiring request and returns an evidence-backed talent market brief:
how many relevant jobs are open, what they pay, which skills employers ask for, and how
hard the role looks to fill. Built with LangGraph and LangChain. Every number in the
brief is computed from real postings fetched at run time.

Built as a technical assessment. The brief it produces is for a customer success manager
to hand to a client, so the two things it optimises for are: every claim traceable to
postings, and the agent saying plainly when the evidence is thin.

## What it does

```
$ python -m scout.cli --request "Data Analyst in Bangalore" --out runs/bangalore

# Talent market brief: Data Analyst in Bangalore
_Generated 2026-12-12T06:31:00+00:00 from 38 live postings._

## Summary
...
## Insights
- 38 relevant postings in 30 days, median 9 days old. (Medium, 38 postings. ...)
## Recommendations
- Job title: Data Analyst
- Salary band: INR 900,000 - 1,400,000 per year, median 1,100,000
## Hiring outlook
**Competitive**. 38 postings with pay clustering within 22% of the median, ...
```

Two runs are checked in under `samples/`, each with the brief in JSON and Markdown, the
questions the agent asked, and the raw postings it worked from.
Both checked-in runs were executed against a free OpenAI-compatible endpoint rather than
OpenAI, because no OpenAI key was available when they were generated; `samples/README.md`
says exactly what was changed (the endpoint, the model name and the extraction batch size) and what
that means.

## The graph

```
START
  |
intake                      parse the request, decide whether it is clear
  |
  |-- not clear --> clarify (interrupt: asks 1-3 questions) --> refine --> plan
  |                                                                        |
  |-- clear ---------------------------------------------------------------|
                                                                           |
plan                        search plan; optional second pause to approve it
  |
fetch                       model calls search_jobs, we dedupe and cap
  |
  |-- too few postings --> broaden (at most twice) --> fetch
  |
analyse                     fan out with Send, one node per batch
  |
extract_batch x N           model names the skills in each posting (parallel)
  |
aggregate                   counts, pay stats, employer counts: all in Python
  |
write_brief                 structured output -> Pydantic -> JSON and Markdown
  |
 END
```

| Node | Job | Writes to state |
| --- | --- | --- |
| `intake` | Parse the request into `HiringRequest`, then judge whether it is specific enough (`ClarityCheck`) | `request`, `clarity`, `questions` |
| `clarify` | `interrupt()` with the questions. The graph stops here | `answers` |
| `refine` | Merge the answers into the request | `request` |
| `plan` | Draft `SearchPlan`: title variants, place, date window | `plan` |
| `approve_plan` | Optional second `interrupt()` so the user can edit the plan | `plan`, `plan_approved` |
| `fetch` | Run the model's tool calls against the jobs API, dedupe, cap | `postings`, `api_errors` |
| `broaden` | Widen the search: more days and title variants, then drop the city | `plan` |
| `analyse` | Routing point that fans out with `Send` | nothing |
| `extract_batch` | Name the skills in each posting of one batch | `batch_extractions` |
| `aggregate` | Compute every statistic the brief may quote | `stats` |
| `write_brief` | Structured `BriefBody`, then validation, then render | `brief`, `brief_markdown` |

### The two routing decisions

Both are conditional edges, so the decision lives in the graph rather than inside a prompt:

- **Clear or ask?** `route_after_intake` reads `clarity.is_clear`. If the request is
  ambiguous the graph goes to `clarify`; if it is specific it goes straight to `plan`.
- **Enough postings or search again?** `route_after_fetch` compares the unique postings
  held against the plan's target. Under target it goes to `broaden` and back to `fetch`,
  at most twice (`SCOUT_MAX_FETCH_ATTEMPTS - 1`). After the last try it continues with
  what it has and says so in the run notes.

### The pause

`clarify` calls `interrupt(payload)`. The run suspends and the caller gets the payload
back. Because the graph is compiled with a checkpointer (`MemorySaver`) and the caller
holds a `thread_id`, `Command(resume=answers)` continues from that node with the whole
state intact: no re-parsing, no second fetch.

```python
state = app.invoke(initial, {"configurable": {"thread_id": run_id}})
while state.get("__interrupt__"):
    payload = state["__interrupt__"][0].value
    state = app.invoke(Command(resume=answer(payload)), {"configurable": {"thread_id": run_id}})
```

### Why the numbers are not written by the model

The model does two jobs: read postings and name skills, then write prose over numbers it
was handed. It never sums, averages or counts. Salary annualisation, percentiles, employer
counts and skill counts all happen in Python (`salary.py`, `skills.py`, `stats.py`), so:

- the same postings always give the same numbers;
- a spelling variant cannot be counted twice for one posting (`Postgres` and `PostgreSQL`
  merge before counting);
- an insight whose evidence count exceeds the sample is clamped, and the confidence tag is
  set by a written threshold rather than by the model's mood (`confidence.py`). Every
  override the checks make is listed in the brief's run notes.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill it in
```

You need one key, and a second one is optional:

| Variable | Where it comes from |
| --- | --- |
| `OPENAI_API_KEY` | Any OpenAI account. `OPENAI_MODEL` defaults to `gpt-4o-mini`. |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Optional. Free from https://developer.adzuna.com/ ("Create app"). |

With Adzuna keys the agent searches Adzuna: a city and a country, structured pay. Without
them it uses the keyless boards, and `SCOUT_JOBS_SOURCE` picks which one (default `auto`).
`.env` is gitignored and no key is ever written to a log.

### The job boards

| Source | Key | Coverage | Pay data |
| --- | --- | --- | --- |
| Adzuna | free key | city and country, including India | good: structured, but excludes its own estimates from the disclosure count |
| Remote OK | none | remote, latest 100 postings | some, in USD |
| Remotive | none | remote, searchable | free-text, parsed when it is unambiguous |
| Jobicy | none | remote, latest 50 postings | rarely |
| Arbeitnow | none | mostly Germany and the EU, latest 300 | none |
| Working Nomads | none | remote, latest listings | none |

The five keyless boards answer "what does this role look like in the remote market". They
cannot answer "how competitive is this in Bangalore", and they disclose pay far less often.
The agent reports what it has and says what it could not get. Each posting keeps its
original URL and its board name in `posting.source`, and the samples folder says which
boards produced it.

## Run

```bash
# a specific request that needs no clarification
python -m scout.cli --request "Software Engineer, remote" --out runs/engineers

# with an Adzuna key, the same command takes a city and a country
python -m scout.cli --request "Data Analyst in Bangalore" --out runs/bangalore

# an ambiguous one: answers come from a file, or use --interactive
python -m scout.cli --request "Analyst" --answers samples/ambiguous_analyst_remote/answers.json --out runs/analyst

# the same, answering at the prompt
python -m scout.cli --request "Analyst" --interactive
```

`--out` writes `brief.json`, `brief.md`, `stats.json`, `questions.md`, `postings.jsonl`
(the exact rows behind every number) and `run_log.md`.

To try the optional plan-approval pause: `SCOUT_PLAN_APPROVAL=1 python -m scout.cli ...`

## Tests

```bash
python -m pytest -q
```

36 tests, no API key and no network. They use a stub model and a fake jobs tool to cover
the parts that are easy to get wrong: a clear request skips the pause, an ambiguous one
pauses and resumes with its state intact, too few postings broadens exactly twice, five
postings split into batches merge into one skill count, a jobs API returning 429 still
produces a brief, a batch whose skills cannot be parsed keeps the pay numbers, and a model
that cannot write the brief at all gets a brief built from the numbers. The board adapters
are tested against captured payloads, including a free-text salary parser that returns
nothing rather than guessing.

## Design decisions

- **Adzuna** for postings: free, has salary fields, and covers India at city level. It
  returns pay already annualised in the local currency and does not send a currency or a
  period field, so we state that assumption rather than guessing per row.
- **No currency conversion.** A converted figure would be a number the brief presents as
  evidence while it is really our FX guess. The brief reports one currency, counts what it
  could not use, and says so.
- **Batches of 20** postings per model call, fanned out with `Send`, so a 200-posting run
  stays inside the context window and runs in parallel.
- **Tool results are summarised back to the model** (counts and ids, not 50 descriptions).
  The postings themselves are kept in state, so the context window is spent on choosing
  the next query rather than re-reading job ads.
- **Dedupe on posting id, then URL.** Not on title plus company: two real openings at one
  employer would collapse into one and undercount demand.
- **Broadening is a code path, not a prompt.** The first retry widens dates and strips
  seniority words from the titles; the second drops the city filter and searches the
  country. Both are logged.
- **Degrade, do not crash.** A batch the model cannot parse costs the skills section, not
  the run. A model that cannot write the brief at all gets one assembled from the numbers,
  and the run notes say which happened.

## Known limitations

- The hiring outlook is a rule of thumb over demand volume and pay spread. The API gives no
  candidate-side data, so it cannot know real scarcity. The rule is in `confidence.py`,
  the model may disagree with it, and a disagreement is recorded in the run notes.
- Salary disclosure is often low, and a role with few disclosed salaries gets a wide,
  weak band. The brief reports the disclosure share so the reader can judge it.
- Adzuna's India coverage is good but not complete; other boards are not searched.
- Skill extraction is the model's reading of the description. It is counted once per
  posting, but two postings naming the same skill differently may still split.
- Agency reposts of one job count as separate postings.
- No web UI and no deployed link: the brief lists both as good-to-have, not required.
- No long-term memory `Store` yet (stretch goal).

## What is not here

- The assessment document itself is not in this repo.
- No secrets, no `.env`, no cached API responses.
