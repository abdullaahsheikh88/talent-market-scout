# Talent Market Scout: one-page write-up

## Architecture

A LangGraph `StateGraph` over one typed state (`scout/state.py`): input (`request_text`,
`request`, `answers`), working (`clarity`, `plan`, `postings`, `batch_extractions`, `stats`)
and output (`brief`, `brief_markdown`). Each node writes only its own keys, and three keys
carry reducers so parallel writes accumulate instead of overwriting.

Eleven nodes in three stages. **Understand:** `intake` parses the request, then asks a
second, narrower question: is this specific enough to search? If not, `clarify` pauses and
`refine` merges the answers; `plan` drafts title variants, place and date window. **Gather:**
`fetch` gives the model one tool and lets it choose the queries, while the node owns the
mechanics: country, recency cap, dedupe on posting id, and tool results summarised back
rather than 50 job descriptions. `broaden` widens the search when the haul is thin.
**Analyse and write:** `analyse` fans out with `Send`, one `extract_batch` per 20 postings;
`aggregate` computes every statistic in Python; `write_brief` produces a Pydantic
`BriefBody`, checks it, and renders Markdown from the object so the JSON and the Markdown
cannot disagree.

The model reads postings and writes prose. It never counts or averages, because a model that
sums salaries will eventually be wrong in a way nobody can see. Percentiles, disclosure share
and skill counts are plain Python, reproducible from `postings.jsonl`.

## Human-in-the-loop

The pause is at `clarify`, after intake and before any API call is spent, using
`interrupt(payload)`. The graph is compiled with `MemorySaver` and every run has a
`thread_id`, so `Command(resume=answers)` continues at the same node with the state intact.

Three details matter. `route_after_intake` sends a specific request straight to `plan`, so a
clear request never pays for the pause. `refine` merges the answers through the same Pydantic
model, so a vague answer becomes a concrete choice recorded in the run notes. And with
`SCOUT_PLAN_APPROVAL=1` a second pause lets the user edit the search plan before any postings
are fetched.

## Failure modes

The hiring outlook is the weakest part. It is a rule over the two numbers I have: posting
volume and pay spread. I have no candidate-side data, so "Hard to fill" really means
"employers are paying a wide range". The rule is in `confidence.py` so it can be argued with,
and when the model overrules it the run notes say so.

Pay disclosure is thin, so a band can rest on three or four postings. The brief prints the
disclosure share beside the band, and says outright when there are too few disclosed salaries
for a band to mean anything. I would rather show a weak band with its sample size than a
confident one without.

Skills are the model's reading of the description. Variants merge in code, so Postgres and
PostgreSQL are one skill, but two different phrasings can still split, and a skill the title
implies but the ad never writes is not counted at all.

The second broadening step drops the city and searches the country, which quietly changes the
question. The run notes say "broadened"; it should be louder. Dedupe is on posting id, so an
agency repost of one job counts twice, and I chose that over deduping on title plus company,
which would silently merge two real openings at one employer.

Adzuna sends pay with no currency and no period, so I read it as annual in the local currency:
right nearly always, quietly wrong when it is not. Its estimated salaries are excluded from
the disclosure count, because an estimate is not a disclosure.

## What's next

A second paid source beside Adzuna: coverage is the real weakness, because the keyless boards
give a thin sample and little pay data. An evaluation set of ten role-and-place pairs with
hand-checked numbers, so a prompt change can be measured instead of eyeballed. A web UI over
the same graph, so the pause is a form a customer success manager could actually use.
Long-term memory through a LangGraph Store, the brief's stretch goal. And contract rates
separated from annual salaries, instead of annualising both into one median.

## How the sample runs were produced

Both checked-in runs were executed against a free OpenAI-compatible endpoint (Pollinations,
model `openai-fast`), not OpenAI, because no OpenAI key was available. Only `OPENAI_BASE_URL`,
`OPENAI_MODEL` and `SCOUT_BATCH_SIZE` (lowered to 4, because the endpoint caps a prompt at about
16,000 characters) were changed; no code under `scout/` differs. The endpoint allows one reply
every 45 seconds, so the runs are paced, and under this model the intake check paused on both
requests, including the specific one.
