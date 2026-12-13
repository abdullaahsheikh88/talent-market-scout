# Sample runs

Two runs, both produced by the agent against live job boards. Each folder holds the brief in
JSON and Markdown, the questions the agent asked, the exact postings it worked from, and the
run log.

| Folder | Request | What it shows |
| --- | --- | --- |
| `clear_software_engineer_remote/` | "Software Engineer, remote" | A specific request becomes a plan with several title variants, then a brief. Under the endpoint used here the intake check paused once; `answers.json` restates the request, so the search is the same one. |
| `ambiguous_analyst_remote/` | "Analyst" | The pause: the agent asks which kind of analyst and where, then resumes with the answers in `answers.json` and searches. |

## How these runs were produced, and what that means

Both runs were executed against a free OpenAI-compatible endpoint, not OpenAI: Pollinations
(`https://text.pollinations.ai/openai`, model `openai-fast`), because no OpenAI API key was
available when the samples were generated. Nothing else changed. `OPENAI_BASE_URL` and
`OPENAI_MODEL` were set and no file under `scout/` differs from the repository. Every step,
every tool call and every number in these folders came from that run.

Four things follow, stated plainly:

- These are not OpenAI runs. A run against `gpt-4o-mini` will read differently, and may be better.
- The free endpoint allows one reply every 45 seconds, so the runs are paced. It also caps a prompt at
  about 16,000 characters, so `SCOUT_BATCH_SIZE` was lowered to 4 for these runs (default 20). That
  changes how many postings go into one extraction call, not what is extracted.
- Under this model the intake clarity check paused on both requests, including the specific one. Each run was resumed with answers that restate the request itself (`answers.json` in each folder). The original run of the specific request against `gpt-4o-mini` went straight through, so read the pause there as this model being cautious, not as the graph needing it.

One more artefact of the substitute model: in the software-engineer run it phrased its one
clarifying question in Swedish (`questions.md` in that folder). The answer supplied was
"Remote", and the brief itself is in English.

The analyst run returned 3 relevant postings, all from one employer: the keyless boards are
thin for that role at the moment, and the brief says so and lowers its confidence tags rather
than padding the sample.

## Why these requests, and not the brief's own examples

The brief's examples are "Data Analyst, Bangalore" and "Engineer, Texas". Both need a jobs
API that takes a city and a country: that is Adzuna, and it needs a free API key.

These runs use the keyless boards instead (Remote OK, Remotive, Jobicy, Arbeitnow, Working
Nomads), which are remote-work boards. They answer "what does this role look like in the
remote market" rather than "how competitive is it in one city". With an Adzuna key the agent
searches Adzuna and the same two commands work unchanged with a city in the request.

Two consequences worth knowing before reading the briefs:

- The samples are smaller than a paid board would give, and pay is disclosed far less often.
  The brief reports the disclosure share and lowers its confidence tags rather than guessing.
- Every posting keeps its original URL and its board name, so any number can be traced back.

## Reproducing

```bash
# clear
python -m scout.cli --request "Software Engineer, remote" --out samples/clear_software_engineer_remote

# ambiguous: the answers the agent was given are in answers.json
python -m scout.cli --request "Analyst" \
  --answers samples/ambiguous_analyst_remote/answers.json \
  --out samples/ambiguous_analyst_remote
```

Live postings move, so a fresh run will not match these files number for number. The
`postings.jsonl` in each folder is the record of what the checked-in brief was built from.
