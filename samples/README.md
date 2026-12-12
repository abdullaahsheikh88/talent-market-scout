# Sample runs

Two runs, both produced by the agent against live job boards. Each folder holds the brief in
JSON and Markdown, the questions the agent asked, the exact postings it worked from, and the
run log.

| Folder | Request | What it shows |
| --- | --- | --- |
| `clear_software_engineer_remote/` | "Software Engineer, remote" | A specific request goes straight through: no clarifying pause, a plan with several title variants, a brief. |
| `ambiguous_analyst_remote/` | "Analyst" | The pause: the agent asks which kind of analyst and where, then resumes with the answers in `answers.json` and searches. |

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
