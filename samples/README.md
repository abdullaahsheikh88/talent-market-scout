# Sample runs

Two runs, both produced by the agent against the live Adzuna API. Each folder holds the
brief in JSON and Markdown, the questions the agent asked, the exact postings it worked
from, and the run log.

| Folder | Request | What it shows |
| --- | --- | --- |
| `clear_data_analyst_bangalore/` | "Data Analyst in Bangalore" | A specific request goes straight through: no clarifying pause, one plan, one fetch, a brief. |
| `ambiguous_engineer_texas/` | "Engineer in Texas" | The pause: the agent asks which kind of engineer and which part of Texas, then resumes with the answers and searches. |

## Reproducing

```bash
# clear
python -m scout.cli --request "Data Analyst in Bangalore" --out samples/clear_data_analyst_bangalore

# ambiguous: the answers the agent was given are in answers.json
python -m scout.cli --request "Engineer in Texas" \
  --answers samples/ambiguous_engineer_texas/answers.json \
  --out samples/ambiguous_engineer_texas
```

Live postings move, so a fresh run will not match these files number for number. The
`postings.jsonl` in each folder is the record of what the checked-in brief was built from.
