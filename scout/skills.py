"""Skill canonicalisation and counting.

The model decides *which* skills a posting asks for; the counting happens here, in
Python, so the numbers in the brief are reproducible and a spelling variant can
never be counted twice for the same posting.
"""

from __future__ import annotations

import re
from collections import Counter

from .schemas import SkillStat

# Variant (lowercase) -> display name. Anything not listed keeps its own spelling.
ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "java script": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "gcp": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "advanced excel": "Excel",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "gen ai": "Generative AI",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "looker": "Looker",
    "looker studio": "Looker",
    "tableau": "Tableau",
    "power query": "Power Query",
    "dax": "DAX",
    "pandas": "pandas",
    "numpy": "NumPy",
    "python": "Python",
    "r": "R",
    "sql": "SQL",
    "snowflake": "Snowflake",
    "dbt": "dbt",
    "airflow": "Airflow",
    "spark": "Spark",
    "pyspark": "Spark",
    "kafka": "Kafka",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "git": "Git",
    "rest apis": "REST APIs",
    "rest api": "REST APIs",
    "api integration": "REST APIs",
    "etl": "ETL",
    "elt": "ELT",
    "data warehousing": "Data Warehousing",
    "data modeling": "Data Modelling",
    "data modelling": "Data Modelling",
    "statistics": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "data visualization": "Data Visualisation",
    "data visualisation": "Data Visualisation",
    "dashboards": "Dashboards",
    "stakeholder management": "Stakeholder Management",
    "communication": "Communication",
}

MIN_LENGTH = 2
MAX_SKILLS_PER_POSTING = 25


def canonical(skill: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", skill.strip().strip(".,;:()[]")).lower()
    if not cleaned:
        return None
    # Known names win before the length filter, so "R" survives it.
    if cleaned in ALIASES:
        return ALIASES[cleaned]
    if len(cleaned) < MIN_LENGTH:
        return None
    # A skill written as "PostgreSQL 15" or "Excel (advanced)" should still match.
    for variant, display in ALIASES.items():
        if re.fullmatch(rf"{re.escape(variant)}[\s0-9.\-+]*", cleaned):
            return display
    return skill.strip().title() if skill.islower() else skill.strip()


def canonicalise(skills: list[str]) -> list[str]:
    """Dedupe within one posting after mapping variants to one display name."""
    seen: list[str] = []
    for skill in skills:
        name = canonical(skill)
        if not name:
            continue
        if name not in seen:
            seen.append(name)
    return seen[:MAX_SKILLS_PER_POSTING]


def skill_counts(per_posting: dict[str, list[str]], relevant_postings: int) -> list[SkillStat]:
    """Count each skill once per posting, then rank."""
    counter: Counter[str] = Counter()
    for posting_id, skills in per_posting.items():
        for name in canonicalise(skills):
            counter[name] += 1
    total = max(relevant_postings, 1)
    return [
        SkillStat(skill=name, count=count, share=round(count / total, 3))
        for name, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    ]
