"""Skill name normalisation: merge spelling variants so each skill is counted under one name.

The LLM extracts skills as written ("Postgres", "postgresql", "MS Excel"); this module maps them
to a canonical name. Unknown skills are kept, cleaned up, so nothing silently disappears.
"""

from __future__ import annotations

import re

ALIASES: dict[str, str] = {
    # databases / query
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "my sql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "microsoft sql server": "SQL Server", "t-sql": "SQL Server", "tsql": "SQL Server",
    "sql": "SQL", "structured query language": "SQL", "nosql": "NoSQL", "mongo": "MongoDB", "mongodb": "MongoDB",
    # languages
    "python": "Python", "python3": "Python", "python 3": "Python", "r": "R", "r programming": "R",
    "javascript": "JavaScript", "js": "JavaScript", "typescript": "TypeScript", "ts": "TypeScript",
    "java": "Java", "c#": "C#", "csharp": "C#", "c sharp": "C#", "c++": "C++", "cpp": "C++", "golang": "Go", "go": "Go",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js", "react": "React", "reactjs": "React", "react.js": "React",
    # analytics / BI
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "tableau": "Tableau", "looker": "Looker", "pandas": "pandas", "numpy": "NumPy",
    "statistics": "Statistics", "statistical analysis": "Statistics",
    "data visualisation": "Data visualization", "data visualization": "Data visualization",
    "machine learning": "Machine learning", "ml": "Machine learning",
    # cloud / devops
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure", "docker": "Docker", "kubernetes": "Kubernetes", "k8s": "Kubernetes",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "ci cd": "CI/CD", "git": "Git", "github": "Git",
    # engineering (non-software)
    "autocad": "AutoCAD", "auto cad": "AutoCAD", "solidworks": "SolidWorks", "solid works": "SolidWorks",
    "pe": "PE license", "pe license": "PE license", "professional engineer": "PE license",
    "eit": "EIT/FE", "fe": "EIT/FE", "eit/fe": "EIT/FE",
    # soft skills that postings often list
    "communication": "Communication", "communication skills": "Communication",
    "stakeholder management": "Stakeholder management",
}

_TRAILING = re.compile(r"\b(skills?|experience|knowledge|proficiency)\b$")


def canonical_skill(raw: str) -> str | None:
    """Return the canonical skill name, or None if the string is empty after cleaning."""
    s = re.sub(r"\s+", " ", raw.strip().lower().strip(" .,:;-()"))
    s = _TRAILING.sub("", s).strip()
    if not s or len(s) > 60:
        return None
    if s in ALIASES:
        return ALIASES[s]
    # Keep unknown skills, with tidy casing: "data modelling" -> "Data modelling"
    return raw.strip().strip(" .,:;-()") if any(c.isupper() for c in raw[1:]) else s[:1].upper() + s[1:]
