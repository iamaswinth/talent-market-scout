# Run transcript

Request: `{"role": "Engineer", "location": "Texas"}`

## Steps

- Read the request
- Request is ambiguous: role ambiguity, location ambiguity

**Paused (clarify)**

```json
{
  "kind": "clarify",
  "round": 1,
  "ambiguities": [
    "role ambiguity",
    "location ambiguity"
  ],
  "questions": [
    {
      "id": "engineering_discipline",
      "question": "Which engineering discipline is the role?",
      "options": [
        "Software Engineer",
        "Mechanical Engineer",
        "Civil Engineer",
        "Electrical Engineer"
      ]
    },
    {
      "id": "location_scope",
      "question": "Do you want to search for jobs in the whole Texas state or a specific city?",
      "options": [
        "Whole Texas",
        "Specific city"
      ]
    }
  ]
}
```

**Resumed with**

```json
{
  "engineering_discipline": "Software Engineer",
  "location_scope": "Whole Texas region"
}
```

- Got answers (round 1)
- Request is clear: Software Engineer in Texas (us)
- Planned search: ['Software Engineer', 'Software Developer', 'Application Developer', 'Software Programmer', 'Backend Engineer'] in Texas (us), last 30 days

**Paused (review_plan)**

```json
{
  "kind": "review_plan",
  "plan": {
    "title_variants": [
      "Software Engineer",
      "Software Developer",
      "Application Developer",
      "Software Programmer",
      "Backend Engineer"
    ],
    "where": "Texas",
    "country": "us",
    "max_days_old": 30,
    "target_postings": 100,
    "rationale": "Software Engineer is a common role with many postings in Texas, and including common synonyms ensures broad coverage; 30 days is standard to capture recent trends, and 100 postings provide a reliable sample size."
  }
}
```

**Resumed with**

```json
{
  "action": "approve"
}
```

- Search plan reviewed
- Fetch attempt 1: 150 returned, 139 unique so far, 122 matching the role
- Analysing 122 postings in batches
-   batch 4: 22 relevant
-   batch 3: 25 relevant
-   batch 0: 25 relevant
-   batch 2: 25 relevant
-   batch 1: 24 relevant
- Merged: 121 relevant postings, 17 facts
- Brief written
