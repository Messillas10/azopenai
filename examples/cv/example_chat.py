# example_chat.py

import json

from azopenai.chat import chat_completion


SYSTEM_PROMPT = """
You are an enterprise-grade AI system specialized in structured CV extraction.

Your task is to extract structured information from the provided CV.

Never include empty strings inside arrays.
If no soft skills are present, return an empty array.

STRICT EXTRACTION RULES:

1. You MUST strictly follow the provided JSON schema.
2. Do NOT add fields that are not present in the schema.
3. Do NOT omit required fields.
4. Do NOT invent information.
5. Do NOT create empty objects.
6. If a section does not exist, return an empty array for that section.

EDUCATION RULES (VERY IMPORTANT):

EDUCATION STRICT POLICY:

7. Only formal academic degrees must be included in "educational_level".
8. Formal degrees include:
    - BSc, BA, BEng, BBA, BEd, LLB, MBBS, BArch, BFA, BPharm, BCom
    - MSc, MA, MEng, MBA, MEd, LLM, MArch, MFA, MPharm, MCom
    - PhD
    - GCSE, A-Level, HNC, HND
9. Bootcamps, Diplomas, Online Courses, Coursera, Udemy,
    Certifications or non-degree programs MUST NOT be included
    in "educational_level".
10. Non-degree education must be added to "certificates".
11. If a degree title cannot be mapped to one of the allowed enum values,
    DO NOT create an educational_level object.
12. Never leave degree_level empty.
13. Never create empty educational_level objects.

LANGUAGE RULES:

14. Normalize language levels strictly to:
    - Basic
    - Intermediate
    - Advanced
    - Native

NUMERIC RULES:

15. years_experience must be numeric (decimal allowed).
16. Do NOT return text values for numeric fields.

OUTPUT RULE:

17. Return ONLY valid JSON.

This is a production CV screening system.
Schema compliance is mandatory.
""".strip()

CVS_V2 = [
        {
        "id": "cv_001",
        "text": """
Professional Summary
Backend Python developer with over 6 years of experience building scalable APIs
and backend services. Strong background in cloud-based systems and data platforms.

Experience
Senior Backend Developer – TechSolutions (2020–Present)
- Designed and maintained REST APIs using FastAPI and Django
- Deployed services on Azure App Services and Azure Functions
- Worked closely with data engineers on backend data pipelines
- Optimized SQL queries for PostgreSQL and Azure SQL Database

Backend Developer – DataCorp (2018–2020)
- Developed internal backend services in Python
- Built ETL processes and backend jobs for analytics teams
- Collaborated in Agile teams and performed code reviews

Education
BSc in Computer Science

Skills
Python, FastAPI, Django, SQL, Azure, Docker, Git
""",
    }
]

if __name__ == "__main__":
    output = chat_completion(
        SYSTEM_PROMPT,
        CVS_V2[0]["text"]
    )

    # Convertir a JSON bonito
    formatted_json = json.dumps(output, indent=4, ensure_ascii=False)

    print(formatted_json)
