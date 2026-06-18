import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from domain.cv.cvs_v2 import CVS
from azopenai import profile_cvs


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


# Adaptar dataset al formato API
cvs = []

for cv in CVS:
    cvs.append({
        "document_id": cv["id"],
        "content": f"""
Document ID: {cv["id"]}

CV:
{cv["content"]}
"""
    })


results = profile_cvs(
    cvs=cvs,
    system_prompt=SYSTEM_PROMPT
)

print("=== CV Extraction Results ===")

for r in results:
    print(r)