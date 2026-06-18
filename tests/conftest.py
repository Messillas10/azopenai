"""
conftest.py
-----------
Shared pytest fixtures for the azopenai test suite.
"""

import pytest


@pytest.fixture
def sample_cv():
    return {
        "document_id": "cv_001",
        "content": """
Professional Summary
Senior Python Developer with 5 years of experience.

Experience
Backend Developer – TechCorp (2020–Present)
- Built REST APIs using FastAPI and Django
- Deployed services on Azure

Education
BSc in Computer Science

Skills
Python, FastAPI, Django, SQL, Azure, Docker
""",
    }


@pytest.fixture
def sample_cvs(sample_cv):
    return [
        sample_cv,
        {
            "document_id": "cv_002",
            "content": """
Profile
Junior Python Developer with 1 year of experience.

Experience
Junior Developer – StartupXYZ (2023–Present)
- Assisted in building backend services

Education
BSc in Software Engineering

Skills
Python, SQL, Git
""",
        },
    ]


@pytest.fixture
def sample_system_prompt():
    return "You are an expert HR analyst. Extract structured information from the CV. Return only valid JSON."


@pytest.fixture
def sample_parsed_cv():
    return {
        "document_id": "cv_001",
        "document_type": "CV",
        "work_experience": [
            {
                "role": "Backend Developer",
                "company": "TechCorp",
                "responsibility": "Built REST APIs using FastAPI and Django",
                "timeframe": "2020–Present",
                "years_experience": 4,
            }
        ],
        "educational_level": [
            {
                "university": "Unknown",
                "degree_title": "BSc in Computer Science",
                "degree_level": "BSc",
                "discipline": "Computer Science",
                "finished": True,
                "timeframe": "",
            }
        ],
        "certificates": [],
        "soft_skills": [],
        "hard_skills": ["Python", "FastAPI", "Django", "SQL", "Azure", "Docker"],
        "languages": [],
    }
