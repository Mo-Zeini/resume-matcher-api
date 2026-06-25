"""
test_api.py
-----------
Basic tests for the Resume vs Job Description Matcher API.

These tests verify that all endpoints respond correctly and that
the core matching logic produces expected results.

Run with:
    pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# add src to path so imports work correctly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.main import app

# create a test client that simulates HTTP requests to the API
client = TestClient(app)

# --- sample data for tests ---
STRONG_RESUME = """
Mohamed Elzeini - Applied AI Student. Skills: Python, Pandas, NumPy,
Scikit-learn, Machine Learning, Docker, Kubernetes, AWS, EC2, S3,
GitHub Actions, Terraform, SQL, PostgreSQL, NLP, Deep Learning,
A/B Testing, Agile, Jira, Power BI, Jupyter, Git, GitHub, Linux.
Experience: Working Student Automation and AI at BestSecret Group,
leveraging Python for data analysis and AI-powered customer service
automation across 27 European markets. Improved automation rate by 12%.
Working Student IT Support at HeyJobs, deployed AI assistants, designed
Jira automation workflows, managed ETL processes and API integrations.
Education: IU International University, B.Sc. Applied Artificial Intelligence.
"""

MATCHING_JD = """
We are looking for a motivated Working Student in AI and Data Automation
to join our growing team in Berlin. You will support our AI-driven automation
initiatives, analyze data pipelines, and help optimize our machine learning
workflows. Requirements: Currently enrolled in Computer Science, Applied AI,
or Data Science. Strong Python skills including Pandas, NumPy, and Scikit-learn.
Experience with cloud platforms especially AWS. Familiarity with Docker and
containerization. Knowledge of SQL and data pipeline development. Experience
with automation tools and workflow management. Understanding of machine learning
concepts and NLP. Good communication skills in English and German.
Nice to have: Experience with A/B testing, Jira, GitHub Actions.
"""

WEAK_JD = """
We are looking for a Senior Embedded Systems Engineer to join our automotive
software division. Requirements: Expert knowledge of C and C++ for real-time
systems. Deep experience with AUTOSAR architecture and standards. Strong
knowledge of CAN and LIN communication protocols. Experience with RTOS systems
such as FreeRTOS or QNX. Hardware debugging skills using oscilloscopes and
logic analyzers. Experience with MATLAB and Simulink for model-based development.
Knowledge of functional safety standards including ISO 26262. Experience with
Vector tools such as CANalyzer and CANoe. Strong MISRA C++ compliance experience.
Knowledge of cybersecurity standards for automotive systems ISO 21434.
"""


# --- system endpoint tests ---

def test_health_check():
    """Health endpoint should return 200 and status healthy."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "uptime_seconds" in data
    assert "modules" in data
    # verify all modules are reported as loaded
    assert data["modules"]["preprocess"] == "loaded"
    assert data["modules"]["skill_extractor"] == "loaded"
    assert data["modules"]["semantic_matcher"] == "loaded"
    assert data["modules"]["scorer"] == "loaded"


def test_metrics_endpoint():
    """Metrics endpoint should return 200 with usage statistics."""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "total_requests" in data
    assert "successful_matches" in data
    assert "failed_requests" in data
    assert "average_response_time_ms" in data


# --- matching endpoint tests ---

def test_match_text_returns_200():
    """POST /match with valid text should return 200."""
    response = client.post("/match", json={
        "resume_text": STRONG_RESUME,
        "jd_text": MATCHING_JD
    })
    assert response.status_code == 200


def test_match_text_response_structure():
    """POST /match response should contain all expected fields."""
    response = client.post("/match", json={
        "resume_text": STRONG_RESUME,
        "jd_text": MATCHING_JD
    })
    data = response.json()

    # check all required fields are present
    required_fields = [
        "hybrid_score", "tfidf_score", "semantic_score",
        "fit_category", "recommendation", "matched_skills",
        "missing_skills", "skill_match_ratio"
    ]
    for field in required_fields:
        assert field in data, f"Missing field: {field}"


def test_match_scores_are_valid_range():
    """All scores should be between 0.0 and 1.0."""
    response = client.post("/match", json={
        "resume_text": STRONG_RESUME,
        "jd_text": MATCHING_JD
    })
    data = response.json()
    assert 0.0 <= data["hybrid_score"] <= 1.0
    assert 0.0 <= data["tfidf_score"] <= 1.0
    assert 0.0 <= data["semantic_score"] <= 1.0
    assert 0.0 <= data["skill_match_ratio"] <= 1.0


def test_fit_category_is_valid():
    """fit_category should be one of the three expected values."""
    response = client.post("/match", json={
        "resume_text": STRONG_RESUME,
        "jd_text": MATCHING_JD
    })
    data = response.json()
    valid_categories = ["Strong Match", "Partial Match", "Weak Match"]
    assert data["fit_category"] in valid_categories


def test_strong_match_scores_higher_than_weak():
    """A matching JD should score higher than a mismatched JD."""
    strong_response = client.post("/match", json={
        "resume_text": STRONG_RESUME,
        "jd_text": MATCHING_JD
    })
    weak_response = client.post("/match", json={
        "resume_text": STRONG_RESUME,
        "jd_text": WEAK_JD
    })
    strong_score = strong_response.json()["hybrid_score"]
    weak_score = weak_response.json()["hybrid_score"]
    assert strong_score > weak_score, (
        f"Strong match ({strong_score}) should score "
        f"higher than weak match ({weak_score})"
    )


def test_match_short_text_returns_422():
    """Texts under 50 words should return 422 validation error."""
    response = client.post("/match", json={
        "resume_text": "Python developer with ML skills.",
        "jd_text": MATCHING_JD
    })
    assert response.status_code == 422
    assert "too short" in response.json()["detail"]


# --- skill extraction tests ---

def test_extract_skills_returns_200():
    """POST /extract-skills with valid text should return 200."""
    response = client.post("/extract-skills", json={
        "text": "Experienced Python developer with Docker, Kubernetes, and AWS skills."
    })
    assert response.status_code == 200


def test_extract_skills_finds_known_skills():
    """Skill extractor should find clearly mentioned skills."""
    response = client.post("/extract-skills", json={
        "text": "I have strong Python, Docker, and machine learning skills with AWS experience."
    })
    data = response.json()
    assert "found_skills" in data
    assert "python" in data["found_skills"]
    assert "docker" in data["found_skills"]
    assert "machine learning" in data["found_skills"]
    assert "aws" in data["found_skills"]
