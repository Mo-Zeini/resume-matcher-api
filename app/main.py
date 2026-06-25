"""
main.py
-------
FastAPI application for the Resume vs Job Description Matcher API.

This is the entry point of the entire system. It wires together all
the modules (preprocess, skill_extractor, semantic_matcher, scorer)
and exposes them as HTTP endpoints.

Endpoints:
    POST /match        — main endpoint: takes resume + JD, returns full analysis
    POST /extract-skills — extracts skills from a single text or PDF
    GET  /health       — returns system status
    GET  /metrics      — returns basic usage statistics

Run locally with:
    uvicorn app.main:app --reload --port 8000

Then visit: http://localhost:8000/docs for interactive API documentation
"""

import os
import sys
import time
import logging
import traceback
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# add the src directory to the Python path so we can import our modules
# this handles both local development and Docker deployment
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import preprocess_pdf, preprocess_text, get_text_stats
from skill_extractor import run_skill_extraction
from semantic_matcher import run_semantic_matching
from scorer import score_match

# --- logging setup ---
# use JSON-style logging for production readability
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s"
)
logger = logging.getLogger(__name__)

# --- metrics tracking ---
# simple in-memory counters for the /metrics endpoint
# in a production system these would be stored in a database
_metrics = {
    "total_requests": 0,
    "successful_matches": 0,
    "failed_requests": 0,
    "total_response_time_ms": 0,
    "startup_time": time.time()
}


# --- lifespan handler ---
# runs startup and shutdown logic around the app lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    # startup: log that the app is ready
    logger.info("Resume Matcher API starting up...")
    logger.info("All modules loaded — API is ready to accept requests")
    yield
    # shutdown: log graceful shutdown
    logger.info("Resume Matcher API shutting down...")


# --- FastAPI app initialization ---
app = FastAPI(
    title="Resume vs Job Description Matcher API",
    description=(
        "An NLP-powered API that matches resumes against job descriptions "
        "using a hybrid TF-IDF + Sentence Transformer approach. "
        "Returns a match score, fit category, matched skills, and missing skills."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# --- CORS middleware ---
# allows the API to be called from web frontends and testing tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # in production, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic models ---
# these define the structure of JSON request and response bodies

class TextMatchRequest(BaseModel):
    """Request body for text-based matching (no file upload)."""
    resume_text: str
    jd_text: str

    class Config:
        json_schema_extra = {
            "example": {
                "resume_text": "Python developer with 3 years of experience in machine learning, Docker, and AWS...",
                "jd_text": "We are looking for a Python developer with ML experience and cloud skills..."
            }
        }


class SkillExtractRequest(BaseModel):
    """Request body for skill extraction from raw text."""
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Experienced in Python, Docker, Kubernetes, FastAPI, and PostgreSQL..."
            }
        }


# --- helper function ---
def _run_full_pipeline(resume_text: str, jd_text: str) -> dict:
    """
    Run the complete matching pipeline on two text inputs.

    This is the core logic shared by all match endpoints — whether the
    input comes as raw text or extracted from a PDF, it all goes through
    this function.

    Args:
        resume_text: raw resume text
        jd_text: raw job description text

    Returns:
        complete scored result dictionary from scorer.score_match()
    """
    # validate that both inputs have enough content to be meaningful
    resume_stats = get_text_stats(resume_text)
    jd_stats = get_text_stats(jd_text)

    if not resume_stats["is_sufficient"]:
        raise HTTPException(
            status_code=422,
            detail=f"Resume text is too short ({resume_stats['word_count']} words). "
                   "Please provide at least 50 words for reliable matching."
        )

    if not jd_stats["is_sufficient"]:
        raise HTTPException(
            status_code=422,
            detail=f"Job description text is too short ({jd_stats['word_count']} words). "
                   "Please provide at least 50 words for reliable matching."
        )

    # run skill extraction (TF-IDF component)
    skill_results = run_skill_extraction(resume_text, jd_text)

    # run semantic matching (Sentence Transformer component)
    semantic_results = run_semantic_matching(resume_text, jd_text)

    # combine into final scored result
    final_result = score_match(skill_results, semantic_results)

    return final_result


# --- endpoints ---

@app.get("/health", tags=["System"])
def health_check():
    """
    Check if the API is running and all modules are loaded.

    Returns system status and uptime. Used by deployment platforms
    (Render, Docker) to verify the service is healthy.
    """
    uptime_seconds = round(time.time() - _metrics["startup_time"], 1)

    return {
        "status": "healthy",
        "uptime_seconds": uptime_seconds,
        "version": "1.0.0",
        "modules": {
            "preprocess": "loaded",
            "skill_extractor": "loaded",
            "semantic_matcher": "loaded",
            "scorer": "loaded"
        }
    }


@app.get("/metrics", tags=["System"])
def get_metrics():
    """
    Return basic usage statistics for the API.

    Tracks total requests, successful matches, failures, and average
    response time. Useful for monitoring API performance over time.
    """
    total = _metrics["total_requests"]

    # calculate average response time — avoid division by zero
    avg_response_ms = (
        round(_metrics["total_response_time_ms"] / total, 1)
        if total > 0 else 0
    )

    return {
        "total_requests": total,
        "successful_matches": _metrics["successful_matches"],
        "failed_requests": _metrics["failed_requests"],
        "average_response_time_ms": avg_response_ms,
        "uptime_seconds": round(time.time() - _metrics["startup_time"], 1)
    }


@app.post("/match", tags=["Matching"])
def match_text(request: TextMatchRequest):
    """
    Match a resume against a job description using raw text input.

    Takes resume and job description as plain text strings and returns
    a full analysis including hybrid match score, fit category, matched
    skills, missing skills, and a recommendation.

    This endpoint is ideal for programmatic use where text has already
    been extracted from documents.
    """
    start_time = time.time()
    _metrics["total_requests"] += 1

    try:
        logger.info("POST /match — text input received")

        # run the full pipeline
        result = _run_full_pipeline(request.resume_text, request.jd_text)

        # track metrics
        elapsed_ms = round((time.time() - start_time) * 1000, 1)
        _metrics["successful_matches"] += 1
        _metrics["total_response_time_ms"] += elapsed_ms
        result["response_time_ms"] = elapsed_ms

        logger.info(
            f"POST /match — complete in {elapsed_ms}ms, "
            f"score: {result['hybrid_score']}, "
            f"category: {result['fit_category']}"
        )

        return result

    except HTTPException:
        # re-raise HTTP exceptions as-is (validation errors etc.)
        _metrics["failed_requests"] += 1
        raise

    except Exception as e:
        # catch unexpected errors and return a clean 500 response
        _metrics["failed_requests"] += 1
        logger.error(f"POST /match failed: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {str(e)}"
        )


@app.post("/match-pdf", tags=["Matching"])
async def match_pdf(
    resume_file: UploadFile = File(..., description="Resume as a PDF file"),
    jd_text: str = Form(..., description="Job description as plain text")
):
    """
    Match a PDF resume against a job description text.

    Accepts a PDF file upload for the resume and plain text for the job
    description. Extracts text from the PDF automatically using pdfplumber,
    then runs the full matching pipeline.

    Use this endpoint when the user uploads an actual resume PDF file.
    """
    start_time = time.time()
    _metrics["total_requests"] += 1

    try:
        logger.info(f"POST /match-pdf — file: {resume_file.filename}")

        # validate that the uploaded file is actually a PDF
        if not resume_file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=422,
                detail="Only PDF files are supported. Please upload a .pdf file."
            )

        # read the PDF file bytes from the upload
        pdf_bytes = await resume_file.read()

        if len(pdf_bytes) == 0:
            raise HTTPException(
                status_code=422,
                detail="The uploaded PDF file is empty."
            )

        # extract text from the PDF
        resume_text = preprocess_pdf(pdf_bytes, lemmatize=False)

        if not resume_text:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Could not extract text from the PDF. "
                    "Make sure the PDF contains selectable text "
                    "(not a scanned image)."
                )
            )

        logger.info(
            f"PDF text extracted — {len(resume_text)} chars from "
            f"{resume_file.filename}"
        )

        # run the full pipeline with the extracted text
        result = _run_full_pipeline(resume_text, jd_text)

        # add file metadata to the response
        result["source_file"] = resume_file.filename

        # track metrics
        elapsed_ms = round((time.time() - start_time) * 1000, 1)
        _metrics["successful_matches"] += 1
        _metrics["total_response_time_ms"] += elapsed_ms
        result["response_time_ms"] = elapsed_ms

        logger.info(
            f"POST /match-pdf — complete in {elapsed_ms}ms, "
            f"score: {result['hybrid_score']}, "
            f"category: {result['fit_category']}"
        )

        return result

    except HTTPException:
        _metrics["failed_requests"] += 1
        raise

    except Exception as e:
        _metrics["failed_requests"] += 1
        logger.error(f"POST /match-pdf failed: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred during PDF processing: {str(e)}"
        )


@app.post("/extract-skills", tags=["Skills"])
def extract_skills_endpoint(request: SkillExtractRequest):
    """
    Extract skills from a single text input.

    Useful for previewing what skills the system detects in a resume
    or job description before running the full match. Also helpful
    for debugging and understanding why a match scored the way it did.
    """
    _metrics["total_requests"] += 1

    try:
        from skill_extractor import (
            load_skills_taxonomy,
            flatten_taxonomy,
            extract_skills
        )

        # load taxonomy and extract skills from the input text
        taxonomy = load_skills_taxonomy()
        skill_list = flatten_taxonomy(taxonomy)
        found_skills = extract_skills(request.text, skill_list)

        return {
            "found_skills": found_skills,
            "skill_count": len(found_skills),
            "word_count": get_text_stats(request.text)["word_count"]
        }

    except Exception as e:
        _metrics["failed_requests"] += 1
        logger.error(f"POST /extract-skills failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Skill extraction failed: {str(e)}"
        )
