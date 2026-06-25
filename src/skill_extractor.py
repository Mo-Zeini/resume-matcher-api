"""
skill_extractor.py
------------------
Extracts skills from resume and job description text using the curated
skills taxonomy combined with TF-IDF vectorization.

This is the TF-IDF component of the hybrid approach. It handles:
- Loading and flattening the skills taxonomy
- Extracting matched skills from any text input
- Computing keyword-based overlap between resume and job description
- Returning matched and missing skills for the API response

This module works alongside semantic_matcher.py — together they form
the hybrid scoring system.
"""

import json
import os
import logging
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import preprocess_text

# set up logging for this module
logger = logging.getLogger(__name__)

# build the path to the skills taxonomy file
# this works regardless of where the script is called from
BASE_DIR = Path(__file__).resolve().parent.parent
SKILLS_TAXONOMY_PATH = BASE_DIR / "data" / "skills_taxonomy.json"


def load_skills_taxonomy(path: str = None) -> dict:
    """
    Load the skills taxonomy JSON file from disk.

    The taxonomy is organized by category (e.g. programming_languages,
    ml_frameworks, devops_and_mlops) and contains ~295 skills total.

    Args:
        path: optional custom path to the taxonomy file

    Returns:
        dictionary mapping category names to lists of skill strings
    """
    taxonomy_path = path or SKILLS_TAXONOMY_PATH

    try:
        with open(taxonomy_path, "r") as f:
            taxonomy = json.load(f)
        logger.info(f"Loaded skills taxonomy from {taxonomy_path}")
        return taxonomy
    except FileNotFoundError:
        logger.error(f"Skills taxonomy not found at {taxonomy_path}")
        raise FileNotFoundError(
            f"Could not find skills_taxonomy.json at {taxonomy_path}. "
            "Make sure the data directory is set up correctly."
        )


def flatten_taxonomy(taxonomy: dict) -> list:
    """
    Flatten the taxonomy dictionary into a single list of skill strings.

    For example:
    {'programming_languages': ['python', 'java'], 'ml_frameworks': ['pytorch']}
    becomes: ['python', 'java', 'pytorch']

    Args:
        taxonomy: the loaded taxonomy dictionary

    Returns:
        flat list of all skill strings
    """
    all_skills = []
    for category, skills in taxonomy.items():
        all_skills.extend(skills)

    # remove any duplicates that might exist across categories
    all_skills = list(set(all_skills))
    logger.info(f"Flattened taxonomy: {len(all_skills)} unique skills")
    return all_skills


def extract_skills(text: str, skill_list: list) -> list:
    """
    Extract skills from text by matching against the skills taxonomy.

    Uses substring matching on cleaned text — checks if each skill phrase
    appears anywhere in the cleaned input text. Multi-word skills like
    'machine learning' and 'natural language processing' are handled
    correctly because we check the full phrase.

    Args:
        text: raw or preprocessed input text
        skill_list: flat list of skill strings from the taxonomy

    Returns:
        sorted list of skills found in the text
    """
    if not text:
        return []

    # clean the text first for consistent matching
    # we do NOT lemmatize here because skill names should match as-is
    cleaned = preprocess_text(text, lemmatize=False)

    found_skills = []
    for skill in skill_list:
        # check if the skill phrase appears in the cleaned text
        # we use word boundary logic to avoid partial matches
        # e.g. 'r' should not match inside 'pytorch' or 'terraform'
        skill_lower = skill.lower()

        # for single-character skills like 'r', use strict word boundary
        if len(skill_lower) <= 2:
            # build a pattern that requires spaces or string boundaries
            import re
            pattern = r"(?<![a-z0-9])" + re.escape(skill_lower) + r"(?![a-z0-9])"
            if re.search(pattern, cleaned):
                found_skills.append(skill)
        else:
            # for longer skills, simple substring match on cleaned text is fine
            if skill_lower in cleaned:
                found_skills.append(skill)

    # remove duplicates and sort for consistent output
    return sorted(list(set(found_skills)))


def get_skill_overlap(resume_skills: list, jd_skills: list) -> tuple:
    """
    Compare skills found in a resume vs a job description.

    Returns two lists:
    - matched: skills present in both resume and JD
    - missing: skills required by JD but not found in resume

    Args:
        resume_skills: list of skills extracted from the resume
        jd_skills: list of skills extracted from the job description

    Returns:
        tuple of (matched_skills, missing_skills) — both sorted lists
    """
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    # matched skills = intersection of both sets
    matched = sorted(resume_set & jd_set)

    # missing skills = what the JD requires that the resume doesn't have
    missing = sorted(jd_set - resume_set)

    logger.info(
        f"Skill overlap — matched: {len(matched)}, missing: {len(missing)}"
    )

    return matched, missing


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """
    Compute TF-IDF cosine similarity between a resume and job description.

    This is the keyword-based component of the hybrid score. It measures
    how much vocabulary the two documents share, weighted by how important
    each term is (TF-IDF weighting).

    We use bigrams (ngram_range=(1,2)) to capture multi-word phrases like
    'machine learning' and 'deep learning' as single units.

    Args:
        resume_text: raw resume text
        jd_text: raw job description text

    Returns:
        cosine similarity score between 0.0 and 1.0
    """
    if not resume_text or not jd_text:
        logger.warning("Empty text provided to TF-IDF similarity — returning 0.0")
        return 0.0

    # clean both texts before vectorizing
    clean_resume = preprocess_text(resume_text, lemmatize=False)
    clean_jd = preprocess_text(jd_text, lemmatize=False)

    try:
        # initialize the TF-IDF vectorizer
        # stop_words='english' removes common words like 'the', 'is', 'at'
        # ngram_range=(1,2) captures both single words and two-word phrases
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1  # include all terms since we only have 2 documents
        )

        # fit and transform both texts at once
        # this ensures both use the same vocabulary
        tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])

        # compute cosine similarity between the two document vectors
        similarity = cosine_similarity(
            tfidf_matrix[0:1],  # resume vector
            tfidf_matrix[1:2]   # job description vector
        )[0][0]

        # convert from numpy float to Python float for JSON serialization
        return float(similarity)

    except Exception as e:
        logger.error(f"TF-IDF similarity computation failed: {e}")
        return 0.0


def run_skill_extraction(resume_text: str, jd_text: str) -> dict:
    """
    Run the full skill extraction pipeline on a resume and job description.

    This is the main entry point for skill extraction — it loads the taxonomy,
    extracts skills from both documents, computes overlap, and returns a
    structured result dictionary ready for the scorer.

    Args:
        resume_text: raw resume text (from PDF or direct input)
        jd_text: raw job description text

    Returns:
        dictionary containing:
        - resume_skills: list of skills found in resume
        - jd_skills: list of skills found in job description
        - matched_skills: skills present in both
        - missing_skills: skills in JD but not in resume
        - tfidf_score: keyword-based similarity score (0.0 to 1.0)
        - skill_match_ratio: fraction of JD skills found in resume
    """
    # load and flatten the taxonomy
    taxonomy = load_skills_taxonomy()
    skill_list = flatten_taxonomy(taxonomy)

    # extract skills from both documents
    resume_skills = extract_skills(resume_text, skill_list)
    jd_skills = extract_skills(jd_text, skill_list)

    # compute overlap between the two skill sets
    matched, missing = get_skill_overlap(resume_skills, jd_skills)

    # compute TF-IDF similarity score
    tfidf_score = compute_tfidf_similarity(resume_text, jd_text)

    # compute what fraction of JD skills the resume covers
    # avoid division by zero if no skills were found in the JD
    skill_match_ratio = (
        len(matched) / len(jd_skills) if len(jd_skills) > 0 else 0.0
    )

    return {
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "matched_skills": matched,
        "missing_skills": missing,
        "tfidf_score": round(tfidf_score, 4),
        "skill_match_ratio": round(skill_match_ratio, 4)
    }
