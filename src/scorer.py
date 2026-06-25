"""
scorer.py
---------
Combines the TF-IDF keyword score and the semantic similarity score
into a single hybrid score, then maps it to a human-readable fit category.

This is the final step before the API response is assembled. It takes
the outputs from skill_extractor.py and semantic_matcher.py and produces
a clean, structured result that the FastAPI app can return directly.

Hybrid scoring formula:
    hybrid_score = (TFIDF_WEIGHT * tfidf_score) + (SEMANTIC_WEIGHT * semantic_score)

Weights validated during EDA:
    - TF-IDF:  40% — good for explicit skill keyword matching
    - Semantic: 60% — better at capturing overall contextual fit

Fit category thresholds (derived from EDA findings):
    - Strong Match:  hybrid_score >= 0.70
    - Partial Match: 0.45 <= hybrid_score < 0.70
    - Weak Match:    hybrid_score < 0.45
"""

import logging

# set up logging for this module
logger = logging.getLogger(__name__)

# --- hybrid scoring weights ---
# these were validated during EDA in notebooks/exploration.ipynb
# semantic carries more weight because it captures meaning beyond keywords
TFIDF_WEIGHT = 0.40
SEMANTIC_WEIGHT = 0.60

# --- fit category thresholds ---
# derived from EDA results on realistic resume/JD pairs
STRONG_MATCH_THRESHOLD = 0.70
PARTIAL_MATCH_THRESHOLD = 0.45

# --- fit category labels ---
STRONG_MATCH = "Strong Match"
PARTIAL_MATCH = "Partial Match"
WEAK_MATCH = "Weak Match"


def compute_hybrid_score(tfidf_score: float, semantic_score: float) -> float:
    """
    Combine TF-IDF and semantic scores into a single hybrid score.

    The weighted combination captures both keyword-level skill matching
    (TF-IDF) and deeper semantic understanding (Sentence Transformers).

    Args:
        tfidf_score: keyword similarity score from skill_extractor (0.0-1.0)
        semantic_score: semantic similarity score from semantic_matcher (0.0-1.0)

    Returns:
        hybrid score between 0.0 and 1.0
    """
    # validate inputs are in expected range
    tfidf_score = max(0.0, min(1.0, float(tfidf_score)))
    semantic_score = max(0.0, min(1.0, float(semantic_score)))

    # compute the weighted combination
    hybrid = (TFIDF_WEIGHT * tfidf_score) + (SEMANTIC_WEIGHT * semantic_score)

    logger.info(
        f"Hybrid score computed — TF-IDF: {tfidf_score:.4f}, "
        f"Semantic: {semantic_score:.4f}, Hybrid: {hybrid:.4f}"
    )

    return round(hybrid, 4)


def get_fit_category(hybrid_score: float) -> str:
    """
    Map a hybrid score to a human-readable fit category.

    Thresholds were determined during EDA by observing score distributions
    across strong, partial, and weak match resume/JD pairs.

    Args:
        hybrid_score: combined score from compute_hybrid_score (0.0-1.0)

    Returns:
        one of: 'Strong Match', 'Partial Match', 'Weak Match'
    """
    if hybrid_score >= STRONG_MATCH_THRESHOLD:
        return STRONG_MATCH
    elif hybrid_score >= PARTIAL_MATCH_THRESHOLD:
        return PARTIAL_MATCH
    else:
        return WEAK_MATCH


def generate_recommendation(
    fit_category: str,
    matched_skills: list,
    missing_skills: list,
    skill_match_ratio: float
) -> str:
    """
    Generate a short, actionable recommendation based on the match results.

    This adds practical value to the API response — instead of just a score,
    the user gets a concrete suggestion about what to do next.

    Args:
        fit_category: one of the three fit category strings
        matched_skills: list of skills found in both resume and JD
        missing_skills: list of skills in JD but not in resume
        skill_match_ratio: fraction of JD skills covered by the resume

    Returns:
        recommendation string
    """
    # how many skills are missing
    missing_count = len(missing_skills)
    matched_count = len(matched_skills)

    if fit_category == STRONG_MATCH:
        if missing_count == 0:
            return (
                "Excellent fit. The resume covers all required skills and "
                "aligns strongly with the job description. Apply with confidence."
            )
        elif missing_count <= 3:
            missing_str = ", ".join(missing_skills[:3])
            return (
                f"Strong overall fit. Consider highlighting or acquiring: "
                f"{missing_str}. These are the only notable gaps."
            )
        else:
            return (
                f"Strong semantic fit with {matched_count} matched skills. "
                f"The resume could be stronger by addressing: "
                f"{', '.join(missing_skills[:4])}."
            )

    elif fit_category == PARTIAL_MATCH:
        if missing_count <= 5:
            missing_str = ", ".join(missing_skills[:5])
            return (
                f"Partial fit — the profile covers some requirements but "
                f"has gaps in: {missing_str}. Consider tailoring the resume "
                f"or upskilling in these areas before applying."
            )
        else:
            return (
                f"Partial fit with {matched_count} matched skills. "
                f"There are {missing_count} skill gaps compared to this role. "
                f"Focus on acquiring: {', '.join(missing_skills[:4])}."
            )

    else:  # WEAK_MATCH
        if missing_count > 0:
            missing_str = ", ".join(missing_skills[:4])
            return (
                f"Low match — the profile does not align well with this role. "
                f"Key missing areas include: {missing_str}. "
                f"This role may require significant upskilling or a different "
                f"career direction."
            )
        else:
            return (
                "Low overall semantic fit. The general content and context of "
                "the resume does not align well with this job description, "
                "even if some keywords overlap."
            )


def score_match(skill_results: dict, semantic_results: dict) -> dict:
    """
    Produce the final scored result combining all pipeline outputs.

    This is the main entry point — it takes the outputs from both
    skill_extractor.run_skill_extraction() and
    semantic_matcher.run_semantic_matching() and assembles the complete
    API response payload.

    Args:
        skill_results: output dictionary from run_skill_extraction()
        semantic_results: output dictionary from run_semantic_matching()

    Returns:
        complete result dictionary ready to be returned by the API endpoint
    """
    # extract the individual scores from the upstream modules
    tfidf_score = skill_results.get("tfidf_score", 0.0)
    semantic_score = semantic_results.get("semantic_score", 0.0)

    # compute the hybrid score
    hybrid_score = compute_hybrid_score(tfidf_score, semantic_score)

    # determine the fit category
    fit_category = get_fit_category(hybrid_score)

    # extract skill lists for the recommendation
    matched_skills = skill_results.get("matched_skills", [])
    missing_skills = skill_results.get("missing_skills", [])
    skill_match_ratio = skill_results.get("skill_match_ratio", 0.0)

    # generate the recommendation
    recommendation = generate_recommendation(
        fit_category, matched_skills, missing_skills, skill_match_ratio
    )

    # assemble the complete response
    result = {
        # --- primary scores ---
        "hybrid_score": hybrid_score,
        "tfidf_score": tfidf_score,
        "semantic_score": semantic_score,

        # --- fit assessment ---
        "fit_category": fit_category,
        "recommendation": recommendation,

        # --- skill breakdown ---
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "skill_match_ratio": skill_match_ratio,
        "resume_skills_count": len(skill_results.get("resume_skills", [])),
        "jd_skills_count": len(skill_results.get("jd_skills", [])),

        # --- section-level detail ---
        "section_scores": semantic_results.get("section_scores", {}),

        # --- metadata ---
        "embedding_model": semantic_results.get("embedding_model", "unknown"),
        "scoring_weights": {
            "tfidf_weight": TFIDF_WEIGHT,
            "semantic_weight": SEMANTIC_WEIGHT
        },
        "thresholds": {
            "strong_match": STRONG_MATCH_THRESHOLD,
            "partial_match": PARTIAL_MATCH_THRESHOLD
        }
    }

    logger.info(
        f"Scoring complete — hybrid: {hybrid_score}, "
        f"category: {fit_category}, "
        f"matched skills: {len(matched_skills)}, "
        f"missing skills: {len(missing_skills)}"
    )

    return result
