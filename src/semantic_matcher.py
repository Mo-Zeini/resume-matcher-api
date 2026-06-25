"""
semantic_matcher.py
-------------------
Handles semantic similarity computation between resume and job description
using Sentence Transformers (all-MiniLM-L6-v2).

This is the semantic component of the hybrid approach. Unlike TF-IDF which
only looks at keyword overlap, this module understands meaning — so
'machine learning engineer' and 'ML developer' will score as similar
even though the exact words differ.

The model is loaded once at module level and reused for all requests,
which is important for API performance — loading the model takes ~1 second
and we don't want to repeat that on every request.
"""

import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from preprocess import preprocess_text

# set up logging for this module
logger = logging.getLogger(__name__)

# the model name we validated in the EDA notebook
# all-MiniLM-L6-v2 is fast (~80MB), runs on CPU, and performs well
# for semantic similarity tasks — ideal for this use case
MODEL_NAME = "all-MiniLM-L6-v2"

# load the model once at module startup
# this avoids reloading it on every API request which would be very slow
# the model is cached by sentence_transformers after the first download
logger.info(f"Loading Sentence Transformer model: {MODEL_NAME}")
try:
    _model = SentenceTransformer(MODEL_NAME)
    logger.info("Sentence Transformer model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load Sentence Transformer model: {e}")
    raise RuntimeError(
        f"Could not load model '{MODEL_NAME}'. "
        "Make sure sentence-transformers is installed: "
        "pip install sentence-transformers"
    )


def get_embedding(text: str) -> np.ndarray:
    """
    Convert a text string into a dense vector embedding.

    The embedding is a 384-dimensional vector that captures the semantic
    meaning of the text. Similar texts will produce vectors that point
    in similar directions in this high-dimensional space.

    We do NOT lemmatize before encoding — Sentence Transformers are
    pretrained on natural language and work better with full sentences
    than with lemmatized token sequences.

    Args:
        text: raw or lightly cleaned text string

    Returns:
        numpy array of shape (384,) representing the text embedding
    """
    if not text:
        logger.warning("Empty text provided to get_embedding — returning zero vector")
        return np.zeros(384)

    # light cleaning only — preserve natural language structure
    # sentence transformers need context words to understand meaning
    cleaned = preprocess_text(text, lemmatize=False)

    # encode the text into an embedding vector
    # the model handles tokenization and attention internally
    embedding = _model.encode(cleaned)

    return embedding


def compute_semantic_similarity(resume_text: str, jd_text: str) -> float:
    """
    Compute semantic similarity between a resume and job description.

    Uses cosine similarity between the two embedding vectors. Cosine
    similarity measures the angle between two vectors — a score of 1.0
    means identical direction (very similar meaning), 0.0 means
    completely unrelated.

    Args:
        resume_text: raw resume text
        jd_text: raw job description text

    Returns:
        cosine similarity score between 0.0 and 1.0
    """
    if not resume_text or not jd_text:
        logger.warning("Empty text in semantic similarity — returning 0.0")
        return 0.0

    try:
        # get embeddings for both documents
        resume_embedding = get_embedding(resume_text)
        jd_embedding = get_embedding(jd_text)

        # reshape to 2D arrays as required by sklearn's cosine_similarity
        resume_vec = resume_embedding.reshape(1, -1)
        jd_vec = jd_embedding.reshape(1, -1)

        # compute cosine similarity between the two vectors
        similarity = cosine_similarity(resume_vec, jd_vec)[0][0]

        # convert numpy float to Python float for JSON serialization
        return float(similarity)

    except Exception as e:
        logger.error(f"Semantic similarity computation failed: {e}")
        return 0.0


def get_section_similarities(resume_text: str, jd_text: str) -> dict:
    """
    Compute similarity scores for specific sections of the resume vs JD.

    Instead of comparing full documents, this splits the resume into
    logical sections (summary, skills, experience) and compares each
    against the full JD. This gives a more nuanced picture of where
    the candidate is strong and where they are weak.

    Args:
        resume_text: raw resume text
        jd_text: raw job description text

    Returns:
        dictionary with similarity scores per section
    """
    # define keywords that signal the start of each resume section
    section_markers = {
        "summary": ["summary", "objective", "profile", "about"],
        "skills": ["skills", "technical skills", "competencies", "expertise"],
        "experience": ["experience", "employment", "work history", "professional"]
    }

    # split the resume into lines for section detection
    lines = resume_text.lower().split("\n")
    sections = {"summary": [], "skills": [], "experience": [], "other": []}
    current_section = "other"

    for line in lines:
        # check if this line signals the start of a new section
        matched_section = None
        for section, markers in section_markers.items():
            if any(marker in line for marker in markers):
                matched_section = section
                break

        if matched_section:
            current_section = matched_section
        else:
            sections[current_section].append(line)

    # compute similarity for each section that has content
    section_scores = {}
    for section, section_lines in sections.items():
        section_text = " ".join(section_lines).strip()
        if len(section_text.split()) >= 10:
            # only score sections with enough content to be meaningful
            score = compute_semantic_similarity(section_text, jd_text)
            section_scores[section] = round(score, 4)

    return section_scores


def run_semantic_matching(resume_text: str, jd_text: str) -> dict:
    """
    Run the full semantic matching pipeline on a resume and job description.

    This is the main entry point for semantic matching — it computes the
    overall semantic similarity and per-section breakdown, then returns
    a structured result dictionary ready for the scorer.

    Args:
        resume_text: raw resume text (from PDF or direct input)
        jd_text: raw job description text

    Returns:
        dictionary containing:
        - semantic_score: overall cosine similarity (0.0 to 1.0)
        - section_scores: similarity scores per resume section
        - resume_embedding_dim: embedding dimensions (for documentation)
    """
    # compute the overall semantic similarity score
    semantic_score = compute_semantic_similarity(resume_text, jd_text)

    # compute per-section similarity for richer output
    section_scores = get_section_similarities(resume_text, jd_text)

    logger.info(f"Semantic matching complete — overall score: {semantic_score:.4f}")

    return {
        "semantic_score": round(semantic_score, 4),
        "section_scores": section_scores,
        "embedding_model": MODEL_NAME
    }
