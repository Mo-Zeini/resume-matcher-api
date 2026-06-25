"""
preprocess.py
-------------
Handles all text cleaning, normalization, and PDF extraction for the
Resume vs Job Description Matcher API.

This module is the first step in the pipeline — every other module
(skill_extractor, semantic_matcher, scorer) depends on clean text output
from here.
"""

import re
import io
import logging

import pdfplumber
import spacy

# set up a logger for this module so we can track what's happening
logger = logging.getLogger(__name__)

# load the spaCy English model for tokenization and lemmatization
# we use the small model (en_core_web_sm) — fast and sufficient for our task
try:
    nlp = spacy.load("en_core_web_sm")
    logger.info("spaCy model loaded successfully")
except OSError:
    # if the model isn't downloaded yet, give a clear error message
    raise OSError(
        "spaCy model not found. Run: python -m spacy download en_core_web_sm"
    )


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract raw text from a PDF file provided as bytes.

    Uses pdfplumber which handles multi-column layouts and complex PDFs
    better than basic pypdf for resume-style documents.

    Args:
        file_bytes: the raw bytes of the uploaded PDF file

    Returns:
        extracted text as a single string, or empty string if extraction fails
    """
    text = ""
    try:
        # wrap the bytes in a BytesIO object so pdfplumber can read it
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            # loop through every page and extract the text
            for page_number, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    # add a newline between pages to preserve structure
                    text += page_text + "\n"
                else:
                    logger.warning(f"No text found on page {page_number + 1}")

        logger.info(f"PDF extraction complete — {len(text)} characters extracted")

    except Exception as e:
        # log the error but don't crash — return empty string instead
        logger.error(f"PDF extraction failed: {e}")
        text = ""

    return text.strip()


def clean_text(text: str) -> str:
    """
    Clean and normalize raw text for downstream processing.

    Performs the following steps:
    1. Lowercase everything for uniform comparison
    2. Remove URLs (they add noise without semantic value)
    3. Remove email addresses
    4. Keep letters, numbers, spaces, and useful symbols (/, +, #)
    5. Collapse multiple whitespace into single spaces

    Args:
        text: raw input text (from PDF or direct input)

    Returns:
        cleaned, lowercased text string
    """
    if not text or not isinstance(text, str):
        return ""

    # step 1: lowercase everything
    text = text.lower()

    # step 2: remove URLs — they add noise and no semantic value
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # step 3: remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # step 4: remove special characters but keep useful ones
    # we keep: letters, digits, spaces, forward slash (for CI/CD, AWS/GCP),
    # plus sign (for C++), hash (for C#)
    text = re.sub(r"[^a-z0-9\s/+#]", " ", text)

    # step 5: collapse multiple whitespace characters into a single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


def lemmatize_text(text: str) -> str:
    """
    Apply spaCy lemmatization to reduce words to their base form.

    For example: 'designing' -> 'design', 'managed' -> 'manage',
    'pipelines' -> 'pipeline'

    This improves skill matching because 'managing' and 'management'
    will both map to 'manag' and match the same taxonomy entries.

    Args:
        text: cleaned text string (should be run after clean_text)

    Returns:
        lemmatized text string with stopwords removed
    """
    if not text:
        return ""

    # process the text with spaCy
    # we disable the NER and parser components since we only need lemmatization
    doc = nlp(text, disable=["ner", "parser"])

    # keep only tokens that are:
    # - not stopwords (removes 'the', 'is', 'at', etc.)
    # - not punctuation
    # - at least 2 characters long (removes noise like single letters)
    lemmatized_tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and len(token.lemma_) > 1
    ]

    return " ".join(lemmatized_tokens)


def preprocess_text(text: str, lemmatize: bool = False) -> str:
    """
    Full preprocessing pipeline for a single text input.

    Combines cleaning and optional lemmatization into one call.
    This is the main function that other modules should call.

    Args:
        text: raw input text
        lemmatize: whether to apply lemmatization (default False)
                   use True for skill extraction, False for semantic matching
                   (sentence transformers work better on natural language)

    Returns:
        fully preprocessed text string
    """
    if not text:
        return ""

    # step 1: clean the text
    cleaned = clean_text(text)

    # step 2: optionally apply lemmatization
    if lemmatize:
        cleaned = lemmatize_text(cleaned)

    return cleaned


def preprocess_pdf(file_bytes: bytes, lemmatize: bool = False) -> str:
    """
    Full preprocessing pipeline for a PDF file input.

    Combines PDF extraction and text preprocessing into one call.
    This is what the API endpoint calls when a PDF is uploaded.

    Args:
        file_bytes: raw bytes of the uploaded PDF
        lemmatize: whether to apply lemmatization (default False)

    Returns:
        fully preprocessed text string extracted from the PDF
    """
    # step 1: extract text from the PDF
    raw_text = extract_text_from_pdf(file_bytes)

    if not raw_text:
        logger.warning("PDF extraction returned empty text")
        return ""

    # step 2: run the text through the standard preprocessing pipeline
    return preprocess_text(raw_text, lemmatize=lemmatize)


def get_text_stats(text: str) -> dict:
    """
    Return basic statistics about a text input.

    Used for logging and debugging — helps identify if a document
    is too short to produce meaningful similarity scores.

    Args:
        text: any text string

    Returns:
        dictionary with char_count, word_count, and is_sufficient flag
    """
    char_count = len(text)
    word_count = len(text.split())

    # flag documents that are too short for reliable matching
    # based on EDA findings — below 50 words produces unreliable scores
    is_sufficient = word_count >= 50

    return {
        "char_count": char_count,
        "word_count": word_count,
        "is_sufficient": is_sufficient
    }
