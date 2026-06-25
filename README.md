# Resume vs Job Description Matcher API

An NLP-powered REST API that matches resumes against job descriptions using a hybrid **TF-IDF + Sentence Transformers** approach. Returns a match score, fit category, matched skills, missing skills, and an actionable recommendation.

## How It Works

The system combines two complementary NLP techniques:

- **TF-IDF (40%)** — extracts and compares explicit skill keywords from a curated taxonomy of 295 skills across 16 categories
- **Sentence Transformers (60%)** — uses the `all-MiniLM-L6-v2` model to compute semantic similarity between the full resume and job description, capturing meaning beyond exact keyword matches

The two scores are combined into a **hybrid score** that maps to one of three fit categories:

| Score | Category |
|-------|----------|
| ≥ 0.70 | Strong Match |
| 0.45 – 0.69 | Partial Match |
| < 0.45 | Weak Match |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status and uptime |
| GET | `/metrics` | Request counts and response times |
| POST | `/match` | Match resume vs JD using raw text |
| POST | `/match-pdf` | Match PDF resume vs JD text |
| POST | `/extract-skills` | Extract skills from any text |

## Sample Response

```json
{
  "hybrid_score": 0.5247,
  "tfidf_score": 0.2464,
  "semantic_score": 0.7102,
  "fit_category": "Partial Match",
  "recommendation": "Partial fit — consider addressing gaps in: communication, containerization, ner.",
  "matched_skills": ["aws", "docker", "machine learning", "python", "sql"],
  "missing_skills": ["communication", "containerization", "ner"],
  "skill_match_ratio": 0.8235
}
```

## Project Structure

```
resume-matcher-api/
├── app/
│   └── main.py              # FastAPI application and endpoints
├── src/
│   ├── preprocess.py        # Text cleaning and PDF extraction
│   ├── skill_extractor.py   # TF-IDF skill extraction
│   ├── semantic_matcher.py  # Sentence Transformer similarity
│   └── scorer.py            # Hybrid scoring and fit categorization
├── data/
│   ├── skills_taxonomy.json # 295 skills across 16 categories
│   └── sample_pairs/        # Sample resume/JD pairs for testing
├── notebooks/
│   └── exploration.ipynb    # EDA and approach validation
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Running Locally

### With Python (conda)

```bash
conda create -n resume-matcher python=3.10 -y
conda activate resume-matcher
pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn app.main:app --reload --port 8000
```

### With Docker

```bash
docker build -t resume-matcher-api .
docker run -p 8000:8000 resume-matcher-api
```

Then open: http://localhost:8000/docs

## Tech Stack

- **FastAPI** — REST API framework
- **Sentence Transformers** — semantic similarity (`all-MiniLM-L6-v2`)
- **scikit-learn** — TF-IDF vectorization
- **spaCy** — text preprocessing and lemmatization
- **pdfplumber** — PDF text extraction
- **Docker** — containerization
- **Render** — cloud deployment

## Course

IU International University of Applied Sciences
CSEBDSMTP01-01 — Project: From Model to Production Environment
