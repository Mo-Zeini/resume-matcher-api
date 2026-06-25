# ============================================================
# Dockerfile — Resume vs Job Description Matcher API
# ============================================================
# Uses a slim Python 3.10 base image to keep the container
# small while still having everything we need to run the API.
#
# Build:  docker build -t resume-matcher-api .
# Run:    docker run -p 8000:8000 resume-matcher-api
# ============================================================

# --- base image ---
# python:3.10-slim is a minimal Debian-based image with Python 3.10
# we use slim instead of full to reduce image size significantly
FROM python:3.10-slim

# --- metadata ---
LABEL maintainer="Applied AI Student — IU International University"
LABEL description="Resume vs Job Description Matcher API"
LABEL version="1.0.0"

# --- environment variables ---
# prevent Python from writing .pyc files to disk (keeps container clean)
ENV PYTHONDONTWRITEBYTECODE=1

# prevent Python from buffering stdout/stderr (logs appear immediately)
ENV PYTHONUNBUFFERED=1

# set the working directory inside the container
# all subsequent commands run from this directory
WORKDIR /app

# --- system dependencies ---
# install only what pdfplumber and spaCy need to run
# we clean up apt cache immediately to keep the image small
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# --- Python dependencies ---
# copy requirements first so Docker can cache this layer
# if requirements.txt doesn't change, Docker skips reinstalling
COPY requirements.txt .

# install all Python dependencies
# --no-cache-dir keeps the image smaller by not caching pip downloads
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --- download spaCy language model ---
# done during build so the container is ready to serve immediately
# without needing to download anything at runtime
RUN python -m spacy download en_core_web_sm

# --- download Sentence Transformer model ---
# pre-download the model during build so the first API request
# doesn't have to wait for a ~90MB download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# --- copy application code ---
# copy the rest of the project into the container
# we do this after installing dependencies to maximize layer caching
COPY src/ ./src/
COPY app/ ./app/
COPY data/ ./data/

# --- expose port ---
# tell Docker that the container listens on port 8000
# this is the port uvicorn will serve on
EXPOSE 8000

# --- startup command ---
# run the FastAPI app with uvicorn
# --host 0.0.0.0 makes the server accessible from outside the container
# --port 8000 matches the EXPOSE instruction above
# --workers 1 keeps memory usage low — sufficient for this use case
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
