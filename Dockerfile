FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/nguyentatmanh/ResearchDesk" \
      org.opencontainers.image.title="ResearchDesk" \
      org.opencontainers.image.description="Evidence-first Multi-Agent Scientific RAG with NLI fact-checking and PDF visual citation anchoring"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONPATH=/app/src:/app \
    DATA_DIR=/app/src/data \
    WORKSPACE_DB_PATH=/app/src/data/workspace.db \
    INDEX_DIR=/app/src/data/index \
    CORPUS_PATH=/app/src/data/corpus.jsonl \
    UPLOAD_DIR=/app/src/uploads \
    ARTIFACTS_DIR=/app/src/artifacts

WORKDIR /app

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends \
       tesseract-ocr \
       tesseract-ocr-eng \
       tesseract-ocr-vie \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY modal_deploy/model_registry.json /app/modal_deploy/model_registry.json

RUN mkdir -p /app/src/data/index /app/src/uploads /app/src/artifacts

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
