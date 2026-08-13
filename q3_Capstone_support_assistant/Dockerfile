FROM python:3.11-slim

WORKDIR /app

# build-essential: chromadb's hnswlib dependency sometimes needs to compile
# from source depending on platform; curl: used by the HEALTHCHECK below.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-build the ChromaDB index at image build time (this downloads the
# all-MiniLM-L6-v2 model once) so the container is ready to serve
# immediately on `docker run`, with no first-request indexing latency.
RUN python ingest.py

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
