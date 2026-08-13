"""FastAPI wrapper exposing the Support Assistant LangGraph pipeline.

Run locally:
    uvicorn main:app --reload --port 7860

Then, e.g.:
    curl -X POST http://localhost:7860/ask \\
         -H "Content-Type: application/json" \\
         -d '{"query": "Is standard delivery free on small orders?"}'
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from graph import run_query
from ingest import get_collection
from schemas import AskRequest, AskResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build (or open) the ChromaDB index once at startup so the first
    # real request isn't the one paying the indexing cost.
    get_collection()
    yield


app = FastAPI(
    title="Zepto Support Assistant",
    description="RAG-backed support assistant over Zepto's policy corpus.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        return run_query(request.query)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(exc)) from exc
