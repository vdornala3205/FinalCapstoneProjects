"""LangGraph StateGraph for the Support Assistant.

classify_intent --(conditional edge)--> retrieve_and_answer | direct_answer

Every node's generation step branches on the MOCK_LLM env var:
  - unset or "1" (default -- the graded baseline): fully deterministic,
    rule-based logic, zero LLM calls.
  - "0" (optional, ungraded extension): calls a real LLM (Groq).

Retrieval itself (embedding the query + querying ChromaDB) always runs
for real in both modes -- it needs no API key and no network call.
"""

import os
from typing import TypedDict

from langgraph.graph import END, StateGraph

from ingest import get_collection, get_embedding_model
from prompts import DIRECT_ANSWER_PROMPT_TEMPLATE, RAG_ANSWER_PROMPT_TEMPLATE
from schemas import AskResponse

POLICY_KEYWORDS = [
    "delivery",
    "return",
    "refund",
    "membership",
    "tracking",
    "cancel",
    "gift card",
    "support hours",
]

TOP_K = 3
SNIPPET_CHARS = 200


def _mock_llm_enabled() -> bool:
    """MOCK_LLM unset or '1' -> True (graded baseline). Only '0' disables it."""
    return os.getenv("MOCK_LLM", "1") != "0"


class GraphState(TypedDict, total=False):
    query: str
    intent: str
    retrieved: list[dict]
    answer: str
    sources: list[str]
    confidence: float
    error: str

def classify_intent(state: GraphState) -> GraphState:
    query = state["query"]

    if _mock_llm_enabled():
        lowered = query.lower()
        intent = "policy_question" if any(k in lowered for k in POLICY_KEYWORDS) else "general_question"
    else:
        intent = _classify_intent_llm(query)

    return {**state, "intent": intent}


def route_intent(state: GraphState) -> str:
    return "retrieve_and_answer" if state["intent"] == "policy_question" else "direct_answer"

def retrieve_and_answer(state: GraphState) -> GraphState:
    query = state["query"]

    # Retrieval always runs for real, in both modes -- embeddings and
    # ChromaDB need no API key and no network call.
    model = get_embedding_model()
    collection = get_collection()
    query_embedding = model.encode([query], convert_to_numpy=True).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=TOP_K)

    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    retrieved = [
        {"chunk_id": ids[i], "text": docs[i], "doc_id": metas[i]["doc_id"]} for i in range(len(ids))
    ]
    # all retrieved chunks' doc ids, de-duplicated, in retrieval-rank order
    sources = list(dict.fromkeys(c["doc_id"] for c in retrieved))

    if _mock_llm_enabled():
        top_chunk_snippet = retrieved[0]["text"][:SNIPPET_CHARS]
        answer = f"Based on the retrieved context: {top_chunk_snippet}"
        return {**state, "retrieved": retrieved, "answer": answer, "sources": sources, "confidence": 1.0}

    # optional MOCK_LLM=0 extension
    validated, error = _generate_grounded_answer_llm(query, retrieved)
    if validated is None:
        return {
            **state,
            "retrieved": retrieved,
            "answer": f"[ERROR] LLM failed to produce a schema-valid answer after retries: {error}",
            "sources": sources,
            "confidence": 0.0,
            "error": error or "validation_failed",
        }
    return {
        **state,
        "retrieved": retrieved,
        "answer": validated.answer,
        "sources": validated.sources or sources,
        "confidence": validated.confidence,
    }


def direct_answer(state: GraphState) -> GraphState:
    if _mock_llm_enabled():
        return {
            **state,
            "retrieved": [],
            "answer": "I can only answer questions about Zepto policies right now.",
            "sources": [],
            "confidence": 1.0,
        }

    validated, error = _generate_direct_answer_llm(state["query"])
    if validated is None:
        return {
            **state,
            "retrieved": [],
            "answer": f"[ERROR] LLM failed to produce a schema-valid answer after retries: {error}",
            "sources": [],
            "confidence": 0.0,
            "error": error or "validation_failed",
        }
    return {**state, "retrieved": [], "answer": validated.answer, "sources": [], "confidence": validated.confidence}

def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("retrieve_and_answer", retrieve_and_answer)
    graph.add_node("direct_answer", direct_answer)

    graph.set_entry_point("classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_intent,
        {"retrieve_and_answer": "retrieve_and_answer", "direct_answer": "direct_answer"},
    )
    graph.add_edge("retrieve_and_answer", END)
    graph.add_edge("direct_answer", END)
    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_query(query: str) -> AskResponse:
    final_state = get_graph().invoke({"query": query})
    return AskResponse(
        answer=final_state["answer"],
        sources=final_state.get("sources", []),
        confidence=final_state["confidence"],
    )



GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")


def _get_groq_client():
    from groq import Groq  # imported lazily so the graded baseline never needs this package

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("MOCK_LLM=0 requires GROQ_API_KEY to be set.")
    return Groq(api_key=api_key)


def _classify_intent_llm(query: str) -> str:
    client = _get_groq_client()
    system = (
        "Classify the user's message as exactly one word: policy_question or "
        "general_question. policy_question means it's about Zepto's delivery, "
        "returns, refunds, membership, order tracking, cancellation, damaged or "
        "missing items, gift cards, or support hours. Reply with only that one word."
    )
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": query}],
    )
    label = resp.choices[0].message.content.strip().lower()
    return "policy_question" if "policy" in label else "general_question"


def _call_llm_for_schema(prompt: str, max_retries: int = 2):
    """Calls Groq, parses JSON, validates against AskResponse. On failure,
    retries up to `max_retries` additional times with a corrective
    instruction appended, then gives up.

    Returns (AskResponse | None, error_str | None).
    """
    import json

    from pydantic import ValidationError

    client = _get_groq_client()
    messages = [{"role": "user", "content": prompt}]
    last_error = None

    for _attempt in range(max_retries + 1):
        resp = client.chat.completions.create(model=GROQ_MODEL, temperature=0, messages=messages)
        raw = resp.choices[0].message.content.strip()
        try:
            data = json.loads(raw)
            return AskResponse(**data), None
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "That was not valid JSON matching the required schema. "
                        'Respond again with ONLY this JSON shape and nothing else: '
                        '{"answer": "<string>", "sources": ["<id>", ...], "confidence": <float 0-1>}. '
                        f"Validation error: {last_error}"
                    ),
                }
            )

    return None, last_error


def _generate_grounded_answer_llm(query: str, retrieved: list[dict]):
    context = "\n".join(f'[{c["doc_id"]}] "{c["text"]}"' for c in retrieved)
    prompt = RAG_ANSWER_PROMPT_TEMPLATE.format(context=context, query=query)
    return _call_llm_for_schema(prompt)


def _generate_direct_answer_llm(query: str):
    prompt = DIRECT_ANSWER_PROMPT_TEMPLATE.format(query=query)
    return _call_llm_for_schema(prompt)
