"""Pydantic request/response schemas for the Support Assistant API.

`AskResponse` is the single structured-output contract enforced on the
final answer — whether it was produced deterministically (MOCK_LLM
unset/1, the graded baseline) or by a real LLM (MOCK_LLM=0, the
optional extension).
"""

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    query: str = Field(..., min_length=1, description="The customer's question.")


class AskResponse(BaseModel):
    """The enforced JSON output schema for every /ask response.

    - answer: the natural-language answer returned to the customer.
    - sources: document IDs (e.g. ["doc_01"]) the answer was grounded in.
      Empty for general_question answers, since those are not retrieval-grounded.
    - confidence: a 0-1 float. Fixed/deterministic in mock mode; would
      reflect real model/retrieval confidence in the optional real-LLM path.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
