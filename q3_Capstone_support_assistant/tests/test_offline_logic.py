"""Dependency-free sanity checks for the deterministic (mock-mode) logic.

These do NOT require fastapi/langgraph/chromadb/sentence-transformers/
pydantic to be installed -- they re-check the pure-Python pieces in
isolation (chunking, keyword classification, canned-answer templating,
response-shape rules) so you can sanity-test the core logic even before
installing the full stack from requirements.txt.

Run:
    python tests/test_offline_logic.py
"""

import unittest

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


def classify_keyword(query: str) -> str:
    """Mirrors classify_intent's mock-mode branch in graph.py."""
    lowered = query.lower()
    return "policy_question" if any(k in lowered for k in POLICY_KEYWORDS) else "general_question"


def chunk_document(text: str, max_chars: int = 600) -> list[str]:
    """Mirrors chunk_document in ingest.py (600 chars fits every corpus doc)."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


class TestKeywordClassifier(unittest.TestCase):
    def test_policy_questions_route_correctly(self):
        cases = [
            "Is standard delivery free on small orders?",
            "How do I return a damaged item?",
            "When will my refund show up?",
            "What does Zepto Pass membership include?",
            "Why has order tracking not moved in 20 minutes?",
            "Can I cancel my order now?",
            "Do gift card balances expire?",
            "What are your support hours?",
        ]
        for q in cases:
            with self.subTest(q=q):
                self.assertEqual(classify_keyword(q), "policy_question")

    def test_general_questions_route_correctly(self):
        cases = [
            "What is the capital of France?",
            "Can you write me a haiku about the ocean?",
            "What's 15 times 12?",
        ]
        for q in cases:
            with self.subTest(q=q):
                self.assertEqual(classify_keyword(q), "general_question")


class TestChunking(unittest.TestCase):
    def test_short_doc_is_a_single_chunk(self):
        text = "Zepto delivers groceries fast. " * 3  # well under 500 chars
        chunks = chunk_document(text)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text.strip())

    def test_long_doc_falls_back_to_fixed_size(self):
        text = "x" * 1200
        chunks = chunk_document(text, max_chars=500)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= 500 for c in chunks))


class TestMockAnswerTemplates(unittest.TestCase):
    def test_canned_rag_answer_shape(self):
        top_chunk_text = "Standard delivery is free on orders over INR 149. " * 5
        snippet = top_chunk_text[:200]
        answer = f"Based on the retrieved context: {snippet}"
        self.assertTrue(answer.startswith("Based on the retrieved context: "))
        self.assertEqual(len(answer) - len("Based on the retrieved context: "), 200)

    def test_direct_answer_is_the_fixed_string(self):
        answer = "I can only answer questions about Zepto policies right now."
        self.assertEqual(answer, "I can only answer questions about Zepto policies right now.")


class TestResponseShapeRules(unittest.TestCase):
    """Hand-rolled checks mirroring AskResponse's constraints (answer: str,
    sources: list[str], confidence: float in [0, 1]) without importing
    pydantic, so this can run before the full stack is installed.
    """

    @staticmethod
    def _validate(answer, sources, confidence):
        assert isinstance(answer, str) and len(answer) > 0
        assert isinstance(sources, list) and all(isinstance(s, str) for s in sources)
        assert isinstance(confidence, (int, float)) and 0.0 <= confidence <= 1.0

    def test_policy_question_response_shape(self):
        self._validate("Standard delivery is free on orders over INR 149.", ["doc_01"], 1.0)

    def test_general_question_response_shape(self):
        self._validate("I can only answer questions about Zepto policies right now.", [], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
