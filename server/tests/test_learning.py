from datetime import datetime, timezone
from pathlib import Path
import sys

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from learning import apply_recency_rerank, select_superseded_ids, select_unlearn_ids


class FakeLLM:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc

    def generate_response(self, messages):
        if self.exc is not None:
            raise self.exc
        return self.response


def test_recency_rerank_prioritizes_newer_learning_over_older_slightly_higher_semantic():
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    hits = [
        {"id": "old", "memory": "mini pc is 192.168.1.20", "score": 0.75, "updated_at": "2026-09-16T12:00:00+00:00"},
        {"id": "new", "memory": "mini pc is 192.168.0.10", "score": 0.71, "updated_at": "2026-12-16T10:00:00+00:00"},
        {"id": "irrelevant", "memory": "unrelated note", "score": 0.20, "updated_at": "2026-12-16T11:00:00+00:00"},
    ]

    ranked = apply_recency_rerank(hits, now=now, recency_weight=0.20, half_life_days=30.0, top_k=2)

    assert [item["id"] for item in ranked] == ["new", "old"]
    assert ranked[0]["semantic_score"] == 0.71
    assert ranked[0]["score"] > ranked[1]["score"]


def test_select_superseded_ids_validates_against_candidates_and_falls_back_safely():
    candidates = [
        {"id": "m-old", "memory": "mini pc is 192.168.1.20", "score": 0.82},
        {"id": "m-keep", "memory": "SMB share is Storage", "score": 0.72},
    ]

    llm = FakeLLM('{"supersede_ids": ["m-old", "hallucinated-id"]}')
    assert select_superseded_ids(llm, "mini pc is 192.168.0.10", candidates) == ["m-old"]

    failing = FakeLLM(exc=RuntimeError("llm timeout"))
    assert select_superseded_ids(failing, "mini pc is 192.168.0.10", candidates, fallback_threshold=0.80) == ["m-old"]


def test_select_unlearn_ids_returns_only_confirmed_candidates_and_empty_on_error():
    candidates = [
        {"id": "m-wrong", "memory": "mini pc is 192.168.1.20", "score": 0.85},
        {"id": "m-right", "memory": "mini pc is 192.168.0.10", "score": 0.81},
    ]

    llm = FakeLLM('```json\n{"unlearn_ids": ["m-wrong"]}\n```')
    assert select_unlearn_ids(llm, "mini pc is 192.168.1.20", candidates) == ["m-wrong"]

    failing = FakeLLM(exc=RuntimeError("llm down"))
    assert select_unlearn_ids(failing, "mini pc is 192.168.1.20", candidates) == []
