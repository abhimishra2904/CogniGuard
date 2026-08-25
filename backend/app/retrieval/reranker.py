from typing import Any, Dict, List
from sentence_transformers import CrossEncoder
from app.config import settings


class CrossEncoderReranker:
    _instance = None

    def __init__(self, model_name: str = settings.RERANKER_MODEL):
        self.model = CrossEncoder(model_name)

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        # Prepare sentence pairs: (query, passage)
        pairs = [[query, c["content"]] for c in candidates]
        scores = self.model.predict(pairs)

        # Attach rerank score
        for i, item in enumerate(candidates):
            item["rerank_score"] = float(scores[i])

        # Sort descending by cross-encoder score
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]