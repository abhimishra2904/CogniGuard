import hashlib
import json
from typing import Any, Dict, List, Optional
import numpy as np
import redis.asyncio as redis
from app.config import settings
from app.ingestion.embedder import Embedder


class TwoTierCache:
    def __init__(self):
        self.redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)
        self.embedder = Embedder.get_instance()
        self.exact_ttl = 86400  # 24 hours
        self.semantic_ttl = 43200  # 12 hours

    @staticmethod
    def _compute_md5(query: str) -> str:
        return hashlib.md5(query.strip().lower().encode("utf-8")).hexdigest()

    async def get_exact(self, query: str) -> Optional[Dict[str, Any]]:
        key = f"cache:exact:{self._compute_md5(query)}"
        data = await self.redis_client.get(key)
        if data:
            payload = json.loads(data)
            payload["cache_hit"] = "EXACT_HIT"
            return payload
        return None

    async def set_exact(self, query: str, response_payload: Dict[str, Any]):
        key = f"cache:exact:{self._compute_md5(query)}"
        await self.redis_client.set(key, json.dumps(response_payload), ex=self.exact_ttl)

    async def get_semantic(
        self, query: str, threshold: float = settings.SEMANTIC_CACHE_THRESHOLD
    ) -> Optional[Dict[str, Any]]:
        query_emb = np.array(self.embedder.embed_query(query), dtype=np.float32)
        keys = await self.redis_client.keys("cache:semantic:*")

        best_score = -1.0
        best_payload = None

        for key in keys:
            raw_entry = await self.redis_client.get(key)
            if not raw_entry:
                continue
            entry = json.loads(raw_entry)
            cached_emb = np.array(entry["embedding"], dtype=np.float32)

            similarity = float(
                np.dot(query_emb, cached_emb)
                / (np.linalg.norm(query_emb) * np.linalg.norm(cached_emb) + 1e-9)
            )

            if similarity > best_score:
                best_score = similarity
                best_payload = entry["payload"]

        if best_score >= threshold and best_payload is not None:
            best_payload["cache_hit"] = "SEMANTIC_HIT"
            best_payload["semantic_similarity"] = round(best_score, 4)
            return best_payload

        return None

    async def set_semantic(self, query: str, response_payload: Dict[str, Any]):
        query_emb = self.embedder.embed_query(query)
        cache_id = self._compute_md5(query)
        key = f"cache:semantic:{cache_id}"
        entry = {
            "query": query,
            "embedding": query_emb,
            "payload": response_payload,
        }
        await self.redis_client.set(key, json.dumps(entry), ex=self.semantic_ttl)