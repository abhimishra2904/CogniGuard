from typing import Any, Dict, List


class RankFusion:
    @staticmethod
    def reciprocal_rank_fusion(
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        k: int = 60,
        top_n: int = 20,
    ) -> List[Dict[str, Any]]:
        fused_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        # 1. Score dense rankings
        for rank, item in enumerate(dense_results):
            cid = item["chunk_id"]
            if cid not in chunk_map:
                chunk_map[cid] = {**item, "dense_rank": rank + 1, "sparse_rank": None, "sparse_score": 0.0}
            else:
                chunk_map[cid]["dense_rank"] = rank + 1
                chunk_map[cid]["dense_score"] = item.get("dense_score", 0.0)

            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + (rank + 1)))

        # 2. Score sparse rankings
        for rank, item in enumerate(sparse_results):
            cid = item["chunk_id"]
            if cid not in chunk_map:
                chunk_map[cid] = {**item, "dense_rank": None, "dense_score": 0.0, "sparse_rank": rank + 1}
            else:
                chunk_map[cid]["sparse_rank"] = rank + 1
                chunk_map[cid]["sparse_score"] = item.get("sparse_score", 0.0)

            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (k + (rank + 1)))

        # 3. Sort by aggregated RRF score
        sorted_chunks = sorted(
            fused_scores.items(), key=lambda entry: entry[1], reverse=True
        )

        final_results = []
        for rank, (cid, rrf_score) in enumerate(sorted_chunks[:top_n]):
            chunk_data = chunk_map[cid]
            chunk_data["rrf_score"] = round(rrf_score, 6)
            chunk_data["rrf_rank"] = rank + 1
            final_results.append(chunk_data)

        return final_results