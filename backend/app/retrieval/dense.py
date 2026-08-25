import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.embedder import Embedder


class DenseRetriever:
    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder or Embedder.get_instance()

    async def search(
        self,
        db: AsyncSession,
        query: str,
        top_k: int = 25,
        workspace_id: uuid.UUID = uuid.UUID("00000000-0000-0000-0000-000000000000"),
    ) -> List[Dict[str, Any]]:
        # 1. Embed query
        query_vector = self.embedder.embed_query(query)
        vector_str = "[" + ",".join(map(str, query_vector)) + "]"

        # 2. pgvector Cosine similarity query (1 - cosine_distance = cosine_similarity)
        sql = text("""
            SELECT 
                c.id,
                c.document_id,
                c.content,
                c.page_number,
                c.section_header,
                c.chunk_index,
                c.metadata,
                d.filename,
                1 - (c.embedding <=> CAST(:vector AS vector)) AS score
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.workspace_id = :workspace_id
            ORDER BY c.embedding <=> CAST(:vector AS vector) ASC
            LIMIT :limit;
        """)

        result = await db.execute(
            sql,
            {
                "vector": vector_str,
                "workspace_id": workspace_id,
                "limit": top_k,
            },
        )
        rows = result.mappings().all()

        return [
            {
                "chunk_id": str(row["id"]),
                "document_id": str(row["document_id"]),
                "filename": row["filename"],
                "content": row["content"],
                "page_number": row["page_number"],
                "section_header": row["section_header"],
                "chunk_index": row["chunk_index"],
                "metadata": row["metadata"],
                "dense_score": float(row["score"]),
            }
            for row in rows
        ]