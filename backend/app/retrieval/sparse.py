import uuid
from typing import Any, Dict, List
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


class SparseRetriever:
    async def search(
        self,
        db: AsyncSession,
        query: str,
        top_k: int = 25,
        workspace_id: uuid.UUID = uuid.UUID("00000000-0000-0000-0000-000000000000"),
    ) -> List[Dict[str, Any]]:
        # Use plainto_tsquery for safe phrase/word handling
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
                ts_rank_cd(c.search_vector, plainto_tsquery('english', :query)) AS score
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.workspace_id = :workspace_id
              AND c.search_vector @@ plainto_tsquery('english', :query)
            ORDER BY score DESC
            LIMIT :limit;
        """)

        result = await db.execute(
            sql,
            {
                "query": query,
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
                "sparse_score": float(row["score"]),
            }
            for row in rows
        ]