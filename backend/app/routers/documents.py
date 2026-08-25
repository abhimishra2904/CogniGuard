import uuid
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.document import Document, Chunk
from app.schemas.document import DocumentResponse, DocumentDetailResponse, UploadResponse
from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import DocumentChunker
from app.ingestion.embedder import Embedder
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.fusion import RankFusion
from app.retrieval.reranker import CrossEncoderReranker

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Empty filename provided")

    file_bytes = await file.read()
    file_size = len(file_bytes)

    # 1. Parse Document
    try:
        elements = DocumentParser.parse(file.filename, file_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {str(e)}")

    page_count = max([el.get("page_number", 1) for el in elements], default=1)
    file_type = file.filename.split(".")[-1].lower()

    # 2. Save Document record
    doc_record = Document(
        filename=file.filename,
        file_type=file_type,
        page_count=page_count,
        file_size_bytes=file_size,
        status="processing",
    )
    db.add(doc_record)
    await db.flush()

    # 3. Chunk Document
    chunker = DocumentChunker()
    chunk_data_list = chunker.chunk_elements(elements, file.filename)

    if not chunk_data_list:
        doc_record.status = "indexed"
        await db.commit()
        return UploadResponse(
            message="Document uploaded but no text chunks extracted",
            document_id=doc_record.id,
            filename=doc_record.filename,
            chunks_created=0,
        )

    # 4. Generate Embeddings
    embedder = Embedder.get_instance()
    texts = [c["content"] for c in chunk_data_list]
    embeddings = embedder.embed_texts(texts)

    # 5. Insert Chunks into pgvector
    chunk_models = []
    for data, emb in zip(chunk_data_list, embeddings):
        chunk_models.append(
            Chunk(
                document_id=doc_record.id,
                content=data["content"],
                page_number=data["page_number"],
                section_header=data["section_header"],
                chunk_index=data["chunk_index"],
                embedding=emb,
                metadata_=data["metadata"],
            )
        )

    db.add_all(chunk_models)
    doc_record.status = "indexed"
    await db.commit()

    return UploadResponse(
        message="Document successfully processed and indexed",
        document_id=doc_record.id,
        filename=doc_record.filename,
        chunks_created=len(chunk_models),
    )


@router.get("", response_model=List[DocumentResponse])
async def list_documents(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).order_by(Document.created_at.desc()))
    return result.scalars().all()


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(document_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    chunk_count_result = await db.execute(
        select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
    )
    chunk_count = chunk_count_result.scalar_one()

    return DocumentDetailResponse(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        page_count=doc.page_count,
        file_size_bytes=doc.file_size_bytes,
        status=doc.status,
        created_at=doc.created_at,
        chunk_count=chunk_count,
    )


@router.get("/test-search/query")
async def test_search(
    query: str,
    top_k: int = 5,
    db: AsyncSession = Depends(get_db),
):
    dense_retriever = DenseRetriever()
    sparse_retriever = SparseRetriever()
    fusion = RankFusion()
    reranker = CrossEncoderReranker.get_instance()

    dense_results = await dense_retriever.search(db, query=query, top_k=20)
    sparse_results = await sparse_retriever.search(db, query=query, top_k=20)

    fused_results = fusion.reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=60,
        top_n=10,
    )

    final_results = reranker.rerank(
        query=query,
        candidates=fused_results,
        top_k=top_k,
    )

    return {
        "query": query,
        "dense_count": len(dense_results),
        "sparse_count": len(sparse_results),
        "fused_count": len(fused_results),
        "final_reranked_results": final_results,
    }