-- 01-init-pgvector.sql
-- Enable necessary extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;

-- Workspace Isolation & Documents Table
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    workspace_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000',
    filename VARCHAR(255) NOT NULL,
    file_type VARCHAR(50) NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    file_size_bytes BIGINT NOT NULL DEFAULT 0,
    status VARCHAR(50) NOT NULL DEFAULT 'pending', -- pending, processing, indexed, failed
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Chunks Table with Dense Vectors & Full-Text Search Vectors
CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    workspace_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000',
    content TEXT NOT NULL,
    page_number INTEGER,
    section_header TEXT,
    chunk_index INTEGER NOT NULL,
    -- 384 dimensions matching BAAI/bge-small-en-v1.5
    embedding vector(384),
    -- Automatic TSVector generation for Postgres BM25/Sparse Search
    search_vector tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_header, '')), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) STORED,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Query Analytics & Retrieval Trace Logging
CREATE TABLE IF NOT EXISTS query_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    workspace_id UUID NOT NULL DEFAULT '00000000-0000-0000-0000-000000000000',
    query_text TEXT NOT NULL,
    rewritten_query TEXT,
    response_text TEXT NOT NULL,
    retrieved_chunk_ids UUID[],
    dense_scores JSONB DEFAULT '{}'::jsonb,
    sparse_scores JSONB DEFAULT '{}'::jsonb,
    rrf_ranks JSONB DEFAULT '{}'::jsonb,
    rerank_scores JSONB DEFAULT '{}'::jsonb,
    faithfulness_score FLOAT,
    is_faithfulness_fallback BOOLEAN DEFAULT FALSE,
    cache_hit VARCHAR(20) DEFAULT 'MISS', -- MISS, EXACT, SEMANTIC
    latency_ms FLOAT NOT NULL,
    tokens_prompt INT DEFAULT 0,
    tokens_completion INT DEFAULT 0,
    estimated_cost_usd NUMERIC(10, 6) DEFAULT 0.0,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Indices for Fast Querying and Hybrid Retrieval
CREATE INDEX IF NOT EXISTS idx_documents_workspace ON documents(workspace_id);
CREATE INDEX IF NOT EXISTS idx_chunks_workspace ON chunks(workspace_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id);

-- HNSW Vector Index (Cosine Distance)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw 
ON chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- GIN Index on tsvector for rapid BM25 search
CREATE INDEX IF NOT EXISTS idx_chunks_search_vector_gin 
ON chunks USING gin (search_vector);

-- GIN Index on chunk metadata JSONB
CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin 
ON chunks USING gin (metadata);
