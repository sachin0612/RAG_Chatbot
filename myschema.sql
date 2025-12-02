-- ============================================
-- PostgreSQL Schema for RAG with Sentence Transformers
-- Embedding Dimension: 384 (all-MiniLM-L6-v2)
-- ============================================

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================
-- Documents Table
-- ============================================
CREATE TABLE documents(
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for documents
CREATE INDEX idx_documents_metadata ON documents USING GIN (metadata);
CREATE INDEX idx_documents_created_at ON documents (created_at DESC);

-- ============================================
-- Chunks Table (Text Embeddings)
-- ============================================
CREATE TABLE chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(384),  -- Changed from 1536 to 384
    chunk_index INTEGER NOT NULL,
    metadata JSONB DEFAULT '{}',
    token_count INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for chunks
CREATE INDEX idx_chunks_embedding ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX idx_chunks_document_id ON chunks (document_id);
CREATE INDEX idx_chunks_chunk_index ON chunks (document_id, chunk_index);

-- ============================================
-- Images Table (Image Description Embeddings)
-- ============================================
CREATE TABLE images (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    image_path TEXT NOT NULL,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    description TEXT NOT NULL, -- AI-generated description
    embedding vector(384),  -- Changed from 1536 to 384
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for images
CREATE INDEX idx_images_embedding ON images USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX idx_images_document_id ON images (document_id);
CREATE INDEX idx_images_metadata ON images USING GIN (metadata);

-- ============================================
-- Tables Table (Table Summary Embeddings)
-- ============================================
CREATE TABLE tables (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    table_markdown TEXT NOT NULL, -- Human/LLM readable format
    table_json JSONB NOT NULL, -- Structured data for applications
    summary TEXT NOT NULL, -- AI-generated summary
    embedding vector(384),  -- Changed from 1536 to 384
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for tables
CREATE INDEX idx_tables_embedding ON tables USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX idx_tables_document_id ON tables (document_id);
CREATE INDEX idx_tables_metadata ON tables USING GIN (metadata);

-- ============================================
-- Optional: Trigger for updated_at timestamp
-- ============================================
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Apply trigger to tables that have updated_at
CREATE TRIGGER update_documents_updated_at BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_images_updated_at BEFORE UPDATE ON images
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_tables_updated_at BEFORE UPDATE ON tables
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ============================================
-- Verification Queries
-- ============================================

-- Check vector dimensions
-- SELECT column_name, data_type 
-- FROM information_schema.columns 
-- WHERE table_name IN ('chunks', 'images', 'tables') 
-- AND column_name = 'embedding';

-- Check table structure
-- \d+ documents
-- \d+ chunks
-- \d+ images
-- \d+ tables