CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS policy_chunks (
    doc_id text NOT NULL,
    chunk_index integer NOT NULL,
    department text NOT NULL,
    page integer NOT NULL,
    content_hash text NOT NULL,
    body text NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS policy_chunks_department ON policy_chunks(department);
