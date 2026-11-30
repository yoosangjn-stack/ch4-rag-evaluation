-- PGVector 확장을 활성화합니다.
-- langchain_pg_collection / langchain_pg_embedding 테이블은
-- 애플리케이션 기동 시 PGVector(langchain-postgres)가 자동으로 생성합니다.
CREATE EXTENSION IF NOT EXISTS vector;
