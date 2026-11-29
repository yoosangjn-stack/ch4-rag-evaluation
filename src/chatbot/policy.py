"""사내 규정의 증분 적재와 부서별 근거 검색."""
import hashlib
import os

import psycopg
from fastapi import APIRouter, HTTPException
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from src.chatbot.preview import load_pages

router = APIRouter(prefix="/v1/chatbot", tags=["chatbot"])


class PolicyMetadata(BaseModel):
    doc_id: str
    department: str
    page: int
    chunk_index: int
    content_hash: str


class IndexRequest(BaseModel):
    file_path: str = "data/hr_policy.txt"
    doc_id: str = Field("hr_policy_2026", min_length=1)
    department: str = Field("인사팀", min_length=1)
    chunk_size: int = Field(500, ge=100, le=2000)
    chunk_overlap: int = Field(50, ge=0, le=500)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    department: str | None = "인사팀"
    top_k: int = Field(4, ge=1, le=10)
    score_threshold: float = Field(0.35, ge=0, le=1)


class Sentence(BaseModel):
    text: str
    sources: list[int] = Field(description="이 문장을 뒷받침하는 문맥 번호")


class Answer(BaseModel):
    sentences: list[Sentence]


def connect():
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        raise HTTPException(503, "DATABASE_URL 설정이 필요합니다.")
    return psycopg.connect(dsn.replace("postgresql+psycopg://", "postgresql://", 1))


def embeddings():
    return OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))


def _fetch_existing_hashes(db, doc_id):
    rows = db.execute(
        "SELECT chunk_index, content_hash FROM policy_chunks WHERE doc_id=%s", (doc_id,)
    )
    return dict(rows.fetchall())


@router.post("/documents/index")
def index(req: IndexRequest):
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(422, "겹침 길이는 청크 크기보다 작아야 합니다.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap)
    chunks = []
    for page, content in enumerate(load_pages(req.file_path), 1):
        for text in splitter.split_text(content):
            meta = PolicyMetadata(doc_id=req.doc_id, department=req.department, page=page,
                                  chunk_index=len(chunks), content_hash=hashlib.sha256(text.encode()).hexdigest())
            chunks.append((meta, text))
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (req.doc_id,))
        existing = _fetch_existing_hashes(db, req.doc_id)
        changed = [(m, t) for m, t in chunks if existing.get(m.chunk_index) != m.content_hash]
        vectors = embeddings().embed_documents([t for _, t in changed]) if changed else []
        for (m, t), v in zip(changed, vectors, strict=True):
            db.execute("""
                INSERT INTO policy_chunks(doc_id,chunk_index,department,page,content_hash,body,embedding)
                VALUES (%s,%s,%s,%s,%s,%s,%s::vector)
                ON CONFLICT(doc_id,chunk_index) DO UPDATE SET department=excluded.department,
                    page=excluded.page,content_hash=excluded.content_hash,body=excluded.body,embedding=excluded.embedding
            """, (m.doc_id,m.chunk_index,m.department,m.page,m.content_hash,t,str([float(value) for value in v])))
        for m, _ in chunks:
            if existing.get(m.chunk_index) == m.content_hash:
                db.execute("""UPDATE policy_chunks SET department=%s,page=%s WHERE doc_id=%s AND chunk_index=%s
                              AND (department,page) IS DISTINCT FROM (%s,%s)""",
                           (m.department,m.page,m.doc_id,m.chunk_index,m.department,m.page))
        removed = db.execute("DELETE FROM policy_chunks WHERE doc_id=%s AND chunk_index >= %s",
                             (req.doc_id,len(chunks))).rowcount
    return {"indexed": len(changed), "skipped": len(chunks)-len(changed), "removed": removed}


@router.post("/ask")
def ask(req: AskRequest):
    vector = str([float(value) for value in embeddings().embed_query(req.question)])
    with connect() as db:
        rows = db.execute("""
            SELECT doc_id,department,page,chunk_index,body,1-(embedding <=> %s::vector) AS score
            FROM policy_chunks WHERE (%s::text IS NULL OR department=%s)
            AND 1-(embedding <=> %s::vector) >= %s ORDER BY score DESC,doc_id,chunk_index LIMIT %s
        """, (vector,req.department,req.department,vector,req.score_threshold,req.top_k)).fetchall()
    if not rows:
        return {"answer":"해당 조건에서 근거를 찾지 못했습니다.", "sources":[]}
    context = "\n".join(f"[{i}] {row[4]}" for i,row in enumerate(rows,1))
    generator = ChatOpenAI(model=os.getenv("LLM_MODEL","gpt-5-mini")).with_structured_output(Answer)
    answer = generator.invoke([("system","문맥에 근거한 문장만 작성하고 각 문장에 근거 번호를 지정하세요. 근거가 부족하면 빈 목록을 반환하세요."),
                               ("human",f"질문: {req.question}\n문맥:\n{context}")])
    citations = {}
    lines = []
    for sentence in answer.sentences:
        numbers = list(dict.fromkeys(sentence.sources))
        if not numbers or any(n < 1 or n > len(rows) for n in numbers):
            raise HTTPException(502,"생성된 답변의 근거 번호를 검증할 수 없습니다.")
        lines.append(sentence.text + " " + "".join(f"[{n}]" for n in numbers))
        for n in numbers:
            doc, department, page, idx, _, score = rows[n-1]
            citations[n] = dict(number=n,doc_id=doc,department=department,page=page,chunk_index=idx,score=score)
    return {"answer":" ".join(lines) or "답변을 뒷받침할 근거가 부족합니다.", "sources":list(citations.values())}
