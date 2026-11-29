from pathlib import Path

from fastapi import APIRouter, HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

router = APIRouter(prefix="/v1/chatbot", tags=["chatbot"])
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


class ChunkPreviewRequest(BaseModel):
    file_path: str = "data/hr_policy.txt"
    small_chunk_size: int = Field(100, ge=50, le=1000)
    large_chunk_size: int = Field(500, ge=100, le=2000)
    chunk_overlap: int = Field(50, ge=0, le=500)


def load_pages(file_path: str) -> list[str]:
    path = (ROOT / file_path).resolve()
    if not path.is_relative_to(DATA) or path.suffix.lower() not in {".txt", ".pdf"}:
        raise HTTPException(422, "data 폴더의 TXT 또는 PDF 문서를 지정하세요.")
    if not path.is_file():
        raise HTTPException(404, "문서를 찾을 수 없습니다.")
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return [page.extract_text() or "" for page in PdfReader(path).pages]
    return [path.read_text(encoding="utf-8-sig")]


def summarize_chunks(pages: list[str], size: int, overlap: int) -> dict:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = [chunk for page in pages for chunk in splitter.split_text(page)]
    return {"chunk_size": size, "count": len(chunks), "sample": next(iter(chunks), "")}


@router.post("/chunks/preview")
def preview(request: ChunkPreviewRequest):
    if request.small_chunk_size >= request.large_chunk_size:
        raise HTTPException(422, "큰 청크 크기는 작은 청크 크기보다 커야 합니다.")
    if request.chunk_overlap >= request.large_chunk_size:
        raise HTTPException(422, "겹침 길이는 큰 청크 크기보다 작아야 합니다.")
    pages = load_pages(request.file_path)
    return {
        "small_strategy": summarize_chunks(pages, request.small_chunk_size, min(20, request.chunk_overlap)),
        "large_strategy": summarize_chunks(pages, request.large_chunk_size, request.chunk_overlap),
    }
