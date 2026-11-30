import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.chatbot.schemas import PolicyMetadata
from src.shared.core.exceptions import BadRequestException, NotFoundException
from src.shared.core.logger import get_logger

logger = get_logger(__name__)

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
DATA_DIR = Path("data")


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_document_path(file_path: str) -> Path:
    """data 폴더 안의 TXT·PDF 문서만 대상으로 경로를 확정합니다."""
    data_root = (Path.cwd() / DATA_DIR).resolve()
    path = Path(file_path)
    resolved = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()
    if not resolved.is_relative_to(data_root) or resolved.suffix.lower() not in {".txt", ".pdf"}:
        raise BadRequestException(
            "data 폴더의 TXT 또는 PDF 문서만 사용할 수 있습니다.",
            error_code="INVALID_DOCUMENT_PATH",
        )
    if not resolved.is_file():
        raise NotFoundException(f"지정한 문서 파일을 찾을 수 없습니다: {file_path}")
    return resolved


def load_document(file_path: str) -> list[Document]:
    path = _resolve_document_path(file_path)
    loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8")
    return loader.load()


def preview_chunking(file_path: str, small_size: int, large_size: int, overlap: int) -> dict:
    """청킹 사이즈에 따른 분할 품질 차이를 비교합니다."""
    if small_size >= large_size:
        raise BadRequestException("큰 청크 크기는 작은 청크 크기보다 커야 합니다.", error_code="INVALID_CHUNK_OPTIONS")
    if overlap >= large_size:
        raise BadRequestException("겹침 길이는 큰 청크 크기보다 작아야 합니다.", error_code="INVALID_CHUNK_OPTIONS")

    raw_docs = load_document(file_path)

    small_chunks = RecursiveCharacterTextSplitter(
        chunk_size=small_size, chunk_overlap=min(20, overlap), separators=SEPARATORS
    ).split_documents(raw_docs)

    large_chunks = RecursiveCharacterTextSplitter(
        chunk_size=large_size, chunk_overlap=overlap, separators=SEPARATORS
    ).split_documents(raw_docs)

    return {
        "small_strategy": {
            "chunk_size": small_size,
            "count": len(small_chunks),
            "sample": small_chunks[0].page_content if small_chunks else "",
        },
        "large_strategy": {
            "chunk_size": large_size,
            "count": len(large_chunks),
            "sample": large_chunks[0].page_content if large_chunks else "",
        },
    }


def split_and_enrich(file_path: str, doc_id: str, department: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """문서를 재귀적으로 청킹하고 표준 메타데이터를 주입합니다."""
    if chunk_overlap >= chunk_size:
        raise BadRequestException("겹침 길이는 청크 크기보다 작아야 합니다.", error_code="INVALID_CHUNK_OPTIONS")

    raw_docs = load_document(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )
    chunks = splitter.split_documents(raw_docs)
    enriched: list[Document] = []

    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        meta = PolicyMetadata(
            doc_id=doc_id,
            department=department,
            page=chunk.metadata.get("page", 0) + 1,
            chunk_index=idx,
            content_hash=compute_sha256(text),
        )
        enriched.append(Document(page_content=text, metadata=meta.model_dump()))

    return enriched
