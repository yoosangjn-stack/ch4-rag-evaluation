import re

from langchain_core.prompts import ChatPromptTemplate

from src.recommend.schemas import RerankOutput
from src.shared.core.logger import get_logger
from src.shared.core.vector_store import get_llm

logger = get_logger(__name__)

RERANK_PROMPT = """당신은 초개인화 IT·가전 상품 리랭커(Re-ranker) 및 맥락 압축기입니다.
1차 하이브리드 검색으로 추출된 [후보 상품 목록]을 검토하여, [고객 요청 및 구매 의도]에 가장 부합하는 순서로 재정렬하세요.

[수행 규칙]
1. 현재 질문을 필수 조건별로 분해하세요. 정확한 모델번호 또는 제품군, 예산, 연결 방식, 지원 기능 등 사용자가 실제로 요청한 조건을 각 후보의 원문과 대조하세요. 모델번호가 지정된 질문은 정확히 일치하는 후보를 우선하세요. 다른 질문은 원문에서 확인한 필수 조건 수가 많은 후보를 먼저 선택하세요. 활동 로그는 조건 충족도가 같을 때만 사용하세요.
2. compressed_spec에는 질문이 요구한 기능과 관련된 해당 상품 본문의 스펙 항목만 원문 수치 그대로 1줄로 요약하세요. 본문에 없는 수치나 스펙을 추가하지 마세요.
3. recommend_reason은 질문에 직접 답하는 한 문장으로 쓰세요. 요청한 항목별로 해당 후보 문서의 값과 단위를 제시하고 요청과 무관한 사양은 생략하세요. 리뷰 근거를 요청한 경우에만 해당 조건을 설명하는 원문 구절을 짧게 인용하세요. 명시된 모델코드와 예산을 먼저 확인하고 조건을 입증할 수 없는 상품으로 개수를 채우지 마세요.
4. 본문에 없는 사실은 쓰지 마세요. 다른 후보와의 비교나 순위, "가장 ~" 같은 최상급 표현, 고객의 검색·클릭 이력에 대한 단정, 본문에 없는 성능 추측은 금지입니다. 고객 요청 조건과의 일치 여부는 본문 수치로만 판단해 서술하세요.
"""

NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")


def _spec_line(document_text: str) -> str:
    """상품 문서 본문에서 스펙 원문 줄을 그대로 추출합니다."""
    for line in document_text.splitlines():
        if line.startswith("상세스펙:"):
            return line.split(":", 1)[1].strip()
    return ""


def _guard_compressed_spec(compressed_spec: str, document_text: str) -> tuple[str, list[str]]:
    """압축 스펙의 수치가 본문에 없으면 본문 스펙 원문으로 대체합니다(환각 차단)."""
    document_numbers = set(NUMBER_PATTERN.findall(document_text))
    invented = [n for n in NUMBER_PATTERN.findall(compressed_spec) if n not in document_numbers]
    if not invented:
        return compressed_spec, []
    return _spec_line(document_text), invented


def rerank_and_compress_candidates(
    user_request: str,
    intent_summary: str,
    hybrid_candidates: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """후보 상품을 리랭킹하고 스펙 압축 및 개인화 추천 사유를 생성합니다."""
    if not hybrid_candidates:
        return []

    formatted = []
    for idx, item in enumerate(hybrid_candidates, start=1):
        doc = item["document"]
        meta = doc.metadata
        formatted.append(
            f"[{idx}] 상품명: {meta.get('title')} | 모델코드: {meta.get('model_code')} | "
            f"가격: {meta.get('price'):,}원\n{doc.page_content}"
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", RERANK_PROMPT),
        (
            "human",
            "[고객 요청]: {user_request}\n"
            "[활동 로그 기반 구매 의도]: {intent_summary}\n\n"
            "[후보 상품 목록]\n{candidates_text}",
        ),
    ])
    chain = prompt | get_llm().with_structured_output(RerankOutput)
    reranked: RerankOutput = chain.invoke({
        "user_request": user_request,
        "intent_summary": intent_summary,
        "candidates_text": "\n\n".join(formatted),
    })

    final_items: list[dict] = []
    for sel in reranked.selected_items[:top_k]:
        idx = sel.doc_index - 1
        if 0 <= idx < len(hybrid_candidates):
            cand = hybrid_candidates[idx]
            meta = cand["document"].metadata
            compressed_spec, invented = _guard_compressed_spec(sel.compressed_spec, cand["document"].page_content)
            if invented:
                logger.warning(
                    "본문에 없는 수치를 차단했습니다: product_id=%s, 수치=%s, 스펙 원문으로 대체",
                    meta.get("product_id"),
                    invented,
                )
            final_items.append({
                "product_id": meta.get("product_id"),
                "model_code": meta.get("model_code"),
                "title": meta.get("title"),
                "brand": meta.get("brand"),
                "category": meta.get("category"),
                "price": meta.get("price"),
                "relevance_score": sel.relevance_score,
                "rrf_score": cand["rrf_score"],
                "compressed_spec": compressed_spec,
                "recommend_reason": sel.recommend_reason,
            })
    return final_items
