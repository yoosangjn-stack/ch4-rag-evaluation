# CH4 RAG 통합 실습

사내 규정의 근거를 인용하는 챗봇, 한국어 상품 검색·추천, RAGAS 회귀 평가를 FastAPI로 제공합니다.

## 실행

저장소 루트에서 Python 3.13과 uv로 실행합니다. 환경에 OPENAI_API_KEY와 DATABASE_URL을 설정합니다. DATABASE_URL은 postgresql+psycopg 형식이며, DB에는 vector 확장이 필요합니다. 먼저 해당 DB에서 schema.sql을 실행합니다.

~~~powershell
uv sync --locked
uv run uvicorn src.main:app
~~~

Swagger UI는 /docs입니다. 상품 검색과 평가를 시작하기 전에 카탈로그 동기화를 호출합니다.

| API | 확인 항목 |
|---|---|
| POST /v1/chatbot/chunks/preview | 작은 청크와 큰 청크의 개수 및 본문 |
| POST /v1/chatbot/documents/index | indexed, skipped, removed |
| POST /v1/chatbot/ask | 답변의 인용 번호와 sources |
| POST /v1/recommend/catalog/sync | 전체 상품, 신규 적재, 기존 ID 건수 |
| POST /v1/recommend/search/hybrid | BM25 순위, 벡터 순위, 가중 RRF 점수 |
| POST /v1/recommend/personalized | 활동 이력과 예산에 따른 추천 사유와 한 줄 사양 |
| GET /v1/evaluations/dataset | Golden QA 질문과 기준 답변 |
| POST /v1/evaluations/run | 문맥 정밀도·재현율, 충실도, 답변 관련성 및 실패 진단 |
| POST /v1/evaluations/regression | 두 파이프라인의 지표별 변화와 통과 여부 |

## 로컬 검증 기록

실습용 인사 규정 파일을 100자와 500자 단위로 분할한 결과는 각각 4개와 1개입니다. 상품 JSON에서 1,000개 행과 1,000개 고유 상품 ID를 확인했습니다. 같은 카탈로그 전체를 BM25Okapi로 색인했을 때 아래 결과를 얻었습니다.

| 입력 모델코드 | BM25 검색 1위 |
|---|---|
| 16ZD90SP-KR0193 | 16ZD90SP-KR0193 |
| GU605MV-KR0041 | GU605MV-KR0041 |

Golden QA는 3건입니다. 두 검색 파이프라인에 동일한 질문을 전달하며, 개선 모델은 리랭커가 선택한 상품의 문맥으로 평가합니다.

## PostgreSQL 통합 실행 결과

GitHub Actions의 PostgreSQL 17과 pgvector에서 FastAPI 요청으로 검증했습니다. 임베딩은 재현 가능한 테스트 벡터를 사용했습니다.

| API | 첫 호출 | 같은 데이터로 재호출 |
|---|---:|---:|
| 규정 인덱싱 | 신규 1, 스킵 0 | 신규 0, 스킵 1 |
| 상품 카탈로그 동기화 | 신규 1,000, 스킵 0 | 신규 0, 스킵 1,000 |

상품은 100건씩 적재했고 Golden QA 조회 API는 3건을 반환했습니다. [서버 실행 로그](https://github.com/yoosangjn-stack/ch4-rag-evaluation/actions/runs/46254649173/job/141320410366)

## OpenAI 실측 결과

2026년 11월 29일 PostgreSQL 17·pgvector에서 상품 1,000건을 색인하고, gpt-6-luna로 규정 질의와 맞춤 추천을 실행했습니다.

| 실습 | 입력 | 관찰 결과 |
|---|---|---|
| 규정 챗봇 | 재택근무 코어타임 | 오전 10시부터 오후 3시까지라고 답하고 인사팀 규정 hr_policy_2026의 1쪽을 [1]로 인용했습니다. |
| 하이브리드 검색 | 16ZD90SP-KR0193 코어 울트라7 64GB 노트북 | 정확한 모델이 BM25 1위, 벡터 4위, 결합 순위 1위였습니다. 가중 RRF 점수는 0.016086입니다. |
| 개인화 추천 | 예산 180만 원, 출장 휴대성, 다중 컨테이너와 로컬 LLM | 첫 추천은 150만 원인 16ZD90SP-KR0193이었습니다. 추천 사유에 무게 1.19kg, RAM 64GB, RTX 4070 8GB를 제시했습니다. |

[규정 질의·검색·추천 실행 로그](https://github.com/yoosangjn-stack/ch4-rag-evaluation/actions/runs/46257392135/job/141329046134)

## RAGAS 회귀 평가

Golden QA 3건, Top-k 3, gpt-6-luna로 두 파이프라인을 평가한 평균입니다.

| 지표 | 벡터 검색 | 하이브리드 검색 + 리랭킹 | 변화 |
|---|---:|---:|---:|
| 문맥 정밀도 | 1.0000 | 1.0000 | 0.0000 |
| 문맥 재현율 | 0.3333 | 0.3333 | 0.0000 |
| 답변 충실도 | 0.9107 | 0.8505 | -0.0602 |
| 답변 관련성 | 0.6711 | 0.7080 | +0.0369 |

회귀 판정은 실패입니다. 모든 지표의 하락 폭이 0.02 이내여야 하는데, 답변 충실도가 0.0602 하락했습니다. 답변 관련성은 높아졌고 문맥 재현율은 두 방식 모두 0.3333에 머물렀습니다. 다음 검증에서는 질문별 검색 문맥이 기준 답변의 조건을 모두 담는지, 추천 사유의 각 주장을 그 문맥으로 뒷받침할 수 있는지 점검합니다.

[실측 평가 로그](https://github.com/yoosangjn-stack/ch4-rag-evaluation/actions/runs/46257816736/job/141330378636)

## 실습 자료

상품 데이터와 추천·평가 모듈은 수업 참고 저장소를 기반으로 구성했습니다. [강의 참고 코드 및 데이터](https://github.com/yonggyo1125/rag_practice/tree/main/rag-enterprise-api)
