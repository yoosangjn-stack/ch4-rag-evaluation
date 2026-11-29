import sys
import types
# [호환성 패치] langchain-community 1.x에서 제거된 vertexai 모듈을 ragas가 참조할 때 발생하는 에러 방지
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _vertexai_stub = types.ModuleType("langchain_community.chat_models.vertexai")
    _vertexai_stub.ChatVertexAI = type("ChatVertexAI", (), {})  # type: ignore[attr-defined]
    sys.modules["langchain_community.chat_models.vertexai"] = _vertexai_stub
    
from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from src.shared.core.vector_store import get_embeddings, get_llm

def make_evaluator(llm):
    wrapper = LangchainLLMWrapper(llm)
    if llm.model_name != 'gpt-6-luna':
        return wrapper

    class LunaEvaluator(type(wrapper)):
        def get_temperature(self, n):
            return 1.0

        async def agenerate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
            return await super().agenerate_text(prompt, n=n, temperature=1.0, stop=stop, callbacks=callbacks)

        def generate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
            return super().generate_text(prompt, n=n, temperature=1.0, stop=stop, callbacks=callbacks)

    return LunaEvaluator(llm)


def run_ragas_metrics(collected_samples: list[dict]) -> list[dict]:
    """RAGAS 4대 핵심 지표를 측정하여 샘플별 점수를 반환합니다."""
    ragas_dataset = Dataset.from_dict({
        "question": [s["question"] for s in collected_samples],
        "contexts": [s["contexts"] for s in collected_samples],
        "answer": [s["answer"] for s in collected_samples],
        "ground_truth": [s["ground_truth"] for s in collected_samples],
    })

    evaluator_llm = make_evaluator(get_llm())
    evaluator_embeddings = LangchainEmbeddingsWrapper(get_embeddings())

    metrics = [
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    ]

    eval_result = evaluate(
        dataset=ragas_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=True,
    )

    scores_df = eval_result.to_pandas()
    enriched_results: list[dict] = []

    for idx, sample in enumerate(collected_samples):
        row = scores_df.iloc[idx]
        enriched_results.append({
            **sample,
            "context_precision": round(float(row.get("context_precision", 0.0) or 0.0), 4),
            "context_recall": round(float(row.get("context_recall", 0.0) or 0.0), 4),
            "faithfulness": round(float(row.get("faithfulness", 0.0) or 0.0), 4),
            "answer_relevancy": round(float(row.get("answer_relevancy", 0.0) or 0.0), 4),
        })

    return enriched_results
