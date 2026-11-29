from fastapi import FastAPI

from src.chatbot.preview import router as chatbot_router

from src.chatbot.policy import router as policy_router

app = FastAPI(title="CH4 RAG API", version="0.1.0")
app.include_router(chatbot_router)
app.include_router(policy_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
