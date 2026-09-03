from fastapi import APIRouter
from app.api.routes import health
from app.api.routes import documents
from app.api.routes import chat
from app.api.routes import conversations
from app.api.routes import evaluation
from app.api.routes import openai_compat

api_router = APIRouter()

api_router.include_router(
    health.router,
    prefix="/health",
    tags=["health"]
    )

api_router.include_router(documents.router)
api_router.include_router(chat.router)
api_router.include_router(conversations.router)
api_router.include_router(evaluation.router)

# OpenAI-compatible endpoints are mounted at root level (not under /api/v1)
# They will be added separately in main.py