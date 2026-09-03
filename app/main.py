import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.core.settings import Settings
from app.api.router.router import api_router
from app.api.routes.openai_compat import router as openai_router
from app.db.session import init_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    # ── Startup ──
    # 1. Initialize database tables
    await init_db()
    logger.info("Database initialized.")

    # 2. Initialize Arize Phoenix tracer
    try:
        from app.infrastructure.observability.phoenix_tracer import init_phoenix_tracer
        if init_phoenix_tracer():
            logger.info("Arize Phoenix tracer initialized.")

        # 3. Register prompt templates with Phoenix
        from app.infrastructure.observability.prompts import register_prompts_with_phoenix
        register_prompts_with_phoenix()
    except Exception as e:
        logger.warning(f"Phoenix initialization skipped: {e}")

    yield

    # ── Shutdown ──
    logger.info("Application shutting down.")


app = FastAPI(
    title=Settings.APP_NAME,
    description="Fintech Knowledge Graph RAG API with CrewAI agents, Ollama LLM, PGVector, and Arize Phoenix observability.",
    version="2.0.0",
    lifespan=lifespan,
)

# ── CORS Middleware (required for OpenWebUI) ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount API routes ──
# Main API routes under /api/v1
app.include_router(api_router, prefix=Settings.API_V1_PREFIX)

# OpenAI-compatible routes at root level (/v1/chat/completions, /v1/models)
app.include_router(openai_router)

# ── Static files (legacy HTML frontend) ──
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")