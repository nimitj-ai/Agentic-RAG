from pydantic_settings import BaseSettings, SettingsConfigDict


class _Settings(BaseSettings):

    APP_NAME: str = "Fintech KG-RAG Backend"
    API_V1_PREFIX: str = "/api/v1"

    # --- Ollama (primary LLM) ---
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3:8b"

    # --- Groq (optional fallback) ---
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.1-8b-instant"

    # --- Embedding ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBED_DIM: int = 384

    # --- Re-ranking ---
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Database (PostgreSQL + PGVector) ---
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db"
    PGVECTOR_TABLE_NAME: str = "document_vectors"

    # --- Redis ---
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_TTL_SECONDS: int = 3600  # 60 minutes

    # --- Arize Phoenix (Observability) ---
    PHOENIX_COLLECTOR_ENDPOINT: str = "http://localhost:6006"
    PHOENIX_PROJECT_NAME: str = "fintech-rag"

    # --- LLM Provider Selection ---
    LLM_PROVIDER: str = "ollama"  # "ollama" | "groq"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

Settings = _Settings()