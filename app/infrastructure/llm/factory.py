import logging
from app.infrastructure.llm.base import BaseLLM
from app.core.settings import Settings

logger = logging.getLogger(__name__)


def create_llm_client() -> BaseLLM:
    """Factory to create the appropriate LLM client based on configuration."""
    provider = Settings.LLM_PROVIDER.lower()

    if provider == "ollama":
        from app.infrastructure.llm.ollama_client import OllamaClient
        logger.info(f"Creating OllamaClient with model={Settings.OLLAMA_MODEL}")
        return OllamaClient()
    elif provider == "groq":
        from app.infrastructure.llm.groq_client import GroqClient
        logger.info(f"Creating GroqClient with model={Settings.GROQ_MODEL}")
        return GroqClient()
    else:
        logger.warning(f"Unknown LLM_PROVIDER '{provider}', falling back to Ollama")
        from app.infrastructure.llm.ollama_client import OllamaClient
        return OllamaClient()