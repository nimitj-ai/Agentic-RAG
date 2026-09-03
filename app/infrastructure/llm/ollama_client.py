import logging
from typing import Optional
import httpx
from app.infrastructure.llm.base import BaseLLM
from app.core.settings import Settings

logger = logging.getLogger(__name__)


class OllamaClient(BaseLLM):
    """LLM client that communicates with a local Ollama instance via its REST API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.base_url = (base_url or Settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or Settings.OLLAMA_MODEL
        # Increase timeout to 600 seconds (10 minutes) for long generations
        self._client = httpx.Client(timeout=600.0)
        logger.info(f"OllamaClient initialized: model={self.model}, url={self.base_url}")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """Send a chat completion request to Ollama and return the full response text."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            response = self._client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data.get("message", {}).get("content", "")
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code} - {e.response.text}")
            raise RuntimeError(f"Ollama API error: {e.response.status_code}") from e
        except httpx.ConnectError as e:
            logger.error(f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?")
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Make sure Ollama is installed and running: `ollama serve`"
            ) from e
        except Exception as e:
            logger.error(f"Ollama chat error: {e}")
            raise

    def chat_stream(self, system_prompt: str, user_prompt: str, temperature: float = 0.0):
        """Generator that yields token-by-token streamed responses from Ollama."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            with self._client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload
            ) as response:
                response.raise_for_status()
                import json as _json

                for line in response.iter_lines():
                    if line.strip():
                        chunk = _json.loads(line)
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk.get("done", False):
                            break
        except Exception as e:
            logger.error(f"Ollama streaming error: {e}")
            raise
