import logging
from groq import Groq
from app.core.settings import Settings

logger = logging.getLogger(__name__)


class GroqClient:

    def __init__(self):
        self.client = Groq(api_key=Settings.GROQ_API_KEY)
        self.model = "llama-3.1-8b-instant"

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content
