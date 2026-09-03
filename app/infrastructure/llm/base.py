from abc import ABC, abstractmethod

class BaseLLM(ABC):
    @abstractmethod
    def chat(self,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0.0
              )-> str:
        pass