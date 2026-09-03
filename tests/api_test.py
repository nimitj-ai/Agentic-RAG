from app.infrastructure.llm.factory import create_llm_client
from app.infrastructure.llm.prompts import SYSTEM_PROMPT

llm = create_llm_client()

response = llm.chat(
    SYSTEM_PROMPT,
    "Python uses LangGraph to build AI workflows."
)

print(response)