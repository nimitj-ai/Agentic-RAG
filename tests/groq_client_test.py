from app.infrastructure.llm.factory import create_llm_client

llm = create_llm_client()

response = llm.chat(
    system_prompt="You are helpful.",
    user_prompt="Say hello",
)

print(response)