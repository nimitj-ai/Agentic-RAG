import json

from app.infrastructure.llm.base import BaseLLM


class MockLLM(BaseLLM):

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:

        payload = {
            "entities": [
                {
                    "entity_id": "e1",
                    "entity_name": "Python",
                    "entity_type": "Technology",
                    "properties": {},
                },
                {
                    "entity_id": "e2",
                    "entity_name": "LangGraph",
                    "entity_type": "Framework",
                    "properties": {},
                },
            ],
            "relationships": [
                {
                    "relationship_id": "r1",
                    "source_entity": "e1",
                    "target_entity": "e2",
                    "relationship_type": "used_by",
                    "properties": {},
                }
            ],
        }

        return json.dumps(payload)