import json
import logging
from typing import Any, Dict, List
from app.infrastructure.llm.factory import create_llm_client

logger = logging.getLogger(__name__)

ROUTER_PROMPT = """
You are a query routing assistant.
Classify the given question and choose the best retrieval strategy.

Strategies:
1. "vector": Standard semantic similarity search over document chunks (best for general facts, summaries).
2. "hybrid": Combined keyword/vector search over chunks and entities (best for queries mentioning specific terms/products).
3. "graph_traversal": Multi-hop graph search over connected entities/relationships (best for complex relationships like symptoms -> conditions -> ingredients).

Return ONLY valid JSON:
{
  "retrieval_strategy": "vector" | "hybrid" | "graph_traversal",
  "reasoning": "short explanation"
}

Question:
"""

class QueryRouter:
    def __init__(self):
        self.llm_client = create_llm_client()

    def route_query(self, question: str, chat_history: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            history_str = ""
            if chat_history:
                history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history[-4:]])
                history_str = f"Recent History:\n{history_str}\n\n"
            
            prompt = f"{ROUTER_PROMPT}\n{history_str}Question: {question}"
            response = self.llm_client.chat(
                system_prompt="You are a routing assistant. Respond ONLY in JSON.",
                user_prompt=prompt,
            )
            data = json.loads(response)
            strategy = data.get("retrieval_strategy", "vector")
            if strategy not in ["vector", "hybrid", "graph_traversal"]:
                strategy = "vector"
            return {"retrieval_strategy": strategy}
        except Exception as e:
            logger.warning(f"Query routing failed, falling back to vector: {e}")
            return {"retrieval_strategy": "vector"}

query_router = QueryRouter()
