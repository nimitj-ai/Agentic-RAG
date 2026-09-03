import json
import logging
from typing import Dict, List, Any
from app.infrastructure.llm.factory import create_llm_client

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """You are a Memory Summarizer for a financial AI assistant.
Update the Conversation Summary based on the new removed chat turn.
The Conversation Summary should capture ONLY long-term relevant information (goals, preferences, decisions, facts, ongoing projects, constraints).
Do NOT include casual greetings, small talk, or repeated information.
Merge related information instead of appending duplicates. Maintain the exact JSON structure.

Current Summary:
{current_summary}

Removed Chat Turn:
User: {user_msg}
Assistant: {assistant_msg}

Return ONLY valid JSON matching this structure:
{{
    "Goals": [],
    "Preferences": [],
    "Ongoing Projects": [],
    "Important Decisions": [],
    "Constraints": [],
    "Other Relevant Facts": []
}}
"""

class ConversationMemory:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.llm_client = create_llm_client()
        self.history: List[Dict[str, str]] = []
        self.summary: Dict[str, List[str]] = {
            "Goals": [],
            "Preferences": [],
            "Ongoing Projects": [],
            "Important Decisions": [],
            "Constraints": [],
            "Other Relevant Facts": []
        }
        self.MAX_TURNS = 10

    def add_turn(self, user_msg: str, assistant_msg: str):
        # Add the new turn
        self.history.append({"role": "user", "content": user_msg})
        self.history.append({"role": "assistant", "content": assistant_msg})

        # Check if we exceed 10 turns (20 messages)
        while len(self.history) > self.MAX_TURNS * 2:
            # Remove the oldest turn
            oldest_user = self.history.pop(0)
            oldest_assistant = self.history.pop(0)
            self._update_summary(oldest_user["content"], oldest_assistant["content"])

    def _update_summary(self, user_msg: str, assistant_msg: str):
        try:
            prompt = SUMMARY_PROMPT.format(
                current_summary=json.dumps(self.summary, indent=2),
                user_msg=user_msg,
                assistant_msg=assistant_msg
            )
            response = self.llm_client.chat(
                system_prompt="You are a strict JSON summarizer. Return ONLY JSON.",
                user_prompt=prompt
            )
            
            # Safely extract JSON object from text
            start_idx = response.find("{")
            end_idx = response.rfind("}")
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx+1]
                self.summary = json.loads(json_str)
                logger.info(f"Updated conversation summary for session {self.session_id}")
            else:
                logger.error("No JSON object found in memory summary response.")
        except Exception as e:
            logger.error(f"Failed to update memory summary: {e}")

    def get_context(self) -> Dict[str, Any]:
        return {
            "history": self.history,
            "summary": self.summary
        }

class MemoryManager:
    """In-memory store for active session memories."""
    def __init__(self):
        self.sessions: Dict[str, ConversationMemory] = {}

    def get_memory(self, session_id: str) -> ConversationMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationMemory(session_id)
        return self.sessions[session_id]

memory_manager = MemoryManager()
