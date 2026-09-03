"""
Arize Phoenix prompt management.
Initializes prompt templates in Phoenix for versioning and retrieval.
Prompts can be retrieved from Phoenix at runtime for dynamic prompt management.
"""
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# ─── Prompt Registry ────────────────────────────────────────────
# These prompts are the source of truth. They are registered with Phoenix
# for versioning/observability, and also used as fallbacks if Phoenix is unavailable.

PROMPT_TEMPLATES: Dict[str, Dict[str, str]] = {
    "query_routing": {
        "name": "query_routing_v1",
        "system": (
            "You are a query routing assistant.\n"
            "Classify the given question and choose the best retrieval strategy.\n\n"
            "Strategies:\n"
            '1. "vector": Standard semantic similarity search (best for general facts, summaries).\n'
            '2. "hybrid": Combined keyword/vector search over chunks and entities (best for specific terms).\n'
            '3. "graph_traversal": Multi-hop graph search (best for complex relationships).\n\n'
            "Return ONLY valid JSON:\n"
            '{"retrieval_strategy": "vector"|"hybrid"|"graph_traversal", "reasoning": "short explanation"}'
        ),
    },
    "entity_extraction": {
        "name": "entity_extraction_v1",
        "system": (
            "You are an information extraction engine.\n"
            "Extract entities and relationships from the text.\n"
            "Return ONLY valid JSON.\n\n"
            "Format:\n"
            "{\n"
            '    "entities": [\n'
            '        {"entity_name": "", "entity_type": ""}\n'
            "    ],\n"
            '    "relationships": [\n'
            '        {"source_entity": "", "target_entity": "", "relationship_type": ""}\n'
            "    ]\n"
            "}\n\n"
            "No markdown. No explanation. Only JSON."
        ),
    },
    "response_synthesis": {
        "name": "response_synthesis_v1",
        "system": (
            "You are a financial intelligence AI assistant.\n"
            "Synthesize an accurate, professional financial answer based STRICTLY on the provided context.\n"
            "Reference sources as [Source 1], [Source 2], etc.\n"
            "Do not hallucinate. If the context does not contain the answer, say so clearly."
        ),
    },
    "memory_summarization": {
        "name": "memory_summarization_v1",
        "system": "You are a strict JSON summarizer. Return ONLY JSON.",
    },
    "contextual_chunking": {
        "name": "contextual_chunking_v1",
        "system": (
            "You are a document analysis assistant. Given a full document and a specific chunk "
            "from that document, write a SHORT (1-2 sentence) context description that situates "
            "the chunk within the broader document. Be concise and factual."
        ),
    },
}


def get_prompt(prompt_name: str) -> Optional[Dict[str, str]]:
    """
    Retrieve a prompt template.
    First attempts to fetch from Phoenix, falls back to local registry.

    Args:
        prompt_name: Key from PROMPT_TEMPLATES (e.g., 'query_routing').

    Returns:
        Dict with 'name' and 'system' keys, or None if not found.
    """
    # Try Phoenix first
    phoenix_prompt = _fetch_from_phoenix(prompt_name)
    if phoenix_prompt:
        return phoenix_prompt

    # Fallback to local registry
    return PROMPT_TEMPLATES.get(prompt_name)


def _fetch_from_phoenix(prompt_name: str) -> Optional[Dict[str, str]]:
    """
    Attempt to retrieve a prompt from Arize Phoenix.
    Returns None if Phoenix is unavailable or prompt not found.
    """
    try:
        import phoenix as px

        client = px.Client()
        prompt = client.get_prompt(name=PROMPT_TEMPLATES.get(prompt_name, {}).get("name", prompt_name))
        if prompt:
            return {
                "name": prompt_name,
                "system": str(prompt),
            }
    except Exception as e:
        logger.debug(f"Phoenix prompt fetch failed for '{prompt_name}': {e}")
    return None


def register_prompts_with_phoenix():
    """
    Register all prompt templates with Arize Phoenix for versioning and management.
    Call this during application startup.
    """
    try:
        import phoenix as px

        client = px.Client()

        for key, template in PROMPT_TEMPLATES.items():
            try:
                client.create_prompt(
                    name=template["name"],
                    prompt_description=f"Fintech RAG - {key}",
                    template=template["system"],
                )
                logger.info(f"Registered prompt '{template['name']}' with Phoenix.")
            except Exception as e:
                # Prompt may already exist
                logger.debug(f"Prompt '{template['name']}' registration: {e}")

        logger.info(f"Registered {len(PROMPT_TEMPLATES)} prompts with Phoenix.")
    except ImportError:
        logger.warning("Phoenix not installed. Prompts registered locally only.")
    except Exception as e:
        logger.warning(f"Phoenix prompt registration failed: {e}")
