import logging
from app.workflow.state import IngestionState  # REUSED
from app.Knowledge_graph.extractor import KnowledgeExtractor  # REUSED
from app.Knowledge_graph.models import ExtractedGraph

logger = logging.getLogger(__name__)
extractor = KnowledgeExtractor()  # REUSED


def extractor_node(state: IngestionState):  # UPDATED
    try:
        # LLM extraction can exceed rate limits on large PDFs (e.g. Groq 12k TPM)
        # To avoid blocking the whole pipeline, we catch exceptions.
        # Alternatively, we could extract chunk by chunk with sleep, but that delays UX.
        extracted_graph = extractor.extract(state["text"][:15000]) # Pass first ~15k chars to limit token size
    except Exception as e:
        logger.warning(f"LLM Extraction failed (Rate Limit or Size): {e}. Falling back to empty graph.")
        extracted_graph = ExtractedGraph(entities=[], relationships=[])
        
    state["extracted_graph"] = extracted_graph  # NEW
    return state  # NEW

