"""
Contextual enrichment node for the ingestion pipeline.
Adds Anthropic-style contextual prefixes to chunks before embedding.
"""
import logging

from app.rag.chunker_ import Chunker
from app.infrastructure.llm.factory import create_llm_client

logger = logging.getLogger(__name__)

chunker = Chunker()


def context_node(state: dict) -> dict:
    """
    Ingestion pipeline node: enrich chunks with contextual prefixes.
    This implements Anthropic's 'Contextual Retrieval' pattern.
    """
    chunks = state.get("chunks", [])
    full_text = state.get("text", "")
    doc_id = state.get("document_id", "unknown")

    if not chunks:
        logger.warning("No chunks to contextualize.")
        return state

    try:
        llm_client = create_llm_client()
        enriched_chunks = chunker.add_contextual_prefix(
            chunks=chunks,
            full_document_text=full_text,
            document_title=doc_id,
            llm_client=llm_client,
        )
        state["chunks"] = enriched_chunks
        logger.info(f"Contextual enrichment complete: {len(enriched_chunks)} chunks enriched.")
    except Exception as e:
        logger.warning(f"Contextual enrichment failed, using unenriched chunks: {e}")

    return state
