"""
Cross-encoder re-ranker for refining retrieval results.
Uses sentence-transformers CrossEncoder to score (query, document) pairs
and return top-k results sorted by relevance.
"""
import logging
from typing import Any, Dict, List, Optional

from app.core.settings import Settings

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Re-ranks retrieved documents using a cross-encoder model."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or Settings.RERANKER_MODEL
        self._model = None

    def _get_model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
                logger.info(f"CrossEncoder re-ranker loaded: {self.model_name}")
            except ImportError:
                logger.error(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
                raise
        return self._model

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
        text_key: str = "content",
    ) -> List[Dict[str, Any]]:
        """
        Re-rank documents based on cross-encoder relevance scores.

        Args:
            query: The user query string.
            documents: List of document dicts, each containing a text field.
            top_k: Number of top results to return.
            text_key: Key in each document dict containing the text content.

        Returns:
            Top-k documents sorted by relevance score (descending),
            each enriched with a 'rerank_score' field.
        """
        if not documents:
            return []

        model = self._get_model()

        # Prepare (query, document_text) pairs
        pairs = []
        valid_docs = []
        for doc in documents:
            text = doc.get(text_key, "")
            if not text and isinstance(doc, dict):
                # Try common alternative keys
                text = doc.get("chunk_text", doc.get("text", ""))
            if text:
                pairs.append((query, text))
                valid_docs.append(doc)

        if not pairs:
            return documents[:top_k]

        # Score all pairs
        try:
            scores = model.predict(pairs)
        except Exception as e:
            logger.error(f"Re-ranking failed: {e}")
            return documents[:top_k]

        # Attach scores and sort
        for doc, score in zip(valid_docs, scores):
            doc["rerank_score"] = float(score)

        valid_docs.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        logger.info(
            f"Re-ranked {len(valid_docs)} documents. "
            f"Top score: {valid_docs[0].get('rerank_score', 0):.4f}"
        )

        return valid_docs[:top_k]
