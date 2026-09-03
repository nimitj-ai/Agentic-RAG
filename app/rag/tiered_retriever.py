import logging
from typing import List, Dict, Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.prompt_parser import PromptParser, ParsedPrompt
from app.repositories.document_repository import DocumentRepository

logger = logging.getLogger(__name__)


class TieredRetriever:
    """Orchestrates multi-tiered retrieval (Explicit Mentions -> Conversation Docs -> Global KB)."""

    def __init__(self, retriever_service: Any):
        """
        Args:
            retriever_service: The underlying vector store retriever service (e.g. Milvus/Chroma retriever).
        """
        self.retriever = retriever_service

    async def retrieve(
        self,
        session: AsyncSession,
        prompt: str,
        conversation_id: Optional[str] = None,
        top_k: int = 5,
        score_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Executes tiered retrieval and returns formatted context and source metadata."""
        # 1. Fetch available filenames in current conversation for mention parsing
        conv_docs = []
        if conversation_id:
            conv_docs = await DocumentRepository.get_documents_by_conversation(session, conversation_id)
        
        available_filenames = [doc.file_name for doc in conv_docs if doc.ingestion_status == "completed"]

        # 2. Parse prompt for mentions (@file, "this report", etc.)
        parsed_prompt: ParsedPrompt = PromptParser.parse(prompt, available_filenames=available_filenames)
        query = parsed_prompt.cleaned_prompt or prompt

        results: List[Dict[str, Any]] = []
        retrieval_source = "none"

        # --- STEP 1: EXPLICIT MENTIONS ---
        if parsed_prompt.explicit_filenames:
            logger.info(f"Executing Step 1: Explicit file retrieval for {parsed_prompt.explicit_filenames}")
            results = await self._retrieve_by_filenames(
                query=query,
                filenames=parsed_prompt.explicit_filenames,
                conversation_id=conversation_id,
                top_k=top_k,
            )
            if results:
                retrieval_source = "explicit_mention"

        # --- STEP 2: CONVERSATION DOCUMENTS ---
        if not results and conversation_id and available_filenames:
            logger.info(f"Executing Step 2: Conversation retrieval for conv_id={conversation_id}")
            results = await self._retrieve_by_conversation(
                query=query,
                conversation_id=conversation_id,
                top_k=top_k,
            )
            if results:
                retrieval_source = "conversation"

        # --- STEP 3: GLOBAL KB FALLBACK ---
        if not results or (results and self._max_score(results) < score_threshold):
            logger.info("Executing Step 3: Global Knowledge Base fallback search")
            global_results = await self._retrieve_global(query=query, top_k=top_k)
            
            if global_results:
                if not results:
                    results = global_results
                    retrieval_source = "global"
                else:
                    # Merge conversation and global results with reranking boost for conversation docs
                    results = self._rerank_and_merge(
                        conv_results=results,
                        global_results=global_results,
                        top_k=top_k,
                        boost_factor=1.25,
                    )
                    retrieval_source = "hybrid"

        return {
            "query": query,
            "parsed_prompt": parsed_prompt,
            "retrieval_source": retrieval_source,
            "results": results,
        }

    async def _retrieve_by_filenames(
        self, query: str, filenames: List[str], conversation_id: Optional[str], top_k: int
    ) -> List[Dict[str, Any]]:
        """Queries vector store filtered by specific filenames."""
        filter_expr = f'filename in {filenames}'
        if hasattr(self.retriever, "search_chunks"):
            return self.retriever.search_chunks(query=query, limit=top_k, filter_expr=filter_expr)
        elif hasattr(self.retriever, "search"):
            res = self.retriever.search(query=query, filter_expr=filter_expr, top_k=top_k)
            return await res if hasattr(res, "__await__") else res
        return []

    async def _retrieve_by_conversation(
        self, query: str, conversation_id: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """Queries vector store filtered by conversation_id."""
        filter_expr = f'conversation_id == "{conversation_id}"'
        if hasattr(self.retriever, "search_chunks"):
            return self.retriever.search_chunks(query=query, limit=top_k, filter_expr=filter_expr)
        elif hasattr(self.retriever, "search"):
            res = self.retriever.search(query=query, filter_expr=filter_expr, top_k=top_k)
            return await res if hasattr(res, "__await__") else res
        return []

    async def _retrieve_global(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Queries vector store for global KB chunks (conversation_id IS NULL or 'global')."""
        filter_expr = 'conversation_id == "global" or conversation_id == ""'
        if hasattr(self.retriever, "search_chunks"):
            return self.retriever.search_chunks(query=query, limit=top_k, filter_expr=filter_expr)
        elif hasattr(self.retriever, "search"):
            res = self.retriever.search(query=query, filter_expr=filter_expr, top_k=top_k)
            return await res if hasattr(res, "__await__") else res
        return []

    def _max_score(self, results: List[Dict[str, Any]]) -> float:
        """Returns the highest score among results."""
        if not results:
            return 0.0
        return max(res.get("score", 0.0) for res in results)

    def _rerank_and_merge(
        self,
        conv_results: List[Dict[str, Any]],
        global_results: List[Dict[str, Any]],
        top_k: int,
        boost_factor: float = 1.25,
    ) -> List[Dict[str, Any]]:
        """Merges results, boosting similarity score for conversation-scoped items."""
        boosted: List[Dict[str, Any]] = []

        for res in conv_results:
            item = dict(res)
            item["score"] = item.get("score", 0.0) * boost_factor
            item["is_conversation_doc"] = True
            boosted.append(item)

        for res in global_results:
            item = dict(res)
            item["is_conversation_doc"] = False
            boosted.append(item)

        # Sort by updated boosted score descending
        boosted.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return boosted[:top_k]
