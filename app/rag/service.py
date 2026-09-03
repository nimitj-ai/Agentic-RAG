"""
RAG Service — Orchestrates query processing using CrewAI agents.
Replaces the LangGraph-based query pipeline while keeping the same
external interface (process_query method).
"""
import logging
import json
from typing import Any, Dict, List, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.Knowledge_graph.graph import KnowledgeGraph
from app.infrastructure.llm.factory import create_llm_client
from app.services.memory_service import hybrid_memory_manager
from app.rag.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class RAGAgent:
    """
    Agentic RAG pipeline using CrewAI for query processing.
    Falls back to direct retrieval + LLM if CrewAI is unavailable.
    """

    def __init__(self, kg: KnowledgeGraph | None = None):
        self.kg = kg or KnowledgeGraph()
        self.llm_client = create_llm_client()
        self.reranker = CrossEncoderReranker()
        self.crew = None
        self._init_crew()

    def _init_crew(self):
        """Initialize the CrewAI crew. Gracefully handle import failures."""
        try:
            from app.agents.crew import FintechRAGCrew
            self.crew = FintechRAGCrew(kg=self.kg)
            logger.info("CrewAI FintechRAGCrew initialized successfully.")
        except ImportError as e:
            logger.warning(
                f"CrewAI not available, using fallback pipeline: {e}. "
                "Install with: pip install crewai"
            )
            self.crew = None
        except Exception as e:
            logger.warning(f"CrewAI initialization failed, using fallback: {e}")
            self.crew = None

    async def process_query(
        self, session: AsyncSession, question: str, conversation_id: str = "default"
    ) -> Dict[str, Any]:
        """
        Process user query asynchronously.
        Uses CrewAI agents if available, otherwise falls back to direct retrieval.
        Instruments execution as a Phoenix trace span.
        """
        from app.infrastructure.observability.phoenix_tracer import get_tracer
        tracer = get_tracer()

        if tracer:
            with tracer.start_as_current_span("agentic_rag.process_query") as span:
                span.set_attribute("input.value", question)
                span.set_attribute("session_id", conversation_id)

                result_data = await self._execute_query(session, question, conversation_id)

                span.set_attribute("output.value", result_data.get("answer", ""))
                span.set_attribute("rag.retrieval_strategy", result_data.get("retrieval_strategy", "vector"))
                return result_data
        else:
            return await self._execute_query(session, question, conversation_id)

    async def _execute_query(
        self, session: AsyncSession, question: str, conversation_id: str
    ) -> Dict[str, Any]:
        # 1. Fetch memory context via Hybrid Memory Manager (Redis Cache -> PostgreSQL)
        mem_context = await hybrid_memory_manager.get_context(session, conversation_id)
        chat_history = mem_context.get("history", [])
        conv_summary = mem_context.get("summary", {})

        # 2. Run the query through CrewAI or fallback
        if self.crew:
            result = self._run_crewai(question, chat_history, conv_summary)
        else:
            result = self._run_fallback(question, chat_history, conv_summary)

        final_answer = result.get("answer", "")
        strategy = result.get("retrieval_strategy", "vector")
        citations = result.get("citations", [])

        # 3. Write-Through: Save new turn to PostgreSQL and update Redis cache
        await hybrid_memory_manager.add_turn(
            session, conversation_id, question, final_answer
        )

        return {
            "conversation_id": conversation_id,
            "question": question,
            "answer": final_answer,
            "retrieval_strategy": strategy,
            "citations": citations,
            "success": result.get("success", True),
        }

    def _run_crewai(
        self,
        question: str,
        chat_history: List[Dict[str, Any]],
        conv_summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute the CrewAI 3-agent pipeline."""
        try:
            return self.crew.run(
                question=question,
                chat_history=chat_history,
                conv_summary=conv_summary,
            )
        except Exception as e:
            logger.error(f"CrewAI execution failed, using fallback: {e}")
            return self._run_fallback(question, chat_history, conv_summary)

    def _run_fallback(
        self,
        question: str,
        chat_history: List[Dict[str, Any]],
        conv_summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Fallback pipeline: direct vector search → re-rank → LLM synthesis.
        Used when CrewAI is unavailable or fails.
        """
        try:
            # Step 1: Retrieve chunks
            raw_results = self.kg.search_chunks(question, limit=8)
            results = raw_results[0] if (
                raw_results and isinstance(raw_results, list)
                and raw_results and isinstance(raw_results[0], list)
            ) else raw_results

            context = []
            citations = []
            for r in results:
                if hasattr(r, "entity"):
                    data = r.entity
                elif isinstance(r, dict) and "entity" in r:
                    data = r["entity"]
                elif isinstance(r, dict):
                    data = r
                else:
                    continue

                chunk_text = data.get("chunk_text") or data.get("text", "")
                doc_id = data.get("document_id") or data.get("doc_id", "unknown")
                chunk_id = data.get("chunk_id", "")
                score = data.get("score", 0.0)
                metadata = data.get("metadata", {})

                if chunk_text:
                    context.append({
                        "content": chunk_text,
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "score": score,
                    })
                    citations.append({
                        "doc_id": doc_id,
                        "doc_name": metadata.get("file_name", doc_id),
                        "page_number": metadata.get("page_number"),
                        "chunk_id": chunk_id,
                        "relevance_score": score,
                    })

            # Step 2: Re-rank
            if context and len(context) > 1:
                try:
                    context = self.reranker.rerank(question, context, top_k=5)
                except Exception as e:
                    logger.warning(f"Re-ranking failed, using original order: {e}")

            # Step 3: Generate response via LLM
            if not context:
                return {
                    "answer": "I could not find any relevant information in the knowledge base.",
                    "retrieval_strategy": "vector",
                    "citations": [],
                    "success": True,
                }

            top_context = context[:3]
            context_lines = []
            total_len = 0
            max_context_chars = 2500

            for i, c in enumerate(top_context):
                text = c.get("content", "")
                if total_len + len(text) > max_context_chars:
                    remaining = max_context_chars - total_len
                    if remaining > 50:
                        context_lines.append(f"[Source {i+1}]: {text[:remaining]}...")
                    break
                context_lines.append(f"[Source {i+1}]: {text}")
                total_len += len(text)

            context_str = "\n".join(context_lines)
            recent_history = (chat_history or [])[-2:]

            system_prompt = (
                "You are a clinical intelligence AI assistant.\n"
                "Synthesize an accurate, professional medical answer based STRICTLY on the provided context.\n"
                "Reference sources as [Source 1], [Source 2], etc.\n"
                "Do not hallucinate. If the context does not contain the answer, say so clearly.\n\n"
                "--- CONVERSATION SUMMARY ---\n"
                f"{json.dumps(conv_summary or {}, indent=2)}\n\n"
                "--- RECENT MESSAGES ---\n"
                f"{json.dumps(recent_history, indent=2)}\n"
            )

            user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

            answer = self.llm_client.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

            return {
                "answer": answer,
                "retrieval_strategy": "vector",
                "citations": citations[:5],
                "success": True,
            }
        except Exception as e:
            logger.error(f"Fallback pipeline error: {e}", exc_info=True)
            return {
                "answer": "An error occurred while processing your question.",
                "retrieval_strategy": "vector",
                "citations": [],
                "success": False,
            }


# Global singleton
rag_agent = RAGAgent()
