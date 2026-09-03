"""
CrewAI 3-Agent Crew for Fintech RAG query processing.

Agents:
  1. Query Analyzer   — Understands the user question and decides retrieval strategy
  2. Retrieval Specialist — Executes the chosen retrieval strategy using custom tools
  3. Response Synthesizer — Generates the final answer with citations

This replaces the LangGraph-based RAGAgent query pipeline.
The LangGraph ingestion pipeline remains unchanged.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

from crewai import Agent, Crew, Task, Process
from app.agents.tools import (
    VectorSearchTool,
    HybridSearchTool,
    GraphTraversalTool,
    RerankerTool,
)
from app.Knowledge_graph.graph import KnowledgeGraph
from app.rag.reranker import CrossEncoderReranker
from app.infrastructure.llm.factory import create_llm_client
from app.core.settings import Settings

logger = logging.getLogger(__name__)


class FintechRAGCrew:
    """
    CrewAI-based agentic RAG pipeline with 3 specialized agents.
    Replaces the LangGraph RAGAgent for query processing.
    """

    def __init__(self, kg: KnowledgeGraph | None = None):
        self.kg = kg or KnowledgeGraph()
        self.llm_client = create_llm_client()
        self.reranker = CrossEncoderReranker()

        # Initialize tools with knowledge graph reference
        self.vector_tool = VectorSearchTool(kg=self.kg)
        self.hybrid_tool = HybridSearchTool(kg=self.kg)
        self.graph_tool = GraphTraversalTool(kg=self.kg)
        self.reranker_tool = RerankerTool(reranker=self.reranker)

        # Fix for LiteLLM inside Docker connecting to Ollama on host
        if Settings.OLLAMA_BASE_URL:
            os.environ["OLLAMA_API_BASE"] = Settings.OLLAMA_BASE_URL

        # Build agents
        self._build_agents()

    def _get_llm_config(self) -> str:
        """Return the LLM string for CrewAI agent configuration."""
        provider = Settings.LLM_PROVIDER.lower()
        if provider == "ollama":
            return f"ollama/{Settings.OLLAMA_MODEL}"
        elif provider == "groq":
            return f"groq/{Settings.GROQ_MODEL}"
        return f"ollama/{Settings.OLLAMA_MODEL}"

    def _build_agents(self):
        """Create the 3 specialized agents."""
        llm = self._get_llm_config()

        self.query_analyzer = Agent(
            role="Query Analyzer",
            goal=(
                "Analyze the user's financial question and determine the optimal "
                "retrieval strategy: 'vector' for general market facts, 'hybrid' for specific "
                "tickers/companies/regulations, or 'graph_traversal' for complex multi-hop reasoning."
            ),
            backstory=(
                "You are an expert financial query classifier with deep knowledge "
                "of markets and terminology. You understand when a question requires "
                "simple semantic search vs. structured knowledge graph traversal."
            ),
            verbose=False,
            allow_delegation=False,
            llm=llm,
        )

        self.retrieval_specialist = Agent(
            role="Retrieval Specialist",
            goal=(
                "Execute the recommended retrieval strategy to find the most "
                "relevant financial information from the knowledge base. Use the "
                "appropriate search tool and then re-rank results for quality."
            ),
            backstory=(
                "You are a financial information retrieval expert. You know how "
                "to use vector search for broad queries, hybrid search for specific "
                "terms, and graph traversal for relationship questions. You always "
                "re-rank results to ensure the most relevant information surfaces first."
            ),
            verbose=False,
            allow_delegation=False,
            tools=[
                self.vector_tool,
                self.hybrid_tool,
                self.graph_tool,
                self.reranker_tool,
            ],
            llm=llm,
        )

        self.response_synthesizer = Agent(
            role="Response Synthesizer",
            goal=(
                "Synthesize a professional, accurate financial response based on "
                "the retrieved context. Include proper citations referencing source "
                "documents. Never hallucinate — if the context doesn't contain the "
                "answer, say so clearly."
            ),
            backstory=(
                "You are a financial intelligence AI assistant. You produce highly "
                "accurate, well-structured answers with proper source citations. "
                "You cite sources as [Source 1], [Source 2] etc."
            ),
            verbose=False,
            allow_delegation=False,
            llm=llm,
        )

    def run(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] = None,
        conv_summary: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute the 3-agent crew pipeline for a fintech query.

        Returns:
            Dict with keys: answer, retrieval_strategy, citations, context
        """
        history_str = ""
        if chat_history:
            recent = chat_history[-4:]
            history_str = "\n".join(
                f"{msg['role']}: {msg['content']}" for msg in recent
            )

        summary_str = json.dumps(conv_summary or {}, indent=2)

        # Task 1: Analyze the query
        analyze_task = Task(
            description=(
                f"Analyze this financial question and determine the best retrieval strategy.\n\n"
                f"Question: {question}\n\n"
                f"Conversation History:\n{history_str}\n\n"
                f"Conversation Summary:\n{summary_str}\n\n"
                f"Choose one strategy:\n"
                f"- 'vector': for general financial facts and market summaries\n"
                f"- 'hybrid': for queries mentioning specific tickers, regulations, or financial metrics\n"
                f"- 'graph_traversal': for complex multi-hop questions about corporate structures or relationships\n\n"
                f"Return ONLY a JSON object: {{\"strategy\": \"...\", \"reasoning\": \"...\", \"search_query\": \"...\"}}"
            ),
            expected_output="A JSON object with strategy, reasoning, and search_query.",
            agent=self.query_analyzer,
        )

        # Task 2: Retrieve information
        retrieve_task = Task(
            description=(
                f"Based on the query analysis, retrieve relevant financial information.\n\n"
                f"Original question: {question}\n\n"
                f"Use the recommended search tool to find relevant information. "
                f"Then use the rerank_results tool to re-rank the results by relevance. "
                f"Return the final retrieved context as a JSON list of relevant text snippets."
            ),
            expected_output="A JSON list of relevant retrieved text snippets with source metadata.",
            agent=self.retrieval_specialist,
            context=[analyze_task],
        )

        # Task 3: Synthesize response
        synthesize_task = Task(
            description=(
                f"Using the retrieved context, synthesize a professional financial answer.\n\n"
                f"Question: {question}\n\n"
                f"Conversation History:\n{history_str}\n\n"
                f"Rules:\n"
                f"1. Base your answer STRICTLY on the retrieved context\n"
                f"2. Include citations as [Source 1], [Source 2], etc.\n"
                f"3. If the context doesn't contain the answer, say so clearly\n"
                f"4. Be financially accurate and professional\n\n"
                f"Return the answer as plain text with citations."
            ),
            expected_output="A professional financial answer with source citations.",
            agent=self.response_synthesizer,
            context=[retrieve_task],
        )

        # Create and run the crew
        crew = Crew(
            agents=[
                self.query_analyzer,
                self.retrieval_specialist,
                self.response_synthesizer,
            ],
            tasks=[analyze_task, retrieve_task, synthesize_task],
            process=Process.sequential,
            verbose=False,
        )

        try:
            result = crew.kickoff()

            # Extract the final answer
            answer = str(result)

            # Parse strategy from first task result
            strategy = "hybrid"  # default
            try:
                if hasattr(result, "tasks_output") and result.tasks_output:
                    first_output = str(result.tasks_output[0])
                    if "vector" in first_output.lower() and "graph" not in first_output.lower():
                        strategy = "vector"
                    elif "graph" in first_output.lower():
                        strategy = "graph_traversal"
                    else:
                        strategy = "hybrid"
            except Exception:
                pass

            return {
                "answer": answer,
                "retrieval_strategy": strategy,
                "citations": [],  # Citations are embedded in the answer text
                "success": True,
            }
        except Exception as e:
            logger.error(f"CrewAI pipeline error: {e}", exc_info=True)
            # Fallback to direct LLM call
            return self._fallback_response(question, chat_history)

    def _fallback_response(
        self, question: str, chat_history: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Fallback: direct retrieval + LLM if CrewAI fails."""
        logger.info("Using fallback direct retrieval pipeline.")
        try:
            # Simple vector search
            results = self.kg.search_chunks(question, limit=3)
            context_parts = []
            for r in (results[0] if results and isinstance(results[0], list) else results):
                data = r if isinstance(r, dict) else (r.entity if hasattr(r, "entity") else {})
                text = data.get("chunk_text") or data.get("text", "")
                if text:
                    context_parts.append(text[:500])

            context_str = "\n".join(f"- {c}" for c in context_parts) if context_parts else "No context available."

            system_prompt = (
                "You are a financial intelligence AI assistant. "
                "Answer based STRICTLY on the provided context. "
                "Include [Source] citations where applicable."
            )
            user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

            answer = self.llm_client.chat(system_prompt=system_prompt, user_prompt=user_prompt)

            return {
                "answer": answer,
                "retrieval_strategy": "vector",
                "citations": [],
                "success": True,
            }
        except Exception as e:
            logger.error(f"Fallback response also failed: {e}")
            return {
                "answer": "An error occurred while processing your question. Please try again.",
                "retrieval_strategy": "vector",
                "citations": [],
                "success": False,
            }
