# Complete System Architecture & Technical Onboarding Guide: Bloombrain
  
> **Repository:** `backend_bloombrain`  
> **Core Stack:** Python 3.13, FastAPI, LangGraph, DSPy, Milvus (Lite & Server), Azure OpenAI, SQLAlchemy (Async PostgreSQL), Pydantic v2, Langfuse.

---

## Part 1 — High-Level Architecture

### Overall Purpose
**Bloombrain** is an enterprise-grade **Knowledge Graph-Augmented Generation (KG-RAG)** backend system. It combines unstructured text document ingestion, structured domain ontology extraction, hybrid vector/graph persistence, and multi-strategy retrieval-augmented generation for domain-specific intelligence (specifically configured for Women's Wellness & Health Intelligence).

### Major Architectural Patterns
1. **Graph-Based Workflow Orchestration (LangGraph):** Both document ingestion and user query RAG pipelines are modeled as stateful, compiled Directed Acyclic Graphs (DAGs) using LangGraph.
2. **Ports and Adapters / Hexagonal Architecture:** Storage clients, vector database operations, message queues, and LLM backends interact via strict interface abstraction layers (e.g. `ControlTablePort`, `MessageQueueReceiver`, `StorageClient`, `BaseVectorStore`).
3. **Domain-Driven Ontology-Guided Extraction:** Structured entity/relationship extraction is governed by a declarative YAML ontology (`config/ontology.yaml`) compiled into programmatic Pydantic schemas and DSPy signatures.
4. **Asynchronous Task Queue & Event-Driven Workers:** Document processing is completely asynchronous. The REST API accepts file uploads instantly (returning HTTP 202 with a Job ID), while transport-agnostic background workers drain queues, execute graph pipelines, and update state in Postgres.
5. **Multi-Strategy Hybrid Retrieval:** Combines dense vector similarity search, keyword/attribute filtering, and multi-hop entity graph traversal across Milvus vector collections.

### High-Level System Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                   CLIENT LAYER                                   │
│                     Web UI / Mobile Apps / API Consumers / A2A                   │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ HTTP REST / SSE Stream
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                FASTAPI API LAYER                                 │
│  app/api/router.py -> [ /chat, /ingest, /documents, /conversations, /a2a, /health]│
└──────────────┬────────────────────────────────────────────────────┬──────────────┘
               │ Async Jobs / Context                               │ Query Prep / State
               ▼                                                    ▼
┌───────────────────────────────┐                  ┌───────────────────────────────┐
│   BACKGROUND JOB & WORKER     │                  │      RAG PIPELINE AGENT       │
│  IngestionJobManager          │                  │      (app/rag/service.py)     │
│  IngestionWorker (core.py)    │                  └───────────────┬───────────────┘
└──────────────┬────────────────┘                                  │
               │ Triggers Ingestion                                │ Strategy Routing
               ▼                                                   ▼
┌───────────────────────────────┐                  ┌───────────────────────────────┐
│   INGESTION PIPELINE AGENT    │                  │      RETRIEVAL STRATEGIES     │
│ (app/ingestion/service.py)    │                  │  • Vector Similarity Search   │
└──────────────┬────────────────┘                  │  • Hybrid Entity Search       │
               │ Extract & Embed                   │  • Multi-hop Graph Traversal  │
               ▼                                   └───────────────┬───────────────┘
┌───────────────────────────────┐                                  │ Context & Chunks
│    DSPY KNOWLEDGE EXTRACTOR   │                                  ▼
│  (app/ingestion/dspy_ext.py)  │                  ┌───────────────────────────────┐
└──────────────┬────────────────┘                  │      RESPONSE GENERATOR       │
               │ Extracted Nodes & Edges           │ (app/infrastructure/llm)      │
               ▼                                   └───────────────┬───────────────┘
┌──────────────────────────────────────────────────────────────────┴───────────────┐
│                       KNOWLEDGE GRAPH & STORAGE LAYER                            │
│  ┌───────────────────────────────┐            ┌───────────────────────────────┐  │
│  │    KnowledgeGraph Service     │            │    PostgreSQL Database        │  │
│  │ (app/infrastructure/graph.py) │            │ (Conversations, Jobs, Memory) │  │
│  └──────────────┬────────────────┘            └───────────────────────────────┘  │
│                 │                                                                │
│                 ├─── Azure OpenAI (text-embedding-3-large & gpt-4o / mini)      │
│                 ├─── Milvus Vector Database (Chunks, Entities, Relationships)    │
│                 └─── Langfuse Observability (Tracing & Metrics)                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## Part 2 — Complete Folder Walkthrough

| Folder Path | Purpose & Primary Responsibility | Key Dependent Modules | Dependencies | Impact If Removed |
| :--- | :--- | :--- | :--- | :--- |
| `backend/app/a2a` | Implements the Agent2Agent (A2A) protocol for multi-agent inter-system communication. | `app/api/routes/a2a.py`, `app/rag/service.py` | `app/core/config.py`, `app/schemas/a2a.py` | Removes multi-agent query delegation and collaborative RAG capabilities. |
| `backend/app/api` | Central HTTP interface containing sub-routers (`chat`, `ingestion`, `document`, `conversation`, `a2a`, `health`). | `app/main.py` | All `app/services`, `app/rag`, `app/ingestion`, `app/schemas` | Eliminates all REST API endpoints. |
| `backend/app/background_jobs` | Repository and job manager for document chat jobs. | `app/api/routes/document_chat.py`, `app/main.py` | `app/db`, `app/core` | Removes background tracking for conversation-bound document chat jobs. |
| `backend/app/context` | Session management, chat history state, user memory extraction, and repository persistence. | `app/api/routes/chat.py`, `app/rag/service.py` | `app/db/accessors`, `app/db/models` | Chat state, summary memory, and user turn tracking will break. |
| `backend/app/core` | System-wide configurations, Pydantic data domain models, custom exceptions, and YAML loaders (`ontology.yaml`, `domain_config.yaml`). | Entire codebase | `pydantic`, `pyyaml`, `python-dotenv` | System fails to boot; no configuration or core state definitions exist. |
| `backend/app/db` | Database connection singletons, async SQLAlchemy session factory, DB ORM models, and CRUD accessors. | `app/context`, `app/background_jobs`, `app/services` | `sqlalchemy`, `asyncpg`, `alembic` | Total loss of persistent database state for conversations, jobs, and user memories. |
| `backend/app/infrastructure` | External integrations: Azure OpenAI clients, Milvus vector store client/ORM, Langfuse tracing, storage adapters, MCP adapters. | `app/ingestion`, `app/rag`, `app/services` | `pymilvus`, `openai`, `langfuse` | System loses access to LLMs, vector database, and embeddings. |
| `backend/app/ingestion` | Document ingestion engine: PDF processors, HTML/text chunkers, DSPy extractor, background queue workers, and `IngestionAgent`. | `app/api/routes/ingestion.py`, `app/services` | `app/infrastructure`, `dspy-ai`, `pypdf`, `langgraph` | Complete loss of document processing and Knowledge Graph creation. |
| `backend/app/rag` | RAG query pipeline: `RAGAgent` LangGraph DAG, query classification router, multi-strategy retrievers, response synthesis. | `app/api/routes/chat.py`, `app/a2a` | `app/infrastructure`, `langgraph` | Total loss of intelligent query processing and context-retrieved answering. |
| `backend/app/schemas` | Pydantic request and response schemas for all API payloads. | `app/api`, `app/services` | `pydantic` | API validation breaks. |
| `backend/app/services` | High-level business logic orchestrators: `document_service`, `document_chat_service`, `web_clip_service`. | `app/api/routes` | `app/infrastructure`, `app/ingestion`, `app/db` | Removes business logic glue like instant web URL clipping and document management. |
| `backend/app/utils` | Shared utility modules: logging setup, URL extraction, citation formatters, HTML chunking. | Entire codebase | `beautifulsoup4`, `urllib` | Code duplication, broken logging, and citation formatting failures. |

---

## Part 3 — Important Files Breakdown

### 1. `backend/app/main.py`
- **Purpose:** Entry point for the FastAPI application.
- **Problem Solved:** Configures application lifespan, database connection lifecycle, vector DB initialization, CORS middleware, and mounts all sub-routers.
- **Called By:** Uvicorn / ASGI Server.
- **Calls:** `knowledge_graph.initialize()`, `DatabaseSingleton()`, router inclusion.
- **Key Functions:** `lifespan(app: FastAPI)` manages startup and shutdown cleanups.

### 2. `backend/app/core/config.py`
- **Purpose:** Central settings manager using Pydantic `BaseModel`.
- **Problem Solved:** Loads `.env` environment variables and merges them with YAML ontology configurations into type-safe objects (`AppConfig`, `AzureOpenAIConfig`, `MilvusConfig`, `DSPyConfig`, `SystemConfig`).
- **Called By:** Entire application (`from app.core.config import config`).
- **Key Class:** `AppConfig`.

### 3. `backend/app/core/ontology.py`
- **Purpose:** Schema loader for `config/ontology.yaml`.
- **Problem Solved:** Provides runtime domain specifications for entity types, relationship types, code systems, evidence levels, and guideline sources.
- **Key Class:** `Ontology` singleton object `ontology`.

### 4. `backend/app/core/models.py`
- **Purpose:** Core domain objects and LangGraph state definitions.
- **Problem Solved:** Defines strict Pydantic structures for `IngestionState`, `RAGState`, `ExtractedNode`, `ExtractedRelationship`, `ExtractedGraph`, and `SearchResult`.

### 5. `backend/app/infrastructure/knowledge_graph/graph.py`
- **Purpose:** Knowledge Graph coordinator.
- **Problem Solved:** Bridges high-level graph concepts with underlying Milvus collections and Azure embedding generators. Provides high-level APIs like `ingest_document()`, `search_chunks()`, `hybrid_search()`, and `traverse_graph()`.
- **Key Class:** `KnowledgeGraph` singleton `knowledge_graph`.

### 6. `backend/app/infrastructure/vector_store/milvus_client.py` & `milvus_orm.py`
- **Purpose:** Direct PyMilvus client wrapper and ORM collection manager.
- **Problem Solved:** Manages connection pools to Milvus (Server or Lite), collection schema initialization (`domain_chunks`, `domain_entities`, `domain_relationships`), index creation (HNSW / IVF_FLAT), vector inserts, and search executions.
- **Key Class:** `MilvusClientManager`, `MilvusORMManager`.

### 7. `backend/app/infrastructure/llm/clients.py`
- **Purpose:** Wrappers around Azure OpenAI LLMs.
- **Problem Solved:** Provides standard LLM completion, query routing (`QueryRouter`), and prompt response generation with streaming (`ResponseGenerator`).
- **Key Classes:** `LLMManager`, `QueryRouter`, `ResponseGenerator`.

### 8. `backend/app/ingestion/service.py`
- **Purpose:** LangGraph Ingestion Pipeline Agent (`IngestionAgent`).
- **Problem Solved:** Defines and compiles the 5-node LangGraph DAG that ingests documents end-to-end.
- **Key Class:** `IngestionAgent` singleton `ingestion_agent`.

### 9. `backend/app/ingestion/dspy_extractor.py`
- **Purpose:** DSPy-based entity and relationship extractor (`DSPyKnowledgeExtractor`).
- **Problem Solved:** Uses structured DSPy signatures (`EntityRelationshipExtractionSignature`) to extract domain-compliant nodes and edges from unstructured chunk text.

### 10. `backend/app/ingestion/worker/core.py`
- **Purpose:** Transport-agnostic background ingestion queue worker (`IngestionWorker`).
- **Problem Solved:** Long-running worker loop that polls a queue, locks messages, downloads temporary files, executes `ingestion_agent.ingest_document()`, and manages retry vs DLQ logic.

### 11. `backend/app/rag/service.py`
- **Purpose:** LangGraph RAG Pipeline Agent (`RAGAgent`).
- **Problem Solved:** Models the query lifecycle as a stateful graph that classifies user intent, dynamically routes retrieval, executes vector/hybrid/graph searches, and formats context.
- **Key Class:** `RAGAgent` singleton `rag_agent`.

### 12. `backend/app/api/routes/chat.py`
- **Purpose:** Primary chat interaction endpoint (`POST /chat`).
- **Problem Solved:** Supports both SSE streaming (`text/event-stream`) and synchronous JSON responses. Manages session state, web clip search integration, document chunk search integration, and background tasks (summarization and memory extraction).

---

## Part 4 — Dependency Graph

```
app/main.py
 ├── app/core/config.py
 │    ├── app/core/ontology.py (reads config/ontology.yaml)
 │    └── app/core/domain_config.py (reads config/domain_config.yaml)
 ├── app/api/router/__init__.py
 │    ├── app/api/routes/chat.py
 │    │    ├── app/context/session_manager.py
 │    │    │    └── app/db/accessors/user_memory_accessor.py
 │    │    ├── app/rag/service.py (RAGAgent)
 │    │    │    ├── app/infrastructure/llm/clients.py (QueryRouter, ResponseGenerator)
 │    │    │    └── app/infrastructure/knowledge_graph/graph.py
 │    │    └── app/services/web_clip_service.py
 │    ├── app/api/routes/ingestion.py
 │    │    └── app/ingestion/background_jobs/job_manager.py
 │    │         └── app/ingestion/service.py (IngestionAgent)
 │    │              ├── app/ingestion/document_processor.py
 │    │              ├── app/ingestion/dspy_extractor.py
 │    │              └── app/infrastructure/knowledge_graph/graph.py
 │    └── app/api/routes/a2a.py
 └── app/infrastructure/knowledge_graph/graph.py
      ├── app/infrastructure/embeddings/azure_embeddings.py
      └── app/infrastructure/vector_store/milvus_client.py
           └── app/infrastructure/vector_store/milvus_orm.py
```

---

## Part 5 — Complete Request Lifecycle: `POST /chat`

```
HTTP Client Request (POST /chat)
   │
   ▼
1. app/api/routes/chat.py :: chat(request: ChatRequest)
   │   - Initializes Langfuse trace context
   │   - Checks explicit conversation_id switch via session_manager.switch_conversation()
   │
   ▼
2. app/context/session_manager.py :: add_user_message()
   │   - Persists User message into Postgres DB via SQLAlchemy AsyncSession
   │
   ▼
3. app/context/session_manager.py :: get_chat_context_for_llm()
   │   - Retrieves conversation history summary + last N recent message turns
   │
   ▼
4. app/rag/service.py :: rag_agent.prepare_context(message, history)
   │   │
   │   ├──> classify_and_route_query(state)
   │   │     - Calls query_router.route_query() via Azure OpenAI (gpt-4o-mini)
   │   │     - Returns decision: strategy="hybrid"|"vector"|"graph_traversal", llm="azure2"
   │   │
   │   └──> Executing Retrieval Node (e.g., retrieve_hybrid)
   │         - Calls knowledge_graph.hybrid_search(query, limit=10)
   │         - Generates query embedding via Azure text-embedding-3-large
   │         - Queries Milvus domain_chunks and domain_entities collections
   │         - Formats context items & citations
   │
   ▼
5. app/api/routes/chat.py (Step 1.5 & 1.6 Additional Context Check)
   │   - If active conversation has attached Web Clips or Documents:
   │     Calls knowledge_graph.search_web_clips() or search_document_chunks()
   │     Prepends results to prepared["context"]
   │
   ▼
6. Response Branch (Streaming Path default: stream=True)
   │   - Returns StreamingResponse(event_stream(), media_type="text/event-stream")
   │   - Event Stream iterates over response_generator.stream_response():
   │       * Yields JSON tokens: {"content": "token"}
   │   - On completion:
   │       * Calls session_manager.add_assistant_message() to persist final text
   │       * Spawns asyncio background tasks:
   │            - _maybe_summarize(user_id)
   │            - _maybe_extract_memories(user_id)
   │       * Yields final done event: {"done": true, "citations": [...], ...}
```

---

## Part 6 — Complete Document Ingestion Flow

```
1. HTTP Upload (POST /ingest)
   └── Saved to temporary file system
   └── Submitted to ingestion_job_manager.submit(filename, tmp_path)
   └── API returns HTTP 202 Accepted with job_id

2. IngestionWorker (_process)
   └── Downloads file / receives queue payload
   └── Computes SHA-256 hash to deduplicate against Control DB
   └── Executes ingestion_agent.ingest_document(temp_path)

3. IngestionAgent (LangGraph Execution)
   └── Node 1: load_and_chunk_document
       - document_processor.process_document() parses PDF/TXT
       - chunk_enhancer.enhance_chunks() adds sequence IDs & tokens
   └── Node 2: extract_knowledge
       - knowledge_extractor.extract_from_chunks() calls DSPy
       - Extracts ExtractedNode & ExtractedRelationship based on ontology.yaml
   └── Node 3 & 4: structure_for_milvus & generate_embeddings (Checkpoints)
   └── Node 5: ingest_into_milvus
       - Calls knowledge_graph.ingest_document()

4. KnowledgeGraph Persistence
   └── Generates 3072-dimensional vector embeddings for all text chunks via Azure Embeddings
   └── Inserts text chunks into Milvus collection `domain_chunks`
   └── Inserts extracted entities into Milvus collection `domain_entities`
   └── Inserts extracted relationships into Milvus collection `domain_relationships`

5. Completion
   └── Worker updates DB status to COMPLETED (status=2)
   └── Deletes local temporary files
```

---

## Part 7 — Complete Chat/RAG Flow

```
User Query: "What natural ingredients help with stress and low libido?"
  │
  ▼
API /chat Endpoint
  │
  ▼
RAGAgent.classify_and_route_query
  │ LLM Prompt: Analyzes intent against ontology
  ▼
Decision: strategy = "graph_traversal", llm_choice = "azure2"
  │
  ▼
RAGAgent.traverse_graph
  │ 1. Extract query entities ("stress", "libido")
  │ 2. Find starting entity nodes in Milvus `domain_entities` collection
  │ 3. Perform 2-hop graph traversal using `domain_relationships`
  │ 4. Fetch associated text chunks connected to discovered entities
  ▼
Context Aggregation & Citation Formatting
  │ Context: [Chunk #12: Ashwagandha reduces cortisol..., Entity: Shilajit (Ingredient)]
  │ Citations: ["[doc_102, chunk_12]", "[entity_shilajit]"]
  ▼
ResponseGenerator.stream_response
  │ Constructs system prompt with context + user conversation history + domain disclaimers
  │ Calls Azure OpenAI GPT-4o-mini / GPT-4o API
  ▼
Token Streaming to Client via SSE
```

---

## Part 8 — LangGraph Workflow Details

### 1. Ingestion Pipeline Graph (`IngestionState`)
- **State Object:** `IngestionState` (`doc_path`, `doc_title`, `doc_id`, `chunks`, `extracted_graph`, `status`, `error`).
- **Entry Point:** `load_and_chunk_document`
- **Edges:** Sequential: `load_and_chunk_document` → `extract_knowledge` → `structure_for_milvus` → `generate_embeddings` → `ingest_into_milvus` → `END`.

```
[START]
  │
  ▼
(load_and_chunk_document)
  │
  ▼
(extract_knowledge)
  │
  ▼
(structure_for_milvus)
  │
  ▼
(generate_embeddings)
  │
  ▼
(ingest_into_milvus)
  │
  ▼
 [END]
```

### 2. RAG Query Pipeline Graph (`RAGState`)
- **State Object:** `RAGState` (`question`, `chat_history`, `context`, `citations`, `retrieval_strategy`, `llm_choice`, `final_answer`).
- **Entry Point:** `classify_and_route_query`
- **Conditional Routing Function:** `_route_retrieval(state) -> str` returns `state.retrieval_strategy`.
- **Target Nodes:** `retrieve_vector`, `retrieve_hybrid`, or `traverse_graph`. All converge into `generate_response` → `END`.

```
                  [START]
                     │
                     ▼
        (classify_and_route_query)
                     │
         ┌───────────┼───────────┐
  "vector"│   "hybrid"│           │"graph_traversal"
         ▼           ▼           ▼
  (retrieve_vec)(retrieve_hyb)(traverse_graph)
         └───────────┬───────────┘
                     │
                     ▼
            (generate_response)
                     │
                     ▼
                   [END]
```

---

## Part 9 — Data Flow Transformations

### Ingestion Pipeline Data Transformation

$$\text{PDF / File} \xrightarrow{\text{Processor}} \text{Document Dict} \xrightarrow{\text{Chunker}} [\text{Text Chunks}] \xrightarrow{\text{DSPy LLM}} \text{ExtractedGraph} \{\text{Nodes}, \text{Rels}\}$$

$$\xrightarrow{\text{Azure Embeddings}} \text{Vector Arrays } (3072\text{-dim}) \xrightarrow{\text{Milvus ORM}} \text{Milvus Collections } (\text{chunks}, \text{entities}, \text{rels})$$

### Query Pipeline Data Transformation

$$\text{User Query String} \xrightarrow{\text{Query Router}} (\text{Strategy}, \text{LLM Model}) \xrightarrow{\text{Azure Embeddings}} \text{Query Vector } (3072\text{-dim})$$

$$\xrightarrow{\text{Milvus Search}} [\text{Raw Search Results}] \xrightarrow{\text{Formatter}} [\text{Context Dicts}] + [\text{Citations}]$$

$$\xrightarrow{\text{Prompt Builder}} \text{Augmented Prompt} \xrightarrow{\text{LLM Streaming}} \text{SSE Tokens} \xrightarrow{\text{Session Manager}} \text{Postgres Message Record}$$

---

## Part 10 — External Services & Integration Architecture

| Service | Component / Library | Purpose in Bloombrain | Failure & Fallback Handling |
| :--- | :--- | :--- | :--- |
| **Azure OpenAI** | `AzureOpenAIConfig` (`app/infrastructure/llm`) | Primary text generation (`gpt-4o-2`, `gpt-4o-mini`) and dense embeddings (`text-embedding-3-large`). | Configurable retries; secondary deployment fallback (`azure_openai_2`); OpenAI direct fallback (`OpenAIConfig`). |
| **Milvus DB** | PyMilvus ORM (`app/infrastructure/vector_store`) | Vector database storing chunks, entities, and relationship graphs with vector indices (HNSW). | Supports both Milvus Server (production) and Milvus Lite (local file-based `./milvus_lite.db`) fallback mode. |
| **PostgreSQL** | SQLAlchemy Async (`app/db`, `app/context`) | Persistent store for session state, chat messages, user summary memory, and background ingestion job states. | Async retries; soft degradation (logs error while server attempts to start). |
| **DSPy** | `dspy-ai` (`app/ingestion/dspy_extractor.py`) | Declarative, prompt-optimized structured entity and relationship extraction. | Catch-all fallback to regex pattern extraction (`domain_config.py`). |
| **Langfuse** | `langfuse` (`app/infrastructure/observability`) | End-to-end telemetry, tracing, cost monitoring, and LLM call analytics. | Gracefully disabled if `LANGFUSE_ENABLED=false` or if keys are missing. |

---

## Part 11 — Configuration Architecture

Configuration in Bloombrain follows a hierarchical 3-layer pattern:

```
                  ┌───────────────────────────────┐
                  │    Environment Variables      │
                  │            (.env)             │
                  └───────────────┬───────────────┘
                                  │ Overrides
                                  ▼
 ┌────────────────────────┐  ┌────────────────────────┐
 │   config/ontology.yaml │  │ config/domain_config.y │
 │  (Taxonomy & Entities) │  │  (Prompts & Patterns)  │
 └───────────┬────────────┘  └───────────┬────────────┘
             │ Reads                     │ Reads
             └────────────┬──────────────┘
                          ▼
             ┌────────────────────────┐
             │    app.core.config     │
             │   (AppConfig Engine)   │
             └────────────┬──────────────┘
                          │ Exposes singleton `config`
                          ▼
             ┌────────────────────────┐
             │ Entire Application Code│
             └────────────────────────┘
```

---

## Part 12 — Application Startup Sequence

```
1. Invocation: uvicorn app.main:app --host 0.0.0.0 --port 4003

2. Python Import Phase:
   - Module app.main is imported.
   - Global singletons instantiated: config, ontology, domain_config, knowledge_graph, rag_agent, ingestion_agent, session_manager.

3. FastAPI Application Creation:
   - app = FastAPI(..., lifespan=lifespan)
   - CORS Middleware mounted.
   - Central Router (api_router) mounted with all sub-routes.

4. Lifespan Event Execution (lifespan context manager):
   a. logger.info("Initializing Bloomin Intelligence System...")
   b. knowledge_graph.initialize():
      - Connects to Milvus (Server URI or Lite DB).
      - Checks/creates collections: domain_chunks, domain_entities, domain_relationships.
      - Loads collections into Milvus memory.
   c. DatabaseSingleton() initialized:
      - Creates async SQLAlchemy engine pool for PostgreSQL.
   d. Server enters READY state and begins listening for HTTP requests.
```

---

## Part 13 — Error Handling & Resiliency

1. **Custom Exception Hierarchy (`app/core/exceptions.py`):**
   - `BloombrainException` (Base)
   - `PermanentError` (Non-retryable ingestion failures like corrupted file format) → Sent to Dead Letter Queue (DLQ).
   - `TransientError` (Temporary API rate limits, network blips) → Triggers worker exponential backoff retry.
2. **Worker Retry & DLQ Logic (`app/ingestion/worker/core.py`):**
   - Up to `MAX_RETRIES = 3`. Sends `nack()` for transient errors; sends `reject()` to DLQ for permanent errors.
3. **Graph Fallback Mechanisms (`app/rag/service.py`):**
   - If `traverse_graph` fails to find entities or encounters a traversal error, it automatically catches the exception and falls back to standard `retrieve_vector`.
4. **Graceful Startup Degradation (`app/main.py`):**
   - If Milvus or PostgreSQL fails during startup, the server still boots up, logging an error, allowing health checks to run while reporting component degradation.

---

## Part 14 — End-to-End Execution Example

### Scenario
1. User uploads `wellness_manual.pdf`.
2. User asks: *"What natural adaptogens help with fatigue?"*

### Trace: Step-by-Step

```
[DOCUMENT UPLOAD]
Client POST /ingest (wellness_manual.pdf)
 ├── Saved to /tmp/wellness_manual.pdf
 ├── Job ID generated: "job_987654" -> Returned (HTTP 202)
 └── Worker picks up job:
      ├── document_processor parses 15 pages -> 22 text Chunks
      ├── DSPy extracts 12 Entities (e.g. Ashwagandha [Ingredient], Fatigue [Symptom])
          and 8 Relationships (Ashwagandha ALLEVIATES_SYMPTOM Fatigue)
      ├── Azure Embeddings computes 22 vectors (3072-dim)
      └── Milvus stores chunks in `domain_chunks`, entities in `domain_entities`

[CHAT QUERY]
Client POST /chat (message="What natural adaptogens help with fatigue?")
 ├── session_manager saves user message to Postgres
 ├── rag_agent.classify_and_route_query calls gpt-4o-mini
      └── Strategy selected: "hybrid", Model selected: "azure2"
 ├── rag_agent.retrieve_hybrid calls knowledge_graph.hybrid_search()
      └── Embeds query vector
      └── Searches Milvus domain_chunks AND domain_entities
      └── Returns Chunk #4 (Ashwagandha details) and Entity: Ashwagandha
 ├── response_generator.stream_response constructs system prompt with retrieved context
 ├── Azure OpenAI streams back answer tokens via SSE:
      "Based on the knowledge base, Ashwagandha is a natural adaptogen that alleviates fatigue..."
 └── Background asyncio task extracts user memories and updates conversation summary in Postgres
```

---

## Part 15 — Sequence Diagrams

### 1. Ingestion Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as Ingestion Route (/ingest)
    participant Mgr as IngestionJobManager
    participant Worker as IngestionWorker
    participant Agent as IngestionAgent (LangGraph)
    participant DSPy as DSPy Extractor
    participant KG as KnowledgeGraph Service
    participant Milvus as Milvus Vector DB

    Client->>API: POST /ingest (file)
    API->>Mgr: submit(filename, tmp_path)
    Mgr-->>API: Job Created (job_id)
    API-->>Client: HTTP 202 Accepted (job_id)

    Worker->>Mgr: Poll / Pick up Job
    Worker->>Agent: ingest_document(tmp_path)
    Agent->>Agent: load_and_chunk_document()
    Agent->>DSPy: extract_knowledge(chunks)
    DSPy-->>Agent: ExtractedGraph (Nodes & Relationships)
    Agent->>KG: ingest_document(chunks, ExtractedGraph)
    KG->>Milvus: Insert domain_chunks, domain_entities, domain_relationships
    Milvus-->>KG: OK
    KG-->>Agent: Success
    Agent-->>Worker: Complete
    Worker->>Mgr: Update Job Status = COMPLETED
```

### 2. Chat Query Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as Chat Route (/chat)
    participant Session as SessionManager
    participant RAG as RAGAgent (LangGraph)
    participant Router as QueryRouter
    participant KG as KnowledgeGraph Service
    participant LLM as ResponseGenerator (Azure OpenAI)

    Client->>API: POST /chat (message, stream=true)
    API->>Session: add_user_message(user_id, message)
    API->>RAG: prepare_context(message, history)
    RAG->>Router: route_query(message)
    Router-->>RAG: strategy="hybrid", llm="azure2"
    RAG->>KG: hybrid_search(query)
    KG-->>RAG: Context Chunks & Entities
    RAG-->>API: Prepared Context & Citations
    API->>LLM: stream_response(question, context, history)
    loop Token Streaming
        LLM-->>API: Token
        API-->>Client: SSE data: {"content": "token"}
    end
    API->>Session: add_assistant_message(final_text)
    API-->>Client: SSE data: {"done": true}
```

---

## Part 16 — Major Architectural Decisions

### 1. Graph-RAG over Traditional Chunk-Only RAG
- **Why:** Traditional RAG retrieves disconnected text chunks, often missing global relationships between entities (e.g. connecting an ingredient to a symptom via a specific persona).
- **Advantages:** Enables multi-hop reasoning and rich entity traversal.
- **Trade-offs:** Higher ingestion latency due to LLM extraction step.

### 2. DSPy Framework for Knowledge Extraction
- **Why:** Hand-crafted prompt strings for entity extraction are fragile and break when domain taxonomies change.
- **Advantages:** Declarative programmatic signatures backed by `ontology.yaml`.
- **Trade-offs:** Additional library dependency and initial compilation overhead.

### 3. LangGraph Stateful Orchestration
- **Why:** Standard sequential chains cannot handle conditional loops, fallback transitions, or complex graph states.
- **Advantages:** Explicit state machine visualization, clear edge routing, and built-in fault tolerance.

### 4. Dual-Model Azure OpenAI Strategy
- **Why:** Using GPT-4o for simple routing is unnecessarily expensive and slow.
- **Decision:** Use `gpt-4o-mini` for intent classification/routing and `gpt-4o` for complex entity extraction and response generation.

---

## Part 17 — Code Navigation Guide

If you need to make changes to a specific subsystem, start with these files:

| Task / Feature Modification | Files to Edit / Read First |
| :--- | :--- |
| **Change Ingestion Chunking Logic** | `backend/app/ingestion/document_processor.py`, `backend/app/utils/html_chunker.py` |
| **Modify Knowledge Extraction Prompts** | `backend/config/ontology.yaml`, `backend/config/domain_config.yaml`, `backend/app/ingestion/dspy_extractor.py` |
| **Alter Vector Search or Graph Traversal** | `backend/app/infrastructure/knowledge_graph/graph.py`, `backend/app/infrastructure/vector_store/milvus_client.py` |
| **Customize RAG Routing Rules** | `backend/app/rag/service.py`, `backend/app/infrastructure/llm/clients.py` |
| **Update Prompt Templates for Response** | `backend/app/infrastructure/llm/clients.py` (`ResponseGenerator`) |
| **Modify API Schema or Streaming Endpoint** | `backend/app/schemas/chat.py`, `backend/app/api/routes/chat.py` |
| **Change Environment or System Configuration** | `backend/app/core/config.py`, `.env` |

---

## Part 18 — Learning Roadmap for New Engineers

To quickly master the Bloombrain codebase, study the files in this precise order:

1. **`backend/config/ontology.yaml` & `domain_config.yaml`**: Understand the data model and domain knowledge taxonomy.
2. **`backend/app/core/config.py` & `models.py`**: Understand how settings are loaded and how domain states (`IngestionState`, `RAGState`) are typed.
3. **`backend/app/infrastructure/vector_store/milvus_client.py` & `milvus_orm.py`**: Learn how vector database collections are structured.
4. **`backend/app/infrastructure/knowledge_graph/graph.py`**: Understand the high-level bridge between embeddings, vector search, and graph traversal.
5. **`backend/app/ingestion/document_processor.py` & `dspy_extractor.py`**: Study how documents become structured entities.
6. **`backend/app/ingestion/service.py`**: Examine the LangGraph Ingestion DAG.
7. **`backend/app/rag/service.py`**: Examine the LangGraph Query RAG DAG.
8. **`backend/app/infrastructure/llm/clients.py`**: Understand query routing and response streaming.
9. **`backend/app/api/routes/chat.py` & `ingestion.py`**: See how HTTP requests tie the entire system together.
