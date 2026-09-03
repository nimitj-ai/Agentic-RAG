# System Architecture & Technical Onboarding Guide: Healthcare Graph-RAG Backend

This document provides a comprehensive, reverse-engineered architectural overview and internal operational guide for the **Healthcare Graph-RAG System**. It is designed as onboarding documentation for senior software engineers and architects maintaining or extending this codebase.

---

## Part 1 — High-Level Architecture

### Purpose & Problem Solved
The **Healthcare Graph-RAG System** is a domain-aware clinical intelligence backend. Standard Retrieval-Augmented Generation (RAG) systems rely solely on semantic similarity vector search over text chunks, which frequently fails on multi-hop clinical reasoning (e.g., mapping a patient's symptoms to potential conditions, active drug substances, contraindications, and laboratory tests). 

This system solves that by implementing **Hybrid Graph-RAG**: combining vector embeddings of raw text chunks with structured, extracted **Knowledge Graphs (KG)** (Entities & Relationships) stored in vector collections.

### Major Architectural Pattern: Layered Architecture with Graph-Directed State Pipelines
The system follows a clean, layered architecture integrated with **State Graph Orchestration** (via `LangGraph`):
1. **API Layer (`FastAPI`)**: Exposes RESTful endpoints, handles HTTP parameter parsing, validation, SSE streaming, and background task dispatch.
2. **Service Layer**: Coordinates higher-level business workflows, job tracking, and orchestration wrappers.
3. **Pipeline / Orchestration Layer (`LangGraph`)**: Uses state graphs for both multi-step document ingestion and query handling/routing.
4. **Knowledge Graph & RAG Core (`app/Knowledge_graph`, `app/rag`)**: Implements entity extraction, normalization, vector space mapping, query routing, and memory summarization.
5. **Infrastructure / Data Layer (`Milvus`, `Groq`, `SentenceTransformers`, `LocalStorage`)**: Provides concrete implementations for vector indexing, LLM completion, sentence embeddings, and local disk blob storage.

### System Architectural Diagram

```
[ Client / Web Browser ]
         │
         ▼  (HTTP POST / Server-Sent Events)
┌────────────────────────────────────────────────────────────────────────┐
│ FastAPI Application (`app/main.py`, `app/api/router/router.py`)       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
      [/api/v1/documents/*]                        [/api/v1/chat]
┌───────────────────────────────┐           ┌───────────────────────────────┐
│ Document Ingestion Service    │           │ RAG Chat Agent                │
│ (`IngestionService`)          │           │ (`RAGAgent`)                  │
└───────────────┬───────────────┘           └───────────────┬───────────────┘
                │                                           │
                ▼                                           ▼
┌───────────────────────────────┐           ┌───────────────────────────────┐
│ Ingestion Graph (`LangGraph`) │           │ Query Router (`QueryRouter`)  │
│ [Parse->Chunk->Embed->Extract │           │ Routes: vector | hybrid |      │
│  ->Normalize->Ingest]         │           │         graph_traversal       │
└───────────────┬───────────────┘           └───────────────┬───────────────┘
                │                                           │
                ├───────────────────────────────────────────┘
                ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Knowledge Graph & Vector Repository (`app/Knowledge_graph/graph.py`)   │
└───────┬───────────────────────────────┬────────────────────────┬───────┘
        │                               │                        │
        ▼                               ▼                        ▼
┌──────────────┐               ┌─────────────────┐       ┌──────────────┐
│  Groq Client │               │ Milvus VectorDB │       │ Local Storage│
│  (LLM Engine)│               │ (Chunks, Nodes, │       │ (PDF/TXT     │
│              │               │  Edges)         │       │  Uploads)    │
└──────────────┘               └─────────────────┘       └──────────────┘
```

---

## Part 2 — Complete Folder Walkthrough

| Directory | Responsibility | Depends On | Dependent Modules | Failure/Removal Impact |
| :--- | :--- | :--- | :--- | :--- |
| `app/api/` | HTTP interface definitions, endpoint routing, SSE streaming handlers. | `app/services/`, `app/rag/`, `app/schemas/`, `app/ingestion/` | `app/main.py` | FastAPI application loses all endpoints; external clients cannot interact with the system. |
| `app/api/routes/` | Individual route modules (`chat.py`, `documents.py`, `health.py`). | `app/schemas/`, `app/services/`, `app/rag/` | `app/api/router/router.py` | Individual API features (e.g., chat streaming or doc upload) become unavailable. |
| `app/api/router/` | Aggregates routers and mounts them under `/api/v1`. | `app/api/routes/` | `app/main.py` | Route mounting fails, leading to 404 responses across all API calls. |
| `app/core/` | Application-wide settings (`Pydantic Settings`) and YAML domain loader. | `config/domain_config.yaml`, `.env` | Entire codebase (`app/infrastructure/`, `app/main.py`, etc.) | Configuration breaks; LLM API keys, database URIs, and app metadata become undefined. |
| `app/db/` | Database migration & ORM placeholder directory. | None | Future database adapters | Non-breaking currently (contains `.gitkeep`). |
| `app/infrastructure/` | Low-level drivers for external services (LLM APIs, Milvus Vector Store, Disk Storage). | `pymilvus`, `groq`, `sentence_transformers`, `app/core/` | `app/Knowledge_graph/`, `app/rag/`, `app/workflow/`, `app/services/` | System cannot communicate with Groq, Milvus, or file system storage. |
| `app/infrastructure/llm/` | Abstract LLM interface, Groq API adapter, Mock client, and prompt templates. | `groq`, `app/core/` | `app/Knowledge_graph/extractor.py`, `app/rag/service.py`, `app/rag/memory.py`, `app/rag/router.py` | LLM text synthesis, entity extraction, and query routing fail completely. |
| `app/infrastructure/storage/` | Disk storage operations for saved document uploads. | `pathlib`, `shutil` | `app/services/file_upload_service.py` | Uploaded files cannot be written to disk prior to parsing. |
| `app/infrastructure/vector_store/` | VectorStore abstract base class, Milvus Lite client & adapter implementations. | `pymilvus`, `app/core/` | `app/Knowledge_graph/graph.py` | Vector similarity search, entity indexing, and chunk persistence break. |
| `app/ingestion/` | In-memory asynchronous job manager for tracking document processing status. | `pydantic` | `app/api/routes/documents.py` | Asynchronous ingestion tracking fails; client receives 500 errors on background tasks. |
| `app/Knowledge_graph/` | Domain-specific entity models, LLM entity extractor, graph normalizer, vector graph query engine. | `app/infrastructure/`, `pydantic`, `app/rag/embedder.py` | `app/services/document_processor_service.py`, `app/rag/service.py`, `app/workflow/` | Knowledge graph indexing and graph-traversal RAG strategies fail. |
| `app/rag/` | Core RAG components: text chunker, sentence embedder, query router, state definitions, memory manager, agent workflow. | `app/Knowledge_graph/`, `sentence_transformers`, `langgraph`, `pypdf` | `app/api/routes/chat.py`, `app/services/document_processor_service.py`, `app/workflow/` | Conversational RAG functionality and chunk embedding cease working. |
| `app/schemas/` | Pydantic response models and schema definitions for API inputs and document structures. | `pydantic_settings`, `pydantic` | `app/api/routes/documents.py`, `app/rag/chunker_.py` | Type validation for responses and text chunk schemas fail. |
| `app/services/` | High-level orchestrators wrapping file uploads and document ingestion. | `app/infrastructure/storage/`, `app/workflow/ingestion_graph.py` | `app/api/routes/documents.py` | Router handlers must call pipeline nodes directly, breaking abstraction layers. |
| `app/workflow/` | LangGraph DAG definition and node handlers for document ingestion. | `langgraph`, `app/Knowledge_graph/`, `app/rag/` | `app/services/document_processor_service.py` | Automated multi-stage document processing (parse -> chunk -> embed -> extract -> normalize -> store) fails. |
| `app/workflow/nodes/` | Individual graph node functions executed during ingestion. | `app/rag/`, `app/Knowledge_graph/` | `app/workflow/ingestion_graph.py` | Steps of the ingestion pipeline lose their execution bodies. |
| `config/` | External configuration files (`domain_config.yaml`, `ontology.yaml`). | None | `app/core/config.py` | Domain-specific branding, entity mappings, and clinical ontologies cannot be loaded. |

---

## Part 3 — Detailed File Analysis

### 1. Application Entry & Core Config

#### `app/main.py`
- **Purpose**: Application bootstrap file initializing the `FastAPI` instance.
- **Problem Solved**: Configures top-level API routes and static asset hosting.
- **Callers**: ASGI server (`uvicorn app.main:app`).
- **Callees**: `app.core.settings.Settings`, `app.api.router.router.api_router`.
- **Key Functions/Variables**: `app` (FastAPI instance), `static_dir` check and mounting.
- **Lifecycle**: Lifespan of the web application server process.

#### `app/core/settings.py`
- **Purpose**: Loads environment variables into strongly-typed configuration settings using Pydantic.
- **Problem Solved**: Centralizes environment variable validation (`GROQ_API_KEY`, `MILVUS_URI`, `GROQ_MODEL`).
- **Callers**: `app.main`, `app.core.config`, `app.infrastructure.llm.groq_client`, `app.infrastructure.vector_store.milvus_adapter`.
- **Classes**: `Settings(BaseSettings)`.
- **Inputs**: `.env` file variables.
- **Outputs**: Instantiated global `Settings` object.

#### `app/core/config.py`
- **Purpose**: Loads domain-specific YAML rules (`config/domain_config.yaml`).
- **Problem Solved**: Provides structured clinical rules and prompt fragments to the application.
- **Callers**: Domain-aware prompts and entity processors.
- **Functions**: `load_domain_config()`.

---

### 2. API Layer (`app/api/`)

#### `app/api/router/router.py`
- **Purpose**: Master router aggregating feature routes.
- **Callees**: `health.router`, `documents.router`, `chat.router`.
- **Outputs**: `api_router` mounted at `/api/v1`.

#### `app/api/routes/health.py`
- **Purpose**: Endpoint `GET /api/v1/health`.
- **Returns**: `{"status": "healthy"}` for load balancers.

#### `app/api/routes/documents.py`
- **Purpose**: Document ingestion API endpoint management.
- **Callers**: HTTP Clients (`POST /documents/ingest`, `GET /documents/jobs/{job_id}`, `POST /documents/upload`).
- **Callees**: `FileUploadService`, `IngestionService`, `ingestion_job_manager`, `BackgroundTasks`.
- **Key Functions**:
  - `run_background_ingestion(job_id, doc_id, file_path)`: Background worker function.
  - `ingest_files(...)`: Accepts multiple files, creates tracking jobs, triggers background tasks.
  - `upload_file(...)`: Synchronously uploads and processes a single document.

#### `app/api/routes/chat.py`
- **Purpose**: Conversational RAG interface with Server-Sent Events (SSE) streaming.
- **Callers**: HTTP Clients (`POST /api/v1/chat`).
- **Callees**: `rag_agent.process_query(...)`.
- **Key Classes**: `ChatRequest(BaseModel)`.
- **Key Functions**: `chat(request: ChatRequest)` using `StreamingResponse(event_generator(), media_type="text/event-stream")`.

---

### 3. Services & Job Manager (`app/services/`, `app/ingestion/`)

#### `app/services/file_upload_service.py`
- **Purpose**: Handles persistence of raw uploaded files to local disk storage.
- **Callees**: `LocalStorage.save_file()`.
- **Functions**: `upload(file)` -> returns dictionary with `document_id`, `filename`, `file_path`.

#### `app/services/document_processor_service.py`
- **Purpose**: High-level wrapper executing the LangGraph ingestion pipeline for a given document.
- **Callers**: `app/api/routes/documents.py`.
- **Callees**: `app.workflow.ingestion_graph.ingestion_graph.invoke()`.
- **Classes**: `IngestionService`.
- **Functions**: `process_document(document_id, file_path)`.

#### `app/ingestion/job_manager.py`
- **Purpose**: In-memory job state store for asynchronous ingestion tracking.
- **Classes**: `JobStatus(str, Enum)`, `IngestionJob(BaseModel)`, `IngestionJobManager`.
- **Global Instance**: `ingestion_job_manager`.

---

### 4. Infrastructure Layer (`app/infrastructure/`)

#### `app/infrastructure/storage/local_storage.py`
- **Purpose**: File system I/O operation for file saves and deletions.
- **Functions**: `save_file(file)`, `delete_file(file_path)`.

#### `app/infrastructure/llm/base.py`, `factory.py`, `groq_client.py`, `mock_client.py`, `prompts.py`
- **Purpose**: Provider abstraction for Large Language Model integrations.
- **Classes**: `BaseLLM(ABC)`, `GroqClient`, `MockLLM`.
- **Factory**: `create_llm_client()` instantiates `GroqClient` (with `MockLLM` fallback).
- **Prompts**: `SYSTEM_PROMPT` for JSON entity/relationship extraction.

#### `app/infrastructure/vector_store/base.py`, `factory.py`, `milvus_adapter.py`, `milvus_client.py`
- **Purpose**: Database interface and client wrapper for vector database operations.
- **Classes**:
  - `VectorStore(ABC)`: Abstract interface.
  - `MilvusAdapter(VectorStore)`: Milvus Lite engine interaction via `pymilvus.MilvusClient`.
  - `MilvusClient`: High-level data management layer maintaining 3 vector collections (`document_chunks`, `entities`, `relationships`), each configured for 384-dimensional dense vectors (`all-MiniLM-L6-v2`).

---

### 5. Knowledge Graph & RAG Core (`app/Knowledge_graph/`, `app/rag/`)

#### `app/Knowledge_graph/models.py`
- **Purpose**: Dataclass and Pydantic schema representations of graph components.
- **Classes**: `ChunkRecord`, `Entity`, `Relationship`, `ExtractedGraph`.

#### `app/Knowledge_graph/extractor.py`
- **Purpose**: Uses LLM structured outputs to convert raw text into `ExtractedGraph`.
- **Classes**: `KnowledgeExtractor`.
- **Functions**: `extract(chunk_text: str) -> ExtractedGraph`.

#### `app/Knowledge_graph/normalizer.py`
- **Purpose**: Cleans entity names, removes duplicate entities, resolves target/source IDs, and generates UUIDs.
- **Classes**: `GraphNormalizer`.
- **Functions**: `normalize(graph: ExtractedGraph) -> ExtractedGraph`.

#### `app/Knowledge_graph/graph.py`
- **Purpose**: Main coordinator for Knowledge Graph vector storage, vector search, hybrid search, and graph traversal.
- **Classes**: `KnowledgeGraph`.
- **Key Methods**:
  - `ingest_document(...)`: Embeds chunks, entities, and relationships, inserting them into Milvus.
  - `search_chunks(...)`, `search_entities(...)`: Performs vector similarity queries against Milvus.
  - `hybrid_search(...)`: Combines chunk search and entity search.
  - `traverse_graph(start_entities, max_hops=2)`: Executes multi-hop relation lookup in Milvus.

#### `app/rag/parser_.py` & `app/rag/chunker_.py` & `app/rag/embedder.py`
- **DocumentParser**: Uses `pypdf.PdfReader` for `.pdf` or reads plain `.txt`.
- **Chunker**: Splits text into sliding window word chunks (default: 1200 words, 250 overlap).
- **DocumentEmbedder**: Uses HuggingFace `sentence-transformers/all-MiniLM-L6-v2` to generate 384-dimensional vector embeddings.

#### `app/rag/memory.py`
- **Purpose**: Dual-layer conversational memory management (Short-term turn history + LLM-summarized long-term clinical facts).
- **Classes**: `ConversationMemory`, `MemoryManager`.
- **Global Instance**: `memory_manager`.

#### `app/rag/router.py`
- **Purpose**: LLM-driven query classifier deciding the retrieval strategy (`vector`, `hybrid`, or `graph_traversal`).
- **Classes**: `QueryRouter`.
- **Global Instance**: `query_router`.

#### `app/rag/state.py` & `app/rag/service.py`
- **Purpose**: LangGraph conversational RAG execution engine.
- **Classes**: `RAGState(BaseModel)`, `RAGAgent`.
- **Global Instance**: `rag_agent`.

---

### 6. Ingestion Workflow (`app/workflow/`)

#### `app/workflow/state.py`
- **TypedDict**: `IngestionState` keeping state across the ingestion graph.

#### `app/workflow/ingestion_graph.py`
- **LangGraph DAG**: Compiles `parse` -> `chunk` -> `embed` -> `extract` -> `normalize` -> `ingest` -> `END`.

#### `app/workflow/nodes/`
- **`parser_node.py`**: Invokes `DocumentParser.parse()`.
- **`chunk_node.py`**: Invokes `Chunker.split_text()`.
- **`embedder_node.py`**: Invokes `DocumentEmbedder.embed_chunks()`.
- **`extractor_node.py`**: Invokes `KnowledgeExtractor.extract()` (capped at ~15k chars to respect LLM rate limits).
- **`normalizer_node.py`**: Invokes `GraphNormalizer.normalize()`.
- **`ingest_node.py`**: Invokes `KnowledgeGraph.ingest_document()`.

---

## Part 4 — Dependency Graph

```
app/main.py
└── app/api/router/router.py
    ├── app/api/routes/health.py
    ├── app/api/routes/documents.py
    │   ├── app/infrastructure/storage/local_storage.py
    │   ├── app/services/file_upload_service.py
    │   │   └── app/infrastructure/storage/local_storage.py
    │   ├── app/services/document_processor_service.py
    │   │   └── app/workflow/ingestion_graph.py
    │   │       ├── app/workflow/nodes/parser_node.py -> app/rag/parser_.py
    │   │       ├── app/workflow/nodes/chunk_node.py -> app/rag/chunker_.py
    │   │       ├── app/workflow/nodes/embedder_node.py -> app/rag/embedder.py
    │   │       ├── app/workflow/nodes/extractor_node.py -> app/Knowledge_graph/extractor.py
    │   │       │   └── app/infrastructure/llm/factory.py -> app/infrastructure/llm/groq_client.py
    │   │       ├── app/workflow/nodes/normalizer_node.py -> app/Knowledge_graph/normalizer.py
    │   │       └── app/workflow/nodes/ingest_node.py -> app/Knowledge_graph/graph.py
    │   │           ├── app/rag/embedder.py
    │   │           └── app/infrastructure/vector_store/milvus_client.py
    │   │               └── app/infrastructure/vector_store/milvus_adapter.py
    │   └── app/ingestion/job_manager.py
    │
    └── app/api/routes/chat.py
        └── app/rag/service.py (rag_agent)
            ├── app/rag/router.py (query_router) -> app/infrastructure/llm/groq_client.py
            ├── app/rag/memory.py (memory_manager) -> app/infrastructure/llm/groq_client.py
            ├── app/Knowledge_graph/graph.py
            │   └── app/infrastructure/vector_store/milvus_client.py
            └── app/infrastructure/llm/factory.py -> app/infrastructure/llm/groq_client.py
```

---

## Part 5 — Complete Request Lifecycle

### Request: `POST /api/v1/documents/ingest` (Asynchronous Ingestion)

1. **HTTP Client** sends multi-part form data with one or more files to `/api/v1/documents/ingest`.
2. **FastAPI Router** (`app/api/routes/documents.py:ingest_files`):
   - Receives `background_tasks: BackgroundTasks` and `files: List[UploadFile]`.
3. **File Saver** (`app/services/file_upload_service.py:upload`):
   - Passes `UploadFile` to `LocalStorage.save_file()`.
   - Generates a `document_id` (UUID4), writes stream to `/app/uploads/{uuid}.pdf`.
   - Returns absolute file path.
4. **Job Creation** (`app/ingestion/job_manager.py:create_job`):
   - Instantiates an `IngestionJob` record with `status=JobStatus.PENDING`.
5. **Background Task Scheduling**:
   - `background_tasks.add_task(run_background_ingestion, job_id, doc_id, file_path)` is executed by FastAPI's worker event loop.
6. **HTTP Response**:
   - Immediately returns HTTP 202 Accepted with job metadata `{"jobs": [{"job_id": "...", "status": "pending"}]}`.
7. **Background Worker Execution** (`documents.py:run_background_ingestion`):
   - Updates status to `PROCESSING`.
   - Calls `processor_service.process_document(doc_id, file_path)`.
   - Triggers `ingestion_graph.invoke(initial_state)` across 6 LangGraph DAG nodes.
   - Updates job status to `COMPLETED` (or `FAILED` with error message).

---

## Part 6 — Complete Document Ingestion Flow

```
[ Upload PDF/TXT ]
       │
       ▼
[ LocalStorage.save_file() ] ──► Write file to app/uploads/{uuid}.pdf
       │
       ▼
[ IngestionService.process_document() ]
       │
       ▼  (Initial State Dict)
┌───────────────────────────────────────────────────────────┐
│ LangGraph Execution: `ingestion_graph`                     │
│                                                           │
│ 1. parse_node       ──► DocumentParser (pypdf/txt)       │
│ 2. chunk_node       ──► Chunker (1200 w / 250 overlap)    │
│ 3. embedder_node    ──► DocumentEmbedder (MiniLM 384d)   │
│ 4. extractor_node   ──► KnowledgeExtractor (Groq LLM)    │
│ 5. normalize_node   ──► GraphNormalizer (UUIDs & Dedupe) │
│ 6. ingest_node      ──► KnowledgeGraph.ingest_document() │
└──────────────────────────────┬────────────────────────────┘
                               │
                               ▼
            ┌───────────────────────────────────────┐
            │ Milvus Client (`milvus_demo.db`)      │
            ├───────────────────────────────────────┤
            │  Collection: `document_chunks`        │
            │  Collection: `entities`               │
            │  Collection: `relationships`          │
            └───────────────────────────────────────┘
```

---

## Part 7 — Complete Chat/RAG Flow

```
[ User Question: "What is Hypertension?" ]
                   │
                   ▼
       [ POST /api/v1/chat ]
                   │
                   ▼
    [ MemoryManager.get_memory(session_id) ]
    Fetch recent turns + summarized clinical facts
                   │
                   ▼
    [ LangGraph Workflow: `rag_agent` ]
                   │
                   ▼
 [ Node: `classify_and_route_query` ]
 Calls `query_router.route_query()` via Groq LLM
 Strategy Classified: "vector" | "hybrid" | "graph_traversal"
                   │
         ┌─────────┼──────────────────┐
         ▼         ▼                  ▼
   [ Vector ]   [ Hybrid ]   [ Graph Traversal ]
   Search       Chunk +      Entity lookup ->
   Chunks       Entity       Multi-hop Milvus
   Only         Search       Relationship Search
         └─────────┬──────────────────┘
                   │
                   ▼
 [ Node: `generate_response` ]
 Constructs Prompt with:
  - Clinical Persona Instructions
  - Long-Term Memory Summary (JSON)
  - Short-Term Turn History
  - Retrieved Context Chunks/Graph Triplets
 Calls Groq LLM (`llama-3.3-70b-versatile`)
                   │
                   ▼
 [ MemoryManager.add_turn() ]
 Appends new question & answer.
 Summarizes oldest turn if history > 10 turns.
                   │
                   ▼
 [ FastAPI StreamingResponse ]
 Server-Sent Events (SSE) stream back response metadata & content tokens.
```

---

## Part 8 — LangGraph Ingestion & RAG Flow Detail

### 1. Ingestion Graph State & Nodes

```
  (START)
     │
     ▼
 ┌───────┐
 │ parse │  (Reads PDF/TXT -> state["text"])
 └───┬───┘
     │
     ▼
 ┌───────┐
 │ chunk │  (Splits text into Pydantic TextChunk objects -> state["chunks"])
 └───┬───┘
     │
     ▼
 ┌───────┐
 │ embed │  (Computes MiniLM vectors -> state["embeddings"])
 └───┬───┘
     │
     ▼
┌─────────┐
│ extract │ (Passes text snippet to Groq LLM -> state["extracted_graph"])
└────┬────┘
     │
     ▼
┌──────────┐
│normalize │ (Deduplicates nodes, formats IDs -> state["normalized_graph"])
└────┬─────┘
     │
     ▼
 ┌────────┐
 │ ingest │ (Inserts vectors & records into 3 Milvus collections)
 └───┬────┘
     │
     ▼
   (END)
```

### 2. RAG Graph State & Nodes

- **State Schema (`RAGState`)**:
  - `question`: `str`
  - `session_id`: `str`
  - `chat_history`: `List[Dict[str, Any]]`
  - `conv_summary`: `Dict[str, Any]`
  - `retrieval_strategy`: `Literal["vector", "hybrid", "graph_traversal"]`
  - `context`: `List[Dict[str, Any]]`
  - `citations`: `List[str]`
  - `final_answer`: `str`

```
                        (START)
                           │
                           ▼
             ┌───────────────────────────┐
             │ classify_and_route_query  │
             └─────────────┬─────────────┘
                           │
             ┌─────────────┴─────────────┐ (Conditional Routing Edge)
             │                           │
             ▼                           ▼
    ┌─────────────────┐         ┌───────────────────┐
    │ retrieve_vector │         │  retrieve_hybrid  │
    └────────┬────────┘         └─────────┬─────────┘
             │                            │
             │      ┌──────────────────┐  │
             └─────►│ traverse_graph   │◄─┘
                    └────────┬─────────┘
                             │
                             ▼
                   ┌───────────────────┐
                   │ generate_response │
                   └─────────┬─────────┘
                             │
                             ▼
                           (END)
```

---

## Part 9 — Data Flow Transformations

1. **Binary Stream (PDF)** ──► **Raw String (`DocumentParser`)**: Plain extracted string text.
2. **Raw String** ──► **Structured Text Chunks (`Chunker`)**: List of `TextChunk` Pydantic models containing `chunk_id`, `document_id`, `text`, and `metadata`.
3. **`TextChunk.text`** ──► **Dense Vector Arrays (`DocumentEmbedder`)**: `List[float]` of length 384.
4. **Raw Text (Snippet)** ──► **JSON Extraction (`KnowledgeExtractor` & Groq)**: Extracted entities (`entity_name`, `entity_type`) and relationships (`source_entity`, `target_entity`, `relationship_type`).
5. **Raw Graph** ──► **Normalized Graph (`GraphNormalizer`)**: Sanitized lower-cased entity lookups with unique UUID strings for relationship records.
6. **Entities / Relationships** ──► **Vectorized Nodes & Edges (`KnowledgeGraph`)**: Embeddings generated for `entity_name` strings and `relationship_type` strings.
7. **Vector Payload** ──► **Milvus Storage (`MilvusClient`)**: Persistent storage in `document_chunks`, `entities`, and `relationships` collections within `./milvus_demo.db`.
8. **User Query** ──► **Retrieved Context Context Objects (`RAGAgent`)**: Combined text fragments and graph relationship triples (`Source --[REL]--> Target`).
9. **Retrieved Context + Memory** ──► **LLM Response Stream (`GroqClient`)**: SSE stream formatted as SSE events (`type: metadata`, `type: content`, `type: done`).

---

## Part 10 — External Services

| Service / Dependency | Role / Purpose | Integration Files | Failure Handling |
| :--- | :--- | :--- | :--- |
| **Groq API** | High-speed LLM inference (`llama-3.3-70b-versatile`). Extracted graphs, routes queries, synthesizes answers, updates memory. | `app/infrastructure/llm/groq_client.py` | Caught by `try-except`; extractor node falls back to empty graph; router falls back to `"vector"` strategy. |
| **Milvus Lite** | Embedded vector database storing dense embeddings for document chunks, entity nodes, and graph edges. | `app/infrastructure/vector_store/milvus_adapter.py`, `milvus_client.py` | Auto-creates collection schemas on startup; search failures return empty context lists gracefully. |
| **SentenceTransformers** | HuggingFace embedding generator model (`all-MiniLM-L6-v2`, 384 dims). | `app/rag/embedder.py` | Local PyTorch transformer execution. |
| **pypdf** | PDF document reader extracting text pages. | `app/rag/parser_.py` | Throws `ValueError` or parsing exception on corrupted binary PDF formats. |

---

## Part 11 — Configuration Management

- **Environment Settings (`app/core/settings.py`)**: Uses `pydantic-settings` to read environment variables from `.env` or system envvars:
  - `GROQ_API_KEY`: API key for Groq Cloud LLM.
  - `MILVUS_URI`: Local SQLite/Milvus storage file (`./milvus_demo.db`).
  - `GROQ_MODEL`: Default model (`llama-3.3-70b-versatile`).
- **Domain Configuration (`app/core/config.py`)**: Loads `config/domain_config.yaml` on module import, making clinical branding, prompt templates, and regex patterns available via the global `domain_config` dict.
- **Ontology Specification (`config/ontology.yaml`)**: Defines valid clinical entity types (`Medication`, `Disease`, `Symptom`, etc.) and allowed relationship types (`TREATS_DISEASE`, `ALLEVIATES_SYMPTOM`, etc.).

---

## Part 12 — Startup Sequence

When running `uvicorn app.main:app --reload`:

```
1. Python Interpreter imports `app.main`
   ├── Imports `app.core.settings` -> Parses `.env` via Pydantic
   ├── Imports `app.api.router.router`
   │   ├── Imports `health.py`, `documents.py`, `chat.py`
   │   │   ├── Instantiates `LocalStorage()` -> Creates `app/uploads` directory
   │   │   ├── Instantiates `FileUploadService`
   │   │   ├── Instantiates `IngestionService()` -> Builds LangGraph `ingestion_graph`
   │   │   └── Instantiates `rag_agent` (RAGAgent)
   │   │       ├── Instantiates `KnowledgeGraph()`
   │   │       │   └── Instantiates `MilvusClient()`
   │   │       │       ├── Connects to `./milvus_demo.db`
   │   │       │       ├── Checks/creates `document_chunks`, `entities`, `relationships`
   │   │       │       └── Loads collections into memory
   │   │       ├── Instantiates `GroqClient()`
   │   │       └── Compiles RAG `StateGraph` into executable agent
   │   └── Mounts `/api/v1` routes
   └── Checks `app/static` directory -> Mounts static HTML frontend if present
2. ASGI Server binds to Host/Port and starts accepting HTTP connections.
```

---

## Part 13 — Error Handling & Resilience Strategies

1. **LLM Extraction Rate Limits (`extractor_node.py`)**:
   - Groq API has strict TPM (Tokens Per Minute) limits. The extractor node wraps LLM calls in a `try-except` block and truncates text input to 15,000 characters. If rate-limited, it logs a warning and returns an empty `ExtractedGraph(entities=[], relationships=[])` so chunk vector ingestion continues without failing the job.
2. **Query Router Fallback (`router.py`)**:
   - If the LLM routing decision fails or returns invalid JSON, `QueryRouter` defaults to standard `"vector"` search strategy.
3. **Graph Traversal Fallback (`service.py`)**:
   - If `traverse_graph` finds no matching seed entities or encounters a Milvus vector search exception, it automatically degrades to `retrieve_vector` strategy.
4. **Missing Files (`documents.py`)**:
   - Uses fallback path resolution (`storage_engine.storage_dir / filename`) if an absolute path is temporarily unavailable.
5. **Memory JSON Truncation (`memory.py`)**:
   - Searches for valid JSON sub-strings (`{...}`) within LLM summary responses to prevent formatting errors from crashing conversation memory.

---

## Part 14 — End-to-End Execution Trace

### Scenario A: Ingesting `medical_guidelines.pdf`

1. Client sends request to `POST /api/v1/documents/upload`.
2. `FileUploadService.upload()` writes file to `app/uploads/a1b2c3d4.pdf`.
3. `IngestionService.process_document()` invokes `ingestion_graph`.
4. `parse_node`: `DocumentParser` uses `pypdf.PdfReader` to extract 12,000 words.
5. `chunk_node`: `Chunker.split_text()` creates 13 `TextChunk` records (1200 words each).
6. `embedder_node`: `DocumentEmbedder` generates thirteen 384-dimensional vector lists using `all-MiniLM-L6-v2`.
7. `extractor_node`: `KnowledgeExtractor` calls Groq LLM on the first 15,000 characters. Extracts entities: `[Entity(name="Hypertension", type="Disease"), Entity(name="Lisinopril", type="Medication")]` and relationships: `[Relationship(source="Lisinopril", target="Hypertension", type="TREATS_DISEASE")]`.
8. `normalize_node`: `GraphNormalizer` deduplicates entities, standardizes IDs, and generates relationship UUIDs.
9. `ingest_node`: `KnowledgeGraph.ingest_document()` calls `MilvusClient`:
   - Inserts 13 chunk records into collection `document_chunks`.
   - Inserts 2 entity records into collection `entities`.
   - Inserts 1 relationship record into collection `relationships`.
10. HTTP 200 response returned: `{"document_id": "a1b2c3d4", "total_chunks": 13, "message": "File uploaded, parsed, chunked, and embedded successfully!"}`.

### Scenario B: User Asks `"What is hypertension?"`

1. Client sends request `POST /api/v1/chat` with body `{"question": "What is hypertension?", "session_id": "session-123"}`.
2. `chat.py` receives request and initiates `StreamingResponse`.
3. `rag_agent.process_query()` gets `ConversationMemory` for `session-123`.
4. `classify_and_route_query` node runs: `query_router` calls Groq LLM. Route selected: `"vector"`.
5. `retrieve_vector` node runs: `KnowledgeGraph.search_chunks("What is hypertension?")` embeds question via MiniLM, queries Milvus collection `document_chunks`, and returns top 5 chunk matches.
6. `generate_response` node runs: Formats prompt with retrieved chunks, session history, and long-term memory. Calls Groq LLM (`llama-3.3-70b-versatile`).
7. Answer generated: `"Hypertension, or high blood pressure, is a chronic medical condition..."`.
8. `ConversationMemory.add_turn()` appends turn to memory.
9. SSE generator yields `metadata` frame followed by chunked `content` tokens and `done` frame to client browser.

---

## Part 15 — Sequence Diagrams

### 1. Document Ingestion Flow

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant API as Documents API
    participant Storage as Local Storage
    participant Graph as Ingestion Graph (LangGraph)
    participant LLM as Groq LLM
    participant VectorDB as Milvus Vector DB

    Client->>API: POST /api/v1/documents/upload (file)
    API->>Storage: save_file(file)
    Storage-->>API: document_id, file_path
    API->>Graph: invoke(initial_state)
    Note over Graph: Node 1: parse_node (PdfReader)
    Note over Graph: Node 2: chunk_node (Chunker)
    Note over Graph: Node 3: embedder_node (MiniLM Embedder)
    Graph->>LLM: Node 4: extractor_node (Extract Entities/Relations)
    LLM-->>Graph: Extracted JSON Graph
    Note over Graph: Node 5: normalize_node (Deduplicate & UUIDs)
    Graph->>VectorDB: Node 6: ingest_node (Insert Chunks, Entities, Relations)
    VectorDB-->>Graph: Insertion Confirmation
    Graph-->>API: final_state
    API-->>Client: ProcessedDocumentResponse (total_chunks, document_id)
```

### 2. Chat / Query Flow

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant Router as Chat Route handler
    participant RAG as RAGAgent (LangGraph)
    participant QR as QueryRouter
    participant Milvus as Milvus Client
    participant LLM as Groq Client
    participant Mem as MemoryManager

    Client->>Router: POST /api/v1/chat {question, session_id}
    Router->>Mem: get_memory(session_id)
    Mem-->>Router: history, summary
    Router->>RAG: process_query(question)
    RAG->>QR: route_query(question)
    QR->>LLM: Classify Strategy (JSON)
    LLM-->>QR: {"retrieval_strategy": "hybrid"}
    QR-->>RAG: "hybrid" strategy
    RAG->>Milvus: hybrid_search(question)
    Milvus-->>RAG: chunks & entities
    RAG->>LLM: generate_response(prompt + context + memory)
    LLM-->>RAG: Synthesized Answer
    RAG->>Mem: add_turn(question, answer)
    RAG-->>Router: Answer & Metadata
    Router-->>Client: SSE Event Stream (metadata, tokens, done)
```

---

## Part 16 — Architectural Decisions & Trade-offs

### Decision 1: Hybrid Vector & Graph Architecture
- **Rationale**: Standard RAG loses multi-hop relationship awareness. By storing both text chunks and extracted graph triples as dense vector records in Milvus, the system gains relational query context without requiring a separate graph database engine like Neo4j.
- **Trade-offs**: Triples stored in vector space require hybrid traversal logic (`traverse_graph`) rather than native Cypher graph query languages.

### Decision 2: Milvus Lite for Vector Persistence
- **Rationale**: `pymilvus.MilvusClient` with local file-backed URI (`./milvus_demo.db`) requires zero external server setup, making deployment lightweight.
- **Scalability Note**: For high-volume production, the `MilvusAdapter` can be repointed to a distributed Milvus cluster URL without changing business logic in `KnowledgeGraph`.

### Decision 3: Dual Orchestration via LangGraph
- **Rationale**: Using LangGraph for both ingestion workflows and query handling ensures state updates, error recovery, and node dependencies are explicit and auditable.

---

## Part 17 — Code Navigation Guide

If you need to extend or modify specific functionality, refer to these primary files:

- **Adding a new API endpoint**: `app/api/routes/` and register in `app/api/router/router.py`.
- **Modifying chunking logic or chunk size**: `app/rag/chunker_.py` and `app/workflow/nodes/chunk_node.py`.
- **Changing embedding model**: `app/rag/embedder.py` (adjust `model_name` or dimensions in `MilvusClient`).
- **Modifying Entity/Relationship Extraction Prompts**: `app/infrastructure/llm/prompts.py` and `config/ontology.yaml`.
- **Extending Vector Search or Graph Traversal**: `app/Knowledge_graph/graph.py` and `app/infrastructure/vector_store/milvus_client.py`.
- **Modifying RAG Prompt Synthesis or Routing**: `app/rag/service.py` and `app/rag/router.py`.

---

## Part 18 — Learning Roadmap for Engineers

To master this codebase efficiently, study the files in the following sequence:

1. `app/core/settings.py` & `config/domain_config.yaml`: Understand global configurations and clinical domain rules.
2. `app/schemas/documents.py` & `app/Knowledge_graph/models.py`: Understand data contracts, text chunks, entities, and relationships.
3. `app/infrastructure/storage/local_storage.py` & `app/infrastructure/llm/groq_client.py`: Learn storage engine and LLM drivers.
4. `app/infrastructure/vector_store/milvus_adapter.py` & `milvus_client.py`: Understand vector database abstraction.
5. `app/rag/parser_.py`, `chunker_.py`, `embedder.py`: Study core NLP pre-processing.
6. `app/Knowledge_graph/extractor.py`, `normalizer.py`, `graph.py`: Master knowledge graph extraction, normalization, and vector storage.
7. `app/workflow/ingestion_graph.py` & `app/workflow/nodes/*`: Understand the LangGraph document ingestion DAG.
8. `app/rag/router.py`, `memory.py`, `service.py`: Learn conversational memory, query routing, and RAG answer generation.
9. `app/api/routes/documents.py` & `chat.py`: Review HTTP endpoints and SSE streaming.
10. `app/main.py`: Complete the loop by reviewing application startup.
