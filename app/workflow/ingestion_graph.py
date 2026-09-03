
from langgraph.graph import END, StateGraph

from app.workflow.state import IngestionState   

from app.workflow.nodes.parser_node import parse_node
from app.workflow.nodes.chunk_node import chunk_node
from app.workflow.nodes.context_node import context_node
from app.workflow.nodes.embedder_node import embedder_node
from app.workflow.nodes.ingest_node import ingest_node
from app.workflow.nodes.extractor_node import extractor_node
from app.workflow.nodes.normalizer_node import normalize_node

workflow = StateGraph(IngestionState)

workflow.add_node("parse", parse_node)
workflow.add_node("chunk", chunk_node)
workflow.add_node("contextualize", context_node)  # NEW: Contextual enrichment
workflow.add_node("embed", embedder_node)
workflow.add_node("extract", extractor_node)
workflow.add_node("normalize", normalize_node)
workflow.add_node("ingest", ingest_node)


workflow.set_entry_point("parse")
workflow.add_edge("parse", "chunk")
workflow.add_edge("chunk", "contextualize")  # chunk -> contextualize -> embed
workflow.add_edge("contextualize", "embed")
workflow.add_edge("embed", "extract")
workflow.add_edge("extract", "normalize")
workflow.add_edge("normalize", "ingest")
workflow.add_edge("ingest", END)

ingestion_graph = workflow.compile()
