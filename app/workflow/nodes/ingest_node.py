from app.Knowledge_graph.graph import KnowledgeGraph  # REUSED
from app.workflow.state import IngestionState  # REUSED

kg = KnowledgeGraph()  # UPDATED


def ingest_node(state: IngestionState):  # UPDATED
    graph_to_ingest = state.get("normalized_graph") or state.get("extracted_graph")  # NEW

    result = kg.ingest_document(  # UPDATED
        graph=graph_to_ingest,  # UPDATED
        chunks=state.get("chunks", []),  # UPDATED
        embedding=state.get("embeddings", []),  # UPDATED
    )

    state["results"] = result  # UPDATED
    return state  # UPDATED
