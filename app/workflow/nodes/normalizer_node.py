from app.workflow.state import IngestionState
from app.Knowledge_graph.normalizer import GraphNormalizer

normalizer = GraphNormalizer()

def normalize_node(state: IngestionState) -> IngestionState:
    """
    Normalizes the extracted entities and relationships, resolving IDs
    and deduplicating nodes, then saves the result to the state.
    """
    extracted_graph = state.get("extracted_graph")
    if extracted_graph is None:
        state["normalized_graph"] = None
        return state

    normalized = normalizer.normalize(extracted_graph)
    state["normalized_graph"] = normalized
    return state
