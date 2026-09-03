from app.workflow.state import IngestionState
from app.rag.embedder import DocumentEmbedder

embedder = DocumentEmbedder()

def embedder_node(state: IngestionState):
    """
    Embeds the chunks in the state and updates the state with the list of embeddings.
    """
    texts_to_embed = [chunk.text for chunk in state["chunks"]]
    embeddings = embedder.embed_chunks(texts_to_embed)
    state["embeddings"] = embeddings
    return state