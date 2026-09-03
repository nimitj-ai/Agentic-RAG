from app.rag.chunker_ import Chunker
from app.workflow.state import IngestionState

chunker = Chunker()

def chunk_node(state: IngestionState):
    """
    Splits the text in the state into chunks and updates the state with the list of chunks.
    """
    chunks = chunker.split_text(state["text"], state["document_id"])
    state["chunks"] = chunks
    return state