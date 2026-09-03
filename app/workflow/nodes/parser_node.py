from pathlib import Path

from app.rag.parser_ import DocumentParser
from app.workflow.state import IngestionState

paerser = DocumentParser()


def parse_node(state: IngestionState):
    """
    Parses the document at the given file path and updates the state with the extracted text.
    """
    file_path = state["file_path"]
    if isinstance(file_path, str):
        file_path = Path(file_path)

    text_content = paerser.parse(file_path)
    state["text"] = text_content
    return state