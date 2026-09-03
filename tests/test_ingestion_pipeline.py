from pathlib import Path
from pprint import pprint

from app.workflow.ingestion_graph import ingestion_graph


PDF_PATH = Path("/home/user/rag-backend/app/db/jesc102.pdf")


def main():

    state = {
        "document_id": "demo-doc-001",
        "file_path": str(PDF_PATH),
        "text": "",
        "chunks": [],
        "embeddings": [],
        "extracted_graph": None,
        "normalized_graph": None,
        "results": {},
    }

    print("=" * 80)
    print("STARTING INGESTION")
    print("=" * 80)

    final_state = ingestion_graph.invoke(state)

    print("\n")
    print("=" * 80)
    print("DOCUMENT")
    print("=" * 80)

    print(final_state["document_id"])

    print("\n")
    print("=" * 80)
    print("PARSED TEXT")
    print("=" * 80)

    print(final_state["text"][:1000])

    print("\n")
    print("=" * 80)
    print("CHUNKS")
    print("=" * 80)

    print("Total Chunks:", len(final_state["chunks"]))

    if final_state["chunks"]:
        pprint(final_state["chunks"][0])

    print("\n")
    print("=" * 80)
    print("EMBEDDINGS")
    print("=" * 80)

    print("Embedding Dimension:", len(final_state["embeddings"][0]))
    print(final_state["embeddings"][0][:20])

    print("\n")
    print("=" * 80)
    print("EXTRACTED GRAPH")
    print("=" * 80)

    pprint(final_state["extracted_graph"].model_dump())

    print("\n")
    print("=" * 80)
    print("NORMALIZED GRAPH")
    print("=" * 80)

    pprint(final_state["normalized_graph"].model_dump())

    print("\n")
    print("=" * 80)
    print("MILVUS INSERT RESULT")
    print("=" * 80)

    pprint(final_state["results"])


if __name__ == "__main__":
    main()