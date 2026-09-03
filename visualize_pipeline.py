import os
import json
import shutil
from pathlib import Path

# 0. Clean up old milvus db to apply auto_id=True changes
# DO THIS BEFORE IMPORTING GRAPH WHICH INITIALIZES MILVUS CLIENT
db_path = Path("milvus_demo.db")
if db_path.exists():
    if db_path.is_dir():
        shutil.rmtree(db_path)
    else:
        db_path.unlink()
    print(f"Deleted old {db_path} to recreate collections with auto_id=True.")

from app.workflow.ingestion_graph import ingestion_graph
from app.workflow.state import IngestionState

def main():

    # 1. Use an actual uploaded file
    # Taking the first PDF from the uploads directory
    uploads_dir = Path("app/uploads")
    pdf_files = list(uploads_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in app/uploads!")
        return
        
    test_file = pdf_files[0]
    print(f"Using actual uploaded file: {test_file.absolute()}")
    
    # 2. Setup initial state
    initial_state = IngestionState(
        document_id=test_file.stem,
        file_path=str(test_file.absolute()),
        text="",
        chunks=[],
        embeddings=[],
        extracted_graph=None,
        normalized_graph=None,
        results={}
    )

    print("\n" + "="*60)
    print("🚀 STARTING LANGGRAPH PIPELINE VISUALIZATION")
    print("="*60)

    # 3. Stream the graph to see output after each node
    for step in ingestion_graph.stream(initial_state):
        for node_name, state_update in step.items():
            print(f"\n🟢 LAYER COMPLETED: {node_name.upper()}")
            print("-" * 60)
            
            # Print what was added/updated in this layer
            if node_name == "parse":
                print(f"Extracted Text Length: {len(state_update.get('text', ''))} characters")
                print(f"Text Preview: {state_update.get('text', '').strip()[:100]}...")
                
            elif node_name == "chunk":
                chunks = state_update.get("chunks", [])
                print(f"Generated {len(chunks)} chunks.")
                if chunks:
                    print(f"Chunk 1 Preview: {getattr(chunks[0], 'text', str(chunks[0]))[:100]}...")
                    
            elif node_name == "embed":
                embeddings = state_update.get("embeddings", [])
                print(f"Generated {len(embeddings)} embeddings.")
                if embeddings:
                    print(f"Embedding 1 Dimensions: {len(embeddings[0])}")
                    print(f"Embedding 1 Preview: {embeddings[0][:5]}...")
                    
            elif node_name == "extract":
                graph = state_update.get("extracted_graph")
                if graph:
                    print(f"Extracted {len(graph.entities)} Entities & {len(graph.relationships)} Relationships")
                    if graph.entities:
                        print(f"Entity 1: {graph.entities[0].entity_name} ({graph.entities[0].entity_type})")
                else:
                    print("No graph extracted.")
                    
            elif node_name == "normalize":
                graph = state_update.get("normalized_graph")
                if graph:
                    print(f"Normalized into {len(graph.entities)} Entities & {len(graph.relationships)} Relationships")
                else:
                    print("No normalized graph.")
                    
            elif node_name == "ingest":
                results = state_update.get("results", {})
                print("Ingestion Results:")
                print(json.dumps(results.get("inserted", {}), indent=2))
                
            print("="*60)

if __name__ == "__main__":
    main()
