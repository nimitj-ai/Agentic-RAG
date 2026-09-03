import os
import sys
import logging

logging.basicConfig(level=logging.INFO)
sys.path.append("/home/admin1/Downloads/downloads/Hybrid-RAG-main(1)/Hybrid-RAG-main")

# Load environment variables manually
os.environ["DATABASE_URL"] = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db"
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434"
os.environ["OLLAMA_MODEL"] = "qwen3:8b"
os.environ["LLM_PROVIDER"] = "ollama"

from app.agents.crew import FintechRAGCrew

def main():
    try:
        crew = FintechRAGCrew()
        print("Crew initialized. Running query...")
        result = crew.run("tell me about fintech")
        print("Result:", result)
    except Exception as e:
        print("ERROR:", e)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
