import os
import uuid
from dotenv import load_dotenv

from src.loader import load_pdf
from src.chunker import chunk_documents
from src.embedder import build_vector_store, load_vector_store, FAISS_PATH
from src.chat import ChatSession

load_dotenv()

PDF_PATH = "data/dune-imperium-rulebook.pdf"

def run_indexing_pipeline(pdf_path: str = PDF_PATH):
    print("Loading Dune Imperium rulebook...")
    raw_docs = load_pdf(pdf_path)

    if not raw_docs:
        print("No documents found.")
        return

    print("Chunking with metadata...")
    chunks = chunk_documents(raw_docs)
    print("Embedding + storing in FAISS")
    build_vector_store(chunks)
    print("\nIndexing complete. FAISS index saved to faiss_index/")


def run_chat_loop(top_k: int = 4):
    if not os.path.exists(FAISS_PATH):
        print(f"No FAISS index at '{FAISS_PATH}/'. Run run_indexing_pipeline() first.")
        return

    print("Loading FAISS index...")
    store = load_vector_store()
    if store is None:
        print("Failed to load vector store.")
        return

    session = ChatSession(store, session_id=str(uuid.uuid4()), top_k=top_k)
    print("\nDune: Imperium rules assistant. Type 'exit' to quit, 'clear' to reset history.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Bye.")
            break
        if query.lower() == "clear":
            session.clear()
            print("(history cleared)\n")
            continue

        result = session.chat(query)
        print(f"\nAssistant: {result['answer']}\n")
        for i, src in enumerate(result["sources"], 1):
            page = (src.get("page") or 0) + 1
            section = src.get("section", "General")
            print(f"  [{i}] {section} (page {page})")
        print()


if __name__ == "__main__":
    if not os.path.exists(FAISS_PATH):
        run_indexing_pipeline()
    run_chat_loop()

