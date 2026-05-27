from langchain.schema import Document
from langchain_community.vectorstores import FAISS


def retrieve(
    query: str,
    vector_store: FAISS,
    top_k: int = 4,
) -> list[tuple[Document, float]]:
    """Return top_k (Document, cosine_score) tuples, sorted descending."""
    # FAISS IndexFlatL2 returns squared L2 distance. Embeddings are
    # L2-normalised (embedder.py), so ||a-b||² = 2 - 2·cos
    # → cos = 1 - dist/2. No need to re-embed candidates.
    candidates = vector_store.similarity_search_with_score(query, k=top_k)
    return [(doc, 1.0 - dist / 2.0) for doc, dist in candidates]


def format_retrieved_docs(scored_docs: list) -> str:
    """Format retrieved chunks into a numbered context string for the LLM prompt."""
    parts = []
    for i, (doc, score) in enumerate(scored_docs, 1):
        m = doc.metadata
        label = (f"Section: {m.get('section','General')} | "
                 f"page {m.get('page',0) + 1} | "
                 f"score {score:.3f}")
        parts.append(f"[{i}] {label}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)
