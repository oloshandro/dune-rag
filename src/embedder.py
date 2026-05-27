import os
from typing import Optional
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FAISS_PATH = "faiss_index"

_embedding_model: Optional[HuggingFaceEmbeddings] = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            # normalize_embeddings=True makes L2 distance == cosine distance
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_model

def build_vector_store(chunks: list[Document]) -> FAISS:
    print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embeddings = get_embedding_model()
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(FAISS_PATH)   # persist to disk
    print(f"FAISS index saved to '{FAISS_PATH}/'")
    return store

def load_vector_store() -> Optional[FAISS]:
    if not os.path.exists(FAISS_PATH):
        return None
    embeddings = get_embedding_model()
    vector_store = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True,   # safe for local files we created
    )

    return vector_store