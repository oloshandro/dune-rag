from src.embedder import load_vector_store

s = load_vector_store()
for i, d in enumerate(s.docstore._dict.values()):
    m = d.metadata
    print(
        f"=== chunk {i} | page {m['page']+1} | section {m.get('section')} | "
        f"{m.get('chunk_index')}/{m.get('total_chunks')} | "
        f"{len(d.page_content)} chars ==="
    )
    print(d.page_content)
    print()
