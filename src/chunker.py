from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import re

from src.loader import RawDocument


# Section headings found in the Dune Imperium rulebook

SECTION_PATTERNS = [
    r"^(Phase \d+[:\s].+)$",
    r"^(Player Turn\s*[–-]\s*.+)$",
    r"^(Game Overview.*)$",
    r"^(Setup|Factions|Leaders|Agents|Intrigue Cards)$",
    r"^(Board Space Guide|Icon Guide|Strategy Tips|Clarifications)$",
    r"^(House Hagal|Solo Play|Two-Player Games)$",
]

def _extract_section(text: str) -> str:
    """Return the first heading found in the chunk, or 'General'."""
    for line in text.split("\n")[:4]:  # headings near top of chunk
        line = line.strip()
        for pat in SECTION_PATTERNS:
            if re.match(pat, line, re.IGNORECASE):
                return line
    return "General"


def chunk_documents(
    raw_docs: list[RawDocument],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Priority: paragraph → newline → sentence → word
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for raw in raw_docs:
        splits = splitter.split_text(raw.text)

        for i, text in enumerate(splits):
            chunks.append(Document(
                page_content=text,
                metadata={
                    "source":      raw.source,
                    "filename":    raw.metadata.get("filename", ""),
                    "page":        raw.page,
                    "doc_type":    raw.doc_type,
                    "chunk_index": i,
                    "total_chunks": len(splits),
                    "char_count":  len(text),
                    "section": _extract_section(text),
                }
            ))
    print(f"Chunking complete: {len(raw_docs)} pages → {len(chunks)} chunks")
    return chunks