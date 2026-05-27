import base64
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import pymupdf
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage


VISION_PROMPT = (
    "Describe this image from a board game rulebook in 1-2 short sentences. "
    "Transcribe visible text, name components/cards/icons, and note key visual "
    "details (colors, counts, layout). Many images are tiny icons that represent "
    "a single game resource (e.g. spice, water, solari) — name the resource and stop. "
    "If the image is unreadable or you cannot tell what it shows, reply with exactly: SKIP"
)

REFUSAL_MARKERS = (
    "unable to see", "can't see", "cannot see", "unable to view",
    "i'm sorry", "provide the text", "i'm unable", "i am unable",
    "no image", "describe this image",
)

# Min pixel dimension to consider — board game icons are small but meaningful;
# anything smaller than this is almost certainly a decorative pixel/border.
DEFAULT_MIN_DIM = 24

_CAPTION_CACHE: dict[str, str | None] = {}
_vision_llm: ChatOpenAI | None = None


def _get_vision_llm() -> ChatOpenAI:
    global _vision_llm
    if _vision_llm is None:
        _vision_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return _vision_llm


def _is_refusal(caption: str) -> bool:
    low = caption.lower()
    return caption.strip().upper() == "SKIP" or any(m in low for m in REFUSAL_MARKERS)


def _caption_one(xref: int, doc, min_dim: int = DEFAULT_MIN_DIM) -> str | None:
    """Caption a single image by xref. Returns None for skipped/unreadable images."""
    info = doc.extract_image(xref)
    img_bytes = info["image"]

    try:
        with Image.open(BytesIO(img_bytes)) as im:
            if im.width < min_dim or im.height < min_dim:
                return None
    except Exception:
        return None

    h = hashlib.sha256(img_bytes).hexdigest()
    if h in _CAPTION_CACHE:
        return _CAPTION_CACHE[h]

    b64 = base64.b64encode(img_bytes).decode("ascii")
    ext = info.get("ext", "png")
    try:
        resp = _get_vision_llm().invoke([HumanMessage(content=[
            {"type": "text", "text": VISION_PROMPT},
            {"type": "image_url",
             "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
        ])])
        caption = " ".join(resp.content.split()).strip()
    except Exception:
        caption = ""

    if not caption or _is_refusal(caption):
        _CAPTION_CACHE[h] = None
        return None

    _CAPTION_CACHE[h] = caption
    return caption


def extract_page_with_captions(page, doc) -> str:
    """Merge text blocks and image captions in vertical reading order.

    Uses bbox Y-coordinates so each [IMAGE: ...] caption appears next to the
    surrounding text it illustrates, rather than being dumped at the page end.
    """
    items: list[tuple[float, str]] = []

    for blk in page.get_text("blocks"):
        x0, y0, x1, y1, text, block_no, block_type = blk
        if block_type == 0 and text.strip():
            items.append((y0, text.strip()))

    for img in page.get_image_info(xrefs=True):
        xref = img.get("xref", 0)
        if not xref:
            continue
        bbox = img.get("bbox") or (0, 0, 0, 0)
        caption = _caption_one(xref, doc)
        if caption:
            items.append((bbox[1], f"[IMAGE: {caption}]"))

    items.sort(key=lambda it: it[0])
    return "\n\n".join(text for _, text in items)


@dataclass
class RawDocument:
    text: str
    source: str #file path
    page: int
    doc_type: str  #"pdf_text" | "pdf_ocr" | "txt"
    metadata: dict = field(default_factory=dict)


def _collapse_consecutive_image_repeats(text: str) -> str:
    """Run-length encode consecutive identical [IMAGE: ...] blocks.

    The rulebook shows N copies of an icon in component grids (e.g. 4× the
    Conflict II card), and the caption cache returns the same text for each,
    producing N back-to-back duplicate caption blocks in the extraction.
    Collapse those runs into one block annotated `(×N)`.

    Only consecutive duplicates are collapsed. Non-image blocks and
    non-adjacent repeats are left intact (they may carry different context).
    """
    blocks = text.split("\n\n")
    out: list[str] = []
    for blk in blocks:
        stripped = blk.strip()
        if not out or not stripped.startswith("[IMAGE:"):
            out.append(blk)
            continue

        prev = out[-1].strip()
        if prev.endswith(")") and " (×" in prev:
            prev_base, count_part = prev.rsplit(" (×", 1)
            prev_count = int(count_part.rstrip(")"))
        else:
            prev_base, prev_count = prev, 1

        if prev_base == stripped:
            out[-1] = f"{prev_base} (×{prev_count + 1})"
        else:
            out.append(blk)
    return "\n\n".join(out)


# PDF loader — text layer with OCR fallback
def load_pdf(path: str) -> list[RawDocument]:
    documents = []
    with pymupdf.open(path) as doc:
        for page in doc:
            raw_text = page.get_text().strip()

            if len(raw_text) >= 50:
                # Position-aware merge: text blocks + image captions interleaved by Y
                text = extract_page_with_captions(page, doc)
                method = "pdf_text"
            else:
                # Scanned page — render to image, run OCR
                images = convert_from_path(
                    path, dpi=300,
                    first_page=page.number + 1,
                    last_page=page.number + 1
                )
                text = pytesseract.image_to_string(
                    images[0], lang="eng", config="--psm 6"
                ).strip()
                method = "pdf_ocr"

                # No reliable text boxes after OCR; append captions at end
                for img in page.get_image_info(xrefs=True):
                    xref = img.get("xref", 0)
                    if not xref:
                        continue
                    caption = _caption_one(xref, doc)
                    if caption:
                        text = (text + "\n\n" if text else "") + f"[IMAGE: {caption}]"

            if "[IMAGE:" in text:
                method += "+vision"
                text = _collapse_consecutive_image_repeats(text)

            if text:
                documents.append(RawDocument(
                    text=text, source=path,
                    page=page.number, doc_type=method,
                    metadata={"filename": Path(path).name}
                ))

    # Dump per-page extraction for manual quality inspection
    with open("extract_dump.txt", "w", encoding="utf-8") as f:
        for d in documents:
            f.write(f"\n===== page {d.page + 1}  [{d.doc_type}]  chars={len(d.text)} =====\n")
            f.write(d.text + "\n")
    print(f"Dumped {len(documents)} pages to extract_dump.txt")

    return documents
