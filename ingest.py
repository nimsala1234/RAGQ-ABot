"""Extract PDF text and preserve physical PDF page numbers."""
from dataclasses import dataclass
import re
import fitz

@dataclass(frozen=True)
class Chunk:
    id: str
    page: int
    text: str


def extract_chunks(pdf_bytes: bytes, size: int = 180, overlap: int = 35) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError('Require 0 <= overlap < chunk size.')
    chunks = []
    with fitz.open(stream=pdf_bytes, filetype='pdf') as doc:
        if doc.needs_pass:
            raise ValueError('Password-protected PDFs are not supported.')
        for page_no, page in enumerate(doc, 1):
            words = re.sub(r'\s+', ' ', page.get_text(sort=True)).strip().split()
            for start in range(0, len(words), size - overlap):
                end = min(start + size, len(words))
                chunks.append(Chunk(f'C{len(chunks)+1:04d}', page_no, ' '.join(words[start:end])))
                if end == len(words):
                    break
    if not chunks:
        raise ValueError('No selectable text found. OCR the scanned PDF first.')
    return chunks
