"""Pull plain text out of supported files."""

from __future__ import annotations

import io
from pathlib import Path

from .errors import PiiError

TEXT_SUFFIXES = {".txt", ".md", ".csv", ".tsv", ".json", ".eml", ".log", ".xml", ".html", ".htm", ".yaml", ".yml", ""}


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = data.decode(enc)
            if enc == "utf-16" and not data[:2] in (b"\xff\xfe", b"\xfe\xff"):
                continue
            return text
        except UnicodeDecodeError:
            continue
    return data.decode("cp1252", errors="replace")


def extract_bytes(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        if not text.strip():
            raise PiiError("No text layer found in this PDF (scanned image). Run OCR first.")
        return text
    if suffix == ".docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        blocks = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                blocks.append("\t".join(cell.text for cell in row.cells))
        return "\n".join(blocks)
    if suffix in TEXT_SUFFIXES or suffix:
        return _decode(data)
    raise PiiError(f"Unsupported file type: {suffix}")


def extract_file(path: str) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        raise PiiError(f"File not found: {path}")
    return extract_bytes(p.name, p.read_bytes())
