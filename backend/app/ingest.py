from pathlib import Path

from pypdf import PdfReader

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) for the file."""
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]

    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]

    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, breaking at spaces where possible."""
    text = " ".join(text.split())  # collapse newlines / repeated spaces
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Don't cut a word in half: move back to the last space
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        # Step back by `overlap`, but always move forward at least 1 char
        start = max(end - overlap, start + 1)

    return chunks


def chunk_pages(pages: list[tuple[int, str]], chunk_size: int = 1000, overlap: int = 200) -> list[dict]:
    """Chunk every page and remember which page each chunk came from."""
    chunks = []
    for page_number, text in pages:
        for piece in chunk_text(text, chunk_size, overlap):
            chunks.append({"text": piece, "page": page_number})
    return chunks