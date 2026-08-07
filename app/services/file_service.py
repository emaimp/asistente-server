import mimetypes
from pathlib import Path
from PyPDF2 import PdfReader
from docx import Document


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
TEXT_EXTS = {".txt", ".csv", ".json", ".xml", ".md", ".py", ".js", ".html", ".css"}
DOCUMENT_EXTS = {".pdf", ".docx", ".doc"}

_TYPE_BY_EXT = {
    **{e: "image" for e in IMAGE_EXTS},
    **{e: "text" for e in TEXT_EXTS},
    **{e: "document" for e in DOCUMENT_EXTS},
}


def detect_type(file_path: str) -> str:
    """Detect the file type category: image | text | document | unknown."""
    return _TYPE_BY_EXT.get(Path(file_path).suffix.lower(), "unknown")


async def save_upload(file, dest_dir: str) -> tuple[str, bytes]:
    """Save an UploadFile to disk and return (path, data)."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / file.filename
    data = await file.read()
    with open(path, "wb") as f:
        f.write(data)
    return str(path), data


def extract_content(file_path: str) -> str:
    """Detect file type and extract readable content."""
    name = Path(file_path).name
    file_type = detect_type(file_path)

    if file_type == "image":
        return f"[IMAGE: {name}]"

    if file_type == "document":
        if Path(file_path).suffix.lower() == ".pdf":
            return read_pdf(file_path)
        return read_docx(file_path)

    if file_type == "text":
        return read_text(file_path)

    return f"[FILE: {name} — type unknown]"


def read_text(file_path: str) -> str:
    """Read a plain text file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"[Error reading text: {e}]"


def read_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    try:
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages[:10]:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n".join(text_parts) if text_parts else "[PDF: no text extracted]"
    except Exception as e:
        return f"[Error reading PDF: {e}]"


def read_docx(file_path: str) -> str:
    """Extract text from a DOCX file."""
    try:
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        return f"[Error reading DOCX: {e}]"


def get_file_info(file_path: str) -> dict:
    """Return the file metadata used by the flow."""
    p = Path(file_path)
    stat = p.stat() if p.exists() else None
    return {
        "size_bytes": stat.st_size if stat else 0,
        "mime_type": mimetypes.guess_type(str(p))[0] or "application/octet-stream",
    }
