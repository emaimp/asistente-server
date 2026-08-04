import asyncio
import os
import shutil
from pathlib import Path
from typing import Optional
from PyPDF2 import PdfReader
from docx import Document


async def save_upload(file, dest_dir: str) -> str:
    """Save an UploadFile to disk and return the path."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / file.filename
    data = await file.read()
    with open(path, "wb") as f:
        f.write(data)
    return str(path)


def extract_content(file_path: str) -> str:
    """Detect file type and extract readable content."""
    ext = Path(file_path).suffix.lower()

    if ext in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"):
        return f"[IMAGE: {Path(file_path).name}]"

    if ext == ".pdf":
        return read_pdf(file_path)

    if ext in (".docx", ".doc"):
        return read_docx(file_path)

    if ext in (".txt", ".csv", ".json", ".xml", ".md", ".py", ".js", ".html", ".css"):
        return read_text(file_path)

    return f"[FILE: {Path(file_path).name} — type unknown]"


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


def analyze_image(file_path: str) -> Optional[str]:
    """Return the image path for LLM vision analysis."""
    ext = Path(file_path).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"):
        return None
    return file_path


def rename_file(old_path: str, new_name: str) -> str:
    """Rename a file. Returns the new path."""
    old = Path(old_path)
    if not old.exists():
        raise FileNotFoundError(f"File not found: {old_path}")

    new_path = old.parent / new_name
    if new_path.exists() and new_path != old:
        raise FileExistsError(f"File already exists: {new_path}")

    old.rename(new_path)
    return str(new_path)


def move_file(src: str, dest_folder: str) -> str:
    """Move a file to a destination folder. Returns the new path."""
    src_path = Path(src)
    if not src_path.exists():
        raise FileNotFoundError(f"File not found: {src}")

    dest = Path(dest_folder)
    if not dest.exists():
        raise FileNotFoundError(f"Destination folder not found: {dest_folder}")

    dest_path = dest / src_path.name
    if dest_path.exists():
        raise FileExistsError(f"File already exists: {dest_path}")

    shutil.move(str(src_path), str(dest_path))
    return str(dest_path)


def validate_path(path: str) -> bool:
    """Validate that no path traversal exists."""
    normalized = os.path.normpath(path)
    return ".." not in normalized.split(os.sep)


def get_file_info(file_path: str) -> dict:
    """Return file metadata."""
    p = Path(file_path)
    stat = p.stat() if p.exists() else None
    return {
        "name": p.name,
        "extension": p.suffix.lower(),
        "size_bytes": stat.st_size if stat else 0,
        "path": str(p),
    }


def get_files_from_upload(files: list, dest_dir: str) -> list:
    """Save multiple uploaded files and return info for each."""
    saved = []
    for file in files:
        path = asyncio.run(save_upload(file, dest_dir))
        info = get_file_info(path)
        info["content"] = extract_content(path)
        saved.append(info)
    return saved
