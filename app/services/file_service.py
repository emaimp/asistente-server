import mimetypes
from pathlib import Path
from PyPDF2 import PdfReader
from docx import Document
from openpyxl import load_workbook


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
TEXT_EXTS = {".txt", ".csv", ".json", ".xml", ".md", ".py", ".js", ".html", ".css"}
DOCUMENT_EXTS = {".pdf", ".docx", ".doc"}
SPREADSHEET_EXTS = {".xlsx", ".xlsm"}

_TYPE_BY_EXT = {
    **{e: "image" for e in IMAGE_EXTS},
    **{e: "text" for e in TEXT_EXTS},
    **{e: "document" for e in DOCUMENT_EXTS},
    **{e: "spreadsheet" for e in SPREADSHEET_EXTS},
}

MAX_PAGES = 10
MAX_PAGE_CHARS = 3500
MAX_DOCUMENT_CHARS = MAX_PAGES * MAX_PAGE_CHARS
MAX_TEXT_CHARS = MAX_DOCUMENT_CHARS

MAX_SPREADSHEET_ROWS = 100
MAX_SPREADSHEET_COLS = 15
MAX_SPREADSHEET_CHARS = 4000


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

    if file_type == "spreadsheet":
        return read_xlsx(file_path)

    if file_type == "text":
        return read_text(file_path)

    return f"[FILE: {name} — type unknown]"


def read_text(file_path: str) -> str:
    """Read a plain text file, capped at MAX_TEXT_CHARS."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + "\n[... truncado]"
        return text
    except Exception as e:
        return f"[Error reading text: {e}]"


def read_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    try:
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages[:MAX_PAGES]:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n".join(text_parts) if text_parts else "[PDF: no text extracted]"
    except Exception as e:
        return f"[Error reading PDF: {e}]"


def read_docx(file_path: str) -> str:
    """Extract text from a DOCX file, capped at MAX_DOCUMENT_CHARS."""
    try:
        doc = Document(file_path)
        parts = []
        total = 0
        truncated = False
        for p in doc.paragraphs:
            text = p.text.strip()
            if not text:
                continue
            total += len(text) + 1
            if total > MAX_DOCUMENT_CHARS:
                truncated = True
                break
            parts.append(text)
        result = "\n".join(parts)
        if truncated:
            result += "\n[... truncado]"
        return result
    except Exception as e:
        return f"[Error reading DOCX: {e}]"


def _fmt_cell(value) -> str:
    """Format a cell value for display in a markdown table."""
    if value is None:
        return ""
    text = str(value).replace("\n", " ").replace("|", "/").strip()
    return text[:50]


def read_xlsx(file_path: str) -> str:
    """Convert the first rows of each sheet in an XLSX file to markdown tables."""
    try:
        wb = load_workbook(file_path, read_only=True, data_only=True)
    except Exception as e:
        return f"[Error reading spreadsheet: {e}]"

    parts = []
    for ws in wb.worksheets:
        rows = []
        for i, row in enumerate(ws.iter_rows(max_row=MAX_SPREADSHEET_ROWS)):
            values = [_fmt_cell(c.value) for c in row[:MAX_SPREADSHEET_COLS]]
            if not any(values):
                continue
            rows.append(values)

        if not rows:
            continue

        total_rows = ws.max_row if ws.max_row is not None else len(rows)
        parts.append(f"### Hoja: {ws.title} (primeras {len(rows)} filas de {total_rows})")
        parts.append("")
        header = rows[0]
        parts.append("| " + " | ".join(header if any(header) else [""]) + " |")
        parts.append("|" + "|".join(["---"] * len(header)) + "|")
        for data_row in rows[1:]:
            parts.append("| " + " | ".join(data_row) + " |")
        parts.append("")

    wb.close()

    if not parts:
        return "[Spreadsheet: no data extracted]"

    text = "\n".join(parts).strip()
    if len(text) > MAX_SPREADSHEET_CHARS:
        text = text[:MAX_SPREADSHEET_CHARS] + "\n[... truncado]"
    return text


def get_file_info(file_path: str) -> dict:
    """Return the file metadata used by the flow."""
    p = Path(file_path)
    stat = p.stat() if p.exists() else None
    return {
        "size_bytes": stat.st_size if stat else 0,
        "mime_type": mimetypes.guess_type(str(p))[0] or "application/octet-stream",
    }
