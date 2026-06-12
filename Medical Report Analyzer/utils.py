"""
utils.py — Text extraction helpers for PDFs, TXT, and Markdown files.
Handles pdfplumber (primary) with pypdf fallback, plus table extraction.
"""

import re
import hashlib
from pathlib import Path
from typing import Optional


# ─── PDF Extraction ────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file.
    Primary: pdfplumber (better layout/table support)
    Fallback: pypdf
    """
    text = ""

    # --- Primary: pdfplumber ---
    try:
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            pages = []
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                table_text = _extract_tables_pdfplumber(page)
                combined = page_text
                if table_text:
                    combined += "\n\n[TABLE DATA]\n" + table_text
                pages.append(combined)
            text = "\n\n--- PAGE BREAK ---\n\n".join(pages)

        if text.strip():
            return clean_text(text)

    except Exception as e:
        print(f"[pdfplumber failed] {e}, trying pypdf...")

    # --- Fallback: pypdf ---
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        text = "\n\n".join(pages)
        return clean_text(text)

    except Exception as e:
        print(f"[pypdf also failed] {e}")
        return ""


def _extract_tables_pdfplumber(page) -> str:
    """
    Extract tables from a pdfplumber page and convert them to readable text.
    Returns a string like: 'Header1 | Header2\nVal1 | Val2'
    """
    try:
        tables = page.extract_tables()
        if not tables:
            return ""
        result = []
        for table in tables:
            rows = []
            for row in table:
                # Replace None with empty string, strip whitespace
                cleaned = [str(cell).strip() if cell else "" for cell in row]
                rows.append(" | ".join(cleaned))
            result.append("\n".join(rows))
        return "\n\n".join(result)
    except Exception:
        return ""


# ─── Generic Text Extraction ───────────────────────────────────────────────────

def extract_text(file_path: str) -> str:
    """
    Dispatch to the correct extractor based on file extension.
    Supports: .pdf, .txt, .md, .markdown
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext in (".txt", ".md", ".markdown"):
        return extract_text_from_text_file(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def extract_text_from_text_file(file_path: str) -> str:
    """Read plain text or markdown files."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return clean_text(f.read())
    except Exception as e:
        print(f"[Text file read error] {e}")
        return ""


def extract_text_from_uploaded_file(uploaded_file) -> str:
    """
    Extract text from a Streamlit UploadedFile object.
    Saves to a temp file, extracts, then deletes it.
    """
    import tempfile, os

    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        text = extract_text(tmp_path)
    finally:
        os.unlink(tmp_path)

    return text


# ─── Text Cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Normalise whitespace, remove control characters, and strip excess blank lines.
    """
    # Remove null bytes and other non-printable chars (keep newlines/tabs)
    text = re.sub(r'[^\x09\x0A\x0D\x20-\x7E\x80-\xFF]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'[ \t]+', ' ', text)
    # Collapse 3+ newlines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ─── MD5 Hashing ───────────────────────────────────────────────────────────────

def compute_md5(file_path: str) -> str:
    """Return MD5 hex digest of a file (for deduplication)."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_md5_bytes(data: bytes) -> str:
    """Return MD5 hex digest of raw bytes."""
    return hashlib.md5(data).hexdigest()


# ─── JSON Safety ───────────────────────────────────────────────────────────────

def safe_parse_json(text: str) -> Optional[dict | list]:
    """
    Attempt to parse JSON from LLM output.
    Tries: raw → strip fences → extract first {...} or [...] block.
    Returns None on failure.
    """
    import json

    # 1. Try raw parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # 2. Strip markdown fences
    stripped = re.sub(r'```(?:json)?', '', text).strip().rstrip('`').strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass

    # 3. Extract first JSON object or array
    match = re.search(r'(\{.*\}|\[.*\])', stripped, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass

    return None


# ─── Misc Helpers ──────────────────────────────────────────────────────────────

def truncate_text(text: str, max_chars: int = 4000) -> str:
    """Truncate text to a maximum number of characters, appending ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
