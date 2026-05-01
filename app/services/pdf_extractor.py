"""
PDF text extraction service using pdfplumber.
Returns structured data: raw full text + per-page dict.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import pdfplumber

logger = logging.getLogger(__name__)


def extract_pdf(file_path: str) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
    """
    Extract text from a PDF file.

    Returns:
        raw_text   : Full concatenated text from all pages.
        pages_json : {"page_1": "text...", "page_2": "text...", ...}
        meta_info  : {"total_pages": N, "file_size_kb": X, "file_path": "..."}

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if extraction yields no text at all.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    file_size_kb = round(path.stat().st_size / 1024, 2)
    pages_json: Dict[str, str] = {}
    raw_parts: list[str] = []

    with pdfplumber.open(str(path)) as pdf:
        total_pages = len(pdf.pages)

        for i, page in enumerate(pdf.pages, start=1):
            try:
                text = page.extract_text() or ""
                text = text.strip()
            except Exception as e:
                logger.warning(f"Page {i} extraction error in {file_path}: {e}")
                text = ""

            pages_json[f"page_{i}"] = text
            if text:
                raw_parts.append(f"[PAGE {i}]\n{text}")

    raw_text = "\n\n".join(raw_parts)

    if not raw_text.strip():
        logger.warning(f"No text extracted from: {file_path}")

    meta_info = {
        "total_pages": total_pages,
        "file_size_kb": file_size_kb,
        "file_path": str(path.resolve()),
        "file_name": path.name,
    }

    return raw_text, pages_json, meta_info


def pdf_name_from_path(file_path: str) -> str:
    """
    Derive the pdf_name key from a file path.
    e.g. '/pdfs/Annual Report 2024.pdf'  →  'annual_report_2024'
    """
    stem = Path(file_path).stem
    return stem.lower().replace(" ", "_").replace("-", "_")
