"""
Ingestion service: extract a PDF and persist it to PostgreSQL.
Used both by the bulk ingestion script and the optional API ingest endpoint.
"""

import logging
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models import PDFDocument
from app.services.pdf_extractor import extract_pdf, pdf_name_from_path

logger = logging.getLogger(__name__)


async def ingest_pdf(
    file_path: str,
    db: AsyncSession,
    overwrite: bool = False,
) -> dict:
    """
    Extract text from a PDF and store/update it in the database.

    Args:
        file_path : Absolute or relative path to the PDF file.
        db        : Active async SQLAlchemy session.
        overwrite : If True, re-extract and overwrite existing record.

    Returns:
        dict with pdf_name, total_pages, status ("created" | "updated" | "skipped").
    """
    pdf_name = pdf_name_from_path(file_path)

    # Check if record already exists
    result = await db.execute(
        select(PDFDocument).where(PDFDocument.pdf_name == pdf_name)
    )
    existing = result.scalar_one_or_none()

    if existing and not overwrite:
        logger.info(f"Skipping {pdf_name} — already in DB (use overwrite=True to re-ingest).")
        return {
            "pdf_name": pdf_name,
            "total_pages": existing.total_pages,
            "status": "skipped",
        }

    # Extract
    logger.info(f"Extracting: {file_path}")
    raw_text, pages_json, meta_info = extract_pdf(file_path)

    if existing:
        existing.raw_text    = raw_text
        existing.pages_json  = pages_json
        existing.meta_info   = meta_info
        existing.total_pages = meta_info["total_pages"]
        existing.file_path   = file_path
        status = "updated"
    else:
        doc = PDFDocument(
            pdf_name    = pdf_name,
            file_path   = file_path,
            raw_text    = raw_text,
            pages_json  = pages_json,
            meta_info   = meta_info,
            total_pages = meta_info["total_pages"],
        )
        db.add(doc)
        status = "created"

    await db.commit()
    logger.info(f"{status.capitalize()}: {pdf_name} ({meta_info['total_pages']} pages)")

    return {
        "pdf_name": pdf_name,
        "total_pages": meta_info["total_pages"],
        "file_path": file_path,
        "status": status,
    }
