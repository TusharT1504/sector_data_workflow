"""
Standalone bulk ingestion script.

Usage:
    python scripts/ingest_pdfs.py
    python scripts/ingest_pdfs.py --folder ./my_pdfs --overwrite

This runs outside FastAPI — creates its own DB session using the sync engine.
"""

import sys
import argparse
import logging
from pathlib import Path

# Add project root to path so app imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from app.config import settings
from app.models import PDFDocument
from app.database import Base
from app.services.pdf_extractor import extract_pdf, pdf_name_from_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def get_sync_engine():
    return create_engine(settings.SYNC_DATABASE_URL, echo=False)


def init_tables(engine):
    Base.metadata.create_all(engine)
    logger.info("Tables ensured.")


def ingest_one(file_path: str, session: Session, overwrite: bool = False) -> dict:
    pdf_name = pdf_name_from_path(file_path)

    existing = session.query(PDFDocument).filter_by(pdf_name=pdf_name).first()
    if existing and not overwrite:
        logger.info(f"  SKIP (already exists): {pdf_name}")
        return {"pdf_name": pdf_name, "status": "skipped", "pages": existing.total_pages}

    logger.info(f"  Extracting: {file_path}")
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
        session.add(doc)
        status = "created"

    session.commit()
    logger.info(f"  {status.upper()}: {pdf_name} ({meta_info['total_pages']} pages)")
    return {"pdf_name": pdf_name, "status": status, "pages": meta_info["total_pages"]}


def run_bulk(folder: str, overwrite: bool):
    pdf_folder = Path(folder)
    if not pdf_folder.exists():
        logger.error(f"Folder not found: {folder}")
        sys.exit(1)

    pdf_files = sorted(list(pdf_folder.glob("*.pdf")) + list(pdf_folder.glob("*.PDF")))
    logger.info(f"Found {len(pdf_files)} PDF(s) in '{folder}'")

    if not pdf_files:
        logger.warning("No PDFs found. Place your PDFs in the folder and retry.")
        return

    engine = get_sync_engine()
    init_tables(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    results = {"created": [], "updated": [], "skipped": [], "failed": []}

    for i, pdf_path in enumerate(pdf_files, 1):
        logger.info(f"[{i}/{len(pdf_files)}] {pdf_path.name}")
        try:
            r = ingest_one(str(pdf_path), session, overwrite)
            results[r["status"]].append(r["pdf_name"])
        except Exception as e:
            logger.error(f"  FAILED: {pdf_path.name} — {e}")
            results["failed"].append(pdf_path.name)

    session.close()

    # Summary
    print("\n" + "=" * 50)
    print("INGESTION COMPLETE")
    print("=" * 50)
    print(f"  Created : {len(results['created'])}")
    print(f"  Updated : {len(results['updated'])}")
    print(f"  Skipped : {len(results['skipped'])}")
    print(f"  Failed  : {len(results['failed'])}")
    if results["failed"]:
        print(f"\n  Failed files: {results['failed']}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bulk ingest PDFs into PostgreSQL")
    parser.add_argument(
        "--folder",
        default=settings.PDF_FOLDER,
        help=f"Path to PDF folder (default: {settings.PDF_FOLDER})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-ingest PDFs already in the database",
    )
    args = parser.parse_args()
    run_bulk(args.folder, args.overwrite)
