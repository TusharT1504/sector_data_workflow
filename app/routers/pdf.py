"""
PDF API Router

Routes:
  GET  /{pdf_name}           → Fetch text from DB, send to Groq, return analysis
  GET  /raw/{pdf_name}       → Return raw stored JSON record (debug)
  GET  /list/all             → List all ingested PDFs
  POST /sector/query         → Detect sector from a sentence, then analyze that PDF
  POST /ingest/{pdf_name}    → Trigger ingestion of a specific PDF by name
  POST /ingest/bulk          → Ingest all PDFs in the configured folder
"""

import os
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.database import get_db
from app.models import PDFDocument
from app.schemas import (
    PDFAnalysisResponse,
    PDFRecord,
    PDFListItem,
    IngestResponse,
    BulkIngestResponse,
    SectorQueryRequest,
    SectorQueryResponse,
)
from app.services.llm_service import analyze_document, classify_sector_from_sentence
from app.services.ingestion import ingest_pdf
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


# ── 1. SENTENCE TOOL: Detect sector, then analyze matching PDF ────────────────

@router.post("/sector/query", response_model=SectorQueryResponse)
async def query_sector_from_sentence(
    payload: SectorQueryRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Accept a sentence, classify it into one ingested sector PDF, then run analysis.
    Both the classification and PDF analysis calls are traced in LangSmith.
    """
    docs_result = await db.execute(
        select(PDFDocument).order_by(PDFDocument.pdf_name.asc())
    )
    docs = docs_result.scalars().all()

    if not docs:
        raise HTTPException(
            status_code=404,
            detail="No PDFs found. Ingest sector PDFs first via POST /pdf/ingest/bulk.",
        )

    candidate_pdf_names = [doc.pdf_name for doc in docs]
    try:
        sector_match = await classify_sector_from_sentence(
            sentence=payload.sentence,
            candidate_pdf_names=candidate_pdf_names,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    doc_by_name = {doc.pdf_name: doc for doc in docs}
    doc = doc_by_name.get(sector_match["pdf_name"])
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"Detected PDF '{sector_match['pdf_name']}' was not found.",
        )

    if not doc.raw_text or not doc.raw_text.strip():
        raise HTTPException(
            status_code=422,
            detail=f"PDF '{doc.pdf_name}' was ingested but contains no extractable text.",
        )

    llm_response = await analyze_document(
        pdf_name=doc.pdf_name,
        raw_text=doc.raw_text,
        total_pages=doc.total_pages or 0,
        user_query=payload.sentence,
    )

    return SectorQueryResponse(
        input_sentence=payload.sentence,
        detected_pdf_name=doc.pdf_name,
        confidence=sector_match["confidence"],
        reason=sector_match["reason"],
        llm_response=llm_response,
        total_pages=doc.total_pages or 0,
        model=settings.GROQ_MODEL,
        langsmith_run_url=f"https://smith.langchain.com/projects/{settings.LANGCHAIN_PROJECT}",
    )


# ── 2. MAIN ENDPOINT: Analyze a PDF by name ────────────────────────────────────

@router.get("/{pdf_name}", response_model=PDFAnalysisResponse)
async def analyze_pdf(
    pdf_name: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Main endpoint.
    - Fetches extracted text from PostgreSQL using pdf_name.
    - Sends text + YAML prompt to Groq LLM.
    - Returns structured LLM analysis.
    - Run is automatically traced in LangSmith.
    """
    # Fetch from DB
    result = await db.execute(
        select(PDFDocument).where(PDFDocument.pdf_name == pdf_name)
    )
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"PDF '{pdf_name}' not found. Ingest it first via POST /ingest/{pdf_name}",
        )

    if not doc.raw_text or not doc.raw_text.strip():
        raise HTTPException(
            status_code=422,
            detail=f"PDF '{pdf_name}' was ingested but contains no extractable text.",
        )

    # Call LLM
    llm_response = await analyze_document(
        pdf_name=doc.pdf_name,
        raw_text=doc.raw_text,
        total_pages=doc.total_pages or 0,
    )

    return PDFAnalysisResponse(
        pdf_name=doc.pdf_name,
        llm_response=llm_response,
        total_pages=doc.total_pages or 0,
        model=settings.GROQ_MODEL,
        langsmith_run_url=f"https://smith.langchain.com/projects/{settings.LANGCHAIN_PROJECT}",
    )


# ── 3. RAW RECORD (debug / admin) ─────────────────────────────────────────────

@router.get("/raw/{pdf_name}", response_model=PDFRecord)
async def get_raw_record(
    pdf_name: str,
    db: AsyncSession = Depends(get_db),
):
    """Return the raw stored record for a PDF (text + pages JSON)."""
    result = await db.execute(
        select(PDFDocument).where(PDFDocument.pdf_name == pdf_name)
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"PDF '{pdf_name}' not found.")
    return doc


# ── 4. LIST ALL PDFs ───────────────────────────────────────────────────────────

@router.get("/list/all", response_model=list[PDFListItem])
async def list_pdfs(
    db: AsyncSession = Depends(get_db),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
):
    """List all ingested PDFs with their names and page counts."""
    result = await db.execute(
        select(PDFDocument)
        .order_by(PDFDocument.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    docs = result.scalars().all()
    return docs


# ── 5. INGEST SINGLE PDF ───────────────────────────────────────────────────────

@router.post("/ingest/{pdf_name}", response_model=IngestResponse)
async def ingest_single(
    pdf_name: str,
    overwrite: bool = Query(False, description="Re-ingest even if already in DB"),
    db: AsyncSession = Depends(get_db),
):
    """
    Ingest a single PDF by its name (without .pdf extension).
    The file must exist in the configured PDF_FOLDER.
    """
    pdf_folder = Path(settings.PDF_FOLDER)
    # Try exact match first, then case-insensitive
    candidates = list(pdf_folder.glob(f"{pdf_name}.pdf")) + \
                 list(pdf_folder.glob(f"{pdf_name}.PDF"))

    if not candidates:
        raise HTTPException(
            status_code=404,
            detail=f"No PDF file matching '{pdf_name}.pdf' in folder '{pdf_folder}'.",
        )

    file_path = str(candidates[0])
    result = await ingest_pdf(file_path=file_path, db=db, overwrite=overwrite)

    return IngestResponse(
        message=f"PDF '{result['pdf_name']}' {result['status']} successfully.",
        pdf_name=result["pdf_name"],
        total_pages=result["total_pages"],
        file_path=result["file_path"],
    )


# ── 6. BULK INGEST ALL PDFs ────────────────────────────────────────────────────

@router.post("/ingest/bulk", response_model=BulkIngestResponse)
async def ingest_bulk(
    overwrite: bool = Query(False),
    db: AsyncSession = Depends(get_db),
):
    """
    Scan PDF_FOLDER and ingest all .pdf files found.
    Skips files already in DB unless overwrite=True.
    """
    pdf_folder = Path(settings.PDF_FOLDER)
    if not pdf_folder.exists():
        raise HTTPException(
            status_code=404,
            detail=f"PDF folder '{pdf_folder}' does not exist.",
        )

    pdf_files = list(pdf_folder.glob("*.pdf")) + list(pdf_folder.glob("*.PDF"))

    if not pdf_files:
        raise HTTPException(
            status_code=404,
            detail=f"No PDF files found in '{pdf_folder}'.",
        )

    succeeded = []
    failed = []

    for pdf_path in pdf_files:
        try:
            result = await ingest_pdf(
                file_path=str(pdf_path),
                db=db,
                overwrite=overwrite,
            )
            succeeded.append(result["pdf_name"])
        except Exception as e:
            logger.error(f"Failed to ingest {pdf_path.name}: {e}")
            failed.append({"file": pdf_path.name, "error": str(e)})

    return BulkIngestResponse(
        total_files=len(pdf_files),
        succeeded=succeeded,
        failed=failed,
    )
