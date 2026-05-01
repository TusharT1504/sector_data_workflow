from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime


# ── Ingestion ──────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    message: str
    pdf_name: str
    total_pages: int
    file_path: str


class BulkIngestResponse(BaseModel):
    total_files: int
    succeeded: list[str]
    failed: list[Dict[str, str]]   # [{"file": "...", "error": "..."}]


# ── Main API response ─────────────────────────────────────────────────────────

class PDFAnalysisResponse(BaseModel):
    pdf_name: str
    llm_response: str
    total_pages: int
    model: str
    langsmith_run_url: Optional[str] = None


class SectorQueryRequest(BaseModel):
    sentence: str = Field(
        ...,
        min_length=3,
        description="Sentence used to detect the best matching sector PDF.",
    )


class SectorQueryResponse(BaseModel):
    input_sentence: str
    detected_pdf_name: str
    confidence: float = Field(..., ge=0, le=1)
    reason: str
    llm_response: str
    total_pages: int
    model: str
    langsmith_run_url: Optional[str] = None


# ── Raw record (admin / debug) ─────────────────────────────────────────────────

class PDFRecord(BaseModel):
    pdf_name: str
    raw_text: Optional[str] = None
    pages_json: Optional[Dict[str, Any]] = None
    meta_info: Optional[Dict[str, Any]] = None
    total_pages: Optional[int] = None
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ── List endpoint ──────────────────────────────────────────────────────────────

class PDFListItem(BaseModel):
    pdf_name: str
    total_pages: Optional[int]
    created_at: Optional[datetime]

    class Config:
        from_attributes = True
