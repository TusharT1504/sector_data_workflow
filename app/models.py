from sqlalchemy import Column, String, JSON, DateTime, Text, Integer
from sqlalchemy.sql import func
from app.database import Base


class PDFDocument(Base):
    """
    Stores extracted text from each PDF.

    pdf_name   → used as primary key and API path param  (e.g. "annual_report_2024")
    raw_text   → full concatenated text of all pages
    pages_json → {"page_1": "...", "page_2": "...", ...}
    meta_info  → {"total_pages": 12, "file_size_kb": 340, "file_path": "..."}
    """

    __tablename__ = "pdf_documents"

    pdf_name    = Column(String(255), primary_key=True, index=True)
    file_path   = Column(String(512), nullable=True)
    raw_text    = Column(Text, nullable=True)
    pages_json  = Column(JSON, nullable=True)
    meta_info   = Column(JSON, nullable=True)
    total_pages = Column(Integer, nullable=True)
    created_at  = Column(DateTime(timezone=True), server_default=func.now())
    updated_at  = Column(DateTime(timezone=True), onupdate=func.now())

    def __repr__(self) -> str:
        return f"<PDFDocument pdf_name={self.pdf_name} pages={self.total_pages}>"
