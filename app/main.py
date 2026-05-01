"""
PDF LLM API — FastAPI Entry Point

Startup sequence:
  1. Init PostgreSQL tables
  2. Mount all routers
  3. Expose health check
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import init_db
from app.routers import pdf as pdf_router
from app.config import settings

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — initializing database tables...")
    await init_db()
    logger.info("Database ready.")
    yield
    logger.info("Shutting down.")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="PDF LLM API",
    description=(
        "Extract text from PDFs, store in PostgreSQL, "
        "analyze with Groq LLM (llama3) using a YAML prompt, "
        "traced by LangSmith."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(pdf_router.router, prefix="/pdf", tags=["PDF"])


# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "ok",
        "model": settings.GROQ_MODEL,
        "langsmith_project": settings.LANGCHAIN_PROJECT,
        "tracing": settings.LANGCHAIN_TRACING_V2,
    }
