"""
LLM service:
  1. Load system prompt from analyze.yaml
  2. Build a LangChain chain: prompt → Groq LLM
  3. Pass the PDF raw_text as the human message
  4. All runs automatically traced in LangSmith
"""

import os
import logging
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from langchain_groq import ChatGroq
from langchain.schema import SystemMessage, HumanMessage
from langchain.callbacks.tracers import LangChainTracer
from langchain.callbacks.manager import CallbackManager

from app.config import settings

logger = logging.getLogger(__name__)


# ── Prompt loader ──────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_system_prompt(prompt_path: str) -> str:
    """Load and cache the system prompt from the YAML file."""
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    system_prompt = data.get("system", "").strip()
    if not system_prompt:
        raise ValueError("YAML prompt file must have a 'system' key with content.")

    logger.info(f"Loaded system prompt from {prompt_path}")
    return system_prompt


# ── LLM builder ───────────────────────────────────────────────────────────────

def build_llm() -> ChatGroq:
    """Instantiate the Groq LLM client."""
    return ChatGroq(
        groq_api_key=settings.GROQ_API_KEY,
        model_name=settings.GROQ_MODEL,
        temperature=0.2,
        max_tokens=4096,
    )


def configure_langsmith() -> None:
    """Apply LangSmith settings before invoking LangChain models."""
    os.environ["LANGCHAIN_TRACING_V2"] = str(settings.LANGCHAIN_TRACING_V2).lower()
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
    os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object from an LLM response."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("LLM did not return a JSON object.")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON response must be an object.")
    return parsed


async def classify_sector_from_sentence(
    sentence: str,
    candidate_pdf_names: list[str],
) -> dict[str, Any]:
    """
    Choose the best matching sector PDF for a user sentence.
    The run is traced separately in LangSmith for auditability.
    """
    if not candidate_pdf_names:
        raise ValueError("No candidate PDFs available for sector classification.")

    configure_langsmith()
    llm = build_llm()

    candidates = "\n".join(f"- {name}" for name in candidate_pdf_names)
    system_content = (
        "You classify a user sentence into exactly one sector PDF name.\n"
        "Choose only from the provided candidate pdf_name values.\n"
        "Return strict JSON only with these keys:\n"
        '  "pdf_name": string, one exact candidate value\n'
        '  "confidence": number between 0 and 1\n'
        '  "reason": short string\n'
        "Do not include markdown or extra text."
    )
    human_content = (
        f"Candidate pdf_name values:\n{candidates}\n\n"
        f"User sentence:\n{sentence}"
    )

    config = {
        "run_name": "classify_sector_from_sentence",
        "tags": ["sector-classification"],
        "metadata": {
            "sentence": sentence,
            "candidate_count": len(candidate_pdf_names),
            "model": settings.GROQ_MODEL,
        },
    }

    logger.info("Classifying sector for user sentence.")
    response = await llm.ainvoke(
        [
            SystemMessage(content=system_content),
            HumanMessage(content=human_content),
        ],
        config=config,
    )

    parsed = _parse_json_object(response.content)
    pdf_name = str(parsed.get("pdf_name", "")).strip()
    if pdf_name not in candidate_pdf_names:
        raise ValueError(f"LLM returned unknown pdf_name: {pdf_name!r}")

    try:
        confidence = float(parsed.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "pdf_name": pdf_name,
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": str(parsed.get("reason", "")).strip(),
    }


# ── Main entrypoint ────────────────────────────────────────────────────────────

async def analyze_document(
    pdf_name: str,
    raw_text: str,
    total_pages: int,
    user_query: str | None = None,
) -> str:
    """
    Send extracted PDF text to Groq LLM with the YAML system prompt.
    LangSmith tracing is enabled automatically via environment variables.

    Args:
        pdf_name   : Used as the LangSmith run name for traceability.
        raw_text   : Full extracted text from the PDF.
        total_pages: Page count (injected into human message context).

    Returns:
        LLM response string.
    """
    configure_langsmith()

    system_prompt = load_system_prompt(settings.PROMPT_PATH)
    llm = build_llm()

    # Truncate extremely long documents to avoid token limits
    # Groq llama3-8b context = ~8192 tokens ≈ ~6000 words
    max_chars = 20_000
    if len(raw_text) > max_chars:
        logger.warning(
            f"{pdf_name}: text truncated from {len(raw_text)} to {max_chars} chars."
        )
        raw_text = raw_text[:max_chars] + "\n\n[... DOCUMENT TRUNCATED ...]"

    human_content = (
        f"PDF Name: {pdf_name}\n"
        f"Total Pages: {total_pages}\n\n"
        f"User Query / Sentence: {user_query or 'General sector analysis'}\n\n"
        f"--- DOCUMENT TEXT START ---\n"
        f"{raw_text}\n"
        f"--- DOCUMENT TEXT END ---"
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_content),
    ]

    # LangSmith tags and metadata for filtering runs in the dashboard
    config = {
        "run_name": f"analyze_{pdf_name}",
        "tags": ["pdf-analysis", pdf_name],
        "metadata": {
            "pdf_name": pdf_name,
            "total_pages": total_pages,
            "user_query": user_query,
            "model": settings.GROQ_MODEL,
        },
    }

    logger.info(f"Calling Groq ({settings.GROQ_MODEL}) for: {pdf_name}")

    response = await llm.ainvoke(messages, config=config)
    return response.content
