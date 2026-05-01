from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Database
    DATABASE_URL: str = "postgresql+asyncpg://pdfuser:mypassword@localhost:5431/pdfdb"
    SYNC_DATABASE_URL: str = "postgresql://pdfuser:mypassword@localhost:5431/pdfdb"

    # Groq
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama3-8b-8192"

    # LangSmith
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "pdf-llm-api"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"

    # App paths
    PDF_FOLDER: str = "./pdfs"
    PROMPT_PATH: str = "./app/prompts/analyze.yaml"

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
