from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LEXIBOT_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_name: str = "google/flan-t5-small"
    fine_tuned_model: str | None = None
    chroma_collection: str = "legal_documents"
    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_k: int = 5
    rerank_k: int = 3
    tavily_api_key: str | None = None


settings = Settings()