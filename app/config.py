from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    data_dir: Path = Path("data")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 700
    chunk_overlap: int = 100
    retrieval_k: int = 5
    model_name: str | None = None
    chroma_collection: str = "legal_documents"

    class Config:
        env_prefix = "LEXIBOT_"


settings = Settings()
