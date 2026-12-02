"""Central config. Everything comes from the environment so the same code
runs locally and in production with different values."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://jobs:jobs@localhost:5433/jobs"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384

    recall_k: int = 50      # Stage 1: cheap vector recall
    rerank_k: int = 10      # Stage 2: expensive LLM re-rank


@lru_cache
def settings() -> Settings:
    return Settings()
