"""Central config. Everything comes from the environment so the same code
runs locally and in production with different values."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://jobs:jobs@localhost:5433/jobs"
    groq_api_key: str = ""
    # Groq's rate-limit table lists gpt-oss-120b/20b and qwen3.8-27b.
    # llama-3.3-70b-versatile is "ContactSales" on the models page and is
    # absent from that table, so it is NOT a safe free-tier default.
    groq_model: str = "openai/gpt-oss-120b"

    # Free-tier ceiling is 8,000 tokens per minute, and that counts prompt
    # + completion together. Keep one request comfortably inside it.
    prompt_token_budget: int = 5000

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384

    recall_k: int = 50      # Stage 1: cheap vector recall
    rerank_k: int = 10      # Stage 2: expensive LLM re-rank


@lru_cache
def settings() -> Settings:
    return Settings()
