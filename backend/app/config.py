from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql+asyncpg://cogniguard:cogniguard_secret_password@localhost:5432/cogniguard_db"
    REDIS_URL: str = "redis://localhost:6379/0"
    OPENAI_API_KEY: str = ""
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"
    LLM_MODEL: str = "gpt-4o-mini"
    SEMANTIC_CACHE_THRESHOLD: float = 0.96
    FAITHFULNESS_THRESHOLD: float = 0.70
    TOP_K_RRF: int = 20
    TOP_K_FINAL: int = 5
    ENVIRONMENT: str = "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()