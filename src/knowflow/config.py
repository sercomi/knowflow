from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str = "postgresql+asyncpg://knowflow:knowflow@localhost:5432/knowflow"
    document_storage_path: Path = Path("/app/storage/documents")

    jwt_secret_key: str | None = Field(default=None, min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=15, gt=0)
    jwt_refresh_token_expire_days: int = Field(default=7, gt=0)

    openai_api_key: str | None = Field(default=None, min_length=1)
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int = Field(default=1536, gt=0)
    openai_model: str = "gpt-4.1-mini"
    openai_timeout: float = Field(default=30.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0)
    openai_evaluation_model: str = "gpt-4.1-mini"
    openai_evaluation_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    openai_evaluation_timeout: float = Field(default=30.0, gt=0)

    embedding_batch_size: int = Field(default=100, gt=0)

    rag_max_context_tokens: int = Field(default=6000, gt=0)
    rag_max_output_tokens: int = Field(default=2000, gt=0)
    rag_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    max_document_size_mb: int = Field(default=10, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    rag_model_context_window: int = Field(default=128000, gt=0)
    rag_retrieval_limit: int = Field(default=10, gt=0)

    @property
    def max_document_size_bytes(self) -> int:
        return self.max_document_size_mb * 1024 * 1024

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret_key(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("JWT_SECRET_KEY must be configured")
        return value

    @field_validator(
        "openai_embedding_model",
        "openai_model",
        "openai_evaluation_model",
    )
    @classmethod
    def validate_openai_models(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("OpenAI model cannot be empty")
        return value


settings = Settings()
