"""Environment-backed API configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings shared by the API application."""

    app_env: Literal["development", "test", "production"] = "development"
    app_version: str = "0.1.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"
    frontend_origin: str = "http://localhost:3000"
    hf_space_url: AnyHttpUrl | None = None
    hf_token: SecretStr | None = None
    hf_space_api_name: str = "summarize"
    hf_space_timeout_seconds: float = 300
    hf_expected_adapter_sha256: str | None = Field(
        default="a8ed6b85c522b5d5edacf4ad04d7d19ccfc78092c385745d53ba4013f460299b",
        pattern=r"^[0-9a-f]{64}$",
    )
    document_max_upload_mib: int = Field(default=10, ge=1, le=50)
    document_max_pdf_pages: int = Field(default=30, ge=1, le=200)
    document_max_extracted_characters: int = Field(default=100_000, ge=50, le=500_000)
    document_max_docx_expanded_mib: int = Field(default=50, ge=1, le=250)
    document_parse_timeout_seconds: float = Field(default=60, gt=0, le=60)
    document_keyword_count: int = Field(default=10, ge=3, le=20)

    @field_validator("hf_space_url", "hf_token", "hf_expected_adapter_sha256", mode="before")
    @classmethod
    def empty_remote_values_are_unset(cls, value: object) -> object:
        """Allow the development Compose stack to omit remote inference settings."""

        return None if value == "" else value

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
