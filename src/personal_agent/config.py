import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


class Settings(BaseModel):
    auth_mode: Literal["local", "multi"] = "local"
    session_hours: int = Field(24, ge=1, le=720)
    cookie_secure: bool = False
    local_container: bool = False
    public_origin: str = ""
    data_dir: Path = Path("agent_server_data")
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1, le=65535)
    workspace_max_bytes: int = Field(10 * 1024 * 1024, ge=1024, le=64 * 1024 * 1024)
    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = Field("gpt-4o-mini", min_length=1)
    llm_context_tokens: int = Field(16000, ge=2048)
    llm_output_tokens: int = Field(2000, ge=128)
    llm_timeout: float = Field(60, gt=0, le=600)
    llm_retries: int = Field(2, ge=0, le=5)
    llm_stream: bool = True
    agent_max_steps: int = Field(8, ge=1, le=32)
    agent_turn_token_budget: int = Field(0, ge=0, le=1_000_000)
    agent_approval_timeout: float = Field(120, gt=0, le=900)
    search_provider: Literal["auto", "duckduckgo", "tavily", "serper"] = "auto"
    web_public_dns: Literal["system", "cloudflare"] = "system"
    tavily_api_key: SecretStr = SecretStr("")
    serper_api_key: SecretStr = SecretStr("")
    index_pdf: bool = False
    retrieval_mode: Literal["fts", "fts_relaxed", "hybrid"] = "fts_relaxed"
    embedding_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    embedding_dimensions: int = Field(512, ge=64, le=4096)
    mcp_config_path: Path | None = None
    mcp_timeout: float = Field(30.0, gt=0, le=300)
    mcp_allow_multi_account: bool = False

    @field_validator("mcp_config_path", mode="before")
    @classmethod
    def optional_mcp_path(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def validate_endpoints(self):
        endpoints = {"LLM_BASE_URL": self.llm_base_url}
        if self.embedding_base_url:
            endpoints["EMBEDDING_BASE_URL"] = self.embedding_base_url
        for name, value in endpoints.items():
            error = f"{name} 必须是 HTTP(S) API 根地址，例如 https://api.openai.com/v1"
            try:
                endpoint = urlsplit(value)
                port = endpoint.port
            except ValueError as exc:
                raise ValueError(error) from exc
            if (
                endpoint.scheme not in {"http", "https"}
                or not endpoint.hostname
                or endpoint.username is not None
                or port == 0
                or "?" in value
                or "#" in value
            ):
                raise ValueError(error)
        if self.public_origin:
            origin = urlsplit(self.public_origin)
            if (
                origin.scheme not in {"http", "https"}
                or not origin.hostname
                or origin.username is not None
                or origin.path not in {"", "/"}
                or origin.query
                or origin.fragment
            ):
                raise ValueError("PUBLIC_ORIGIN 必须是 HTTP(S) 源地址，不含路径")
            self.public_origin = self.public_origin.rstrip("/")
        if self.llm_output_tokens > self.llm_context_tokens // 2:
            raise ValueError("LLM_OUTPUT_TOKENS 不得超过 LLM_CONTEXT_TOKENS 的一半")
        for provider in ("tavily", "serper"):
            if self.search_provider == provider and not getattr(self, f"{provider}_api_key"):
                raise ValueError(f"SEARCH_PROVIDER={provider} 需要 {provider.upper()}_API_KEY")
        return self

    @classmethod
    def load(cls, **overrides):
        load_dotenv(Path.cwd() / ".env")
        values = {
            name: os.environ[name.upper()]
            for name in cls.model_fields
            if name.upper() in os.environ
        }
        return cls.model_validate({**values, **overrides})
