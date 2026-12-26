"""Validated 12-factor settings loaded from environment variables."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the inference admission gateway."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    backend_base_url: str = "http://127.0.0.1:8001"
    backend_api_key: str = "EMPTY"
    model_name: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"

    # External HTTP timeouts and bounded retries
    request_timeout_s: float = Field(default=60.0, gt=0)
    connect_timeout_s: float = Field(default=5.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_base_delay_s: float = Field(default=0.25, gt=0)

    # Layer 1: admission control & backpressure
    rate_limit_rps: float = Field(default=8.0, gt=0)
    rate_limit_burst: int = Field(default=16, ge=1)
    max_in_flight: int = Field(default=8, ge=1)
    max_queue_depth: int = Field(default=16, ge=0)
    queue_wait_timeout_s: float = Field(default=10.0, gt=0)

    # Layer 5: guardrails & circuit breaker
    max_input_chars: int = Field(default=24_000, ge=1)
    max_output_tokens: int = Field(default=512, ge=1)
    cb_failure_threshold: int = Field(default=5, ge=1)
    cb_recovery_timeout_s: float = Field(default=15.0, gt=0)

    # SLO & unit-economics defaults
    slo_ttft_ms: float = Field(default=500.0, gt=0)
    slo_tpot_ms: float = Field(default=50.0, gt=0)
    gpu_hourly_cost_usd: float = Field(default=0.35, gt=0)

    # Observability
    log_level: str = "INFO"
    enable_gpu_telemetry: bool = True
