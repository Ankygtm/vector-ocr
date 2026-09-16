
"""Configuration models for vector-ocr."""

from typing import Any

from pydantic import BaseModel, Field


class PreprocessingConfig(BaseModel):
    """Configuration for image and document preprocessing."""

    deskew: bool = True
    denoise: bool = True
    contrast_enhancement: bool = True
    target_dpi: int = 300
    max_dimension: int | None = 4096


class LLMConfig(BaseModel):
    """Configuration for optional LLM-based semantic extraction."""

    model: str | None = None
    api_key: str | None = None
    api_base: str | None = None
    temperature: float = 0.0
    timeout: int = 60
    max_tokens: int = 4096

    # AWS Bedrock options
    aws_region_name: str | None = None
    aws_profile_name: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None

    extra: dict[str, Any] = Field(default_factory=dict)


class OCRConfig(BaseModel):
    """Global configuration for the OCR pipeline."""

    enable_preprocessing: bool = True
    enable_layout: bool = True
    enable_classification: bool = True
    enable_handwriting: bool = True
    enable_llm: bool = False

    ocr_engine: str = "auto"  # "auto", "paddle", "mock", "custom"
    handwriting_engine: str = "auto"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    confidence_threshold: float = 0.85

    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    extra: dict[str, Any] = Field(default_factory=dict)
