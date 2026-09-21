"""Configuration models for vector-ocr."""

from typing import Any
from pydantic import BaseModel, Field


class PreprocessingConfig(BaseModel):
    crop_text: bool = False
    deskew: bool = True
    denoise: bool = False
    contrast_enhancement: bool = False
    binarize: bool = False
    normalize_illumination: bool = False
    target_dpi: int = 300
    max_dimension: int | None = 4096


class LLMConfig(BaseModel):
    model: str | None = None
    api_key: str | None = None
    api_base: str | None = None
    temperature: float = 0.0
    timeout: int = 60
    max_tokens: int = 4096

    aws_region_name: str | None = None
    aws_profile_name: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None

    extra: dict[str, Any] = Field(default_factory=dict)


class OCRConfig(BaseModel):
    enable_preprocessing: bool = True
    enable_layout: bool = True
    enable_llm: bool = False

    ocr_engine: str = "auto"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    confidence_threshold: float = 0.50

    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    extra: dict[str, Any] = Field(default_factory=dict)
