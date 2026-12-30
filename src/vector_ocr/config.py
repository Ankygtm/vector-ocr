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


class OCRConfig(BaseModel):
    enable_preprocessing: bool = True
    enable_layout: bool = True

    ocr_engine: str = "auto"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    confidence_threshold: float = 0.50

    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)

    extra: dict[str, Any] = Field(default_factory=dict)
