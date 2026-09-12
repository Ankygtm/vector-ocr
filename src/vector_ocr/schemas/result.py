"""Schemas for full document OCR results."""

from typing import Any

from pydantic import BaseModel, Field

from vector_ocr.schemas.region import OCRRegion


class PageResult(BaseModel):
    """OCR and layout analysis result for an individual page."""

    page_number: int = Field(default=1, ge=1, description="1-indexed page index")
    width: int = Field(default=0, ge=0, description="Page width in pixels")
    height: int = Field(default=0, ge=0, description="Page height in pixels")
    regions: list[OCRRegion] = Field(
        default_factory=list,
        description="All recognized regions sorted by reading order",
    )
    text: str = Field(default="", description="Aggregated full text of the page in natural reading order")
    tables: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Extracted table structures (rows, columns, headers)",
    )
    key_values: dict[str, str] = Field(
        default_factory=dict,
        description="Extracted key-value pairs (e.g. Total: 1000)",
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Page-level metadata")


class OCRResult(BaseModel):
    """Complete document OCR result containing all pages, metadata, and optional semantic extraction."""

    document: dict[str, Any] = Field(
        default_factory=lambda: {"status": "success"},
        description="Document-level info and metadata",
    )
    pages: list[PageResult] = Field(
        default_factory=list,
        description="List of individual page results",
    )
    full_text: str = Field(
        default="",
        description="Combined text from all pages",
    )
    extraction: dict[str, Any] | None = Field(
        default=None,
        description="Schema-validated or LLM-extracted structured data",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Execution provenance, pipeline version, timing, etc.",
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into a clean dictionary."""
        return self.model_dump(exclude_none=True)
