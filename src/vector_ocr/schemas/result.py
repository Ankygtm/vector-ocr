"""Schemas for full document OCR results."""

from typing import Any

from pydantic import BaseModel, Field

from vector_ocr.schemas.region import CheckboxItem, LayoutBlock, OCRRegion


class PageResult(BaseModel):
    page_number: int = Field(default=1, ge=1, description="1-indexed page index")
    width: int = Field(default=0, ge=0, description="Page width in pixels")
    height: int = Field(default=0, ge=0, description="Page height in pixels")
    regions: list[OCRRegion] = Field(
        default_factory=list,
        description="All recognized regions sorted by reading order",
    )
    blocks: list[LayoutBlock] = Field(
        default_factory=list,
        description="Structured logical visual blocks",
    )
    text: str = Field(
        default="", description="Aggregated full text of the page in natural reading order"
    )
    tables: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Extracted table structures (rows, columns, headers)",
    )
    key_values: dict[str, str] = Field(
        default_factory=dict,
        description="Extracted key-value pairs (e.g. Total: 1000)",
    )
    checkboxes: list[CheckboxItem] = Field(
        default_factory=list,
        description="Extracted checkbox items with checked state and labels",
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Page-level metadata")


class OCRResult(BaseModel):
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
        description="Optional structured data populated by downstream consumers or deterministic extractors",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Execution provenance, pipeline version, timing, etc.",
    )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)
