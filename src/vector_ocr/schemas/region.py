"""Schemas for OCR bounding regions and classification types."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RegionType(StrEnum):
    """Document region types recognized by layout detection."""

    TEXT = "text"
    TITLE = "title"
    HEADER = "header"
    FOOTER = "footer"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FIGURE = "figure"
    KEY_VALUE = "key_value"
    FORM = "form"
    LIST_ITEM = "list_item"
    UNKNOWN = "unknown"


class ContentType(StrEnum):
    """Classification of region content."""

    PRINTED = "printed"
    HANDWRITTEN = "handwritten"
    MIXED = "mixed"
    NON_TEXT = "non_text"
    UNKNOWN = "unknown"


class OCRRegion(BaseModel):
    """Represents a recognized OCR text region with spatial provenance and metadata."""

    text: str = Field(description="Recognized text in the region")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score [0.0 - 1.0]")
    bbox: list[int] = Field(
        default_factory=lambda: [0, 0, 0, 0],
        description="Bounding box coordinates [x_min, y_min, x_max, y_max]",
    )
    polygon: list[list[int]] | None = Field(
        default=None,
        description="Detailed polygon coordinates [[x1, y1], [x2, y2], ...]",
    )
    region_type: RegionType = Field(
        default=RegionType.TEXT,
        description="Structural layout type of the region",
    )
    content_type: ContentType = Field(
        default=ContentType.PRINTED,
        description="Classification of content (printed vs handwritten)",
    )
    handwriting: bool = Field(
        default=False,
        description="Convenience flag: True if content is handwritten or mixed",
    )
    page_number: int = Field(default=1, ge=1, description="1-indexed page number")
    engine: str | None = Field(default=None, description="Name of OCR engine that produced this region")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional region metadata")

    def model_post_init(self, context: Any) -> None:
        """Sync handwriting flag if content_type is set to HANDWRITTEN."""
        if self.content_type == ContentType.HANDWRITTEN:
            self.handwriting = True
        elif self.handwriting and self.content_type == ContentType.PRINTED:
            self.content_type = ContentType.HANDWRITTEN
