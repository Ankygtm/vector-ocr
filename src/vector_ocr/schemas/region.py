"""Schemas for OCR bounding regions and classification types."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RegionType(StrEnum):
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
    CHECKBOX = "checkbox"
    UNKNOWN = "unknown"


class ContentType(StrEnum):
    PRINTED = "printed"
    HANDWRITTEN = "handwritten"
    MIXED = "mixed"
    NON_TEXT = "non_text"
    UNKNOWN = "unknown"


class OCRRegion(BaseModel):
    text: str = Field(description="Recognized text in the region")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidence score [0.0 - 1.0]"
    )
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
    engine: str | None = Field(
        default=None, description="Name of OCR engine that produced this region"
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional region metadata")

    def model_post_init(self, context: Any) -> None:
        if self.content_type == ContentType.HANDWRITTEN:
            self.handwriting = True
        elif self.handwriting and self.content_type == ContentType.PRINTED:
            self.content_type = ContentType.HANDWRITTEN

    @property
    def x1(self) -> int:
        return self.bbox[0] if len(self.bbox) > 0 else 0

    @property
    def y1(self) -> int:
        return self.bbox[1] if len(self.bbox) > 1 else 0

    @property
    def x2(self) -> int:
        return self.bbox[2] if len(self.bbox) > 2 else self.x1

    @property
    def y2(self) -> int:
        return self.bbox[3] if len(self.bbox) > 3 else self.y1

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def vertical_overlap(self, other: Any) -> int:
        return max(0, min(self.y2, other.y2) - max(self.y1, other.y1))

    def horizontal_overlap(self, other: Any) -> int:
        return max(0, min(self.x2, other.x2) - max(self.x1, other.x1))

    def vertical_overlap_ratio(self, other: Any) -> float:
        min_h = min(self.height, other.height)
        if min_h <= 0:
            return 0.0
        return self.vertical_overlap(other) / float(min_h)

    def horizontal_overlap_ratio(self, other: Any) -> float:
        min_w = min(self.width, other.width)
        if min_w <= 0:
            return 0.0
        return self.horizontal_overlap(other) / float(min_w)

    def horizontal_gap(self, other: Any) -> int:
        if self.x2 < other.x1:
            return other.x1 - self.x2
        elif other.x2 < self.x1:
            return self.x1 - other.x2
        return 0

    def vertical_gap(self, other: Any) -> int:
        if self.y2 < other.y1:
            return other.y1 - self.y2
        elif other.y2 < self.y1:
            return self.y1 - other.y2
        return 0

    def center_distance(self, other: Any) -> float:
        return ((self.cx - other.cx) ** 2 + (self.cy - other.cy) ** 2) ** 0.5


class LayoutBlock(BaseModel):
    bbox: list[int] = Field(default_factory=lambda: [0, 0, 0, 0])
    lines: list[list[OCRRegion]] = Field(default_factory=list)
    text: str = ""
    block_type: RegionType = RegionType.PARAGRAPH

    @property
    def x1(self) -> int:
        return self.bbox[0] if len(self.bbox) > 0 else 0

    @property
    def y1(self) -> int:
        return self.bbox[1] if len(self.bbox) > 1 else 0

    @property
    def x2(self) -> int:
        return self.bbox[2] if len(self.bbox) > 2 else self.x1

    @property
    def y2(self) -> int:
        return self.bbox[3] if len(self.bbox) > 3 else self.y1

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def vertical_overlap(self, other: Any) -> int:
        return max(0, min(self.y2, other.y2) - max(self.y1, other.y1))

    def horizontal_overlap(self, other: Any) -> int:
        return max(0, min(self.x2, other.x2) - max(self.x1, other.x1))

    def vertical_overlap_ratio(self, other: Any) -> float:
        min_h = min(self.height, other.height)
        if min_h <= 0:
            return 0.0
        return self.vertical_overlap(other) / float(min_h)

    def horizontal_overlap_ratio(self, other: Any) -> float:
        min_w = min(self.width, other.width)
        if min_w <= 0:
            return 0.0
        return self.horizontal_overlap(other) / float(min_w)

    def horizontal_gap(self, other: Any) -> int:
        if self.x2 < other.x1:
            return other.x1 - self.x2
        elif other.x2 < self.x1:
            return self.x1 - other.x2
        return 0

    def vertical_gap(self, other: Any) -> int:
        if self.y2 < other.y1:
            return other.y1 - self.y2
        elif other.y2 < self.y1:
            return self.y1 - other.y2
        return 0

    def center_distance(self, other: Any) -> float:
        return ((self.cx - other.cx) ** 2 + (self.cy - other.cy) ** 2) ** 0.5


class CheckboxItem(BaseModel):
    type: str = Field(default="checkbox", description="Type identifier")
    label: str = Field(default="", description="Associated label text for the checkbox")
    associated_text: str | None = Field(
        default=None, description="Associated label text for the checkbox"
    )
    checked: bool = Field(default=False, description="Whether the checkbox is checked or selected")
    bbox: list[int] = Field(
        default_factory=lambda: [0, 0, 0, 0], description="Bounding box [x1, y1, x2, y2]"
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score")

    def model_post_init(self, context: Any) -> None:
        if not self.associated_text and self.label:
            self.associated_text = self.label
        elif not self.label and self.associated_text:
            self.label = self.associated_text

    @property
    def x1(self) -> int:
        return self.bbox[0] if len(self.bbox) > 0 else 0

    @property
    def y1(self) -> int:
        return self.bbox[1] if len(self.bbox) > 1 else 0

    @property
    def x2(self) -> int:
        return self.bbox[2] if len(self.bbox) > 2 else self.x1

    @property
    def y2(self) -> int:
        return self.bbox[3] if len(self.bbox) > 3 else self.y1

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0
