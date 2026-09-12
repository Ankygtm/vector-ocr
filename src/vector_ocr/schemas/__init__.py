"""Schemas module for vector-ocr."""

from vector_ocr.schemas.region import ContentType, OCRRegion, RegionType
from vector_ocr.schemas.result import OCRResult, PageResult

__all__ = [
    "ContentType",
    "OCRRegion",
    "OCRResult",
    "PageResult",
    "RegionType",
]
