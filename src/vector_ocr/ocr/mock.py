"""Lightweight Mock/Rule-based OCR Engine for testing and baseline pipelines."""

import logging

from PIL import Image

from vector_ocr.ocr.base import OCREngine
from vector_ocr.schemas.region import ContentType, OCRRegion, RegionType

logger = logging.getLogger(__name__)


class MockOCREngine(OCREngine):
    """A predictable lightweight OCR engine for testing, development, and baseline flows."""

    def __init__(self, default_text: str = "Sample Document Text", confidence: float = 0.98) -> None:
        self.default_text = default_text
        self.default_confidence = confidence

    @property
    def name(self) -> str:
        return "mock"

    def recognize(
        self,
        image: Image.Image,
        regions: list[OCRRegion] | None = None,
    ) -> list[OCRRegion]:
        """Generate mock OCR regions for the input image."""
        width, height = image.size

        if regions and len(regions) > 0:
            results: list[OCRRegion] = []
            for i, r in enumerate(regions):
                text = r.text if r.text else f"{self.default_text} line {i+1}"
                results.append(
                    OCRRegion(
                        text=text,
                        confidence=self.default_confidence,
                        bbox=r.bbox if r.bbox != [0, 0, 0, 0] else [10, 10 + i * 40, width - 10, 40 + i * 40],
                        region_type=r.region_type,
                        content_type=r.content_type,
                        handwriting=r.handwriting,
                        page_number=r.page_number,
                        engine=self.name,
                    )
                )
            return results

        # If no regions passed, return a single full bounding box
        return [
            OCRRegion(
                text=self.default_text,
                confidence=self.default_confidence,
                bbox=[0, 0, width, height],
                region_type=RegionType.TEXT,
                content_type=ContentType.PRINTED,
                handwriting=False,
                page_number=1,
                engine=self.name,
            )
        ]
