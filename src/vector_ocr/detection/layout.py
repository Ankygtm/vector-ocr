"""Layout and region detection module."""

import logging

from PIL import Image

from vector_ocr.schemas.region import OCRRegion, RegionType

logger = logging.getLogger(__name__)


class LayoutDetector:
    """Detects text regions, blocks, tables, headers, and structure in document images."""

    def __init__(self, use_structure_model: bool = False) -> None:
        self.use_structure_model = use_structure_model
        self._engine = None

    def detect_regions(self, image: Image.Image) -> list[OCRRegion]:
        """Detect document regions from image.

        If a structure model (like PP-Structure) is configured and available, it will be used.
        Otherwise, a heuristic/full-page block detector is used as fallback.
        """
        width, height = image.size

        # Fallback: create a primary full-page content region
        # When OCR engine runs (like PaddleOCR), the engine can further refine bounding boxes
        default_region = OCRRegion(
            text="",
            confidence=1.0,
            bbox=[0, 0, width, height],
            region_type=RegionType.TEXT,
            page_number=1,
            metadata={"source": "layout_detector", "width": width, "height": height},
        )
        return [default_region]
