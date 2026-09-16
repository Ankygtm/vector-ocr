"""OCR Router for dispatching regions to appropriate OCR engines based on classification."""

import logging

from PIL import Image

from vector_ocr.ocr.base import OCREngine
from vector_ocr.schemas.region import ContentType, OCRRegion

logger = logging.getLogger(__name__)


class OCRRouter:
    """Routes classified regions to specialized OCR engines (printed vs handwritten vs mixed)."""

    def __init__(
            self,
            printed_engine: OCREngine,
            handwriting_engine: OCREngine | None = None,
    ) -> None:
        self.printed_engine = printed_engine
        self.handwriting_engine = handwriting_engine or printed_engine

    def route_and_recognize(
            self,
            full_image: Image.Image,
            content_type: ContentType,
    ) -> list[OCRRegion]:
        """Recognize and refine regions using the appropriate specialized engine."""
        print(f"Routing region to {content_type} for printed text")
        if content_type == ContentType.PRINTED:
            return self.printed_engine.recognize(full_image)
        elif content_type == ContentType.HANDWRITTEN:
            return self.handwriting_engine.recognize(full_image)
        elif content_type == ContentType.MIXED:
            return self.printed_engine.recognize(full_image) + self.handwriting_engine.recognize(full_image)
        else:
            return []
