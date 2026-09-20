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
            engine: OCREngine,
    ) -> None:
        self.engine = engine

    def route_and_recognize(
            self,
            full_image: Image.Image,
    ) -> list[OCRRegion]:
        return self.engine.recognize(full_image)
