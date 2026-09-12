"""Base abstraction for OCR engines."""

from abc import ABC, abstractmethod

from PIL import Image

from vector_ocr.schemas.region import OCRRegion


class OCREngine(ABC):
    """Abstract base class for all OCR engines (PaddleOCR, Handwriting, Tesseract, Cloud, etc.)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the OCR engine."""

    @abstractmethod
    def recognize(
        self,
        image: Image.Image,
        regions: list[OCRRegion] | None = None,
    ) -> list[OCRRegion]:
        """Perform text recognition on an image or pre-detected regions.

        Args:
            image: Standardized PIL Image of the document or region.
            regions: Optional pre-detected bounding regions to recognize.

        Returns:
            List of OCRRegion objects with text, confidence, bounding boxes, and metadata.
        """
