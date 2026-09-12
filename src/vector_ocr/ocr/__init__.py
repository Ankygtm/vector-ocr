"""OCR Engines and Routing package."""

from vector_ocr.ocr.base import OCREngine
from vector_ocr.ocr.handwriting import HandwritingOCREngine
from vector_ocr.ocr.mock import MockOCREngine
from vector_ocr.ocr.paddle import PaddleOCREngine
from vector_ocr.ocr.router import OCRRouter

__all__ = [
    "HandwritingOCREngine",
    "MockOCREngine",
    "OCREngine",
    "OCRRouter",
    "PaddleOCREngine",
]
