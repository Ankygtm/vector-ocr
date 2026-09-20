"""OCR Engines and Routing package."""

from vector_ocr.ocr.base import OCREngine
from vector_ocr.ocr.paddle import PaddleOCREngine
from vector_ocr.ocr.router import OCRRouter

__all__ = [

    "OCREngine",
    "OCRRouter",
    "PaddleOCREngine",
]
