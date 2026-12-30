"""Exceptions for the vector-ocr package."""

from typing import Any


class OCRException(Exception):
    """Base exception for all vector-ocr errors."""

    def __init__(self, message: str, details: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class OCRProcessingError(OCRException):
    """Raised when OCR or document preprocessing/recognition fails."""


class OCRConfigurationError(OCRException):
    """Raised when invalid OCR configuration is provided."""


class OCRExtractionError(OCRException):
    """Raised when document semantic extraction fails."""


class OCRPostProcessingError(OCRException):
    """Raised when an injected post-processing callback fails."""


class OCRValidationError(OCRException):
    """Raised when schema validation fails on OCR results."""


class OCRModelError(OCRException):
    """Raised when loading or running an OCR engine/model encounters an error."""
