"""Vector OCR - Reusable OCR and document processing pipeline."""

from .config import LLMConfig, OCRConfig, PreprocessingConfig
from .exceptions import (
    OCRConfigurationError,
    OCRException,
    OCRExtractionError,
    OCRModelError,
    OCRProcessingError,
    OCRValidationError,
)
from .pipeline import OCRPipeline
from .schemas import (
    ContentType,
    OCRRegion,
    OCRResult,
    PageResult,
    RegionType,
)

__version__ = "0.1.0"

__all__ = [
    "ContentType",
    "LLMConfig",
    "OCRConfig",
    "OCRConfigurationError",
    "OCRException",
    "OCRExtractionError",
    "OCRModelError",
    "OCRPipeline",
    "OCRProcessingError",
    "OCRRegion",
    "OCRResult",
    "OCRValidationError",
    "PageResult",
    "PreprocessingConfig",
    "RegionType",
    "__version__",
]
