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
from .layout import LayoutProcessor
from .pipeline import OCRPipeline
from .schemas import (
    CheckboxItem,
    ContentType,
    LayoutBlock,
    OCRRegion,
    OCRResult,
    PageResult,
    RegionType,
)

__version__ = "0.1.0"

__all__ = [
    "CheckboxItem",
    "ContentType",
    "LLMConfig",
    "LayoutBlock",
    "LayoutProcessor",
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
