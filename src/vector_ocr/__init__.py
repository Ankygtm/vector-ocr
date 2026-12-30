"""Vector OCR - Reusable OCR and document processing pipeline."""

from .config import OCRConfig, PreprocessingConfig
from .exceptions import (
    OCRConfigurationError,
    OCRException,
    OCRExtractionError,
    OCRModelError,
    OCRPostProcessingError,
    OCRProcessingError,
    OCRValidationError,
)
from .layout import LayoutProcessor
from .pipeline import OCRPipeline
from .postprocessing import (
    AsyncPostProcessor,
    PostProcessor,
    PostProcessorCallable,
    validate_post_processor,
)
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
    "AsyncPostProcessor",
    "CheckboxItem",
    "ContentType",
    "LayoutBlock",
    "LayoutProcessor",
    "OCRConfig",
    "OCRConfigurationError",
    "OCRException",
    "OCRExtractionError",
    "OCRModelError",
    "OCRPipeline",
    "OCRPostProcessingError",
    "OCRProcessingError",
    "OCRRegion",
    "OCRResult",
    "OCRValidationError",
    "PageResult",
    "PostProcessor",
    "PostProcessorCallable",
    "PreprocessingConfig",
    "RegionType",
    "__version__",
    "validate_post_processor",
]
