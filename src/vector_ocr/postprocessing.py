"""Framework-agnostic post-processing contracts for OCR pipelines."""

from collections.abc import Awaitable
from typing import Any, Protocol, TypeVar, runtime_checkable

from vector_ocr.exceptions import OCRConfigurationError
from vector_ocr.schemas.result import OCRResult

T_co = TypeVar("T_co", covariant=True)


@runtime_checkable
class PostProcessor(Protocol[T_co]):
    """Synchronous post-processor invoked with a completed ``OCRResult``.

    Implementations receive the full ``OCRResult`` produced by the OCR pipeline
    and may return any value (for example, a dict, Pydantic model, or domain
    object). The pipeline returns that value directly to the caller.
    """

    def __call__(self, ocr_result: OCRResult) -> T_co: ...


@runtime_checkable
class AsyncPostProcessor(Protocol[T_co]):
    """Asynchronous post-processor invoked with a completed ``OCRResult``.

    Implementations receive the full ``OCRResult`` produced by the OCR pipeline
    and return an ``Awaitable`` resolving to any consumer-defined value. Use
    ``await pipeline.aprocess(...)`` when supplying an async post-processor.
    """

    def __call__(self, ocr_result: OCRResult) -> Awaitable[T_co]: ...


PostProcessorCallable = PostProcessor[Any] | AsyncPostProcessor[Any]


def validate_post_processor(post_processor: Any) -> None:
    """Validate that an optional post-processor is ``None`` or callable.

    Raises:
        OCRConfigurationError: If ``post_processor`` is neither ``None`` nor callable.
    """
    if post_processor is not None and not callable(post_processor):
        raise OCRConfigurationError(
            f"post_processor must be callable or None, got {type(post_processor).__name__}."
        )
