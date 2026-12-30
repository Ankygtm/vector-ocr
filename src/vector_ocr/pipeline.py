"""Main OCR Pipeline coordinating preprocessing, detection, OCR routing, layout parsing, and optional post-processing."""

import asyncio
import inspect
import io
import logging
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .config import OCRConfig
from .detection.layout import LayoutDetector
from .exceptions import OCRPostProcessingError, OCRProcessingError
from .layout.processor import LayoutProcessor
from .ocr.base import OCREngine
from .ocr.paddle import PaddleOCREngine
from .ocr.router import OCRRouter
from .postprocessing import PostProcessorCallable, validate_post_processor
from .preprocessing.image import ImagePreprocessor
from .schemas.result import OCRResult, PageResult

logger = logging.getLogger(__name__)


class OCRPipeline:
    def __init__(
        self,
        config: OCRConfig | None = None,
        ocr_engine: OCREngine | None = None,
        preprocessor: ImagePreprocessor | None = None,
        detector: LayoutDetector | None = None,
        layout_processor: LayoutProcessor | None = None,
        post_processor: PostProcessorCallable | None = None,
    ) -> None:
        validate_post_processor(post_processor)
        self.config = config or OCRConfig()
        self.preprocessor = preprocessor or ImagePreprocessor(config=self.config.preprocessing)
        self.detector = detector or LayoutDetector(use_structure_model=self.config.enable_layout)
        self.layout_processor = layout_processor or LayoutProcessor()
        self.post_processor = post_processor

        self.engine = ocr_engine or self._create_default_engine()
        self.router = OCRRouter(engine=self.engine) if self.engine is not None else None

    def _create_default_engine(self) -> OCREngine | None:
        try:
            import paddleocr  # noqa: F401

            return PaddleOCREngine(lang=self.config.languages[0] if self.config.languages else "en")
        except ImportError:
            logger.debug("PaddleOCR not installed, using default.")
            return None

    def extract(
        self,
        source: str | Path | bytes | io.BytesIO | Image.Image | list[Any],
    ) -> OCRResult:
        """Run preprocessing, OCR recognition, and layout reconstruction without post-processing."""
        pages = self._load_pages(source)
        if not pages:
            raise OCRProcessingError("No readable pages found in input source.")

        if self.engine is None or self.router is None:
            raise OCRProcessingError(
                "No OCR engine configured. Pass `ocr_engine` or install PaddleOCR with "
                "`pip install 'vector-ocr[paddle]'`."
            )

        page_results: list[PageResult] = []

        start_time = time.perf_counter()
        for page_idx, raw_img in enumerate(pages, start=1):
            if self.config.enable_preprocessing:
                processed_img = self.preprocessor.process(raw_img)
            else:
                processed_img = raw_img

            page_start = time.perf_counter()
            recognized_regions = self.router.route_and_recognize(processed_img)
            recognition_time = time.perf_counter() - page_start
            logger.info(f"Page {page_idx} recognition completed in {recognition_time:.2f}s")

            filtered_regions = [
                r for r in recognized_regions if r.confidence >= self.config.confidence_threshold
            ]

            page_res = self.layout_processor.process_page(
                regions=filtered_regions,
                page_number=page_idx,
                image_size=processed_img.size,
                image=processed_img,
            )

            page_results.append(page_res)

        full_text = "\n\n".join(p.text for p in page_results if p.text)
        total_time = time.perf_counter() - start_time

        return OCRResult(
            document={
                "page_count": len(page_results),
                "status": "success",
            },
            pages=page_results,
            full_text=full_text,
            extraction=None,
            metadata={
                "engine": self.engine.name,
                "languages": self.config.languages,
                "duration_seconds": round(total_time, 3),
            },
        )

    def process(
        self,
        source: str | Path | bytes | io.BytesIO | Image.Image | list[Any],
        *,
        post_processor: PostProcessorCallable | None = None,
    ) -> Any:
        """Run OCR extraction and optionally pass the result to a synchronous post-processor."""
        if post_processor is not None:
            validate_post_processor(post_processor)
        callback = post_processor if post_processor is not None else self.post_processor

        ocr_result = self.extract(source)
        if callback is None:
            return ocr_result

        if inspect.iscoroutinefunction(callback):
            raise OCRPostProcessingError(
                "Async post-processor cannot be used with synchronous `process()`. "
                "Use `await pipeline.aprocess(...)` instead.",
                details={"cause_type": "TypeError"},
            )

        try:
            output = callback(ocr_result)
            if inspect.isawaitable(output):
                if inspect.iscoroutine(output):
                    output.close()
                raise OCRPostProcessingError(
                    "Post-processor returned an awaitable in synchronous `process()`. "
                    "Use `await pipeline.aprocess(...)` instead.",
                    details={"cause_type": "TypeError"},
                )
        except OCRPostProcessingError:
            raise
        except Exception as exc:
            raise OCRPostProcessingError(
                f"Post-processing callback failed: {exc}",
                details={"cause_type": type(exc).__name__},
            ) from exc

        return output

    async def aprocess(
        self,
        source: str | Path | bytes | io.BytesIO | Image.Image | list[Any],
        *,
        post_processor: PostProcessorCallable | None = None,
    ) -> Any:
        """Run OCR extraction off the event loop and invoke an optional sync or async post-processor."""
        if post_processor is not None:
            validate_post_processor(post_processor)
        callback = post_processor if post_processor is not None else self.post_processor

        ocr_result = await asyncio.to_thread(self.extract, source)
        if callback is None:
            return ocr_result

        try:
            output = callback(ocr_result)
            if inspect.isawaitable(output):
                output = await output
        except OCRPostProcessingError:
            raise
        except Exception as exc:
            raise OCRPostProcessingError(
                f"Post-processing callback failed: {exc}",
                details={"cause_type": type(exc).__name__},
            ) from exc

        return output

    def _load_pages(
        self, source: str | Path | bytes | io.BytesIO | Image.Image | list[Any]
    ) -> list[Image.Image]:
        if isinstance(source, list):
            return [self.preprocessor.load_image(item) for item in source]

        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix.lower() == ".pdf":
                return self._load_pdf_pages(path)

        return [self.preprocessor.load_image(source)]

    def _load_pdf_pages(self, pdf_path: Path) -> list[Image.Image]:
        try:
            import pypdfium2 as pdfium  # type: ignore

            pdf = pdfium.PdfDocument(str(pdf_path))
            images = []
            for page in pdf:
                pil_image = page.render(scale=2.0).to_pil()
                images.append(pil_image)
            return images
        except ImportError:
            try:
                from pdf2image import convert_from_path  # type: ignore

                return convert_from_path(str(pdf_path))
            except ImportError:
                raise OCRProcessingError(
                    f"Processing PDF '{pdf_path.name}' requires `pypdfium2` or `pdf2image`. "
                    "Install with `pip install pypdfium2`."
                )
