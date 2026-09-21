"""Main OCR Pipeline coordinating preprocessing, detection, OCR routing, layout parsing, and extraction."""

import io
import json
import logging
import time
from pathlib import Path
from typing import Any, TypeVar

from PIL import Image
from pydantic import BaseModel

from .config import OCRConfig
from .detection.layout import LayoutDetector
from .exceptions import OCRProcessingError
from .extraction.extractor import LLMExtractor
from .layout.processor import LayoutProcessor
from .ocr.base import OCREngine
from .ocr.paddle import PaddleOCREngine
from .ocr.router import OCRRouter
from .preprocessing.image import ImagePreprocessor
from .schemas.region import OCRRegion
from .schemas.result import OCRResult, PageResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OCRPipeline:
    def __init__(
            self,
            config: OCRConfig | None = None,
            model: Any | None = None,
            ocr_engine: OCREngine | None = None,
            preprocessor: ImagePreprocessor | None = None,
            detector: LayoutDetector | None = None,
            layout_processor: LayoutProcessor | None = None,
            extractor: LLMExtractor | Any | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.preprocessor = preprocessor or ImagePreprocessor(config=self.config.preprocessing)
        self.detector = detector or LayoutDetector(use_structure_model=self.config.enable_layout)
        self.layout_processor = layout_processor or LayoutProcessor()

        if extractor is not None:
            if isinstance(extractor, LLMExtractor):
                self.extractor = extractor
            elif callable(extractor):
                self.extractor = LLMExtractor(custom_caller=extractor)
            else:
                self.extractor = LLMExtractor(model=extractor, config=self.config.llm)
        elif model is not None:
            self.extractor = LLMExtractor(model=model, config=self.config.llm)
        else:
            self.extractor = LLMExtractor(config=self.config.llm)

        self.engine = ocr_engine or self.engine()
        self.router = OCRRouter(engine=self.engine)

    def engine(self) -> OCREngine | None:
        try:
            import paddleocr  # noqa: F401
            return PaddleOCREngine(lang=self.config.languages[0] if self.config.languages else "en")
        except ImportError:
            logger.debug("PaddleOCR not installed, using default.")
            return None

    def process(
            self,
            source: str | Path | bytes | io.BytesIO | Image.Image | list[Any],
            schema: type[T] | str | list[str] | dict[str, Any] | None = None,
            model: Any | None = None,
            extractor: LLMExtractor | Any | None = None,
    ) -> OCRResult:
        pages = self._load_pages(source)
        if not pages:
            raise OCRProcessingError("No readable pages found in input source.")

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

        result = OCRResult(
            document={
                "page_count": len(page_results),
                "status": "success",
            },
            pages=page_results,
            full_text=full_text,
            extraction=None,
            metadata={
                "engine": self.engine.name if self.engine else "none",
                "languages": self.config.languages,
                "duration_seconds": round(total_time, 3),
            },
        )

        runner = self.extractor
        # print(extractor)
        # if extractor is not None:
        #     if isinstance(extractor, LLMExtractor):
        #         runner = extractor
        #     elif callable(extractor):
        #         runner = LLMExtractor(custom_caller=extractor)
        #     else:
        #         runner = LLMExtractor(model=extractor, config=self.config.llm)
        # elif model is not None:
        #     runner = LLMExtractor(model=model, config=self.config.llm)
        #
        resolved_schema = None
        if schema is not None:
            from .extraction.schema import load_schema
            resolved_schema = load_schema(schema)

        extracted_obj = runner.extract(result, schema=resolved_schema)
        if hasattr(extracted_obj, "model_dump"):
            result.extraction = extracted_obj.model_dump()
        elif isinstance(extracted_obj, dict):
            result.extraction = extracted_obj
        else:
            result.extraction = extracted_obj
        import json

        with open("ocr_result.json", "w", encoding="utf-8") as f:
            json.dump(
                result.model_dump(
                    by_alias=True,
                    exclude_none=True,
                ),
                f,
                indent=2,
                ensure_ascii=False,
            )
        return result

    def _load_pages(self, source: str | Path | bytes | io.BytesIO | Image.Image | list[Any]) -> list[Image.Image]:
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
