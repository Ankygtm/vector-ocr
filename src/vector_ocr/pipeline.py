"""Main OCR Pipeline coordinating preprocessing, detection, classification, OCR routing, layout parsing, and extraction."""

import io
import logging
import time
from pathlib import Path
from typing import Any, TypeVar

from PIL import Image
from pydantic import BaseModel

from .classification.classifier import RegionClassifier
from .config import OCRConfig
from .detection.layout import LayoutDetector
from .exceptions import OCRProcessingError
from .extraction.extractor import LLMExtractor
from .layout.processor import LayoutProcessor
from .ocr.base import OCREngine
from .ocr.handwriting import HandwritingOCREngine
from .ocr.mock import MockOCREngine
from .ocr.paddle import PaddleOCREngine
from .ocr.router import OCRRouter
from .preprocessing.image import ImagePreprocessor
from .schemas.region import OCRRegion, ContentType
from .schemas.result import OCRResult, PageResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OCRPipeline:
    """The central OCR and document understanding pipeline."""

    def __init__(
            self,
            config: OCRConfig | None = None,
            model: Any | None = None,
            ocr_engine: OCREngine | None = None,
            handwriting_engine: OCREngine | None = None,
            preprocessor: ImagePreprocessor | None = None,
            detector: LayoutDetector | None = None,
            classifier: RegionClassifier | None = None,
            layout_processor: LayoutProcessor | None = None,
            extractor: LLMExtractor | Any | None = None,
    ) -> None:
        self.config = config or OCRConfig()
        # Step components
        self.preprocessor = preprocessor or ImagePreprocessor(config=self.config.preprocessing)
        self.detector = detector or LayoutDetector(use_structure_model=self.config.enable_layout)
        self.classifier = classifier or RegionClassifier()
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

        # OCR Engines & Router initialization
        self.printed_engine = ocr_engine or self._init_printed_engine()
        self.handwriting_engine = handwriting_engine or self._init_handwriting_engine()
        self.router = OCRRouter(
            printed_engine=self.printed_engine,
            handwriting_engine=self.handwriting_engine if self.config.enable_handwriting else self.printed_engine,
        )

    def _init_printed_engine(self) -> OCREngine:
        """Initialize the default printed text OCR engine according to config."""
        engine_type = self.config.ocr_engine.lower()
        if engine_type == "paddle":
            return PaddleOCREngine(lang=self.config.languages[0] if self.config.languages else "en")
        elif engine_type == "mock":
            return MockOCREngine()
        elif engine_type == "auto":
            try:
                import paddleocr  # noqa: F401

                return PaddleOCREngine(lang=self.config.languages[0] if self.config.languages else "en")
            except ImportError:
                logger.debug("PaddleOCR not installed, using MockOCREngine as default.")
                return MockOCREngine()
        else:
            return MockOCREngine()

    def _init_handwriting_engine(self) -> OCREngine:
        """Initialize handwriting engine."""
        hw_type = self.config.handwriting_engine.lower()
        if hw_type == "auto" or hw_type == "handwriting":
            return HandwritingOCREngine()
        elif hw_type == "mock":
            return MockOCREngine(default_text="[Mock Handwriting]")
        return MockOCREngine()

    def process(
            self,
            source: str | Path | bytes | io.BytesIO | Image.Image | list[Any],
            schema: type[T] | str | list[str] | dict[str, Any] | None = None,
            model: Any | None = None,
            extractor: LLMExtractor | Any | None = None,
    ) -> OCRResult:
        # Convert source into list of PIL Image pages
        pages = self._load_pages(source)
        if not pages:
            raise OCRProcessingError("No readable pages found in input source.")

        page_results: list[PageResult] = []

        for page_idx, raw_img in enumerate(pages, start=1):
            logger.debug(f"Processing page {page_idx}/{len(pages)}...")

            # 1. Preprocessing
            if self.config.enable_preprocessing:
                processed_img = self.preprocessor.process(raw_img)
            else:
                processed_img = raw_img

            # 2. Layout & Region Detection
            if self.config.enable_layout:
                detected_regions = self.detector.detect_regions(processed_img)
            else:
                detected_regions = [
                    OCRRegion(
                        text="",
                        confidence=1.0,
                        bbox=[0, 0, processed_img.width, processed_img.height],
                        page_number=page_idx,
                    )
                ]

            for r in detected_regions:
                r.page_number = page_idx

            # 3. Printed vs Handwriting Classification
            handwritten_sum = 0
            printed_sum = 0
            if self.config.enable_classification:
                for region in detected_regions:
                    region = self.classifier.classify_region(processed_img, region)
                    handwritten_sum += 1 if region.content_type == ContentType.HANDWRITTEN else 0
                    printed_sum += 1 if region.content_type == ContentType.PRINTED else 0
            print(f"Handwritten: {handwritten_sum} | Printed: {printed_sum}")
            content_type = ContentType.HANDWRITTEN if handwritten_sum > printed_sum else ContentType.PRINTED

            # 4. OCR Routing & Recognition
            start_time = time.perf_counter()

            recognized_regions = self.router.route_and_recognize(
                processed_img,
                content_type
            )

            total_time = time.perf_counter() - start_time

            print(f"Total recognition time: {total_time:.4f}s")
            print(
                [r.confidence for r in recognized_regions],
            )
            filtered_regions = [
                r for r in recognized_regions if r.confidence >= self.config.confidence_threshold
            ]

            page_res = self.layout_processor.process_page(
                regions=filtered_regions,
                page_number=page_idx,
                image_size=processed_img.size,
            )
            page_results.append(page_res)
        # Combine text across all pages
        full_text = "\n\n".join(p.text for p in page_results if p.text)

        extracted_data = None
        if schema is not None:
            from .extraction.schema import load_schema

            resolved_schema = load_schema(schema)
            if resolved_schema is not None:
                runner = self.extractor
                if extractor is not None:
                    if isinstance(extractor, LLMExtractor):
                        runner = extractor
                    elif callable(extractor):
                        runner = LLMExtractor(custom_caller=extractor)
                    else:
                        runner = LLMExtractor(model=extractor, config=self.config.llm)
                elif model is not None:
                    runner = LLMExtractor(model=model, config=self.config.llm)

                extracted_obj = runner.extract(full_text, schema=resolved_schema)
                extracted_data = extracted_obj.model_dump()

        return OCRResult(
            document={
                "page_count": len(page_results),
                "status": "success",
            },
            pages=page_results,
            full_text=full_text,
            extraction=extracted_data,
            metadata={
                "engine": self.printed_engine.name,
                "languages": self.config.languages,
            },
        )

    def _load_pages(self, source: str | Path | bytes | io.BytesIO | Image.Image | list[Any]) -> list[Image.Image]:
        """Convert input source into a list of PIL Images."""
        # If already a list
        if isinstance(source, list):
            return [self.preprocessor.load_image(item) for item in source]

        # Check if source is a PDF file path
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix.lower() == ".pdf":
                return self._load_pdf_pages(path)

        # Otherwise single image
        return [self.preprocessor.load_image(source)]

    def _load_pdf_pages(self, pdf_path: Path) -> list[Image.Image]:
        """Convert PDF pages to PIL Images if pypdfium2/pdf2image is available."""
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
