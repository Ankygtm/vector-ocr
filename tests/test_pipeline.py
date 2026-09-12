"""Test OCRPipeline end-to-end processing."""


from PIL import Image
from pydantic import BaseModel

from vector_ocr.ocr.mock import MockOCREngine
from vector_ocr.pipeline import OCRPipeline
from vector_ocr.schemas import OCRResult


class SampleReceipt(BaseModel):
    store: str | None = None
    total: float | None = None


def test_pipeline_basic_process():
    pipeline = OCRPipeline(ocr_engine=MockOCREngine(default_text="Receipt Total: 42.50"))
    img = Image.new("RGB", (300, 300), color="white")

    result = pipeline.process(img)

    assert isinstance(result, OCRResult)
    assert len(result.pages) == 1
    assert "Receipt Total: 42.50" in result.full_text
    assert result.document["status"] == "success"


def test_pipeline_with_schema_extraction():
    pipeline = OCRPipeline(ocr_engine=MockOCREngine(default_text="store: Apple Store\ntotal: 999.00"))
    img = Image.new("RGB", (300, 300), color="white")

    result = pipeline.process(img, schema=SampleReceipt)

    assert result.extraction is not None
    assert result.extraction["store"] == "Apple Store"
    assert result.extraction["total"] == 999.00


def test_pipeline_multipage_list():
    pipeline = OCRPipeline(ocr_engine=MockOCREngine(default_text="Page Content"))
    img1 = Image.new("RGB", (200, 200), color="white")
    img2 = Image.new("RGB", (200, 200), color="white")

    result = pipeline.process([img1, img2])
    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
