"""Test OCR engines and router."""

from PIL import Image

from vector_ocr.ocr import MockOCREngine, OCRRouter
from vector_ocr.schemas import ContentType, OCRRegion


def test_mock_ocr_engine():
    engine = MockOCREngine(default_text="Hello Vector OCR", confidence=0.99)
    img = Image.new("RGB", (400, 200), color="white")
    regions = engine.recognize(img)

    assert len(regions) == 1
    assert regions[0].text == "Hello Vector OCR"
    assert regions[0].confidence == 0.99
    assert regions[0].engine == "mock"


def test_ocr_router_printed_and_handwriting():
    printed_engine = MockOCREngine(default_text="Printed Content")
    handwriting_engine = MockOCREngine(default_text="Handwritten Content")
    router = OCRRouter(printed_engine=printed_engine, handwriting_engine=handwriting_engine)

    img = Image.new("RGB", (500, 500), color="white")

    regions = [
        OCRRegion(text="", bbox=[0, 0, 500, 100], content_type=ContentType.PRINTED),
        OCRRegion(text="", bbox=[0, 100, 500, 200], content_type=ContentType.HANDWRITTEN),
    ]

    routed_regions = router.route_and_recognize(img, regions)
    assert len(routed_regions) == 2
    assert routed_regions[0].text == "Printed Content"
    assert routed_regions[1].text == "Handwritten Content"
