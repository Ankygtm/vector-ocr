"""Test OCR engines and router."""

from PIL import Image

from vector_ocr.ocr.base import OCREngine
from vector_ocr.ocr.router import OCRRouter
from vector_ocr.schemas import OCRRegion


class DummyOCREngine(OCREngine):
    def __init__(self, default_text: str = "Test Text", confidence: float = 0.99) -> None:
        self._text = default_text
        self._confidence = confidence

    @property
    def name(self) -> str:
        return "dummy"

    def recognize(
        self, image: Image.Image, regions: list[OCRRegion] | None = None
    ) -> list[OCRRegion]:
        return [
            OCRRegion(
                text=self._text,
                confidence=self._confidence,
                bbox=[0, 0, image.width, image.height],
                engine=self.name,
            )
        ]


def test_dummy_ocr_engine():
    engine = DummyOCREngine(default_text="Hello Vector OCR", confidence=0.99)
    img = Image.new("RGB", (400, 200), color="white")
    regions = engine.recognize(img)

    assert len(regions) == 1
    assert regions[0].text == "Hello Vector OCR"
    assert regions[0].confidence == 0.99
    assert regions[0].engine == "dummy"


def test_ocr_router():
    engine = DummyOCREngine(default_text="Routed Content")
    router = OCRRouter(engine=engine)
    img = Image.new("RGB", (500, 500), color="white")
    routed = router.route_and_recognize(img)
    assert len(routed) == 1
    assert routed[0].text == "Routed Content"
