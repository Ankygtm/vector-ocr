"""Test layout detection."""

from PIL import Image

from vector_ocr.detection import LayoutDetector
from vector_ocr.schemas import RegionType


def test_layout_detector_default():
    detector = LayoutDetector()
    img = Image.new("RGB", (600, 800), color="white")
    regions = detector.detect_regions(img)
    assert len(regions) == 1
    assert regions[0].bbox == [0, 0, 600, 800]
    assert regions[0].region_type == RegionType.TEXT
