"""Test layout detection and region classification."""

from PIL import Image

from vector_ocr.classification import RegionClassifier
from vector_ocr.detection import LayoutDetector
from vector_ocr.schemas import ContentType, OCRRegion, RegionType


def test_layout_detector_default():
    detector = LayoutDetector()
    img = Image.new("RGB", (600, 800), color="white")
    regions = detector.detect_regions(img)
    assert len(regions) == 1
    assert regions[0].bbox == [0, 0, 600, 800]
    assert regions[0].region_type == RegionType.TEXT


def test_region_classifier_default():
    classifier = RegionClassifier()
    img = Image.new("RGB", (200, 100), color="white")
    content_type = classifier.classify(img)
    assert isinstance(content_type, ContentType)


def test_classify_region_bbox():
    classifier = RegionClassifier()
    img = Image.new("RGB", (400, 400), color="white")
    region = OCRRegion(text="Header Text", bbox=[10, 10, 200, 50])
    classified_region = classifier.classify_region(img, region)
    assert classified_region.content_type in ContentType
