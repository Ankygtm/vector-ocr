"""Test image preprocessing."""

import io

import pytest
from PIL import Image

from vector_ocr.config import PreprocessingConfig
from vector_ocr.exceptions import OCRProcessingError
from vector_ocr.preprocessing import ImagePreprocessor


def test_image_loader_pil():
    preprocessor = ImagePreprocessor()
    img = Image.new("RGB", (200, 200), color="white")
    loaded = preprocessor.load_image(img)
    assert loaded.size == (200, 200)


def test_image_loader_bytes():
    preprocessor = ImagePreprocessor()
    img = Image.new("RGB", (100, 100), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    loaded = preprocessor.load_image(buf.getvalue())
    assert loaded.size == (100, 100)


def test_image_loader_nonexistent_file():
    preprocessor = ImagePreprocessor()
    with pytest.raises(OCRProcessingError):
        preprocessor.load_image("non_existent_file_12345.png")


def test_resize_if_needed():
    preprocessor = ImagePreprocessor(PreprocessingConfig(max_dimension=500))
    img = Image.new("RGB", (1000, 800), color="white")
    resized = preprocessor.resize_if_needed(img, max_dimension=500)
    assert max(resized.size) <= 500


def test_crop_region():
    preprocessor = ImagePreprocessor()
    img = Image.new("RGB", (300, 300), color="white")
    cropped = preprocessor.crop_region(img, [10, 10, 50, 60])
    assert cropped.size == (40, 50)
