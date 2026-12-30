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


def test_crop_text_region():
    from PIL import ImageDraw

    preprocessor = ImagePreprocessor()

    # Create image with a dark background/border and a white note in center with dark text
    img = Image.new("RGB", (600, 600), color=(30, 30, 30))  # dark table
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 500, 500], fill=(240, 240, 240))  # light note
    draw.text((150, 150), "Line 1 text", fill=(10, 10, 10))
    draw.text((150, 200), "Line 2 text", fill=(10, 10, 10))

    cropped = preprocessor.crop_text_region(img, padding=10)
    # The cropped region should crop around the text and ignore the outer dark border
    assert cropped.width < 500
    assert cropped.height < 500
    assert cropped.width > 50
    assert cropped.height > 50


def test_normalize_illumination():
    preprocessor = ImagePreprocessor()
    img = Image.new("RGB", (200, 200), color="gray")
    norm = preprocessor.normalize_illumination(img)
    assert norm.size == (200, 200)


def test_binarize():
    from PIL import ImageDraw

    preprocessor = ImagePreprocessor()
    img = Image.new("RGB", (200, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), "Sample Text", fill="black")
    bw = preprocessor.binarize(img)
    assert bw.size == (200, 200)


def test_full_preprocessing_pipeline():
    from PIL import ImageDraw

    preprocessor = ImagePreprocessor()
    img = Image.new("RGB", (300, 300), color="yellow")
    draw = ImageDraw.Draw(img)
    draw.text((50, 50), "OCR Pipeline Test", fill="black")
    processed = preprocessor.process(img)
    assert processed is not None
    assert processed.size[0] > 0 and processed.size[1] > 0
