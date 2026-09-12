"""Test layout reconstruction and key-value pair grouping."""

from vector_ocr.layout import LayoutProcessor
from vector_ocr.schemas import OCRRegion


def test_sort_reading_order():
    processor = LayoutProcessor(y_tolerance=15)
    # Out of order regions
    r1 = OCRRegion(text="Line 1 Left", bbox=[10, 20, 100, 40])
    r2 = OCRRegion(text="Line 1 Right", bbox=[120, 22, 200, 40])
    r3 = OCRRegion(text="Line 2 Full", bbox=[10, 80, 200, 100])

    # Pass in shuffled order
    shuffled = [r3, r2, r1]
    sorted_regions = processor.sort_reading_order(shuffled)

    assert sorted_regions[0].text == "Line 1 Left"
    assert sorted_regions[1].text == "Line 1 Right"
    assert sorted_regions[2].text == "Line 2 Full"


def test_key_value_extraction():
    processor = LayoutProcessor()
    r1 = OCRRegion(text="Invoice Number: INV-9988", bbox=[10, 10, 200, 30])
    r2 = OCRRegion(text="Total: $120.50", bbox=[10, 40, 150, 60])

    page_res = processor.process_page([r1, r2], page_number=1, image_size=(500, 500))

    assert "Invoice Number" in page_res.key_values
    assert page_res.key_values["Invoice Number"] == "INV-9988"
    assert page_res.key_values["Total"] == "$120.50"
