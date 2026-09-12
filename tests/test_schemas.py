"""Test schemas and serialization."""

from vector_ocr.schemas import ContentType, OCRRegion, OCRResult, PageResult, RegionType


def test_ocr_region_defaults():
    region = OCRRegion(text="Sample Text", bbox=[10, 20, 100, 50])
    assert region.text == "Sample Text"
    assert region.confidence == 1.0
    assert region.bbox == [10, 20, 100, 50]
    assert region.region_type == RegionType.TEXT
    assert region.content_type == ContentType.PRINTED
    assert region.handwriting is False


def test_ocr_region_handwriting_sync():
    region = OCRRegion(
        text="Handwritten note",
        bbox=[0, 0, 50, 20],
        content_type=ContentType.HANDWRITTEN,
    )
    assert region.handwriting is True

    region2 = OCRRegion(
        text="Handwritten note 2",
        bbox=[0, 0, 50, 20],
        handwriting=True,
    )
    assert region2.content_type == ContentType.HANDWRITTEN


def test_page_result_and_ocr_result():
    region = OCRRegion(text="Invoice #123", bbox=[10, 10, 100, 30])
    page = PageResult(page_number=1, width=800, height=1000, regions=[region], text="Invoice #123")
    result = OCRResult(pages=[page], full_text="Invoice #123")

    assert len(result.pages) == 1
    assert result.pages[0].regions[0].text == "Invoice #123"
    assert result.full_text == "Invoice #123"

    dump = result.to_dict()
    assert "pages" in dump
    assert dump["pages"][0]["text"] == "Invoice #123"
