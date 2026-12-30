"""Test deterministic HeuristicExtractor, schema validation, and unstructured extraction."""

import pytest
from pydantic import BaseModel

from vector_ocr.exceptions import OCRValidationError
from vector_ocr.extraction import HeuristicExtractor, InvoiceSchema, extract_unstructured
from vector_ocr.postprocessing import PostProcessor
from vector_ocr.schemas import CheckboxItem, OCRResult, PageResult


class SimpleDocSchema(BaseModel):
    document_id: str | None = None
    total_amount: float | None = None


class StrictNumericSchema(BaseModel):
    document_id: str
    total_amount: float


def test_heuristic_extractor_matches_post_processor_protocol():
    extractor = HeuristicExtractor(schema=SimpleDocSchema)
    assert isinstance(extractor, PostProcessor)


def test_heuristic_extractor_from_str_simple_schema():
    extractor = HeuristicExtractor()
    text = "document_id: DOC-5544\ntotal_amount: 1500.50\n"

    result = extractor.extract(text, schema=SimpleDocSchema)

    assert isinstance(result, SimpleDocSchema)
    assert result.document_id == "DOC-5544"
    assert result.total_amount == 1500.50


def test_heuristic_extractor_from_str_invoice_schema():
    extractor = HeuristicExtractor()
    text = "invoice_number: INV-1001\ndate: 2026-09-12\ntotal: 450.00\nvendor_name: Acme Corp\n"

    invoice = extractor.extract(text, schema=InvoiceSchema)

    assert isinstance(invoice, InvoiceSchema)
    assert invoice.invoice_number == "INV-1001"
    assert invoice.date == "2026-09-12"
    assert invoice.total == 450.00
    assert invoice.vendor_name == "Acme Corp"


def test_heuristic_extractor_from_page_result():
    page = PageResult(
        page_number=1,
        text="vendor_name: Fallback Corp\n",
        key_values={"document_id": "PAGE-42", "total_amount": "199.95"},
    )
    extractor = HeuristicExtractor(schema=SimpleDocSchema)

    result = extractor.extract(page)

    assert isinstance(result, SimpleDocSchema)
    assert result.document_id == "PAGE-42"
    assert result.total_amount == 199.95


def test_heuristic_extractor_from_ocr_result_and_callable():
    ocr_result = OCRResult(
        pages=[
            PageResult(
                page_number=1,
                key_values={"document_id": "OCR-77", "total_amount": "320.25"},
            )
        ],
        full_text="document_id: OCR-77\ntotal_amount: 320.25\n",
    )
    extractor = HeuristicExtractor(schema=SimpleDocSchema)

    via_extract = extractor.extract(ocr_result)
    via_call = extractor(ocr_result)

    assert via_extract == via_call
    assert isinstance(via_call, SimpleDocSchema)
    assert via_call.document_id == "OCR-77"
    assert via_call.total_amount == 320.25


def test_heuristic_extractor_schemaless_dict_output():
    extractor = HeuristicExtractor()
    text = "candidate_name: BISHAL TIWARI\nrole: F/O\naircraft: ATR 72-500\n"

    result = extractor.extract(text)

    assert result == {
        "candidate_name": "BISHAL TIWARI",
        "role": "F/O",
        "aircraft": "ATR 72-500",
    }


def test_heuristic_extractor_numeric_coercion():
    class NumericSchema(BaseModel):
        count: int
        delta: int
        ratio: float
        label: str

    extractor = HeuristicExtractor(schema=NumericSchema)
    text = "count: 12\ndelta: -5\nratio: 3.14\nlabel: 12abc\n"

    result = extractor.extract(text)

    assert isinstance(result, NumericSchema)
    assert result.count == 12
    assert isinstance(result.count, int)
    assert result.delta == -5
    assert result.ratio == 3.14
    assert result.label == "12abc"


def test_heuristic_extractor_validation_error():
    extractor = HeuristicExtractor(schema=StrictNumericSchema)

    with pytest.raises(OCRValidationError, match="StrictNumericSchema"):
        extractor.extract("document_id: DOC-1\ntotal_amount: not-a-number\n")


def test_extract_unstructured_str_page_and_ocr_result():
    assert extract_unstructured("Key One: Value One\nInvalid Line\nKey Two: Value Two") == {
        "Key One": "Value One",
        "Key Two": "Value Two",
    }

    page1 = PageResult(
        page_number=1,
        key_values={"Invoice": "INV-1"},
        checkboxes=[CheckboxItem(label="Paid", checked=True)],
        tables=[{"rows": [{"cells": ["A", "B"]}]}],
    )
    page2 = PageResult(
        page_number=2,
        key_values={"Currency": "USD"},
        checkboxes=[CheckboxItem(label="Approved", checked=False)],
        tables=[{"rows": [{"cells": ["C", "D"]}]}],
    )

    page_data = extract_unstructured(page1)
    assert page_data["Invoice"] == "INV-1"
    assert page_data["Paid"] is True
    assert len(page_data["tables"]) == 1

    ocr_data = extract_unstructured(OCRResult(pages=[page1, page2]))
    assert ocr_data["Invoice"] == "INV-1"
    assert ocr_data["Currency"] == "USD"
    assert ocr_data["Paid"] is True
    assert ocr_data["Approved"] is False
    assert len(ocr_data["tables"]) == 2
