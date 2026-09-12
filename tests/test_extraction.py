"""Test schema-driven extraction and validation."""


from pydantic import BaseModel

from vector_ocr.extraction import InvoiceSchema, LLMExtractor


class SimpleDocSchema(BaseModel):
    document_id: str | None = None
    total_amount: float | None = None


def test_heuristic_extraction():
    extractor = LLMExtractor()
    text = "document_id: DOC-5544\ntotal_amount: 1500.50\n"

    result = extractor.extract(text, schema=SimpleDocSchema)
    assert result.document_id == "DOC-5544"
    assert result.total_amount == 1500.50


def test_invoice_schema_validation():
    extractor = LLMExtractor()
    text = "invoice_number: INV-1001\ndate: 2026-09-12\ntotal: 450.00\nvendor_name: Acme Corp\n"

    invoice = extractor.extract(text, schema=InvoiceSchema)
    assert invoice.invoice_number == "INV-1001"
    assert invoice.date == "2026-09-12"
    assert invoice.total == 450.00
    assert invoice.vendor_name == "Acme Corp"
