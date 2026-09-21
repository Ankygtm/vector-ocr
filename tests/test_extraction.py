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


def test_custom_callable_model_instance():
    def mock_custom_model(prompt_text, schema=None):
        return '{"document_id": "CUSTOM-999", "total_amount": 250.75}'

    extractor = LLMExtractor(custom_caller=mock_custom_model)
    text = "Some raw OCR text..."

    result = extractor.extract(text, schema=SimpleDocSchema)
    assert result.document_id == "CUSTOM-999"
    assert result.total_amount == 250.75


def test_custom_object_with_invoke():
    class MockLangChainModel:
        def invoke(self, prompt: str):
            class MockResponse:
                content = '{"document_id": "LC-123", "total_amount": 88.0}'
            return MockResponse()

    extractor = LLMExtractor(model=MockLangChainModel())
    result = extractor.extract("Some OCR text", schema=SimpleDocSchema)
    assert result.document_id == "LC-123"
    assert result.total_amount == 88.0


def test_schemaless_model_instance():
    def mock_cleaner(prompt_text):
        return {"candidate_name": "BISHAL TIWARI", "role": "F/O", "aircraft": "ATR 72-500"}

    extractor = LLMExtractor(custom_caller=mock_cleaner)
    result = extractor.extract("Some OCR text")
    assert result["candidate_name"] == "BISHAL TIWARI"
    assert result["role"] == "F/O"
