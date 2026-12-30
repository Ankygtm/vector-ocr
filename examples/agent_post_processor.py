"""Example demonstrating raw OCR and sync/async external agent injection."""

import asyncio
from typing import Any

from PIL import Image

from vector_ocr import OCRConfig, OCRPipeline, OCRResult
from vector_ocr.ocr.base import OCREngine
from vector_ocr.schemas import OCRRegion


class MockInvoiceEngine(OCREngine):
    """Minimal mock OCR engine so this example runs without external models."""

    @property
    def name(self) -> str:
        return "mock_invoice_engine"

    def recognize(
        self, image: Image.Image, regions: list[OCRRegion] | None = None
    ) -> list[OCRRegion]:
        text = "Invoice Number: INV-2026-042\nVendor: Acme Corp\nTotal: 1250.00"
        return [OCRRegion(text=text, bbox=[0, 0, image.width, image.height], engine=self.name)]


class MockSyncAgent:
    """Stand-in for a synchronous external agent or service client."""

    def process(self, ocr_result: OCRResult) -> dict[str, Any]:
        fields = {}
        for line in ocr_result.full_text.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip().lower().replace(" ", "_")] = value.strip()
        return {
            "mode": "sync_agent",
            "page_count": len(ocr_result.pages),
            "extracted": fields,
        }


class MockAsyncAgent:
    """Stand-in for an asynchronous external agent or HTTP service client."""

    async def process(self, ocr_result: OCRResult) -> dict[str, Any]:
        await asyncio.sleep(0)
        return {
            "mode": "async_agent",
            "engine": ocr_result.metadata.get("engine"),
            "char_count": len(ocr_result.full_text),
            "page_count": len(ocr_result.pages),
        }


async def main() -> None:
    config = OCRConfig(enable_preprocessing=False, enable_layout=True)
    pipeline = OCRPipeline(config=config, ocr_engine=MockInvoiceEngine())
    dummy_img = Image.new("RGB", (600, 300), color="white")

    # (a) Raw OCR extraction always returns OCRResult
    raw_result = pipeline.extract(dummy_img)
    print("--- (a) Raw OCRResult ---")
    print(raw_result.full_text)

    # (b) Inject a synchronous external agent callback
    sync_agent = MockSyncAgent()
    sync_output = pipeline.process(dummy_img, post_processor=sync_agent.process)
    print("\n--- (b) Sync Agent Output ---")
    print(sync_output)

    # (c) Inject an asynchronous external agent callback via aprocess()
    async_agent = MockAsyncAgent()
    async_output = await pipeline.aprocess(dummy_img, post_processor=async_agent.process)
    print("\n--- (c) Async Agent Output ---")
    print(async_output)


if __name__ == "__main__":
    asyncio.run(main())
