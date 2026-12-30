"""Test OCRPipeline extraction, injectable post-processing, async execution, and error handling."""

import asyncio
import gc
import inspect
import sys
import warnings
from typing import Any

import pytest
from PIL import Image
from pydantic import BaseModel

from vector_ocr.exceptions import (
    OCRConfigurationError,
    OCRModelError,
    OCRPostProcessingError,
    OCRProcessingError,
)
from vector_ocr.extraction import HeuristicExtractor
from vector_ocr.ocr.base import OCREngine
from vector_ocr.pipeline import OCRPipeline
from vector_ocr.schemas import OCRRegion, OCRResult


class MockPipelineEngine(OCREngine):
    def __init__(self, default_text: str = "Test Content") -> None:
        self._text = default_text

    @property
    def name(self) -> str:
        return "mock_engine"

    def recognize(
        self, image: Image.Image, regions: list[OCRRegion] | None = None
    ) -> list[OCRRegion]:
        return [
            OCRRegion(
                text=self._text,
                confidence=0.95,
                bbox=[0, 0, image.width, image.height],
                engine=self.name,
            )
        ]


class FailingPipelineEngine(OCREngine):
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    @property
    def name(self) -> str:
        return "failing_engine"

    def recognize(
        self, image: Image.Image, regions: list[OCRRegion] | None = None
    ) -> list[OCRRegion]:
        raise self._exc


class SampleReceipt(BaseModel):
    store: str | None = None
    total: float | None = None


def _make_image(size: tuple[int, int] = (300, 300)) -> Image.Image:
    return Image.new("RGB", size, color="white")


def test_pipeline_basic_process_without_callback(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(default_text="Receipt Total: 42.50"))

    result = pipeline.process(_make_image())

    assert isinstance(result, OCRResult)
    assert len(result.pages) == 1
    assert "Receipt Total: 42.50" in result.full_text
    assert result.document["status"] == "success"
    assert result.document["page_count"] == 1
    assert result.metadata["engine"] == "mock_engine"
    assert "duration_seconds" in result.metadata
    assert result.extraction is None
    assert result.pages[0].key_values.get("Receipt Total") == "42.50"
    assert not (tmp_path / "ocr_result.json").exists()
    assert not (tmp_path / "preprocessed.json").exists()


def test_pipeline_multipage_list():
    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(default_text="Page Content"))

    result = pipeline.process([_make_image((200, 200)), _make_image((200, 200))])

    assert isinstance(result, OCRResult)
    assert len(result.pages) == 2
    assert result.document["page_count"] == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2
    assert result.extraction is None


def test_pipeline_extract_ignores_configured_post_processor():
    called = False

    def post_processor(ocr_result: OCRResult) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"text": ocr_result.full_text}

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="Receipt Total: 42.50"),
        post_processor=post_processor,
    )

    result = pipeline.extract(_make_image())

    assert isinstance(result, OCRResult)
    assert result.extraction is None
    assert not called


def test_pipeline_sync_callback_at_init():
    def post_processor(ocr_result: OCRResult) -> dict[str, Any]:
        return {"summary": ocr_result.full_text, "pages": len(ocr_result.pages)}

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="Invoice: INV-42"),
        post_processor=post_processor,
    )

    output = pipeline.process(_make_image())

    assert output == {"summary": "Invoice: INV-42", "pages": 1}


def test_pipeline_sync_callback_per_call_override():
    default_called = False

    def default_cb(ocr_result: OCRResult) -> dict[str, str]:
        nonlocal default_called
        default_called = True
        return {"source": "default"}

    def override_cb(ocr_result: OCRResult) -> dict[str, str]:
        return {"source": "override", "text": ocr_result.full_text}

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="Hello World"),
        post_processor=default_cb,
    )

    output = pipeline.process(_make_image(), post_processor=override_cb)

    assert not default_called
    assert output == {"source": "override", "text": "Hello World"}


def test_pipeline_callback_receives_full_ocr_result():
    captured: list[OCRResult] = []

    def inspector(ocr_result: OCRResult) -> dict[str, bool]:
        captured.append(ocr_result)
        return {"ok": True}

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="store: Apple Store\ntotal: 999.00"),
        post_processor=inspector,
    )

    pipeline.process(_make_image())

    assert len(captured) == 1
    received = captured[0]
    assert isinstance(received, OCRResult)
    assert "store: Apple Store" in received.full_text
    assert len(received.pages) == 1
    assert len(received.pages[0].regions) >= 1
    assert received.pages[0].key_values.get("store") == "Apple Store"
    assert received.pages[0].key_values.get("total") == "999.00"
    assert received.metadata["engine"] == "mock_engine"
    assert "languages" in received.metadata
    assert "duration_seconds" in received.metadata


def test_pipeline_callback_returning_pydantic_model():
    def to_receipt(ocr_result: OCRResult) -> SampleReceipt:
        kv = ocr_result.pages[0].key_values
        return SampleReceipt(store=kv.get("store"), total=float(kv["total"]))

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="store: Apple Store\ntotal: 999.00"),
        post_processor=to_receipt,
    )

    output = pipeline.process(_make_image())

    assert isinstance(output, SampleReceipt)
    assert output.store == "Apple Store"
    assert output.total == 999.00


def test_pipeline_with_heuristic_extractor_post_processor():
    extractor = HeuristicExtractor(schema=SampleReceipt)
    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="store: Apple Store\ntotal: 999.00"),
        post_processor=extractor,
    )

    output = pipeline.process(_make_image())

    assert isinstance(output, SampleReceipt)
    assert output.store == "Apple Store"
    assert output.total == 999.00


@pytest.mark.parametrize("bad_callback", ["not-callable", 123, {"key": "value"}])
def test_pipeline_non_callable_post_processor_raises_config_error(bad_callback):
    with pytest.raises(OCRConfigurationError):
        OCRPipeline(ocr_engine=MockPipelineEngine(), post_processor=bad_callback)

    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine())
    with pytest.raises(OCRConfigurationError):
        pipeline.process(_make_image(), post_processor=bad_callback)

    with pytest.raises(OCRConfigurationError):
        asyncio.run(pipeline.aprocess(_make_image(), post_processor=bad_callback))


def test_pipeline_sync_callback_exception_wrapped():
    def failing_cb(ocr_result: OCRResult) -> None:
        raise ValueError("downstream failure")

    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(), post_processor=failing_cb)

    with pytest.raises(OCRPostProcessingError) as exc_info:
        pipeline.process(_make_image())

    err = exc_info.value
    assert isinstance(err.__cause__, ValueError)
    assert str(err.__cause__) == "downstream failure"
    assert err.details == {"cause_type": "ValueError"}


def test_pipeline_sync_callback_post_processing_error_reraised():
    original = OCRPostProcessingError("custom post error", details={"step": "parse"})

    def failing_cb(ocr_result: OCRResult) -> None:
        raise original

    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(), post_processor=failing_cb)

    with pytest.raises(OCRPostProcessingError) as exc_info:
        pipeline.process(_make_image())

    assert exc_info.value is original


def test_pipeline_ocr_error_propagates_without_invoking_callback():
    called = False

    def post_processor(ocr_result: OCRResult) -> dict[str, Any]:
        nonlocal called
        called = True
        return {}

    pipeline = OCRPipeline(
        ocr_engine=FailingPipelineEngine(OCRModelError("engine crashed")),
        post_processor=post_processor,
    )
    with pytest.raises(OCRModelError, match="engine crashed"):
        pipeline.process(_make_image())
    assert not called

    empty_pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(),
        post_processor=post_processor,
    )
    with pytest.raises(OCRProcessingError, match="No readable pages"):
        empty_pipeline.process([])
    assert not called


def test_pipeline_missing_engine_raises_processing_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    pipeline = OCRPipeline(ocr_engine=None)

    assert pipeline.engine is None

    with pytest.raises(OCRProcessingError, match="No OCR engine configured"):
        pipeline.extract(_make_image())

    with pytest.raises(OCRProcessingError, match="No OCR engine configured"):
        pipeline.process(_make_image())


def test_pipeline_aprocess_without_callback():
    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(default_text="Async OCR"))

    result = asyncio.run(pipeline.aprocess(_make_image()))

    assert isinstance(result, OCRResult)
    assert result.full_text == "Async OCR"
    assert result.extraction is None


def test_pipeline_aprocess_with_async_callback_and_override():
    default_called = False

    async def default_async_cb(ocr_result: OCRResult) -> dict[str, str]:
        nonlocal default_called
        default_called = True
        await asyncio.sleep(0)
        return {"source": "default", "text": ocr_result.full_text}

    async def override_async_cb(ocr_result: OCRResult) -> dict[str, str]:
        await asyncio.sleep(0)
        return {"source": "override", "text": ocr_result.full_text}

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(default_text="Async Payload"),
        post_processor=default_async_cb,
    )

    init_output = asyncio.run(pipeline.aprocess(_make_image()))
    assert init_output == {"source": "default", "text": "Async Payload"}
    assert default_called

    default_called = False
    override_output = asyncio.run(
        pipeline.aprocess(_make_image(), post_processor=override_async_cb)
    )
    assert not default_called
    assert override_output == {"source": "override", "text": "Async Payload"}


def test_pipeline_aprocess_with_sync_callback():
    def sync_cb(ocr_result: OCRResult) -> dict[str, str]:
        return {"mode": "sync", "text": ocr_result.full_text}

    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(default_text="Sync Inside Async"))

    output = asyncio.run(pipeline.aprocess(_make_image(), post_processor=sync_cb))

    assert output == {"mode": "sync", "text": "Sync Inside Async"}


def test_pipeline_aprocess_async_callback_exception_wrapped():
    async def failing_async_cb(ocr_result: OCRResult) -> None:
        await asyncio.sleep(0)
        raise RuntimeError("async agent failed")

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(),
        post_processor=failing_async_cb,
    )

    with pytest.raises(OCRPostProcessingError) as exc_info:
        asyncio.run(pipeline.aprocess(_make_image()))

    err = exc_info.value
    assert isinstance(err.__cause__, RuntimeError)
    assert str(err.__cause__) == "async agent failed"
    assert err.details == {"cause_type": "RuntimeError"}


def test_pipeline_aprocess_async_post_processing_error_reraised():
    original = OCRPostProcessingError("direct async post error")

    async def failing_async_cb(ocr_result: OCRResult) -> None:
        raise original

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(),
        post_processor=failing_async_cb,
    )

    with pytest.raises(OCRPostProcessingError) as exc_info:
        asyncio.run(pipeline.aprocess(_make_image()))

    assert exc_info.value is original


def test_pipeline_sync_process_rejects_async_def_callback():
    async def async_cb(ocr_result: OCRResult) -> dict[str, str]:
        return {"text": ocr_result.full_text}

    pipeline = OCRPipeline(ocr_engine=MockPipelineEngine(), post_processor=async_cb)

    with pytest.raises(OCRPostProcessingError, match="aprocess") as exc_info:
        pipeline.process(_make_image())

    assert exc_info.value.details == {"cause_type": "TypeError"}


def test_pipeline_sync_process_rejects_awaitable_and_closes_coroutine():
    created: list[Any] = []

    async def _helper(ocr_result: OCRResult) -> dict[str, str]:
        return {"text": ocr_result.full_text}

    def sync_wrapper_returning_coro(ocr_result: OCRResult) -> Any:
        coro = _helper(ocr_result)
        created.append(coro)
        return coro

    pipeline = OCRPipeline(
        ocr_engine=MockPipelineEngine(),
        post_processor=sync_wrapper_returning_coro,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(OCRPostProcessingError, match="aprocess") as exc_info:
            pipeline.process(_make_image())
        gc.collect()

    assert exc_info.value.details == {"cause_type": "TypeError"}
    assert len(created) == 1
    assert inspect.getcoroutinestate(created[0]) == inspect.CORO_CLOSED
    unawaited_warnings = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) and "never awaited" in str(w.message)
    ]
    assert unawaited_warnings == []
