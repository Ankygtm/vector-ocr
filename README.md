# Vector OCR

Reusable, framework-independent OCR and document processing pipeline in Python.

---

## Overview

`vector-ocr` focuses strictly on document preprocessing, OCR recognition, and layout reconstruction from scanned documents, images, and PDFs. It has zero built-in LLM dependencies or provider credentials. When semantic understanding or schema extraction is needed, consuming applications inject an optional synchronous or asynchronous `post_processor` callback—such as an external AI agent or deterministic `HeuristicExtractor`—directly into `OCRPipeline`.

### Pipeline Architecture

```text
Document (Image / PDF)
   ↓
Image Preprocessing (Deskew, Denoise, Enhance, Resize)
   ↓
Layout & Region Detection (Text blocks, Tables, Headers, Footers)
   ↓
OCR Routing & Recognition (PaddleOCR / Pluggable Engines)
   ↓
Layout Reconstruction (Reading order, Spatial grouping, Key-Value pairs, Tables, Checkboxes)
   ↓
Raw OCRResult
   ↓
Optional Injected post_processor Callback (Sync or Async)
   ├── None      → returns OCRResult
   └── callable  → invokes callback(ocr_result) and returns its output directly
```

---

## Installation

Requires **Python 3.12+**.

### Core Installation
```bash
pip3 install vector-ocr
```

### With Optional Extensions
```bash
# Computer Vision enhancements (OpenCV, NumPy)
pip3 install "vector-ocr[cv]"

# PaddleOCR integration
pip3 install "vector-ocr[paddle]"

# Development dependencies (pytest, pytest-cov, ruff, build)
pip3 install "vector-ocr[dev]"

# All optional dependencies
pip3 install "vector-ocr[all]"
```

---

## Quick Start

```python
from vector_ocr import OCRConfig, OCRPipeline

# 1. Initialize pipeline
pipeline = OCRPipeline()

# 2. Extract OCR results from an image or PDF
result = pipeline.extract("document.png")  # or pipeline.process("document.png")

# 3. Access full text, spatial regions, key-values, and metadata
print(result.full_text)

for page in result.pages:
    print(f"Page {page.page_number} ({page.width}x{page.height}):")
    for region in page.regions:
        print(f"  [{region.confidence:.2f}] {region.bbox} ({region.region_type}): {region.text}")
```

---

## Post-Processing Contract (External Agents & Extractors)

`vector-ocr` defines two framework-agnostic runtime-checkable protocols in `vector_ocr.postprocessing` (re-exported from `vector_ocr`):

- **`PostProcessor[T]`**: Synchronous callable `(ocr_result: OCRResult) -> T`.
- **`AsyncPostProcessor[T]`**: Asynchronous callable `(ocr_result: OCRResult) -> Awaitable[T]`.
- **`PostProcessorCallable`**: `PostProcessor[Any] | AsyncPostProcessor[Any]`.

### Input & Output Contract
- **Input**: The complete `OCRResult`, containing:
  - `full_text`: Combined text across all pages in reading order.
  - `pages`: List of `PageResult` objects with `regions` (`text`, `bbox`, `confidence`, `region_type`, `engine`), `blocks`, `tables`, `key_values`, `checkboxes`, and page-level `metadata`.
  - `document`: Document-level info (`page_count`, `status`).
  - `metadata`: Execution provenance (`engine`, `languages`, `duration_seconds`).
- **Output**: Any consumer-defined value—such as a `dict`, JSON-serializable structure, Pydantic model, or domain object. When a callback runs, `OCRPipeline.process()` / `OCRPipeline.aprocess()` returns that value directly without wrapping it.
- **Optional & Framework-Agnostic**: Pass `post_processor=None` (the default) to receive `OCRResult` unchanged. Callbacks can wrap any external agent, HTTP service, workflow, or deterministic extractor without `vector-ocr` importing it.

### Execution Methods
| Method | Behavior |
|---|---|
| `pipeline.extract(source) -> OCRResult` | Always runs OCR only and returns raw `OCRResult`, even if a default `post_processor` is configured on the pipeline. |
| `pipeline.process(source, *, post_processor=None) -> Any` | Synchronous API. Uses per-call `post_processor` if given, otherwise the instance default. Returns raw `OCRResult` when no callback is set; otherwise calls `callback(ocr_result)` and returns its output directly. Never calls `asyncio.run()`: passing an `async def` callback or one returning an awaitable raises `OCRPostProcessingError` (closing any unawaited coroutine). |
| `await pipeline.aprocess(source, *, post_processor=None) -> Any` | Async API. Runs `self.extract(source)` off the event loop via `asyncio.to_thread`, then invokes the callback. Supports both `async` callbacks (awaited) and synchronous callbacks (returned directly). |

### Sync External Agent Example

```python
from vector_ocr import OCRConfig, OCRPipeline, OCRResult


class InvoiceAgent:
    """Example wrapper around your own synchronous agent or service."""

    def process(self, ocr_result: OCRResult) -> dict[str, object]:
        # Forward full_text, pages, tables, key_values, checkboxes, and metadata
        # to your external agent/service and return structured output.
        return {
            "page_count": len(ocr_result.pages),
            "raw_text": ocr_result.full_text,
            "detected_keys": ocr_result.pages[0].key_values if ocr_result.pages else {},
        }


agent = InvoiceAgent()
pipeline = OCRPipeline(config=OCRConfig(languages=["en"]), post_processor=agent.process)

# Always retrieve raw OCR output without invoking the agent
raw_result = pipeline.extract("invoice.png")

# Run OCR + injected sync agent (returns the agent's dict directly)
structured = pipeline.process("invoice.png")

# Override the post-processor for a single call
summary = pipeline.process("invoice.png", post_processor=lambda r: {"chars": len(r.full_text)})
```

### Async External Agent Example

```python
import asyncio
from vector_ocr import OCRPipeline, OCRResult


class AsyncDocumentAgent:
    """Example wrapper around your own async agent or HTTP client."""

    async def process(self, ocr_result: OCRResult) -> dict[str, object]:
        await asyncio.sleep(0)  # Replace with your async agent/service call
        return {
            "pages": len(ocr_result.pages),
            "text_preview": ocr_result.full_text[:120],
        }


async def main() -> None:
    agent = AsyncDocumentAgent()
    pipeline = OCRPipeline(post_processor=agent.process)

    # Use aprocess() for async callbacks (sync process() raises OCRPostProcessingError)
    structured = await pipeline.aprocess("document.png")
    print(structured)


asyncio.run(main())
```

### Deterministic Schema Extraction (No LLM)

For lightweight rule-based extraction without any external agent, inject `HeuristicExtractor` with a Pydantic model:

```python
from pydantic import BaseModel
from vector_ocr import OCRPipeline
from vector_ocr.extraction import HeuristicExtractor


class MedicalPrescription(BaseModel):
    doctor_name: str | None = None
    patient_name: str | None = None
    diagnosis: str | None = None


extractor = HeuristicExtractor(schema=MedicalPrescription)
pipeline = OCRPipeline(post_processor=extractor)
prescription = pipeline.process("prescription.png")
```

See [examples/custom_schema.py](examples/custom_schema.py) and [examples/agent_post_processor.py](examples/agent_post_processor.py) for complete runnable examples using a mock `OCREngine`.

---

## Error Handling

`vector-ocr` keeps configuration, OCR, and post-processing failures distinct:

| Exception | When Raised |
|---|---|
| `OCRConfigurationError` | Passing a non-callable value (other than `None`) as `post_processor` to `OCRPipeline(...)`, `process(...)`, or `aprocess(...)`. |
| `OCRProcessingError` | Missing/unreadable input pages, missing OCR engine (when `ocr_engine=None` and PaddleOCR is not installed), missing PDF backend, or OCR stage failures. The `post_processor` callback is **not** invoked. |
| `OCRModelError` | Loading or running an OCR engine/model fails. The `post_processor` callback is **not** invoked. |
| `OCRPostProcessingError` | Raised when a sync or async `post_processor` fails, or when an async callback / awaitable is passed to synchronous `process()`. Exceptions raised by callbacks are never swallowed and never produce partial JSON; non-`OCRPostProcessingError` exceptions are wrapped with `__cause__` preserved (`raise ... from exc`) and `details={"cause_type": type(exc).__name__}`. |
| `OCRValidationError` | Raised by `HeuristicExtractor` when extracted fields fail Pydantic schema validation. |

```python
from vector_ocr import OCRPipeline, OCRPostProcessingError, OCRProcessingError

try:
    output = pipeline.process("document.png")
except OCRProcessingError as exc:
    # Handle preprocessing or OCR failure
    print(f"OCR stage failed: {exc}")
except OCRPostProcessingError as exc:
    # Inspect the original callback exception via __cause__
    print(f"Post-processor failed ({exc.details}): {exc.__cause__}")
```

---

## Configuration

`OCRConfig` controls preprocessing, layout reconstruction, OCR backend selection, languages, and confidence filtering:

```python
from vector_ocr import OCRConfig, OCRPipeline, PreprocessingConfig

config = OCRConfig(
    enable_preprocessing=True,
    enable_layout=True,
    ocr_engine="auto",
    languages=["en"],
    confidence_threshold=0.6,
    preprocessing=PreprocessingConfig(
        crop_text=False,
        deskew=True,
        denoise=False,
        contrast_enhancement=False,
        binarize=False,
        normalize_illumination=False,
        target_dpi=300,
        max_dimension=4096,
    ),
)

pipeline = OCRPipeline(config=config)
```

---

## Command Line Interface (CLI)

The CLI runs OCR extraction only and supports plain text or structured JSON output:

```bash
# Basic text extraction to stdout
vector-ocr document.png

# Output full structured JSON (bounding boxes, confidence scores, reading order, key-values)
vector-ocr document.png --json

# Specify OCR language and engine backend ('auto' or 'paddle')
vector-ocr document.png --lang en --engine auto

# Enable verbose debug logging
vector-ocr document.png --verbose

# Save output directly to a file
vector-ocr document.png -o result.json --json
```

---

## Migration Guide (Breaking Changes)

Direct LLM coupling has been removed so `vector-ocr` remains OCR-only. Update existing integrations as follows:

| Removed API / Flag | Replacement |
|---|---|
| `vector-ocr[llm]` extra (`litellm`) | Removed. Install your chosen agent/LLM SDK in your consuming application instead. |
| `LLMConfig`, `OCRConfig.enable_llm`, `OCRConfig.llm` | Removed. Configure LLM/agent settings in your own application and pass a callback to `OCRPipeline(post_processor=...)`. |
| `LLMExtractor` (`vector_ocr.extraction.extractor`) | Removed. Use an injected external agent callback, or `HeuristicExtractor` (`vector_ocr.extraction`) for deterministic rule-based extraction. |
| `OCRPipeline(model=..., extractor=...)` | Removed. Use `OCRPipeline(post_processor=...)` with any sync or async callable. |
| `OCRPipeline.process(schema=..., model=..., extractor=...)` | Removed. Pass `post_processor=...` (per-call keyword-only override) to `process()` or `await aprocess()`, or inject `HeuristicExtractor(schema=YourModel)`. |
| CLI `--model` and `--schema` | Removed. Pipe `vector-ocr document.png --json` output to your downstream extractor or agent. |
| `result.extraction` populated by built-in LLM | `extract()` and `process()` without a callback leave `OCRResult.extraction` as `None`. |

### Return-Value Behavior Change
- **Without `post_processor`**: `pipeline.process(source)` returns `OCRResult` (same as before).
- **With `post_processor`**: `pipeline.process(source)` (and `await pipeline.aprocess(source)`) returns the callback's return value **directly** instead of an `OCRResult`.
- **Raw OCR anytime**: Call `pipeline.extract(source)` whenever you need the raw `OCRResult`, even if a default `post_processor` is configured on the pipeline.

---

## Testing & Development

### Local Editable Install (Python 3.12+)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip3 install -e ".[dev,cv]"
```

Or with `uv`:
```bash
uv venv --python 3.12
uv pip install -e ".[dev,cv]"
```

### Run Linting, Formatting & Tests
```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
```

### Build Package
```bash
.venv/bin/python -m build
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
