# Spec: Remove LLM Coupling and Introduce Injectable Post-Processing

- **Slug**: `remove-llm-post-processor`
- **Date**: `2026-12-30`
- **Status**: Approved
- **Stacks**: `python`

## Goal

Decouple `vector-ocr` from all direct LLM integrations, prompts, credentials, and dependencies so the package is solely responsible for document preprocessing, OCR recognition, and layout reconstruction, while enabling consuming applications to inject an optional synchronous or asynchronous post-processing callback (`post_processor`) into `OCRPipeline`.

## Non-Goals

- Rewriting image preprocessing (`ImagePreprocessor`), layout detection (`LayoutDetector`), layout reconstruction (`LayoutProcessor`), or OCR engine adapters (`OCREngine`, `PaddleOCREngine`, `OCRRouter`).
- Importing or coupling to any external AI/agent framework (LangChain, LiteLLM, Bedrock, OpenAI, Google ADK, etc.).
- Introducing new runtime dependencies, database layers, or web framework bindings.
- Performing git write operations (`git add/commit/branch/push`).

## Acceptance Criteria

- **AC-1 (Complete LLM Removal)**: Zero direct LLM code, prompts, provider clients, or dependencies remain in `src/` and `pyproject.toml`:
  - `LLMConfig`, `OCRConfig.enable_llm`, and `OCRConfig.llm` are removed from `src/vector_ocr/config.py` and `src/vector_ocr/__init__.py`.
  - `src/vector_ocr/extraction/extractor.py` (`LLMExtractor`, `SYSTEM_PROPMT`, LiteLLM/Bedrock/LangChain calls, and `preprocessed.json` write) is removed.
  - `litellm` optional extra (`llm`) and `litellm` entry in `all` plus `"llm-extraction"` keyword are removed from `pyproject.toml`.
  - `--model` (and LLM-driven `--schema` wiring) are removed from `src/vector_ocr/cli.py`.
- **AC-2 (Injectable Post-Processor & Clean Contract)**:
  - `src/vector_ocr/postprocessing.py` defines `@runtime_checkable` `PostProcessor` and `AsyncPostProcessor` `Protocol`s plus `PostProcessorCallable` type alias and `validate_post_processor` helper, exported from `vector_ocr`.
  - `OCRPipeline.__init__` accepts optional `post_processor: PostProcessorCallable | None = None` (and raises `OCRConfigurationError` if a non-callable is passed).
  - `OCRPipeline.process(source, *, post_processor=None)` runs OCR extraction and, if a `post_processor` is configured (per-call override taking precedence over instance default), invokes it with the full `OCRResult` and returns the callback's result directly.
  - No stray debug files (`ocr_result.json`, `preprocessed.json`) are written to disk during processing.
- **AC-3 (Independent Raw OCR & Backward Compatibility)**:
  - Without a `post_processor`, `OCRPipeline.process(source)` returns `OCRResult` unchanged (all preprocessing, OCR recognition, confidence filtering, layout blocks, reading order, key-values, tables, checkboxes, document metadata, and timing preserved).
  - `OCRPipeline.extract(source) -> OCRResult` always returns raw `OCRResult` independently, even when a `post_processor` is configured on the pipeline.
  - `OCRResult` and `PageResult` schemas keep all existing fields (`extraction` remains optional `dict[str, Any] | None = None` with updated non-LLM description).
  - Non-LLM deterministic extraction utilities (`vector_ocr.extraction.schema` schemas/helpers and deterministic `HeuristicExtractor` / `extract_unstructured` in `src/vector_ocr/extraction/heuristic.py`) remain intact without any LLM code.
  - Missing OCR engine (when `ocr_engine=None` and PaddleOCR is unavailable) raises a clear `OCRProcessingError` instead of an `AttributeError` on `None`.
- **AC-4 (Sync & Safe Async Execution)**:
  - Synchronous `OCRPipeline.process(...)` preserves the synchronous API and never calls `asyncio.run()`.
  - Passing an `async def` callback or a callback returning an `Awaitable` to synchronous `process(...)` raises `OCRPostProcessingError` (closing any unawaited coroutine cleanly) instructing callers to use `await pipeline.aprocess(...)`.
  - `async def OCRPipeline.aprocess(source, *, post_processor=None)` runs OCR extraction off the event loop via `asyncio.to_thread(self.extract, source)` and supports both `async` callbacks (awaited) and synchronous callbacks (returned directly).
- **AC-5 (Distinct, Non-Swallowing Error Handling)**:
  - `OCRPostProcessingError(OCRException)` is added to `src/vector_ocr/exceptions.py` and exported from `vector_ocr`.
  - Exceptions raised by a sync or async `post_processor` are never swallowed and never produce partial/misleading JSON; non-`OCRPostProcessingError` exceptions are wrapped in `OCRPostProcessingError` preserving `__cause__` (`raise ... from exc`) and `details={"cause_type": type(exc).__name__}`.
  - OCR stage failures (`OCRProcessingError`, `OCRModelError`) remain distinct and do not invoke `post_processor`.
- **AC-6 (Tests — No Real LLM Calls)**:
  - Automated `pytest` suite covers: (1) OCR without callback + raw `extract()`, (2) sync callback (init & per-call), (3) callback receiving full `OCRResult` (text, pages, regions, key-values, metadata), (4) callback returning structured JSON/Pydantic model, (5) sync & async callback exceptions vs OCR errors, (6) `aprocess` with async & sync callbacks + async callback rejected in sync `process()`, (7) backward compatibility, deterministic `HeuristicExtractor`, and updated CLI tests — all passing with mocked OCR/agent behavior and zero LLM API calls.
- **AC-7 (Documentation & Examples)**:
  - `README.md` documents the OCR-only responsibility, optional injected `post_processor`, `PostProcessor` / `AsyncPostProcessor` input/output contract, sync & async agent integration examples, CLI usage without LLM flags, and breaking-change migration notes (`LLMConfig` / `LLMExtractor` / `--model` / `--schema`).
  - `examples/quickstart.py`, `examples/custom_schema.py`, and `examples/agent_post_processor.py` are updated/added with runnable mock-engine examples showing raw OCR and external agent injection.

## Tasks

| Task ID | Summary | Owned Files | Depends On | Check Command | Security Sensitive |
|---|---|---|---|---|---|
| T1 | Remove LLM config/deps, add `OCRPostProcessingError` & `PostProcessor` protocols | `src/vector_ocr/config.py`, `src/vector_ocr/exceptions.py`, `src/vector_ocr/postprocessing.py`, `src/vector_ocr/schemas/result.py`, `pyproject.toml` | none | `.venv/bin/python -c "import vector_ocr.config, vector_ocr.exceptions, vector_ocr.postprocessing, vector_ocr.schemas.result"` | true |
| T2 | Delete `LLMExtractor` and preserve deterministic `HeuristicExtractor` | `src/vector_ocr/extraction/extractor.py`, `src/vector_ocr/extraction/heuristic.py`, `src/vector_ocr/extraction/__init__.py` | none | `.venv/bin/python -c "import vector_ocr.extraction as e; assert hasattr(e, 'HeuristicExtractor') and not hasattr(e, 'LLMExtractor')"` | false |
| T3 | Refactor `OCRPipeline` (`extract`, `process`, `aprocess`, `post_processor`) and exports | `src/vector_ocr/pipeline.py`, `src/vector_ocr/__init__.py` | T1, T2 | `.venv/bin/python -c "import vector_ocr; assert hasattr(vector_ocr, 'PostProcessor') and not hasattr(vector_ocr, 'LLMConfig')"` | false |
| T4 | Remove LLM flags and stale mock engine choice from CLI | `src/vector_ocr/cli.py` | T1, T2 | `.venv/bin/python -c "from vector_ocr.cli import create_parser; p = create_parser(); assert '--model' not in p.format_help()"` | false |
| T5 | Update and add comprehensive unit tests (sync, async, errors, extraction, CLI) | `tests/test_pipeline.py`, `tests/test_extraction.py`, `tests/test_cli.py` | T3, T4 | `.venv/bin/pytest` | false |
| T6 | Update `README.md` and usage examples with agent injection & migration guide | `README.md`, `examples/quickstart.py`, `examples/custom_schema.py`, `examples/agent_post_processor.py` | T3, T4 | `.venv/bin/ruff check examples/ && .venv/bin/python examples/agent_post_processor.py` | false |

> Parallel rule: two tasks may run in parallel only if their `Owned Files` are disjoint and neither depends on the other.
> Waves: Wave 1 = `T1, T2` (parallel) -> Wave 2 = `T3, T4` (parallel) -> Wave 3 = `T5, T6` (parallel).

## Risks & Open Questions

- **Local test environment**: No `.venv` currently exists in the repo (system `python3` is 3.9.6; Python 3.12 + `uv` are installed). Creating `.venv` with `uv venv --python 3.12 && uv pip install -e ".[dev,cv]"` is required to run `pytest`, `ruff`, and `.factory/gates.sh` (`test_detection.py` and `test_preprocessing.py` depend on `cv2`/`numpy`).
- **Breaking API changes (intentional per Objective)**:
  - `LLMConfig`, `OCRConfig.enable_llm`, `OCRConfig.llm`, `LLMExtractor`, `OCRPipeline(model=..., extractor=...)`, `OCRPipeline.process(schema=..., model=..., extractor=...)`, and CLI `--model` / `--schema` are removed. Consumers wanting schema extraction should inject their own external agent (or `HeuristicExtractor`) via `OCRPipeline(post_processor=...)`.
  - When `post_processor` is provided, `OCRPipeline.process()` returns the callback's output directly rather than an `OCRResult`; callers needing raw OCR output can omit `post_processor` or call `OCRPipeline.extract(source)`.
