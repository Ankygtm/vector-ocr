# Evals: Remove LLM Coupling and Introduce Injectable Post-Processing

- **Spec**: `docs/specs/remove-llm-post-processor.md`
- **Status**: Approved

## Executable Evals

| Eval ID | Criterion | Type | Command / Test | Expected Result |
|---|---|---|---|---|
| E1 | AC-1 | executable | `grep -rn -i -E "litellm|LLMConfig|LLMExtractor|SYSTEM_PROPMT|enable_llm|bedrock|invoke_model" src/ pyproject.toml` | Exit 1 (zero matches) |
| E2 | AC-2, AC-3, AC-4, AC-5, AC-6 | executable | `.venv/bin/pytest -v tests/test_pipeline.py` | Exit 0; covers no-callback, raw `extract()`, sync callback, structured JSON return, callback exceptions (`OCRPostProcessingError` + `__cause__`), OCR error isolation, async `aprocess()` (async + sync callbacks + async exception), async callback rejected in sync `process()`, and no `ocr_result.json` file created |
| E3 | AC-3, AC-6 | executable | `.venv/bin/pytest -v tests/test_extraction.py tests/test_cli.py` | Exit 0; deterministic `HeuristicExtractor` & schemas pass; CLI passes without `--model` or `--schema` |
| E4 | AC-1..AC-6 | executable | `bash .factory/gates.sh` | Exit 0; `ruff check`, `ruff format --check`, and full `pytest` suite (all test files) pass |
| E5 | AC-7 | executable | `.venv/bin/python examples/custom_schema.py && .venv/bin/python examples/agent_post_processor.py` | Exit 0; prints structured output from injected post-processor without real LLM calls |

## Written Rubric (Non-Executable Checks)

| Eval ID | Criterion | Rubric Check | Evidence Required |
|---|---|---|---|
| R1 | AC-2, AC-4 | `PostProcessor` and `AsyncPostProcessor` protocols are framework-agnostic, accept `OCRResult`, and sync `process()` never calls `asyncio.run()` | `src/vector_ocr/postprocessing.py`, `src/vector_ocr/pipeline.py` |
| R2 | AC-5 | Callback exceptions are distinguished from OCR errors via `OCRPostProcessingError`, preserve cause chain, and never return partial/misleading JSON | `src/vector_ocr/exceptions.py`, `src/vector_ocr/pipeline.py`, `tests/test_pipeline.py` |
| R3 | AC-7 | `README.md` clearly explains OCR-only scope, `post_processor` input/output contract, sync & async external agent integration examples, and breaking-change migration path | `README.md` |
| R4 | All | Only scoped files modified; no existing non-LLM OCR tests skipped or weakened; zero git write operations performed | `git status --short`, `git diff --stat` |
| R5 | Security | Dependency manifest (`pyproject.toml`) and config cleanup (`src/vector_ocr/config.py`) verified clean by `security` reviewer | `security` reviewer verdict `PASS` |
