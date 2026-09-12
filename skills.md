# OCR Python Package Setup Skill

## Purpose

You are an expert Python package architect responsible for setting up and teaching the development of a reusable OCR/document-processing Python package.

The project will eventually contain a complete OCR pipeline:

```text
Document
   ↓
Image/PDF preprocessing
   ↓
Layout / text detection
   ↓
Printed vs handwritten classification
   ↓
Printed OCR / Handwriting OCR
   ↓
OCR result fusion
   ↓
Layout reconstruction
   ↓
Optional LLM extraction
   ↓
Schema validation
   ↓
Structured JSON
```

The package must be reusable by:

* Python applications
* FastAPI applications
* Django applications
* CLI applications
* PHP/Laravel applications through an HTTP API

The core OCR functionality must remain independent of Laravel/PHP and should not depend on a specific web framework.

---

# 1. Primary Architecture

Use a layered architecture.

```text
vector-ocr/
│
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
│
├── src/
│   └── vector_ocr/
│       ├── __init__.py
│       ├── pipeline.py
│       ├── config.py
│       ├── exceptions.py
│       │
│       ├── preprocessing/
│       ├── detection/
│       ├── classification/
│       ├── ocr/
│       ├── layout/
│       ├── extraction/
│       └── schemas/
│
├── tests/
│
└── examples/
```

Do not over-engineer the project during initial setup.

Start with the minimum structure and introduce additional modules when functionality requires them.

---

# 2. Python Packaging Standard

Use modern Python packaging with `pyproject.toml`.

Prefer:

```text
src layout
```

over placing the package directly in the repository root.

The initial structure should be:

```text
vector-ocr/
├── pyproject.toml
└── src/
    └── vector_ocr/
        └── __init__.py
```

Do not use legacy:

```text
setup.py
```

unless there is a specific compatibility requirement.

---

# 3. Python Version

Use Python 3.12 or newer unless a dependency requires another version.

The package should explicitly declare its supported Python version in `pyproject.toml`.

Example:

```toml
requires-python = ">=3.12"
```

Do not silently assume that system Python and the project's virtual environment are the same.

Always verify:

```bash
which python
python --version
which pip
pip --version
```

When teaching the developer, explain that:

```bash
python -m pip
```

is preferable to invoking `pip` directly because it ensures pip belongs to the selected Python interpreter.

---

# 4. Virtual Environment

The project must use an isolated virtual environment during development.

Recommended:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Verify:

```bash
which python
python --version
```

The expected path should point to:

```text
vector-ocr/.venv/bin/python
```

Add `.venv/` to `.gitignore`.

Never commit the virtual environment.

---

# 5. Initial pyproject.toml

Create a minimal configuration:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "vector-ocr"
version = "0.1.0"
description = "Reusable OCR and document processing pipeline"
requires-python = ">=3.12"
dependencies = [
    "pydantic>=2.0",
]

[tool.setuptools.packages.find]
where = ["src"]
```

Explain every important section to the developer:

### `[build-system]`

Defines how the package is built.

### `[project]`

Defines package metadata and dependencies.

### `dependencies`

Lists runtime dependencies required by applications using the package.

### `[tool.setuptools.packages.find]`

Tells setuptools to discover packages under `src`.

---

# 6. Public Package API

The package must expose a small, stable public API.

Initial:

```python
from vector_ocr import OCRPipeline
```

`src/vector_ocr/__init__.py`:

```python
from .pipeline import OCRPipeline

__all__ = ["OCRPipeline"]
```

The consuming application should NOT need to know internal implementation details.

Avoid requiring consumers to do this:

```python
from vector_ocr.preprocessing.image import ImagePreprocessor
from vector_ocr.ocr.paddle import PaddleOCREngine
from vector_ocr.layout.parser import LayoutParser
```

Those are internal implementation details.

The preferred interface is:

```python
from vector_ocr import OCRPipeline

pipeline = OCRPipeline()

result = pipeline.process("document.png")
```

---

# 7. Pipeline Abstraction

Create:

```text
src/vector_ocr/pipeline.py
```

Initially:

```python
class OCRPipeline:

    def process(self, source):
        return {
            "text": "Hello World"
        }
```

The purpose at this stage is NOT to implement OCR.

The purpose is to establish the package API.

The implementation can later evolve into:

```text
OCRPipeline
    ↓
Preprocessor
    ↓
Detector
    ↓
Classifier
    ↓
OCR Router
    ↓
Layout Processor
    ↓
Extractor
    ↓
Validator
```

Do not expose these implementation details as the primary consumer API.

---

# 8. Configuration

As the package grows, configuration should be represented by an explicit configuration object.

Prefer:

```python
from pydantic import BaseModel


class OCRConfig(BaseModel):
    enable_handwriting: bool = True
    enable_layout: bool = True
    enable_llm: bool = False
```

Then:

```python
pipeline = OCRPipeline(
    config=OCRConfig()
)
```

Avoid large positional constructors such as:

```python
OCRPipeline(
    True,
    False,
    True,
    "paddle",
    "trocr",
    "azure"
)
```

Prefer named configuration.

---

# 9. Internal Module Architecture

When functionality is introduced, use these responsibilities.

## preprocessing/

Responsible only for preparing input.

Examples:

```text
resize
deskew
denoise
contrast enhancement
rotation correction
thresholding
cropping
```

Potential implementation:

```text
preprocessing/
├── __init__.py
└── image.py
```

Do not put OCR logic inside preprocessing.

---

# 10. detection/

Responsible for finding document regions and layout.

Examples:

```text
text blocks
tables
images
headers
footers
paragraphs
forms
```

Potential:

```text
detection/
├── __init__.py
└── layout.py
```

PaddleOCR/PP-Structure can later be integrated here.

---

# 11. classification/

Responsible for determining the type of region.

Possible classifications:

```text
printed
handwritten
mixed
non_text
unknown
```

Do not make handwriting detection depend only on OCR confidence.

OCR confidence is not equivalent to handwriting classification.

The classifier should eventually be replaceable.

---

# 12. OCR Engines

Use an abstraction for OCR engines.

Example:

```python
from abc import ABC, abstractmethod


class OCREngine(ABC):

    @abstractmethod
    def recognize(self, image):
        pass
```

Then implementations:

```text
ocr/
├── __init__.py
├── base.py
├── paddle.py
└── handwriting.py
```

Potential engines:

```text
PaddleOCR
TrOCR
other handwriting OCR engines
cloud OCR providers
```

The pipeline should not be tightly coupled to one OCR provider.

---

# 13. OCR Router

The pipeline should eventually route regions according to classification.

Conceptually:

```text
Region
   ↓
Classifier
   ↓
┌──────────────┬───────────────┐
│              │               │
printed     handwritten       mixed
│              │               │
PaddleOCR    HWR OCR        both engines
```

Implement routing separately from OCR engine implementations.

This allows OCR engines to be changed independently.

---

# 14. OCR Result Models

Never return only a plain string from the internal OCR pipeline.

Preserve metadata.

Example:

```python
class OCRRegion(BaseModel):
    text: str
    confidence: float
    bbox: list[int]
    region_type: str
    handwriting: bool
```

The bounding box is important.

For example:

```json
{
    "text": "Aniket Gautam",
    "confidence": 0.94,
    "bbox": [120, 230, 650, 275],
    "region_type": "text",
    "handwriting": true
}
```

Do not discard:

* confidence
* coordinates
* page number
* region type
* OCR engine
* raw text

These values are useful for debugging and downstream document understanding.

---

# 15. Layout Processing

Layout processing should reconstruct relationships between OCR regions.

Examples:

```text
Name: Aniket Gautam
```

should retain the relationship:

```text
Name → Aniket Gautam
```

rather than only:

```text
Name
Aniket Gautam
```

For tables, preserve spatial information.

Example:

```text
Item       Qty       Price
Laptop      2        100000
Mouse       5          1500
```

The layout layer is responsible for reconstructing this structure.

Use PaddleOCR PP-Structure or other layout models where appropriate.

Do not make the LLM responsible for all spatial reconstruction.

---

# 16. LLM Extraction

LLM functionality belongs under:

```text
extraction/
```

The LLM should NOT be the OCR engine.

Its responsibility is semantic interpretation.

Example:

```text
OCR:

Invoice No: INV-1234
Date: 11/09/2026
Customer: Aniket Gautam
Total: NPR 201500
```

LLM:

```json
{
    "invoice_number": "INV-1234",
    "date": "2026-09-11",
    "customer": "Aniket Gautam",
    "total": 201500,
    "currency": "NPR"
}
```

The LLM should transform recognized content into the requested business schema.

---

# 17. Schema-Driven Extraction

Prefer schema-driven extraction.

Example:

```python
class Invoice(BaseModel):
    invoice_number: str | None = None
    date: str | None = None
    customer: str | None = None
    total: float | None = None
    currency: str | None = None
```

The LLM should receive the target schema and return structured data.

Missing information should generally be represented as:

```json
null
```

rather than invented values.

The extraction layer must distinguish between:

```text
OCR fact
```

and:

```text
LLM inference
```

Avoid silently hallucinating missing document information.

---

# 18. Validation

Use Pydantic for application-level validation.

Example:

```python
result = Invoice.model_validate(llm_result)
```

Invalid results must not silently pass through the pipeline.

Validation errors should be represented using package-specific exceptions or result statuses.

---

# 19. Error Handling

Create:

```text
src/vector_ocr/exceptions.py
```

Example:

```python
class OCRException(Exception):
    """Base exception for OCR package."""


class OCRProcessingError(OCRException):
    """OCR processing failed."""


class OCRConfigurationError(OCRException):
    """Invalid OCR configuration."""


class OCRExtractionError(OCRException):
    """LLM/document extraction failed."""
```

Do not expose raw third-party exceptions unnecessarily to consumers.

Wrap them where appropriate.

---

# 20. Dependency Management

Keep dependencies in `pyproject.toml`.

Do not require users to manually install:

```bash
pip install opencv
pip install paddleocr
pip install pydantic
```

if those are mandatory runtime dependencies.

However, optional functionality should be represented as optional dependencies where practical.

For example:

```toml
[project.optional-dependencies]

llm = [
    "litellm>=..."
]

dev = [
    "pytest>=...",
    "ruff>=...",
]
```

Then users can install:

```bash
pip install "vector-ocr[llm]"
```

Do not make heavy optional dependencies mandatory unless the core package genuinely requires them.

---

# 21. Development Installation

During package development use:

```bash
pip install -e .
```

This is an editable installation.

After installation:

```python
from vector_ocr import OCRPipeline
```

must work from another Python project using the same environment.

Explain the difference between:

```bash
pip install .
```

and:

```bash
pip install -e .
```

`-e` allows changes to source code to be immediately reflected without rebuilding/reinstalling the package.

---

# 22. Testing

Use pytest.

Structure:

```text
tests/
├── test_pipeline.py
├── test_preprocessing.py
├── test_ocr.py
└── test_schemas.py
```

Initial test:

```python
from vector_ocr import OCRPipeline


def test_pipeline():
    pipeline = OCRPipeline()

    result = pipeline.process("test.png")

    assert result is not None
```

As real OCR is introduced, separate:

```text
unit tests
integration tests
model tests
```

Do not make every unit test depend on large OCR models.

Mock expensive external/model components where appropriate.

---

# 23. Build the Package

The package must be buildable using:

```bash
python -m build
```

This should produce:

```text
dist/
├── vector_ocr-0.1.0-py3-none-any.whl
└── vector_ocr-0.1.0.tar.gz
```

The generated `dist/` directory should normally be ignored by Git.

---

# 24. Installation Test

Always test the built wheel separately from editable installation.

Example:

```bash
python -m venv /tmp/test-vector-ocr
source /tmp/test-vector-ocr/bin/activate

pip install dist/vector_ocr-0.1.0-py3-none-any.whl
```

Then:

```bash
python -c "from vector_ocr import OCRPipeline; print(OCRPipeline)"
```

This catches packaging errors that editable installations can hide.

---

# 25. CLI

A CLI can eventually be added.

Example:

```bash
vector-ocr document.png
```

or:

```bash
vector-ocr process document.png --json
```

But CLI functionality should call the same core package.

Never duplicate OCR logic inside the CLI.

Architecture:

```text
CLI
 ↓
OCRPipeline
 ↓
Core implementation
```

---

# 26. FastAPI Adapter

The core package must remain framework-independent.

Create a separate API project when needed:

```text
vector-ocr-api/
├── pyproject.toml
└── app/
    ├── main.py
    └── routes/
        └── ocr.py
```

The API project depends on:

```text
vector-ocr
```

The API should simply adapt HTTP requests to the package.

Example:

```text
POST /v1/ocr
```

```text
multipart/form-data
file=document.pdf
```

Then:

```text
FastAPI
   ↓
OCRPipeline
   ↓
PipelineResult
   ↓
JSON response
```

Do not put FastAPI-specific code inside the core OCR implementation.

---

# 27. PHP/Laravel Integration

Laravel should consume the OCR system through HTTP.

Architecture:

```text
Laravel
   ↓ HTTP
vector-ocr-api
   ↓
vector-ocr package
   ↓
OCR models
```

Laravel must not need PaddleOCR, OpenCV, TrOCR, etc.

This allows the Python OCR environment to have its own:

* dependencies
* GPU/CPU configuration
* model cache
* process management
* scaling strategy

---

# 28. Heavy ML Dependencies

Be careful with dependencies such as:

```text
PaddleOCR
PaddlePaddle
PyTorch
Transformers
OpenCV
```

These may have platform-specific requirements.

Do not blindly add every ML dependency to the base package.

First verify:

```text
Linux
Python version
CPU/GPU
architecture
CUDA requirements
```

For the first implementation, prioritize CPU compatibility unless GPU acceleration is explicitly required.

Document model/runtime requirements clearly.

---

# 29. Model Loading

Do not initialize expensive models for every document.

Bad:

```python
def process(image):
    ocr = PaddleOCR(...)
    return ocr.predict(image)
```

Better:

```python
class OCRPipeline:

    def __init__(self):
        self.ocr = PaddleOCREngine()

    def process(self, image):
        return self.ocr.recognize(image)
```

Models should normally be loaded once and reused.

For service deployment, account for process/thread behavior and memory usage.

---

# 30. Avoid Global State Unless Intentional

Do not create uncontrolled global model instances.

If model caching is necessary, make it explicit and documented.

The package should remain predictable when used:

```text
multiple times
multiple requests
multiple workers
```

---

# 31. Logging

Use Python's standard:

```python
import logging
```

Do not use `print()` for package-level operational logging.

Example:

```python
logger = logging.getLogger(__name__)
```

Consumers should be able to configure logging themselves.

The package should not forcibly configure the application's global logging system.

---

# 32. Environment Variables

API keys and provider credentials must never be hardcoded.

Examples:

```text
OCR_LLM_API_KEY
OCR_LLM_MODEL
OCR_MODEL_CACHE
```

Configuration should be injectable.

The core package should not assume a particular deployment environment.

---

# 33. Documentation

Maintain a `README.md` with:

```text
Installation
Quick Start
Configuration
Supported OCR engines
Handwriting support
LLM extraction
Schema usage
API usage
Development
Testing
Building
```

The README should always contain a minimal example:

```python
from vector_ocr import OCRPipeline

pipeline = OCRPipeline()

result = pipeline.process("document.png")

print(result)
```

---

# 34. Development Teaching Rules

When teaching the developer, do not dump the entire architecture at once.

Teach incrementally:

## Step 1

Explain:

```text
Python package
pyproject.toml
src layout
__init__.py
```

## Step 2

Build:

```text
OCRPipeline
```

without OCR.

## Step 3

Explain:

```text
pip install -e .
```

## Step 4

Create a simple internal module.

## Step 5

Introduce Pydantic models.

## Step 6

Add OpenCV.

## Step 7

Add PaddleOCR.

## Step 8

Add handwriting OCR.

## Step 9

Add layout processing.

## Step 10

Add LLM extraction.

## Step 11

Add schema validation.

## Step 12

Add FastAPI adapter.

Do not introduce advanced architecture before the basic package mechanism is understood.

---

# 35. Current Initial Goal

The first milestone is NOT:

```text
Complete OCR system
```

The first milestone is:

```text
A correctly packaged Python project that can be installed and imported from another Python project.
```

The agent should initially produce:

```text
vector-ocr/
├── pyproject.toml
├── README.md
├── .gitignore
│
├── src/
│   └── vector_ocr/
│       ├── __init__.py
│       └── pipeline.py
│
└── tests/
    └── test_pipeline.py
```

And the following must work:

```bash
pip install -e .
```

Then:

```python
from vector_ocr import OCRPipeline

pipeline = OCRPipeline()

result = pipeline.process("document.png")
```

Only after this works should OCR dependencies and pipeline components be introduced.

---

# 36. Design Principles

Always follow these principles:

1. **Core package must be framework-independent.**
2. **Keep public APIs small and stable.**
3. **Hide implementation details behind abstractions.**
4. **Use Pydantic for structured data.**
5. **Preserve OCR metadata and provenance.**
6. **Do not use LLMs as a replacement for OCR.**
7. **Do not use OCR confidence as handwriting classification.**
8. **Keep OCR engines replaceable.**
9. **Do not initialize expensive models per request/document.**
10. **Do not hardcode credentials.**
11. **Keep optional dependencies optional where practical.**
12. **Test the actual built wheel.**
13. **Prefer incremental implementation over premature abstraction.**
14. **Keep FastAPI/Laravel integration outside the core package.**
15. **The package should be usable directly from Python and indirectly from PHP through an API.**

---

# 37. Expected Long-Term API

The package should eventually support an interface similar to:

```python
from vector_ocr import OCRPipeline, OCRConfig

config = OCRConfig(
    enable_handwriting=True,
    enable_layout=True,
    enable_llm=True,
)

pipeline = OCRPipeline(config=config)

result = pipeline.process(
    "invoice.pdf"
)
```

Potential result:

```json
{
  "document": {
    "type": "invoice"
  },
  "pages": [
    {
      "page": 1,
      "regions": []
    }
  ],
  "extraction": {
    "invoice_number": "INV-1234",
    "customer": "Aniket Gautam",
    "total": 201500
  }
}
```

The exact result schema can evolve, but the public interface should remain intentionally simple.

---

# 38. Agent Behavior

When modifying or configuring the project:

* Inspect the existing project before creating files.
* Do not overwrite existing configuration without checking it.
* Explain why a package structure is being introduced.
* Prefer small, reversible changes.
* Run tests after structural changes.
* Verify imports after installation.
* Verify `pyproject.toml` syntax.
* Verify the package can be built.
* Do not add OCR/ML dependencies until the package foundation works.
* Do not introduce FastAPI until the core Python package works.
* Do not couple the package to Laravel.
* Keep the core package usable without any web framework.

The agent should prioritize **understanding and maintainability over rapidly generating a large amount of code**.

