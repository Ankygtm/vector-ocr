# Vector OCR

Reusable, framework-independent OCR and document processing pipeline in Python.

---

## 🚀 Overview

`vector-ocr` provides a modern, modular pipeline for extracting text, spatial layout, key-value pairs, and schema-validated structured data from scanned documents, images, and PDFs.

### Pipeline Architecture

```text
Document (Image / PDF)
   ↓
Image Preprocessing (Deskew, Denoise, Enhance, Resize)
   ↓
Layout & Region Detection (Text blocks, Tables, Headers, Footers)
   ↓
Region Classification (Printed vs Handwritten vs Mixed vs Non-text)
   ↓
OCR Routing & Recognition (PaddleOCR / TrOCR / Handwriting / Pluggable Engines)
   ↓
Layout Reconstruction (Reading order, Spatial grouping, Key-Value pairs, Tables)
   ↓
Schema-Driven Extraction (Pydantic schemas & LLM semantic extraction)
   ↓
Validation & Structured Result Output (OCRResult / JSON)
```

---

## 📦 Installation

### Core Installation
```bash
pip install vector-ocr
```

### With Optional Extensions
```bash
# Computer Vision enhancements (OpenCV, NumPy)
pip install "vector-ocr[cv]"

# PaddleOCR integration
pip install "vector-ocr[paddle]"

# LLM Extraction integration (LiteLLM)
pip install "vector-ocr[llm]"

# Development dependencies (pytest, ruff, build)
pip install "vector-ocr[dev]"

# All dependencies
pip install "vector-ocr[all]"
```

---

## 💡 Quick Start

```python
from vector_ocr import OCRPipeline, OCRConfig

# 1. Initialize pipeline
pipeline = OCRPipeline()

# 2. Process an image or PDF
result = pipeline.process("document.png")

# 3. Access full text, spatial regions, and metadata
print(result.full_text)

# Access individual pages & regions
for page in result.pages:
    print(f"Page {page.page_number} ({page.width}x{page.height}):")
    for region in page.regions:
        print(f"  [{region.confidence:.2f}] {region.bbox} ({region.region_type}): {region.text}")
```

---

## 📋 Schema-Driven Extraction

Extract structured data directly into Pydantic models or dynamic field schemas:

### Option A: Custom Pydantic Model
```python
from pydantic import BaseModel, Field
from vector_ocr import OCRPipeline

class MedicalPrescription(BaseModel):
    doctor_name: str | None = Field(default=None, description="Doctor name")
    patient_name: str | None = Field(default=None, description="Patient name")
    diagnosis: str | None = Field(default=None, description="Primary diagnosis")
    medicines: list[str] = Field(default_factory=list, description="Prescribed medicines")

pipeline = OCRPipeline()
result = pipeline.process("prescription.png", schema=MedicalPrescription)
print(result.extraction)
```

### Option B: Dynamic Field Lists or Dicts
```python
# Pass field names directly on the fly
result = pipeline.process("invoice.png", schema=["invoice_number", "total_amount", "vendor_name"])

# Or with field descriptions
result = pipeline.process("contract.pdf", schema={
    "party_a": "First contracting party",
    "party_b": "Second contracting party",
    "effective_date": "Effective date of agreement",
})
```

---

## ⚙️ Configuration

`OCRConfig` provides fine-grained control over all pipeline stages:

```python
from vector_ocr import OCRPipeline, OCRConfig
from vector_ocr.config import LLMConfig, PreprocessingConfig

config = OCRConfig(
    enable_preprocessing=True,
    enable_layout=True,
    enable_classification=True,
    enable_handwriting=True,
    enable_llm=True,
    languages=["en"],
    confidence_threshold=0.6,
    preprocessing=PreprocessingConfig(
        deskew=True,
        denoise=True,
        contrast_enhancement=True,
        max_dimension=4096,
    ),
    llm=LLMConfig(
        # OpenAI, AWS Bedrock, Anthropic, Ollama, Gemini, etc.
        model="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        aws_region_name="us-east-1",
        temperature=0.0,
    ),
)

pipeline = OCRPipeline(config=config)
```

---

## 🖥️ Command Line Interface (CLI)

```bash
# 1. Basic text extraction to terminal
vector-ocr document.png

# 2. Output full structured JSON (boxes, reading order, key-values)
vector-ocr document.png --json

# 3. Extract using built-in presets ('invoice', 'receipt', 'id')
vector-ocr invoice.png --schema invoice --model gpt-4o-mini --json

# 4. Extract using on-the-fly custom fields
vector-ocr prescription.png --schema "doctor, patient, diagnosis, dosage" --model gpt-4o-mini

# 5. Extract using AWS Bedrock & a JSON schema file
vector-ocr contract.pdf --schema schema.json --model "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0"

# 6. Save results to a file
vector-ocr document.png -o result.json --json
```
```

---

## 🧪 Testing & Development

### Local Editable Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Run Test Suite
```bash
pytest
```

### Build Package
```bash
python -m build
```

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
