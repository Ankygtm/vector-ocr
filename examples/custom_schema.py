"""Example demonstrating schema-driven extraction with Pydantic."""


from PIL import Image
from pydantic import BaseModel, Field

from vector_ocr import OCRConfig, OCRPipeline
from vector_ocr.ocr import MockOCREngine


# 1. Define custom business schema
class MedicalPrescription(BaseModel):
    doctor_name: str | None = Field(default=None, description="Doctor name")
    patient_name: str | None = Field(default=None, description="Patient name")
    diagnosis: str | None = Field(default=None, description="Primary diagnosis")
    medication: str | None = Field(default=None, description="Prescribed medication")
    dosage: str | None = Field(default=None, description="Prescribed dosage")


def main():
    # 2. Configure OCR pipeline
    config = OCRConfig(
        enable_preprocessing=True,
        enable_layout=True,
    )

    # For illustration, provide text output
    sample_text = (
        "doctor_name: Dr. Smith\n"
        "patient_name: Jane Doe\n"
        "diagnosis: Acute Bronchitis\n"
        "medication: Amoxicillin\n"
        "dosage: 500mg twice daily\n"
    )
    mock_engine = MockOCREngine(default_text=sample_text)
    pipeline = OCRPipeline(config=config, ocr_engine=mock_engine)

    # 3. Process image with schema validation
    dummy_img = Image.new("RGB", (400, 300), color="white")
    result = pipeline.process(dummy_img, schema=MedicalPrescription)

    print("--- Extracted Structured Schema ---")
    print(result.extraction)


if __name__ == "__main__":
    main()
