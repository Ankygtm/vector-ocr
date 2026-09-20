"""Example demonstrating schema-driven extraction with Pydantic."""

from PIL import Image
from pydantic import BaseModel, Field

from vector_ocr import OCRConfig, OCRPipeline
from vector_ocr.ocr.base import OCREngine
from vector_ocr.schemas import OCRRegion


class CustomExampleEngine(OCREngine):
    @property
    def name(self) -> str:
        return "example_engine"

    def recognize(self, image: Image.Image, regions: list[OCRRegion] | None = None) -> list[OCRRegion]:
        text = (
            "doctor_name: Dr. Smith\n"
            "patient_name: Jane Doe\n"
            "diagnosis: Acute Bronchitis\n"
            "medication: Amoxicillin\n"
            "dosage: 500mg twice daily\n"
        )
        return [OCRRegion(text=text, bbox=[0, 0, image.width, image.height], engine=self.name)]


class MedicalPrescription(BaseModel):
    doctor_name: str | None = Field(default=None, description="Doctor name")
    patient_name: str | None = Field(default=None, description="Patient name")
    diagnosis: str | None = Field(default=None, description="Primary diagnosis")
    medication: str | None = Field(default=None, description="Prescribed medication")
    dosage: str | None = Field(default=None, description="Prescribed dosage")


def main():
    config = OCRConfig(
        enable_preprocessing=True,
        enable_layout=True,
    )

    pipeline = OCRPipeline(config=config, ocr_engine=CustomExampleEngine())
    dummy_img = Image.new("RGB", (400, 300), color="white")
    result = pipeline.process(dummy_img, schema=MedicalPrescription)

    print("--- Extracted Structured Schema ---")
    print(result.extraction)


if __name__ == "__main__":
    main()
