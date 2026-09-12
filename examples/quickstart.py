"""Quickstart example demonstrating basic OCR pipeline usage."""

from PIL import Image, ImageDraw

from vector_ocr import OCRConfig, OCRPipeline


def create_sample_image() -> Image.Image:
    """Create a sample synthetic image for demonstration."""
    img = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 30), "Invoice Number: INV-2026-001", fill="black")
    draw.text((20, 80), "Customer: Aniket Gautam", fill="black")
    draw.text((20, 130), "Total: NPR 201,500.00", fill="black")
    return img


def main():
    # 1. Initialize configuration
    config = OCRConfig(
        languages=["en"],
        enable_preprocessing=True,
        enable_layout=True,
    )

    # 2. Create OCR pipeline
    pipeline = OCRPipeline(config=config)

    # 3. Create or load image
    image = create_sample_image()

    # 4. Run pipeline
    print("Processing document...")
    result = pipeline.process(image)

    # 5. Access results
    print("\n--- Extracted Text ---")
    print(result.full_text)

    print("\n--- Key Values ---")
    for page in result.pages:
        for k, v in page.key_values.items():
            print(f"  {k} -> {v}")

    print("\n--- JSON Result ---")
    print(result.to_dict())


if __name__ == "__main__":
    main()
