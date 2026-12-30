"""Quickstart example demonstrating basic OCR pipeline usage."""

from PIL import Image, ImageDraw

from vector_ocr import OCRConfig, OCRPipeline


def create_sample_image() -> Image.Image:
    img = Image.new("RGB", (1200, 500), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 60), "Invoice Number: INV-2026-001", fill="black", font_size=36)
    draw.text((40, 160), "Customer: Aniket Gautam", fill="black", font_size=36)
    draw.text((40, 260), "Total: NPR 201,500.00", fill="black", font_size=36)
    return img


def main() -> None:
    config = OCRConfig(
        languages=["en"],
        enable_preprocessing=True,
        enable_layout=True,
    )

    pipeline = OCRPipeline(config=config)
    image = create_sample_image()

    result = pipeline.process(image)

    print("--- Extracted Text ---")
    print(result.full_text)

    print("\n--- Key Values ---")
    for page in result.pages:
        for k, v in page.key_values.items():
            print(f"  {k} -> {v}")

    print("\n--- JSON Result ---")
    print(result.to_dict())


if __name__ == "__main__":
    main()
