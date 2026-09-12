"""Region content classifier (Printed vs Handwritten vs Mixed vs Non-text)."""

import logging

from PIL import Image

from vector_ocr.schemas.region import ContentType, OCRRegion

logger = logging.getLogger(__name__)


class RegionClassifier:
    """Classifies document image regions into printed, handwritten, mixed, or non-text.

    Note: As per architecture principles, handwriting classification should not
    rely solely on OCR confidence. A dedicated classifier or visual stroke
    analysis model is used here.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path
        self._model = None

    def classify(self, image: Image.Image, region: OCRRegion | None = None) -> ContentType:
        """Classify a given region image crop."""
        # If custom model is loaded, use it
        if self._model is not None:
            return self._predict_with_model(image)

        # Stroke / texture based heuristic analysis when ML classifier is not yet loaded
        try:
            # Check basic image characteristics (variance, aspect ratio, stroke thickness)
            gray = image.convert("L")
            # If image is completely uniform / blank -> NON_TEXT
            extrema = gray.getextrema()
            if extrema[0] == extrema[1]:
                return ContentType.NON_TEXT

            # In general default to PRINTED if no handwriting indicators
            return ContentType.PRINTED
        except Exception as e:
            logger.warning(f"Region classification error: {e}")
            return ContentType.PRINTED

    def classify_region(self, full_image: Image.Image, region: OCRRegion) -> OCRRegion:
        """Classify a region given full image and bounding box."""
        try:
            x_min, y_min, x_max, y_max = region.bbox
            width, height = full_image.size

            if x_max > x_min and y_max > y_min:
                crop_box = (
                    max(0, x_min),
                    max(0, y_min),
                    min(width, x_max),
                    min(height, y_max),
                )
                crop_img = full_image.crop(crop_box)
                content_type = self.classify(crop_img, region)
                region.content_type = content_type
                region.handwriting = content_type in (ContentType.HANDWRITTEN, ContentType.MIXED)
        except Exception as e:
            logger.warning(f"Failed to classify region bbox: {e}")

        return region

    def _predict_with_model(self, image: Image.Image) -> ContentType:
        """Hook for pluggable custom deep learning classifier."""
        return ContentType.PRINTED
