"""Region content classifier (Printed vs Handwritten vs Mixed vs Non-text)."""

import logging
import os

from PIL import Image
from handwriting_classifier import HandwritingClassifier

from vector_ocr.schemas.region import ContentType, OCRRegion

logger = logging.getLogger(__name__)


class RegionClassifier:

    def __init__(self) -> None:
        # self.model_path = model_path
        self._model = HandwritingClassifier()

    def classify(self, image: Image.Image, region: OCRRegion | None = None) -> ContentType:
        return self._predict_with_model(image)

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
                os.makedirs("crops", exist_ok=True)
                crop_img.save(f"crops/crop{x_min}_{y_min}_{x_max}_{y_max}.png", "PNG")
                content_type = self.classify(crop_img, region)
                region.content_type = content_type
                region.handwriting = content_type in (ContentType.HANDWRITTEN, ContentType.MIXED)
        except Exception as e:
            logger.warning(f"Failed to classify region bbox: {e}")
        return region

    def _predict_with_model(self, image: Image.Image) -> ContentType:
        """Hook for pluggable custom deep learning classifier."""
        prediction = self._model.predict(image, return_details=True)
        return ContentType.HANDWRITTEN if prediction['label'] == 'handwritten' else ContentType.PRINTED
