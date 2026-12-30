"""Layout and region detection module."""

import logging

import cv2
import numpy as np
from PIL import Image

from vector_ocr.schemas.region import OCRRegion, RegionType

logger = logging.getLogger(__name__)


class LayoutDetector:
    def __init__(self, use_structure_model: bool = False) -> None:
        self.use_structure_model = use_structure_model

    def open_cv_detect_region(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
        merged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            merged, connectivity=8
        )

        regions = []
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if area < 100 or w < 20 or h < 5:
                continue
            regions.append((x, y, w, h))

        return regions

    def detect_regions(self, image: Image.Image) -> list[OCRRegion]:
        image_array = np.array(image.convert("RGB"))
        regions = self.open_cv_detect_region(image_array)

        if not regions:
            return [
                OCRRegion(
                    text="",
                    confidence=1.0,
                    bbox=[0, 0, image.width, image.height],
                    region_type=RegionType.TEXT,
                    page_number=1,
                )
            ]

        ocr_regions = []
        for x, y, w, h in regions:
            ocr_regions.append(
                OCRRegion(
                    text="",
                    confidence=1.0,
                    bbox=[x, y, x + w, y + h],
                    region_type=RegionType.TEXT,
                    page_number=1,
                    metadata={"source": "layout_detector", "width": w, "height": h},
                )
            )
        return ocr_regions
