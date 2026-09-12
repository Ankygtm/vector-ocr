"""OCR Router for dispatching regions to appropriate OCR engines based on classification."""

import logging

from PIL import Image

from vector_ocr.ocr.base import OCREngine
from vector_ocr.schemas.region import ContentType, OCRRegion

logger = logging.getLogger(__name__)


class OCRRouter:
    """Routes classified regions to specialized OCR engines (printed vs handwritten vs mixed)."""

    def __init__(
        self,
        printed_engine: OCREngine,
        handwriting_engine: OCREngine | None = None,
    ) -> None:
        self.printed_engine = printed_engine
        self.handwriting_engine = handwriting_engine or printed_engine

    def route_and_recognize(
        self,
        full_image: Image.Image,
        regions: list[OCRRegion],
    ) -> list[OCRRegion]:
        """Recognize and refine regions using the appropriate specialized engine."""
        recognized_regions: list[OCRRegion] = []

        # If regions is just a single full-page default block, let the printed engine run over full image
        if len(regions) == 1 and regions[0].bbox == [0, 0, full_image.width, full_image.height] and not regions[0].text:
            return self.printed_engine.recognize(full_image)

        for region in regions:
            # Crop region image from full image if bbox is valid
            x_min, y_min, x_max, y_max = region.bbox
            if x_max > x_min and y_max > y_min:
                crop = full_image.crop((x_min, y_min, x_max, y_max))
            else:
                crop = full_image

            if region.content_type == ContentType.HANDWRITTEN:
                logger.debug(f"Routing region {region.bbox} to Handwriting engine")
                sub_results = self.handwriting_engine.recognize(crop)
            elif region.content_type == ContentType.MIXED:
                logger.debug(f"Routing mixed region {region.bbox} to printed & handwriting engines")
                printed_results = self.printed_engine.recognize(crop)
                hw_results = self.handwriting_engine.recognize(crop)
                # Fuse / combine highest confidence
                sub_results = printed_results + hw_results
            else:
                # Default to printed OCR engine
                logger.debug(f"Routing region {region.bbox} to Printed engine")
                sub_results = self.printed_engine.recognize(crop)

            # Adjust relative crop coordinates back to full image coordinate space
            for sub_r in sub_results:
                if sub_r.bbox and sub_r.bbox != [0, 0, crop.width, crop.height]:
                    sub_r.bbox = [
                        sub_r.bbox[0] + x_min,
                        sub_r.bbox[1] + y_min,
                        sub_r.bbox[2] + x_min,
                        sub_r.bbox[3] + y_min,
                    ]
                else:
                    sub_r.bbox = region.bbox

                if not sub_r.region_type or sub_r.region_type.value == "unknown":
                    sub_r.region_type = region.region_type

                recognized_regions.append(sub_r)

        return recognized_regions
