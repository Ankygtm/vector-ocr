"""Image and document preprocessing module."""

import io
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from vector_ocr.config import PreprocessingConfig
from vector_ocr.exceptions import OCRProcessingError

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def load_image(
        self, source: str | Path | bytes | io.BytesIO | Image.Image | Any
    ) -> Image.Image:
        try:
            if isinstance(source, Image.Image):
                img = source.copy()
            elif isinstance(source, (str, Path)):
                path = Path(source)
                if not path.exists():
                    raise OCRProcessingError(f"Image file does not exist: {path}")
                img = Image.open(path)
            elif isinstance(source, bytes):
                img = Image.open(io.BytesIO(source))
            elif isinstance(source, io.BytesIO):
                img = Image.open(source)
            elif hasattr(source, "__array__"):
                img = Image.fromarray(source)
            else:
                raise OCRProcessingError(f"Unsupported image source type: {type(source)}")

            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            return img
        except Exception as e:
            if isinstance(e, OCRProcessingError):
                raise
            logger.error(f"Failed to load image: {e}")
            raise OCRProcessingError(f"Failed to load image: {e}") from e

    def process(self, image: Image.Image) -> Image.Image:
        img = image.copy()

        if self.config.crop_text:
            img = self.crop_text_region(img, padding=20)

        if self.config.max_dimension:
            img = self.resize_if_needed(img, max_dimension=self.config.max_dimension)

        if self.config.deskew:
            img = self.deskew(img)

        if self.config.denoise:
            img = self.denoise(img)

        if self.config.normalize_illumination:
            img = self.normalize_illumination(img)

        # if self.config.binarize:
        #     img = self.binarize(img)
        # elif self.config.contrast_enhancement:
        #     img = self.enhance_contrast(img)

        return img

    def crop_text_region(self, image: Image.Image, padding: int = 20) -> Image.Image:
        try:
            image_np = np.array(image.convert("RGB"))
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            img_h, img_w = gray.shape
            total_area = img_w * img_h

            binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)[1]
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
            dilated = cv2.dilate(binary, kernel, iterations=2)

            contours, hierarchy = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if not contours or hierarchy is None:
                return image

            def get_hierarchy_level(idx: int) -> int:
                level = 0
                p = hierarchy[0][idx][3]
                while p != -1:
                    level += 1
                    p = hierarchy[0][p][3]
                return level

            boxes = []
            for i, contour in enumerate(contours):
                if get_hierarchy_level(i) % 2 != 0:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                box_area = w * h
                contour_area = cv2.contourArea(contour)

                if box_area < 100 or contour_area < 30:
                    continue

                touches_left = x <= 2
                touches_top = y <= 2
                touches_right = (x + w) >= (img_w - 2)
                touches_bottom = (y + h) >= (img_h - 2)
                border_touches = sum([touches_left, touches_top, touches_right, touches_bottom])

                is_border = (
                    box_area >= 0.6 * total_area
                    or contour_area >= 0.4 * total_area
                    or (border_touches >= 3 and box_area >= 0.3 * total_area)
                )

                if is_border:
                    continue

                boxes.append((x, y, w, h))

            if not boxes:
                return image

            x1 = max(0, min(x for x, y, w, h in boxes) - padding)
            y1 = max(0, min(y for x, y, w, h in boxes) - padding)
            x2 = min(image.width, max(x + w for x, y, w, h in boxes) + padding)
            y2 = min(image.height, max(y + h for x, y, w, h in boxes) + padding)

            return image.crop((x1, y1, x2, y2))
        except Exception as e:
            logger.warning(f"Text region cropping encountered error, skipping: {e}")
            return image

    def resize_if_needed(self, image: Image.Image, max_dimension: int = 4096) -> Image.Image:
        width, height = image.size
        if width <= max_dimension and height <= max_dimension:
            return image

        scaling_factor = min(max_dimension / width, max_dimension / height)
        new_size = (int(width * scaling_factor), int(height * scaling_factor))
        return image.resize(new_size, Image.Resampling.LANCZOS)

    def deskew(self, image: Image.Image) -> Image.Image:
        try:
            np_img = np.array(image.convert("L"))
            thresh = cv2.threshold(np_img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            coords = np.column_stack(np.where(thresh > 0))
            if len(coords) < 100:
                return image

            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            elif angle > 45:
                angle = 90 - angle
            else:
                angle = -angle

            if abs(angle) > 0.5 and abs(angle) < 45.0:
                return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            return image
        except Exception as e:
            logger.warning(f"Deskewing encountered error, skipping: {e}")
            return image

    def denoise(self, image: Image.Image) -> Image.Image:
        try:
            return image.filter(ImageFilter.MedianFilter(size=3))
        except Exception as e:
            logger.warning(f"Denoising encountered error, skipping: {e}")
            return image

    def enhance_contrast(self, image: Image.Image, factor: float = 1.3) -> Image.Image:
        try:
            enhancer = ImageEnhance.Contrast(image)
            return enhancer.enhance(factor)
        except Exception as e:
            logger.warning(f"Contrast enhancement encountered error, skipping: {e}")
            return image

    def crop_region(self, image: Image.Image, bbox: list[int]) -> Image.Image:
        x_min, y_min, x_max, y_max = bbox
        width, height = image.size
        x_min = max(0, min(x_min, width - 1))
        y_min = max(0, min(y_min, height - 1))
        x_max = max(x_min + 1, min(x_max, width))
        y_max = max(y_min + 1, min(y_max, height))
        return image.crop((x_min, y_min, x_max, y_max))

    def normalize_illumination(self, image: Image.Image) -> Image.Image:
        try:
            np_img = np.array(image.convert("L"))
            dilated_bg = cv2.dilate(np_img, np.ones((7, 7), np.uint8))
            bg = cv2.medianBlur(dilated_bg, 21)
            diff = 255 - cv2.absdiff(np_img, bg)
            norm = cv2.normalize(
                diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1
            )
            return Image.fromarray(norm).convert("RGB")
        except Exception as e:
            logger.warning(f"Illumination normalization encountered error, skipping: {e}")
            return image

    def binarize(self, image: Image.Image, remove_speckles: bool = True) -> Image.Image:
        try:
            np_img = np.array(image.convert("L"))
            _, binary = cv2.threshold(np_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            if remove_speckles:
                inv = cv2.bitwise_not(binary)
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
                cleaned_inv = np.zeros_like(inv)
                for i in range(1, num_labels):
                    area = stats[i, cv2.CC_STAT_AREA]
                    if area >= 6:
                        cleaned_inv[labels == i] = 255
                binary = cv2.bitwise_not(cleaned_inv)

            return Image.fromarray(binary).convert("RGB")
        except Exception as e:
            logger.warning(f"Binarization encountered error, skipping: {e}")
            return image
