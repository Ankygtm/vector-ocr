"""Image and document preprocessing module."""

import io
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from vector_ocr.config import PreprocessingConfig
from vector_ocr.exceptions import OCRProcessingError

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Handles loading, deskewing, enhancement, and normalization of document images."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def load_image(self, source: str | Path | bytes | io.BytesIO | Image.Image | Any) -> Image.Image:
        """Load an image from various source types into a standard PIL Image."""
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
                # Handle numpy array if cv2 or numpy is passed
                img = Image.fromarray(source)
            else:
                raise OCRProcessingError(f"Unsupported image source type: {type(source)}")

            # Standardize EXIF orientation and color mode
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
        """Apply all configured preprocessing steps to the input image."""
        img = image.copy()

        # Step 1: Resize if exceeding max dimensions
        if self.config.max_dimension:
            img = self.resize_if_needed(img, max_dimension=self.config.max_dimension)

        # Step 2: Deskew / Rotation correction
        if self.config.deskew:
            img = self.deskew(img)

        # Step 3: Denoise
        if self.config.denoise:
            img = self.denoise(img)

        # Step 4: Contrast Enhancement
        if self.config.contrast_enhancement:
            img = self.enhance_contrast(img)

        return img

    def resize_if_needed(self, image: Image.Image, max_dimension: int = 4096) -> Image.Image:
        """Resize image down proportionally if either dimension exceeds max_dimension."""
        width, height = image.size
        if width <= max_dimension and height <= max_dimension:
            return image

        scaling_factor = min(max_dimension / width, max_dimension / height)
        new_size = (int(width * scaling_factor), int(height * scaling_factor))
        logger.debug(f"Resizing image from {image.size} to {new_size}")
        return image.resize(new_size, Image.Resampling.LANCZOS)

    def deskew(self, image: Image.Image) -> Image.Image:
        """Deskew the image using projection profile or OpenCV minAreaRect if available."""
        try:
            # Check if OpenCV and numpy are available for fast deskew
            import cv2
            import numpy as np

            # Convert to grayscale array
            np_img = np.array(image.convert("L"))
            # Invert colors: text becomes white, background black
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

            # Only rotate if the skew is subtle (between 0.5 and 45 degrees)
            if abs(angle) > 0.5 and abs(angle) < 45.0:
                logger.debug(f"Deskewing image by {angle:.2f} degrees")
                return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            return image
        except ImportError:
            # Fallback when OpenCV is not installed
            return image
        except Exception as e:
            logger.warning(f"Deskewing encountered error, skipping: {e}")
            return image

    def denoise(self, image: Image.Image) -> Image.Image:
        """Apply subtle smoothing/denoising filter."""
        try:
            # Use PIL MedianFilter for salt-and-pepper noise reduction
            return image.filter(ImageFilter.MedianFilter(size=3))
        except Exception as e:
            logger.warning(f"Denoising encountered error, skipping: {e}")
            return image

    def enhance_contrast(self, image: Image.Image, factor: float = 1.3) -> Image.Image:
        """Enhance contrast for better text binarization and OCR clarity."""
        try:
            enhancer = ImageEnhance.Contrast(image)
            return enhancer.enhance(factor)
        except Exception as e:
            logger.warning(f"Contrast enhancement encountered error, skipping: {e}")
            return image

    def crop_region(self, image: Image.Image, bbox: list[int]) -> Image.Image:
        """Crop a specific bounding box [x_min, y_min, x_max, y_max] from the image."""
        x_min, y_min, x_max, y_max = bbox
        width, height = image.size
        # Clamp to image boundaries
        x_min = max(0, min(x_min, width - 1))
        y_min = max(0, min(y_min, height - 1))
        x_max = max(x_min + 1, min(x_max, width))
        y_max = max(y_min + 1, min(y_max, height))
        return image.crop((x_min, y_min, x_max, y_max))
