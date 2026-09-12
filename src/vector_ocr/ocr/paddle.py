"""PaddleOCR Engine integration for printed text detection and recognition."""

import logging
from typing import Any

from PIL import Image

from vector_ocr.exceptions import OCRModelError
from vector_ocr.ocr.base import OCREngine
from vector_ocr.schemas.region import ContentType, OCRRegion, RegionType

logger = logging.getLogger(__name__)


class PaddleOCREngine(OCREngine):
    """PaddleOCR-backed text recognition engine.

    Follows architecture rule: Model instances are loaded once per engine instance
    and reused across documents.
    """

    def __init__(
            self,
            lang: str = "en",
            use_gpu: bool = False,
            use_angle_cls: bool = True,
            **paddle_kwargs: Any,
    ) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self.use_angle_cls = use_angle_cls
        self.paddle_kwargs = paddle_kwargs
        self._engine: Any | None = None

    @property
    def name(self) -> str:
        return "paddleocr"

    def _get_engine(self) -> Any:
        """Lazy load PaddleOCR engine once."""
        if self._engine is None:
            import os

            # Disable PIR executor and oneDNN to avoid runtime incompatibility in newer Paddle versions
            os.environ.setdefault("FLAGS_enable_pir_api", "0")
            os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")

            try:
                import paddle

                if hasattr(paddle, "set_flags"):
                    try:
                        paddle.set_flags(
                            {"FLAGS_enable_pir_api": 0, "FLAGS_enable_pir_in_executor": 0}
                        )
                    except Exception:
                        pass
            except Exception:
                pass

            try:
                from paddleocr import PaddleOCR  # type: ignore

                logger.info(f"Initializing PaddleOCR (lang={self.lang}, use_gpu={self.use_gpu})...")
                init_kwargs = {
                    "use_angle_cls": self.use_angle_cls,
                    "lang": self.lang,
                    # "use_gpu": self.use_gpu,
                    "enable_mkldnn": False,
                    **self.paddle_kwargs,
                }
                self._engine = PaddleOCR(**init_kwargs)
            except ImportError as e:
                raise OCRModelError(
                    "PaddleOCR is not installed. Install it via `pip install 'vector-ocr[paddle]'` "
                    "or `pip install paddlepaddle paddleocr`."
                ) from e
            except Exception as e:
                raise OCRModelError(f"Failed to initialize PaddleOCR engine: {e}") from e
        return self._engine

    def recognize(
            self,
            image: Image.Image,
            regions: list[OCRRegion] | None = None,
    ) -> list[OCRRegion]:
        """Recognize text in the image using PaddleOCR."""
        import numpy as np

        engine = self._get_engine()
        img_np = np.array(image.convert("RGB"))

        try:
            results = engine.ocr(img_np)
        except Exception as e:
            logger.error(f"PaddleOCR recognition failed: {e}")
            raise OCRModelError(f"PaddleOCR processing failed: {e}") from e

        ocr_regions: list[OCRRegion] = []
        if not results:
            return ocr_regions

        page_result = results[0] if isinstance(results, list) and len(results) > 0 else results
        if page_result is None:
            return ocr_regions

        # Format 1: PaddleOCR 3.x / PaddleX dict output format
        # Structure: {'rec_texts': [...], 'rec_scores': [...], 'rec_polys': [...], 'rec_boxes': [...], 'dt_polys': [...]}
        if isinstance(page_result, dict) and ("rec_texts" in page_result or "dt_polys" in page_result):
            texts = page_result.get("rec_texts") or []
            scores = page_result.get("rec_scores") or [1.0] * len(texts)
            polys = page_result.get("rec_polys") or page_result.get("dt_polys") or []
            boxes = page_result.get("rec_boxes")

            for i, text in enumerate(texts):
                if not text or not str(text).strip():
                    continue

                conf = float(scores[i]) if i < len(scores) else 1.0
                bbox = [0, 0, image.width, image.height]
                polygon = []

                if i < len(polys) and polys[i] is not None:
                    poly_item = polys[i]
                    try:
                        p_list = poly_item.tolist() if hasattr(poly_item, "tolist") else list(poly_item)
                        x_coords = [int(p[0]) for p in p_list]
                        y_coords = [int(p[1]) for p in p_list]
                        bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
                        polygon = [[int(p[0]), int(p[1])] for p in p_list]
                    except Exception:
                        pass
                elif boxes is not None and i < len(boxes):
                    box_item = boxes[i]
                    try:
                        b_list = box_item.tolist() if hasattr(box_item, "tolist") else list(box_item)
                        if len(b_list) == 4:
                            bbox = [int(b_list[0]), int(b_list[1]), int(b_list[2]), int(b_list[3])]
                            polygon = [
                                [bbox[0], bbox[1]],
                                [bbox[2], bbox[1]],
                                [bbox[2], bbox[3]],
                                [bbox[0], bbox[3]],
                            ]
                    except Exception:
                        pass

                ocr_regions.append(
                    OCRRegion(
                        text=str(text),
                        confidence=conf,
                        bbox=bbox,
                        polygon=polygon if polygon else None,
                        region_type=RegionType.TEXT,
                        content_type=ContentType.PRINTED,
                        handwriting=False,
                        page_number=1,
                        engine=self.name,
                    )
                )

            return ocr_regions

        # Format 2: PaddleOCR 2.x list of lines format
        # Structure: [ [polygon, (text, score)], ... ]
        if isinstance(page_result, list):
            for item in page_result:
                if not item:
                    continue

                box = None
                text = ""
                confidence = 1.0

                if isinstance(item, dict):
                    text = str(item.get("transcription") or item.get("text") or "")
                    confidence = float(item.get("confidence") or item.get("score") or 1.0)
                    box = item.get("points") or item.get("bbox") or item.get("box")
                elif isinstance(item, (list, tuple)):
                    if len(item) == 0:
                        continue
                    if len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], (int, float)):
                        text = item[0]
                        confidence = float(item[1])
                    else:
                        box = item[0]
                        if len(item) > 1:
                            second = item[1]
                            if isinstance(second, (list, tuple)):
                                if len(second) >= 1 and second[0] is not None:
                                    text = str(second[0])
                                if len(second) >= 2 and isinstance(second[1], (int, float)):
                                    confidence = float(second[1])
                            elif isinstance(second, str):
                                text = second
                                if len(item) > 2 and isinstance(item[2], (int, float)):
                                    confidence = float(item[2])

                if not text or not str(text).strip():
                    continue

                bbox = [0, 0, image.width, image.height]
                polygon = []
                if box is not None:
                    try:
                        b_list = box.tolist() if hasattr(box, "tolist") else list(box)
                        if len(b_list) >= 2 and isinstance(b_list[0], (list, tuple)):
                            x_coords = [int(p[0]) for p in b_list]
                            y_coords = [int(p[1]) for p in b_list]
                            bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
                            polygon = [[int(p[0]), int(p[1])] for p in b_list]
                        elif len(b_list) == 4:
                            bbox = [int(b_list[0]), int(b_list[1]), int(b_list[2]), int(b_list[3])]
                            polygon = [
                                [bbox[0], bbox[1]],
                                [bbox[2], bbox[1]],
                                [bbox[2], bbox[3]],
                                [bbox[0], bbox[3]],
                            ]
                    except Exception:
                        pass

                ocr_regions.append(
                    OCRRegion(
                        text=str(text),
                        confidence=float(confidence),
                        bbox=bbox,
                        polygon=polygon if polygon else None,
                        region_type=RegionType.TEXT,
                        content_type=ContentType.PRINTED,
                        handwriting=False,
                        page_number=1,
                        engine=self.name,
                    )
                )

        return ocr_regions
