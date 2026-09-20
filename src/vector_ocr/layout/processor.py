"""Layout processor for reading order reconstruction and key-value pair association."""

import logging
from typing import Any

from vector_ocr.schemas.region import OCRRegion
from vector_ocr.schemas.result import PageResult

logger = logging.getLogger(__name__)


class LayoutProcessor:
    def __init__(self, y_tolerance: int = 10, x_gap_threshold: int = 40) -> None:
        self.y_tolerance = y_tolerance
        self.x_gap_threshold = x_gap_threshold

    def process_page(
        self,
        regions: list[OCRRegion],
        page_number: int = 1,
        image_size: tuple[int, int] = (0, 0),
    ) -> PageResult:
        width, height = image_size
        valid_regions = [r for r in regions if r.text and r.text.strip()]
        sorted_regions = self.sort_reading_order(valid_regions)
        full_text = self.assemble_text(sorted_regions)
        key_values = self.extract_key_values(sorted_regions)
        tables = self.extract_tables(sorted_regions)

        return PageResult(
            page_number=page_number,
            width=width,
            height=height,
            regions=sorted_regions,
            text=full_text,
            tables=tables,
            key_values=key_values,
        )

    def sort_reading_order(self, regions: list[OCRRegion]) -> list[OCRRegion]:
        if not regions:
            return []

        def sort_key(r: OCRRegion) -> tuple[int, int]:
            bbox = r.bbox if r.bbox else [0, 0, 0, 0]
            y_band = (bbox[1] // self.y_tolerance) * self.y_tolerance
            return (y_band, bbox[0])

        return sorted(regions, key=sort_key)

    def assemble_text(self, regions: list[OCRRegion]) -> str:
        if not regions:
            return ""

        lines: list[list[str]] = []
        current_line: list[str] = []
        last_y = None

        for r in regions:
            bbox = r.bbox if r.bbox else [0, 0, 0, 0]
            y_mid = (bbox[1] + bbox[3]) // 2

            if last_y is None or abs(y_mid - last_y) <= self.y_tolerance:
                current_line.append(r.text.strip())
                last_y = y_mid
            else:
                if current_line:
                    lines.append(current_line)
                current_line = [r.text.strip()]
                last_y = y_mid

        if current_line:
            lines.append(current_line)

        return "\n".join(" ".join(line) for line in lines)

    def extract_key_values(self, regions: list[OCRRegion]) -> dict[str, str]:
        kv_pairs: dict[str, str] = {}

        for i, r in enumerate(regions):
            text = r.text.strip()
            if ":" in text:
                parts = text.split(":", 1)
                k, v = parts[0].strip(), parts[1].strip()
                if k:
                    if v:
                        kv_pairs[k] = v
                    elif i + 1 < len(regions):
                        next_r = regions[i + 1]
                        if abs(r.bbox[1] - next_r.bbox[1]) <= self.y_tolerance:
                            kv_pairs[k] = next_r.text.strip()

        return kv_pairs

    def extract_tables(self, regions: list[OCRRegion]) -> list[dict[str, Any]]:
        table_regions = [r for r in regions if r.region_type.value == "table"]
        tables = []
        for t in table_regions:
            tables.append({
                "bbox": t.bbox,
                "text": t.text,
                "metadata": t.metadata,
            })
        return tables
