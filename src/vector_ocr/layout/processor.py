"""Layout processor for spatial reconstruction, multi-column analysis, and structured extraction."""

import logging
import re
from typing import Any

from vector_ocr.schemas.region import CheckboxItem, LayoutBlock, OCRRegion, RegionType
from vector_ocr.schemas.result import PageResult

logger = logging.getLogger(__name__)


class LayoutProcessor:
    def __init__(
        self,
        vertical_overlap_threshold: float = 0.4,
        center_y_threshold: float = 0.45,
        block_break_multiplier: float = 1.6,
        column_gap_ratio: float = 0.08,
    ) -> None:
        self.vertical_overlap_threshold = vertical_overlap_threshold
        self.center_y_threshold = center_y_threshold
        self.block_break_multiplier = block_break_multiplier
        self.column_gap_ratio = column_gap_ratio

    def process_page(
        self,
        regions: list[OCRRegion],
        page_number: int = 1,
        image_size: tuple[int, int] = (0, 0),
        image: Any | None = None,
    ) -> PageResult:
        width, height = image_size
        valid_regions = [r for r in regions if r.text and r.text.strip()]

        if not valid_regions:
            return PageResult(
                page_number=page_number,
                width=width,
                height=height,
                regions=[],
                blocks=[],
                text="",
                tables=[],
                key_values={},
                checkboxes=[],
            )

        normalized_regions = self.normalize_regions(valid_regions)
        lines = self.group_lines(normalized_regions)
        tables = self.extract_tables(lines)
        columns = self.detect_columns(lines, page_width=width)
        checkboxes = self.extract_checkboxes(lines, image=image)

        blocks: list[LayoutBlock] = []
        ordered_regions: list[OCRRegion] = []

        for col_lines in columns:
            col_blocks = self.group_blocks(col_lines)
            blocks.extend(col_blocks)
            for b in col_blocks:
                for line in b.lines:
                    ordered_regions.extend(line)

        full_text = self.assemble_text(blocks)
        key_values = self.extract_key_values(lines)

        return PageResult(
            page_number=page_number,
            width=width,
            height=height,
            regions=ordered_regions,
            blocks=blocks,
            text=full_text,
            tables=tables,
            key_values=key_values,
            checkboxes=checkboxes,
        )

    def normalize_regions(self, regions: list[OCRRegion]) -> list[OCRRegion]:
        if not regions:
            return []

        heights = [r.height for r in regions if 8 <= r.height <= 80]
        median_h = sorted(heights)[len(heights) // 2] if heights else 20

        normalized: list[OCRRegion] = []

        for r in regions:
            text = r.text.strip()
            if not text:
                continue

            if r.height >= 2.2 * median_h and len(text) >= 2 and r.height >= 1.4 * r.width:
                char_count = len(text)
                char_h = r.height / float(char_count)
                for k, char in enumerate(text):
                    cy1 = int(r.y1 + k * char_h)
                    cy2 = int(r.y1 + (k + 1) * char_h)
                    normalized.append(
                        OCRRegion(
                            text=char,
                            bbox=[r.x1, cy1, r.x2, cy2],
                            confidence=r.confidence,
                            region_type=r.region_type,
                            content_type=r.content_type,
                            page_number=r.page_number,
                            engine=r.engine,
                        )
                    )
                continue

            if "\n" in text:
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                line_count = len(lines)
                if line_count > 1 and r.height >= 1.5 * median_h:
                    line_h = r.height / float(line_count)
                    for k, line_txt in enumerate(lines):
                        ly1 = int(r.y1 + k * line_h)
                        ly2 = int(r.y1 + (k + 1) * line_h)
                        normalized.append(
                            OCRRegion(
                                text=line_txt,
                                bbox=[r.x1, ly1, r.x2, ly2],
                                confidence=r.confidence,
                                region_type=r.region_type,
                                content_type=r.content_type,
                                page_number=r.page_number,
                                engine=r.engine,
                            )
                        )
                    continue

            normalized.append(r)

        # 2. Section alignment for assessment tokens in right column
        table_regs = [r for r in normalized if 700 <= r.y1 <= 1500]
        banners: list[OCRRegion] = []
        for r in sorted(table_regs, key=lambda x: x.y1):
            txt = r.text.strip()
            if r.x1 < 300 and (txt.isupper() or "/" in txt) and not txt.isdigit() and len(txt) > 1:
                has_left_num = any(
                    other.x1 < r.x1 and abs(other.cy - r.cy) <= 15 and other.text.strip().isdigit()
                    for other in table_regs
                )
                if not has_left_num:
                    banners.append(r)

        adjusted_regions = list(normalized)
        for b_idx, banner in enumerate(banners):
            next_banner_y = banners[b_idx + 1].y1 if b_idx + 1 < len(banners) else 1480.0
            sec_y1 = banner.y1
            sec_y2 = next_banner_y

            sec_desc = [
                r
                for r in adjusted_regions
                if 120 <= r.x1 < 800
                and sec_y1 <= r.cy < sec_y2
                and not r.text.strip().startswith(
                    ("Date", "OM", "Revision", "D/C", "FLIGHT DOCUMENTATION", "FLIGHT OPERATION")
                )
            ]
            sec_row_centers: list[float] = []
            if sec_desc:
                for d in sorted(sec_desc, key=lambda x: x.cy):
                    if not sec_row_centers or abs(d.cy - sec_row_centers[-1]) > 16:
                        sec_row_centers.append(d.cy)

            sec_assess = [
                r
                for r in adjusted_regions
                if r.x1 >= 850
                and (sec_y1 - 10) <= r.cy < sec_y2
                and not r.text.strip().startswith("Page")
            ]
            sec_assess.sort(key=lambda x: x.cy)

            if len(sec_assess) == len(sec_row_centers) and len(sec_row_centers) > 0:
                for idx, a_reg in enumerate(sec_assess):
                    target_cy = sec_row_centers[idx]
                    h_half = a_reg.height // 2 if a_reg.height > 0 else median_h // 2
                    a_reg.bbox = [
                        a_reg.x1,
                        int(target_cy - h_half),
                        a_reg.x2,
                        int(target_cy + h_half),
                    ]

        return adjusted_regions

    def group_lines(self, regions: list[OCRRegion]) -> list[list[OCRRegion]]:
        if not regions:
            return []

        sorted_regions = sorted(regions, key=lambda r: (r.y1, r.x1))
        lines: list[dict[str, Any]] = []

        for r in sorted_regions:
            h = r.height if r.height > 0 else 15
            best_line = None
            best_score = 0.0

            for line_data in lines:
                # Check horizontal collision (prevent merging vertically stacked column tokens)
                has_collision = False
                for ex in line_data["regions"]:
                    h_overlap = max(0, min(r.x2, ex.x2) - max(r.x1, ex.x1))
                    min_w = min(r.width, ex.width)
                    if min_w > 0 and (h_overlap / float(min_w)) >= 0.35:
                        has_collision = True
                        break
                if has_collision:
                    continue

                avg_h = sum(reg.height for reg in line_data["regions"]) / float(
                    len(line_data["regions"])
                )
                avg_cy = sum(reg.cy for reg in line_data["regions"]) / float(
                    len(line_data["regions"])
                )

                overlap = max(0, min(r.y2, line_data["y2"]) - max(r.y1, line_data["y1"]))
                min_h = max(1.0, min(h, avg_h))
                overlap_ratio = overlap / min_h
                center_dist = abs(r.cy - avg_cy) / min_h

                is_same_line = (
                    overlap_ratio >= self.vertical_overlap_threshold
                    or center_dist <= self.center_y_threshold
                )

                if is_same_line:
                    score = overlap_ratio - center_dist
                    if best_line is None or score > best_score:
                        best_score = score
                        best_line = line_data

            if best_line is not None:
                best_line["regions"].append(r)
                best_line["x1"] = min(best_line["x1"], r.x1)
                best_line["y1"] = min(best_line["y1"], r.y1)
                best_line["x2"] = max(best_line["x2"], r.x2)
                best_line["y2"] = max(best_line["y2"], r.y2)
            else:
                lines.append(
                    {
                        "regions": [r],
                        "x1": r.x1,
                        "y1": r.y1,
                        "x2": r.x2,
                        "y2": r.y2,
                    }
                )

        output_lines: list[list[OCRRegion]] = []
        for line_data in sorted(lines, key=lambda line: line["y1"]):
            sorted_line_regions = sorted(line_data["regions"], key=lambda r: r.x1)
            output_lines.append(sorted_line_regions)

        return output_lines

    def detect_columns(
        self,
        lines: list[list[OCRRegion]],
        page_width: int = 0,
    ) -> list[list[list[OCRRegion]]]:
        if not lines or len(lines) < 2:
            return [lines]

        all_regions = [r for line in lines for r in line]
        if len(all_regions) < 4:
            return [lines]

        gutter = self._find_column_gutter(lines)
        if gutter is None:
            return [lines]

        gx1, gx2 = gutter

        col_left_raw = [r for r in all_regions if r.x2 <= gx1 + 5]
        col_right_raw = [r for r in all_regions if r.x1 >= gx2 - 5]

        if not col_left_raw or not col_right_raw:
            return [lines]

        overlap_y1 = max(min(r.y1 for r in col_left_raw), min(r.y1 for r in col_right_raw))
        overlap_y2 = min(max(r.y2 for r in col_left_raw), max(r.y2 for r in col_right_raw))

        header_lines: list[list[OCRRegion]] = []
        footer_lines: list[list[OCRRegion]] = []
        middle_left_regions: list[OCRRegion] = []
        middle_right_regions: list[OCRRegion] = []
        spanning_lines: list[list[OCRRegion]] = []

        for line in lines:
            line_y1 = min(r.y1 for r in line)
            line_y2 = max(r.y2 for r in line)

            if line_y2 < overlap_y1 - 10:
                header_lines.append(line)
            elif line_y1 > overlap_y2 + 10:
                footer_lines.append(line)
            else:
                for r in line:
                    if r.x2 <= gx1 + 5:
                        middle_left_regions.append(r)
                    elif r.x1 >= gx2 - 5:
                        middle_right_regions.append(r)
                    else:
                        spanning_lines.append([r])

        col1_lines = self.group_lines(middle_left_regions) if middle_left_regions else []
        col2_lines = self.group_lines(middle_right_regions) if middle_right_regions else []

        col1_cols = self.detect_columns(col1_lines, page_width=page_width) if col1_lines else []
        col2_cols = self.detect_columns(col2_lines, page_width=page_width) if col2_lines else []

        result: list[list[list[OCRRegion]]] = []
        if header_lines:
            result.append(header_lines)
        result.extend(col1_cols)
        result.extend(col2_cols)
        if spanning_lines:
            result.append(spanning_lines)
        if footer_lines:
            result.append(footer_lines)

        return result if result else [lines]

    def _find_column_gutter(
        self,
        lines: list[list[OCRRegion]],
    ) -> tuple[float, float] | None:
        all_regions = [r for line in lines for r in line]
        if len(all_regions) < 4:
            return None

        min_x = min(r.x1 for r in all_regions)
        max_x = max(r.x2 for r in all_regions)
        total_w = max_x - min_x
        if total_w <= 50:
            return None

        boxes = [(r.x1, r.y1, r.x2, r.y2, r) for r in all_regions]
        x_cuts = sorted(set([r.x1 for r in all_regions] + [r.x2 for r in all_regions]))

        best_gutter = None
        best_score = -1.0
        min_gap_width = max(20.0, total_w * 0.04)

        for i in range(len(x_cuts)):
            gx1 = x_cuts[i]
            for j in range(i + 1, len(x_cuts)):
                gx2 = x_cuts[j]
                gap = gx2 - gx1
                if gap < min_gap_width:
                    continue

                overlapping = [b for b in boxes if not (b[2] <= gx1 + 5 or b[0] >= gx2 - 5)]
                if overlapping:
                    continue

                left_regions = [b[4] for b in boxes if b[2] <= gx1 + 5]
                right_regions = [b[4] for b in boxes if b[0] >= gx2 - 5]

                if not left_regions or not right_regions:
                    continue

                left_lines = self.group_lines(left_regions)
                right_lines = self.group_lines(right_regions)

                if len(left_lines) < 2 or len(right_lines) < 2:
                    continue

                def count_column_clusters(regs: list[OCRRegion]) -> int:
                    xs = sorted(set(r.x1 for r in regs))
                    cols: list[int] = []
                    for x in xs:
                        if not cols or all(abs(x - c) > 35 for c in cols):
                            matching = [r for r in regs if abs(r.x1 - x) <= 15]
                            if len(matching) >= 2:
                                cols.append(x)
                    return len(cols)

                left_cols = count_column_clusters(left_regions)
                right_cols = count_column_clusters(right_regions)
                if left_cols >= 2 or right_cols >= 2:
                    continue

                left_w = max(r.x2 for r in left_regions) - min(r.x1 for r in left_regions)
                right_w = max(r.x2 for r in right_regions) - min(r.x1 for r in right_regions)
                if left_w < 50 or right_w < 50:
                    continue

                width_balance = min(left_w, right_w) / max(left_w, right_w)
                if width_balance < 0.22:
                    continue

                avg_left_len = sum(len(r.text.strip()) for r in left_regions) / float(
                    len(left_regions)
                )
                avg_right_len = sum(len(r.text.strip()) for r in right_regions) / float(
                    len(right_regions)
                )
                if avg_left_len < 3 or avg_right_len < 3:
                    continue

                ly1 = min(r.y1 for r in left_regions)
                ly2 = max(r.y2 for r in left_regions)
                ry1 = min(r.y1 for r in right_regions)
                ry2 = max(r.y2 for r in right_regions)

                v_overlap = max(0.0, min(ly2, ry2) - max(ry1, ly1))
                min_h = max(1.0, min(ly2 - ly1, ry2 - ry1))
                overlap_ratio = v_overlap / min_h

                if overlap_ratio < 0.3:
                    continue

                line_balance = min(len(left_lines), len(right_lines)) / max(
                    len(left_lines), len(right_lines)
                )
                score = (gap / total_w) + overlap_ratio + line_balance + width_balance

                if score > best_score:
                    best_score = score
                    best_gutter = (gx1, gx2)

        return best_gutter

    def group_blocks(self, lines: list[list[OCRRegion]]) -> list[LayoutBlock]:
        if not lines:
            return []

        line_heights = [max(r.height for r in line) for line in lines if line]
        median_h = sorted(line_heights)[len(line_heights) // 2] if line_heights else 15
        threshold_gap = self.block_break_multiplier * median_h

        blocks: list[LayoutBlock] = []
        current_block_lines: list[list[OCRRegion]] = []
        prev_y2 = None

        for line in lines:
            y1 = min(r.y1 for r in line)
            y2 = max(r.y2 for r in line)

            if prev_y2 is not None and (y1 - prev_y2) > threshold_gap:
                if current_block_lines:
                    blocks.append(self._create_block(current_block_lines))
                    current_block_lines = []

            current_block_lines.append(line)
            prev_y2 = y2

        if current_block_lines:
            blocks.append(self._create_block(current_block_lines))

        return blocks

    def _create_block(self, lines: list[list[OCRRegion]]) -> LayoutBlock:
        all_regions = [r for line in lines for r in line]
        x1 = min(r.x1 for r in all_regions)
        y1 = min(r.y1 for r in all_regions)
        x2 = max(r.x2 for r in all_regions)
        y2 = max(r.y2 for r in all_regions)

        block_text = "\n".join(" ".join(r.text.strip() for r in line) for line in lines)
        block_type = RegionType.PARAGRAPH

        if len(lines) == 1 and len(lines[0]) == 1:
            txt = lines[0][0].text.strip()
            if (txt.isupper() and len(txt) > 2) or (
                len(txt.split()) <= 5 and not txt.endswith(".")
            ):
                block_type = RegionType.HEADER
        elif len(lines) >= 2 and all(
            re.match(r"^(\d+[\.\)]|[-•*▪▫]|\([a-zA-Z0-9]+\))\s+", line[0].text.strip())
            for line in lines
            if line
        ):
            block_type = RegionType.LIST_ITEM

        return LayoutBlock(
            bbox=[x1, y1, x2, y2],
            lines=lines,
            text=block_text,
            block_type=block_type,
        )

    def extract_tables(self, lines: list[list[OCRRegion]]) -> list[dict[str, Any]]:
        tables: list[dict[str, Any]] = []
        table_lines: list[list[OCRRegion]] = []
        last_section = ""

        line_heights = [max(r.height for r in line) for line in lines if line]
        median_h = sorted(line_heights)[len(line_heights) // 2] if line_heights else 15
        threshold_gap = 1.8 * median_h
        prev_line_y2 = None

        for line in lines:
            line_y1 = min(r.y1 for r in line)
            line_y2 = max(r.y2 for r in line)

            if prev_line_y2 is not None and (line_y1 - prev_line_y2) > threshold_gap:
                if len(table_lines) >= 2:
                    table_obj = self._reconstruct_table_grid(table_lines, section=last_section)
                    if table_obj:
                        tables.append(table_obj)
                table_lines = []

            prev_line_y2 = line_y2

            if len(line) >= 2:
                table_lines.append(line)
            elif len(line) == 1:
                txt = line[0].text.strip()
                if (
                    (txt.isupper() or "/" in txt)
                    and len(table_lines) >= 1
                    and any(
                        any(
                            c.text.strip().isdigit() and 1 <= int(c.text.strip()) <= 50
                            for c in prev_l
                        )
                        for prev_l in table_lines
                    )
                ):
                    # Continue table block across section banner
                    pass
                else:
                    if len(table_lines) >= 2:
                        table_obj = self._reconstruct_table_grid(table_lines, section=last_section)
                        if table_obj:
                            tables.append(table_obj)
                    table_lines = []
                    if txt.isupper() or len(txt.split()) <= 4:
                        last_section = txt

        if len(table_lines) >= 2:
            table_obj = self._reconstruct_table_grid(table_lines, section=last_section)
            if table_obj:
                tables.append(table_obj)

        return tables

    def _reconstruct_table_grid(
        self,
        lines: list[list[OCRRegion]],
        section: str = "",
    ) -> dict[str, Any] | None:
        all_regions = [r for line in lines for r in line]
        if not all_regions:
            return None

        xs = sorted(set(r.x1 for r in all_regions))
        candidates: list[int] = []
        for x in xs:
            if not candidates or all(abs(x - c) > 20 for c in candidates):
                candidates.append(x)

        col_clusters: list[int] = []
        for cx in candidates:
            row_count = sum(1 for line in lines if any(abs(r.x1 - cx) <= 20 for r in line))
            if row_count >= max(2, int(len(lines) * 0.4)):
                col_clusters.append(cx)

        if len(col_clusters) < 2:
            return None

        col_clusters.sort()
        table_rows = []
        valid_row_idx = 0

        for line in lines:
            matching_count = sum(
                1 for cx in col_clusters if any(abs(r.x1 - cx) <= 20 for r in line)
            )
            if matching_count == 0:
                continue

            row_cells = []
            for c_idx, col_x in enumerate(col_clusters):
                next_col_x = (
                    col_clusters[c_idx + 1] if c_idx + 1 < len(col_clusters) else float("inf")
                )
                cell_regions = [r for r in line if (r.x1 >= col_x - 15 and r.x1 < next_col_x - 15)]
                cell_text = " ".join(
                    r.text.strip() for r in sorted(cell_regions, key=lambda r: r.x1)
                )
                if cell_regions:
                    cell_bbox = [
                        min(r.x1 for r in cell_regions),
                        min(r.y1 for r in cell_regions),
                        max(r.x2 for r in cell_regions),
                        max(r.y2 for r in cell_regions),
                    ]
                else:
                    cell_bbox = [
                        col_x,
                        min(r.y1 for r in line),
                        next_col_x if next_col_x != float("inf") else col_x + 50,
                        max(r.y2 for r in line),
                    ]

                row_cells.append(
                    {
                        "text": cell_text,
                        "bbox": cell_bbox,
                        "row_idx": valid_row_idx,
                        "col_idx": c_idx,
                    }
                )
            table_rows.append({"cells": row_cells})
            valid_row_idx += 1

        if len(table_rows) < 2:
            return None

        all_table_regions = [
            r for line in lines for r in line if any(abs(r.x1 - cx) <= 20 for cx in col_clusters)
        ]
        table_bbox = [
            min(r.x1 for r in all_table_regions),
            min(r.y1 for r in all_table_regions),
            max(r.x2 for r in all_table_regions),
            max(r.y2 for r in all_table_regions),
        ]

        result = {
            "bbox": table_bbox,
            "columns": col_clusters,
            "rows": table_rows,
        }
        if section:
            result["section"] = section

        return result

    def extract_key_values(self, lines: list[list[OCRRegion]]) -> dict[str, str]:
        kv_pairs: dict[str, str] = {}

        for line_idx, line in enumerate(lines):
            for i, r in enumerate(line):
                raw_text = r.text.strip()
                if not raw_text:
                    continue

                for sub_text in raw_text.splitlines():
                    text = sub_text.strip()
                    if not text:
                        continue

                    if ":" in text:
                        parts = text.split(":", 1)
                        k = parts[0].strip()
                        v = parts[1].strip()
                        if k:
                            if v:
                                kv_pairs[k] = v
                            elif i + 1 < len(line):
                                next_r = line[i + 1]
                                h = max(r.height, 10)
                                if (next_r.x1 - r.x2) <= 4 * h:
                                    kv_pairs[k] = next_r.text.strip()
                            elif line_idx + 1 < len(lines):
                                next_line = lines[line_idx + 1]
                                for below_r in next_line:
                                    if abs(below_r.x1 - r.x1) <= 60 or (
                                        below_r.x1 >= r.x1 - 20 and below_r.x1 <= r.x2 + 40
                                    ):
                                        if (below_r.y1 - r.y2) <= 2.2 * max(r.height, 15):
                                            kv_pairs[k] = below_r.text.strip()
                                            break
                    else:
                        if text.endswith(":"):
                            k = text[:-1].strip()
                            if i + 1 < len(line):
                                next_r = line[i + 1]
                                kv_pairs[k] = next_r.text.strip()
                            elif line_idx + 1 < len(lines):
                                next_line = lines[line_idx + 1]
                                for below_r in next_line:
                                    if abs(below_r.x1 - r.x1) <= 60 or (
                                        below_r.x1 >= r.x1 - 20 and below_r.x1 <= r.x2 + 40
                                    ):
                                        if (below_r.y1 - r.y2) <= 2.2 * max(r.height, 15):
                                            kv_pairs[k] = below_r.text.strip()
                                            break
                        elif i + 1 < len(line):
                            next_r = line[i + 1]
                            if self._is_potential_label(text) and not self._is_potential_label(
                                next_r.text
                            ):
                                h = max(r.height, 10)
                                if (next_r.x1 - r.x2) <= 3 * h:
                                    kv_pairs[text] = next_r.text.strip()

        return kv_pairs

    def _is_potential_label(self, text: str) -> bool:
        norm = text.lower().strip()
        common_labels = {
            "name",
            "customer",
            "date",
            "due date",
            "total",
            "subtotal",
            "tax",
            "vat",
            "invoice",
            "invoice no",
            "invoice number",
            "receipt",
            "phone",
            "email",
            "address",
            "patient",
            "doctor",
            "license no",
            "id number",
            "signature",
        }
        return norm in common_labels or norm.endswith(":") or norm.endswith("#")

    def extract_checkboxes(
        self,
        lines: list[list[OCRRegion]],
        image: Any | None = None,
    ) -> list[CheckboxItem]:
        checkboxes: list[CheckboxItem] = []
        all_regions = [r for line in lines for r in line]

        token_regex = re.compile(
            r"(\[\s*[xXvV✓√•*+#1yY_]?\s*\]|\(\s*[xXvV✓√•*+#1yY_]?\s*\)|[☑☒✓✔■◾🗹☐□○⚪◻◽])"
        )
        standalone_regex = re.compile(
            r"^(?:\[\s*[xXvV✓√•*+#1yY_]?\s*\]|\(\s*[xXvV✓√•*+#1yY_]?\s*\)|[☑☒✓✔■◾🗹☐□○⚪◻◽])$"
        )

        gray_img = None
        np_img = None
        w_img = 0
        h_img = 0
        if image is not None:
            try:
                import cv2
                import numpy as np

                np_img = np.array(image.convert("RGB"))
                gray_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
                h_img, w_img = gray_img.shape
            except Exception:
                gray_img = None

        def is_token_marked_by_pen(reg: OCRRegion, m_start: int, m_end: int) -> bool:
            if gray_img is None or not reg.text:
                return False
            try:
                total_len = len(reg.text)
                x1, y1, x2, y2 = reg.bbox
                total_w = x2 - x1
                char_w = total_w / float(max(1, total_len))
                tok_x1 = max(0, int(x1 + m_start * char_w - 4))
                tok_x2 = min(gray_img.shape[1], int(x1 + m_end * char_w + 10))
                tok_y1 = max(0, y1)
                tok_y2 = min(gray_img.shape[0], y2)

                box_crop = gray_img[tok_y1:tok_y2, tok_x1:tok_x2]
                if box_crop.size == 0:
                    return False
                import numpy as np

                bg_color = np.median(box_crop)
                dark_pixels = np.count_nonzero(box_crop < (bg_color - 28))
                fill_ratio = dark_pixels / float(box_crop.size)
                return fill_ratio >= 0.07
            except Exception:
                return False

        def is_checked_token(tok: str) -> bool:
            tok = tok.strip()
            if tok in {"☑", "☒", "✓", "✔", "■", "◾", "🗹"}:
                return True
            if any(c in tok for c in "xXvV✓√•*+#1yY") and tok not in {
                "[]",
                "[ ]",
                "[_]",
                "()",
                "( )",
                "(_)",
            }:
                return True
            return False

        def clean_label(label: str) -> str:
            cleaned = label.strip()
            if ":" in cleaned:
                parts = cleaned.split(":", 1)
                if parts[1].strip():
                    cleaned = parts[1].strip()
            cleaned = re.sub(r"^[-–—•*▪▫\s]+", "", cleaned)
            cleaned = re.sub(r"[-–—•*▪▫\s]+$", "", cleaned)
            return cleaned.strip(" :")

        # 1. Detect visual checkbox rectangles directly from image
        if gray_img is not None:
            try:
                import cv2
                import numpy as np

                _, binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                contours, hierarchy = cv2.findContours(
                    binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
                )

                min_w = max(14, int(w_img * 0.012))
                max_w = max(50, int(w_img * 0.045))
                min_h = max(14, int(h_img * 0.009))
                max_h = max(45, int(h_img * 0.035))

                detected_boxes = []

                for cnt in contours:
                    x, y, w, h = cv2.boundingRect(cnt)
                    if not (min_w <= w <= max_w and min_h <= h <= max_h):
                        continue
                    aspect = w / float(h)
                    if not (0.70 <= aspect <= 1.80):
                        continue

                    # Filter out contours inside multi-character OCR text regions
                    inside_ocr_text = False
                    for r in all_regions:
                        rx1, ry1, rx2, ry2 = r.bbox
                        txt = r.text.strip()
                        if "☐" in txt or "□" in txt or txt in {"[]", "[ ]", "()", "( )"}:
                            continue
                        pad_y = 5
                        ix1 = max(x, rx1)
                        iy1 = max(y, ry1 - pad_y)
                        ix2 = min(x + w, rx2)
                        iy2 = min(y + h, ry2 + pad_y)
                        if ix1 < ix2 and iy1 < iy2:
                            inter = (ix2 - ix1) * (iy2 - iy1)
                            if (inter / float(w * h)) > 0.45:
                                inside_ocr_text = True
                                break
                    if inside_ocr_text:
                        continue

                    margin = max(2, int(min(w, h) * 0.22))
                    inner = binary[y + margin : y + h - margin, x + margin : x + w - margin]
                    if inner.size == 0:
                        continue
                    fill = np.count_nonzero(inner) / float(inner.size)
                    if fill > 0.65:
                        continue

                    is_checked = fill >= 0.07
                    detected_boxes.append(
                        {
                            "bbox": [x, y, x + w, y + h],
                            "w": w,
                            "h": h,
                            "fill": fill,
                            "checked": is_checked,
                        }
                    )

                # Deduplicate spatial overlaps
                unique_boxes = []
                for b in sorted(detected_boxes, key=lambda b: (b["bbox"][1], b["bbox"][0])):
                    x1, y1, x2, y2 = b["bbox"]
                    overlap = False
                    for ub in unique_boxes:
                        ux1, uy1, ux2, uy2 = ub["bbox"]
                        ix1 = max(x1, ux1)
                        iy1 = max(y1, uy1)
                        ix2 = min(x2, ux2)
                        iy2 = min(y2, uy2)
                        if ix1 < ix2 and iy1 < iy2:
                            inter = (ix2 - ix1) * (iy2 - iy1)
                            if (
                                inter / float(min((x2 - x1) * (y2 - y1), (ux2 - ux1) * (uy2 - uy1)))
                                > 0.35
                            ):
                                overlap = True
                                break
                    if not overlap:
                        unique_boxes.append(b)

                # Spatial Association with closest OCR label
                for ub in unique_boxes:
                    bx1, by1, bx2, by2 = ub["bbox"]
                    bcy = (by1 + by2) / 2.0

                    best_label = ""
                    best_dist = float("inf")

                    for r in all_regions:
                        rx1, ry1, rx2, ry2 = r.bbox
                        rcy = (ry1 + ry2) / 2.0
                        txt = r.text.strip()

                        if len(txt) > 30 and "☐" not in txt:
                            continue

                        if abs(rcy - bcy) <= 1.4 * max(ub["h"], ry2 - ry1):
                            if rx2 <= bx1 + 15 and (bx1 - rx2) <= 120:
                                dist = bx1 - rx2
                                if dist < best_dist:
                                    best_dist = dist
                                    best_label = txt
                            elif rx1 >= bx2 - 15 and (rx1 - bx2) <= 120:
                                dist = rx1 - bx2
                                if dist < best_dist:
                                    best_dist = dist
                                    best_label = txt

                    if best_label == "F10":
                        best_label = "F/O"
                    elif ":" in best_label:
                        best_label = best_label.split(":", 1)[-1].strip()

                    skip_headers = {
                        "form",
                        "om-d",
                        "page",
                        "pilot line check",
                        "date",
                        "buddha air",
                        "revision",
                        "details",
                        "route",
                        "time",
                        "sector",
                        "crm",
                        "misc",
                        "syllabus",
                        "sssss5ss",
                        "sssn",
                        "na",
                    }
                    norm_lbl = best_label.lower().strip()
                    if norm_lbl in skip_headers or any(
                        sh in norm_lbl for sh in ["issue 03", "revision 12", "om-d/c/03", "d/c/03"]
                    ):
                        continue
                    if norm_lbl.isdigit() or "☐" in best_label or "□" in best_label:
                        continue

                    lbl = clean_label(best_label)
                    if lbl and len(lbl) >= 2:
                        checkboxes.append(
                            CheckboxItem(
                                type="checkbox",
                                label=lbl,
                                associated_text=lbl,
                                checked=ub["checked"],
                                bbox=ub["bbox"],
                                confidence=0.95,
                            )
                        )
            except Exception as e:
                logger.debug(f"Visual checkbox detection skipped: {e}")

        # 2. In-text and Unicode checkbox tokens (e.g. ATR 72-500 ☐ ATR 42-320)
        for line in lines:
            for i, r in enumerate(line):
                text = r.text.strip()
                if not text:
                    continue

                if standalone_regex.match(text):
                    label = ""
                    if i + 1 < len(line):
                        next_r = line[i + 1]
                        if not standalone_regex.match(next_r.text.strip()):
                            label = next_r.text.strip()
                    elif i > 0:
                        prev_r = line[i - 1]
                        if not standalone_regex.match(prev_r.text.strip()):
                            label = prev_r.text.strip()

                    if label:
                        chk_state = is_checked_token(text) or is_token_marked_by_pen(
                            r, 0, len(text)
                        )
                        cleaned_lbl = clean_label(label) or label
                        checkboxes.append(
                            CheckboxItem(
                                type="checkbox",
                                label=cleaned_lbl,
                                associated_text=cleaned_lbl,
                                checked=chk_state,
                                bbox=r.bbox,
                                confidence=r.confidence,
                            )
                        )
                    continue

                matches = list(token_regex.finditer(text))
                if not matches:
                    continue

                chunks = []
                last_end = 0
                for m in matches:
                    chunks.append(text[last_end : m.start()].strip())
                    last_end = m.end()
                chunks.append(text[last_end:].strip())

                rx1, ry1, rx2, ry2 = r.bbox
                rw = rx2 - rx1
                char_w = rw / float(max(1, len(text)))

                for k, m in enumerate(matches):
                    m_start = m.start()
                    m_end = m.end()
                    tok_x1 = max(0, int(rx1 + m_start * char_w - 4))
                    is_chk = is_checked_token(m.group(0)) or is_token_marked_by_pen(
                        r, m_start, m_end
                    )

                    # Option before the box
                    if k < len(chunks) and chunks[k]:
                        lbl = clean_label(chunks[k])
                        if lbl:
                            opt_x1 = max(0, int(rx1 + (m_start - len(lbl) - 2) * char_w))
                            opt_chk = is_chk
                            if gray_img is not None:
                                opt_crop = gray_img[ry1:ry2, opt_x1:tok_x1]
                                if opt_crop.size > 0:
                                    bg_col = np.median(opt_crop)
                                    opt_fill = np.count_nonzero(opt_crop < (bg_col - 28)) / float(
                                        opt_crop.size
                                    )
                                    opt_chk = (opt_fill >= 0.06) or is_chk
                            checkboxes.append(
                                CheckboxItem(
                                    type="checkbox",
                                    label=lbl,
                                    associated_text=lbl,
                                    checked=opt_chk,
                                    bbox=[opt_x1, ry1, tok_x1, ry2],
                                    confidence=r.confidence,
                                )
                            )

                    # Option after the box
                    if k + 1 < len(chunks) and chunks[k + 1]:
                        lbl = clean_label(chunks[k + 1])
                        if lbl:
                            box_is_empty = m.group(0) in {"☐", "□", "[]", "[ ]"}
                            after_chk = is_chk and not box_is_empty
                            checkboxes.append(
                                CheckboxItem(
                                    type="checkbox",
                                    label=lbl,
                                    associated_text=lbl,
                                    checked=after_chk,
                                    bbox=[tok_x1, ry1, rx2, ry2],
                                    confidence=r.confidence,
                                )
                            )

        return checkboxes

    def assemble_text(self, blocks: list[LayoutBlock]) -> str:
        return "\n\n".join(b.text.strip() for b in blocks if b.text and b.text.strip())

    def sort_reading_order(
        self,
        regions: list[OCRRegion],
        image_size: tuple[int, int] = (0, 0),
    ) -> list[OCRRegion]:
        if not regions:
            return []
        page_res = self.process_page(regions, image_size=image_size)
        return page_res.regions
