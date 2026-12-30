"""Deterministic heuristic extraction utilities (no LLM dependencies)."""

import logging
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from vector_ocr.exceptions import OCRValidationError
from vector_ocr.schemas.result import OCRResult, PageResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_NORMALIZE_KEY_RE = re.compile(r"[^a-zA-Z0-9]")
_NUMERIC_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _normalize_key(key: str) -> str:
    return _NORMALIZE_KEY_RE.sub("", key.lower())


def _coerce_numeric(value: Any) -> Any:
    if isinstance(value, str) and _NUMERIC_RE.fullmatch(value):
        try:
            return float(value) if "." in value else int(value)
        except ValueError:
            return value
    return value


def extract_unstructured(ocr_input: str | PageResult | OCRResult) -> dict[str, Any]:
    """Extract unstructured key-value, checkbox, and table data without using an LLM."""
    data: dict[str, Any] = {}
    if isinstance(ocr_input, OCRResult):
        for page in ocr_input.pages:
            data.update(page.key_values)
            for checkbox in page.checkboxes:
                data[checkbox.label] = checkbox.checked
            if page.tables:
                data.setdefault("tables", []).extend(page.tables)
    elif isinstance(ocr_input, PageResult):
        data.update(ocr_input.key_values)
        for checkbox in ocr_input.checkboxes:
            data[checkbox.label] = checkbox.checked
        if ocr_input.tables:
            data["tables"] = list(ocr_input.tables)
    elif isinstance(ocr_input, str):
        for line in ocr_input.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                clean_key = key.strip()
                clean_value = value.strip()
                if clean_key and clean_value:
                    data[clean_key] = clean_value
    return data


class HeuristicExtractor:
    """Deterministic key-value and Pydantic-validated extractor without any LLM calls."""

    def __init__(self, schema: type[BaseModel] | None = None) -> None:
        self.schema = schema

    def extract(
        self,
        ocr_input: str | PageResult | OCRResult,
        schema: type[T] | None = None,
    ) -> T | dict[str, Any]:
        """Extract unstructured data or map fields heuristically onto a Pydantic schema."""
        raw_data = extract_unstructured(ocr_input)
        target_schema = schema if schema is not None else self.schema
        if target_schema is None:
            return raw_data

        text = (
            ocr_input
            if isinstance(ocr_input, str)
            else (ocr_input.text if isinstance(ocr_input, PageResult) else ocr_input.full_text)
        )

        norm_map = {_normalize_key(k): v for k, v in raw_data.items()}

        for line in text.splitlines():
            clean_line = line.strip().rstrip(",").strip()
            if ":" in clean_line:
                key, value = clean_line.split(":", 1)
                key = key.strip().strip('"').strip("'")
                value = value.strip().strip('"').strip("'").strip()
                norm_key = _normalize_key(key)
                if norm_key and norm_key not in norm_map:
                    norm_map[norm_key] = value

        extracted: dict[str, Any] = {}
        fields = target_schema.model_fields.keys() if hasattr(target_schema, "model_fields") else ()
        for field_name in fields:
            norm_field = _normalize_key(field_name)
            if norm_field in norm_map:
                extracted[field_name] = _coerce_numeric(norm_map[norm_field])

        try:
            return target_schema.model_validate(extracted)
        except ValidationError as exc:
            logger.error("Schema validation failed for %s: %s", target_schema.__name__, exc)
            raise OCRValidationError(
                f"Extracted data does not match target schema {target_schema.__name__}: {exc}"
            ) from exc

    def __call__(self, ocr_result: OCRResult) -> BaseModel | dict[str, Any]:
        """Invoke heuristic extraction as an OCRPipeline post-processor callback."""
        return self.extract(ocr_result)
