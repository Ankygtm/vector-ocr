"""LLM and schema-driven structured information extractor."""

import json
import logging
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from vector_ocr.config import LLMConfig
from vector_ocr.exceptions import OCRExtractionError, OCRValidationError
from vector_ocr.schemas.result import OCRResult, PageResult

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMExtractor:
    """Extracts structured data conforming to Pydantic schemas using an LLM model instance, callable, or LiteLLM."""

    def __init__(
        self,
        model: Any | None = None,
        config: LLMConfig | None = None,
        custom_caller: Any | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.model = model
        self.custom_caller = custom_caller

        # If model is a string, store in config
        if isinstance(model, str):
            self.config.model = model
            self.model = None

    def extract(
        self,
        ocr_input: str | PageResult | OCRResult,
        schema: type[T],
    ) -> T:
        """Extract structured data from OCR text conforming to the given Pydantic schema."""
        if isinstance(ocr_input, str):
            text = ocr_input
        elif isinstance(ocr_input, PageResult):
            text = ocr_input.text
        elif isinstance(ocr_input, OCRResult):
            text = ocr_input.full_text
        else:
            raise OCRExtractionError(f"Unsupported OCR input type for extraction: {type(ocr_input)}")

        if not text.strip():
            logger.warning("Empty OCR text provided for extraction, returning default schema instance.")
            return schema()

        # 1. Custom user-supplied model instance (e.g. Google ADK LiteLlm, BaseLlm, LangChain)
        if self.model is not None and not isinstance(self.model, str):
            raw_data = self._invoke_model_instance(self.model, text, schema)
        # 2. Custom callable function
        elif self.custom_caller is not None and callable(self.custom_caller):
            raw_data = self._invoke_custom_caller(text, schema)
        # 3. Built-in LiteLLM provider
        elif self.config.model:
            raw_data = self._call_llm(text, schema)
        # 4. Fallback heuristic
        else:
            raw_data = self._heuristic_extract(text, schema)

        # If already a valid schema instance, return directly
        if isinstance(raw_data, schema):
            return raw_data

        # Validate with Pydantic schema
        try:
            return schema.model_validate(raw_data)
        except ValidationError as e:
            logger.error(f"Schema validation failed: {e}")
            raise OCRValidationError(f"Extracted data does not match target schema {schema.__name__}: {e}") from e

    def _invoke_custom_caller(self, text: str, schema: type[T]) -> Any:
        """Execute user-supplied external model or callable."""
        try:
            import inspect

            sig = inspect.signature(self.custom_caller)
            param_count = len(sig.parameters)
            if param_count >= 2:
                result = self.custom_caller(text, schema)
            elif param_count == 1:
                result = self.custom_caller(text)
            else:
                result = self.custom_caller()
        except Exception:
            try:
                result = self.custom_caller(text, schema)
            except TypeError:
                result = self.custom_caller(text)

        if isinstance(result, str):
            try:
                cleaned = self._clean_json_string(result)
                return json.loads(cleaned)
            except Exception:
                return result

        return result

    def _invoke_model_instance(self, model_obj: Any, text: str, schema: type[T]) -> Any:
        """Invoke an instantiated model object (such as Google ADK LiteLlm, BaseLlm, LangChain, etc.)."""
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        system_prompt = (
            "You are an expert document data extraction engine. "
            "Extract facts strictly based on the provided OCR text. "
            "Do NOT hallucinate or guess missing fields; set missing fields to null. "
            "Output ONLY a valid JSON object conforming to the following JSON Schema:\n\n"
            f"{schema_json}"
        )
        user_prompt = f"Document OCR Text:\n---\n{text}\n---"

        content = None

        # 1. Google ADK / LiteLlm instance (has .model attribute or is a LiteLlm instance)
        if hasattr(model_obj, "model") and isinstance(getattr(model_obj, "model"), str):
            try:
                import litellm

                kwargs: dict[str, Any] = {
                    "model": getattr(model_obj, "model"),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                for attr in ("api_key", "api_base", "aws_region_name", "temperature", "max_retries", "timeout"):
                    val = getattr(model_obj, attr, None)
                    if val is not None:
                        kwargs[attr] = val

                response = litellm.completion(**kwargs)
                content = response.choices[0].message.content
            except Exception as e:
                logger.error(f"Failed invoking model object via litellm: {e}")

        # 2. Objects with standard generate / invoke / predict methods
        if content is None:
            combined_prompt = f"{system_prompt}\n\n{user_prompt}"
            if hasattr(model_obj, "generate_content"):
                res = model_obj.generate_content(combined_prompt)
                content = getattr(res, "text", str(res))
            elif hasattr(model_obj, "invoke"):
                res = model_obj.invoke(combined_prompt)
                content = getattr(res, "content", str(res))
            elif hasattr(model_obj, "predict"):
                content = model_obj.predict(combined_prompt)
            elif callable(model_obj):
                content = model_obj(text, schema)

        if content is None:
            raise OCRExtractionError(f"Could not extract data using model instance of type: {type(model_obj)}")

        if isinstance(content, str):
            cleaned = self._clean_json_string(content)
            return json.loads(cleaned)

        return content

    def _call_llm(self, text: str, schema: type[T]) -> dict[str, Any]:
        """Call LLM provider using litellm with structured JSON output."""
        try:
            import litellm  # type: ignore

            schema_json = json.dumps(schema.model_json_schema(), indent=2)
            system_prompt = (
                "You are an expert document data extraction engine. "
                "Extract facts strictly based on the provided OCR text. "
                "Do NOT hallucinate or guess missing fields; set missing fields to null. "
                "Output ONLY a valid JSON object conforming to the following JSON Schema:\n\n"
                f"{schema_json}"
            )
            user_prompt = f"Document OCR Text:\n---\n{text}\n---"

            kwargs: dict[str, Any] = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.config.temperature,
                "timeout": self.config.timeout,
                "max_tokens": self.config.max_tokens,
            }
            if self.config.api_key:
                kwargs["api_key"] = self.config.api_key
            if self.config.api_base:
                kwargs["api_base"] = self.config.api_base
            if self.config.aws_region_name:
                kwargs["aws_region_name"] = self.config.aws_region_name
            if self.config.aws_access_key_id:
                kwargs["aws_access_key_id"] = self.config.aws_access_key_id
            if self.config.aws_secret_access_key:
                kwargs["aws_secret_access_key"] = self.config.aws_secret_access_key
            if self.config.aws_session_token:
                kwargs["aws_session_token"] = self.config.aws_session_token
            if self.config.extra:
                kwargs.update(self.config.extra)

            response = litellm.completion(**kwargs)
            content = response.choices[0].message.content

            # Parse JSON from response
            cleaned_json = self._clean_json_string(content)
            return json.loads(cleaned_json)
        except ImportError as e:
            raise OCRExtractionError(
                "LiteLLM is required for LLM extraction. Install with `pip install 'vector-ocr[llm]'`."
            ) from e
        except Exception as e:
            if isinstance(e, OCRExtractionError):
                raise
            raise OCRExtractionError(f"LLM extraction request failed: {e}") from e

    def _heuristic_extract(self, text: str, schema: type[T]) -> dict[str, Any]:
        """Heuristic fallback extractor based on field names, colon key-values, and regex patterns."""
        extracted: dict[str, Any] = {}
        fields = schema.model_fields.keys()

        # Parse key-values from text
        kv_map = {}
        for line in text.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                norm_k = re.sub(r"[^a-zA-Z0-9]", "", k.lower())
                kv_map[norm_k] = v.strip()

        for field_name in fields:
            norm_field = re.sub(r"[^a-zA-Z0-9]", "", field_name.lower())
            if norm_field in kv_map:
                val = kv_map[norm_field]
                # Convert numbers if appropriate
                if re.match(r"^-?\d+(\.\d+)?$", val):
                    try:
                        val = float(val) if "." in val else int(val)
                    except ValueError:
                        pass
                extracted[field_name] = val

        return extracted

    @staticmethod
    def _clean_json_string(content: str) -> str:
        """Strip markdown code fence blocks (```json ... ```) if present."""
        content = content.strip()
        if content.startswith("```"):
            lines = content.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()
        return content
