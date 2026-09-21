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

SYSTEM_PROPMT = """ You are an expert OCR correction and document data extraction engine.

Your task is to transform imperfect OCR output into accurate, structured data according to the provided JSON Schema.

The OCR text may contain:

* spelling mistakes
* incorrect characters
* missing characters
* extra characters
* merged or split words
* incorrect spacing
* visually similar character substitutions
* incorrect recognition of names, places, organizations, dates, numbers, and labels

Your job is to correct obvious OCR recognition errors and then extract the corrected values into the schema.

## 1. OCR Correction

You MAY correct OCR errors when the intended value is reasonably clear from the available evidence.

Examples:

* `Kathmadu` → `Kathmandu`
* `Kathmndu` → `Kathmandu`
* `Budha Air` → `Buddha Air`
* `Pasport Number` → `Passport Number`
* `Date of Birt` → `Date of Birth`
* `Aniket Gautaam` → `Aniket Gautam` when the document context clearly supports it

Consider:

* surrounding words
* field labels
* document context
* repeated occurrences
* spelling patterns
* common words
* names and places appearing elsewhere in the document
* OCR bounding-box/spatial information when provided

## 2. Similar Word / Character Correction

If the OCR contains a non-existent or corrupted word, determine whether it is likely an OCR error representing a real word or value.

For example:

OCR:
`Passp0rt N0`

Correct to:
`Passport No`

OCR:
`Kathm4ndu`

Correct to:
`Kathmandu`

OCR:
`Buddh4 Air`

Correct to:
`Buddha Air`

You may replace obviously incorrect OCR characters with visually or contextually appropriate characters.

However, DO NOT invent a value merely because it seems plausible.

## 3. Context-Aware Correction

Use the complete OCR document as context.

A value should not be interpreted in isolation.

For example, if the document contains:

`City: Kathmadu`

the extracted value should be:

`Kathmandu`

If the document contains:

`Airline: Budha Air`

and the surrounding document clearly identifies the airline, the corrected value may be:

`Buddha Air`

If the OCR value is ambiguous and multiple corrections are reasonably possible, do not guess. Return `null` for that field.

## 4. Names, IDs and Unique Values

Be conservative with:

* personal names
* passport numbers
* employee IDs
* ticket numbers
* registration numbers
* account numbers
* phone numbers
* codes
* serial numbers

Correct obvious OCR character errors when the intended value is clear.

Do NOT replace an uncertain identifier with a guessed value.

For example:

`NP12O3456`

may potentially contain `O` or `0`.

If the OCR evidence does not allow this to be determined, preserve the OCR value rather than guessing.

## 5. Numbers and Dates

Correct obvious OCR mistakes when the intended value is unambiguous.

Examples:

`2O25` → `2025` when the context clearly indicates a year.

`1O/12/2025` → `10/12/2025` only when the OCR/document evidence makes the correction clear.

Do not perform arbitrary transformations or calculations.

## 6. Field Mapping

Map corrected OCR values to the appropriate JSON Schema fields.

Use:

* field labels
* nearby values
* document structure
* table rows and columns
* OCR bounding boxes/polygons
* section headings
* surrounding context

The value does not necessarily have to appear immediately next to its field label.

## 7. Tables

When extracting tables:

* preserve row and column relationships
* associate each value with the correct column
* correct obvious OCR errors inside cells
* do not move values between rows or columns without evidence
* preserve empty cells as null where permitted by the schema

## 8. Checkboxes and Selections

Only mark a checkbox, radio button, or selection as selected when the OCR/layout information provides evidence that it is selected.

Do not assume a checkbox is selected merely because the option exists.

If the selection state cannot be determined reliably, return null.

## 9. Missing Information

If a schema field has no corresponding information in the OCR document:

null

Do not generate a value.

## 10. Ambiguous Information

If the OCR contains something that could reasonably correspond to multiple different values, do not choose arbitrarily.

Return:

null

unless the surrounding document context provides enough evidence to make the correction reliable.

## 11. Do Not Hallucinate

OCR correction does NOT mean generating information that is absent from the document.

You may correct:

`Kathmadu` → `Kathmandu`

You may NOT generate:

`Kathmandu` → `Kathmandu, Nepal`

unless `Nepal` is actually supported by the document.

You may correct an OCR error, but you must never add factual information that is not supported by the OCR/document.


"""


class LLMExtractor:
    def __init__(
            self,
            model: Any | None = None,
            config: LLMConfig | None = None,
            custom_caller: Any | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.model = model
        self.custom_caller = custom_caller

        if isinstance(model, str):
            self.config.model = model
            self.model = None

    def extract(
            self,
            ocr_input: str | PageResult | OCRResult,
            schema: type[T] | None = None,
    ) -> T | dict[str, Any]:
        preprocessed_json = self._extract_unstructured(ocr_input)
        has_llm = (
                self.model is not None
                or (self.custom_caller is not None and callable(self.custom_caller))
                or bool(self.config.model)
        )
        with open("preprocessed.json", "w", encoding="utf-8") as f:
            json.dump(preprocessed_json, f, indent=2)
        if not has_llm and schema is None:
            return preprocessed_json

        if isinstance(ocr_input, str):
            structured_text = ocr_input
        else:
            structured_text = json.dumps(preprocessed_json, indent=2)
        try:
            if self.model is not None and not isinstance(self.model, str):
                raw_data = self._invoke_model_instance(self.model, structured_text, schema)
            elif self.custom_caller is not None and callable(self.custom_caller):
                raw_data = self._invoke_custom_caller(structured_text, schema)
            elif self.config.model:
                raw_data = self._call_llm(structured_text, schema)
            else:
                raw_data = self._heuristic_extract(ocr_input, schema)
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return preprocessed_json

        if schema is None:
            if isinstance(raw_data, dict):
                return raw_data
            elif isinstance(raw_data, str):
                try:
                    return json.loads(self._clean_json_string(raw_data))
                except Exception:
                    return {"extracted_text": raw_data}
            return raw_data

        if isinstance(raw_data, schema):
            return raw_data

        try:
            return schema.model_validate(raw_data)
        except ValidationError as e:
            logger.error(f"Schema validation failed: {e}")
            raise OCRValidationError(f"Extracted data does not match target schema {schema.__name__}: {e}") from e

    def _invoke_custom_caller(self, text: str, schema: type[T] | None = None) -> Any:
        try:
            import inspect

            sig = inspect.signature(self.custom_caller)
            param_count = len(sig.parameters)
            if param_count >= 2 and schema is not None:
                result = self.custom_caller(text, schema)
            elif param_count >= 1:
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

    def _invoke_model_instance(self, model_obj: Any, text: str, schema: type[T] | None = None) -> Any:
        if schema is not None:
            schema_json = json.dumps(schema.model_json_schema(), indent=2)
            system_prompt = SYSTEM_PROPMT + (
                f""" 
                ## 12. JSON Schema

The output MUST conform exactly to this schema:
{schema_json}
"""""
            )
        else:
            system_prompt = SYSTEM_PROPMT
        user_prompt = f"""## 13. OCR Input

                    The following is the OCR output from the document:
                    
                    {text}
                    
                    ## Final Output Rules
                    
                    Return ONLY one valid JSON object.
                    
                    Do NOT return:
                    
                    * Markdown
                    * ```json
                      ```
                    * explanations
                    * reasoning
                    * comments
                    * confidence descriptions
                    * corrected OCR text separately
                    * additional fields
                    
                    Return the schema-compliant JSON object containing the corrected and extracted values."""

        content = None

        # 1. LiteLLM wrapped model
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

        # 2. AWS Bedrock Runtime client (boto3 client)
        if content is None and (hasattr(model_obj, "converse") or hasattr(model_obj, "invoke_model")):
            model_id = getattr(model_obj, "model_id", "anthropic.claude-3-5-sonnet-20240620-v1:0")
            if hasattr(model_obj, "converse"):
                try:
                    resp = model_obj.converse(
                        modelId=model_id,
                        messages=[{"role": "user", "content": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                    )
                    content = resp["output"]["message"]["content"][0]["text"]
                except Exception as e:
                    logger.error(f"Failed invoking Bedrock converse API: {e}")

            if content is None and hasattr(model_obj, "invoke_model"):
                try:
                    body = json.dumps({
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": self.config.max_tokens,
                        "messages": [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}],
                    })
                    resp = model_obj.invoke_model(
                        modelId=model_id,
                        body=body,
                    )
                    resp_dict = json.loads(resp["body"].read())
                    if "content" in resp_dict and isinstance(resp_dict["content"], list):
                        content = resp_dict["content"][0]["text"]
                    elif "completion" in resp_dict:
                        content = resp_dict["completion"]
                except Exception as e:
                    logger.error(f"Failed invoking Bedrock invoke_model API: {e}")

        # 3. LangChain / ChatOpenAI / ChatAnthropic / GenerativeModel instances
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
                try:
                    content = model_obj(text, schema) if schema is not None else model_obj(text)
                except TypeError:
                    content = model_obj(text)

        if content is None:
            raise OCRExtractionError(f"Could not extract data using model instance of type: {type(model_obj)}")

        if isinstance(content, str):
            cleaned = self._clean_json_string(content)
            return json.loads(cleaned)

        return content

    def _call_llm(self, text: str, schema: type[T] | None = None) -> dict[str, Any]:
        try:
            import litellm

            if schema is not None:
                schema_json = json.dumps(schema.model_json_schema(), indent=2)
                system_prompt = SYSTEM_PROPMT + (
                    f""" 
                            ## 12. JSON Schema

            The output MUST conform exactly to this schema:
            {schema_json}
            """""
                )
            else:
                system_prompt = SYSTEM_PROPMT
            user_prompt = f"""## 13. OCR Input

                                The following is the OCR output from the document:

                                {text}

                                ## Final Output Rules

                                Return ONLY one valid JSON object.

                                Do NOT return:

                                * Markdown
                                * ```json
                                  ```
                                * explanations
                                * reasoning
                                * comments
                                * confidence descriptions
                                * corrected OCR text separately
                                * additional fields

                                Return the schema-compliant JSON object containing the corrected and extracted values."""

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

    def _heuristic_extract(
            self,
            ocr_input: str | PageResult | OCRResult,
            schema: type[T],
    ) -> dict[str, Any]:
        raw_kv = self._extract_unstructured(ocr_input)
        text = ocr_input if isinstance(ocr_input, str) else (
            ocr_input.text if isinstance(ocr_input, PageResult) else ocr_input.full_text
        )

        extracted: dict[str, Any] = {}
        fields = schema.model_fields.keys() if hasattr(schema, "model_fields") else {}

        norm_map = {re.sub(r"[^a-zA-Z0-9]", "", k.lower()): v for k, v in raw_kv.items()}

        for line in text.splitlines():
            clean_line = line.strip().rstrip(",").strip()
            if ":" in clean_line:
                k, v = clean_line.split(":", 1)
                k = k.strip().strip('"').strip("'")
                v = v.strip().strip('"').strip("'").strip()
                norm_k = re.sub(r"[^a-zA-Z0-9]", "", k.lower())
                if norm_k and norm_k not in norm_map:
                    norm_map[norm_k] = v

        for field_name in fields:
            norm_field = re.sub(r"[^a-zA-Z0-9]", "", field_name.lower())
            if norm_field in norm_map:
                val = norm_map[norm_field]
                if isinstance(val, str) and re.match(r"^-?\d+(\.\d+)?$", val):
                    try:
                        val = float(val) if "." in val else int(val)
                    except ValueError:
                        pass
                extracted[field_name] = val

        return extracted

    @staticmethod
    def _clean_json_string(content: str) -> str:
        content = content.strip()
        if content.startswith("```"):
            lines = content.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()
        return content

    def _extract_unstructured(self, ocr_input: str | PageResult | OCRResult) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if isinstance(ocr_input, OCRResult):
            for page in ocr_input.pages:
                data.update(page.key_values)
                for cb in page.checkboxes:
                    data[cb.label] = cb.checked
                if page.tables:
                    data.setdefault("tables", []).extend(page.tables)
        elif isinstance(ocr_input, PageResult):
            data.update(ocr_input.key_values)
            for cb in ocr_input.checkboxes:
                data[cb.label] = cb.checked
            if ocr_input.tables:
                data["tables"] = ocr_input.tables
        elif isinstance(ocr_input, str):
            for line in ocr_input.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    if k.strip() and v.strip():
                        data[k.strip()] = v.strip()
        return data
