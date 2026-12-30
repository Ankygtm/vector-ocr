"""Predefined schema templates and schema utilities for structured extraction."""

from typing import Any

from pydantic import BaseModel, Field


class InvoiceItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class InvoiceSchema(BaseModel):
    invoice_number: str | None = Field(default=None, description="Invoice or reference number")
    date: str | None = Field(default=None, description="Date of issuance")
    due_date: str | None = Field(default=None, description="Payment due date")
    vendor_name: str | None = Field(default=None, description="Vendor / Issuer business name")
    customer_name: str | None = Field(default=None, description="Billed customer name")
    items: list[InvoiceItem] = Field(default_factory=list, description="Line items")
    subtotal: float | None = Field(default=None, description="Subtotal amount")
    tax: float | None = Field(default=None, description="Tax or VAT amount")
    total: float | None = Field(default=None, description="Total amount due")
    currency: str | None = Field(default=None, description="Currency code (e.g. USD, NPR, EUR)")


class ReceiptSchema(BaseModel):
    merchant_name: str | None = None
    date: str | None = None
    total: float | None = None
    payment_method: str | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)


class IdentityCardSchema(BaseModel):
    id_number: str | None = None
    full_name: str | None = None
    date_of_birth: str | None = None
    nationality: str | None = None
    issue_date: str | None = None
    expiry_date: str | None = None


BUILTIN_SCHEMAS: dict[str, type[BaseModel]] = {
    "invoice": InvoiceSchema,
    "receipt": ReceiptSchema,
    "id": IdentityCardSchema,
    "identity": IdentityCardSchema,
}


def create_dynamic_schema(
    fields: list[str] | dict[str, Any],
    name: str = "DynamicDocumentSchema",
) -> type[BaseModel]:
    from pydantic import create_model

    type_mapping = {
        "string": (str | None, None),
        "str": (str | None, None),
        "integer": (int | None, None),
        "int": (int | None, None),
        "number": (float | None, None),
        "float": (float | None, None),
        "boolean": (bool | None, None),
        "bool": (bool | None, None),
        "object": (dict[str, Any] | None, None),
        "dict": (dict[str, Any] | None, None),
        "array": (list[Any] | None, None),
        "list": (list[Any] | None, None),
    }

    field_defs: dict[str, Any] = {}
    if isinstance(fields, list):
        for field_name in fields:
            clean_name = str(field_name).strip().replace(" ", "_").lower()
            if clean_name:
                field_defs[clean_name] = (str | None, None)
    elif isinstance(fields, dict):
        if "properties" in fields and isinstance(fields["properties"], dict):
            for prop_name, prop_def in fields["properties"].items():
                clean_name = str(prop_name).strip()
                if not clean_name:
                    continue
                desc = ""
                field_type: Any = str | None
                default_val: Any = None

                if isinstance(prop_def, dict):
                    desc = prop_def.get("description", "")
                    raw_type = str(prop_def.get("type", "string")).lower()
                    if raw_type in type_mapping:
                        field_type = type_mapping[raw_type][0]
                    if raw_type in ("object", "dict"):
                        default_val = Field(default_factory=dict, description=desc or None)
                    elif raw_type in ("array", "list"):
                        default_val = Field(default_factory=list, description=desc or None)
                    else:
                        default_val = Field(default=None, description=desc or None)
                else:
                    default_val = Field(
                        default=None, description=str(prop_def) if prop_def else None
                    )

                field_defs[clean_name] = (field_type, default_val)
        else:
            for field_name, desc in fields.items():
                clean_name = str(field_name).strip().replace(" ", "_").lower()
                if clean_name:
                    field_defs[clean_name] = (
                        str | None,
                        Field(default=None, description=str(desc) if desc else None),
                    )

    if not field_defs:
        field_defs["content"] = (str | None, None)

    return create_model(name, **field_defs)


def load_schema(
    schema_spec: str | type[BaseModel] | list[str] | dict[str, Any] | None,
) -> type[BaseModel] | None:
    if schema_spec is None:
        return None

    if isinstance(schema_spec, type) and issubclass(schema_spec, BaseModel):
        return schema_spec

    if isinstance(schema_spec, (list, dict)):
        return create_dynamic_schema(schema_spec)

    if isinstance(schema_spec, str):
        cleaned = schema_spec.strip()

        if cleaned.lower() in BUILTIN_SCHEMAS:
            return BUILTIN_SCHEMAS[cleaned.lower()]

        import json
        from pathlib import Path

        # 1. Inline JSON string: {"properties": ...} or [...]
        if (cleaned.startswith("{") and cleaned.endswith("}")) or (
            cleaned.startswith("[") and cleaned.endswith("]")
        ):
            try:
                data = json.loads(cleaned)
                return create_dynamic_schema(data, name="InlineDocumentSchema")
            except Exception:
                pass

        # 2. File path to JSON / YAML schema file
        path = Path(cleaned)
        if path.exists() and path.is_file():
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
                return create_dynamic_schema(data, name=f"{path.stem.title()}Schema")

        # 3. Python module path (e.g. 'my_pkg.module:CustomSchema')
        if ":" in cleaned and not cleaned.startswith("{"):
            mod_name, class_name = cleaned.split(":", 1)
            import importlib

            mod = importlib.import_module(mod_name.strip())
            target_cls = getattr(mod, class_name.strip())
            if isinstance(target_cls, type) and issubclass(target_cls, BaseModel):
                return target_cls

        # 4. Comma-separated field names (e.g. 'candidate_name, candidate_role, license_no')
        fields = [f.strip() for f in cleaned.split(",") if f.strip()]
        if fields:
            return create_dynamic_schema(fields)

    raise ValueError(f"Unable to load or create schema from: {schema_spec}")
