"""Predefined schema templates and schema utilities for structured extraction."""

from typing import Any

from pydantic import BaseModel, Field


class InvoiceItem(BaseModel):
    """Line item in an invoice."""

    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class InvoiceSchema(BaseModel):
    """Standard invoice extraction schema."""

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
    """Standard receipt extraction schema."""

    merchant_name: str | None = None
    date: str | None = None
    total: float | None = None
    payment_method: str | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)


class IdentityCardSchema(BaseModel):
    """Standard identity card extraction schema."""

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
    """Create a Pydantic model dynamically from a list of field names or field definitions."""
    from pydantic import create_model

    field_defs: dict[str, Any] = {}
    if isinstance(fields, list):
        for field_name in fields:
            clean_name = str(field_name).strip().replace(" ", "_").lower()
            if clean_name:
                field_defs[clean_name] = (str | None, None)
    elif isinstance(fields, dict):
        # Check if it's a JSON Schema with properties
        if "properties" in fields and isinstance(fields["properties"], dict):
            for prop_name, prop_def in fields["properties"].items():
                desc = prop_def.get("description", "") if isinstance(prop_def, dict) else ""
                field_defs[prop_name] = (str | None, Field(default=None, description=desc))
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
    """Resolve or dynamically build a Pydantic schema from various input representations.

    Supports:
      1. Existing Pydantic model class
      2. Built-in schema shortcut (e.g. 'invoice', 'receipt', 'id')
      3. Path to a .json file containing JSON schema or field map
      4. Comma-separated list of field names (e.g. 'patient_name, diagnosis, amount')
      5. Python module path (e.g. 'my_app.schemas:PrescriptionSchema')
      6. List or Dict of custom field names
    """
    if schema_spec is None:
        return None

    if isinstance(schema_spec, type) and issubclass(schema_spec, BaseModel):
        return schema_spec

    if isinstance(schema_spec, (list, dict)):
        return create_dynamic_schema(schema_spec)

    if isinstance(schema_spec, str):
        cleaned = schema_spec.strip()

        # 1. Built-in template shortcut
        if cleaned.lower() in BUILTIN_SCHEMAS:
            return BUILTIN_SCHEMAS[cleaned.lower()]

        # 2. Path to a local JSON file
        import json
        from pathlib import Path

        path = Path(cleaned)
        if path.exists() and path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return create_dynamic_schema(data, name=f"{path.stem.title()}Schema")

        # 3. Python module path e.g. "my_package.models:CustomSchema"
        if ":" in cleaned and not cleaned.startswith("{"):
            mod_name, class_name = cleaned.split(":", 1)
            import importlib

            mod = importlib.import_module(mod_name.strip())
            target_cls = getattr(mod, class_name.strip())
            if isinstance(target_cls, type) and issubclass(target_cls, BaseModel):
                return target_cls

        # 4. Comma-separated field names (e.g. "total, date, customer")
        fields = [f.strip() for f in cleaned.split(",") if f.strip()]
        if fields:
            return create_dynamic_schema(fields)

    raise ValueError(f"Unable to load or create schema from: {schema_spec}")
