"""Schema families + a compact stdlib JSON-Schema-subset validator.

Supported keywords: type (str or list), required, properties, items, enum,
additionalProperties (bool or schema). This subset is all our schemas use,
and keeping it stdlib-only means the eval runs anywhere with zero installs.
"""
from __future__ import annotations

CURRENCIES = ["USD", "EUR", "GBP", "INR"]

SCHEMAS: dict[str, dict] = {
    "product": {
        "type": "object",
        "required": ["name", "price", "currency", "availability", "specs"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string"},
            "price": {"type": ["number", "null"]},
            "currency": {"type": ["string", "null"], "enum": CURRENCIES + [None]},
            "availability": {
                "type": ["string", "null"],
                "enum": ["in_stock", "out_of_stock", "preorder", None],
            },
            "specs": {"type": "object", "additionalProperties": {"type": "string"}},
        },
    },
    "job": {
        "type": "object",
        "required": [
            "title", "company", "location", "salary_min", "salary_max",
            "salary_currency", "salary_period", "employment_type", "requirements",
        ],
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "company": {"type": "string"},
            "location": {"type": ["string", "null"]},
            "salary_min": {"type": ["number", "null"]},
            "salary_max": {"type": ["number", "null"]},
            "salary_currency": {"type": ["string", "null"], "enum": CURRENCIES + [None]},
            "salary_period": {"type": ["string", "null"], "enum": ["hourly", "annual", None]},
            "employment_type": {
                "type": ["string", "null"],
                "enum": ["full_time", "part_time", "contract", "internship", None],
            },
            "requirements": {"type": "array", "items": {"type": "string"}},
        },
    },
    "financial": {
        "type": "object",
        "required": ["period_end", "revenue", "net_income", "eps_diluted", "currency"],
        "additionalProperties": False,
        "properties": {
            "period_end": {"type": "string"},
            "revenue": {"type": "number"},
            "net_income": {"type": "number"},
            "eps_diluted": {"type": "number"},
            "currency": {"type": "string", "enum": ["USD"]},
        },
    },
    "recipe": {
        "type": "object",
        "required": ["name", "ingredients", "steps", "time_minutes", "servings"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string"},
            "ingredients": {"type": "array", "items": {"type": "string"}},
            "steps": {"type": "array", "items": {"type": "string"}},
            "time_minutes": {"type": ["integer", "null"]},
            "servings": {"type": ["integer", "null"]},
        },
    },
}

FAMILIES = list(SCHEMAS)


def _type_ok(value, t: str) -> bool:
    if t == "string":
        return isinstance(value, str)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    return False


def validate(obj, schema: dict, path: str = "$") -> list[str]:
    """Return a list of error strings; empty list means valid."""
    errors: list[str] = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_ok(obj, x) for x in types):
            errors.append(f"{path}: expected type {t}, got {type(obj).__name__}")
            return errors  # deeper checks meaningless on wrong type
    if "enum" in schema and obj not in schema["enum"]:
        errors.append(f"{path}: {obj!r} not in enum {schema['enum']}")
    if isinstance(obj, dict):
        for key in schema.get("required", []):
            if key not in obj:
                errors.append(f"{path}: missing required key '{key}'")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for key, value in obj.items():
            if key in props:
                errors.extend(validate(value, props[key], f"{path}.{key}"))
            elif addl is False:
                errors.append(f"{path}: unexpected key '{key}'")
            elif isinstance(addl, dict):
                errors.extend(validate(value, addl, f"{path}.{key}"))
    if isinstance(obj, list) and "items" in schema:
        for i, value in enumerate(obj):
            errors.extend(validate(value, schema["items"], f"{path}[{i}]"))
    return errors


def is_valid(obj, family: str) -> bool:
    return not validate(obj, SCHEMAS[family])
