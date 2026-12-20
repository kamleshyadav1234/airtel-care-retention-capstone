import json

CONTRACT = {
    "reasoning": {"type": "string", "description": "string (one sentence)"},
    "customer_name": {"type": "string_or_null", "description": "string or null"},
    "product": {"type": "string_or_null", "description": "string or null"},
    "issue_type": {
        "type": "enum",
        "allowed": ["billing", "technical", "cancellation", "other"],
        "description": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "allowed": ["urgent", "normal", "low"],
        "description": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "boolean", "description": "boolean"},
    "amount_inr": {
        "type": "number_or_null",
        "description": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    schema_desc = {k: v["description"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(schema_desc),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result):
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        val = result[key]
        kind = spec["type"]
        if kind == "string":
            if not isinstance(val, str):
                problems.append(f"{key} must be a string")
        elif kind == "string_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"{key} must be string or null")
        elif kind == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(f"{key} must be one of {spec['allowed']}")
        elif kind == "boolean":
            if not isinstance(val, bool):
                problems.append(f"{key} must be boolean")
        elif kind == "number_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"{key} must be number or null")
    return problems
