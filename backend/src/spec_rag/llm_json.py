"""Parse JSON replies from LLMs, which often wrap them in markdown code fences."""

import json
import re

_FENCE_RE = re.compile(r"```[\w-]*\s*(.*?)\s*```", re.DOTALL)


def parse_json_reply(text: str) -> dict | list:
    """Parse the first ``` fenced block (or the whole reply) as a JSON object or array.

    Raises ValueError when the reply is not valid JSON or is a scalar.
    """
    match = _FENCE_RE.search(text)
    value = json.loads(match.group(1) if match else text)  # JSONDecodeError is a ValueError
    if not isinstance(value, dict | list):
        raise ValueError(f"expected a JSON object or array, got {type(value).__name__}")
    return value
