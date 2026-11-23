"""Read and write lists of pydantic models as JSON Lines."""

from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> int:
    """Write one JSON object per line (utf-8), creating parent dirs; return the count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")
            count += 1
    return count


def read_jsonl(path: Path, model: type[M]) -> list[M]:
    """Parse every non-empty line of `path` as `model`."""
    with path.open(encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]
