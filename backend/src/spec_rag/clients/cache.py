"""On-disk JSON cache shared by every network client."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class DiskCache:
    """JSON file cache: <root>/<namespace>/<key[:2]>/<key>.json"""

    def __init__(self, root: Path, namespace: str) -> None:
        self.dir = root / namespace

    @staticmethod
    def make_key(*parts: object) -> str:
        """Stable sha256 key of the JSON-serialised `parts`."""
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        """Return the cached value for `key`, or None if absent."""
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, value: Any) -> None:
        """Store `value` under `key` atomically (temp file + os.replace)."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(tmp, path)
