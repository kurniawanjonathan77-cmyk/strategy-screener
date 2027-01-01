"""File-based Cache and Safe JSON Serialization"""

import json
import math
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas types and non-finite floats to JSON-safe Python natives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, str):
        return obj
    return str(obj)


def safe_json_dumps(data: Any, indent: int = 2) -> str:
    """Serialize any structure (including NumPy/Pandas values) to strictly valid JSON."""
    return json.dumps(sanitize_for_json(data), indent=indent, allow_nan=False)


class Cache:
    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.ttl = config.get("ttl_seconds", 300)
        self.path = Path(config.get("path", "data/cache"))
        self.path.mkdir(parents=True, exist_ok=True)

    def _get_path(self, key: str) -> Path:
        safe_key = key.replace("/", "_").replace(":", "_")
        return self.path / f"{safe_key}.pkl"

    def get(self, key: str) -> Optional[Any]:
        if not self.enabled:
            return None

        path = self._get_path(key)
        if not path.exists():
            return None

        try:
            with open(path, "rb") as f:
                data = pickle.load(f)

            if isinstance(data, dict) and "cached_at" in data:
                if time.time() - data["cached_at"] > self.ttl:
                    return None
                return data["value"]
            return data
        except Exception:
            return None

    def set(self, key: str, value: Any):
        if not self.enabled:
            return

        path = self._get_path(key)
        try:
            with open(path, "wb") as f:
                pickle.dump(
                    {
                        "value": value,
                        "cached_at": time.time(),
                    },
                    f,
                )
        except Exception as e:
            print(f"Cache write error: {e}")

    def clear(self):
        for f in self.path.glob("*.pkl"):
            f.unlink()


class JSONCache:
    """Human-readable JSON cache for dashboard data"""

    def __init__(self, path: str = "docs"):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def save(self, filename: str, data: dict):
        filepath = self.path / filename
        filepath.write_text(safe_json_dumps(data, indent=2), encoding="utf-8")

    def load(self, filename: str) -> Optional[dict]:
        filepath = self.path / filename
        if not filepath.exists():
            return None
        with open(filepath, encoding="utf-8") as f:
            return json.load(f)
