"""Logging and safe file persistence utilities."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class JsonEncoder(json.JSONEncoder):
    """Serialize common NumPy values in result files."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def configure_logging(log_file: Path | None = None) -> logging.Logger:
    """Configure console and optional file logging."""

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("dga_detection")


def write_json(path: Path, data: Any) -> None:
    """Atomically write JSON to avoid partially saved artifacts."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".json", dir=path.parent, delete=False
    ) as handle:
        json.dump(data, handle, cls=JsonEncoder, indent=2)
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)


def read_json(path: Path, default: Any = None) -> Any:
    """Read JSON, returning a default when the file is absent."""

    if not path.exists():
        return default
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
