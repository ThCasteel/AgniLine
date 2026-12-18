"""Configuration and data-root access.

No parameter value lives in code. Every value comes from a file in `configs/`.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DATA_ROOT_ENV = "BURNMAP_DATA"


@dataclass(frozen=True)
class Config:
    """A loaded YAML config with the SHA-256 of the file bytes."""

    path: Path
    values: dict[str, Any]
    sha256: str

    def __getitem__(self, key: str) -> Any:
        return self.values[key]


def load_config(path: str | Path) -> Config:
    """Load a YAML config file."""
    path = Path(path)
    raw = path.read_bytes()
    values = yaml.safe_load(raw)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: the config must be a YAML mapping")
    return Config(path=path, values=values, sha256=hashlib.sha256(raw).hexdigest())


def data_root(root: str | Path | None = None) -> Path:
    """Return the data root from `--root`, else from the environment variable BURNMAP_DATA."""
    value = root if root is not None else os.environ.get(DATA_ROOT_ENV)
    if not value:
        raise SystemExit(f"Give --root or set {DATA_ROOT_ENV}; data never lives in the repository.")
    path = Path(value)
    if not path.is_dir():
        raise SystemExit(f"Data root does not exist: {path}")
    return path
