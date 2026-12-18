"""Load pipeline configuration and resolve paths against the project root."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "pipeline.yaml"


@dataclass
class Config:
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        p = Path(self.raw[key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def mlflow_uri(self) -> str:
        uri = self.raw["mlflow_tracking_uri"]
        if uri.startswith("sqlite:///") and not Path(uri[len("sqlite:///"):]).is_absolute():
            return "sqlite:///" + (PROJECT_ROOT / uri[len("sqlite:///"):]).as_posix()
        return uri


def load_config(path: str | Path | None = None) -> Config:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
