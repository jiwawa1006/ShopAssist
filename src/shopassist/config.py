"""Load non-secret application settings from TOML.

API key values are deliberately never loaded here. Provider implementations
will resolve the environment variable named by ``api_key_env`` when needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any


@dataclass(frozen=True)
class AppConfig:
    """Validated settings, without resolved secrets."""

    generator: dict[str, Any]
    judge: dict[str, Any]
    retrieval: dict[str, Any]
    thresholds: dict[str, Any]
    switches: dict[str, Any]


_REQUIRED_SECTIONS = ("generator", "judge", "retrieval", "thresholds", "switches")


def load_config(path: str | Path = "config/settings.local.toml") -> AppConfig:
    """Read settings and validate required sections and API-key references.

    The returned object contains environment variable *names*, never API key
    values. A local settings file may be omitted by passing the example file.
    """
    config_path = Path(path)
    try:
        with config_path.open("rb") as stream:
            raw = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Settings file not found: {config_path}") from exc

    missing = [section for section in _REQUIRED_SECTIONS if section not in raw]
    if missing:
        raise ValueError(f"Missing settings sections: {', '.join(missing)}")
    for section in ("generator", "judge"):
        values = raw[section]
        if not isinstance(values, dict) or not values.get("api_key_env"):
            raise ValueError(f"[{section}] must define api_key_env")
    return AppConfig(**{section: dict(raw[section]) for section in _REQUIRED_SECTIONS})
