"""Environment-driven configuration for LeafLens."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_path(env_value: str | None, default_relative: str) -> Path:
    raw = (env_value or "").strip()
    if not raw:
        return BASE_DIR / default_relative
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


def _parse_threshold(env_value: str | None, default: float = 0.60) -> float:
    raw = (env_value or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"CONFIDENCE_THRESHOLD must be a number between 0 and 1, got {raw!r}.") from exc
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"CONFIDENCE_THRESHOLD must be between 0.0 and 1.0, got {value}.")
    return value


def _parse_timeout(env_value: str | None, default: float = 30.0) -> float:
    raw = (env_value or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"OLLAMA_TIMEOUT must be a positive number of seconds, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"OLLAMA_TIMEOUT must be greater than 0, got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    model_path: Path
    class_names_path: Path
    confidence_threshold: float
    guidance_path: Path = BASE_DIR / "backend" / "disease_guidance.json"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_timeout: float = 30.0
    max_upload_bytes: int = 10 * 1024 * 1024
    top_k: int = 3


def load_settings() -> Settings:
    ollama_url = (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
    ollama_model = (os.getenv("OLLAMA_MODEL") or "llama3.2:1b").strip()
    return Settings(
        model_path=_resolve_path(os.getenv("MODEL_PATH"), "model/plant_disease_mobilenet_v3.pth"),
        class_names_path=_resolve_path(os.getenv("CLASS_NAMES_PATH"), "model/class_names.json"),
        confidence_threshold=_parse_threshold(os.getenv("CONFIDENCE_THRESHOLD"), default=0.60),
        guidance_path=_resolve_path(os.getenv("GUIDANCE_PATH"), "backend/disease_guidance.json"),
        ollama_url=ollama_url or "http://127.0.0.1:11434",
        ollama_model=ollama_model or "llama3.2:1b",
        ollama_timeout=_parse_timeout(os.getenv("OLLAMA_TIMEOUT"), default=30.0),
    )
