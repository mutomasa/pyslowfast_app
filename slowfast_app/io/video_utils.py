"""Utilities for discovering and handling demo videos."""
from __future__ import annotations

from pathlib import Path

SUPPORTED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}


def ensure_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type {path.suffix}; supported types: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    return path
