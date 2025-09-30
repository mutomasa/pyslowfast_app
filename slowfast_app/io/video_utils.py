"""Utilities for discovering and handling demo videos."""
from __future__ import annotations

from pathlib import Path
from typing import List

SUPPORTED_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}


def asset_root() -> Path:
    return Path(__file__).resolve().parents[2] / "assets"


def list_sample_videos() -> List[Path]:
    root = asset_root() / "sample_videos"
    if not root.exists():
        return []
    return sorted(
        path for path in root.iterdir() if path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def ensure_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type {path.suffix}; supported types: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    return path
