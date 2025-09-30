"""Utilities for loading PySlowFast models and label vocabularies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import torch
from torch import nn
from torchvision import transforms

from pytorchvideo.transforms import (  # type: ignore[import]
    ApplyTransformToKey,
    CenterCrop,
    Normalize,
    ShortSideScale,
    UniformTemporalSubsample,
)


_MEAN = (0.45, 0.45, 0.45)
_STD = (0.225, 0.225, 0.225)
_NUM_FRAMES = 32
_ALPHA = 4
_SIDE_SIZE = 256
_CROP_SIZE = 256


@dataclass(frozen=True)
class SlowFastArtifacts:
    """Container for the model and preprocessing pipeline."""

    model: nn.Module
    transform: transforms.Compose
    device: torch.device
    hub_repo: str
    hub_entry: str


class PackPathway(torch.nn.Module):
    """Split the input clip into slow and fast pathways."""

    def __init__(self, alpha: int = _ALPHA) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, frames: torch.Tensor) -> List[torch.Tensor]:  # type: ignore[override]
        fast_pathway = frames
        slow_count = max(frames.shape[1] // self.alpha, 1)
        slow_indices = torch.linspace(
            0,
            frames.shape[1] - 1,
            slow_count,
        ).long()
        slow_pathway = torch.index_select(frames, 1, slow_indices)
        return [slow_pathway, fast_pathway]


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def build_transform() -> transforms.Compose:
    transform_list = [
        ApplyTransformToKey(
            key="video",
            transform=transforms.Compose(
                [
                    UniformTemporalSubsample(_NUM_FRAMES),
                    transforms.Lambda(lambda x: x / 255.0),
                    Normalize(mean=_MEAN, std=_STD),
                    ShortSideScale(size=_SIDE_SIZE),
                    CenterCrop(_CROP_SIZE),
                ]
            ),
        ),
        transforms.Lambda(lambda x: x["video"]),
        PackPathway(alpha=_ALPHA),
    ]
    return transforms.Compose(transform_list)


def load_model(
    device: torch.device | None = None,
    hub_repo: str = "facebookresearch/pytorchvideo",
    hub_entry: str = "slowfast_r50",
) -> SlowFastArtifacts:
    device = device or resolve_device()
    model = torch.hub.load(
        hub_repo,
        hub_entry,
        pretrained=True,
    )
    model = model.to(device)
    model = model.eval()
    transform = build_transform()
    return SlowFastArtifacts(
        model=model,
        transform=transform,
        device=device,
        hub_repo=hub_repo,
        hub_entry=hub_entry,
    )


def load_label_map(path: Path | None = None) -> List[str]:
    candidate_paths: Iterable[Path] = []
    if path is not None:
        candidate_paths = [path]
    else:
        root = Path(__file__).resolve().parents[2]
        candidate_paths = (
            Path.cwd() / "kinetics_400.txt",
            root / "assets" / "labels" / "kinetics_400.txt",
        )
    for candidate in candidate_paths:
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as handle:
                return [line.strip() for line in handle if line.strip()]
    import importlib

    module_candidates = (
        "pytorchvideo.data.kinetics.class_names",
        "pytorchvideo.data.kinetics",
    )
    for module_name in module_candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for attribute in ("KINETICS_400_LABELS", "KINETICS_400_LABELS_LIST"):
            labels = getattr(module, attribute, None)
            if labels is not None:
                return [label.strip() for label in labels if str(label).strip()]
    print(
        "Warning: Could not locate kinetics_400.txt or PyTorchVideo label map. "
        "Using placeholder labels class_0..class_399."
    )
    return [f"class_{idx}" for idx in range(400)]
