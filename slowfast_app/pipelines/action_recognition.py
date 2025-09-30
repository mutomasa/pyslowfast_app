"""Inference utilities for action recognition."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import torch
from pytorchvideo.data.encoded_video import EncodedVideo  # type: ignore[import]

from slowfast_app.models.slowfast_loader import SlowFastArtifacts


def _prepare_inputs(
    clip: dict,
    transform,
    device: torch.device,
) -> List[torch.Tensor]:
    transformed = transform(clip)
    pathways: Iterable[torch.Tensor]
    if isinstance(transformed, (list, tuple)):
        pathways = transformed
    else:
        pathways = [transformed]
    return [pathway.unsqueeze(0).to(device) for pathway in pathways]


def _softmax_to_labels(
    predictions: torch.Tensor,
    label_map: Sequence[str],
    top_k: int,
) -> List[Tuple[str, float]]:
    probabilities = predictions.softmax(dim=1)
    top_probs, top_indices = probabilities.topk(top_k, dim=1)
    results: List[Tuple[str, float]] = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        label = label_map[int(idx)] if int(idx) < len(label_map) else f"class_{int(idx)}"
        results.append((label, float(prob)))
    return results


def run_inference(
    video_path: Path,
    artifacts: SlowFastArtifacts,
    label_map: Sequence[str],
    top_k: int = 5,
    clip_duration: float = 4.0,
) -> List[Tuple[str, float]]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    video = EncodedVideo.from_path(str(video_path))
    video_duration = float(video.duration)
    end_sec = clip_duration if clip_duration else video_duration
    end_sec = min(end_sec, video_duration)
    clip = video.get_clip(0.0, end_sec)

    inputs = _prepare_inputs(clip, artifacts.transform, artifacts.device)
    with torch.no_grad():
        predictions = artifacts.model(inputs)
    return _softmax_to_labels(predictions, label_map, top_k)
