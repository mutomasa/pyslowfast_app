"""Streamlit interface for PySlowFast action recognition."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st
import torch

from slowfast_app.io.video_utils import ensure_path, list_sample_videos
from slowfast_app.models.slowfast_loader import (
    SlowFastArtifacts,
    load_label_map,
    load_model,
    resolve_device,
)
from slowfast_app.pipelines.action_recognition import run_inference

st.set_page_config(page_title="PySlowFast Action Recognition", layout="wide")


@st.cache_resource(show_spinner=False)
def get_artifacts(device_choice: str, hub_repo: str, hub_entry: str) -> SlowFastArtifacts:
    if device_choice == "auto":
        device = resolve_device()
    else:
        device = torch.device(device_choice)
    return load_model(device=device, hub_repo=hub_repo, hub_entry=hub_entry)


@st.cache_data(show_spinner=False)
def get_labels() -> list[str]:
    return load_label_map()


def _select_device() -> str:
    options = ["auto", "cpu"]
    if torch.cuda.is_available():
        options.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        options.append("mps")
    return st.sidebar.selectbox("Inference device", options, index=0)


def _pick_video(sample_videos: list[Path]) -> Optional[Path]:
    mode = st.radio(
        "Video source",
        ["Sample clip", "Upload"],
        format_func=lambda label: "Use sample clip" if label == "Sample clip" else "Upload your own",
    )
    if mode == "Sample clip":
        if not sample_videos:
            st.info("No sample videos detected. Run `uv run download-assets` or place clips in assets/sample_videos/.")
            return None
        labels = {video.name: video for video in sample_videos}
        choice = st.selectbox("Choose a sample", list(labels.keys()))
        return labels[choice]

    uploaded = st.file_uploader("Upload an .mp4/.mov clip", type=["mp4", "mov", "avi", "mkv"])
    if uploaded is None:
        return None
    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)
    return tmp_path


def main() -> None:
    st.title("PySlowFast Action Recognition")
    st.write(
        "Interactively run Meta's SlowFast model on short video clips. Use the sidebar to configure runtime options and upload your own footage."
    )

    st.sidebar.header("Setup")
    st.sidebar.caption(
        "Install dependencies with `uv sync` then launch via `uv run app`. Download demo assets with `uv run download-assets`."
    )
    device_choice = _select_device()
    hub_repo = st.sidebar.text_input(
        "Torch Hub repo",
        value="facebookresearch/pytorchvideo",
        help="Repo passed to torch.hub.load. Use facebookresearch/pyslowfast:main for bleeding-edge models.",
    )
    hub_entry = st.sidebar.text_input(
        "Hub model entry",
        value="slowfast_r50",
        help="Entry point passed to torch.hub.load.",
    )
    top_k = st.sidebar.slider("Top-K predictions", min_value=3, max_value=10, value=5)
    clip_duration = st.sidebar.slider("Clip duration (seconds)", min_value=2.0, max_value=8.0, value=4.0, step=0.5)

    try:
        label_map = get_labels()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    try:
        artifacts = get_artifacts(device_choice, hub_repo, hub_entry)
    except RuntimeError as error:
        st.error(
            "Failed to load SlowFast weights. Ensure torch can download models and GPU drivers are configured.\n\n"
            f"Details: {error}"
        )
        st.stop()

    sample_videos = list_sample_videos()
    video_path = _pick_video(sample_videos)

    if video_path is None:
        st.info("Select a sample clip or upload your own video to begin.")
        return

    try:
        validated_path = ensure_path(str(video_path))
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    st.subheader("Preview")
    st.video(str(validated_path))

    if st.button("Run inference", type="primary"):
        with st.spinner("Running SlowFast inference..."):
            try:
                predictions = run_inference(
                    validated_path,
                    artifacts,
                    label_map,
                    top_k=top_k,
                    clip_duration=float(clip_duration),
                )
            except Exception as error:  # noqa: BLE001 - show actionable message in UI
                st.error(f"Inference failed: {error}")
                return
        st.success("Inference finished")
        st.subheader("Top predictions")
        for label, prob in predictions:
            st.write(f"**{label}** — {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
