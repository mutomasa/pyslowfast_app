"""Prepare assets required for the Streamlit demo."""
from __future__ import annotations

import importlib
import pathlib
from typing import Iterable, Sequence

LABEL_PATH = pathlib.Path("assets/labels/kinetics_400.txt")


def resolve_kinetics_labels() -> Sequence[str]:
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
                return labels
    print(
        "Warning: PyTorchVideo not available. Generating placeholder labels "
        "class_0..class_399. Replace assets/labels/kinetics_400.txt with the official "
        "label list for human-readable predictions."
    )
    return [f"class_{idx}" for idx in range(400)]


def write_label_file(destination: pathlib.Path, labels: Iterable[str]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(label.strip() for label in labels if label.strip()) + "\n"
    destination.write_text(text, encoding="utf-8")
    print(f"Wrote {destination} ({len(text.splitlines())} labels)")


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    kinetics_labels = resolve_kinetics_labels()

    label_destination = root / LABEL_PATH
    write_label_file(label_destination, kinetics_labels)
    print(
        "Upload videos directly in the Streamlit UI when running the demo. "
        "(Optional) Store frequently used clips under assets/sample_videos/."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
