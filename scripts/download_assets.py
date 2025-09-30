"""Download sample assets required for the Streamlit demo."""
from __future__ import annotations

import pathlib
import urllib.request

ASSETS = {
    "assets/sample_videos/pullups.mp4": "https://dl.fbaipublicfiles.com/pytorchvideo/v1/kinetics/PullUps.mp4",
    "assets/labels/kinetics_400.txt": "https://dl.fbaipublicfiles.com/pytorchvideo/data/kinetics/Kinetics400_label_list.txt",
}


def download(url: str, destination: pathlib.Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"Skipping {destination} (already exists)")
        return
    print(f"Downloading {url} -> {destination}")
    urllib.request.urlretrieve(url, destination)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    for relative_path, url in ASSETS.items():
        dest = root / relative_path
        download(url, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
