"""Frames of a video stored as a directory of images, without any video library."""

import re
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def list_frame_paths(directory: str | Path) -> list[Path]:
    """Image files of a directory in frame order (natural order of their names)."""
    paths = [p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    if not paths:
        raise FileNotFoundError(f"no frames in {directory}")
    return sorted(paths, key=_natural_key)


def load_frame(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _natural_key(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]
