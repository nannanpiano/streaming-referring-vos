"""Access to one split of the MeViS dataset.

Expected layout of the split directory (as produced by
`scripts/download_mevis.sh`):

    JPEGImages/<video_id>/<frame>.jpg
    meta_expressions_v2.json
    mask_dict.json
"""

import json
import random
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_utils


@dataclass(frozen=True)
class Expression:
    """One referring sentence of a video, with the objects it refers to."""

    video_id: str
    expression_id: str
    text: str
    # Ids of the referred objects within the video. Empty if the sentence
    # refers to nothing in the video.
    object_ids: tuple[int, ...]
    # Key of each referred object's masks in `mask_dict.json`.
    annotation_ids: tuple[int, ...]


class MevisSplit:
    """Videos, referring expressions and ground-truth masks of a MeViS split."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        with open(self.root / "meta_expressions_v2.json") as f:
            self._videos = json.load(f)["videos"]

    @cached_property
    def _mask_dict(self) -> dict:
        with open(self.root / "mask_dict.json") as f:
            return json.load(f)

    def video_ids(self) -> list[str]:
        return sorted(self._videos)

    def frames_dir(self, video_id: str) -> Path:
        return self.root / "JPEGImages" / video_id

    def num_frames(self, video_id: str) -> int:
        return len(self._videos[video_id]["frames"])

    def expressions(self, video_id: str) -> list[Expression]:
        return [
            Expression(
                video_id=video_id,
                expression_id=expression_id,
                text=entry["exp"],
                object_ids=tuple(entry["obj_id"]),
                annotation_ids=tuple(entry["anno_id"]),
            )
            for expression_id, entry in self._videos[video_id]["expressions"].items()
        ]

    def object_masks(self, expression: Expression) -> dict[int, list[np.ndarray]]:
        """Per-frame boolean masks of each object the expression refers to."""
        return {
            object_id: self._decode(annotation_id)
            for object_id, annotation_id in zip(expression.object_ids, expression.annotation_ids)
        }

    def target_masks(self, expression: Expression) -> list[np.ndarray]:
        """Per-frame ground truth of the expression: the union of its objects' masks."""
        per_object = list(self.object_masks(expression).values())
        if not per_object:
            height, width = self._frame_size(expression.video_id)
            empty = np.zeros((height, width), dtype=bool)
            return [empty] * self.num_frames(expression.video_id)
        return [np.logical_or.reduce(frame_masks) for frame_masks in zip(*per_object)]

    def _decode(self, annotation_id: int) -> list[np.ndarray]:
        """Decode one object's run-length encoded masks, one per frame."""
        encoded = self._mask_dict[str(annotation_id)]
        size = next(rle["size"] for rle in encoded if rle is not None)
        return [
            mask_utils.decode(rle).astype(bool) if rle is not None else np.zeros(size, dtype=bool)
            for rle in encoded
        ]

    def _frame_size(self, video_id: str) -> tuple[int, int]:
        """(height, width) of the video, read from any of its annotations."""
        for entry in self._videos[video_id]["expressions"].values():
            for annotation_id in entry["anno_id"]:
                for rle in self._mask_dict[str(annotation_id)]:
                    if rle is not None:
                        return tuple(rle["size"])
        raise ValueError(f"no annotated object in video {video_id}")


def select_expressions(
    split: MevisSplit,
    max_videos: int | None = None,
    per_video: int | None = None,
    sample: int | None = None,
    seed: int = 0,
) -> list[Expression]:
    """The expressions an experiment runs on, chosen the same way by every script.

    Args:
        max_videos: use only the first N videos.
        per_video: use only N expressions of each video, spread evenly over
            its list. MeViS lists a video's no-target expressions last, so this
            over-represents them; prefer `sample`.
        sample: then keep N of the expressions at random, which keeps the
            split's mix of kinds of sentence.
        seed: seed of the random draw.
    """
    chosen = []
    for video_id in split.video_ids()[:max_videos]:
        expressions = split.expressions(video_id)
        if per_video is not None and per_video < len(expressions):
            indices = np.linspace(0, len(expressions) - 1, per_video).round().astype(int)
            expressions = [expressions[i] for i in indices]
        chosen.extend(expressions)
    if sample is not None and sample < len(chosen):
        # Sample positions, not expressions, so that the run keeps the split's order.
        positions = sorted(random.Random(seed).sample(range(len(chosen)), sample))
        chosen = [chosen[i] for i in positions]
    return chosen


def expression_key(expression: Expression) -> str:
    """A file-name-safe key for an expression: `<video_id>_<expression_id>`."""
    return f"{expression.video_id}_{expression.expression_id}"
