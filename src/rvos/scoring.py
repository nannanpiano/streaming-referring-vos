"""Scores shared by every evaluation: J and F per frame, and the hindsight-best tracks."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from rvos import rle
from rvos.metrics import boundary_accuracy, region_similarity


def frame_scores(
    predictions: Iterable[np.ndarray], targets: Sequence[np.ndarray]
) -> tuple[list[float], list[float]]:
    """J and F of each predicted mask against the target mask of the same frame."""
    j, f = [], []
    for prediction, target in zip(predictions, targets, strict=True):
        j.append(region_similarity(prediction, target))
        f.append(boundary_accuracy(prediction, target))
    return j, f


def best_track_ids(
    tracks: Sequence[dict],
    object_masks: dict[int, list[np.ndarray]],
    decode: Callable[[object], np.ndarray] = rle.decode,
) -> list[int]:
    """For each annotated object, the track that overlaps it most over the video.

    Uses the ground truth, so it is a diagnostic only: it tells which tracks a
    perfect choice would have picked, and must never feed an online decision.

    Args:
        tracks: per frame, a mapping from track id to its encoded mask.
        object_masks: per annotated object, its mask on every frame.
        decode: turns an encoded mask into a boolean array.
    """
    best = []
    for masks in object_masks.values():
        total_iou = defaultdict(float)
        for t, target in enumerate(masks):
            if not target.any():
                continue
            for track_id, encoded in tracks[t].items():
                total_iou[track_id] += region_similarity(decode(encoded), target)
        if total_iou:
            track_id = max(total_iou, key=total_iou.get)
            if total_iou[track_id] > 0 and track_id not in best:
                best.append(track_id)
    return best


def union_of_tracks(
    frame_tracks: dict, track_ids: Iterable[int], shape: tuple[int, int], decode=rle.decode
) -> np.ndarray:
    """Union of the masks of the given tracks on one frame; tracks not on it are skipped."""
    mask = np.zeros(shape, dtype=bool)
    for track_id in track_ids:
        if track_id in frame_tracks:
            mask |= decode(frame_tracks[track_id])
    return mask
