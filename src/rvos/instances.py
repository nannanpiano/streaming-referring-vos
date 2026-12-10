"""The instances a tracker reports for one frame.

Kept apart from `rvos.streaming` so that code which only reads tracking results
(the track archive, drawing, the online decision layer) does not need SAM 3.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameInstances:
    """The instances visible on one frame."""

    frame_index: int
    # (K,) persistent track ids.
    track_ids: np.ndarray
    # (K, H, W) boolean masks at the resolution of the input frame.
    masks: np.ndarray
    # (K,) detection score each track had on the frame it was first seen.
    birth_scores: np.ndarray
    # (K,) the tracker's confidence that the object is present on this frame.
    presence_scores: np.ndarray
