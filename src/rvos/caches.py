"""Cached results of the tracker and of the judge, stored as JSON.

Running SAM 3 and the judge is the only part of the system that needs a GPU, and
the two may need different software environments. Both are therefore run once
and cached; the decision layer (`rvos.online`) and every evaluation then read the
caches on a CPU, frame by frame.

Caching does not break the online setting: the tracker cache of frame t is what
the tracker output on seeing frames 0..t, and each judge answer records the frames
it saw, all no later than the frame it is about (`rvos.online.CachedJudge` checks
this).

Layout under a cache directory:

    phrases/<key>.json                  noun phrase given to SAM 3 for an expression
    tracks/<video_id>/<phrase>.json     SAM 3 tracks of a video for a phrase
    judge_causal/<key>.json             judge answers, each from frames up to its time
    judge_default/<key>.json            the judge run once on the whole video, its default use

`key` is `<video_id>_<expression_id>` (see `rvos.mevis.expression_key`).
"""

import json
import os
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from rvos import rle
from rvos.online import JudgeCall


class CacheDir:
    """Paths of the cached files of one experiment."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def phrase(self, key: str) -> Path:
        return self.root / "phrases" / f"{key}.json"

    def tracks(self, video_id: str, phrase: str) -> Path:
        return self.root / "tracks" / video_id / f"{slug(phrase)}.json"

    def judge(self, key: str, mode: str) -> Path:
        if mode not in ("causal", "default"):
            raise ValueError("mode must be 'causal' or 'default'")
        return self.root / f"judge_{mode}" / f"{key}.json"


def slug(text: str) -> str:
    """A short, file-name-safe version of a phrase."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned[:60] or "empty"


def write_json(path: str | Path, data) -> None:
    """Write JSON through a temporary file, so that an interrupted run leaves no broken file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


class TrackCache:
    """SAM 3's tracks of one video, as cached by `scripts/cache_tracks.py`."""

    def __init__(self, data: dict, decoded_frames: int = 16):
        self.video_id = data["video_id"]
        self.phrase = data["phrase"]
        self.frame_size = tuple(data["frame_size"])  # (height, width)
        self.frames = data["frames"]
        self._decoded: OrderedDict[int, dict[int, np.ndarray]] = OrderedDict()
        self._keep = decoded_frames

    @classmethod
    def load(cls, path: str | Path) -> "TrackCache":
        return cls(read_json(path))

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def encoded_at(self, t: int) -> dict[int, dict]:
        """Track id -> encoded mask on frame t."""
        frame = self.frames[t]
        return {int(i): m for i, m in zip(frame["ids"], frame["masks"])}

    def masks_at(self, t: int) -> dict[int, np.ndarray]:
        """Track id -> boolean mask on frame t, for the tracks visible on it."""
        if t in self._decoded:
            self._decoded.move_to_end(t)
            return self._decoded[t]
        masks = {}
        for track_id, encoded in self.encoded_at(t).items():
            mask = rle.decode(encoded)
            if mask.any():
                masks[track_id] = mask
        self._decoded[t] = masks
        if len(self._decoded) > self._keep:
            self._decoded.popitem(last=False)
        return masks

    def camera_at(self, t: int) -> tuple[list, bool]:
        frame = self.frames[t]
        return frame["camera"], frame["camera_reliable"]


def track_frame_record(instances, camera) -> dict:
    """The cache entry of one frame, from `FrameInstances` and a `CameraMotion`."""
    return {
        "ids": [int(i) for i in instances.track_ids],
        "masks": [rle.encode(mask) for mask in instances.masks],
        "presence": [round(float(p), 4) for p in instances.presence_scores],
        "camera": np.asarray(camera.matrix, dtype=float).round(5).tolist(),
        "camera_reliable": bool(camera.reliable),
    }


def load_judge_calls(path: str | Path) -> list[JudgeCall]:
    """The answers stored by `scripts/cache_judge.py --mode causal`."""
    calls = []
    for entry in read_json(path)["calls"]:
        mask = rle.decode(entry["mask"]) if entry["mask"] is not None else None
        if mask is not None and not mask.any():
            mask = None
        calls.append(JudgeCall(int(entry["t"]), tuple(int(i) for i in entry["context"]), mask))
    return calls


def load_default_masks(path: str | Path) -> list[np.ndarray]:
    """Per-frame masks stored by `scripts/cache_judge.py --mode default`."""
    return [rle.decode(entry) for entry in read_json(path)["masks"]]
