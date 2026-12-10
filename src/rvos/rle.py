"""Run-length encoding of boolean masks, in a form that can be stored as JSON."""

import numpy as np
import pycocotools.mask as mask_utils


def encode(mask: np.ndarray) -> dict:
    """Encode an (H, W) boolean mask as COCO run-length encoding with text counts."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def decode(rle: dict) -> np.ndarray:
    """Decode a mask encoded by `encode`, or by pycocotools directly."""
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    return mask_utils.decode({"size": list(rle["size"]), "counts": counts}).astype(bool)


def area(rle: dict) -> int:
    """Number of pixels in an encoded mask, without decoding it."""
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    return int(mask_utils.area({"size": list(rle["size"]), "counts": counts}))
