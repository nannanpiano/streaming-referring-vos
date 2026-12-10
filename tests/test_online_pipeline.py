"""End-to-end test of the cache-based evaluation, on a tiny synthetic MeViS split.

Two boxes stand still for 30 frames. The sentence refers to the right one. The
judge's causal answers point at it; its "default" answer points at the left one.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rvos import rle
from rvos.caches import CacheDir, TrackCache, write_json
from rvos.online import select_context_frames

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_online

HEIGHT, WIDTH, FRAMES = 40, 60, 30


def box(x, y, w=12, h=12):
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    mask[y : y + h, x : x + w] = True
    return mask


LEFT, RIGHT = box(4, 10), box(40, 10)


@pytest.fixture
def dataset(tmp_path):
    split = tmp_path / "split"
    (split / "JPEGImages" / "vid").mkdir(parents=True)
    meta = {
        "videos": {
            "vid": {
                "frames": [f"{t:05d}" for t in range(FRAMES)],
                "expressions": {
                    "0": {"exp": "the box on the right", "obj_id": [1], "anno_id": [7]},
                    "1": {"exp": "the flying box", "obj_id": [], "anno_id": []},
                },
            }
        }
    }
    (split / "meta_expressions_v2.json").write_text(json.dumps(meta))
    (split / "mask_dict.json").write_text(json.dumps({"7": [rle.encode(RIGHT)] * FRAMES}))

    cache = CacheDir(tmp_path / "cache")
    frame = {
        "ids": [0, 1],
        "masks": [rle.encode(LEFT), rle.encode(RIGHT)],
        "presence": [1.0, 1.0],
        "camera": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "camera_reliable": True,
    }
    write_json(
        cache.tracks("vid", "box"),
        {
            "video_id": "vid",
            "phrase": "box",
            "frame_size": [HEIGHT, WIDTH],
            "num_frames": FRAMES,
            "frames": [frame] * FRAMES,
        },
    )
    for key, answer in (("vid_0", RIGHT), ("vid_1", None)):
        write_json(cache.phrase(key), {"key": key, "phrase": "box"})
        calls = [
            {
                "t": t,
                "context": select_context_frames(t),
                "mask": rle.encode(answer) if answer is not None else None,
            }
            for t in range(0, FRAMES, 2)
        ]
        write_json(cache.judge(key, "causal"), {"key": key, "calls": calls})
        write_json(cache.judge(key, "default"), {"key": key, "masks": [rle.encode(LEFT)] * FRAMES})
    return split, cache.root


def test_cached_tracks_decode_back():
    cache = TrackCache(
        {
            "video_id": "v",
            "phrase": "p",
            "frame_size": [HEIGHT, WIDTH],
            "frames": [{"ids": [3], "masks": [rle.encode(RIGHT)]}],
        }
    )
    assert np.array_equal(cache.masks_at(0)[3], RIGHT)


def test_evaluation_scores_every_variant(dataset):
    split, cache = dataset
    variants = list(dict.fromkeys(evaluate_online.DEFAULT_VARIANTS))
    record = evaluate_online.evaluate_one((str(split), str(cache), "vid", "0", variants, 0.33, {}))

    assert record["oracle"] == [1]
    assert record["upper_bound"]["j_and_f"] == pytest.approx(1.0)
    results = record["variants"]
    assert results["judge_default"]["j_and_f"] == pytest.approx(0.0, abs=1e-6)
    assert results["judge_stream"]["j_and_f"] == pytest.approx(1.0)
    full = results["full"]
    assert full["j_and_f"] == pytest.approx(1.0)
    assert full["identity_accuracy"] == pytest.approx(1.0)
    assert full["fault"]["injected"] is not None and full["fault"]["recovered"]
    assert results["same_calls"]["judge_calls"] == full["judge_calls"] or (
        abs(results["same_calls"]["judge_calls"] - full["judge_calls"]) <= 2
    )

    summary = evaluate_online.summarise([record], variants)
    table = evaluate_online.summary_table(summary)
    assert "| full |" in table and "judge_default" in table


def test_a_sentence_about_nothing_outputs_nothing(dataset):
    split, cache = dataset
    record = evaluate_online.evaluate_one((str(split), str(cache), "vid", "1", ["full"], None, {}))
    assert record["num_targets"] == 0 and record["oracle"] == []
    assert record["variants"]["full"]["j_and_f"] == pytest.approx(1.0)


def test_missing_caches_are_reported_not_fatal(dataset, tmp_path):
    split, _ = dataset
    record = evaluate_online.evaluate_one(
        (str(split), str(tmp_path / "empty"), "vid", "0", ["full"], None, {})
    )
    assert "missing" in record
