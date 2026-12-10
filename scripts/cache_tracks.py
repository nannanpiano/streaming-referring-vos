"""Run SAM 3 over each video, frame by frame, and cache every track it follows.

Needs a GPU and the SAM 3 environment (`scripts/setup_env.sh`). For each
expression, the noun phrase given to SAM 3 is taken, in this order, from an
earlier cache, from `--phrase`, from `--phrases-from`, or asked of Qwen2.5-VL on
the first frame. Tracks depend only on the video and the phrase, so expressions
sharing both share one tracker run. Existing files are kept unless --overwrite.

Examples:
    # 150 random MeViS valid_u expressions, on 4 GPUs in parallel
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python scripts/cache_tracks.py \\
            --split data/mevis/valid_u --sample 150 --cache-dir cache/valid_u \\
            --shard $i/4 &
    done; wait

    # a video of our own
    python scripts/cache_tracks.py --frames data/own/race --name race \\
        --sentence "the person who ends up running fastest" --phrase person \\
        --cache-dir cache/own
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rvos.caches import CacheDir, read_json, track_frame_record, write_json
from rvos.cli import add_selection_args, selected_items
from rvos.frames import list_frame_paths, load_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_selection_args(parser)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--sam3", default="checkpoints/sam3.pt")
    parser.add_argument("--vlm", default="checkpoints/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--phrase", help="noun phrase to use for every expression")
    parser.add_argument(
        "--phrases-from", help="scores.json of an earlier evaluation whose phrases to reuse"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = CacheDir(args.cache_dir)
    earlier = {}
    if args.phrases_from:
        for entry in json.loads(Path(args.phrases_from).read_text())["expressions"]:
            earlier[f"{entry['video_id']}_{entry['expression_id']}"] = entry["phrase"]

    vlm = model = None
    items = selected_items(args)
    for number, item in enumerate(items, 1):
        paths = list_frame_paths(item.frames_dir)

        phrase_path = cache.phrase(item.key)
        if phrase_path.exists() and not args.overwrite:
            phrase = read_json(phrase_path)["phrase"]
        else:
            if args.phrase:
                phrase, source = args.phrase, "given"
            elif item.key in earlier:
                phrase, source = earlier[item.key], args.phrases_from
            else:
                if vlm is None:
                    from rvos.language import VisionLanguageModel

                    vlm = VisionLanguageModel(args.vlm)
                from rvos.language import propose_phrase

                first = _shrink(load_frame(paths[0]), 640)
                phrase, source = propose_phrase(vlm, first, item.text) or "object", args.vlm
            write_json(
                phrase_path,
                {"key": item.key, "text": item.text, "phrase": phrase, "source": source},
            )

        tracks_path = cache.tracks(item.video_id, phrase)
        if tracks_path.exists() and not args.overwrite:
            print(f"[{number}/{len(items)}] {item.key}: tracks for {phrase!r} cached", flush=True)
            continue

        import torch

        from rvos.camera import CameraMotionEstimator
        from rvos.streaming import InstanceTracker

        if model is None:
            from rvos.sam3_model import build_sam3_instance_model

            model = build_sam3_instance_model(args.sam3)
        tracker = InstanceTracker(model, phrase)
        camera = CameraMotionEstimator()
        start = time.perf_counter()
        records, size = [], None
        for path in paths:
            frame = load_frame(path)
            size = (frame.height, frame.width)
            instances = tracker.step(frame)
            motion = camera.step(np.asarray(frame), instances.masks)
            records.append(track_frame_record(instances, motion))
        write_json(
            tracks_path,
            {
                "video_id": item.video_id,
                "phrase": phrase,
                "frame_size": list(size),
                "num_frames": len(records),
                "frames": records,
            },
        )
        seconds = time.perf_counter() - start
        num_tracks = len({i for r in records for i in r["ids"]})
        print(
            f"[{number}/{len(items)}] {item.key}: {phrase!r}, {len(records)} frames, "
            f"{num_tracks} tracks, {seconds / len(records):.2f} s/frame",
            flush=True,
        )
        del tracker
        torch.cuda.empty_cache()


def _shrink(frame, max_side: int):
    scale = max_side / max(frame.size)
    if scale >= 1:
        return frame
    return frame.resize((round(frame.width * scale), round(frame.height * scale)))


if __name__ == "__main__":
    main()
